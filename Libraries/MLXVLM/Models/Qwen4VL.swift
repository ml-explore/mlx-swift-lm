// Qwen4, Qwen4-MoE, and Qwen3.8-Flash-Next multimodal VLM support.
//
// Shares the Qwen4 text backbone in MLXLMCommon (`Models/Qwen4Exp.swift`) and
// the Qwen3-VL vision encoder (`Qwen3VLVision.VisionModel`).

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let qwen4RopeDeltasKey = LMOutput.Key<MLXArray>("qwen4vl.ropeDeltas")
private let qwen4HasMediaKey = LMOutput.Key<Bool>("qwen4vl.hasMedia")

// MARK: - Configuration

public struct Qwen4VisionConfiguration: Codable, Sendable {
    public let modelType: String
    public let depth: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let outHiddenSize: Int
    public let numHeads: Int
    public let patchSize: Int
    public let spatialMergeSize: Int
    public let temporalPatchSize: Int
    public let numPositionEmbeddings: Int
    public let inChannels: Int
    public let hiddenAct: String
    public let deepstackVisualIndexes: [Int]
    public let ropeParameters: [String: StringOrNumber]?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case depth
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case outHiddenSize = "out_hidden_size"
        case numHeads = "num_heads"
        case patchSize = "patch_size"
        case spatialMergeSize = "spatial_merge_size"
        case temporalPatchSize = "temporal_patch_size"
        case numPositionEmbeddings = "num_position_embeddings"
        case inChannels = "in_channels"
        case hiddenAct = "hidden_act"
        case deepstackVisualIndexes = "deepstack_visual_indexes"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_moe_vision"
        depth = try c.decode(Int.self, forKey: .depth)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        outHiddenSize = try c.decode(Int.self, forKey: .outHiddenSize)
        numHeads = try c.decode(Int.self, forKey: .numHeads)
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? 2
        temporalPatchSize = try c.decodeIfPresent(Int.self, forKey: .temporalPatchSize) ?? 2
        numPositionEmbeddings = try c.decode(Int.self, forKey: .numPositionEmbeddings)
        inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? 3
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu_pytorch_tanh"
        deepstackVisualIndexes =
            try c.decodeIfPresent([Int].self, forKey: .deepstackVisualIndexes) ?? []
        ropeParameters = try c.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)
    }

    var qwen3VLVisionConfiguration: Qwen3VLConfiguration.VisionConfiguration {
        .init(
            modelType: modelType,
            depth: depth,
            hiddenSize: hiddenSize,
            intermediateSize: intermediateSize,
            outHiddenSize: outHiddenSize,
            numHeads: numHeads,
            patchSize: patchSize,
            spatialMergeSize: spatialMergeSize,
            temporalPatchSize: temporalPatchSize,
            numPositionEmbeddings: numPositionEmbeddings,
            inChannels: inChannels,
            hiddenAct: hiddenAct,
            deepstackVisualIndexes: deepstackVisualIndexes)
    }
}

public struct Qwen4VLConfiguration: Codable, Sendable {
    public let modelType: String
    public let textConfiguration: Qwen4ExpConfiguration
    public let visionConfiguration: Qwen4VisionConfiguration?
    public let imageTokenId: Int
    public let videoTokenId: Int
    public let visionStartTokenId: Int
    public let visionEndTokenId: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case visionConfiguration = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_moe"
        textConfiguration = try Qwen4ExpConfiguration(from: decoder)
        visionConfiguration = try c.decodeIfPresent(
            Qwen4VisionConfiguration.self, forKey: .visionConfiguration)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId =
            try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
        visionEndTokenId = try c.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248_054
    }

    public func encode(to encoder: Encoder) throws {
        try textConfiguration.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encodeIfPresent(visionConfiguration, forKey: .visionConfiguration)
        try c.encode(imageTokenId, forKey: .imageTokenId)
        try c.encode(videoTokenId, forKey: .videoTokenId)
        try c.encode(visionStartTokenId, forKey: .visionStartTokenId)
        try c.encode(visionEndTokenId, forKey: .visionEndTokenId)
    }
}

extension Qwen4VLConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try textConfiguration.validateModelConfiguration()
        if let vision = visionConfiguration {
            let side = Int(Double(vision.numPositionEmbeddings).squareRoot())
            guard vision.depth > 0, vision.hiddenSize > 0, vision.numHeads > 0,
                vision.hiddenSize % vision.numHeads == 0,
                vision.patchSize > 0, vision.spatialMergeSize > 0, vision.temporalPatchSize > 0,
                vision.inChannels > 0, side * side == vision.numPositionEmbeddings,
                vision.outHiddenSize == textConfiguration.text.hiddenSize
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "\(modelType): invalid vision_config geometry")
            }
        }
    }
}

// MARK: - Processor

public struct Qwen4VLProcessorConfiguration: Codable, Sendable {
    private struct NestedBlock: Codable, Sendable {
        let imageMean: [CGFloat]?
        let imageStd: [CGFloat]?
        let minPixels: Int?
        let maxPixels: Int?
        let size: Qwen3VLProcessorConfiguration.SizeBudget?
        let mergeSize: Int?
        let patchSize: Int?
        let temporalPatchSize: Int?
        let fps: Double?

        enum CodingKeys: String, CodingKey {
            case imageMean = "image_mean"
            case imageStd = "image_std"
            case minPixels = "min_pixels"
            case maxPixels = "max_pixels"
            case size
            case mergeSize = "merge_size"
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case fps
        }
    }

    public let imageMean: [CGFloat]
    public let imageStd: [CGFloat]
    public let minPixels: Int
    public let maxPixels: Int
    public let videoMinPixels: Int
    public let videoMaxPixels: Int
    public let videoFPS: Double
    public let mergeSize: Int
    public let patchSize: Int
    public let temporalPatchSize: Int

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageMean[0], imageMean[1], imageMean[2])
    }

    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageStd[0], imageStd[1], imageStd[2])
    }

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case minPixels = "min_pixels"
        case maxPixels = "max_pixels"
        case videoMinPixels = "video_min_pixels"
        case videoMaxPixels = "video_max_pixels"
        case videoFPS = "fps"
        case size
        case mergeSize = "merge_size"
        case patchSize = "patch_size"
        case temporalPatchSize = "temporal_patch_size"
        case imageProcessor = "image_processor"
        case videoProcessor = "video_processor"
    }

    public init(
        imageMean: [CGFloat] = [0.5, 0.5, 0.5],
        imageStd: [CGFloat] = [0.5, 0.5, 0.5],
        minPixels: Int = 65_536,
        maxPixels: Int = 16_777_216,
        videoMinPixels: Int = 4_096,
        videoMaxPixels: Int = 25_165_824,
        videoFPS: Double = 2.0,
        mergeSize: Int = 2,
        patchSize: Int = 16,
        temporalPatchSize: Int = 2
    ) {
        self.imageMean = imageMean
        self.imageStd = imageStd
        self.minPixels = minPixels
        self.maxPixels = maxPixels
        self.videoMinPixels = videoMinPixels
        self.videoMaxPixels = videoMaxPixels
        self.videoFPS = videoFPS
        self.mergeSize = mergeSize
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
    }

    init(visionConfiguration config: Qwen4VisionConfiguration?) {
        self.init(
            mergeSize: config?.spatialMergeSize ?? 2,
            patchSize: config?.patchSize ?? 16,
            temporalPatchSize: config?.temporalPatchSize ?? 2)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let nestedImage = try c.decodeIfPresent(NestedBlock.self, forKey: .imageProcessor)
        let nestedVideo = try c.decodeIfPresent(NestedBlock.self, forKey: .videoProcessor)
        let rootSize = try c.decodeIfPresent(
            Qwen3VLProcessorConfiguration.SizeBudget.self, forKey: .size)

        let decodedMean =
            try c.decodeIfPresent([CGFloat].self, forKey: .imageMean)
            ?? nestedImage?.imageMean
            ?? [0.5, 0.5, 0.5]
        let decodedStd =
            try c.decodeIfPresent([CGFloat].self, forKey: .imageStd)
            ?? nestedImage?.imageStd
            ?? [0.5, 0.5, 0.5]
        guard decodedMean.count == 3, decodedStd.count == 3 else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: decoder.codingPath,
                    debugDescription: "image_mean and image_std must each have 3 values"))
        }
        imageMean = decodedMean
        imageStd = decodedStd

        let imageSize = rootSize ?? nestedImage?.size
        minPixels =
            try c.decodeIfPresent(Int.self, forKey: .minPixels)
            ?? nestedImage?.minPixels
            ?? imageSize?.minPixels
            ?? imageSize?.shortestEdge
            ?? 65_536
        maxPixels =
            try c.decodeIfPresent(Int.self, forKey: .maxPixels)
            ?? nestedImage?.maxPixels
            ?? imageSize?.maxPixels
            ?? imageSize?.longestEdge
            ?? 16_777_216

        let videoSize = nestedVideo?.size
        videoMinPixels =
            try c.decodeIfPresent(Int.self, forKey: .videoMinPixels)
            ?? nestedVideo?.minPixels
            ?? videoSize?.minPixels
            ?? videoSize?.shortestEdge
            ?? 4_096
        videoMaxPixels =
            try c.decodeIfPresent(Int.self, forKey: .videoMaxPixels)
            ?? nestedVideo?.maxPixels
            ?? videoSize?.maxPixels
            ?? videoSize?.longestEdge
            ?? 25_165_824
        videoFPS =
            try c.decodeIfPresent(Double.self, forKey: .videoFPS)
            ?? nestedVideo?.fps
            ?? 2.0

        mergeSize =
            try c.decodeIfPresent(Int.self, forKey: .mergeSize)
            ?? nestedImage?.mergeSize
            ?? nestedVideo?.mergeSize
            ?? 2
        patchSize =
            try c.decodeIfPresent(Int.self, forKey: .patchSize)
            ?? nestedImage?.patchSize
            ?? nestedVideo?.patchSize
            ?? 16
        temporalPatchSize =
            try c.decodeIfPresent(Int.self, forKey: .temporalPatchSize)
            ?? nestedImage?.temporalPatchSize
            ?? nestedVideo?.temporalPatchSize
            ?? 2
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(imageMean, forKey: .imageMean)
        try c.encode(imageStd, forKey: .imageStd)
        try c.encode(minPixels, forKey: .minPixels)
        try c.encode(maxPixels, forKey: .maxPixels)
        try c.encode(videoMinPixels, forKey: .videoMinPixels)
        try c.encode(videoMaxPixels, forKey: .videoMaxPixels)
        try c.encode(videoFPS, forKey: .videoFPS)
        try c.encode(mergeSize, forKey: .mergeSize)
        try c.encode(patchSize, forKey: .patchSize)
        try c.encode(temporalPatchSize, forKey: .temporalPatchSize)
    }
}

public struct Qwen4VLProcessor: UserInputProcessor {
    private let config: Qwen4VLProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: Qwen4VLProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private static func defaultVisionTokenBudgetPixels(factor: Int, ceiling: Int) -> Int {
        let (squared, squaredOverflow) = factor.multipliedReportingOverflow(by: factor)
        guard !squaredOverflow else { return ceiling }
        let (budget, budgetOverflow) = squared.multipliedReportingOverflow(by: 1280)
        guard !budgetOverflow else { return ceiling }
        return min(ceiling, budget)
    }

    private func preprocessFrame(_ image: CIImage, resizedSize: CGSize) -> MLXArray {
        let resampled = MediaProcessing.resampleBicubic(
            MediaProcessing.inSRGBToneCurveSpace(image), to: resizedSize)
        let normalized = MediaProcessing.normalize(
            resampled, mean: config.imageMeanTuple, std: config.imageStdTuple)
        return MediaProcessing.asMLXArray(normalized)
    }

    public func preprocess(images: [CIImage], processing: UserInput.Processing?) throws -> (
        MLXArray, THW
    ) {
        let processed = images.map { MediaProcessing.apply($0, processing: processing) }
        guard let first = processed.first else {
            throw VLMError.imageProcessingFailure("No image provided")
        }

        let extent = first.extent.size
        let factor = config.patchSize * config.mergeSize
        let maxPixels =
            processing?.maxPixels
            ?? Self.defaultVisionTokenBudgetPixels(factor: factor, ceiling: config.maxPixels)
        let (resizedHeight, resizedWidth) = try QwenVL.targetSize(
            height: Int(extent.height),
            width: Int(extent.width),
            factor: factor,
            minPixels: processing?.minPixels ?? config.minPixels,
            maxPixels: maxPixels)

        let targetSize = CGSize(width: resizedWidth, height: resizedHeight)
        let arrays = processed.map { preprocessFrame($0, resizedSize: targetSize) }
        return try QwenVL.patchify(
            images: arrays,
            mergeSize: config.mergeSize,
            patchSize: config.patchSize,
            temporalPatchSize: config.temporalPatchSize)
    }

    /// Midpoint timestamp in seconds for each temporal patch group (`2 fps` paired frames).
    static func videoGroupTimestamps(
        frameSeconds: [Double], temporalPatchSize: Int, defaultFPS: Double
    ) -> [Double] {
        guard temporalPatchSize > 0, !frameSeconds.isEmpty else { return [] }
        var times = frameSeconds
        let hasDistinctTimes =
            times.count > 1 && zip(times, times.dropFirst()).contains { $1 > $0 }
        if !hasDistinctTimes {
            let fps = defaultFPS > 0 ? defaultFPS : 2.0
            times = (0 ..< times.count).map { Double($0) / fps }
        }
        let remainder = times.count % temporalPatchSize
        if remainder != 0, let last = times.last {
            times.append(contentsOf: Array(repeating: last, count: temporalPatchSize - remainder))
        }
        return stride(from: 0, to: times.count, by: temporalPatchSize).map { first in
            (times[first] + times[first + temporalPatchSize - 1]) / 2.0
        }
    }

    static func replaceVideoPaddingTokens(
        in promptTokens: [Int],
        frames: [THW],
        groupTimestamps: [[Double]],
        mergeSize: Int,
        tokenizer: any Tokenizer
    ) throws -> [Int] {
        let placeholderTokens = tokenizer.encode(
            text: "<|vision_start|><|video_pad|><|vision_end|>")
        let placeholderRanges = promptTokens.ranges(of: placeholderTokens)
        guard placeholderRanges.count == frames.count, frames.count == groupTimestamps.count else {
            throw VLMError.processing(
                "Number of video placeholder tokens does not match number of videos")
        }
        let mergeLength = mergeSize * mergeSize
        let replacements = zip(frames, groupTimestamps).map { frame, timestamps -> [Int] in
            let frameSeqlen = (frame.h * frame.w) / mergeLength
            let pads = String(repeating: "<|video_pad|>", count: frameSeqlen)
            let expanded = (0 ..< frame.t).map { group in
                let seconds = group < timestamps.count ? timestamps[group] : Double(group)
                return String(
                    format: "<%.1f seconds>", locale: Locale(identifier: "en_US_POSIX"), seconds)
                    + "<|vision_start|>\(pads)<|vision_end|>"
            }.joined()
            return tokenizer.encode(text: expanded)
        }

        var result: [Int] = []
        var currentIndex = promptTokens.startIndex
        for (range, replacement) in zip(placeholderRanges, replacements) {
            result.append(contentsOf: promptTokens[currentIndex ..< range.lowerBound])
            result.append(contentsOf: replacement)
            currentIndex = range.upperBound
        }
        if currentIndex < promptTokens.endIndex {
            result.append(contentsOf: promptTokens[currentIndex...])
        }
        return result
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Qwen3VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages,
            tools: input.tools,
            additionalContext: input.additionalContext)

        if input.images.isEmpty, input.videos.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let imageFrames = try input.images.map {
                try preprocess(images: [$0.asCIImage()], processing: input.processing)
            }
            processedImage = .init(
                pixels: concatenated(imageFrames.map(\.0)),
                frames: imageFrames.map(\.1))
            if let frames = processedImage?.frames {
                promptTokens = try QwenVL.replacePaddingTokens(
                    in: promptTokens,
                    frames: frames,
                    paddingToken: "<|image_pad|>",
                    mergeSize: config.mergeSize,
                    tokenizer: tokenizer)
            }
        }

        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            var videoPatches: [(MLXArray, THW)] = []
            var allGroupTimestamps: [[Double]] = []
            let factor = config.patchSize * config.mergeSize

            for video in input.videos {
                var resizedSize: CGSize = .zero
                var frameSeconds: [Double] = []
                let sequence = try await MediaProcessing.asProcessedSequence(
                    video,
                    processing: input.processing.video,
                    targetFPS: { _ in config.videoFPS },
                    frameProcessing: { frame in
                        let processed = MediaProcessing.apply(
                            try frame.image.asCIImage(), processing: input.processing)
                        if resizedSize == .zero {
                            let size = processed.extent.size
                            let maxPixels =
                                input.processing.maxPixels
                                ?? Self.defaultVisionTokenBudgetPixels(
                                    factor: factor, ceiling: config.videoMaxPixels)
                            let (height, width) = try QwenVL.targetSize(
                                height: Int(size.height),
                                width: Int(size.width),
                                factor: factor,
                                minPixels: input.processing.minPixels ?? config.videoMinPixels,
                                maxPixels: maxPixels)
                            resizedSize = CGSize(width: width, height: height)
                        }
                        if frame.timeStamp.isNumeric && frame.timeStamp.isValid {
                            frameSeconds.append(frame.timeStamp.seconds)
                        } else {
                            frameSeconds.append(0)
                        }
                        let finalImage = MediaProcessing.normalize(
                            MediaProcessing.resampleBicubic(
                                MediaProcessing.inSRGBToneCurveSpace(processed), to: resizedSize),
                            mean: config.imageMeanTuple,
                            std: config.imageStdTuple)
                        return VideoFrame(image: .ciImage(finalImage), timeStamp: frame.timeStamp)
                    })

                let patchified = try QwenVL.patchify(
                    images: sequence.frames,
                    mergeSize: config.mergeSize,
                    patchSize: config.patchSize,
                    temporalPatchSize: config.temporalPatchSize)
                videoPatches.append(patchified)
                allGroupTimestamps.append(
                    Self.videoGroupTimestamps(
                        frameSeconds: frameSeconds,
                        temporalPatchSize: config.temporalPatchSize,
                        defaultFPS: config.videoFPS))
            }

            let frames = videoPatches.map(\.1)
            processedVideo = .init(
                pixels: concatenated(videoPatches.map(\.0)),
                frames: frames)
            promptTokens = try Self.replaceVideoPaddingTokens(
                in: promptTokens,
                frames: frames,
                groupTimestamps: allGroupTimestamps,
                mergeSize: config.mergeSize,
                tokenizer: tokenizer)
        }

        return LMInput(
            text: .init(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0)),
            image: processedImage,
            video: processedVideo)
    }
}

// MARK: - Multimodal Model

final class Qwen4VLLanguageModel: Module {
    @ModuleInfo(key: "model") var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ text: Qwen4ExpTextConfiguration) {
        _model.wrappedValue = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    func logits(_ hidden: MLXArray) -> MLXArray {
        model.projectLogits(hidden, lmHead: lmHead)
    }
}

final class Qwen4VisionStack: Module {
    @ModuleInfo(key: "vision_tower") var tower: Qwen3VLVision.VisionModel

    init(_ vision: Qwen4VisionConfiguration) {
        _tower.wrappedValue = Qwen3VLVision.VisionModel(vision.qwen3VLVisionConfiguration)
        super.init()
    }
}

public final class Qwen4VL: Module, VLMModel, KVCacheDimensionProvider {
    public let config: Qwen4VLConfiguration

    @ModuleInfo(key: "language_model") var languageModel: Qwen4VLLanguageModel
    @ModuleInfo(key: "vision_tower") private var visionTower: Qwen3VLVision.VisionModel?
    private let onDemandVision: OnDemandComponent<Qwen4VisionStack>?

    public var vocabularySize: Int { config.textConfiguration.text.vocabularySize }
    public var kvHeads: [Int] {
        let text = config.textConfiguration.text
        return Array(repeating: text.kvHeads, count: text.hiddenLayers)
    }
    public var kvCacheStart: KVCacheStart { .deferred }

    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }

    public init(_ config: Qwen4VLConfiguration) {
        self.config = config
        _languageModel.wrappedValue = Qwen4VLLanguageModel(config.textConfiguration.text)
        if let vision = config.visionConfiguration {
            _visionTower.wrappedValue = Qwen3VLVision.VisionModel(
                vision.qwen3VLVisionConfiguration)
            onDemandVision = OnDemandComponent(.vision) { Qwen4VisionStack(vision) }
        } else {
            onDemandVision = nil
        }
        Qwen4ExpIndexerKeyCache.register()
        super.init()
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.model.newCache(parameters: parameters)
    }

    func testingVisionTower() throws -> Qwen3VLVision.VisionModel {
        try vision()
    }

    private func vision() throws -> Qwen3VLVision.VisionModel {
        if let visionTower { return visionTower }
        guard let onDemandVision else {
            throw VLMError.imageProcessingFailure("Model configuration has no vision_config")
        }
        return try onDemandVision.load().tower
    }

    private func anchorCacheOffset(_ cache: [KVCache]) -> Int {
        let first = languageModel.model.firstAttention
        guard cache.indices.contains(first),
            let list = cache[first] as? CacheList
        else { return 0 }
        return list[0].offset
    }

    /// Expand `THW(t, h, w)` into `t` `(1, h, w)` blocks when the processor emitted one
    /// `<|vision_start|><|video_pad|>...<|vision_end|>` block per temporal patch group.
    private static func ropeVideoGrids(
        _ videoFrames: [THW]?, tokens: [Int], videoTokenId: Int
    ) -> [THW]? {
        guard let videoFrames, !videoFrames.isEmpty else { return nil }
        var runCount = 0
        var inVideo = false
        for id in tokens {
            if id == videoTokenId {
                if !inVideo {
                    runCount += 1
                    inVideo = true
                }
            } else {
                inVideo = false
            }
        }
        let expandedCount = videoFrames.reduce(0) { $0 + $1.t }
        if runCount == expandedCount && expandedCount != videoFrames.count {
            return videoFrames.flatMap { frame in
                Array(repeating: THW(1, frame.h, frame.w), count: frame.t)
            }
        }
        return videoFrames
    }

    private func mergedMediaEmbeddings(
        tokens: MLXArray, tokenIds: [Int], input: LMInput
    ) throws -> (embeddings: MLXArray, imageFrames: [THW]?, videoFrames: [THW]?) {
        let textEmbeds = languageModel.model.embedTokens(tokens)
        var pixelParts: [MLXArray] = []
        var allFrames: [THW] = []
        let imageFrames = input.image?.frames
        let videoFrames = input.video?.frames

        if let image = input.image {
            guard let frames = image.frames, !frames.isEmpty else {
                throw VLMError.processing("Qwen4 image input is missing frame grid metadata")
            }
            pixelParts.append(image.pixels)
            allFrames.append(contentsOf: frames)
        }
        if let video = input.video {
            guard let frames = video.frames, !frames.isEmpty else {
                throw VLMError.processing("Qwen4 video input is missing frame grid metadata")
            }
            pixelParts.append(video.pixels)
            allFrames.append(contentsOf: frames)
        }

        let placeholderIndices = tokenIds.indices.filter {
            tokenIds[$0] == config.imageTokenId || tokenIds[$0] == config.videoTokenId
        }
        guard !pixelParts.isEmpty else {
            guard placeholderIndices.isEmpty else {
                throw VLMError.processing("Qwen4 prompt has media tokens without pixel inputs")
            }
            return (textEmbeds, nil, nil)
        }

        let tower = try vision()
        let typedPixels = concatenated(pixelParts, axis: 0)
            .asType(tower.patchEmbed.proj.weight.dtype)
        let (visionHidden, _) = tower(typedPixels, gridTHW: allFrames)
        let features = visionHidden.asType(textEmbeds.dtype)
        guard placeholderIndices.count == features.dim(0) else {
            throw VLMError.processing(
                "Qwen4 media tokens (\(placeholderIndices.count)) do not match features (\(features.dim(0)))"
            )
        }

        let merged = textEmbeds
        merged[0..., MLXArray(placeholderIndices.map(Int32.init)), 0...] =
            features.expandedDimensions(axis: 0)
        return (merged, imageFrames, videoFrames)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.audio == nil else {
            throw VLMError.processing("Qwen4VL does not support audio input")
        }
        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        let batch = tokens.dim(0)
        let total = tokens.dim(1)
        let cacheOffset = anchorCacheOffset(cache)
        let positionOffset = try QwenVL.continuationAnchor(
            model: "Qwen4VL", key: qwen4RopeDeltasKey, cacheOffset: cacheOffset,
            batchSize: batch, state: state)

        let priorMedia = state?[qwen4HasMediaKey] ?? false
        let currentMedia = input.image != nil || input.video != nil

        // Pure text path: keep 1D RoPE and skip vision tower loading.
        if !currentMedia && !priorMedia && batch > 1 {
            let hidden = withPreparedCache(cache, lengths: input.text.sequenceLengths) {
                languageModel.model(tokens, cache: cache)
            }
            let logits = languageModel.logits(hidden[0..., (total - 1)..., 0...])
            prefill.progress?(total, total)
            return .logits(.init(logits: logits))
        }

        if !currentMedia && !priorMedia {
            let processed = try prefill.forEachChunk(total: total) { range in
                _ = languageModel.model(tokens[0..., range], cache: cache)
                asyncEval(cache)
            }
            if processed > 0 { eval(cache) }
            let hidden = languageModel.model(tokens[0..., processed...], cache: cache)
            let rest = hidden.dim(1)
            let logits = languageModel.logits(hidden[0..., (rest - 1)..., 0...])
            prefill.progress?(total, total)
            var resumeState = QwenVL.continuationResumeState(
                ropeDeltas: MLXArray([Int32(positionOffset)]),
                cacheOffset: cacheOffset,
                key: qwen4RopeDeltasKey)
            resumeState[qwen4HasMediaKey] = false
            return .logits(.init(logits: logits, state: resumeState))
        }

        guard batch == 1 else {
            throw VLMError.processing("Qwen4VL multimodal prefill supports batch size 1")
        }
        let tokenIds = tokens.reshaped(-1).asArray(Int.self)
        let (embeddings, imageFrames, videoFrames) = try mergedMediaEmbeddings(
            tokens: tokens, tokenIds: tokenIds, input: input)
        let mergeSize = config.visionConfiguration?.spatialMergeSize ?? 2
        let ropeVideos = Self.ropeVideoGrids(
            videoFrames, tokens: tokenIds, videoTokenId: config.videoTokenId)
        let (positionIds, ropeDeltas) = Qwen3VLLanguage.getRopeIndex(
            inputIds: tokens,
            imageGridTHW: imageFrames,
            videoGridTHW: ropeVideos,
            spatialMergeSize: mergeSize,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            visionStartTokenId: config.visionStartTokenId,
            attentionMask: input.text.mask,
            positionOffset: positionOffset)
        let tokens3D = positionIds.transposed(1, 2, 0)

        func chunkPositions(_ range: Range<Int>) -> Qwen4ExpPositions {
            let slice = tokens3D[0..., range, 0...]
            guard !currentMedia else { return Qwen4ExpPositions(tokens: slice) }
            return Qwen4ExpPositions(
                tokens: slice,
                textOffset: MLXArray([Int32(positionOffset + range.lowerBound)]))
        }

        let processed = try prefill.forEachChunk(total: total) { range in
            _ = languageModel.model(
                tokens[0..., range],
                cache: cache,
                inputEmbeddings: embeddings[0..., range, 0...],
                positions: chunkPositions(range))
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }

        let hidden = languageModel.model(
            tokens[0..., processed...],
            cache: cache,
            inputEmbeddings: embeddings[0..., processed..., 0...],
            positions: chunkPositions(processed ..< total))
        let rest = hidden.dim(1)
        let logits = languageModel.logits(hidden[0..., (rest - 1)..., 0...])
        prefill.progress?(total, total)

        var resumeState = QwenVL.continuationResumeState(
            ropeDeltas: ropeDeltas, cacheOffset: cacheOffset, key: qwen4RopeDeltasKey)
        resumeState[qwen4HasMediaKey] = true
        return .logits(.init(logits: logits, state: resumeState))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel.logits(languageModel.model(inputs, cache: cache))
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let tokens = input.tokens
        let cacheOffset = cache.map(anchorCacheOffset) ?? 0
        precondition(
            cacheOffset == 0 || state?[qwen4RopeDeltasKey] != nil,
            "Qwen4VL cannot continue a warm prompt cache without \(qwen4RopeDeltasKey.id)")

        guard state?[qwen4HasMediaKey] == true,
            let ropeDeltas = state?[qwen4RopeDeltasKey]
        else {
            return LMOutput(
                logits: languageModel.logits(languageModel.model(tokens, cache: cache)),
                state: state)
        }

        let kvCache = (cache?[languageModel.model.firstAttention] as? CacheList)?[0]
        let batch = tokens.dim(0)
        let length = tokens.dim(1)
        let offsets: MLXArray
        switch kvCache?.ropeOffset {
        case .batch(let rows): offsets = rows.asType(.int32).reshaped(-1)
        case .scalar(let offset): offsets = MLXArray(Int32(offset)).reshaped(1)
        case nil: offsets = MLXArray(Int32(0)).reshaped(1)
        }
        let start = offsets + ropeDeltas.asType(.int32).reshaped(-1)
        let steps = MLXArray(Int32(0) ..< Int32(length))[.newAxis, 0...]
        let pos2D = broadcast(start[0..., .newAxis] + steps, to: [batch, length])
        let tokens3D = broadcast(pos2D[.ellipsis, .newAxis], to: [batch, length, 3])
        let positions = Qwen4ExpPositions(tokens: tokens3D, textOffset: start)

        let hidden = languageModel.model(tokens, cache: cache, positions: positions)
        return LMOutput(logits: languageModel.logits(hidden), state: state)
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen4ExpCheckpoint.excludedVLMNamespaces
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var prepared = try Qwen4ExpCheckpoint.prepare(
            checkpoint,
            model: languageModel.model,
            configuration: config.textConfiguration.text,
            languageModelPrefix: "language_model.",
            keepVision: true)

        if let vision = config.visionConfiguration {
            var weights = prepared.weights
            for key in weights.keys.sorted() where key.hasPrefix("vision_tower.") {
                if key.contains("position_ids") {
                    weights[key] = nil
                    continue
                }
                guard key.hasSuffix("patch_embed.proj.weight"), let value = weights[key] else {
                    continue
                }
                if value.ndim == 2 {
                    // mlx-lm flattens PatchEmbed as (out, C * T * H * W); Conv3d takes (out, T, H, W, C).
                    weights[key] = value.reshaped(
                        value.dim(0),
                        vision.inChannels,
                        vision.temporalPatchSize,
                        vision.patchSize,
                        vision.patchSize
                    ).transposed(0, 2, 3, 4, 1)
                } else if value.ndim == 5, value.dim(-1) != vision.inChannels {
                    weights[key] = value.transposed(0, 2, 3, 4, 1)
                }
            }
            prepared.weights = weights
        }
        return prepared
    }
}

extension Qwen4VL: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Qwen4VL: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        [
            .vision: [
                CheckpointComponent(
                    name: "vision_tower",
                    namespaces: ["vision_tower", "model.vision_tower", "visual", "model.visual"],
                    destination: "vision_tower")
            ]
        ]
    }

    public var onDemandComponents: [AnyOnDemandComponent] {
        onDemandVision.map { [$0] } ?? []
    }
}

extension Qwen4VL: PreparedInputSplitting {
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard let mergeSize = config.visionConfiguration?.spatialMergeSize else { return nil }
        return QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: mergeSize)
    }
}

extension Qwen4VL: ModelStateRewinding {
    public func rewoundState(
        _ state: LMOutput.State, keeping prefix: [Int], dropping dropped: [Int]
    ) -> LMOutput.State? {
        guard
            var rewound = QwenVL.rewoundState(
                state, keeping: prefix, dropping: dropped,
                imageTokenId: config.imageTokenId, videoTokenId: config.videoTokenId,
                key: qwen4RopeDeltasKey)
        else { return nil }
        let prefixHasMedia = prefix.contains {
            $0 == config.imageTokenId || $0 == config.videoTokenId
        }
        rewound[qwen4HasMediaKey] = prefixHasMedia
        return rewound
    }
}
