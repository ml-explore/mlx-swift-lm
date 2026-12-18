import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private struct NanoVision: Decodable {
    let visionConfig: PixtralVisionConfiguration
    let spatialMergeSize: Int
    let imageTokenIndex: Int
    let imageBreakTokenId: Int
    let imageEndTokenId: Int
    let projectorGeluTanhApproximate: Bool
    let addPreMmProjectorLayerNorm: Bool
    let adapterBias: Bool

    enum CodingKeys: String, CodingKey {
        case visionConfig = "vision_config"
        case spatialMergeSize = "spatial_merge_size"
        case imageTokenIndex = "image_token_index"
        case imageBreakTokenId = "image_break_token_id"
        case imageEndTokenId = "image_end_token_id"
        case projectorGeluTanhApproximate = "projector_gelu_tanh_approximate"
        case addPreMmProjectorLayerNorm = "add_pre_mm_projector_layer_norm"
        case adapterBias = "adapter_bias"
    }

    static func load(_ data: Data) throws -> Self {
        let args = try JSONDecoder().decode(Self.self, from: data)
        let v = args.visionConfig
        let ids = [args.imageTokenIndex, args.imageBreakTokenId, args.imageEndTokenId]
        guard Set(ids).count == 3, ids.allSatisfy({ $0 >= 0 && $0 <= Int32.max }),
            args.spatialMergeSize == 2, args.projectorGeluTanhApproximate,
            args.addPreMmProjectorLayerNorm, !args.adapterBias,
            v.modelType == "pixtral", v.numChannels == 3,
            v.numAttentionHeads > 0, v.hiddenSize > 0, v.headDim > 0, v.headDim % 4 == 0,
            v.hiddenSize == v.numAttentionHeads * v.headDim,
            v.numHiddenLayers > 0, v.intermediateSize > 0,
            v.patchSize > 0, v.patchSize <= 128, v.imageSize > 0,
            v.imageSize % (2 * v.patchSize) == 0, v.imageSize / v.patchSize <= 110
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Unsupported Mistral 5 vision configuration.")
        }
        return args
    }
}

private final class NanoMerger: Module {
    @ModuleInfo(key: "merging_layer") var merge: Linear
    init(_ width: Int) {
        _merge.wrappedValue = Linear(4 * width, width, bias: false)
    }

    func callAsFunction(_ patches: MLXArray, height: Int, width: Int) -> MLXArray {
        // Mistral unfolds each 2x2 region in channel-major order.
        let grid = patches.reshaped(height / 2, 2, width / 2, 2, -1)
        return merge(grid.transposed(0, 2, 4, 1, 3).reshaped(-1, 4 * patches.dim(-1)))
    }
}

private final class NanoProjector: Module {
    let norm: RMSNorm
    @ModuleInfo(key: "patch_merger") var merger: NanoMerger
    @ModuleInfo(key: "linear_1") var up: Linear
    @ModuleInfo(key: "linear_2") var down: Linear

    init(_ width: Int, text: NemoChonkCheckpoint) {
        norm = RMSNorm(dimensions: width, eps: text.epsilon)
        _merger.wrappedValue = NanoMerger(width)
        _up.wrappedValue = Linear(width, text.hiddenSize, bias: false)
        _down.wrappedValue = Linear(text.hiddenSize, text.hiddenSize, bias: false)
    }

    func callAsFunction(_ patches: MLXArray, height: Int, width: Int) -> MLXArray {
        down(geluApproximate(up(merger(norm(patches), height: height, width: width))))
    }
}

private final class NanoImageEncoder: Module {
    @ModuleInfo(key: "vision_tower") var tower: PixtralVision.PixtralVisionModelInner
    @ModuleInfo(key: "multi_modal_projector") var projector: NanoProjector

    init(_ config: PixtralVisionConfiguration, text: NemoChonkCheckpoint) {
        _tower.wrappedValue = PixtralVision.PixtralVisionModelInner(config)
        _projector.wrappedValue = NanoProjector(config.hiddenSize, text: text)
    }
}

final class NemoChonkVLM: Module, VLMModel, KVCacheDimensionProvider, ModelComponentsProviding,
    InputOnlyEmbeddingsProviding
{
    @ModuleInfo(key: "vision_tower") private var vision: PixtralVision.PixtralVisionModelInner?
    @ModuleInfo(key: "multi_modal_projector") private var projector: NanoProjector?
    private let onDemandVision: OnDemandComponent<NanoImageEncoder>
    @ModuleInfo(key: "language_model") fileprivate var language: NemoChonkModel
    private let config: NanoVision
    private let checkpoint: NemoChonkCheckpoint
    private var hasPredictionHead: Bool { language.predictionHead != nil }

    init(data: Data) throws {
        let config = try NanoVision.load(data)
        let checkpoint = try NemoChonkCheckpoint(data: data)
        self.config = config
        self.checkpoint = checkpoint
        let encoder = NanoImageEncoder(config.visionConfig, text: checkpoint)
        _vision.wrappedValue = encoder.tower
        _projector.wrappedValue = encoder.projector
        onDemandVision = OnDemandComponent(.vision) {
            NanoImageEncoder(config.visionConfig, text: checkpoint)
        }
        _language.wrappedValue = NemoChonkModel(
            checkpoint.language, withMTP: checkpoint.supportsMTP)
    }

    var modelComponents: [ModelComponent: [CheckpointComponent]] {
        [.vision: .modules("vision_tower", "multi_modal_projector")]
    }
    var onDemandComponents: [AnyOnDemandComponent] { [onDemandVision] }

    var inputOnlyEmbeddings: [Embedding] { language.inputOnlyEmbeddings }
    var loraLayers: [Module] { language.loraLayers }
    var kvHeads: [Int] { language.kvHeads }
    var kvCacheStart: KVCacheStart { .deferred }
    var excludedCheckpointNamespaces: [String] {
        checkpoint.supportsMTP ? [] : ["language_model.mtp"]
    }

    func prepareCheckpoint(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        // A deferred vision load has no language weights and must leave the head intact.
        let hasLanguageWeights = source.weights.keys.contains {
            $0.hasPrefix("language_model.model.")
        }
        let hasHeadWeights =
            checkpoint.supportsMTP
            && source.weights.keys.contains {
                $0.hasPrefix("language_model.mtp.")
            }
        if hasLanguageWeights, hasHeadWeights != hasPredictionHead {
            try update(
                modules: ModuleChildren(values: [
                    "language_model": .value(
                        NemoChonkModel(checkpoint.language, withMTP: hasHeadWeights))
                ]), verify: [])
        }
        return try checkpoint.prepare(source)
    }

    func prepare() throws { try language.prepare() }
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try language.newCache(parameters: parameters)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        language(inputs, cache: cache)
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let ids = input.text.tokens
        guard ids.ndim == 1 || (ids.ndim == 2 && ids.dim(0) == 1), ids.size > 0 else {
            throw VLMError.processing("Expected a single nonempty Mistral 5 prompt.")
        }
        guard input.video == nil, input.audio == nil else {
            throw VLMError.processing("Mistral 5 accepts text and images only.")
        }
        if let message = language.promptValidationError(input.text, cache: cache) {
            throw VLMError.processing(message)
        }
        let emit = state?[mtpEmitFlagKey] == true
        let tokens = ids.reshaped(1, -1)
        let shortText = input.image == nil && ids.size <= prefill.resolvedStepSize()
        if shortText && !emit {
            return .tokens(.init(tokens: ids.reshaped(-1), mask: input.text.mask?.reshaped(-1)))
        }
        let imageEmbeddings = try input.image.map { image in
            let embeddings = language.embed(tokens)
            try insert(image, into: embeddings, ids: ids)
            return embeddings
        }
        func forward(_ range: Range<Int>) -> MLXArray {
            let embeddings =
                imageEmbeddings?[0..., range, 0...] ?? language.embed(tokens[0..., range])
            return language.hidden(embeddings, cache: cache)
        }
        // Use the same prompt boundaries whether the drafter requests hidden states or not.
        var rows = [MLXArray]()
        let step = prefill.chunkLength(forChunking: ids.size) ?? ids.size
        let tail = (ids.size - 1) % step + 1
        let processed = try prefill.forEachChunk(
            total: ids.size, reserving: tail
        ) { range in
            let hidden = forward(range)
            if emit {
                rows.append(hidden)
                asyncEval(hidden)
            }
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let last = forward(processed ..< ids.size)
        prefill.progress?(ids.size, ids.size)
        var output = LMOutput.State()
        if emit {
            output[mtpLastHiddenStatesKey] =
                rows.isEmpty ? last : concatenated(rows + [last], axis: 1)
            output[mtpSharedKVSourceIndicesKey] = [:]
        }
        return .logits(
            .init(logits: language.logits(last[0..., (-1)..., 0...]), state: emit ? output : nil))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        guard state?[mtpEmitFlagKey] == true else {
            return .init(logits: language(input.tokens, cache: cache))
        }
        let hidden = language.hidden(
            language.embed(input.tokens), cache: cache,
            checkpoint: state?[mtpCacheCheckpointIndexKey] == 1)
        var output = LMOutput.State()
        output[mtpLastHiddenStatesKey] = hidden
        output[mtpSharedKVSourceIndicesKey] = [:]
        return .init(logits: language.logits(hidden), state: output)
    }

    private func insert(_ image: LMInput.ProcessedImage, into embeddings: MLXArray, ids: MLXArray)
        throws
    {
        guard let frames = image.frames, !frames.isEmpty, image.pixels.ndim == 2,
            image.pixels.dim(1) == 3
        else { throw VLMError.processing("Expected one prompt and RGB image frames.") }
        let positions = ids.asArray(Int32.self).enumerated().compactMap { i, id in
            id == Int32(config.imageTokenIndex) ? Int32(i) : nil
        }
        let patch = config.visionConfig.patchSize
        let edge = config.visionConfig.imageSize
        var offset = 0
        let encoder: (tower: PixtralVision.PixtralVisionModelInner, projector: NanoProjector)
        if let vision, let projector {
            encoder = (vision, projector)
        } else {
            let loaded = try onDemandVision.load()
            encoder = (loaded.tower, loaded.projector)
        }
        var features = [MLXArray]()
        for frame in frames {
            let h = frame.h
            let w = frame.w
            guard (1 ... edge).contains(h), (1 ... edge).contains(w),
                h % (patch * 2) == 0, w % (patch * 2) == 0, offset + h * w <= image.pixels.dim(0)
            else { throw VLMError.processing("Invalid Mistral 5 image grid.") }
            let pixels = image.pixels[offset ..< (offset + h * w)].reshaped(1, h, w, 3)
            let patches = encoder.tower(pixels, singleImage: true).0
            features.append(encoder.projector(patches, height: h / patch, width: w / patch))
            offset += h * w
        }
        guard offset == image.pixels.dim(0),
            positions.count == features.reduce(0, { $0 + $1.dim(0) })
        else {
            throw VLMError.processing("Image features and prompt placeholders do not match.")
        }
        embeddings[0, MLXArray(positions), 0...] = concatenated(features, axis: 0).asType(
            embeddings.dtype)
    }
}

/// Returns the prediction head only for compatible Mistral 5 Nano checkpoints.
public func nemoChonkDrafter(for model: any LanguageModel) -> (any StatefulMTPDrafterModel)? {
    guard let nano = model as? NemoChonkVLM, let head = nano.language.predictionHead else {
        return nil
    }
    return NemoChonkDrafter(language: nano.language, head: head)
}

extension NemoChonkVLM: SpeculativeCacheRewindModel, MTPChunkedPromptPrefillModel {
    var maximumNativeTargetCacheRewind: Int { 1 }
}

private final class NemoChonkDrafter: Module, StatefulMTPDrafterModel {
    private struct TargetWeights {
        let language: NemoChonkModel
        let head: NemoPredictionHead
    }

    // The target owns these weights. Keep the binding out of the drafter's parameter tree.
    private let weights: TargetWeights

    init(language: NemoChonkModel, head: NemoPredictionHead) {
        weights = TargetWeights(language: language, head: head)
    }

    var maximumBlockSize: Int? { 2 }
    var requiresSharedTargetKV: Bool { false }
    var requiresPromptPrefill: Bool { true }

    func validateCompatibility(with target: any LanguageModel) throws {
        guard let nano = target as? NemoChonkVLM, nano.language === weights.language,
            weights.language.predictionHead === weights.head
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Mistral 5 Nano", expected: "the same model with MTP weights",
                actual: String(describing: type(of: target)))
        }
    }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        var state = MTPDrafterState(cache: weights.language.draftCache(for: weights.head))
        if let prefill = parameters?.prefill {
            // The target owns the public progress callbacks.
            state.promptPrefill = .init(stepSize: prefill.stepSize, chunking: prefill.chunking)
        }
        return state
    }

    func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas: MLXArray?, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        // Pair each target output with its successor, including the first sampled token.
        let ids = normalizedMTPTokenBatch(promptTokens)
        let shifted = concatenated([ids[0..., 1...], normalizedMTPColumn(firstBonus)], axis: 1)
        // The iterator checks cancellation before storing the prepared state.
        guard
            let seed = try? weights.language.prefillPrediction(
                weights.head, tokens: shifted, hidden: targetHidden, cache: state.cache,
                prefill: state.promptPrefill,
                sampler: sampler)
        else { return }
        state.seedToken = seed
        state.nextPosition = shifted.dim(1)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        weights.language.predict(
            weights.head, tokens: normalizedMTPColumn(lastToken), hidden: lastHidden,
            cache: weights.language.draftCache(for: weights.head),
            sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        if let seed = state.seedToken {
            state.seedToken = nil
            return seed
        }
        state.nextPosition += 1
        return weights.language.predict(
            weights.head, tokens: normalizedMTPColumn(lastToken), hidden: lastHidden,
            cache: state.cache, sampler: sampler
        )
    }

    func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        // The head advances only over committed tokens, so its cache never needs a rewind.
        let final = normalizedMTPColumn(finalToken)
        let tokens = acceptedCount == 0 ? final : concatenated([draftTokens, final], axis: 1)
        state.seedToken = weights.language.predict(
            weights.head, tokens: tokens, hidden: targetHidden[0..., 0 ... acceptedCount, 0...],
            cache: state.cache, sampler: sampler)
        state.nextPosition += tokens.dim(1)
    }
}

struct NemoChonkProcessor: UserInputProcessor {
    private let config: NanoVision
    private let tokenizer: any Tokenizer

    init(data: Data, tokenizer: any Tokenizer) throws {
        config = try NanoVision.load(data)
        self.tokenizer = tokenizer
    }

    func prepare(input: UserInput) async throws -> LMInput {
        guard input.videos.isEmpty, input.audios.isEmpty else {
            throw VLMError.processing("Mistral 5 accepts text and images only.")
        }
        let messages = Mistral3MessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)
        guard !input.images.isEmpty else {
            return LMInput(tokens: MLXArray(prompt).reshaped(1, -1))
        }
        let token = config.imageTokenIndex
        guard prompt.count(where: { $0 == token }) == input.images.count else {
            throw VLMError.processing("Expected one [IMG] per image in the chat template.")
        }
        var tokens = [Int]()
        var frames = [THW]()
        var pixels = [MLXArray]()
        let stride = config.visionConfig.patchSize * config.spatialMergeSize
        for id in prompt {
            guard id == token else {
                tokens.append(id)
                continue
            }
            let raw = try input.images[frames.count].asCIImage()
            let image = MediaProcessing.apply(
                MediaProcessing.inSRGBToneCurveSpace(raw), processing: input.processing)
            let size = image.extent.size
            guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height > 0 else {
                throw VLMError.processing("Invalid image size.")
            }
            let scale = max(
                1, max(size.width, size.height) / CGFloat(config.visionConfig.imageSize))
            func fit(_ side: CGFloat) -> Int {
                let n = max(1, Int((side / scale).rounded(.toNearestOrEven)))
                return ((n - 1) / stride + 1) * stride
            }
            let w = fit(size.width)
            let h = fit(size.height)
            let resized = MediaProcessing.resampleBicubic(image, to: CGSize(width: w, height: h))
            let normalized = MediaProcessing.normalize(
                resized,
                mean: (0.48145466, 0.4578275, 0.40821073), std: (0.26862954, 0.26130258, 0.27577711)
            )
            pixels.append(
                MediaProcessing.asMLXArray(normalized).transposed(0, 2, 3, 1).reshaped(-1, 3))
            frames.append(THW(1, h, w))
            for row in 0 ..< (h / stride) {
                tokens.append(contentsOf: repeatElement(token, count: w / stride))
                tokens.append(
                    row + 1 == h / stride ? config.imageEndTokenId : config.imageBreakTokenId)
            }
        }
        return LMInput(
            text: .init(tokens: MLXArray(tokens).reshaped(1, -1)),
            image: .init(pixels: concatenated(pixels, axis: 0), frames: frames))
    }
}
