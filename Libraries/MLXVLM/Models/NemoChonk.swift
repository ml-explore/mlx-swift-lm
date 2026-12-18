import CoreImage
import Foundation
import MLX
import MLXLLM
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

final class NemoChonkVLM: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_tower") private var vision: PixtralVision.PixtralVisionModelInner
    @ModuleInfo(key: "multi_modal_projector") private var projector: NanoProjector
    @ModuleInfo(key: "language_model") private var language: NemoChonkModel
    private let config: NanoVision
    private let checkpoint: NemoChonkCheckpoint

    init(data: Data) throws {
        let config = try NanoVision.load(data)
        let checkpoint = try NemoChonkCheckpoint(data: data)
        self.config = config
        self.checkpoint = checkpoint
        _vision.wrappedValue = PixtralVision.PixtralVisionModelInner(config.visionConfig)
        _projector.wrappedValue = NanoProjector(config.visionConfig.hiddenSize, text: checkpoint)
        _language.wrappedValue = NemoChonkModel(checkpoint.language)
    }

    var loraLayers: [Module] { language.loraLayers }
    var kvHeads: [Int] { language.kvHeads }
    var kvCacheStart: KVCacheStart { .deferred }
    var excludedCheckpointNamespaces: [String] { ["language_model.mtp"] }

    func prepareCheckpoint(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpoint.prepare(source)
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
        guard let image = input.image else {
            return try language.prepare(
                LMInput(tokens: ids.reshaped(-1)), cache: cache, state: state,
                prefill: prefill)
        }
        guard let frames = image.frames, !frames.isEmpty, image.pixels.ndim == 2,
            image.pixels.dim(1) == 3
        else { throw VLMError.processing("Expected one prompt and RGB image frames.") }
        let positions = ids.asArray(Int32.self).enumerated().compactMap { i, id in
            id == Int32(config.imageTokenIndex) ? Int32(i) : nil
        }
        let patch = config.visionConfig.patchSize
        let edge = config.visionConfig.imageSize
        var offset = 0
        var features = [MLXArray]()
        for frame in frames {
            let h = frame.h
            let w = frame.w
            guard (1 ... edge).contains(h), (1 ... edge).contains(w),
                h % (patch * 2) == 0, w % (patch * 2) == 0, offset + h * w <= image.pixels.dim(0)
            else { throw VLMError.processing("Invalid Mistral 5 image grid.") }
            let pixels = image.pixels[offset ..< (offset + h * w)].reshaped(1, h, w, 3)
            let patches = vision(pixels, singleImage: true).0
            features.append(projector(patches, height: h / patch, width: w / patch))
            offset += h * w
        }
        guard offset == image.pixels.dim(0),
            positions.count == features.reduce(0, { $0 + $1.dim(0) })
        else {
            throw VLMError.processing("Image features and prompt placeholders do not match.")
        }
        let embeddings = language.embed(ids.reshaped(1, -1))
        embeddings[0, MLXArray(positions), 0...] = concatenated(features, axis: 0).asType(
            embeddings.dtype)
        let processed = try prefill.forEachChunk(total: ids.size) { range in
            _ = language.prefill(embeddings[0..., range, 0...], cache: cache)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let logits = language.prefill(embeddings[0..., processed..., 0...], cache: cache)
        prefill.progress?(ids.size, ids.size)
        return .logits(.init(logits: logits))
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
        guard input.videos.isEmpty else {
            throw VLMError.processing("Mistral 5 accepts images only.")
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
