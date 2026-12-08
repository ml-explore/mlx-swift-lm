// Copyright © 2026 Apple Inc.
//
// Qwen4 MoE with image and video input: the Qwen4Exp language model (MLXLMCommon
// `Models/Qwen4Exp.swift`) with the Qwen3.5 vision tower, as in transformers'
// `Qwen4ExpForConditionalGeneration` and ml-explore/mlx-lm#2141 (9e1accb7).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4MoEConfiguration: Decodable, Sendable {
    let text: Qwen4ExpConfiguration
    let vision: Qwen3VLConfiguration.VisionConfiguration
    let imageTokenId: Int
    let videoTokenId: Int
    let visionStartTokenId: Int

    enum CodingKeys: String, CodingKey {
        case vision = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try Qwen4ExpConfiguration(from: decoder)
        vision = try c.decode(Qwen3VLConfiguration.VisionConfiguration.self, forKey: .vision)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId =
            try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
    }
}

extension Qwen4MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try text.validateModelConfiguration()
        let vocabulary = text.text.vocabularySize
        guard vision.outHiddenSize == text.text.hiddenSize,
            vision.deepstackVisualIndexes.isEmpty,
            [imageTokenId, videoTokenId, visionStartTokenId].allSatisfy({
                (0 ..< vocabulary).contains($0)
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: the vision tower must output hidden_size rows without deepstack "
                    + "features, and the media tokens must be in the vocabulary")
        }
    }
}

/// The vision tower at the path it has in ``Qwen4MoE`` when it loads separately.
private final class Qwen4MoEVision: Module {
    @ModuleInfo(key: "vision_tower") var model: Qwen3VLVision.VisionModel

    init(_ config: Qwen4MoEConfiguration) {
        _model.wrappedValue = Qwen3VLVision.VisionModel(config.vision)
        super.init()
    }
}

public final class Qwen4MoE: Module, VLMModel, KVCacheDimensionProvider,
    InputOnlyEmbeddingsProviding
{
    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel?
    @ModuleInfo(key: "model") var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    let config: Qwen4MoEConfiguration
    private let onDemandVision: OnDemandComponent<Qwen4MoEVision>

    public var inputOnlyEmbeddings: [Embedding] {
        model.ngramTables + (lmHead == nil ? [] : [model.embedTokens])
    }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public init(_ config: Qwen4MoEConfiguration) {
        self.config = config
        let text = config.text.text
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.vision)
        _model.wrappedValue = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        onDemandVision = OnDemandComponent(.vision) { Qwen4MoEVision(config) }
        super.init()
    }

    public var loraLayers: [Module] { model.decoderLayers }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys
    /// and positions. Linear layers keep the deltanet and n-gram states.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Text continues one past the last position the cache keeps, so decoding needs no state.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs.ndim == 1 ? expandedDimensions(inputs, axis: 0) : inputs, cache: cache))
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: false)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        forward(input, cache: cache, state: state, lastTokenOnly: true)
    }

    /// For an MTP drafter, every row's logits and the hyper-connection streams it reads.
    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        let tokens =
            input.tokens.ndim == 1 ? expandedDimensions(input.tokens, axis: 0) : input.tokens
        guard state?[mtpEmitFlagKey] == true else {
            let hidden = model(tokens, cache: cache)
            let projection: Module = lmHead ?? model.embedTokens
            return .init(
                logits: logits(
                    lastTokenOnly
                        ? quantizedVocabularyProjectionInput(hidden, projection: projection)
                        : hidden))
        }
        let (hidden, streams) = model.forward(
            tokens, cache: cache, checkpointAfter: state?[mtpCacheCheckpointIndexKey])
        return LMOutput(logits: logits(hidden), state: qwen4ExpMTPState(state, streams: streams))
    }

    private func vision() throws -> Qwen3VLVision.VisionModel {
        if let visionModel { return visionModel }
        return try onDemandVision.load().model
    }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.audio == nil else {
            throw VLMError.processing("Qwen4 MoE does not support audio input")
        }
        guard input.image != nil || input.video != nil else {
            let tokens = input.text.tokens
            if any((tokens .== config.imageTokenId) .|| (tokens .== config.videoTokenId))
                .item(Bool.self)
            {
                throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
            }
            // The iterator adds the batch axis to the tokens a text prompt leaves to it.
            var text = input.text
            if text.tokens.ndim == 2, text.tokens.dim(0) == 1 {
                text = LMInput.Text(tokens: text.tokens[0], mask: text.mask?[0])
            }
            return try prepareText(text, cache: cache, state: state, prefill: prefill)
        }

        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        guard tokens.dim(0) == 1, tokens.dim(1) > 0, input.text.masksNothing else {
            throw VLMError.processing("Qwen4 MoE takes one unpadded prompt with images or video")
        }

        // Each image and video row replaces one of its placeholder tokens, in order.
        let ids = tokens.asArray(Int.self)
        let embeddings = model.embedTokens(tokens)
        func insert(pixels: MLXArray?, frames: [THW]?, token: Int) throws {
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels, let frames else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
                }
                return
            }
            let vision = try vision()
            let (features, _) = vision(
                pixels.asType(vision.patchEmbed.proj.weight.dtype), gridTHW: frames)
            guard indices.count == features.dim(0) else {
                throw VLMError.processing(
                    "Qwen4 MoE prompt has \(indices.count) media tokens for "
                        + "\(features.dim(0)) media features")
            }
            embeddings[0, MLXArray(indices), 0...] = features.asType(embeddings.dtype)
        }
        try insert(
            pixels: input.image?.pixels, frames: input.image?.frames, token: config.imageTokenId)
        try insert(
            pixels: input.video?.pixels, frames: input.video?.frames, token: config.videoTokenId)

        // The (t, h, w) positions of the prompt, after the ones the cache holds.
        let (positionIds, _) = Qwen3VLLanguage.getRopeIndex(
            inputIds: tokens,
            imageGridTHW: input.image?.frames,
            videoGridTHW: input.video?.frames,
            spatialMergeSize: config.vision.spatialMergeSize,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            visionStartTokenId: config.visionStartTokenId,
            positionOffset: cache.isEmpty ? 0 : model.nextPosition(cache: cache))
        let positions = positionIds.transposed(1, 2, 0)

        let cache = cache.isEmpty ? nil : cache
        func forward(_ range: Range<Int>) -> MLXArray {
            model(
                tokens[0..., range], embeddings: embeddings[0..., range, 0...], cache: cache,
                positions: positions[0..., range, 0...])
        }
        // Without a cache, chunks would not see each other: one forward takes the prompt.
        let total = tokens.dim(1)
        var consumed = 0
        if let cache {
            consumed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                _ = forward(range)
                asyncEval(cache)
            }
            if consumed > 0 {
                eval(cache)
            }
        }
        let hidden = forward(consumed ..< total)
        let projection: Module = lmHead ?? model.embedTokens
        let logits = logits(quantizedVocabularyProjectionInput(hidden, projection: projection))
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits[0..., (-1)..., 0...]))
    }

    /// A text prompt, in chunks as an `LLMModel` prefills it.
    private func prepareText(
        _ text: LMInput.Text, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        var prefill = prefill
        // With an MTP drafter, the streams of every prompt row and the logits of the last.
        if state?[mtpEmitFlagKey] == true {
            if !cache.isEmpty, text.tokens.ndim == 1, text.masksNothing {
                let (hidden, streams) = try model.prefillStreams(
                    text.tokens[.newAxis], cache: cache, prefill: prefill)
                return .logits(
                    LMOutput(
                        logits: logits(hidden), state: qwen4ExpMTPState(state, streams: streams)))
            }
            // In one forward, so the drafter still reads the streams of every prompt row.
            prefill.chunking = .unchunked
        }
        let stepSize = prefill.resolvedStepSize()
        let total = text.tokens.size
        guard !cache.isEmpty, total > stepSize else { return .tokens(text) }

        var processed = 0
        try withPreparedCache(cache, lengths: text.sequenceLengths) {
            var state = state
            processed = try prefill.forEachChunk(
                total: total, reserving: prefill.chunking == .remainder ? stepSize : 1
            ) { range in
                let output = self(
                    text[.newAxis, range], cache: cache.isEmpty ? nil : cache, state: state)
                state = output.state
                asyncEval(cache)
            }
            if processed > 0 {
                eval(cache)
            }
        }
        return .tokens(text[processed...])
    }

    public var excludedCheckpointNamespaces: [String] {
        ["mtp", "model.mtp", "language_model.mtp"]
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try model.prepareCheckpoint(checkpoint, vision: true)
        // mlx-lm stores the Conv3d patch embedding as a Linear over (C, T, H, W).
        let patch = "vision_tower.patch_embed.proj.weight"
        if let weight = checkpoint.weights[patch], weight.ndim == 2 {
            let v = config.vision
            checkpoint.weights[patch] = weight.reshaped(
                weight.dim(0), v.inChannels, v.temporalPatchSize, v.patchSize, v.patchSize)
        }
        checkpoint.weights = Qwen3VLVision.VisionModel.sanitize(
            weights: checkpoint.weights, config: config.vision)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }
}

// MARK: - MTP

/// One verify step rewinds by its rejected draft: the recurrent caches keep a checkpoint.
extension Qwen4MoE: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

/// ``Qwen4MoE/prepare(_:cache:state:prefill:)`` collects the streams of every prompt chunk for an MTP drafter.
extension Qwen4MoE: MTPChunkedPromptPrefillModel {}

extension Qwen4MoE: Qwen4ExpMTPTarget {
    package var qwen4ExpModel: Qwen4ExpModelInner { model }
    package var qwen4ExpLMHead: Linear? { lmHead }
}

extension Qwen4MoE: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen4ExpModelInner.components
    }

    public var onDemandComponents: [AnyOnDemandComponent] { [onDemandVision] }
}

extension Qwen4MoE: PreparedInputSplitting {
    /// The vision tower is the Qwen3-VL one, which keeps each image to itself, so the
    /// split is the Qwen VL one over the placeholders the feature merge replaces.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.vision.spatialMergeSize)
    }
}

// MARK: - Chat conventions

// The template prompts Qwen3-Coder XML calls inside `<think>` turns. No hard-budget
// transition has been measured for this model.
extension Qwen4MoE {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}
