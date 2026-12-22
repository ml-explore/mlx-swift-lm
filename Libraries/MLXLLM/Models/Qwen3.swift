//
//  Qwen3.swift
//  LLM
//
//  Created by John Mai on 2025/4/28.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py

class Qwen3Attention: Module {
    let args: Qwen3Configuration
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    public init(_ args: Qwen3Configuration) {
        self.args = args

        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads

        let headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)

        _wq.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _wo.wrappedValue = Linear(heads * headDim, dim, bias: false)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        self.rope = initializeRope(
            dims: headDim,
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        // prepare the queries, keys and values for the attention computation
        queries = qNorm(queries.reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        // Apply RoPE positioning
        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        // Use the automatic attention router that handles both quantized and regular caches
        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

class Qwen3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    public init(dimensions: Int, hiddenDimensions: Int) {
        _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

class Qwen3TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Qwen3Attention
    let mlp: Qwen3MLP

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    public init(_ args: Qwen3Configuration) {
        _attention.wrappedValue = Qwen3Attention(args)
        self.mlp = Qwen3MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        r = mlp(postAttentionLayerNorm(h))
        let out = h + r
        return out
    }
}

public class Qwen3ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    fileprivate let layers: [Qwen3TransformerBlock]
    let norm: RMSNorm
    private let layerTypes: [Qwen3AttentionType]
    private let slidingWindow: Int?
    let pipeline: PipelineStage?

    public init(_ args: Qwen3Configuration, pipeline: PipelineStage? = nil) {
        precondition(args.vocabularySize > 0)
        if let pipeline {
            precondition(
                pipeline.layerCount == args.hiddenLayers,
                "The stage splits \(pipeline.layerCount) layers; the model has \(args.hiddenLayers)."
            )
        }

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        let layerTypes = pipeline.map { Array(args.layerTypes[$0.layers]) } ?? args.layerTypes
        self.layers = (0 ..< layerTypes.count)
            .map { _ in
                Qwen3TransformerBlock(args)
            }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self.layerTypes = layerTypes
        self.slidingWindow = args.slidingWindow
        self.pipeline = pipeline
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        forward(inputs, cache: cache, gather: true)
    }

    func forward(
        _ inputs: MLXArray, cache: [KVCache]?, gather: Bool, communicate: Bool = true,
        onLayer: ((MLXArray) -> Void)? = nil
    ) -> MLXArray {
        var h = embedTokens(inputs)

        let fullIndex = layerTypes.firstIndex(of: .fullAttention)
        let slidingIndex = layerTypes.firstIndex(of: .slidingAttention)
        let fullMask = createAttentionMask(h: h, cache: fullIndex.flatMap { cache?[$0] })
        let slidingMask =
            slidingIndex.map {
                createAttentionMask(h: h, cache: cache?[$0], windowSize: slidingWindow)
            } ?? fullMask

        if communicate, let pipeline { h = pipeline.receive(like: h) }

        for (i, layer) in layers.enumerated() {
            let mask = layerTypes[i] == .slidingAttention ? slidingMask : fullMask
            h = layer(h, mask: mask, cache: cache?[i])
            onLayer?(h)
        }

        if communicate, let pipeline { h = pipeline.send(h, gather: gather) }

        return gather ? norm(h) : h
    }
}

public class Qwen3Model: Module, LLMModel, KVCacheDimensionProvider, InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { lmHead == nil ? [] : [model.embedTokens] }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .compressed(headDim: configuration.headDim) }

    public let model: Qwen3ModelInner
    let configuration: Qwen3Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public convenience init(_ args: Qwen3Configuration) {
        self.init(args, pipeline: nil)
    }

    public init(_ args: Qwen3Configuration, pipeline: PipelineStage?) {
        let layerCount = pipeline?.layers.count ?? args.hiddenLayers
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< layerCount).map { _ in args.kvHeads }
        self.model = Qwen3ModelInner(args, pipeline: pipeline)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(hiddenStates(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        nextTokenLogits(input, cache: cache, state: state, onLayer: nil)
    }

    package func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?,
        onLayer: ((MLXArray) -> Void)?
    ) -> LMOutput {
        if let pipeline = model.pipeline {
            let hidden = model.forward(input.tokens, cache: cache, gather: false)
            return .init(
                logits: pipelineNextTokenLogits(
                    hidden, pipeline: pipeline, norm: model.norm, head: lmHead,
                    embedding: model.embedTokens))
        }
        var hidden = model.forward(input.tokens, cache: cache, gather: true, onLayer: onLayer)
        if lmHead == nil {
            hidden = quantizedVocabularyProjectionInput(hidden, projection: model.embedTokens)
        }
        return .init(logits: projectLogits(hidden))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = weights

        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        return weights
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        let cache = try configuration.makeCache(parameters: parameters)
        return model.pipeline.map { Array(cache[$0.layers]) } ?? cache
    }
}

extension Qwen3Model: HiddenStateLanguageModel {
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        lmHead?(hiddenStates) ?? model.embedTokens.asLinear(hiddenStates)
    }
}

extension Qwen3Model: LayerObservableLanguageModel {
    package func logits(of tokens: MLXArray, from hiddenStates: MLXArray) -> MLXArray {
        vocabularyProjection(
            model.norm(hiddenStates), of: tokens, head: lmHead, embedding: model.embedTokens)
    }
}

package enum Qwen3AttentionType: String, Codable, Sendable {
    case fullAttention = "full_attention"
    case slidingAttention = "sliding_attention"
}

public struct Qwen3Configuration: Codable, Sendable {
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var attentionHeads: Int
    var rmsNormEps: Float
    var vocabularySize: Int
    var kvHeads: Int
    var ropeTheta: Float = 1_000_000
    var headDim: Int
    var ropeScaling: [String: StringOrNumber]? = nil
    var tieWordEmbeddings = false
    var maxPositionEmbeddings: Int = 32768
    package var layerTypes: [Qwen3AttentionType]
    package var slidingWindow: Int?
    package var useSlidingWindow = false

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case tieWordEmbeddings = "tie_word_embeddings"
        case maxPositionEmbeddings = "max_position_embeddings"
        case layerTypes = "layer_types"
        case slidingWindow = "sliding_window"
        case useSlidingWindow = "use_sliding_window"
    }

    private enum LegacyCodingKeys: String, CodingKey {
        case maxWindowLayers = "max_window_layers"
    }

    public init(from decoder: Decoder) throws {
        // custom implementation to handle optional keys with required values
        let container: KeyedDecodingContainer<Qwen3Configuration.CodingKeys> =
            try decoder.container(
                keyedBy: Qwen3Configuration.CodingKeys.self)

        self.hiddenSize = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.hiddenSize)
        self.hiddenLayers = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.hiddenLayers)
        self.intermediateSize = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.intermediateSize)
        self.attentionHeads = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.attentionHeads)
        self.rmsNormEps = try container.decode(
            Float.self, forKey: Qwen3Configuration.CodingKeys.rmsNormEps)
        self.vocabularySize = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.vocabularySize)
        self.kvHeads = try container.decode(Int.self, forKey: Qwen3Configuration.CodingKeys.kvHeads)
        self.ropeTheta =
            try container.decodeIfPresent(
                Float.self, forKey: Qwen3Configuration.CodingKeys.ropeTheta)
            ?? 1_000_000
        self.headDim = try container.decode(
            Int.self, forKey: Qwen3Configuration.CodingKeys.headDim)
        self.ropeScaling = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: Qwen3Configuration.CodingKeys.ropeScaling)
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        let slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow)
        self.slidingWindow = slidingWindow
        self.useSlidingWindow =
            try container.decodeIfPresent(Bool.self, forKey: .useSlidingWindow) ?? false
        // Transformers semantics: `max_window_layers` counts the bottom full-attention layers,
        // and `use_sliding_window: false` disables the window on every layer.
        let declared: [Qwen3AttentionType]
        if let layerTypes = try container.decodeIfPresent(
            [Qwen3AttentionType].self, forKey: .layerTypes)
        {
            declared = layerTypes
        } else {
            let legacy = try decoder.container(keyedBy: LegacyCodingKeys.self)
            let maxWindowLayers =
                try legacy.decodeIfPresent(Int.self, forKey: .maxWindowLayers) ?? 28
            declared = (0 ..< hiddenLayers).map {
                slidingWindow != nil && $0 >= maxWindowLayers ? .slidingAttention : .fullAttention
            }
        }
        self.layerTypes = useSlidingWindow ? declared : declared.map { _ in .fullAttention }
        try validateModelConfiguration()
    }

    package func makeCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try layerTypes.map {
            try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: slidingWindow,
                usesSlidingWindow: $0 == .slidingAttention, start: .compressed(headDim: headDim))
        }
    }
}

extension Qwen3Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try validateRoPEConfiguration(ropeScaling, context: "Qwen3Configuration.rope_scaling")
        guard layerTypes.count == hiddenLayers else {
            throw ModelFactoryError.invalidConfiguration(
                "Qwen3 layer_types must contain one entry per hidden layer.")
        }
        if layerTypes.contains(.slidingAttention), slidingWindow.map({ $0 > 0 }) != true {
            throw ModelFactoryError.invalidConfiguration(
                "Qwen3 sliding_attention requires a positive sliding_window.")
        }
    }
}

// MARK: - Pipeline

extension Qwen3Model: PipelineParallelModel {
    public var pipelineStage: PipelineStage? { model.pipeline }

    public func prefillStep(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput.State? {
        _ = model.forward(input.tokens, cache: cache, gather: false)
        return nil
    }

    public func probeCache(_ input: LMInput.Text, cache: [KVCache]?) {
        _ = model.forward(input.tokens, cache: cache, gather: false, communicate: false)
    }

    public var excludedCheckpointNamespaces: [String] {
        model.pipeline?.excludedNamespaces(layerNamespace: "model.layers") ?? []
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return try model.pipeline?.localLayers(checkpoint, layerNamespace: "model.layers")
            ?? checkpoint
    }
}

// MARK: - LoRA

extension Qwen3Model: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension Qwen3Model {
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}
