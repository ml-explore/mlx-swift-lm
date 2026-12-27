// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/cohere2

// MARK: - Attention

final class Cohere2Attention: Module {

    let heads: Int
    let kvHeads: Int
    let scale: Float
    let usesSlidingWindow: Bool

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: RoPE

    init(_ args: Cohere2Configuration, usesSlidingWindow: Bool) {
        self.heads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.scale = pow(Float(args.headDim), -0.5)
        self.usesSlidingWindow = usesSlidingWindow

        let dim = args.hiddenSize
        let headDim = args.headDim
        self._wq.wrappedValue = Linear(dim, heads * headDim, bias: args.attentionBias)
        self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attentionBias)
        self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attentionBias)
        self._wo.wrappedValue = Linear(heads * headDim, dim, bias: args.attentionBias)
        self.rope = RoPE(dimensions: headDim, traditional: true, base: args.ropeTheta)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x).reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
        var keys = wk(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        // Full-attention layers have no positional encoding.
        if usesSlidingWindow {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        // Attention can overflow in float16.
        let dtype = queries.dtype
        let output = attentionWithCacheUpdate(
            queries: dtype == .float16 ? queries.asType(.float32) : queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .asType(dtype)
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

// MARK: - Transformer Block

final class Cohere2TransformerBlock: Module {

    @ModuleInfo(key: "self_attn") var attention: Cohere2Attention
    let mlp: CohereMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: LayerNorm

    init(_ args: Cohere2Configuration, usesSlidingWindow: Bool) {
        self._attention.wrappedValue = Cohere2Attention(args, usesSlidingWindow: usesSlidingWindow)
        self.mlp = CohereMLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        self._inputLayerNorm.wrappedValue = LayerNorm(
            dimensions: args.hiddenSize, eps: args.layerNormEps, bias: args.layerNormBias)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = inputLayerNorm(x)
        return attention(h, mask: mask, cache: cache) + mlp(h) + x
    }
}

// MARK: - Model

public final class Cohere2ModelInner: Module {

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Cohere2TransformerBlock]
    let norm: LayerNorm
    let slidingWindow: Int
    let fullIndex: Int?

    init(_ args: Cohere2Configuration) {
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        let usesSlidingWindow = args.usesSlidingWindow
        self.layers = usesSlidingWindow.map {
            Cohere2TransformerBlock(args, usesSlidingWindow: $0)
        }
        self.norm = LayerNorm(
            dimensions: args.hiddenSize, eps: args.layerNormEps, bias: args.layerNormBias)
        self.slidingWindow = args.slidingWindow
        self.fullIndex = usesSlidingWindow.firstIndex(of: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)

        let fullMask = createAttentionMask(h: h, cache: fullIndex.flatMap { cache?[$0] })
        let slidingMask = createAttentionMask(
            h: h, cache: cache?.first, windowSize: slidingWindow)

        for (i, layer) in layers.enumerated() {
            let mask = layer.attention.usesSlidingWindow ? slidingMask : fullMask
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return norm(h)
    }
}

public final class Cohere2Model: Module, LLMModel, KVCacheDimensionProvider {

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .compressed(headDim: args.headDim) }

    public let model: Cohere2ModelInner
    let args: Cohere2Configuration

    public init(_ args: Cohere2Configuration) {
        self.vocabularySize = args.vocabularySize
        self.kvHeads = Array(repeating: args.kvHeads, count: args.hiddenLayers)
        self.args = args
        self.model = Cohere2ModelInner(args)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model.embedTokens.asLinear(model(inputs, cache: cache)) * args.logitScale
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let logits = nextTokenVocabularyProjection(
            model(input.tokens, cache: cache), head: nil, embedding: model.embedTokens)
        return .init(logits: logits * args.logitScale)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try args.usesSlidingWindow.map {
            try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: args.slidingWindow,
                usesSlidingWindow: $0, start: kvCacheStart)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        filterLMHeadWeights(from: weights, tiedWordEmbeddings: true)
    }
}

// MARK: - Configuration

public struct Cohere2Configuration: Codable, Sendable {

    var hiddenSize = 4096
    var headDim = 128
    var hiddenLayers = 32
    var intermediateSize = 14336
    var attentionHeads = 32
    var kvHeads = 8
    var ropeTheta: Float = 50_000
    var vocabularySize = 256_000
    var layerNormEps: Float = 1e-5
    var logitScale: Float = 0.0625
    var attentionBias = false
    var layerNormBias = false
    var slidingWindow = 4096
    var slidingWindowPattern = 4

    /// One entry per layer. The last layer of each pattern uses full attention.
    var usesSlidingWindow: [Bool] {
        (1 ... hiddenLayers).map { !$0.isMultiple(of: slidingWindowPattern) }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case headDim = "head_dim"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case vocabularySize = "vocab_size"
        case layerNormEps = "layer_norm_eps"
        case logitScale = "logit_scale"
        case attentionBias = "attention_bias"
        case layerNormBias = "layer_norm_bias"
        case slidingWindow = "sliding_window"
        case slidingWindowPattern = "sliding_window_pattern"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? headDim
        hiddenLayers = try c.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? hiddenLayers
        intermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
        attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? attentionHeads
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? kvHeads
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? ropeTheta
        vocabularySize = try c.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? vocabularySize
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? layerNormEps
        logitScale = try c.decodeIfPresent(Float.self, forKey: .logitScale) ?? logitScale
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? attentionBias
        layerNormBias = try c.decodeIfPresent(Bool.self, forKey: .layerNormBias) ?? layerNormBias
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? slidingWindow
        slidingWindowPattern =
            try c.decodeIfPresent(Int.self, forKey: .slidingWindowPattern) ?? slidingWindowPattern
    }
}

extension Cohere2Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let sizes = [
            hiddenSize, headDim, hiddenLayers, intermediateSize, attentionHeads, kvHeads,
            vocabularySize, slidingWindow, slidingWindowPattern,
        ]
        guard sizes.allSatisfy({ $0 > 0 }) else {
            throw ModelFactoryError.invalidConfiguration(
                "Cohere2 dimensions, layer and head counts and sliding window must be positive.")
        }
        guard headDim * attentionHeads == hiddenSize else {
            throw ModelFactoryError.invalidConfiguration(
                "Cohere2 hidden_size must equal head_dim * num_attention_heads.")
        }
        guard attentionHeads.isMultiple(of: kvHeads) else {
            throw ModelFactoryError.invalidConfiguration(
                "Cohere2 num_attention_heads must be a multiple of num_key_value_heads.")
        }
        guard headDim.isMultiple(of: 2) else {
            throw ModelFactoryError.invalidConfiguration("Cohere2 head_dim must be even for RoPE.")
        }
    }
}

// MARK: - LoRA

extension Cohere2Model: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
