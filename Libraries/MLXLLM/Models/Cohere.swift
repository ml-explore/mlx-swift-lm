import Foundation
import MLX
import MLXLMCommon
import MLXNN

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cohere.py

/// Normalizes over the head dimension, with a separate weight row for every head.
class CohereHeadNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float

    init(heads: Int, headDim: Int, eps: Float) {
        self.weight = MLXArray.ones([heads, headDim])
        self.eps = eps
    }

    /// - Parameter x: `[batch, length, heads, headDim]`
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        weight * MLXFast.layerNorm(x, eps: eps)
    }
}

class CohereAttention: Module {

    let args: CohereConfiguration
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    @ModuleInfo(key: "q_norm") var qNorm: CohereHeadNorm?
    @ModuleInfo(key: "k_norm") var kNorm: CohereHeadNorm?

    let rope: RoPE

    public init(_ args: CohereConfiguration) {
        self.args = args

        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads

        let headDim = args.hiddenSize / heads
        self.scale = pow(Float(headDim), -0.5)

        self._wq.wrappedValue = Linear(dim, heads * headDim, bias: false)
        self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        self._wo.wrappedValue = Linear(heads * headDim, dim, bias: false)

        if args.useQKNorm {
            self._qNorm.wrappedValue = CohereHeadNorm(
                heads: heads, headDim: headDim, eps: args.layerNormEps)
            self._kNorm.wrappedValue = CohereHeadNorm(
                heads: kvHeads, headDim: headDim, eps: args.layerNormEps)
        }

        self.rope = RoPE(
            dimensions: headDim, traditional: args.ropeTraditional, base: args.ropeTheta)
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        // prepare the queries, keys and values for the attention computation
        queries = queries.reshaped(B, L, args.attentionHeads, -1)
        keys = keys.reshaped(B, L, args.kvHeads, -1)
        if let qNorm, let kNorm {
            queries = qNorm(queries)
            keys = kNorm(keys)
        }
        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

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

class CohereMLP: Module, UnaryLayer {

    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    public init(dimensions: Int, hiddenDimensions: Int) {
        self._gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)

    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

class CohereTransformerBlock: Module {

    @ModuleInfo(key: "self_attn") var attention: CohereAttention
    let mlp: CohereMLP

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: LayerNorm

    public init(_ args: CohereConfiguration) {
        self._attention.wrappedValue = CohereAttention(args)
        self.mlp = CohereMLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        self._inputLayerNorm.wrappedValue = LayerNorm(
            dimensions: args.hiddenSize, eps: args.layerNormEps, bias: args.layerNormBias)

    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = inputLayerNorm(x)
        let attnH = attention(h, mask: mask, cache: cache)
        let ffH = mlp(h)
        return attnH + ffH + x
    }
}

public class CohereModelInner: Module {

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [CohereTransformerBlock]
    let norm: LayerNorm

    public init(_ args: CohereConfiguration) {
        precondition(args.vocabularySize > 0)

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        self.layers = (0 ..< args.hiddenLayers)
            .map { _ in
                CohereTransformerBlock(args)
            }
        self.norm = LayerNorm(
            dimensions: args.hiddenSize, eps: args.layerNormEps, bias: args.layerNormBias)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)

        let mask = createAttentionMask(h: h, cache: cache?.first)

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return norm(h)
    }
}

public class CohereModel: Module, LLMModel, KVCacheDimensionProvider {

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: CohereModelInner
    let logitScale: Float

    public init(_ args: CohereConfiguration) {
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = CohereModelInner(args)
        self.logitScale = args.logitScale
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var out = model(inputs, cache: cache)
        out = model.embedTokens.asLinear(out)
        out = out * self.logitScale
        return out
    }
}

public struct CohereConfiguration: Codable, Sendable {

    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var attentionHeads: Int
    var layerNormEps: Float
    var layerNormBias: Bool = false
    var useQKNorm: Bool = false
    var vocabularySize: Int
    var kvHeads: Int
    var ropeTheta: Float = 8000000.0
    var ropeTraditional: Bool = true
    var ropeScaling: [String: StringOrNumber]? = nil
    var logitScale: Float

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case vocabularySize = "vocab_size"
        case layerNormEps = "layer_norm_eps"
        case layerNormBias = "layer_norm_bias"
        case useQKNorm = "use_qk_norm"
        case logitScale = "logit_scale"
        case ropeTraditional = "rope_traditional"
        case ropeScaling = "rope_scaling"
    }

    public init(from decoder: Decoder) throws {
        // custom implementation to handle optional keys with required values
        let container: KeyedDecodingContainer<CohereConfiguration.CodingKeys> =
            try decoder.container(
                keyedBy: CohereConfiguration.CodingKeys.self)

        self.hiddenSize = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.hiddenSize)
        self.hiddenLayers = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.hiddenLayers)
        self.intermediateSize = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.intermediateSize)
        self.attentionHeads = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.attentionHeads)
        self.layerNormEps = try container.decode(
            Float.self, forKey: CohereConfiguration.CodingKeys.layerNormEps)
        self.layerNormBias =
            try container.decodeIfPresent(
                Bool.self, forKey: CohereConfiguration.CodingKeys.layerNormBias) ?? false
        self.useQKNorm =
            try container.decodeIfPresent(
                Bool.self, forKey: CohereConfiguration.CodingKeys.useQKNorm) ?? false
        self.vocabularySize = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.vocabularySize)
        self.kvHeads = try container.decode(
            Int.self, forKey: CohereConfiguration.CodingKeys.kvHeads)
        self.ropeTheta =
            try container.decodeIfPresent(
                Float.self, forKey: CohereConfiguration.CodingKeys.ropeTheta)
            ?? 8000000.0
        self.ropeScaling = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: CohereConfiguration.CodingKeys.ropeScaling)
        self.logitScale = try container.decode(
            Float.self, forKey: CohereConfiguration.CodingKeys.logitScale)
    }
}

// MARK: - LoRA

extension CohereModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
