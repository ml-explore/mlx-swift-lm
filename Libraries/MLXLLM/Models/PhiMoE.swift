import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/phimoe.py

public struct PhiMoEConfiguration: Codable, Sendable {
    var modelType: String = "phimoe"
    var vocabularySize: Int = 32064
    var hiddenSize: Int = 4096
    var intermediateSize: Int = 6400
    var hiddenLayers: Int = 32
    var attentionHeads: Int = 32
    var kvHeads: Int = 8
    var maxPositionEmbeddings: Int = 131072
    var originalMaxPositionEmbeddings: Int = 4096
    var rmsNormEps: Float = 1e-6
    var ropeScaling: RopeScalingWithFactorArrays?
    var numLocalExperts: Int = 16
    var numExpertsPerToken: Int = 2
    var ropeTheta: Float = 10000.0
    var routerJitterNoise: Float?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case originalMaxPositionEmbeddings = "original_max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeScaling = "rope_scaling"
        case numLocalExperts = "num_local_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case ropeTheta = "rope_theta"
        case routerJitterNoise = "router_jitter_noise"
    }
}

class PhiMoEAttention: Module {
    let args: PhiMoEConfiguration
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: SuScaledRoPE

    init(_ args: PhiMoEConfiguration) {
        self.args = args

        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads

        let headDim = args.hiddenSize / heads
        self.scale = pow(Float(headDim), -0.5)

        self._wq.wrappedValue = Linear(dim, heads * headDim, bias: true)
        self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: true)
        self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: true)
        self._wo.wrappedValue = Linear(heads * headDim, dim, bias: true)

        self.rope = SuScaledRoPE(
            dimensions: headDim,
            base: args.ropeTheta,
            maxPositionEmbeddings: args.maxPositionEmbeddings,
            originalMaxPositionEmbeddings: args.originalMaxPositionEmbeddings,
            shortFactor: args.ropeScaling?.shortFactor ?? [1.0],
            longFactor: args.ropeScaling?.longFactor ?? [1.0],
            shortMScale: args.ropeScaling?.shortMScale,
            longMScale: args.ropeScaling?.longMScale
        )
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        let queries = wq(x)
        let keys = wk(x)
        let values = wv(x)

        // Prepare the queries, keys and values for the attention computation
        var q = queries.reshaped(B, L, args.attentionHeads, -1).transposed(0, 2, 1, 3)
        var k = keys.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        let v = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        q = applyRotaryPosition(rope, to: q, offset: offset)
        k = applyRotaryPosition(rope, to: k, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: q,
            keys: k,
            values: v,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

/// The inference path of `sparsemixer` in transformers. Each expert is weighted by a softmax over
/// the gates close to the best one that is left, so the weights of a token need not add up to 1.
func phiMoESparseMixer(
    _ gates: MLXArray, topK: Int, jitter: Float
) -> (indices: MLXArray, scores: MLXArray) {
    let excluded = MLXArray(-Float.infinity).asType(gates.dtype)
    var remaining = gates
    var indices = [MLXArray]()
    var scores = [MLXArray]()
    for _ in 0 ..< topK {
        let top = remaining.max(axis: -1, keepDims: true)
        let index = stopGradient(argMax(remaining, axis: -1, keepDims: true))
        let distance = (top - gates) / maximum(abs(gates), top)
        let candidates = which(distance .> 2 * jitter, excluded, remaining)
        scores.append(
            takeAlong(softmax(candidates, axis: -1, precise: true), index, axis: -1))
        indices.append(index)
        remaining = putAlong(remaining, index, values: excluded, axis: -1)
    }
    return (concatenated(indices, axis: -1), concatenated(scores, axis: -1))
}

class PhiMoESparseMoeBlock: Module {
    let hiddenDim: Int
    let ffnDim: Int
    let numExperts: Int
    let topK: Int
    let routerJitterNoise: Float

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    init(_ args: PhiMoEConfiguration) {
        self.hiddenDim = args.hiddenSize
        self.ffnDim = args.intermediateSize
        self.numExperts = args.numLocalExperts
        self.topK = args.numExpertsPerToken
        self.routerJitterNoise = args.routerJitterNoise ?? 0.01

        self._gate.wrappedValue = Linear(hiddenDim, numExperts, bias: false)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: hiddenDim, hiddenDims: ffnDim, numExperts: numExperts)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (inds, scores) = phiMoESparseMixer(gate(x), topK: topK, jitter: routerJitterNoise)

        let y = switchMLP(x, inds)
        return weightedExpertSum(y, scores)
    }
}

class PhiMoEDecoderLayer: Module {
    let hiddenSize: Int

    @ModuleInfo(key: "self_attn") var selfAttn: PhiMoEAttention
    @ModuleInfo(key: "block_sparse_moe") var blockSparseMoe: PhiMoESparseMoeBlock
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: LayerNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: LayerNorm

    init(_ args: PhiMoEConfiguration) {
        self.hiddenSize = args.hiddenSize

        self._selfAttn.wrappedValue = PhiMoEAttention(args)
        self._blockSparseMoe.wrappedValue = PhiMoESparseMoeBlock(args)
        self._inputLayerNorm.wrappedValue = LayerNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = LayerNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var residual = x
        var hiddenStates = inputLayerNorm(x)
        hiddenStates = selfAttn(hiddenStates, mask: mask, cache: cache)
        hiddenStates = residual + hiddenStates

        residual = hiddenStates
        hiddenStates = postAttentionLayerNorm(hiddenStates)
        hiddenStates = blockSparseMoe(hiddenStates)
        hiddenStates = residual + hiddenStates

        return hiddenStates
    }
}

public class PhiMoEModelInner: Module {
    let args: PhiMoEConfiguration

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [PhiMoEDecoderLayer]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(_ args: PhiMoEConfiguration) {
        self.args = args

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0 ..< args.hiddenLayers).map { _ in PhiMoEDecoderLayer(args) }
        self._norm.wrappedValue = LayerNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)

        let mask = createAttentionMask(h: h, cache: cache?.first)

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return norm(h)
    }
}

public class PhiMoEModel: Module, LLMModel, KVCacheDimensionProvider, InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { [model.embedTokens] }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: PhiMoEModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ args: PhiMoEConfiguration) {
        self.vocabularySize = args.vocabularySize
        self.kvHeads = Array(repeating: args.kvHeads, count: args.hiddenLayers)
        self.model = PhiMoEModelInner(args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: true)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        return lmHead(out)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitizedWeights = weights
        if sanitizedWeights["model.layers.0.block_sparse_moe.experts.0.w1.weight"] == nil {
            return sanitizedWeights
        }

        for l in 0 ..< model.args.hiddenLayers {
            let prefix = "model.layers.\(l)"
            for (n, m) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
                for k in ["weight", "scales", "biases"] {
                    if sanitizedWeights["\(prefix).block_sparse_moe.experts.0.\(n).\(k)"] != nil {
                        let toJoin = (0 ..< model.args.numLocalExperts).map { e in
                            sanitizedWeights.removeValue(
                                forKey: "\(prefix).block_sparse_moe.experts.\(e).\(n).\(k)")!
                        }
                        sanitizedWeights["\(prefix).block_sparse_moe.switch_mlp.\(m).\(k)"] =
                            MLX.stacked(toJoin)
                    }
                }
            }
        }

        return sanitizedWeights
    }
}

// MARK: - LoRA

extension PhiMoEModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
