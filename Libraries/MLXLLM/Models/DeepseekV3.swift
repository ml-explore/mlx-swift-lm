// Copyright © 2025 Apple Inc.

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v3.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct DeepseekV3Configuration: Codable, Sendable {
    var vocabSize: Int
    var hiddenSize: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var numHiddenLayers: Int
    var numAttentionHeads: Int
    var numKeyValueHeads: Int
    var nSharedExperts: Int?
    var nRoutedExperts: Int?
    var routedScalingFactor: Float
    var kvLoraRank: Int
    var qLoraRank: Int
    var qkRopeHeadDim: Int
    var vHeadDim: Int
    var qkNopeHeadDim: Int
    var normTopkProb: Bool
    var nGroup: Int?
    var topkGroup: Int?
    var numExpertsPerTok: Int?
    var moeLayerFreq: Int
    var firstKDenseReplace: Int
    var maxPositionEmbeddings: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank"
        case qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias"
    }
}

private func yarnFindCorrectionDim(
    numRotations: Float, dim: Float, base: Float = 10000, maxPositionEmbeddings: Float = 2048
) -> Float {
    return (dim * log(maxPositionEmbeddings / (numRotations * 2 * Float.pi))) / (2 * log(base))
}

private func yarnFindCorrectionRange(
    lowRot: Float, highRot: Float, dim: Float, base: Float = 10000,
    maxPositionEmbeddings: Float = 2048
) -> (Float, Float) {
    let low = floor(
        yarnFindCorrectionDim(
            numRotations: lowRot, dim: dim, base: base, maxPositionEmbeddings: maxPositionEmbeddings
        ))
    let high = ceil(
        yarnFindCorrectionDim(
            numRotations: highRot, dim: dim, base: base,
            maxPositionEmbeddings: maxPositionEmbeddings))
    return (max(low, 0), min(high, dim - 1))
}

private func clippedSilu(_ x: MLXArray) -> MLXArray {
    clip(x * sigmoid(x), min: -100, max: 100)
}

/// Multi-head latent attention. The cache holds the compressed keys and values that all heads
/// share, not the per-head ones.
class DeepseekV3Attention: Module {
    /// Query length from which it is faster to expand the cached latents into per-head keys and
    /// values than to attend in the latent space. Measured with DeepSeek-V3 (128 heads) and
    /// GigaChat 3.1 (32 heads) shapes on M4 Max: the two cross between 128 and 256 queries at
    /// 1k, 4k and 16k cached tokens.
    static let expandedMinimumLength = 192

    var config: DeepseekV3Configuration
    var hiddenSize: Int
    var numHeads: Int
    var maxPositionEmbeddings: Int
    var ropeTheta: Float
    var qLoraRank: Int?
    var qkRopeHeadDim: Int
    var kvLoraRank: Int
    var vHeadDim: Int
    var qkNopeHeadDim: Int
    var qHeadDim: Int
    var scale: Float

    let rope: RoPELayer
    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: Module  // MultiLinear or QuantizedMultiLinear
    @ModuleInfo(key: "unembed_out") var unembedOut: Module  // MultiLinear or QuantizedMultiLinear

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.hiddenSize = config.hiddenSize
        self.numHeads = config.numAttentionHeads
        self.maxPositionEmbeddings = config.maxPositionEmbeddings
        self.ropeTheta = config.ropeTheta
        self.qLoraRank = config.qLoraRank
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.vHeadDim = config.vHeadDim
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qHeadDim = config.qkNopeHeadDim + config.qkRopeHeadDim

        self.scale = pow(Float(qHeadDim), -0.5)

        if let qLoraRank = qLoraRank {
            self._qAProj.wrappedValue = Linear(
                hiddenSize, qLoraRank, bias: config.attentionBias
            )
            self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLoraRank, eps: 1e-6)
            self._qBProj.wrappedValue = Linear(
                qLoraRank, numHeads * qHeadDim, bias: false
            )
        } else {
            self._qProj.wrappedValue = Linear(hiddenSize, numHeads * qHeadDim, bias: false)
        }

        self._kvAProjWithMqa.wrappedValue = Linear(
            hiddenSize,
            kvLoraRank + qkRopeHeadDim,
            bias: config.attentionBias
        )
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: 1e-6)
        self._embedQ.wrappedValue = MultiLinear(
            inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = MultiLinear(
            inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        self._oProj.wrappedValue = Linear(
            numHeads * vHeadDim, hiddenSize, bias: config.attentionBias)

        if let ropeScaling = config.ropeScaling {
            let mScaleAllDim = ropeScaling["mscale_all_dim"]?.asFloat() ?? 0.0
            if mScaleAllDim != 0 {
                let scalingFactor = ropeScaling["factor"]?.asFloat() ?? 1.0
                if scalingFactor > 1 {
                    let s = 0.1 * mScaleAllDim * log(scalingFactor) + 1.0
                    self.scale = self.scale * s * s
                }
            }
        }

        self.rope = initializeRope(
            dims: qkRopeHeadDim, base: ropeTheta, traditional: true,
            scalingConfig: config.ropeScaling, maxPositionEmbeddings: maxPositionEmbeddings)
    }

    /// Whether `cache` returns plain keys and values from ``KVCache/update(keys:values:)``.
    private func returnsPlainState(_ cache: KVCache) -> Bool {
        usesPlainAttentionCacheRoute(cache)
            && (!(cache is KVCacheAttentionProtocol) || cache is RotatingKVCache)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        var q: MLXArray
        if qLoraRank == nil {
            q = self.qProj!(x)
        } else {
            q = self.qBProj!(self.qALayerNorm!(self.qAProj!(x)))
        }

        q = q.reshaped(B, L, self.numHeads, self.qHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [qkNopeHeadDim], axis: -1)
        let qNope = splitQ[0]
        var qPe = splitQ[1]
        var compressedKv = self.kvAProjWithMqa(x)
        let splitCompressedKv = split(compressedKv, indices: [kvLoraRank], axis: -1)
        compressedKv = splitCompressedKv[0]
        var kPe = splitCompressedKv[1]
        kPe = kPe.reshaped(B, L, 1, self.qkRopeHeadDim).transposed(0, 2, 1, 3)
        let kvLatent = expandedDimensions(kvALayerNorm(compressedKv), axis: 1)

        let offset = cache?.ropeOffset
        qPe = applyRotaryPosition(rope, to: qPe, offset: offset)
        kPe = applyRotaryPosition(rope, to: kPe, offset: offset)

        let latentKeys = concatenated([kvLatent, kPe], axis: -1)
        let output: MLXArray
        if L >= Self.expandedMinimumLength, cache.map(returnsPlainState) ?? true {
            let (cachedKeys, latent) =
                cache?.update(keys: latentKeys, values: kvLatent) ?? (latentKeys, kvLatent)
            let cachedPe = cachedKeys[.ellipsis, kvLoraRank...]
            let keys = concatenated(
                [
                    callMultiLinear(embedQ, latent, transpose: false),
                    broadcast(cachedPe, to: [B, numHeads, cachedPe.dim(2), qkRopeHeadDim]),
                ], axis: -1)
            output = MLXFast.scaledDotProductAttention(
                queries: concatenated([qNope, qPe], axis: -1), keys: keys,
                values: callMultiLinear(unembedOut, latent), scale: scale, mask: mask)
        } else {
            output = callMultiLinear(
                unembedOut,
                attentionWithCacheUpdate(
                    queries: concatenated([callMultiLinear(embedQ, qNope), qPe], axis: -1),
                    keys: latentKeys,
                    values: kvLatent,
                    cache: cache,
                    scale: scale,
                    mask: mask
                ))
        }

        return self.oProj(output.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

class DeepseekV3MLP: Module, UnaryLayer {
    var config: DeepseekV3Configuration
    var hiddenSize: Int
    var intermediateSize: Int
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(config: DeepseekV3Configuration, hiddenSize: Int? = nil, intermediateSize: Int? = nil) {
        self.config = config
        self.hiddenSize = hiddenSize ?? config.hiddenSize
        self.intermediateSize = intermediateSize ?? config.intermediateSize
        self._gateProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(self.intermediateSize, self.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        self.downProj(swiGLU(self.gateProj(x), self.upProj(x)))
    }
}

class MoEGate: Module {
    var config: DeepseekV3Configuration
    var topK: Int?
    var normTopkProb: Bool
    var nRoutedExperts: Int?
    var routedScalingFactor: Float
    var nGroup: Int
    var topkGroup: Int?

    var weight: MLXArray
    var e_score_correction_bias: MLXArray

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.topK = config.numExpertsPerTok
        self.normTopkProb = config.normTopkProb
        self.nRoutedExperts = config.nRoutedExperts
        self.routedScalingFactor = config.routedScalingFactor
        self.nGroup = config.nGroup ?? 1
        self.topkGroup = config.topkGroup
        self.weight = zeros([self.nRoutedExperts ?? 1, config.hiddenSize])
        self.e_score_correction_bias = zeros([self.nRoutedExperts ?? 1])
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let (bsz, seqLen, _) = (x.dim(0), x.dim(1), x.dim(2))

        let hiddenStates = x.matmul(weight.T)
        // Score in float32, as mlx-lm does: next to a correction bias near 4,
        // bfloat16 scores collapse to a few distinct values and change the
        // selection.
        let originalScores = sigmoid(hiddenStates.asType(.float32))
        let scoresForChoice = originalScores + e_score_correction_bias.asType(.float32)
        let groupScores = scoresForChoice.reshaped(bsz, seqLen, self.nGroup, -1)
        let topKGroup = top(groupScores, k: 2, axis: -1).sum(axis: -1, keepDims: true)
        var k = nGroup - (topkGroup ?? 1)
        var groupIdx = argPartition(topKGroup, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
        groupIdx = broadcast(groupIdx, to: [bsz, seqLen, k, (nRoutedExperts ?? 1) / nGroup])
        var scores = putAlong(
            groupScores, stopGradient(groupIdx), values: MLXArray(0.0), axis: -2)
        scores = flattened(scores, start: -2, end: -1)

        // The correction bias only selects the experts; the routing weights
        // come from the uncorrected scores, as in mlx-lm.
        k = topK ?? 1
        let inds = argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        scores = takeAlong(originalScores, inds, axis: -1)
        if topK ?? 1 > 1, normTopkProb {
            let denominator = scores.sum(axis: -1, keepDims: true) + 1e-20
            scores = scores / denominator
        }
        scores = scores * routedScalingFactor

        // Return the weights in the activation dtype so the expert sum keeps it.
        return (inds, scores.asType(x.dtype))
    }
}

class DeepseekV3MoE: Module, UnaryLayer {
    var config: DeepseekV3Configuration
    var numExpertsPerTok: Int
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    var gate: MoEGate
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV3MLP?

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.numExpertsPerTok = config.numExpertsPerTok ?? 1

        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts ?? 1,
            activation: clippedSilu
        )

        self.gate = MoEGate(config: config)

        if let sharedExpertCount = config.nSharedExperts {
            let intermediateSize = config.moeIntermediateSize * sharedExpertCount
            self._sharedExperts.wrappedValue = DeepseekV3MLP(
                config: config, intermediateSize: intermediateSize)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, scores) = gate(x)
        var y = switchMLP(x, indices)
        // A float32 e_score_correction_bias makes the scores float32. Cast
        // back so the residual stream keeps the activation dtype.
        y = weightedExpertSum(y, scores).asType(y.dtype)

        if let shared = sharedExperts {
            y = y + shared(x)
        }
        return y
    }
}

class DeepseekV3DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DeepseekV3Attention
    var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(config: DeepseekV3Configuration, layerIdx: Int) {
        self._selfAttn.wrappedValue = DeepseekV3Attention(config: config)

        if config.nRoutedExperts != nil,
            layerIdx >= config.firstKDenseReplace,
            layerIdx % config.moeLayerFreq == 0
        {
            self.mlp = DeepseekV3MoE(config: config)
        } else {
            self.mlp = DeepseekV3MLP(config: config)
        }

        self._inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let r = selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        let r2 = mlp(postAttentionLayerNorm(h))
        return h + r2
    }
}

public class DeepseekV3ModelInner: Module {
    var config: DeepseekV3Configuration
    var vocabSize: Int
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    var layers: [DeepseekV3DecoderLayer]
    var startIdx: Int
    var endIdx: Int
    var numLayers: Int
    @ModuleInfo(key: "norm") var norm: RMSNorm
    var pipelineRank: Int
    var pipelineSize: Int

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.vocabSize = config.vocabSize
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.numHiddenLayers).map {
            DeepseekV3DecoderLayer(config: config, layerIdx: $0)
        }
        self.startIdx = 0
        self.endIdx = layers.count
        self.numLayers = endIdx
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.pipelineRank = 0
        self.pipelineSize = 1
    }

    func callAsFunction(_ x: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(x)

        let attentionMask = createAttentionMask(h: h, cache: cache?.first)

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: attentionMask, cache: cache?[i])
        }

        return norm(h)
    }
}

public class DeepseekV3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public var kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    var args: DeepseekV3Configuration
    public var model: DeepseekV3ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ args: DeepseekV3Configuration) {
        self.args = args
        self.kvHeads = Array(repeating: args.numKeyValueHeads, count: args.numHiddenLayers)
        self.model = DeepseekV3ModelInner(config: args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        let out = model(inputs, cache: cache)
        return lmHead(out)
    }

    private func isMultiTokenPredictionLayer(_ key: String) -> Bool {
        let components = key.split(separator: ".", maxSplits: 3)
        guard components.count >= 3,
            components[0] == "model", components[1] == "layers",
            let layerIndex = Int(components[2])
        else { return false }

        return layerIndex >= args.numHiddenLayers
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        for l in 0 ..< args.numHiddenLayers {
            splitKVProjection(attention: "model.layers.\(l).self_attn", in: &checkpoint)
        }
        return checkpoint
    }

    /// Splits `kv_b_proj` into `embed_q` and `unembed_out`, the names mlx-lm converts to.
    ///
    /// The two are quantized along other axes than `kv_b_proj`, so a quantized projection is
    /// quantized a second time. That uses 8 bits to add next to no error to the first one.
    private func splitKVProjection(attention: String, in checkpoint: inout ModelCheckpoint) {
        let name = "\(attention).kv_b_proj"
        guard var weight = checkpoint.weights["\(name).weight"] else { return }
        let headDim = args.qkNopeHeadDim + args.vHeadDim
        let shape = [args.numAttentionHeads * headDim, args.kvLoraRank]

        // An incomplete or misshaped projection keeps its name, and the loader reports it.
        var quantization: BaseConfiguration.Quantization?
        if let scales = checkpoint.weights["\(name).scales"] {
            let biases = checkpoint.weights["\(name).biases"]
            guard let stored = checkpoint.perLayerQuantization?.quantization(layer: name),
                weight.dtype == .uint32, weight.ndim == 2, weight.dim(0) == shape[0],
                weight.dim(1) * 32 == shape[1] * stored.bits,
                scales.ndim == 2, scales.dim(0) == shape[0],
                scales.dim(1) * stored.groupSize == shape[1],
                stored.mode == .affine ? biases?.shape == scales.shape : biases == nil
            else { return }
            weight = dequantized(
                weight, scales: scales, biases: biases,
                groupSize: stored.groupSize, bits: stored.bits, mode: stored.mode)
            if args.qkNopeHeadDim % stored.groupSize == 0 {
                quantization = .init(groupSize: stored.groupSize, bits: 8)
            }
        }
        guard weight.shape == shape else { return }

        for part in ["weight", "scales", "biases"] {
            checkpoint.weights["\(name).\(part)"] = nil
        }
        weight = weight.reshaped(args.numAttentionHeads, headDim, args.kvLoraRank)
        for (part, projection) in [
            ("embed_q", weight[0..., ..<args.qkNopeHeadDim, 0...].swappedAxes(-1, -2)),
            ("unembed_out", weight[0..., args.qkNopeHeadDim..., 0...]),
        ] {
            let path = "\(attention).\(part)"
            guard let quantization else {
                checkpoint.weights["\(path).weight"] = contiguous(projection)
                continue
            }
            let (packed, scales, biases) = MLX.quantized(
                contiguous(projection), groupSize: quantization.groupSize,
                bits: quantization.bits)
            checkpoint.weights["\(path).weight"] = packed
            checkpoint.weights["\(path).scales"] = scales
            checkpoint.weights["\(path).biases"] = biases
            checkpoint.perLayerQuantization?.perLayerQuantization[path] = .quantize(quantization)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var newWeights = weights

        func dequant(weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
            let bs = 128
            let (m, n) = (weight.dim(0), weight.dim(1))
            let padBottom = (bs - m % bs) % bs
            let padSide = (bs - n % bs) % bs

            var padded = padded(weight, widths: [.init((0, padBottom)), .init((0, padSide))])
            padded = padded.reshaped([(m + padBottom) / bs, bs, (n + padSide) / bs, bs])
            let scaled = padded * scaleInv[0..., .newAxis, 0..., .newAxis]
            return scaled.reshaped([m + padBottom, n + padSide])[0 ..< m, 0 ..< n]
        }

        for (key, value) in weights {
            if key.contains("weight_scale_inv") {
                let weightKey = key.replacingOccurrences(of: "_scale_inv", with: "")
                if let weight = weights[weightKey] {
                    let dequantized = dequant(weight: weight, scaleInv: value)
                    newWeights[weightKey] = dequantized
                }
            } else if newWeights[key] == nil {
                newWeights[key] = value
            }
        }

        for l in 0 ..< args.numHiddenLayers {
            let prefix = "model.layers.\(l)"
            for (_, projName) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
                for key in ["weight", "scales", "biases"] {
                    let firstKey = "\(prefix).mlp.experts.0.\(projName).\(key)"
                    if weights[firstKey] != nil {
                        let joined = (0 ..< (args.nRoutedExperts ?? 1)).map {
                            weights["\(prefix).mlp.experts.\($0).\(projName).\(key)"]!
                        }
                        newWeights["\(prefix).mlp.switch_mlp.\(projName).\(key)"] = stacked(joined)
                    }
                }
            }
        }

        return newWeights.filter { key, _ in
            !isMultiTokenPredictionLayer(key) && !key.contains("rotary_emb.inv_freq")
        }
    }

    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions
//
// Deliberately none. `deepseek_v3` is an architecture shared by DeepSeek-V3 and
// DeepSeek-R1, while always-on reasoning is a property of the R1 checkpoints and
// their chat template, not of the architecture. Declaring it here would advertise
// reasoning for plain V3 too, so R1 is recognized by repo id in
// `DeepSeekR1ConventionsResolver` instead.
