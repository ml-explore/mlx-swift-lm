//
//  Gemma3nText.swift
//  mlx-swift-lm
//
//  Created by Max Kupriianov on 28.06.2025.
//

// Based on https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma3n.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Gemma3nTextConfiguration: Codable {
    let modelType: String
    let hiddenSize: Int
    let numHiddenLayers: Int
    let intermediateSize: IntOrIntArray
    let numAttentionHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let vocabSize: Int
    let numKeyValueHeads: Int
    let numKvSharedLayers: Int
    let queryPreAttnScalar: Float?  // Optional - not present in all HF configs
    let vocabSizePerLayerInput: Int
    let slidingWindow: Int
    let maxPositionEmbeddings: Int
    let ropeLocalBaseFreq: Float
    let ropeTheta: Float
    let finalLogitSoftcapping: Float
    let layerTypes: [String]?
    let activationSparsityPattern: [Float]?
    let hiddenSizePerLayerInput: Int
    let altupNumInputs: Int
    let altupCoefClip: Float?
    let altupCorrectScale: Bool
    let altupActiveIdx: Int
    let laurelRank: Int
    let ropeScaling: [String: String]?
    let slidingWindowPattern: Int?

    var attentionLayerTypes: [String] {
        (layerTypes ?? Array(repeating: "full_attention", count: numHiddenLayers))
            .map { $0 == "global_attention" ? "full_attention" : $0 }
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabSize = "vocab_size"
        case numKeyValueHeads = "num_key_value_heads"
        case numKvSharedLayers = "num_kv_shared_layers"
        case queryPreAttnScalar = "query_pre_attn_scalar"
        case vocabSizePerLayerInput = "vocab_size_per_layer_input"
        case slidingWindow = "sliding_window"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeLocalBaseFreq = "rope_local_base_freq"
        case ropeTheta = "rope_theta"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case layerTypes = "layer_types"
        case activationSparsityPattern = "activation_sparsity_pattern"
        case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
        case altupNumInputs = "altup_num_inputs"
        case altupCoefClip = "altup_coef_clip"
        case altupCorrectScale = "altup_correct_scale"
        case altupActiveIdx = "altup_active_idx"
        case laurelRank = "laurel_rank"
        case ropeScaling = "rope_scaling"
        case slidingWindowPattern = "sliding_window_pattern"
    }

    enum VLMCodingKeys: String, CodingKey {
        case textConfig = "text_config"
    }

    public init(from decoder: Decoder) throws {
        let nestedContainer = try decoder.container(keyedBy: VLMCodingKeys.self)

        // in the case of Gemma 3n model, the configuration matches VLMs and text config is under a text_config key
        let container =
            if nestedContainer.contains(.textConfig) {
                try nestedContainer.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
            } else {
                try decoder.container(keyedBy: CodingKeys.self)
            }

        modelType = try container.decode(String.self, forKey: .modelType)
        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try container.decode(Int.self, forKey: .numHiddenLayers)
        intermediateSize = try container.decode(IntOrIntArray.self, forKey: .intermediateSize)
        numAttentionHeads = try container.decode(Int.self, forKey: .numAttentionHeads)
        headDim = try container.decode(Int.self, forKey: .headDim)
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        vocabSize = try container.decode(Int.self, forKey: .vocabSize)
        numKeyValueHeads = try container.decode(Int.self, forKey: .numKeyValueHeads)
        numKvSharedLayers = try container.decode(Int.self, forKey: .numKvSharedLayers)
        queryPreAttnScalar = try container.decodeIfPresent(Float.self, forKey: .queryPreAttnScalar)
        vocabSizePerLayerInput = try container.decode(Int.self, forKey: .vocabSizePerLayerInput)
        slidingWindow = try container.decode(Int.self, forKey: .slidingWindow)
        maxPositionEmbeddings = try container.decode(Int.self, forKey: .maxPositionEmbeddings)
        ropeLocalBaseFreq = try container.decode(Float.self, forKey: .ropeLocalBaseFreq)
        ropeTheta = try container.decode(Float.self, forKey: .ropeTheta)
        finalLogitSoftcapping = try container.decode(Float.self, forKey: .finalLogitSoftcapping)
        layerTypes = try container.decode([String]?.self, forKey: .layerTypes)
        activationSparsityPattern = try container.decodeIfPresent(
            [Float].self, forKey: .activationSparsityPattern)
        hiddenSizePerLayerInput = try container.decode(Int.self, forKey: .hiddenSizePerLayerInput)
        altupNumInputs = try container.decode(Int.self, forKey: .altupNumInputs)
        altupCoefClip = try container.decodeIfPresent(Float.self, forKey: .altupCoefClip)
        altupCorrectScale = try container.decode(Bool.self, forKey: .altupCorrectScale)
        altupActiveIdx = try container.decode(Int.self, forKey: .altupActiveIdx)
        laurelRank = try container.decode(Int.self, forKey: .laurelRank)
        ropeScaling = try container.decodeIfPresent([String: String].self, forKey: .ropeScaling)
        slidingWindowPattern = try container.decodeIfPresent(
            Int.self, forKey: .slidingWindowPattern)
    }

    package init() {
        // smallish defaults for testing
        activationSparsityPattern = [0.95, 0.95, 0, 0]
        altupActiveIdx = 0
        altupCoefClip = 120
        altupCorrectScale = true
        altupNumInputs = 4
        finalLogitSoftcapping = 30
        headDim = 64
        hiddenSize = 512
        hiddenSizePerLayerInput = 256
        intermediateSize = .init([8192, 8192, 8192, 8192])
        laurelRank = 64
        layerTypes = [
            "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        ]
        maxPositionEmbeddings = 32768
        modelType = "gemma3n"
        numAttentionHeads = 8
        numHiddenLayers = 4
        numKeyValueHeads = 2
        numKvSharedLayers = 0
        queryPreAttnScalar = nil
        rmsNormEps = 1e-6
        ropeLocalBaseFreq = 10000
        ropeScaling = nil
        ropeTheta = 1_000_000
        slidingWindow = 512
        slidingWindowPattern = nil
        vocabSize = 262400
        vocabSizePerLayerInput = 262144
    }
}

class RMSNoScale: Module {
    let eps: Float

    init(eps: Float = 1e-6) {
        self.eps = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.mlxNone, eps: eps)
    }
}

class Gemma3nTextLaurelBlock: Module {
    @ModuleInfo(key: "linear_left") var linearLeft: Linear
    @ModuleInfo(key: "linear_right") var linearRight: Linear
    @ModuleInfo(key: "post_laurel_norm") var postLaurelNorm: RMSNorm

    init(_ config: Gemma3nTextConfiguration) {
        _linearLeft.wrappedValue = Linear(config.hiddenSize, config.laurelRank, bias: false)
        _linearRight.wrappedValue = Linear(config.laurelRank, config.hiddenSize, bias: false)
        _postLaurelNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var laurelX = linearLeft(x)
        laurelX = linearRight(laurelX)
        let normedLaurelX = postLaurelNorm(laurelX)
        return x + normedLaurelX
    }
}

/// Slices an array mask down to the key sequence length, preserving its dtype.
///
/// Masks created internally through `createAttentionMask` already match the key
/// length, so this only applies to caller-supplied masks wider than the keys.
func gemma3nAdjustedAttentionMask(
    _ mask: MLXFast.ScaledDotProductAttentionMaskMode?,
    keySequenceLength: Int
) -> MLXFast.ScaledDotProductAttentionMaskMode? {
    guard case .array(let maskArray) = mask, maskArray.dim(-1) > keySequenceLength else {
        return mask
    }
    return .array(maskArray[.ellipsis, 0 ..< keySequenceLength])
}

struct Gemma3nSharedKV {
    let attention: AttentionKVState
    let positionOffset: RoPEOffset?
}

class Gemma3nAttention: Module {
    let isSliding: Bool
    let numHeads: Int
    let numKVHeads: Int
    let repeats: Int
    let headDim: Int
    let layerIdx: Int
    let scale: Float
    let isKvSharedLayer: Bool

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear?
    @ModuleInfo(key: "v_proj") var vProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?
    @ModuleInfo(key: "v_norm") var vNorm: RMSNoScale?
    @ModuleInfo var rope: RoPELayer

    init(_ config: Gemma3nTextConfiguration, layerIdx: Int) {
        let layerTypes = config.attentionLayerTypes
        self.isSliding = layerTypes[layerIdx] == "sliding_attention"

        let dim = config.hiddenSize
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.repeats = numHeads / numKVHeads
        self.headDim = config.headDim
        self.layerIdx = layerIdx
        self.scale = 1.0
        let firstKvSharedLayerIdx = config.numHiddenLayers - config.numKvSharedLayers
        self.isKvSharedLayer = layerIdx >= firstKvSharedLayerIdx

        self._qProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)

        self._qNorm.wrappedValue = RMSNorm(
            dimensions: config.headDim, eps: config.rmsNormEps)
        if !isKvSharedLayer {
            self._kProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            self._vProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            self._kNorm.wrappedValue = RMSNorm(
                dimensions: config.headDim, eps: config.rmsNormEps)
            self._vNorm.wrappedValue = RMSNoScale(eps: config.rmsNormEps)
        }

        // Use appropriate RoPE base frequency for sliding vs global attention
        let baseFreq = isSliding ? config.ropeLocalBaseFreq : config.ropeTheta
        self._rope.wrappedValue = RoPE(
            dimensions: headDim,
            traditional: false,
            base: baseFreq
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: KVCache? = nil,
        sharedKV: Gemma3nSharedKV? = nil
    ) -> MLXArray {
        forward(x, mask: mask, cache: cache, sharedKV: sharedKV).0
    }

    func forward(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: KVCache? = nil,
        sharedKV: Gemma3nSharedKV? = nil
    ) -> (MLXArray, Gemma3nSharedKV) {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        var queries = qProj(x)
        queries = queries.reshaped(B, L, -1, headDim)
        queries = qNorm(queries)

        let offset = sharedKV?.positionOffset ?? cache?.ropeOffset

        queries = queries.transposed(0, 2, 1, 3)
        queries = applyRotaryPosition(rope, to: queries, offset: offset)

        let kv: Gemma3nSharedKV
        if isKvSharedLayer {
            guard let sharedKV else {
                preconditionFailure("Gemma3n shared attention requires its owner's KV")
            }
            precondition(cache == nil)
            kv = sharedKV
        } else {
            guard let kProj, let kNorm, let vProj, let vNorm else {
                preconditionFailure("Gemma3n owning attention requires K/V projections")
            }
            var keys = kNorm(kProj(x).reshaped(B, L, -1, headDim))
            keys = keys.transposed(0, 2, 1, 3)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
            let values = vNorm(vProj(x).reshaped(B, L, -1, headDim))
                .transposed(0, 2, 1, 3)
            kv = Gemma3nSharedKV(
                attention: .update(keys: keys, values: values, cache: cache),
                positionOffset: offset)
        }

        let adjustedMask = gemma3nAdjustedAttentionMask(
            mask,
            keySequenceLength: kv.attention.sequenceLength
        )

        let output = kv.attention.attend(
            queries: queries,
            scale: scale,
            mask: adjustedMask ?? .none
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return (oProj(output), kv)
    }
}

class Gemma3nMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    let config: Gemma3nTextConfiguration
    let hiddenSize: Int
    let intermediateSize: Int
    let activationSparsity: Float
    @ModuleInfo private var _stdMultiplier: MLXArray?

    init(_ config: Gemma3nTextConfiguration, layerIdx: Int) {
        self.config = config
        self.hiddenSize = config.hiddenSize
        self.intermediateSize = config.intermediateSize[layerIdx]

        if let activationSparsityPattern = config.activationSparsityPattern {
            self.activationSparsity = activationSparsityPattern[layerIdx]
        } else {
            self.activationSparsity = 0.0
        }

        if self.activationSparsity > 0 {
            self._stdMultiplier =
                sqrt(MLXArray(2.0)) * erfInverse(2 * MLXArray(self.activationSparsity) - 1)
        } else {
            self._stdMultiplier = nil
        }

        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)

        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gateProj = self.gateProj(x)
        let activations: MLXArray
        if activationSparsity > 0.0, let stdMultiplier = self._stdMultiplier {
            activations = geluTopK(gateProj, stdMultiplier: stdMultiplier)
        } else {
            activations = geluApproximate(gateProj)
        }
        let upProj = self.upProj(x)
        let downProj = self.downProj(activations * upProj)
        return downProj
    }

    private func geluTopK(_ inputs: MLXArray, stdMultiplier: MLXArray) -> MLXArray {
        let inputsMean = mean(inputs, axis: -1, keepDims: true)
        let inputsStd = std(inputs, axis: -1, keepDims: true)
        let cutoffX = inputsMean + inputsStd * stdMultiplier.asType(inputsStd.dtype)
        return geluApproximate(maximum(MLXArray(0), inputs - cutoffX))
    }
}

class Gemma3nAltUp: Module {
    @ModuleInfo(key: "correct_output_scale") var correctOutputScale: MLXArray
    @ModuleInfo(key: "correction_coefs") var correctionCoefs: Linear
    @ModuleInfo(key: "prediction_coefs") var predictionCoefs: Linear
    @ModuleInfo(key: "modality_router") var modalityRouter: Linear
    @ModuleInfo(key: "router_norm") var routerNorm: RMSNorm
    private let _routerInputScale: MLXArray

    let config: Gemma3nTextConfiguration

    init(config: Gemma3nTextConfiguration) {
        self.config = config

        self._correctOutputScale.wrappedValue = MLXArray.zeros([config.hiddenSize])
        self._correctionCoefs.wrappedValue = Linear(
            config.altupNumInputs,
            config.altupNumInputs,
            bias: false
        )
        self._predictionCoefs.wrappedValue = Linear(
            config.altupNumInputs,
            config.altupNumInputs * config.altupNumInputs,
            bias: false
        )
        self._modalityRouter.wrappedValue = Linear(
            config.hiddenSize,
            config.altupNumInputs,
            bias: false
        )
        self._routerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps
        )
        self._routerInputScale = MLXArray(pow(Float(config.hiddenSize), -1.0))

        super.init()
    }

    func computeRouterModalities(_ x: MLXArray) -> MLXArray {
        let routerInputs = routerNorm(x) * _routerInputScale.asType(routerNorm.weight.dtype)
        let routed = modalityRouter(routerInputs).asType(.float32)
        return tanh(routed)
    }

    func predict(_ x: MLXArray) -> MLXArray {
        let modalities = computeRouterModalities(x[config.altupActiveIdx])

        var predictionWeight = predictionCoefs.weight.asType(.float32)

        if let altupCoefClip = config.altupCoefClip {
            predictionWeight = clip(
                predictionWeight,
                min: MLXArray(-altupCoefClip),
                max: MLXArray(altupCoefClip)
            )
        }

        let rawOutput = matmul(modalities, predictionWeight.transposed())
        let allCoefs =
            rawOutput
            .reshaped(
                Array(modalities.shape.dropLast()) + [config.altupNumInputs, config.altupNumInputs]
            )
            .transposed(0, 1, 3, 2)

        let xUp = x.asType(.float32)
        let xPermuted = xUp.transposed(1, 2, 3, 0)
        let predictions = matmul(xPermuted, allCoefs)
        let predictionsPermuted = predictions.transposed(3, 0, 1, 2)
        let finalPredictions = predictionsPermuted + xUp
        return finalPredictions.asType(x.dtype)
    }

    func correct(predictions: MLXArray, activated: MLXArray) -> MLXArray {
        let modalities = computeRouterModalities(activated)

        var correctionWeight = correctionCoefs.weight.asType(.float32)

        if let altupCoefClip = config.altupCoefClip {
            correctionWeight = clip(
                correctionWeight,
                min: MLXArray(-altupCoefClip),
                max: MLXArray(altupCoefClip)
            )
        }

        let allCoefs = matmul(modalities, correctionWeight.transposed()) + 1.0

        let activeX = predictions[config.altupActiveIdx]
        let innovation = activated - activeX

        let allCoefsTransposed = allCoefs.transposed(2, 1, 0)
        let corrected =
            expandedDimensions(innovation, axis: 0)
            * expandedDimensions(allCoefsTransposed, axis: 1)
        let finalCorrected = corrected + predictions

        return finalCorrected.asType(activated.dtype)
    }

    func scaleCorrectOutput(_ corrected: MLXArray) -> MLXArray {
        let scale = config.altupCorrectScale ? correctOutputScale : MLXArray(1.0)
        return corrected * scale
    }

    func callAsFunction(_ x: MLXArray, activated: MLXArray) -> (MLXArray, MLXArray) {
        let predictions = predict(x)
        let corrected = correct(predictions: predictions, activated: activated)
        var output = corrected[config.altupActiveIdx]
        if config.altupCorrectScale {
            output = scaleCorrectOutput(output)
        }
        return (corrected, output)
    }
}

class Gemma3nDecoderLayer: Module {
    let config: Gemma3nTextConfiguration
    let hiddenSize: Int
    let layerIdx: Int
    let hiddenSizePerLayerInput: Int

    @ModuleInfo(key: "self_attn") var selfAttn: Gemma3nAttention
    @ModuleInfo var mlp: Gemma3nMLP
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayernorm: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayernorm: RMSNorm
    @ModuleInfo var altup: Gemma3nAltUp
    @ModuleInfo var laurel: Gemma3nTextLaurelBlock
    @ModuleInfo(key: "per_layer_input_gate") var perLayerInputGate: Linear
    @ModuleInfo(key: "per_layer_projection") var perLayerProjection: Linear
    @ModuleInfo(key: "post_per_layer_input_norm") var postPerLayerInputNorm: RMSNorm

    init(_ config: Gemma3nTextConfiguration, layerIdx: Int) {
        self.config = config
        self.hiddenSize = config.hiddenSize
        self.layerIdx = layerIdx
        self.hiddenSizePerLayerInput = config.hiddenSizePerLayerInput

        self._selfAttn.wrappedValue = Gemma3nAttention(config, layerIdx: layerIdx)

        self._mlp.wrappedValue = Gemma3nMLP(config, layerIdx: layerIdx)
        self._inputLayernorm.wrappedValue = RMSNorm(
            dimensions: hiddenSize,
            eps: config.rmsNormEps
        )

        self._postAttentionLayernorm.wrappedValue = RMSNorm(
            dimensions: hiddenSize,
            eps: config.rmsNormEps
        )
        self._preFeedforwardLayernorm.wrappedValue = RMSNorm(
            dimensions: hiddenSize,
            eps: config.rmsNormEps
        )
        self._postFeedforwardLayernorm.wrappedValue = RMSNorm(
            dimensions: hiddenSize,
            eps: config.rmsNormEps
        )

        self._altup.wrappedValue = Gemma3nAltUp(config: config)
        self._laurel.wrappedValue = Gemma3nTextLaurelBlock(config)

        self._perLayerInputGate.wrappedValue = Linear(
            hiddenSize,
            hiddenSizePerLayerInput,
            bias: false
        )
        self._perLayerProjection.wrappedValue = Linear(
            hiddenSizePerLayerInput,
            hiddenSize,
            bias: false
        )
        self._postPerLayerInputNorm.wrappedValue = RMSNorm(
            dimensions: hiddenSize,
            eps: config.rmsNormEps
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: KVCache? = nil,
        perLayerInput: MLXArray? = nil
    ) -> MLXArray {
        forward(x, mask: mask, cache: cache, perLayerInput: perLayerInput).0
    }

    func forward(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: KVCache? = nil,
        perLayerInput: MLXArray? = nil,
        sharedKV: Gemma3nSharedKV? = nil
    ) -> (MLXArray, Gemma3nSharedKV) {
        var x = x
        if x.ndim == 1 {
            x = expandedDimensions(x, axis: 0)
        }

        let predictions = altup.predict(x)
        let activePrediction = predictions[config.altupActiveIdx]

        let activePredictionNormed = inputLayernorm(activePrediction)
        let laurelOutput = laurel(activePredictionNormed)

        let (attn, kv) = selfAttn.forward(
            activePredictionNormed,
            mask: mask,
            cache: cache,
            sharedKV: sharedKV
        )

        let attnNormed = postAttentionLayernorm(attn)
        let attnGated = activePrediction + attnNormed
        let attnLaurel =
            (attnGated + laurelOutput) * rsqrt(MLXArray(2.0, dtype: activePrediction.dtype))

        let attnNormFf = preFeedforwardLayernorm(attnLaurel)
        let attnFfw = mlp(attnNormFf)
        let attnFfwNorm = postFeedforwardLayernorm(attnFfw)
        let attnFfwLaurelGated = attnLaurel + attnFfwNorm

        let correctedPredictions = altup.correct(
            predictions: predictions, activated: attnFfwLaurelGated)

        var firstPrediction = correctedPredictions[config.altupActiveIdx]
        if config.altupCorrectScale {
            firstPrediction = firstPrediction * altup.correctOutputScale
        }

        firstPrediction = perLayerInputGate(firstPrediction)
        firstPrediction = geluApproximate(firstPrediction)

        guard let perLayerInput = perLayerInput else {
            fatalError(
                "per_layer_input is required but was nil. This should never happen in normal operation."
            )
        }
        firstPrediction = firstPrediction * perLayerInput

        firstPrediction = perLayerProjection(firstPrediction)
        firstPrediction = postPerLayerInputNorm(firstPrediction)

        let result = correctedPredictions
        result[1...] = result[1...] + firstPrediction

        return (result, kv)
    }
}

public class Gemma3nLanguageModel: Module {
    let config: Gemma3nTextConfiguration
    let hiddenSize: Int
    let vocabSize: Int
    let vocabSizePerLayerInput: Int
    let numHiddenLayers: Int
    let firstKvSharedLayerIdx: Int
    let firstSlidingIdx: Int?
    let firstFullIdx: Int?
    let layerIdxToCacheIdx: [Int]
    let kvSharingSources: Set<Int>
    let finalLogitSoftcapping: Float?
    private let _perLayerProjectionScale: MLXArray
    private let _perLayerInputScale: MLXArray
    private let _embedTokensScale: Float
    private let _embedTokensPerLayerScale: Float

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Gemma3nDecoderLayer]
    @ModuleInfo(key: "embed_tokens_per_layer") var embedTokensPerLayer: Embedding
    @ModuleInfo(key: "per_layer_model_projection") var perLayerModelProjection: Linear
    @ModuleInfo(key: "per_layer_projection_norm") var perLayerProjectionNorm: RMSNorm

    @ModuleInfo(key: "altup_projections") var altupProjections: [Linear]
    @ModuleInfo(key: "altup_unembed_projections") var altupUnembedProjections: [Linear]

    @ModuleInfo var norm: RMSNorm

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let slidingWindow = config.slidingWindow > 0 ? config.slidingWindow : 4096
        let firstKvSharedLayerIdx = config.numHiddenLayers - config.numKvSharedLayers
        let layerTypes = config.attentionLayerTypes

        return try (0 ..< firstKvSharedLayerIdx).map { i in
            let layerType = layerTypes[i]
            switch layerType {
            case "full_attention", "global_attention":
                return try makeAttentionKVCache(parameters: parameters, start: .deferred)
            case "sliding_attention":
                return try makeSlidingWindowKVCache(
                    parameters: parameters, window: slidingWindow)
            default:
                fatalError("Unknown layer type: \(layerType) for layer \(i)")
            }
        }
    }

    init(_ config: Gemma3nTextConfiguration) {
        self.config = config
        self.hiddenSize = config.hiddenSize
        self.vocabSize = config.vocabSize
        self.vocabSizePerLayerInput = config.vocabSizePerLayerInput
        self.numHiddenLayers = config.numHiddenLayers
        self.finalLogitSoftcapping = config.finalLogitSoftcapping
        self.firstKvSharedLayerIdx = config.numHiddenLayers - config.numKvSharedLayers

        precondition(config.numKvSharedLayers >= 0 && firstKvSharedLayerIdx > 0)
        let layerTypes = config.attentionLayerTypes
        precondition(layerTypes.count == config.numHiddenLayers)
        precondition(
            layerTypes.allSatisfy { ["full_attention", "sliding_attention"].contains($0) })

        var layerIdxToCacheIdx: [Int] = []
        let concreteLayerTypes = Array(layerTypes[..<firstKvSharedLayerIdx])
        self.firstSlidingIdx = concreteLayerTypes.firstIndex(of: "sliding_attention")
        self.firstFullIdx = concreteLayerTypes.firstIndex(of: "full_attention")

        for (i, layerType) in layerTypes.enumerated() {
            if i < firstKvSharedLayerIdx {
                layerIdxToCacheIdx.append(i)
            } else {
                guard let source = concreteLayerTypes.lastIndex(of: layerType) else {
                    preconditionFailure(
                        "Gemma3n shared attention has no owner of type \(layerType)")
                }
                layerIdxToCacheIdx.append(source)
            }
        }
        self.layerIdxToCacheIdx = layerIdxToCacheIdx
        self.kvSharingSources = Set(layerIdxToCacheIdx[firstKvSharedLayerIdx...])

        assert(vocabSize > 0)

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        self._embedTokensScale = pow(Float(config.hiddenSize), 0.5)

        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { layerIdx in
            Gemma3nDecoderLayer(config, layerIdx: layerIdx)
        }

        self._embedTokensPerLayer.wrappedValue = Embedding(
            embeddingCount: config.vocabSizePerLayerInput,
            dimensions: config.numHiddenLayers * config.hiddenSizePerLayerInput
        )
        self._embedTokensPerLayerScale = pow(Float(config.hiddenSizePerLayerInput), 0.5)

        self._perLayerModelProjection.wrappedValue = Linear(
            config.hiddenSize,
            config.numHiddenLayers * config.hiddenSizePerLayerInput,
            bias: false
        )

        self._perLayerProjectionNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSizePerLayerInput,
            eps: config.rmsNormEps
        )

        self._altupProjections.wrappedValue = (0 ..< (config.altupNumInputs - 1)).map { _ in
            Linear(config.hiddenSize, config.hiddenSize, bias: false)
        }
        self._altupUnembedProjections.wrappedValue = (0 ..< (config.altupNumInputs - 1)).map { _ in
            Linear(config.hiddenSize, config.hiddenSize, bias: false)
        }

        self._norm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps
        )

        self._perLayerProjectionScale = MLXArray(pow(Float(hiddenSize), -0.5))
        self._perLayerInputScale = rsqrt(MLXArray(2.0))

        super.init()
    }

    func callAsFunction(
        inputs: MLXArray? = nil,
        inputsEmbeds: MLXArray? = nil,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache?]? = nil,
        perLayerInputs: MLXArray? = nil,
        nextTokenOnly: Bool = false
    ) -> MLXArray {
        var h: MLXArray
        if let inputsEmbeds {
            h = inputsEmbeds
        } else if let inputs {
            h = embedTokens(inputs)
            h = (h * MLXArray(_embedTokensScale, dtype: .float32)).asType(h.dtype)
        } else {
            fatalError("Either inputs or inputsEmbeds must be provided")
        }

        let perLayerInputsProcessed: MLXArray
        if let perLayerInputs {
            perLayerInputsProcessed = perLayerInputs
        } else if let inputs {
            perLayerInputsProcessed = getPerLayerInputs(inputs)
        } else {
            fatalError("Cannot generate per layer inputs without input ids")
        }

        let finalPerLayerInputs = projectPerLayerInputs(h, perLayerInputs: perLayerInputsProcessed)
        let cacheArray = cache ?? Array(repeating: nil as KVCache?, count: firstKvSharedLayerIdx)
        precondition(cacheArray.count >= firstKvSharedLayerIdx)

        var fullMask: MLXFast.ScaledDotProductAttentionMaskMode = .none
        var slidingWindowMask: MLXFast.ScaledDotProductAttentionMaskMode = .none

        if mask == nil {
            if let firstFullIdx {
                fullMask = createAttentionMask(h: h, cache: cacheArray[firstFullIdx])
            }

            let slidingWindow = config.slidingWindow > 0 ? config.slidingWindow : 4096
            if let firstSlidingIdx {
                slidingWindowMask = createAttentionMask(
                    h: h, cache: cacheArray[firstSlidingIdx], windowSize: slidingWindow)
            }
        }

        let h0 = h

        let targetMagnitude = pow(mean(h0.square(), axis: -1, keepDims: true), 0.5)
        let epsilonTensor = MLXArray(Float.leastNormalMagnitude, dtype: h0.dtype)

        var hList = Array(repeating: h0, count: config.altupNumInputs)

        for i in 1 ..< config.altupNumInputs {
            let altupProj = altupProjections[i - 1](hList[i])
            hList[i] = altupProj.asType(h0.dtype)
        }

        h = stacked(hList, axis: 0)

        if config.altupNumInputs > 1 {
            let mags = pow(mean(h[1...].square(), axis: -1, keepDims: true), 0.5)
            h[1...] = h[1...] * (targetMagnitude / maximum(mags, epsilonTensor))
        }

        var sharedKVByCache = [Int: Gemma3nSharedKV]()
        for (i, layer) in layers.enumerated() {
            let perLayerInput = finalPerLayerInputs[0..., 0..., i, 0...]

            let localMask: MLXFast.ScaledDotProductAttentionMaskMode
            if let mask {
                localMask = mask
            } else if layer.selfAttn.isSliding {
                localMask = slidingWindowMask
            } else {
                localMask = fullMask
            }

            let cacheIdx = layerIdxToCacheIdx[i]
            let isShared = layer.selfAttn.isKvSharedLayer
            let (output, kv) = layer.forward(
                h,
                mask: localMask,
                cache: isShared ? nil : cacheArray[cacheIdx],
                perLayerInput: perLayerInput,
                sharedKV: isShared ? sharedKVByCache[cacheIdx] : nil
            )
            h = output
            if !isShared && kvSharingSources.contains(i) {
                sharedKVByCache[i] = kv
            }
        }

        let targetMagnitudeFinal = pow(mean(h[0].square(), axis: -1, keepDims: true), 0.5)

        for i in 1 ..< config.altupNumInputs {
            let altupUnembProj = altupUnembedProjections[i - 1](h[i])
            h[i] = altupUnembProj.asType(h0.dtype)
        }

        if config.altupNumInputs > 1 {
            let mags = pow(mean(h[1...].square(), axis: -1, keepDims: true), 0.5)
            h[1...] = h[1...] * (targetMagnitudeFinal / maximum(mags, epsilonTensor))
        }

        h = mean(h, axis: 0)
        var out = norm(h)

        if nextTokenOnly {
            out = quantizedVocabularyProjectionInput(out, projection: embedTokens)
        }
        out = embedTokens.asLinear(out)

        if let softcap = finalLogitSoftcapping {
            out = tanh(out / softcap) * softcap
        }

        return out
    }

    func getPerLayerInputs(_ inputIds: MLXArray) -> MLXArray {
        let perLayerInputsMask = logicalAnd(
            inputIds .>= 0,
            inputIds .< vocabSizePerLayerInput
        )
        let tokens = MLX.where(perLayerInputsMask, inputIds, MLXArray.zeros(like: inputIds))
        var result = embedTokensPerLayer(tokens)
        result = (result * MLXArray(_embedTokensPerLayerScale, dtype: .float32)).asType(
            result.dtype)
        result = result.reshaped(
            Array(inputIds.shape) + [config.numHiddenLayers, config.hiddenSizePerLayerInput]
        )
        return result
    }

    func projectPerLayerInputs(_ inputsEmbeds: MLXArray, perLayerInputs: MLXArray?) -> MLXArray {
        var perLayerProjection = perLayerModelProjection(inputsEmbeds)
        perLayerProjection =
            perLayerProjection * _perLayerProjectionScale.asType(inputsEmbeds.dtype)

        perLayerProjection = perLayerProjection.reshaped(
            Array(inputsEmbeds.shape.dropLast()) + [
                config.numHiddenLayers, config.hiddenSizePerLayerInput,
            ]
        )
        perLayerProjection = perLayerProjectionNorm(perLayerProjection)

        guard let perLayerInputs = perLayerInputs else {
            return perLayerProjection
        }

        var adjustedPerLayerInputs = perLayerInputs
        if perLayerProjection.shape != perLayerInputs.shape {
            let targetLayers = min(
                config.numHiddenLayers, perLayerInputs.shape[perLayerInputs.shape.count - 2])
            adjustedPerLayerInputs = perLayerInputs[.ellipsis, ..<targetLayers, 0...]
        }

        return (perLayerProjection + adjustedPerLayerInputs)
            * MLXArray(pow(2.0, -0.5), dtype: inputsEmbeds.dtype)
    }
}

public class Gemma3nTextModel: Module, LLMModel {
    @ModuleInfo(key: "language_model") public var languageModel: Gemma3nLanguageModel

    let config: Gemma3nTextConfiguration
    let modelType: String
    let textVocabSize: Int

    var kvHeads: [Int]

    public init(config: Gemma3nTextConfiguration) {
        self.config = config
        self.modelType = config.modelType
        self.textVocabSize = config.vocabSizePerLayerInput

        self._languageModel.wrappedValue = Gemma3nLanguageModel(config)

        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)

        super.init()
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        return try languageModel.newCache(parameters: parameters)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        return callAsFunction(inputs, inputsEmbeds: nil, mask: nil, cache: cache)
    }

    public func callAsFunction(
        _ inputs: MLXArray? = nil,
        inputsEmbeds: MLXArray? = nil,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache]? = nil
    ) -> MLXArray {
        let cacheArray: [KVCache?]? = cache?.map { $0 as KVCache? }
        return languageModel(
            inputs: inputs, inputsEmbeds: inputsEmbeds, mask: mask, cache: cacheArray)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        .init(
            logits: languageModel(
                inputs: input.tokens, cache: cache?.map { $0 as KVCache? }, nextTokenOnly: true))
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try checkpoint.mapNames(
            using: .init([
                .replacePrefix("model.language_model", with: "language_model")
            ]))
        // Older MLX exports include unused K/V modules on sharing layers.
        let unusedPrefixes = (languageModel.firstKvSharedLayerIdx ..< config.numHiddenLayers)
            .flatMap { index in
                ["k_proj", "v_proj", "k_norm", "v_norm"].map {
                    "language_model.layers.\(index).self_attn.\($0)"
                }
            }
        checkpoint = try checkpoint.mapNames { name in
            unusedPrefixes.contains { name == $0 || name.hasPrefix($0 + ".") } ? nil : name
        }
        checkpoint.weights = trimVocabulary(weights: checkpoint.weights)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    private func trimVocabulary(weights: [String: MLXArray]) -> [String: MLXArray] {
        var processedWeights = weights

        let expectedVocab = config.vocabSize
        let keysToCheck = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.embed_tokens.scales",
            "language_model.model.embed_tokens.biases",
            "language_model.lm_head.weight",
            "language_model.lm_head.scales",
            "language_model.lm_head.biases",
        ]

        for key in keysToCheck {
            if let tensor = processedWeights[key], tensor.dim(0) > expectedVocab {
                processedWeights[key] = tensor[0 ..< expectedVocab]
            }
        }

        return processedWeights
    }

    /// Handles prompt processing for sequences
    public func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State? = nil,
        prefill _: PrefillParameters = .init()
    ) throws -> PrepareResult {
        let promptTokens = input.text.tokens
        let promptCount = promptTokens.dim(0)

        guard promptCount > 0 else {
            print("Warning: Preparing with empty prompt tokens.")
            let emptyToken = MLXArray(Int32(0))[0 ..< 0]
            return .tokens(.init(tokens: emptyToken))
        }

        return .tokens(input.text)
    }
}

extension Gemma3nTextModel: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.layers
    }
}
