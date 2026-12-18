//
//  LFM2MoE.swift
//  mlx-swift-lm
//
//  Created by Sachin Desai on 10/08/25.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm2_moe.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LFM2MoEConfiguration: Codable, Sendable {
    public let modelType: String
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let moeIntermediateSize: Int
    public let hiddenLayers: Int
    public let numExperts: Int
    public let numExpertsPerToken: Int
    public let normTopkProb: Bool
    public let attentionHeads: Int
    public let kvHeads: Int
    public let maxPositionEmbeddings: Int
    public let useExpertBias: Bool
    public let numDenseLayers: Int
    public let normEps: Float
    public let convBias: Bool
    public let convLCache: Int
    public let ropeTheta: Float
    public let routedScalingFactor: Float

    private let _fullAttnIdxs: [Int]?
    private let layerTypes: [String]?
    private let ropeParameters: [String: StringOrNumber]?

    public var fullAttnIdxs: [Int] {
        if let explicit = _fullAttnIdxs {
            return explicit
        }
        guard let layerTypes else { return [] }
        return layerTypes.enumerated().compactMap { index, type in
            type == "full_attention" ? index : nil
        }
    }

    public var headDimensions: Int { hiddenSize / attentionHeads }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case normTopkProb = "norm_topk_prob"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case useExpertBias = "use_expert_bias"
        case numDenseLayers = "num_dense_layers"
        case normEps = "norm_eps"
        case convBias = "conv_bias"
        case convLCache = "conv_L_cache"
        case ropeTheta = "rope_theta"
        case routedScalingFactor = "routed_scaling_factor"
        case ropeParameters = "rope_parameters"
        case _fullAttnIdxs = "full_attn_idxs"
        case layerTypes = "layer_types"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType = try container.decode(String.self, forKey: .modelType)
        self.vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        self.moeIntermediateSize = try container.decode(Int.self, forKey: .moeIntermediateSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.numExperts = try container.decode(Int.self, forKey: .numExperts)
        self.numExpertsPerToken = try container.decode(Int.self, forKey: .numExpertsPerToken)
        self.normTopkProb = try container.decode(Bool.self, forKey: .normTopkProb)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        self.maxPositionEmbeddings = try container.decode(Int.self, forKey: .maxPositionEmbeddings)
        self.useExpertBias = try container.decode(Bool.self, forKey: .useExpertBias)
        self.numDenseLayers = try container.decode(Int.self, forKey: .numDenseLayers)
        self.normEps = try container.decode(Float.self, forKey: .normEps)
        self.convBias = try container.decode(Bool.self, forKey: .convBias)
        self.convLCache = try container.decode(Int.self, forKey: .convLCache)
        self.routedScalingFactor =
            try container.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        self.ropeParameters = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        let ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1000000.0
        self.ropeTheta = ropeParameters?["rope_theta"]?.asFloat() ?? ropeTheta
        self._fullAttnIdxs = try container.decodeIfPresent([Int].self, forKey: ._fullAttnIdxs)
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
    }
}

extension LFM2MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        guard modelType == "lfm2_moe" else {
            throw ModelFactoryError.invalidConfiguration(
                "LFM2MoEConfiguration requires model_type 'lfm2_moe', received '\(modelType)'.")
        }
        guard vocabularySize > 0, hiddenSize > 0, hiddenLayers > 0,
            intermediateSize > 0, moeIntermediateSize > 0,
            maxPositionEmbeddings > 0
        else {
            throw ModelFactoryError.invalidConfiguration(
                "LFM2 MoE dimensions, layer count, context length, and vocabulary size must be positive."
            )
        }
        guard attentionHeads > 0, kvHeads > 0,
            hiddenSize.isMultiple(of: attentionHeads),
            attentionHeads.isMultiple(of: kvHeads)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "hidden_size must be divisible by num_attention_heads, which must be divisible by num_key_value_heads."
            )
        }
        guard numExperts > 0, (1 ... numExperts).contains(numExpertsPerToken) else {
            throw ModelFactoryError.invalidConfiguration(
                "num_experts must be positive and num_experts_per_tok must be between 1 and num_experts."
            )
        }
        guard (0 ... hiddenLayers).contains(numDenseLayers), convLCache > 1 else {
            throw ModelFactoryError.invalidConfiguration(
                "num_dense_layers must be within the model and conv_L_cache must be at least 2.")
        }
        guard normEps > 0, ropeTheta > 0, routedScalingFactor > 0 else {
            throw ModelFactoryError.invalidConfiguration(
                "norm_eps, rope_theta, and routed_scaling_factor must be positive.")
        }
        if let layerTypes {
            guard layerTypes.count == hiddenLayers else {
                throw ModelFactoryError.invalidConfiguration(
                    "layer_types contains \(layerTypes.count) entries for \(hiddenLayers) layers.")
            }
            let supportedTypes = Set(["conv", "full_attention"])
            guard layerTypes.allSatisfy(supportedTypes.contains) else {
                throw ModelFactoryError.invalidConfiguration(
                    "layer_types may contain only 'conv' and 'full_attention'.")
            }
            if let explicit = _fullAttnIdxs {
                let derived = layerTypes.enumerated().compactMap { index, layerType in
                    layerType == "full_attention" ? index : nil
                }
                guard explicit == derived else {
                    throw ModelFactoryError.invalidConfiguration(
                        "full_attn_idxs and layer_types describe different layer layouts.")
                }
            }
        }
        let attentionLayers = fullAttnIdxs
        guard Set(attentionLayers).count == attentionLayers.count,
            attentionLayers.allSatisfy({ (0 ..< hiddenLayers).contains($0) })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "full_attn_idxs must contain unique layer indices in range.")
        }
    }
}

class LFM2MoEAttention: Module {
    let args: LFM2MoEConfiguration
    let scale: Float
    let headDim: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    @ModuleInfo(key: "q_layernorm") var qLayerNorm: RMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: RMSNorm

    let rope: RoPE

    init(_ args: LFM2MoEConfiguration) {
        self.args = args
        self.headDim = args.headDimensions
        self.scale = pow(Float(headDim), -0.5)

        let dim = args.hiddenSize
        _qProj.wrappedValue = Linear(dim, args.attentionHeads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, args.kvHeads * headDim, bias: false)
        _outProj.wrappedValue = Linear(args.attentionHeads * headDim, dim, bias: false)

        _qLayerNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)
        _kLayerNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)

        self.rope = RoPE(
            dimensions: headDim,
            traditional: false,
            base: args.ropeTheta
        )
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        var queries = qProj(x)
        var keys = kProj(x)
        var values = vProj(x)

        queries = qLayerNorm(queries.reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        keys = kLayerNorm(keys.reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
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

        return outProj(output)
    }
}

class LFM2MoEShortConv: Module {
    let args: LFM2MoEConfiguration
    let layerIdx: Int
    let lCache: Int
    let bias: Bool

    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: LFM2MoEConfiguration, layerIdx: Int) {
        self.args = args
        self.layerIdx = layerIdx
        self.lCache = args.convLCache
        self.bias = args.convBias

        _conv.wrappedValue = Conv1d(
            inputChannels: args.hiddenSize,
            outputChannels: args.hiddenSize,
            kernelSize: lCache,
            groups: args.hiddenSize,
            bias: bias
        )

        _inProj.wrappedValue = Linear(args.hiddenSize, 3 * args.hiddenSize, bias: bias)
        _outProj.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: bias)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray?,
        cache: MambaCache?
    ) -> MLXArray {
        let BCx = inProj(x)
        let parts = BCx.split(parts: 3, axis: -1)
        let B = parts[0]
        let C = parts[1]
        let xComp = parts[2]
        var Bx = B * xComp

        if let mask {
            Bx = MLX.where(
                mask.asType(.bool)[.ellipsis, .newAxis], Bx, MLXArray.zeros(like: Bx))
        }

        Bx = LFM2RuntimeSupport.convolutionTimeline(
            input: Bx,
            stateLength: lCache - 1,
            hiddenSize: args.hiddenSize,
            cache: cache)

        let convOut = conv(Bx)
        let y = C * convOut
        return outProj(y)
    }
}

class LFM2MoEMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ args: LFM2MoEConfiguration, intermediateSize: Int? = nil) {
        let hidden = args.hiddenSize
        let inter = intermediateSize ?? args.intermediateSize

        _gateProj.wrappedValue = Linear(hidden, inter, bias: false)
        _upProj.wrappedValue = Linear(hidden, inter, bias: false)
        _downProj.wrappedValue = Linear(inter, hidden, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

class Lfm2MoeSparseMoeBlock: Module, UnaryLayer {
    let args: LFM2MoEConfiguration
    let numExperts: Int
    let topK: Int
    let normTopKProb: Bool
    let useExpertBias: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "expert_bias") var expertBias: MLXArray?

    init(_ args: LFM2MoEConfiguration) {
        self.args = args
        self.numExperts = args.numExperts
        self.topK = args.numExpertsPerToken
        self.normTopKProb = args.normTopkProb
        self.useExpertBias = args.useExpertBias

        _gate.wrappedValue = Linear(args.hiddenSize, numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: numExperts,
            bias: false
        )

        if useExpertBias {
            _expertBias.wrappedValue = MLXArray.zeros([numExperts])
        }
    }

    /// Returns top-k experts and unbiased sigmoid routing weights.
    /// `expert_bias` affects selection only.
    func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let routingWeights = MLX.sigmoid(gate(x).asType(.float32))

        let k = topK
        var selection = routingWeights
        if useExpertBias, let expertBias {
            selection = routingWeights + expertBias.asType(.float32)
        }

        let indices: MLXArray
        var weights: MLXArray
        if supportsFusedRouterTopK(selection, k: k), !training {
            // One decode row: select and gather in one kernel. It has no gradient.
            (indices, weights) = fusedRouterTopK(
                selection: selection, values: routingWeights, k: k, normalize: false,
                order: .ascending)
        } else {
            indices = argPartition(selection, kth: -k, axis: -1)[.ellipsis, (-k)...]
            weights = takeAlong(routingWeights, indices, axis: -1)
        }

        if normTopKProb {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-6)
        }
        weights = weights * args.routedScalingFactor
        return (indices, weights)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = route(x)
        let expertOutputs = switchMLP(x, indices)
        return weightedExpertSum(expertOutputs, weights.asType(x.dtype))
    }
}

class LFM2MoEDecoderLayer: Module {
    let isAttentionLayer: Bool
    let usesDenseFeedForward: Bool

    @ModuleInfo(key: "self_attn") var attention: LFM2MoEAttention?
    @ModuleInfo(key: "conv") var conv: LFM2MoEShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: Module & UnaryLayer
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm

    init(_ args: LFM2MoEConfiguration, layerIdx: Int) {
        self.isAttentionLayer = args.fullAttnIdxs.contains(layerIdx)
        self.usesDenseFeedForward = layerIdx < args.numDenseLayers

        if isAttentionLayer {
            _attention.wrappedValue = LFM2MoEAttention(args)
        } else {
            _conv.wrappedValue = LFM2MoEShortConv(args, layerIdx: layerIdx)
        }

        if usesDenseFeedForward {
            _feedForward.wrappedValue = LFM2MoEMLP(args)
        } else {
            _feedForward.wrappedValue = Lfm2MoeSparseMoeBlock(args)
        }

        _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        let residual = operatorNorm(x)
        let r: MLXArray
        if isAttentionLayer {
            r = attention!(residual, mask: attentionMask, cache: cache)
        } else {
            r = conv!(residual, mask: ssmMask, cache: cache as? MambaCache)
        }

        let h = x + r
        let out = feedForward(ffnNorm(h))
        return h + out
    }
}

public class LFM2MoEModelInner: Module {
    let args: LFM2MoEConfiguration
    let layers: [LFM2MoEDecoderLayer]
    let firstAttentionIndex: Int?
    let firstConvIndex: Int?

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    init(_ args: LFM2MoEConfiguration) {
        self.args = args
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        self.layers = (0 ..< args.hiddenLayers).map { LFM2MoEDecoderLayer(args, layerIdx: $0) }
        self.firstAttentionIndex = args.fullAttnIdxs.first
        self.firstConvIndex = layers.firstIndex(where: { !$0.isAttentionLayer })

        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    func callAsFunction(
        _ inputs: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        ssmMask: MLXArray? = nil,
        cache: [KVCache]? = nil,
        inputEmbeddings: MLXArray? = nil
    ) -> MLXArray {
        forward(
            inputs,
            attentionMask: attentionMask,
            ssmMask: ssmMask,
            cache: cache,
            inputEmbeddings: inputEmbeddings,
            captureLayerIds: []
        ).hidden
    }

    /// Runs the target and optionally captures the output of selected decoder layers.
    /// DSpark checkpoints train against these exact pre-final-norm features.
    func forward(
        _ inputs: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        ssmMask: MLXArray? = nil,
        cache: [KVCache]? = nil,
        inputEmbeddings: MLXArray? = nil,
        captureLayerIds: Set<Int>
    ) -> (hidden: MLXArray, captured: [MLXArray]) {
        var hidden = inputEmbeddings ?? embedTokens(inputs)
        var captured = [MLXArray]()

        let attentionMask =
            attentionMask
            ?? {
                guard let firstAttentionIndex, let cache, firstAttentionIndex < cache.count else {
                    return createAttentionMask(h: hidden, cache: nil, windowSize: nil)
                }
                return createAttentionMask(h: hidden, cache: cache[firstAttentionIndex])
            }()

        let ssmMask =
            ssmMask
            ?? {
                guard let firstConvIndex, let cache, firstConvIndex < cache.count else {
                    return nil
                }
                return createSSMMask(h: hidden, cache: cache[firstConvIndex] as? MambaCache)
            }()

        for (i, layer) in layers.enumerated() {
            hidden = layer(hidden, attentionMask: attentionMask, ssmMask: ssmMask, cache: cache?[i])
            if captureLayerIds.contains(i) {
                captured.append(hidden)
            }
        }

        return (embeddingNorm(hidden), captured)
    }
}

public class LFM2MoEModel: Module, LLMModel, KVCacheDimensionProvider,
    SpeculativeCacheRewindModel
{
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }
    public let configuration: LFM2MoEConfiguration
    public let maximumNativeTargetCacheRewind =
        LFM2RuntimeSupport.speculativeRollbackCapacity

    public let model: LFM2MoEModelInner

    public init(_ args: LFM2MoEConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { layerIdx in
            args.fullAttnIdxs.contains(layerIdx) ? args.kvHeads : 0
        }
        self.model = LFM2MoEModelInner(args)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        return model.embedTokens.asLinear(out)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let emitDrafterState = state?[mtpEmitFlagKey] ?? false
        let targetLayerIds = emitDrafterState ? (state?[mtpTargetLayerIdsKey] ?? []) : []
        precondition(
            Set(targetLayerIds).count == targetLayerIds.count
                && targetLayerIds.allSatisfy { (0 ..< configuration.hiddenLayers).contains($0) },
            "LFM2 MoE drafter target layer ids must be unique and in range")

        let output = model.forward(
            input.tokens,
            ssmMask: input.mask,
            cache: cache,
            captureLayerIds: Set(targetLayerIds))
        let logits = model.embedTokens.asLinear(output.hidden)

        guard emitDrafterState else { return LMOutput(logits: logits) }

        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] =
            output.captured.isEmpty
            ? output.hidden : concatenated(output.captured, axis: -1)
        outState[mtpSharedKVStatesKey] = [:]
        outState[mtpSharedKVOffsetsKey] = [:]
        outState[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: outState)
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try LFM2RuntimeSupport.removingLanguageModelScope(from: checkpoint)
        checkpoint.weights = sanitize(weights: checkpoint.weights)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        let shouldStripLanguageModelPrefix =
            weights.keys.contains(where: { $0.hasPrefix("language_model.model.") })
            && !weights.keys.contains(where: { $0.hasPrefix("model.") })

        for (name, param) in weights {
            let name =
                shouldStripLanguageModelPrefix && name.hasPrefix("language_model.")
                ? String(name.dropFirst("language_model.".count))
                : name
            var tensor = param
            if name.contains("conv.weight") {
                if tensor.dim(-1) > tensor.dim(1) {
                    tensor = tensor.transposed(0, 2, 1)
                }
            }

            let replacements = [
                "w1.weight": "gate_proj.weight",
                "w2.weight": "down_proj.weight",
                "w3.weight": "up_proj.weight",
            ]
            var updatedName = name
            for (old, new) in replacements where updatedName.contains(old) {
                updatedName = updatedName.replacingOccurrences(of: old, with: new)
            }

            sanitized[updatedName] = tensor
        }

        for layerIdx in 0 ..< configuration.hiddenLayers {
            let prefix = "model.layers.\(layerIdx)"
            let expertPrefix = "\(prefix).feed_forward.experts"

            if sanitized["\(expertPrefix).0.gate_proj.weight"] == nil {
                continue
            }

            for name in ["gate_proj", "down_proj", "up_proj"] {
                let keys = (0 ..< configuration.numExperts).map {
                    "\(expertPrefix).\($0).\(name).weight"
                }
                guard keys.allSatisfy({ sanitized[$0] != nil }) else { continue }
                let stacked = keys.compactMap { sanitized.removeValue(forKey: $0) }
                sanitized["\(prefix).feed_forward.switch_mlp.\(name).weight"] = MLX.stacked(stacked)
            }
        }

        return sanitized
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try LFM2RuntimeSupport.makeHybridCache(
            hiddenLayers: configuration.hiddenLayers,
            fullAttentionIndices: Set(configuration.fullAttnIdxs),
            convolutionStateLength: configuration.convLCache - 1,
            parameters: parameters)
    }
}

extension LFM2MoEModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension LFM2MoEModel {
    public var toolCallFormat: ToolCallFormat? { .lfm2 }
}
