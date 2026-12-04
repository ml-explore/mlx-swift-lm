// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/qwen4_exp
//
// Shared Qwen4, Qwen4-MoE, and Qwen3.8-Flash-Next configuration, text backbone,
// and checkpoint sanitization for MLXLLM and MLXVLM.

import Foundation
import MLX
import MLXNN

// MARK: - Configuration

public struct Qwen4ExpConfiguration: Codable, Sendable {
    package var modelType: String
    package var text: Qwen4ExpTextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
        case tieWordEmbeddings = "tie_word_embeddings"
        case eosTokenIds = "eos_token_id"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        if container.contains(.text) {
            var text = try container.decode(Qwen4ExpTextConfiguration.self, forKey: .text)
            if !text.hasExplicitTieWordEmbeddings,
                let tie = try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            {
                text.tieWordEmbeddings = tie
            }
            if !text.hasExplicitEOSTokenId,
                let eos = try container.decodeIfPresent(StringOrNumber.self, forKey: .eosTokenIds)
            {
                text.eosTokenIds = eos
                text.eosTokenId = try Self.resolveEOSTokenId(eos, in: container)
            }
            self.text = text
        } else {
            self.text = try Qwen4ExpTextConfiguration(from: decoder)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(text, forKey: .text)
    }

    fileprivate static func resolveEOSTokenId<K: CodingKey>(
        _ eosTokenIds: StringOrNumber, in container: KeyedDecodingContainer<K>, key: K? = nil
    ) throws -> Int {
        switch eosTokenIds {
        case .int(let id):
            return id
        case .ints(let ids) where !ids.isEmpty:
            return ids[0]
        default:
            if let key {
                throw DecodingError.dataCorruptedError(
                    forKey: key, in: container,
                    debugDescription: "eos_token_id must be an integer or a nonempty integer list")
            }
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription: "eos_token_id must be an integer or a nonempty integer list"))
        }
    }
}

package struct Qwen4ExpTextConfiguration: Codable, Sendable {
    package var hiddenSize: Int
    package var hiddenLayers: Int
    package var attentionHeads: Int
    package var kvHeads: Int
    package var headDim: Int
    package var vocabularySize: Int
    package var rmsNormEps: Float
    package var ropeParameters: [String: StringOrNumber]
    package var eosTokenIds: StringOrNumber
    package var intermediateSize: Int
    package var numExperts: Int
    package var numExpertsPerTok: Int
    package var moeIntermediateSize: Int
    package var sharedExpertIntermediateSize: Int
    package var normTopkProb: Bool
    package var linearNumKeyHeads: Int
    package var linearNumValueHeads: Int
    package var linearKeyHeadDim: Int
    package var linearValueHeadDim: Int
    package var linearConvKernelDim: Int
    package var hcCount: Int
    package var hcLowrank: Int
    package var indexerHeads: Int
    package var indexerKVHeads: Int
    package var indexerHeadDim: Int
    package var indexerBudget: Int
    package var indexerCompressRatio: Int
    package var ngramSize: Int
    package var headsPerNgram: Int
    package var ngramVocabSizeBase: Int
    package var pleEmbedDim: Int
    package var pleLayerIds: [Int]
    package var pleConvKernelSize: Int
    package var seed: Int
    package var layerTypes: [String]
    package var fullAttentionInterval: Int
    package var outputGateType: String
    package var hiddenAct: String
    package var tieWordEmbeddings: Bool

    package var ropeTheta: Float = 0
    package var partialRotaryFactor: Float = 1
    package var mropeSection: [Int] = [11, 11, 10]
    package var eosTokenId: Int = 248_044
    fileprivate var hasExplicitTieWordEmbeddings: Bool = false
    fileprivate var hasExplicitEOSTokenId: Bool = false

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case eosTokenIds = "eos_token_id"
        case intermediateSize = "intermediate_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case normTopkProb = "norm_topk_prob"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case pleEmbedDim = "ple_embed_dim"
        case pleLayerIds = "ple_layer_ids"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case seed
        case layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval"
        case outputGateType = "output_gate_type"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    package init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        headDim =
            try c.decodeIfPresent(Int.self, forKey: .headDim)
            ?? (hiddenSize / Swift.max(attentionHeads, 1))
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6

        ropeParameters =
            try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeParameters) ?? [:]
        if let rawEOSTokens = try c.decodeIfPresent(StringOrNumber.self, forKey: .eosTokenIds) {
            eosTokenIds = rawEOSTokens
            hasExplicitEOSTokenId = true
            eosTokenId = try Qwen4ExpConfiguration.resolveEOSTokenId(
                rawEOSTokens, in: c, key: .eosTokenIds)
        } else {
            eosTokenIds = .int(248_044)
            eosTokenId = 248_044
        }

        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
        if numExperts > 0 {
            numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
            moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
            sharedExpertIntermediateSize = try c.decode(
                Int.self, forKey: .sharedExpertIntermediateSize)
            intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 0
            normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        } else {
            numExpertsPerTok = 0
            moeIntermediateSize = 0
            sharedExpertIntermediateSize = 0
            intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
            normTopkProb = true
        }

        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        hcCount = try c.decode(Int.self, forKey: .hcCount)
        hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
        indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try c.decodeIfPresent(Int.self, forKey: .indexerKVHeads) ?? 1
        indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try c.decodeIfPresent(Int.self, forKey: .indexerCompressRatio) ?? 4

        pleLayerIds = try c.decodeIfPresent([Int].self, forKey: .pleLayerIds) ?? []
        ngramSize = try c.decodeIfPresent(Int.self, forKey: .ngramSize) ?? 3
        if pleLayerIds.isEmpty {
            headsPerNgram = try c.decodeIfPresent(Int.self, forKey: .headsPerNgram) ?? 0
            ngramVocabSizeBase = try c.decodeIfPresent(Int.self, forKey: .ngramVocabSizeBase) ?? 0
            pleEmbedDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbedDim) ?? 0
        } else {
            headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
            ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
            pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
        }
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        fullAttentionInterval =
            try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
        if let tie = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) {
            tieWordEmbeddings = tie
            hasExplicitTieWordEmbeddings = true
        } else {
            tieWordEmbeddings = false
        }

        var decodedLayers = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        if decodedLayers.isEmpty {
            let interval = fullAttentionInterval
            decodedLayers = (0 ..< hiddenLayers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        }
        // Transformers saves QSA layers as "indexed_attention".
        layerTypes = decodedLayers.map { $0 == "indexed_attention" ? "full_attention" : $0 }

        if let rawTheta = ropeParameters["rope_theta"] {
            guard let theta = rawTheta.asFloat() else {
                throw DecodingError.dataCorruptedError(
                    forKey: .ropeParameters, in: c,
                    debugDescription: "rope_parameters needs a numeric rope_theta")
            }
            ropeTheta = theta
        } else {
            ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        }
        partialRotaryFactor =
            try ropeParameters["partial_rotary_factor"]?.asFloat()
            ?? c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor)
            ?? 1
        if case .ints(let section) = ropeParameters["mrope_section"], section.count >= 3 {
            mropeSection = section
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(hiddenLayers, forKey: .hiddenLayers)
        try c.encode(attentionHeads, forKey: .attentionHeads)
        try c.encode(kvHeads, forKey: .kvHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(vocabularySize, forKey: .vocabularySize)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeParameters, forKey: .ropeParameters)
        try c.encode(eosTokenIds, forKey: .eosTokenIds)
        if numExperts > 0 {
            try c.encode(numExperts, forKey: .numExperts)
            try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
            try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize)
            try c.encode(sharedExpertIntermediateSize, forKey: .sharedExpertIntermediateSize)
            try c.encode(normTopkProb, forKey: .normTopkProb)
        } else {
            try c.encode(intermediateSize, forKey: .intermediateSize)
        }
        try c.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads)
        try c.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try c.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim)
        try c.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try c.encode(linearConvKernelDim, forKey: .linearConvKernelDim)
        try c.encode(hcCount, forKey: .hcCount)
        try c.encode(hcLowrank, forKey: .hcLowrank)
        try c.encode(indexerHeads, forKey: .indexerHeads)
        try c.encode(indexerKVHeads, forKey: .indexerKVHeads)
        try c.encode(indexerHeadDim, forKey: .indexerHeadDim)
        try c.encode(indexerBudget, forKey: .indexerBudget)
        try c.encode(indexerCompressRatio, forKey: .indexerCompressRatio)
        try c.encode(pleLayerIds, forKey: .pleLayerIds)
        if !pleLayerIds.isEmpty {
            try c.encode(ngramSize, forKey: .ngramSize)
            try c.encode(headsPerNgram, forKey: .headsPerNgram)
            try c.encode(ngramVocabSizeBase, forKey: .ngramVocabSizeBase)
            try c.encode(pleEmbedDim, forKey: .pleEmbedDim)
        }
        try c.encode(pleConvKernelSize, forKey: .pleConvKernelSize)
        try c.encode(seed, forKey: .seed)
        try c.encode(layerTypes, forKey: .layerTypes)
        try c.encode(fullAttentionInterval, forKey: .fullAttentionInterval)
        try c.encode(outputGateType, forKey: .outputGateType)
        try c.encode(hiddenAct, forKey: .hiddenAct)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
    }
}

extension Qwen4ExpConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try Self.validate(text, modelType: modelType)
    }

    package static func validate(_ args: Qwen4ExpTextConfiguration, modelType: String) throws {
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("\(modelType): \(message)")
        }
        guard args.layerTypes.count == args.hiddenLayers else {
            throw invalid(
                "layer_types has \(args.layerTypes.count) entries for \(args.hiddenLayers) layers")
        }
        let kinds = Set(args.layerTypes)
        guard kinds == ["linear_attention", "full_attention"] else {
            throw invalid(
                "layer_types must mix linear_attention and full_attention layers, got \(kinds.sorted())"
            )
        }
        guard args.indexerHeads > 0, args.indexerHeadDim > 0 else {
            throw invalid("indexer_n_heads and indexer_head_dim must be positive")
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio,
            args.indexerBudget % args.indexerCompressRatio == 0
        else {
            throw invalid(
                "indexer_budget must be a positive multiple of indexer_compress_ratio")
        }
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        guard rotaryDim <= args.indexerHeadDim else {
            throw invalid("rotary dimensions (\(rotaryDim)) exceed indexer_head_dim")
        }
        if args.numExperts > 0 {
            guard args.numExpertsPerTok > 0, args.numExpertsPerTok <= args.numExperts,
                args.moeIntermediateSize > 0, args.sharedExpertIntermediateSize > 0
            else {
                throw invalid("MoE expert counts and intermediate sizes must be positive")
            }
        } else {
            guard args.intermediateSize > 0 else {
                throw invalid("intermediate_size must be positive")
            }
        }
        if !args.pleLayerIds.isEmpty {
            // The PLE state lives in the linear-attention layer cache.
            for id in args.pleLayerIds {
                guard (1 ... args.hiddenLayers).contains(id),
                    args.layerTypes[id - 1] == "linear_attention"
                else {
                    throw invalid(
                        "ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
                }
            }
            guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
                throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
            }
            let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
            guard args.pleEmbedDim > 0, args.pleEmbedDim % ngramHeads == 0 else {
                throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
            }
        }
    }
}

// MARK: - Multimodal RoPE positions

/// Per-token 3D `(t, h, w)` positions `[B, S, 3]` and optional 1D text offset `[B]`.
package struct Qwen4ExpPositions {
    package let tokens: MLXArray
    package let textOffset: MLXArray?

    package init(tokens: MLXArray, textOffset: MLXArray? = nil) {
        self.tokens = tokens
        self.textOffset = textOffset
    }
}

/// Interleaved `(t, h, w)` rotary embedding matching `qwen4_exp.MRoPE`.
package final class Qwen4ExpMRoPE: Module {
    package let dims: Int
    package let _axis: MLXArray
    let _invFreq: MLXArray

    package init(dimensions: Int, base: Float, sections: [Int]) {
        dims = dimensions
        let half = Swift.max(1, dimensions / 2)
        var axis = [Int32](repeating: 0, count: half)
        if sections.count >= 3 {
            for a in [1, 2] {
                for i in stride(from: a, to: Swift.min(3 * sections[a], half), by: 3) {
                    axis[i] = Int32(a)
                }
            }
        }
        _axis = MLXArray(axis)
        let exponents =
            MLXArray(stride(from: 0, to: Swift.max(2, dimensions), by: 2))
            .asType(.float32) / Float(Swift.max(1, dimensions))
        _invFreq = 1.0 / pow(MLXArray(base), exponents)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        guard dims > 0 else { return x }
        let angles = take(positions, _axis, axis: -1).asType(.float32) * _invFreq
        let cosVals = cos(angles).expandedDimensions(axis: 1).asType(x.dtype)
        let sinVals = sin(angles).expandedDimensions(axis: 1).asType(x.dtype)
        let half = dims / 2
        let x1 = x[.ellipsis, ..<half]
        let x2 = x[.ellipsis, half ..< dims]
        return concatenated(
            [x1 * cosVals - x2 * sinVals, x2 * cosVals + x1 * sinVals, x[.ellipsis, dims...]],
            axis: -1)
    }
}

private func applyQwen4Rotary(
    _ x: MLXArray,
    offset: RoPEOffset?,
    positions: Qwen4ExpPositions?,
    rope: RoPE,
    mrope: Qwen4ExpMRoPE
) -> MLXArray {
    guard let positions else {
        return applyRotaryPosition(rope, to: x, offset: offset)
    }
    if let textOffset = positions.textOffset {
        let ropeOffset: RoPEOffset =
            textOffset.size == 1 ? .batch(textOffset.squeezed()) : .batch(textOffset)
        return applyRotaryPosition(rope, to: x, offset: ropeOffset)
    }
    return mrope(x, positions: positions.tokens)
}

// MARK: - Norms

/// RMSNorm, optionally per `groupSize` slice; `weight` holds the folded `1 + w`.
final class Qwen4ExpRMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }
}

/// Gated RMSNorm; the checkpoint stores `weight` as is.
final class Qwen4ExpRMSNormGated: Module {
    let weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, activation: String, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.sigmoidGate = activation == "sigmoid"
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let out = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        let gate = gate.asType(.float32)
        return (out * (sigmoidGate ? sigmoid(gate) : silu(gate))).asType(x.dtype)
    }
}

// MARK: - QSA sparse attention

/// The raw indexer keys of one attention layer, and the pooled keys of their complete blocks.
///
/// Cache policy skips it: KV quantization and capacity would break the block indices,
/// and the Python model never quantizes these layers' caches. The pooled blocks are not
/// saved: they are rebuilt from the raw keys.
package final class Qwen4ExpIndexerKeyCache: BaseKVCache, AuxiliaryKVCache {
    override public class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
    }()

    package static func register() {
        _ = registration
    }

    override public class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache
    {
        guard metaState == [""], state.count <= 2 else {
            throw CorruptState()
        }
        let cache = Qwen4ExpIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: Qwen4ExpIndexerKeyCache holds at most two arrays."
        }
    }

    private var keys: MLXArray?
    private var tokenPositions: MLXArray?
    private var pooled: MLXArray?
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    override public init() {
        Self.register()
        super.init()
    }

    /// `buffer` with room for `new` after its first `used` rows.
    private func reserve(_ buffer: MLXArray?, used: Int, for new: MLXArray) -> MLXArray {
        if let buffer, used + new.dim(1) <= buffer.dim(1) {
            return buffer
        }
        let steps = (step + new.dim(1) - 1) / step
        let grown = MLXArray.zeros([new.dim(0), steps * step, new.dim(2)], dtype: new.dtype)
        guard var current = buffer else {
            return grown
        }
        if used % step != 0 {
            current = current[0..., ..<used, 0...]
        }
        return concatenated([current, grown], axis: 1)
    }

    /// Append `newKeys` `[B, S, D]` (and optional 3D positions `[B, S, 3]`) and return every key so far.
    func append(_ newKeys: MLXArray, positions newPositions: MLXArray? = nil) -> MLXArray {
        let previous = offset
        let count = newKeys.dim(1)
        let batch = newKeys.dim(0)
        keys = reserve(keys, used: previous, for: newKeys)
        offset += count
        keys![0..., previous ..< offset, 0...] = newKeys

        if newPositions != nil || tokenPositions != nil {
            if tokenPositions == nil, previous > 0 {
                let prefix = broadcast(
                    MLXArray(Int32(0) ..< Int32(previous))[.newAxis, 0..., .newAxis],
                    to: [batch, previous, 3])
                tokenPositions = reserve(nil, used: 0, for: prefix)
                tokenPositions![0..., ..<previous, 0...] = prefix
            }
            let resolvedPositions: MLXArray
            if let newPositions {
                resolvedPositions = newPositions.asType(.int32)
            } else if let tokenPositions, previous > 0 {
                let start =
                    tokenPositions[0..., (previous - 1) ..< previous, 0...]
                    .max(axis: -1, keepDims: true) + MLXArray(Int32(1))
                let steps = MLXArray(Int32(0) ..< Int32(count))[.newAxis, 0..., .newAxis]
                resolvedPositions = broadcast(start + steps, to: [batch, count, 3])
            } else {
                resolvedPositions = broadcast(
                    MLXArray(Int32(0) ..< Int32(count))[.newAxis, 0..., .newAxis],
                    to: [batch, count, 3])
            }
            tokenPositions = reserve(tokenPositions, used: previous, for: resolvedPositions)
            tokenPositions![0..., previous ..< offset, 0...] = resolvedPositions
        }

        return keys![0..., ..<offset, 0...]
    }

    /// The pooled keys `[B, offset / ratio, D]` of every complete block.
    func pooledBlocks(
        ratio: Int,
        pool: (MLXArray, Int, MLXArray?) -> MLXArray
    ) -> MLXArray {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
        }
        let blockCount = offset / ratio
        if blockCount > pooledCount, let keys {
            let first = pooledCount
            let blockStarts: MLXArray?
            if let tokenPositions {
                let indices = MLXArray(
                    stride(from: first * ratio, to: blockCount * ratio, by: ratio).map(Int32.init))
                blockStarts = take(tokenPositions[0..., ..<offset, 0...], indices, axis: 1)
            } else {
                blockStarts = nil
            }
            let new = pool(
                keys[0..., (first * ratio) ..< (blockCount * ratio), 0...], first, blockStarts)
            pooled = reserve(pooled, used: first, for: new)
            pooled![0..., first ..< blockCount, 0...] = new
            pooledCount = blockCount
        }
        guard let pooled else {
            preconditionFailure("Qwen4ExpIndexerKeyCache has no complete block")
        }
        return pooled[0..., ..<blockCount, 0...]
    }

    override public func innerState() -> [MLXArray] {
        [keys, pooled, tokenPositions].compactMap { $0 }
    }

    override public var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            let trimmedKeys = offset == keys.dim(1) ? keys : keys[0..., ..<offset, 0...]
            guard let tokenPositions else { return [trimmedKeys] }
            let trimmedPositions =
                offset == tokenPositions.dim(1)
                ? tokenPositions : tokenPositions[0..., ..<offset, 0...]
            return [trimmedKeys, trimmedPositions]
        }
        set {
            precondition(
                newValue.count <= 2, "Qwen4ExpIndexerKeyCache state holds at most 2 arrays")
            keys = newValue.first
            tokenPositions = newValue.count == 2 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override public var isTrimmable: Bool { true }

    @discardableResult
    override public func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        return trimmed
    }

    override public func copy() -> any KVCache {
        let new = Qwen4ExpIndexerKeyCache()
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        if let pooled, pooledCount > 0 {
            new.pooled = pooled[0..., ..<pooledCount, 0...]
            new.pooledCount = pooledCount
            new.pooledRatio = pooledRatio
        }
        return new
    }

    override public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4ExpIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

/// Select, per query, a budget of compressed key blocks.
package final class Qwen4ExpQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpRMSNorm
    let rope: RoPE
    let blockRope: RoPE
    let mrope: Qwen4ExpMRoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.indexerHeads
        headDim = args.indexerHeadDim
        tokenBudget = args.indexerBudget
        compressRatio = args.indexerCompressRatio
        blockTopK = tokenBudget / compressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (heads + args.indexerKVHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        mrope = Qwen4ExpMRoPE(
            dimensions: rotaryDim, base: args.ropeTheta, sections: args.mropeSection)
        super.init()
    }

    /// Pool raw keys `[B, n * ratio, D]` into `[B, n, D]` blocks, rotated at each block's start.
    private func pool(_ keys: MLXArray, first: Int, blockStarts: MLXArray?) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = kLayerNorm(blocks.asType(.float32).mean(axis: 2).asType(keys.dtype))
        guard let blockStarts else {
            return blockRope(pooled, offset: first)
        }
        return mrope(pooled.expandedDimensions(axis: 1), positions: blockStarts).squeezed(axis: 1)
    }

    /// A boolean mask `[B, 1, S, keys]`, or `nil` when the causal mask is enough.
    package func callAsFunction(
        _ x: MLXArray,
        cache: Qwen4ExpIndexerKeyCache?,
        positions: Qwen4ExpPositions?
    ) -> MLXArray? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        let qk = indexQKProj(x)
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        var rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            rawK = cache.append(rawK, positions: positions?.tokens)
        }
        let kvLength = rawK.dim(1)

        if kvLength <= tokenBudget {
            return nil
        }

        let blockCount = kvLength / r
        let pooled: MLXArray
        if let cache {
            pooled = cache.pooledBlocks(ratio: r, pool: pool)
        } else {
            let blockStarts: MLXArray?
            if let positions {
                let indices = MLXArray(
                    stride(from: 0, to: blockCount * r, by: r).map(Int32.init))
                blockStarts = take(positions.tokens, indices, axis: 1)
            } else {
                blockStarts = nil
            }
            pooled = pool(
                rawK[0..., ..<(blockCount * r), 0...], first: 0, blockStarts: blockStarts)
        }

        let normedQ = qLayerNorm(q).transposed(0, 2, 1, 3)
        let queries = applyQwen4Rotary(
            normedQ, offset: .scalar(offset), positions: positions, rope: rope, mrope: mrope)

        var scores = einsum(
            "bhsd,bnd->bsnh", queries.asType(.float32), pooled.asType(.float32))
        scores = maximum(scores, 0).sum(axis: -1) / Float(headDim).squareRoot()

        let queryPositions = MLXArray(Int32(offset)) + MLXArray(Int32(0) ..< Int32(S))
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let visible = broadcast(
            MLXArray(Int32(0) ..< Int32(blockCount)) .< completeBlocks[0..., .newAxis],
            to: [B, S, blockCount])
        scores = MLX.where(visible, scores, MLXArray(-Float.infinity))

        let k = Swift.min(blockTopK, blockCount)
        let top = stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let picked = takeAlong(visible, top, axis: -1)

        var tokens =
            top[.ellipsis, .newAxis].asType(.int32) * Int32(r) + MLXArray(Int32(0) ..< Int32(r))
        tokens = MLX.where(picked[.ellipsis, .newAxis], tokens, MLXArray(Int32(kvLength)))
        tokens = tokens.reshaped(B, S, -1)
        var keep = MLXArray.zeros([B, S, kvLength + 1], dtype: .bool)
        keep = putAlong(
            keep, tokens, values: broadcast(MLXArray(true), to: tokens.shape), axis: -1)
        keep = keep[.ellipsis, ..<kvLength]

        let ownStart = completeBlocks * Int32(r)
        let columns = MLXArray(Int32(0) ..< Int32(kvLength))
        let queryColumns = MLXArray(Int32(kvLength - S) ..< Int32(kvLength))[0..., .newAxis]
        let own = (columns .>= ownStart[0..., .newAxis]) .&& (columns .<= queryColumns)
        return expandedDimensions(keep .|| own, axis: 1)
    }
}

package final class Qwen4ExpAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") package var indexer: Qwen4ExpQSAIndexer
    let rope: RoPE
    let mrope: Qwen4ExpMRoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        let d = args.hiddenSize
        _qProj.wrappedValue = Linear(d, heads * headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, d, bias: false)
        _qNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        mrope = Qwen4ExpMRoPE(
            dimensions: rotaryDim, base: args.ropeTheta, sections: args.mropeSection)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CacheList?,
        positions: Qwen4ExpPositions?
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        let kvCache = cache?[0]
        let indexerCache = cache.map { list -> Qwen4ExpIndexerKeyCache in
            guard let keys = list[1] as? Qwen4ExpIndexerKeyCache else {
                preconditionFailure(
                    "qwen4_exp attention cache must come from newCache(parameters:)")
            }
            return keys
        }

        let qSplit = qProj(x).reshaped(B, S, heads, -1).split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, S, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, S, kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = kvCache?.ropeOffset
        queries = applyQwen4Rotary(
            queries, offset: offset, positions: positions, rope: rope, mrope: mrope)
        keys = applyQwen4Rotary(
            keys, offset: offset, positions: positions, rope: rope, mrope: mrope)

        let sparse = indexer(x, cache: indexerCache, positions: positions)

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
            mask: sparse.map { .array($0) } ?? mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
    }
}

// MARK: - Gated DeltaNet

/// The last `n` steps of `x`; a right-padded row ends at its length.
private func keepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis] + MLXArray(Int32(0) ..< Int32(n))
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

final class Qwen4ExpGatedDeltaNet: Module {
    let numValueHeads: Int
    let numKeyHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4ExpRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen4ExpTextConfiguration) {
        numValueHeads = args.linearNumValueHeads
        numKeyHeads = args.linearNumKeyHeads
        keyHeadDim = args.linearKeyHeadDim
        valueHeadDim = args.linearValueHeadDim
        keyDim = keyHeadDim * numKeyHeads
        valueDim = valueHeadDim * numValueHeads
        convKernelSize = args.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        let d = args.hiddenSize

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(d, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(d, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(d, numValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(d, numValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([numValueHeads])
        _norm.wrappedValue = Qwen4ExpRMSNormGated(
            dimensions: valueHeadDim, activation: args.outputGateType, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, d, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: ArraysCache?) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        var mixedQKV = inProjQKV(x)
        let z = inProjZ(x).reshaped(B, S, numValueHeads, valueHeadDim)
        let b = inProjB(x)
        let a = inProjA(x)

        let convState =
            cache?[0] ?? MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: x.dtype)
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        if let cache {
            cache[0] = keepLast(convInput, n: convKernelSize - 1, lengths: cache.currentLengths)
        }
        let convOut = silu(conv1d(convInput))

        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        var k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        q =
            MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps)
        k = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps)

        let (out, state) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
            state: cache?[1], mask: mask, useKernel: !training)
        if let cache {
            cache[1] = state
            cache.advance(S)
        }

        return outProj(norm(out, gate: z).reshaped(B, S, -1))
    }
}

// MARK: - MLP and MoE

final class Qwen4ExpMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4ExpMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4ExpTextConfiguration) {
        topK = args.numExpertsPerTok
        normTopkProb = args.normTopkProb
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts)
        _sharedExpert.wrappedValue = Qwen4ExpMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = gate(x.asType(.float32))
        let indices = stopGradient(
            argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        let weights: MLXArray
        if normTopkProb {
            weights = softmax(takeAlong(logits, indices, axis: -1), axis: -1)
        } else {
            weights = takeAlong(softmax(logits, axis: -1), indices, axis: -1)
        }
        let routed = (switchMLP(x, indices) * weights[.ellipsis, .newAxis]).sum(axis: -2)
            .asType(x.dtype)
        return routed + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }
}

// MARK: - Hyper-connections

final class Qwen4ExpGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true) {
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (useCombine ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        super.init()
    }

    func callAsFunction(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let normed = hcNorm(hyper)
        let down = inputMixWeightDown(normed)
        var w = silu(down[.ellipsis, ..<lowrank] / Float(hc))
        w = sigmoid(inputMixWeightUp(w))
        let prefix = Array(w.shape.dropLast())
        w = w.reshaped(prefix + [hc, d])
        let mixed = (w * normed.reshaped(prefix + [hc, d])).mean(axis: -2)
        guard useCombine else { return (mixed, nil) }
        return (mixed, 2 * sigmoid(down[.ellipsis, lowrank...] / Float(hc)))
    }
}

private func injectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
    hyper
        + (x[.ellipsis, .newAxis, 0...] * inject[.ellipsis, .newAxis])
        .reshaped(Array(x.shape.dropLast()) + [-1])
}

// MARK: - N-gram embedding (PLE)

package enum Qwen4ExpNGramHash {
    package static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    package static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    package static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    package static let layerSeedPrime = 10007

    package static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    package static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    package static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    package static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
        var result: [Int] = []
        var seen = 0
        var candidate = start
        while result.count < count {
            if isPrime(candidate) {
                if seen >= skip { result.append(candidate) }
                seen += 1
            }
            candidate += 1
        }
        return result
    }
}

package final class Qwen4ExpNGramEmbedding: Module {
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    package let headVocabSizes: [Int]

    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Embedding]

    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads

        let sizes = Qwen4ExpNGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = sizes
        _ngramEmbedding.wrappedValue = sizes.map {
            Embedding(embeddingCount: $0, dimensions: headDim)
        }

        let multipliers = Qwen4ExpNGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4ExpNGramHash.layerSeedPrime * pleLayerIndex)
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizes.map(Int64.init))
        _offsets = MLXArray(sizes.indices.map { Int64(sizes[..<$0].reduce(0, +)) })
        super.init()
    }

    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    package func callAsFunction(_ ids: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = ngramSize
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            cache[3] = keepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }

        let tokens = ngramTokens(history.asType(.int64))

        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)

        return concatenated(
            ngramEmbedding.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
            axis: -1)
    }

    package func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

package final class Qwen4ExpPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") package var pleEmbedding: Qwen4ExpNGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpRMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        d = args.hiddenSize
        hc = args.hcCount
        let hcDim = d * hc
        let k = args.pleConvKernelSize
        let dilation = args.ngramSize
        shortConvStateLength = (k - 1) * dilation
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(args, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcDim, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, d, bias: false)
        _normKey.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normQuery.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normConv.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcDim, outputChannels: hcDim, kernelSize: k, dilation: dilation,
            groups: hcDim, bias: false)
        super.init()
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = keepLast(full, n: n, lengths: cache.currentLengths)
        }
        return silu(conv1d(full))
    }

    package func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?
    ) -> MLXArray {
        var ids = ids
        if let mask {
            ids = MLX.where(mask, ids, MLXArray(pleEmbedding.eosTokenId, dtype: ids.dtype))
        }
        let embedding = pleEmbedding(ids, cache: cache)

        let prefix = Array(hidden.shape.dropLast())
        let key = normKey(keyProj(embedding)).reshaped(prefix + [hc, d])
        let value = valueProj(embedding)
        let query = normQuery(hidden).reshaped(prefix + [hc, d])

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(d).squareRoot()
        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
        var gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...]).reshaped(prefix + [-1])
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray(0, dtype: gated.dtype))
        }

        return gated + shortConv(normConv(gated), cache: cache)
    }
}

// MARK: - Decoder and Model Backbone

package final class Qwen4ExpDecoderLayer: Module {
    package let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") package var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Module & UnaryLayer
    @ModuleInfo(key: "ple") package var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, layerIndex: Int) {
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        if args.numExperts > 0 {
            _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(args)
        } else {
            _mlp.wrappedValue = Qwen4ExpMLP(
                dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        }
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4ExpPLELayer(args, pleLayerIndex: pleIndex)
        }
        _attnHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        positions: Qwen4ExpPositions?
    ) -> MLXArray {
        var h = h
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_exp linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            if let ple {
                h = h + ple(h, ids: ids, cache: cache, mask: convMask)
            }
            let (x, inject) = attnHyperConnection(h)
            h = injectResidual(h, linearAttn!(x, mask: convMask, cache: cache), inject!)
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_exp attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h)
            h = injectResidual(
                h, selfAttn!(x, mask: mask, cache: cache, positions: positions), inject!)
        }

        let (x, inject) = mlpHyperConnection(h)
        return injectResidual(h, mlp(x), inject!)
    }
}

package final class Qwen4ExpModelInner: Module {
    package let hc: Int
    package let firstAttention: Int
    package let firstLinear: Int

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    package let layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4ExpGatedResidual

    package init(_ args: Qwen4ExpTextConfiguration) {
        hc = args.hcCount
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { Qwen4ExpDecoderLayer(args, layerIndex: $0) }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        super.init()
    }

    package func callAsFunction(
        _ ids: MLXArray,
        cache: [KVCache]?,
        inputEmbeddings: MLXArray? = nil,
        positions: Qwen4ExpPositions? = nil
    ) -> MLXArray {
        var h = inputEmbeddings ?? embedTokens(ids)

        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))

        h = tiled(h, repetitions: [1, 1, hc])
        for (i, layer) in layers.enumerated() {
            h = layer(
                h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids, positions: positions)
        }
        return hyperConnectionMixer(h).mixed
    }

    package func projectLogits(_ hiddenStates: MLXArray, lmHead: Linear?) -> MLXArray {
        if let lmHead {
            return lmHead(hiddenStates)
        }
        return embedTokens.asLinear(hiddenStates)
    }

    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: layers.count { !$0.isLinear })
        }
        return layers.map { layer in
            if layer.isLinear {
                return ArraysCache(size: layer.ple == nil ? 2 : 4)
            }
            return CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache())
        }
    }
}

// MARK: - Checkpoint Sanitization

package enum Qwen4ExpCheckpoint {
    package static let excludedTextNamespaces = [
        "mtp", "model.mtp", "language_model.mtp", "language_model.model.mtp",
        "model.visual", "model.vision_tower", "visual", "vision_tower",
    ]

    package static let excludedVLMNamespaces = [
        "mtp", "model.mtp", "language_model.mtp", "language_model.model.mtp",
    ]

    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    package static func prepare(
        _ checkpoint: ModelCheckpoint,
        model: Qwen4ExpModelInner,
        configuration: Qwen4ExpTextConfiguration,
        languageModelPrefix: String = "",
        keepVision: Bool = false
    ) throws -> ModelCheckpoint {
        let hasPyTorchConv = checkpoint.weights.contains { key, value in
            key.hasSuffix("conv1d.weight") && value.ndim == 3 && value.dim(1) == 1
        }
        let fold =
            hasPyTorchConv
            || checkpoint.weights.keys.contains { key in
                key.hasPrefix("model.language_model.")
                    || (key.hasPrefix("language_model.")
                        && (key.contains(".ngram_embedding.shards.")
                            || key.hasSuffix(".ngram_embedding.weight")
                            || (configuration.pleLayerIds.isEmpty
                                && key.hasSuffix("block_inject_weight.weight"))))
            }

        // Dequantize FP8 block-scaled weights and PLE scalar scales before renaming.
        var inputCheckpoint = checkpoint
        inputCheckpoint.weights = dequantizeFP8Weights(checkpoint.weights)

        var mapped = try inputCheckpoint.mapNames { name in
            mapName(name, languageModelPrefix: languageModelPrefix, keepVision: keepVision)
        }
        var weights = filterLMHeadWeights(
            from: mapped.weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        var unstackedExperts = [String: [Int: MLXArray]]()
        var unstackedExpertQuantSources = [String: Set<String>]()

        for key in weights.keys.sorted() {
            let value = weights[key]!

            if keepVision, key.hasPrefix("vision_tower.") {
                continue
            }

            if ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value, model: model)
                weights[key] = nil
                continue
            }

            if key.hasSuffix("mlp.experts.gate_up_proj") {
                let base = key.dropLast("experts.gate_up_proj".count)
                let mid = value.dim(-2) / 2
                weights[key] = nil
                weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
                weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
                continue
            }
            if key.hasSuffix("mlp.experts.down_proj") {
                let base = key.dropLast("experts.down_proj".count)
                weights[key] = nil
                weights["\(base)switch_mlp.down_proj.weight"] = value
                continue
            }
            if let match = try?
                /^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$/
                .wholeMatch(in: key),
                let expertIndex = Int(match.2)
            {
                let mlpBase = String(match.1)
                let proj = String(match.3)
                let param = String(match.4)
                weights[key] = nil
                unstackedExperts["\(mlpBase).switch_mlp.\(proj).\(param)", default: [:]][
                    expertIndex
                ] = value
                unstackedExpertQuantSources["\(mlpBase).switch_mlp.\(proj)", default: []].insert(
                    "\(mlpBase).experts.\(expertIndex).\(proj)")
                continue
            }

            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        for (target, parts) in unstackedExperts {
            guard parts.count == configuration.numExperts else {
                throw ModelFactoryError.invalidConfiguration(
                    "qwen4_exp: \(target) has \(parts.count) experts, expected \(configuration.numExperts)"
                )
            }
            let ordered = try (0 ..< parts.count).map { index -> MLXArray in
                guard let tensor = parts[index] else {
                    throw ModelFactoryError.invalidConfiguration(
                        "qwen4_exp: missing expert \(index) for \(target)")
                }
                return tensor
            }
            weights[target] = stacked(ordered, axis: 0)
        }
        for (destination, sources) in unstackedExpertQuantSources.sorted(by: { $0.key < $1.key }) {
            try moveQuantization(
                &mapped, from: sources.sorted(), to: [destination])
        }

        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            try moveQuantization(&mapped, from: [down, inject], to: [down])
            mergeLinears(&weights, [down, inject], target: down)
        }

        for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.shards.0.weight") {
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.count {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }
            let sizes = try ngramEmbedding(forKey: key, model: model).headVocabSizes
            try moveQuantization(
                &mapped, from: (0 ..< count).map { "\(prefix)shards.\($0)" },
                to: sizes.indices.map { "\(prefix)\($0)" })
            for name in ["weight", "scales", "biases"]
            where weights["\(prefix)shards.0.\(name)"] != nil {
                let shards = try (0 ..< count).map { i in
                    guard let shard = weights.removeValue(forKey: "\(prefix)shards.\(i).\(name)")
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_exp: missing \(prefix)shards.\(i).\(name)")
                    }
                    return shard
                }
                for (h, table) in try splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        // Unsharded runtime PLE table (`save_original_format=False`).
        for key in weights.keys.sorted() where key.hasSuffix("ple_embedding.ngram_embedding.weight")
        {
            let modulePath = String(key.dropLast(".weight".count))
            let sizes = try ngramEmbedding(forKey: key, model: model).headVocabSizes
            try moveQuantization(
                &mapped, from: [modulePath], to: sizes.indices.map { "\(modulePath).\($0)" })
            for name in ["weight", "scales", "biases"]
            where weights["\(modulePath).\(name)"] != nil {
                let full = weights.removeValue(forKey: "\(modulePath).\(name)")!
                for (h, table) in try splitRows([full], sizes: sizes).enumerated() {
                    weights["\(modulePath).\(h).\(name)"] = table
                }
            }
        }

        mapped.weights = weights
        return mapped
    }

    private static func dequantizeFP8Weights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasFP8 = weights.keys.contains {
            $0.hasSuffix(".weight_scale_inv") || $0.hasSuffix("ngram_embedding.weight_scale")
        }
        guard hasFP8 else { return weights }

        var out = weights
        for key in out.keys.sorted() where key.hasSuffix(".weight_scale_inv") {
            let weightKey = String(key.dropLast("_scale_inv".count))
            guard let scaleInv = out.removeValue(forKey: key),
                let weight = out[weightKey]
            else { continue }
            out[weightKey] = dequantFP8Block128(weight, scaleInv: scaleInv)
        }
        for key in out.keys.sorted() where key.hasSuffix("ngram_embedding.weight_scale") {
            let prefix = String(key.dropLast("weight_scale".count))
            guard let scale = out.removeValue(forKey: key) else { continue }
            for target in out.keys.sorted() where target.hasPrefix(prefix) {
                guard var value = out[target] else { continue }
                if value.dtype == .uint8, target.hasSuffix(".weight") {
                    value = fromFP8(value, dtype: scale.dtype)
                }
                if value.dtype.isFloatingPoint {
                    out[target] = value * scale
                }
            }
        }
        return out
    }

    private static func dequantFP8Block128(_ weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
        let b = 128
        let m = weight.dim(0)
        let n = weight.dim(1)
        var w = fromFP8(weight, dtype: .bfloat16)
        let padM = (b - m % b) % b
        let padN = (b - n % b) % b
        if padM > 0 || padN > 0 {
            w = padded(w, widths: [.init((0, padM)), .init((0, padN))])
        }
        let rows = w.dim(0)
        let cols = w.dim(1)
        w = w.reshaped(rows / b, b, cols / b, b) * scaleInv[0..., .newAxis, 0..., .newAxis]
        return w.reshaped(rows, cols)[..<m, ..<n].asType(.bfloat16)
    }

    private static func hasNamespace(_ name: String, _ prefix: String) -> Bool {
        name == prefix || name.hasPrefix(prefix + ".")
    }

    private static func mapName(
        _ name: String, languageModelPrefix: String, keepVision: Bool
    ) -> String? {
        for mtp in ["mtp", "model.mtp", "language_model.mtp", "language_model.model.mtp"] {
            if hasNamespace(name, mtp) { return nil }
        }
        for visionPrefix in ["model.visual", "model.vision_tower", "visual", "vision_tower"] {
            if name == visionPrefix {
                return keepVision ? "vision_tower" : nil
            }
            if name.hasPrefix(visionPrefix + ".") {
                guard keepVision else { return nil }
                return "vision_tower." + name.dropFirst(visionPrefix.count + 1)
            }
        }

        var name = name
        if name == "model.language_model" {
            name = "model"
        } else if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name == "language_model" {
            return languageModelPrefix.isEmpty
                ? nil : String(languageModelPrefix.dropLast())
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }

        name = name.replacing(/\.ngram_embedding\.shard_(\d+)(\.|$)/) {
            ".ngram_embedding.shards.\($0.1)\($0.2)"
        }
        return languageModelPrefix + name
    }

    private static func ngramEmbedding(
        forKey key: String, model: Qwen4ExpModelInner
    ) throws -> Qwen4ExpNGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, model.layers.indices.contains(index),
            let ple = model.layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private static func checkNGramConstant(
        _ key: String, value: MLXArray, model: Qwen4ExpModelInner
    ) throws {
        let table = try ngramEmbedding(forKey: key, model: model)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key): the n-gram hash constants rebuilt from the config do not "
                    + "match the checkpoint (\(rebuilt.asArray(Int64.self)) vs "
                    + "\(value.asType(.int64).asArray(Int64.self))); check `seed` and the hash "
                    + "parameters")
        }
    }

    private static func moveQuantization(
        _ checkpoint: inout ModelCheckpoint, from sources: [String], to destinations: [String]
    ) throws {
        guard var settings = checkpoint.perLayerQuantization, let first = sources.first else {
            return
        }
        let quantization = settings.quantization(layer: first)
        guard sources.allSatisfy({ settings.quantization(layer: $0) == quantization }) else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(sources.joined(separator: ", ")) are stored as one layer "
                    + "but quantized differently")
        }
        for source in sources {
            settings.perLayerQuantization[source] = nil
        }
        for destination in destinations {
            settings.perLayerQuantization[destination] = quantization.map { .quantize($0) } ?? .skip
        }
        checkpoint.perLayerQuantization = settings
    }

    private static func mergeLinears(
        _ weights: inout [String: MLXArray], _ parts: [String], target: String
    ) {
        for name in ["weight", "scales", "biases"] {
            let keys = parts.map { "\($0).\(name)" }
            if keys.allSatisfy({ weights[$0] != nil }) {
                weights["\(target).\(name)"] = concatenated(
                    keys.map { weights.removeValue(forKey: $0)! }, axis: -2)
            }
        }
    }

    private static func splitRows(_ shards: [MLXArray], sizes: [Int]) throws -> [MLXArray] {
        let rows = shards[0].dim(0)
        guard sizes.reduce(0, +) <= rows * shards.count else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: n-gram shards hold \(rows * shards.count) rows, need \(sizes.reduce(0, +))"
            )
        }
        var tables: [MLXArray] = []
        var start = 0
        for size in sizes {
            let end = start + size
            let first = start / rows
            let last = (end - 1) / rows
            let pieces = (first ... last).map { i in
                shards[i][Swift.max(start - i * rows, 0) ..< Swift.min(end - i * rows, rows)]
            }
            tables.append(concatenated(pieces))
            start = end
        }
        return tables
    }
}
