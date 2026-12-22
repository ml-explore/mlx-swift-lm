// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
// The (t, h, w) positions of image prompts, the FP8 checkpoints and the shared n-gram weight
// scale follow ml-explore/mlx-lm#2141 (9e1accb7).
//
// Qwen3.8-Flash-Next and Qwen4 MoE: qwen3_next with QSA sparse attention,
// hyper-connections and an n-gram embedding (PLE).
//
// The configuration and backbone live here so that MLXLLM's `Qwen4ExpModel` and
// MLXVLM's `Qwen4MoE` share one implementation.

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
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        // transformers saves a text-only model (`qwen4_moe_text`) without `text_config`.
        self.text =
            try container.decodeIfPresent(Qwen4ExpTextConfiguration.self, forKey: .text)
            ?? Qwen4ExpTextConfiguration(from: decoder)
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
    package var numExperts: Int
    package var numExpertsPerTok: Int
    package var moeIntermediateSize: Int
    package var sharedExpertIntermediateSize: Int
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
    // config.json has no `seed`, which the n-gram hash uses.
    package var pleConvKernelSize: Int
    package var seed: Int
    package var layerTypes: [String]
    package var fullAttentionInterval: Int
    package var outputGateType: String
    package var hiddenAct: String
    package var tieWordEmbeddings: Bool
    package var mtpNumHiddenLayers: Int = 0

    // Derived from `rope_parameters` and `eos_token_id`.
    package var ropeTheta: Float = 0
    package var partialRotaryFactor: Float = 1
    // The rotary frequencies of the h and w axes in image prompts; t takes the rest.
    package var mropeSection: [Int] = [11, 11, 10]
    package var eosTokenId: Int = 0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case eosTokenIds = "eos_token_id"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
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
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
    }

    package init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
        eosTokenIds = try c.decode(StringOrNumber.self, forKey: .eosTokenIds)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        hcCount = try c.decode(Int.self, forKey: .hcCount)
        hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
        indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try c.decode(Int.self, forKey: .indexerKVHeads)
        indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try c.decode(Int.self, forKey: .indexerCompressRatio)
        ngramSize = try c.decode(Int.self, forKey: .ngramSize)
        headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
        ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
        pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
        pleLayerIds = try c.decode([Int].self, forKey: .pleLayerIds)
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        fullAttentionInterval =
            try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        mtpNumHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0

        let explicitLayerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes)
        // Transformers names the QSA layers "indexed_attention".
        let normalizedLayerTypes = explicitLayerTypes?.map {
            $0 == "indexed_attention" ? HybridAttentionSchedule.fullAttention : $0
        }
        guard hiddenLayers > 0 else {
            throw ModelFactoryError.invalidConfiguration("num_hidden_layers must be positive")
        }
        layerTypes = try HybridAttentionSchedule(
            hiddenLayerCount: hiddenLayers,
            fullAttentionInterval: fullAttentionInterval,
            explicitLayerTypes: normalizedLayerTypes?.isEmpty == false ? normalizedLayerTypes : nil
        ).layerTypes

        guard let theta = ropeParameters["rope_theta"]?.asFloat() else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c,
                debugDescription: "rope_parameters needs a numeric rope_theta")
        }
        ropeTheta = theta
        partialRotaryFactor = ropeParameters["partial_rotary_factor"]?.asFloat() ?? 1
        if case .ints(let sections) = ropeParameters["mrope_section"] {
            mropeSection = sections
        }

        switch eosTokenIds {
        case .int(let id):
            eosTokenId = id
        case .ints(let ids) where !ids.isEmpty:
            eosTokenId = ids[0]
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .eosTokenIds, in: c,
                debugDescription: "eos_token_id must be an integer or a nonempty integer list")
        }
    }
}

extension Qwen4ExpConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let args = text
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("qwen4_exp: \(message)")
        }
        // A zero or negative size reaches a division or an array shape and stops the process.
        let positive = [
            ("hidden_size", args.hiddenSize), ("num_attention_heads", args.attentionHeads),
            ("num_key_value_heads", args.kvHeads), ("head_dim", args.headDim),
            ("vocab_size", args.vocabularySize), ("num_experts", args.numExperts),
            ("linear_num_key_heads", args.linearNumKeyHeads),
            ("linear_num_value_heads", args.linearNumValueHeads),
            ("linear_conv_kernel_dim", args.linearConvKernelDim), ("hc_count", args.hcCount),
            ("indexer_head_dim", args.indexerHeadDim),
            ("ple_conv_kernel_size", args.pleConvKernelSize),
        ]
        for (name, value) in positive where value <= 0 {
            throw invalid("\(name) must be positive, got \(value)")
        }
        let nonNegative = [
            ("moe_intermediate_size", args.moeIntermediateSize),
            ("shared_expert_intermediate_size", args.sharedExpertIntermediateSize),
            ("linear_key_head_dim", args.linearKeyHeadDim),
            ("linear_value_head_dim", args.linearValueHeadDim), ("hc_lowrank", args.hcLowrank),
            ("indexer_n_heads", args.indexerHeads),
        ]
        for (name, value) in nonNegative where value < 0 {
            throw invalid("\(name) must not be negative, got \(value)")
        }
        guard args.attentionHeads % args.kvHeads == 0 else {
            throw invalid(
                "num_attention_heads \(args.attentionHeads) is not a multiple of "
                    + "num_key_value_heads \(args.kvHeads)")
        }
        guard args.linearNumValueHeads % args.linearNumKeyHeads == 0 else {
            throw invalid(
                "linear_num_value_heads \(args.linearNumValueHeads) is not a multiple of "
                    + "linear_num_key_heads \(args.linearNumKeyHeads)")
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
        // The PLE state lives in the linear-attention layer cache.
        for id in args.pleLayerIds {
            guard (1 ... args.hiddenLayers).contains(id),
                args.layerTypes[id - 1] == "linear_attention"
            else {
                throw invalid("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
            }
        }
        guard args.numExpertsPerTok >= 1, args.numExpertsPerTok <= args.numExperts else {
            throw invalid(
                "num_experts_per_tok must be between 1 and num_experts (\(args.numExperts)), "
                    + "got \(args.numExpertsPerTok)")
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio else {
            throw invalid("indexer_budget must hold at least one indexer_compress_ratio block")
        }
        guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
            throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
        }
        let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleEmbedDim % ngramHeads == 0 else {
            throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
        }
        guard args.mropeSection.count == 3 else {
            throw invalid("rope_parameters.mrope_section must have 3 entries")
        }
        // These size the rotary arrays.
        guard args.headDim > 0, args.partialRotaryFactor > 0, args.partialRotaryFactor <= 1 else {
            throw invalid("head_dim must be positive and partial_rotary_factor in (0, 1]")
        }
        let scaledHeadDim = (Float(args.headDim) * args.partialRotaryFactor).rounded(.towardZero)
        guard let rotaryDim = Int(exactly: scaledHeadDim), rotaryDim > 0,
            rotaryDim.isMultiple(of: 2)
        else {
            throw invalid("head_dim times partial_rotary_factor must be a positive even number")
        }
        guard args.mropeSection.allSatisfy({ (0 ... args.headDim).contains($0) }) else {
            throw invalid("rope_parameters.mrope_section entries must be between 0 and head_dim")
        }
    }
}

// MARK: - Norms

/// RMSNorm, optionally per `groupSize` slice; `weight` holds the folded `1 + w`.
private final class Qwen4ExpRMSNorm: Module, UnaryLayer {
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
private final class Qwen4ExpRMSNormGated: Module {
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
        return (sigmoidGate ? sigmoidGated : siluGated)(out, gate)
    }
}

private let sigmoidGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * sigmoid(gate.asType(.float32))).asType(out.dtype)
}

private let siluGated = compile(shapeless: true) { (out: MLXArray, gate: MLXArray) in
    (out * silu(gate.asType(.float32))).asType(out.dtype)
}

// MARK: - Rotary positions

/// RoPE at (t, h, w) positions, the axes interleaved (MRoPE).
private final class Qwen4ExpMRoPE {
    let dimensions: Int
    // The position axis of each frequency.
    let axis: MLXArray
    let inverseFrequencies: MLXArray

    init(dimensions: Int, base: Float, sections: [Int]) {
        self.dimensions = dimensions
        var axis = [Int32](repeating: 0, count: dimensions / 2)
        for a in 1 ... 2 {
            for i in stride(from: a, to: Swift.min(3 * sections[a], dimensions / 2), by: 3) {
                axis[i] = Int32(a)
            }
        }
        self.axis = MLXArray(axis)
        let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2)).asType(.float32)
        inverseFrequencies = 1 / pow(MLXArray(base), exponents / Float(dimensions))
    }

    /// `x` is `[B, H, S, D]`, `positions` `[B, S, 3]`.
    func callAsFunction(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let angles = take(positions, axis, axis: -1).asType(.float32) * inverseFrequencies
        let cosine = expandedDimensions(cos(angles), axis: 1).asType(x.dtype)
        let sine = expandedDimensions(sin(angles), axis: 1).asType(x.dtype)
        let half = dimensions / 2
        let x1 = x[.ellipsis, ..<half]
        let x2 = x[.ellipsis, half ..< dimensions]
        return concatenated(
            [x1 * cosine - x2 * sine, x2 * cosine + x1 * sine, x[.ellipsis, dimensions...]],
            axis: -1)
    }
}

/// The positions the attention layers rotate the new tokens to.
private enum Qwen4ExpRotary {
    /// Text only so far: the cache offset.
    case cacheOffset
    /// Text after an image: 1D RoPE at the cache offset plus each row's shift `[B]`.
    case shifted(MLXArray, positions: MLXArray)
    /// An image prompt: `[B, S, 3]` (t, h, w) positions.
    case positions(MLXArray)

    /// The (t, h, w) positions `[B, S, 3]` the indexer keeps, `nil` for text only.
    var positions: MLXArray? {
        switch self {
        case .cacheOffset: nil
        case .shifted(_, let positions), .positions(let positions): positions
        }
    }
}

private final class Qwen4ExpRotaryEmbedding {
    let rope: RoPE
    let mrope: Qwen4ExpMRoPE

    init(_ args: Qwen4ExpTextConfiguration) {
        let dimensions = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: dimensions, base: args.ropeTheta)
        mrope = Qwen4ExpMRoPE(
            dimensions: dimensions, base: args.ropeTheta, sections: args.mropeSection)
    }

    func callAsFunction(_ x: MLXArray, _ rotary: Qwen4ExpRotary, offset: RoPEOffset?) -> MLXArray {
        switch rotary {
        case .cacheOffset: applyRotaryPosition(rope, to: x, offset: offset)
        case .shifted(let shift, _):
            switch offset {
            case .batch(let offsets): rope(x, offset: offsets + shift)
            case .scalar(let offset): rope(x, offset: MLXArray(Int32(offset)) + shift)
            case nil: rope(x, offset: shift)
            }
        case .positions(let positions): mrope(x, positions: positions)
        }
    }
}

// MARK: - Fused projections

/// Several quantized projections of one input as one matmul.
///
/// The source modules become views of the fused storage, so the checkpoint topology and the
/// memory stay the same. A replaced source module, such as a LoRA adapter, turns the fusion
/// off until the model is prepared again; owners call ``invalidate()`` when their weights
/// are updated in place.
private final class Qwen4ExpFusedProjection {
    private var fused: QuantizedLinear?
    private var views: [QuantizedLinear] = []
    private var sizes: [Int] = []

    /// Fuse `linears` and install the views with `install`.
    func prepare(_ linears: [Linear], install: ([Linear]) throws -> Void) throws {
        if isReady(linears) { return }
        invalidate()
        guard let projection = fuseQuantizedLinearProjections(linears) else { return }
        try install(projection.sourceViews)
        views = projection.sourceViews
        sizes = views.map { $0.weight.dim(0) }
        fused = projection.fused
    }

    func invalidate() {
        fused = nil
        views = []
    }

    /// Whether the fusion is prepared and `linears` are still its views.
    func isReady(_ linears: [Linear]) -> Bool {
        fused != nil && linears.count == views.count
            && zip(linears, views).allSatisfy { $0 === $1 }
    }

    /// The fused module, for the state of a compiled trace.
    var modules: [Module] { fused.map { [$0] } ?? [] }

    /// The outputs of `linears` for `x`, or `nil` when the fusion does not apply.
    ///
    /// Only for fewer than 6 rows, as in decoding: mlx then runs every projection through
    /// the same matrix-vector kernel, so the outputs match the separate projections bit for
    /// bit. Its matrix kernels pick their tiling by output size, which changes the rounding.
    func callAsFunction(_ x: MLXArray, _ linears: [Linear]) -> [MLXArray]? {
        guard let fused, x.size / x.dim(-1) < 6, isReady(linears) else { return nil }
        let projected = fused(x)
        var start = 0
        return sizes.map { size in
            defer { start += size }
            return projected[.ellipsis, start ..< (start + size)]
        }
    }
}

/// The fusion state some compiled traces were built with. Concurrent evaluations share it, so
/// it is read and written under a lock.
final class Qwen4ExpTracedFusion: @unchecked Sendable {
    private let lock = NSLock()
    private var state: [Bool]?

    /// Drop `traces` when `state` differs from the one they were built with.
    func validate(_ traces: [any CompiledTraceInvalidating], for state: [Bool]) {
        lock.withLock {
            guard self.state != state else { return }
            for trace in traces {
                trace.invalidate()
            }
            self.state = state
        }
    }
}

// MARK: - QSA sparse attention

/// The raw indexer keys of one attention layer, and the pooled keys of their complete blocks.
///
/// Cache policy skips it: KV quantization and capacity would break the block indices,
/// and the Python model never quantizes these layers' caches. The pooled blocks are not
/// saved: they are rebuilt from the raw keys. After an image, the cache also keeps the
/// (t, h, w) position of every token, which the blocks rotate to and text continues from.
private final class Qwen4ExpIndexerKeyCache: BaseKVCache, GrowingAuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXLLM.Qwen4ExpIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4ExpIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 2,
            state.count < 2 || state[1].ndim == 3 && state[1].dim(1) == state[0].dim(1)
        else {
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
            "Corrupt prompt cache: Qwen4ExpIndexerKeyCache holds keys and optional positions."
        }
    }

    private var keys: MLXArray?
    // `[B, T, 3]` int32 (t, h, w) positions, from the first image on.
    private var positions: MLXArray?
    private var pooled: MLXArray?
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    /// Raw keys per pooled block, for the memory estimate only. A restored cache does not know
    /// it and counts a pooled row per token.
    private let compressRatio: Int

    init(compressRatio: Int = 1) {
        Self.register()
        self.compressRatio = compressRatio
        super.init()
    }

    /// A raw key row and any position row for each token, and a pooled row for each block.
    /// Each buffer grows in steps of `step` rows on its own, so each can hold up to `step - 1`
    /// rows more.
    var estimatedGrowth: (bytesPerToken: Int, fixedBytes: Int) {
        guard let keys, keys.dim(1) > 0 else { return (0, 0) }
        let row = keys.nbytes / keys.dim(1)
        let positionRow = positions.map { $0.nbytes / $0.dim(1) } ?? 0
        let ratio = Swift.max(compressRatio, 1)
        return (
            row + positionRow + (row + ratio - 1) / ratio,
            (step - 1) * (2 * row + positionRow)
        )
    }

    /// Whether the cache keeps token positions: an image has been seen.
    var hasPositions: Bool { positions != nil && offset > 0 }

    /// The (t, h, w) position `[B, 3]` of the last token.
    var lastPosition: MLXArray? {
        guard let positions, offset > 0 else { return nil }
        return positions[0..., offset - 1, 0...]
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

    /// Append `newKeys` `[B, S, D]` and return every key so far. `newPositions` `[B, S, 3]`
    /// are the new tokens' (t, h, w) positions, required once the cache keeps positions.
    func append(_ newKeys: MLXArray, positions newPositions: MLXArray?) -> MLXArray {
        let previous = offset
        keys = reserve(keys, used: previous, for: newKeys)
        offset += newKeys.dim(1)
        keys![0..., previous ..< offset, 0...] = newKeys
        if let newPositions {
            if positions == nil, previous > 0 {
                // Text before the first image sits at its index on every axis.
                let index = broadcast(
                    MLXArray.arange(0, previous, dtype: .int32).reshaped(1, previous, 1),
                    to: [newKeys.dim(0), previous, 3])
                positions = reserve(nil, used: 0, for: index)
                positions![0..., ..<previous, 0...] = index
            }
            positions = reserve(positions, used: previous, for: newPositions)
            positions![0..., previous ..< offset, 0...] = newPositions.asType(.int32)
        } else {
            precondition(positions == nil, "Qwen4ExpIndexerKeyCache needs the token positions")
        }
        return keys![0..., ..<offset, 0...]
    }

    /// The pooled keys `[B, offset / ratio, D]` of every complete block.
    ///
    /// `pool(keys, first, starts)` pools the raw keys of the blocks from `first` on;
    /// `starts` holds the (t, h, w) positions of their first tokens when the cache keeps
    /// positions. It runs only on blocks completed since the last call.
    func pooledBlocks(ratio: Int, pool: (MLXArray, Int, MLXArray?) -> MLXArray) -> MLXArray {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
        }
        let blockCount = offset / ratio
        if blockCount > pooledCount, let keys {
            let first = pooledCount
            let rows = (first * ratio) ..< (blockCount * ratio)
            let starts = positions.map { $0[0..., rows, 0...][0..., .stride(by: ratio), 0...] }
            let new = pool(keys[0..., rows, 0...], first, starts)
            pooled = reserve(pooled, used: first, for: new)
            pooled![0..., first ..< blockCount, 0...] = new
            pooledCount = blockCount
        }
        guard let pooled else {
            preconditionFailure("Qwen4ExpIndexerKeyCache has no complete block")
        }
        return pooled[0..., ..<blockCount, 0...]
    }

    override func innerState() -> [MLXArray] {
        [keys, positions, pooled].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            return [keys, positions].compactMap { buffer in
                buffer.map { offset == $0.dim(1) ? $0 : $0[0..., ..<offset, 0...] }
            }
        }
        set {
            precondition(newValue.count <= 2, "Qwen4ExpIndexerKeyCache state holds two arrays")
            keys = newValue.first
            positions = newValue.count > 1 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override var isTrimmable: Bool { true }

    // A block that loses a token is pooled again once it is complete.
    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        if offset == 0 {
            positions = nil
        }
        return trimmed
    }

    override func copy() -> any KVCache {
        let new = Qwen4ExpIndexerKeyCache(compressRatio: compressRatio)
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

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4ExpIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

/// Select, per query, a budget of compressed key blocks.
private final class Qwen4ExpQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4ExpRMSNorm
    let rotary: Qwen4ExpRotaryEmbedding
    // Block n starts at position n * compress_ratio.
    let blockRope: RoPE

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
        rotary = Qwen4ExpRotaryEmbedding(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        super.init()
    }

    /// Pool raw keys `[B, n * ratio, D]` into `[B, n, D]` blocks, the first being block `first`.
    /// Each block rotates to its first token: `starts` `[B, n, 3]` after an image.
    private func pool(_ keys: MLXArray, first: Int, starts: MLXArray?) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = kLayerNorm(blocks.asType(.float32).mean(axis: 2).asType(keys.dtype))
        guard let starts else {
            return blockRope(pooled, offset: first)
        }
        return rotary.mrope(expandedDimensions(pooled, axis: 1), positions: starts)[0..., 0]
    }

    /// The queries and pooled block keys the selection scores, after the new keys are cached,
    /// or `nil` when every visible token fits in the budget.
    private func prepare(
        _ x: MLXArray, projected: MLXArray?, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary
    ) -> (queries: MLXArray, pooled: MLXArray, offset: Int, kvLength: Int)? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        let qk = projected ?? indexQKProj(x)
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        // One key head (`indexer_kv_heads` is 1).
        var rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            rawK = cache.append(rawK, positions: position.positions)
        }
        let kvLength = rawK.dim(1)

        // Every visible token fits in the budget: the causal mask is enough.
        if kvLength <= tokenBudget {
            return nil
        }

        // Left padding is not supported, so each row's blocks start at position 0.
        let blockCount = kvLength / r
        let pooled =
            cache?.pooledBlocks(ratio: r) { pool($0, first: $1, starts: $2) }
            ?? pool(
                rawK[0..., ..<(blockCount * r), 0...], first: 0,
                starts: position.positions.map {
                    $0[0..., ..<(blockCount * r), 0...][0..., .stride(by: r), 0...]
                })

        let queries = rotary(
            qLayerNorm(q).transposed(0, 2, 1, 3), position, offset: .scalar(offset))
        return (queries, pooled, offset, kvLength)
    }

    /// The blocks a few decoded tokens of one row read, for ``qwen4ExpQSADecodeAttention``, or
    /// `nil` when the causal mask is enough.
    func decodeBlocks(
        _ x: MLXArray, projected: MLXArray?, cache: Qwen4ExpIndexerKeyCache,
        rotary position: Qwen4ExpRotary
    ) -> Qwen4ExpBlockSelection? {
        guard
            let (queries, pooled, offset, _) = prepare(
                x, projected: projected, cache: cache, rotary: position)
        else { return nil }
        let blockCount = pooled.dim(1)
        let scores = qwen4ExpQSABlockScores(
            queries: queries[0], keys: pooled[0], first: offset, ratio: compressRatio)
        let k = Swift.min(blockTopK, blockCount)
        let top = argPartition(scores, kth: blockCount - k, axis: -1)[0..., (blockCount - k)...]
        return Qwen4ExpBlockSelection(top: stopGradient(top), first: offset)
    }

    /// The key positions each query reads, or `nil` when the causal mask is enough.
    func callAsFunction(
        _ x: MLXArray, projected: MLXArray? = nil, cache: Qwen4ExpIndexerKeyCache?,
        rotary position: Qwen4ExpRotary
    ) -> Qwen4ExpSelection? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        guard
            let (queries, pooled, offset, kvLength) = prepare(
                x, projected: projected, cache: cache, rotary: position)
        else { return nil }
        let blockCount = kvLength / r

        // Per block: the sum over heads of relu(q.k), as one matmul.
        let blockKeys = expandedDimensions(pooled.asType(.float32), axis: 1).swappedAxes(-1, -2)
        var scores = matmul(queries.asType(.float32), blockKeys)
        scores = maximum(scores, 0).sum(axis: 1) / Float(headDim).squareRoot()

        // Only blocks fully in the query's past.
        let queryPositions = MLXArray(Int32(offset)) + MLXArray.arange(0, S, dtype: .int32)
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let visible = broadcast(
            MLXArray.arange(0, blockCount, dtype: .int32)
                .< expandedDimensions(completeBlocks, axis: 1),
            to: [B, S, blockCount])
        scores = MLX.where(visible, scores, MLXArray(-Float.infinity))

        let k = Swift.min(blockTopK, blockCount)
        let top = stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let picked = takeAlong(visible, top, axis: -1)

        // The picked blocks, then each query's own partial block (the reference's `tail`):
        // its positions up to the query.
        let blocks = concatenated(
            [
                top.asType(.int32),
                broadcast(expandedDimensions(completeBlocks, axis: 1), to: [B, S, 1]),
            ],
            axis: -1)
        let tokens =
            (expandedDimensions(blocks, axis: -1) * Int32(r) + MLXArray.arange(0, r, dtype: .int32))
            .reshaped(B, S, -1)
        let queryColumns = expandedDimensions(
            MLXArray.arange(kvLength - S, kvLength, dtype: .int32), axis: 1)
        let blockPicked = concatenated([picked, MLXArray.ones([B, S, 1], dtype: .bool)], axis: -1)
        let valid = repeated(blockPicked, count: r, axis: -1) .&& (tokens .<= queryColumns)
        // The own block can run past the keys: those positions are masked.
        return Qwen4ExpSelection(
            tokens: minimum(tokens, Int32(kvLength - 1)), valid: stopGradient(valid))
    }
}

/// The blocks a few decoded tokens at positions `first`, `first + 1`, ... read: each token's
/// row of picked blocks `top`, then its own block up to its position.
private struct Qwen4ExpBlockSelection {
    let top: MLXArray
    let first: Int
}

/// The key positions `[B, S, K]` each query reads, and which of them are valid.
private struct Qwen4ExpSelection {
    let tokens: MLXArray
    let valid: MLXArray

    /// The selection as a boolean mask `[B, 1, S, keys]`.
    func mask(keys: Int) -> MLXArray {
        let columns = MLX.where(valid, tokens, MLXArray(Int32(keys)))
        let keep = putAlong(
            MLXArray.zeros([tokens.dim(0), tokens.dim(1), keys + 1], dtype: .bool), columns,
            values: broadcast(MLXArray(true), to: columns.shape), axis: -1)
        return expandedDimensions(keep[.ellipsis, ..<keys], axis: 1)
    }
}

private final class Qwen4ExpAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    // q_proj also carries the output gate.
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpQSAIndexer
    let rotary: Qwen4ExpRotaryEmbedding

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
        rotary = Qwen4ExpRotaryEmbedding(args)
        super.init()
    }

    private var projections: [Linear] { [qProj, kProj, vProj, indexer.indexQKProj] }
    private let inputProjection = Qwen4ExpFusedProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady(projections) }
    var fusedModules: [Module] { inputProjection.modules }

    func prepareFusedProjection() throws {
        try inputProjection.prepare(projections) { views in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                    "v_proj": .value(views[2]),
                ]), verify: [])
            try indexer.update(
                modules: ModuleChildren(values: ["index_qk_proj": .value(views[3])]),
                verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList?,
        rotary position: Qwen4ExpRotary
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        // `cache` holds the attention keys and values, then the indexer keys.
        let kvCache = cache?[0]
        let indexerCache = cache.map { list -> Qwen4ExpIndexerKeyCache in
            guard let keys = list[1] as? Qwen4ExpIndexerKeyCache else {
                preconditionFailure(
                    "qwen4_exp attention cache must come from newCache(parameters:)")
            }
            return keys
        }

        let projected = inputProjection(x, projections)
        let qSplit = (projected?[0] ?? qProj(x)).reshaped(B, S, heads, -1)
            .split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm((projected?[1] ?? kProj(x)).reshaped(B, S, kvHeads, -1))
            .transposed(0, 2, 1, 3)
        let values = (projected?[2] ?? vProj(x)).reshaped(B, S, kvHeads, -1)
            .transposed(0, 2, 1, 3)

        let offset = kvCache?.ropeOffset
        queries = rotary(queries, position, offset: offset)
        keys = rotary(keys, position, offset: offset)

        if S <= qwen4ExpKernelRows, B == 1, let indexerCache,
            let cache = kvCache as? KVCacheSimple,
            type(of: cache) == KVCacheSimple.self,
            qwen4ExpSupportsQSADecode(
                heads: heads, kvHeads: kvHeads, dims: headDim, indexerDims: indexer.headDim,
                dtype: queries.dtype)
        {
            let output: MLXArray
            if let blocks = indexer.decodeBlocks(
                x, projected: projected?[3], cache: indexerCache, rotary: position)
            {
                // A few decoded tokens read only their selected keys, by index, from the cache
                // buffers.
                _ = cache.update(keys: keys, values: values)
                output = qwen4ExpQSADecodeAttention(
                    queries: queries, keys: cache.keys!, values: cache.values!, top: blocks.top,
                    first: blocks.first, ratio: indexer.compressRatio, scale: scale)
            } else {
                output = attentionWithCacheUpdate(
                    queries: queries, keys: keys, values: values, cache: cache, scale: scale,
                    mask: mask)
            }
            return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
        }
        let selection = indexer(
            x, projected: projected?[3], cache: indexerCache, rotary: position)
        let output: MLXArray
        if let selection, S == 1, let kvCache, type(of: kvCache) == KVCacheSimple.self {
            // Decode reads only the selected keys.
            let (cachedKeys, cachedValues) = kvCache.update(keys: keys, values: values)
            let rows = expandedDimensions(selection.tokens, axis: -1)
            output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: takeAlong(cachedKeys, rows, axis: 2),
                values: takeAlong(cachedValues, rows, axis: 2), scale: scale,
                mask: .array(expandedDimensions(selection.valid, axis: 1)))
        } else if let selection, B == 1, let cache = kvCache as? KVCacheSimple,
            type(of: cache) == KVCacheSimple.self,
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: headDim, dtype: queries.dtype)
        {
            // Prefill reads only the selected keys, in one kernel, from the cache buffers.
            _ = cache.update(keys: keys, values: values)
            output = expandedDimensions(
                Qwen4ExpSparseAttention.attention(
                    queries: queries[0], keys: cache.keys![0], values: cache.values![0],
                    indices: MLX.where(selection.valid, selection.tokens, Int32(-1))[0],
                    scale: scale),
                axis: 0)
        } else {
            // The selection is causal and has no padding: it replaces `mask`.
            let keyCount = (kvCache?.offset ?? 0) + S
            output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
                mask: selection.map { .array($0.mask(keys: keyCount)) } ?? mask)
        }
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
    }
}

// MARK: - Gated DeltaNet

/// The cache slots after the first `split` tokens of a speculative verify step, which the cache
/// restores when the step's drafts are rejected.
private final class Qwen4ExpRecurrentCheckpoint {
    let split: Int
    var slots: [Int: MLXArray] = [:]

    init(split: Int) {
        self.split = split
    }

    /// The last `n` steps of `x`, the cached steps then the new ones, after `split` new ones.
    func window(_ x: MLXArray, n: Int) -> MLXArray {
        contiguous(x[0..., split ..< (split + n)])
    }

    /// Save the slots on `cache`, before it advances over the step.
    func save(to cache: ArraysCache) {
        guard let cache = cache as? MambaCache else { return }
        cache.saveSpeculativeCheckpoint(
            states: slots.keys.sorted().map { slots[$0]! }, advancedBy: split)
    }
}

/// The last `n` steps of `x`; a right-padded row ends at its length.
private func keepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        // A copy: a slice would keep all of `x` alive in the cache.
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis]
        + MLXArray.arange(0, n, dtype: .int32)
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

private final class Qwen4ExpGatedDeltaNet: Module {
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
    private let inputProjection = Qwen4ExpFusedProjection()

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

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { inputProjection.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { inputProjection.isReady([inProjQKV, inProjZ, inProjB, inProjA]) }
    var fusedModules: [Module] { inputProjection.modules }

    func prepareFusedProjection() throws {
        try inputProjection.prepare([inProjQKV, inProjZ, inProjB, inProjA]) { views in
            try update(
                modules: ModuleChildren(values: [
                    "in_proj_qkv": .value(views[0]), "in_proj_z": .value(views[1]),
                    "in_proj_b": .value(views[2]), "in_proj_a": .value(views[3]),
                ]), verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: ArraysCache?,
        checkpoint: Qwen4ExpRecurrentCheckpoint? = nil
    ) -> MLXArray {
        let (out, convState, recurrentState) = forward(
            x, mask: mask, convState: cache?[0], recurrentState: cache?[1],
            lengths: cache?.currentLengths, checkpoint: checkpoint)
        if let cache {
            cache[0] = convState
            cache[1] = recurrentState
            checkpoint?.save(to: cache)
            cache.advance(x.dim(1))
        }
        return out
    }

    /// The states a sequence starts from.
    func initialStates(batch: Int, dtype: DType) -> (conv: MLXArray, recurrent: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numValueHeads, valueHeadDim, keyHeadDim], dtype: .float32)
        )
    }

    /// The output and the new conv and recurrent states, without a cache. With `checkpoint`,
    /// also the states after its first tokens.
    func forward(
        _ x: MLXArray, mask: MLXArray?, convState: MLXArray?, recurrentState: MLXArray?,
        lengths: MLXArray?, checkpoint: Qwen4ExpRecurrentCheckpoint? = nil
    ) -> (MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let S = x.dim(1)
        let projections = [inProjQKV, inProjZ, inProjB, inProjA]
        let projected = inputProjection(x, projections) ?? projections.map { $0(x) }
        // A few tokens run the rest of the step in one kernel.
        if mask == nil, lengths == nil, !training, let convState, let recurrentState,
            qwen4ExpSupportsGatedDeltaNet(
                qkv: projected[0], convState: convState, state: recurrentState,
                convWeight: conv1d.weight,
                parameters: [projected[1], projected[2], projected[3], aLog, dtBias, norm.weight],
                keyHeads: numKeyHeads, valueHeads: numValueHeads, keyHeadDim: keyHeadDim,
                valueHeadDim: valueHeadDim, sigmoidGate: norm.sigmoidGate)
        {
            let step = qwen4ExpGatedDeltaNet(
                qkv: projected[0], z: projected[1], b: projected[2], a: projected[3],
                convState: convState, convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias,
                state: recurrentState, normWeight: norm.weight, keyHeads: numKeyHeads,
                valueHeads: numValueHeads, keyHeadDim: keyHeadDim, valueHeadDim: valueHeadDim,
                normEps: norm.eps, checkpointAfter: checkpoint?.split)
            if let checkpoint, let (conv, recurrent) = step.checkpoint {
                checkpoint.slots[0] = conv
                checkpoint.slots[1] = recurrent
            }
            return (outProj(step.y), step.convState, step.state)
        }

        var mixedQKV = projected[0]
        let z = projected[1].reshaped(B, S, numValueHeads, valueHeadDim)
        let b = projected[2]
        let a = projected[3]

        let convState = convState ?? initialStates(batch: B, dtype: x.dtype).conv
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        let newConvState = keepLast(convInput, n: convKernelSize - 1, lengths: lengths)
        let convOut = silu(conv1d(convInput))

        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        var k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        // normalize_qk: rmsNorm adds eps to mean(x^2), the reference l2norm to sum(x^2).
        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        q =
            MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps)
        k = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps)

        let out: MLXArray
        let state: MLXArray
        if let checkpoint {
            // Two steps of the recurrence, which runs token by token at verify widths.
            let s = checkpoint.split
            let (head, middle) = gatedDeltaUpdate(
                q: q[0..., ..<s], k: k[0..., ..<s], v: v[0..., ..<s], a: a[0..., ..<s],
                b: b[0..., ..<s], aLog: aLog, dtBias: dtBias, state: recurrentState,
                useKernel: !training)
            let (tail, last) = gatedDeltaUpdate(
                q: q[0..., s...], k: k[0..., s...], v: v[0..., s...], a: a[0..., s...],
                b: b[0..., s...], aLog: aLog, dtBias: dtBias, state: middle,
                useKernel: !training)
            checkpoint.slots[0] = checkpoint.window(convInput, n: convKernelSize - 1)
            checkpoint.slots[1] = middle
            out = concatenated([head, tail], axis: 1)
            state = last
        } else {
            (out, state) = gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: recurrentState, mask: mask, useKernel: !training)
        }
        return (outProj(norm(out, gate: z).reshaped(B, S, -1)), newConvState, state)
    }
}

// MARK: - MoE

private final class Qwen4ExpMLP: Module, UnaryLayer {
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

private final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4ExpMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4ExpTextConfiguration) {
        topK = args.numExpertsPerTok
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        let switchMLP = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts)
        // As mlx-lm: a few tokens, such as a speculative verify step, read their experts
        // unsorted, which is faster below 64 routes.
        switchMLP.minimumSortedRoutes = 64
        _switchMLP.wrappedValue = switchMLP
        _sharedExpert.wrappedValue = Qwen4ExpMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.size == x.dim(-1) else { return forward(x) }
        // Decoding runs as one compiled trace, which merges the elementwise steps.
        tracedFusion.validate([compiledForward], for: fusionState)
        return compiledForward(self, x)
    }

    private let tracedFusion = Qwen4ExpTracedFusion()
    private let compiledForward = CompiledTrace<Qwen4ExpSparseMoeBlock>(
        state: { [$0] + $0.fusedModules }
    ) { block, arguments in
        [block.forward(arguments[0])]
    }

    func forward(_ x: MLXArray) -> MLXArray {
        forward(x, residual: nil)
    }

    /// With `residual`, the hyper-connection streams `hyper` with the output injected, as
    /// `connection.injectResidual(hyper, forward(x), inject)` gives them.
    func forward(
        _ x: MLXArray,
        residual: (hyper: MLXArray, inject: MLXArray, connection: Qwen4ExpGatedResidual)?
    ) -> MLXArray {
        let logits =
            type(of: gate) == Linear.self && gate.bias == nil
                && qwen4ExpSupportsRouterLogits(x, weight: gate.weight)
            ? qwen4ExpRouterLogits(x, weight: gate.weight)
            : (router.ready(for: gate) ?? gate)(x.asType(.float32))
        let indices: MLXArray
        let topLogits: MLXArray
        // A few tokens take the fused top-k row by row, as one token does.
        let experts = logits.dim(-1)
        if Device.defaultDevice().deviceType == .gpu, logits.size / experts <= qwen4ExpKernelRows,
            experts <= maxFusedRouterExperts, topK <= experts
        {
            (indices, topLogits) = fusedRouterTopK(
                selection: logits, values: logits, k: topK, normalize: false,
                order: .descending)
        } else {
            indices = stopGradient(
                argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
            topLogits = takeAlong(logits, indices, axis: -1)
        }
        if let residual,
            qwen4ExpSupportsMoEDecode(
                x, indices: indices, logits: topLogits, hyper: residual.hyper,
                inject: residual.inject, streams: residual.connection.hc),
            let weights = Qwen4ExpMoEDecodeWeights(
                gate: switchMLP.gateProj, up: switchMLP.upProj, down: switchMLP.downProj,
                sharedGate: sharedExpert.gateProj, sharedUp: sharedExpert.upProj,
                sharedDown: sharedExpert.downProj, sharedExpertGate: sharedExpertGate,
                dtype: x.dtype),
            type(of: switchMLP) == SwitchGLU.self, switchMLP.activationProduct != nil
        {
            return qwen4ExpMoEDecode(
                x, indices: indices, logits: topLogits, weights: weights, hyper: residual.hyper,
                inject: residual.inject, streams: residual.connection.hc)
        }
        let shared: MLXArray
        let sharedGate: MLXArray
        if let projected = sharedProjection(x, sharedProjections) {
            shared = sharedExpert.downProj(swiGLU(projected[0], projected[1]))
            sharedGate = projected[2]
        } else {
            shared = sharedExpert(x)
            sharedGate = sharedExpertGate(x)
        }

        // Prefill sorts the routes; unsorted routes, as in decoding, are their own order.
        let sorted =
            switchMLP.sortsRoutes(indices.size) ? switchMLP.sortedExpertOutputs(x, indices) : nil
        let routed = sorted?.output ?? switchMLP(x, indices)
        let order = sorted?.inverseOrder ?? qwen4ExpRouteIndices(indices.size)

        let y: MLXArray
        if qwen4ExpSupportsMoECombine(
            sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
            shared: shared)
        {
            if let residual,
                qwen4ExpSupportsMoECombineInject(
                    shared: shared, hyper: residual.hyper, inject: residual.inject,
                    streams: residual.connection.hc)
            {
                return qwen4ExpMoECombine(
                    sorted: routed, inverseOrder: order, logits: topLogits,
                    sharedGate: sharedGate, shared: shared,
                    residual: (residual.hyper, residual.inject, residual.connection.hc))
            }
            y = qwen4ExpMoECombine(
                sorted: routed, inverseOrder: order, logits: topLogits, sharedGate: sharedGate,
                shared: shared)
        } else {
            // The softmax of the top-k logits: the reference's renormalized top-k.
            let weights = softmax(topLogits, axis: -1)
            let unsorted =
                sorted.map {
                    scatterUnsort(x: $0.output, invOrder: $0.inverseOrder, shape: indices.shape)
                        .squeezed(axis: -2)
                } ?? routed
            y = combineExperts(unsorted, expandedDimensions(weights, axis: -1), sharedGate, shared)
        }
        guard let residual else { return y }
        return residual.connection.injectResidual(residual.hyper, y, residual.inject)
    }

    private var sharedProjections: [Linear] {
        [sharedExpert.gateProj, sharedExpert.upProj, sharedExpertGate]
    }
    private let sharedProjection = Qwen4ExpFusedProjection()
    private let router = Qwen4ExpRouterProjection()

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer {
            sharedProjection.invalidate()
            router.invalidate()
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { sharedProjection.isReady(sharedProjections) }
    var fusionState: [Bool] { [isFused, router.ready(for: gate) != nil] }
    var fusedModules: [Module] { sharedProjection.modules + router.modules }

    func prepareFusedProjection() throws {
        router.prepare(gate)
        try sharedProjection.prepare(sharedProjections) { views in
            try sharedExpert.update(
                modules: ModuleChildren(values: [
                    "gate_proj": .value(views[0]), "up_proj": .value(views[1]),
                ]), verify: [])
            try update(
                modules: ModuleChildren(values: ["shared_expert_gate": .value(views[2])]),
                verify: [])
        }
    }
}

/// The router weight in float32, as the float32 router input promotes it on every call.
///
/// The promotion keeps the layout of the transposed weight, so a float32 copy of the weight
/// gives the matmul the same operands and the same logits.
private final class Qwen4ExpRouterProjection {
    private var linear: Linear?
    private var source: MLXArray?

    func prepare(_ gate: Linear) {
        guard ready(for: gate) == nil else { return }
        invalidate()
        guard type(of: gate) == Linear.self, gate.bias == nil, gate.weight.dtype != .float32
        else { return }
        let weight = gate.weight.asType(.float32)
        eval(weight)
        linear = Linear(weight: weight)
        source = gate.weight
    }

    func invalidate() {
        linear = nil
        source = nil
    }

    /// The float32 router while `gate` still holds the weight it was made from.
    func ready(for gate: Linear) -> Linear? {
        guard let linear, let source, gate.weight === source else { return nil }
        return linear
    }

    var modules: [Module] { linear.map { [$0] } ?? [] }
}

/// `arange(count)` as uint32, made once per count: in a decode step it would be a kernel.
private func qwen4ExpRouteIndices(_ count: Int) -> MLXArray {
    routeIndicesLock.withLock {
        if let indices = routeIndices[count] { return indices }
        let indices = MLXArray.arange(0, count, dtype: .uint32)
        eval(indices)
        routeIndices[count] = indices
        return indices
    }
}

private let routeIndicesLock = NSLock()
nonisolated(unsafe) private var routeIndices = [Int: MLXArray]()

/// The routed experts weighted and summed, plus the gated shared expert.
private let combineExperts = compile(shapeless: true) {
    (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
    (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
}

// MARK: - Hyper-connections

private final class Qwen4ExpGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    // The last hc rows are the checkpoint's block inject: one matmul for both.
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear
    // An MTP head keeps its block inject apart, unquantized.
    @ModuleInfo(key: "block_inject_weight") var blockInjectWeight: Linear?
    let fusions: Qwen4ExpHyperConnectionFusions

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true, separateInject: Bool = false) {
        fusions = .forStreams(args.hcCount)
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        let mergedInject = useCombine && !separateInject
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (mergedInject ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        if useCombine && separateInject {
            _blockInjectWeight.wrappedValue = Linear(hcDim, hc, bias: false)
        }
        super.init()
    }

    /// The mixed streams `[..., d]` and, with `useCombine`, the checkpoint's block inject
    /// `[..., hc]` for ``injectResidual(_:_:_:)``.
    func callAsFunction(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let prefix = Array(hyper.shape.dropLast())
        if blockInjectWeight == nil,
            qwen4ExpSupportsHyperConnection(
                hyper, normWeight: hcNorm.weight, down: inputMixWeightDown, up: inputMixWeightUp,
                streams: hc, lowrank: lowrank)
        {
            let (mixed, down) = qwen4ExpHyperConnection(
                hyper, normWeight: hcNorm.weight, eps: hcNorm.eps, down: inputMixWeightDown,
                up: inputMixWeightUp, streams: hc, lowrank: lowrank)
            return (
                mixed.reshaped(prefix + [d]),
                useCombine ? down[0..., lowrank...].reshaped(prefix + [hc]) : nil
            )
        }
        let normed = hcNorm(hyper)
        let down = inputMixWeightDown(normed)
        let up = inputMixWeightUp(fusions.lowrankGate(down[.ellipsis, ..<lowrank]))
        let mixed = fusions.mix(up.reshaped(prefix + [hc, d]), normed.reshaped(prefix + [hc, d]))
        guard useCombine else { return (mixed, nil) }
        return (mixed, blockInjectWeight.map { $0(normed) } ?? down[.ellipsis, lowrank...])
    }

    /// ``injectResidual(_:_:_:)``, then ``callAsFunction(_:)`` on the new streams, which
    /// come back too.
    func injectAndMix(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> (
        hyper: MLXArray, mixed: MLXArray, inject: MLXArray?
    ) {
        if useCombine, blockInjectWeight == nil,
            qwen4ExpSupportsHyperConnectionStep(
                hyper, injecting: x, inject: inject, normWeight: hcNorm.weight,
                down: inputMixWeightDown, up: inputMixWeightUp, streams: hc, lowrank: lowrank)
        {
            let prefix = Array(hyper.shape.dropLast())
            let step = qwen4ExpHyperConnectionStep(
                hyper, injecting: x, inject: inject, normWeight: hcNorm.weight, eps: hcNorm.eps,
                down: inputMixWeightDown, up: inputMixWeightUp, streams: hc, lowrank: lowrank)
            return (
                step.hyper, step.mixed.reshaped(prefix + [d]),
                step.down[0..., lowrank...].reshaped(prefix + [hc])
            )
        }
        let updated = injectResidual(hyper, x, inject)
        let (mixed, newInject) = self(updated)
        return (updated, mixed, newInject)
    }

    /// Keep the checkpoint's block inject as its own layer, for a checkpoint that quantizes it
    /// apart from the mix down projection.
    func keepInjectApart() throws {
        guard useCombine, blockInjectWeight == nil else { return }
        try update(
            modules: ModuleChildren(values: [
                "input_mix_weight_down": .value(Linear(hc * d, lowrank, bias: false)),
                "block_inject_weight": .value(Linear(hc * d, hc, bias: false)),
            ]), verify: [])
    }

    /// Add `x` to every stream of `hyper`, scaled per stream by `2 * sigmoid(inject / hc)`.
    func injectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
        let prefix = Array(x.shape.dropLast())
        return fusions.inject(
            hyper.reshaped(prefix + [hc, d]), expandedDimensions(x, axis: -2),
            expandedDimensions(inject, axis: -1)
        ).reshaped(prefix + [hc * d])
    }
}

/// The elementwise steps of the hyper-connections, each compiled into one kernel.
private struct Qwen4ExpHyperConnectionFusions {
    let lowrankGate: @Sendable (MLXArray) -> MLXArray
    let mix: @Sendable (MLXArray, MLXArray) -> MLXArray
    let inject: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache = [Int: Qwen4ExpHyperConnectionFusions]()

    /// The fusions for `hc` streams, shared by the layers of every model.
    static func forStreams(_ hc: Int) -> Self {
        lock.withLock {
            if let fusions = cache[hc] { return fusions }
            let streams = Float(hc)
            let fusions = Self(
                lowrankGate: compile(shapeless: true) { silu($0 / streams) },
                mix: compile(shapeless: true) { up, normed in
                    (sigmoid(up) * normed).mean(axis: -2)
                },
                inject: compile(shapeless: true) { hyper, x, inject in
                    hyper + x * (2 * sigmoid(inject / streams))
                })
            cache[hc] = fusions
            return fusions
        }
    }
}

// MARK: - N-gram embedding (PLE)

/// splitmix64 and the n-gram hash constants, with Python's arbitrary-precision math as
/// wrapping `UInt64` arithmetic.
private enum Qwen4ExpNGramHash {
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    /// Odd hash multipliers, small enough that `token * multiplier` fits in int64.
    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    /// The primes from `start` on, skipping the first `skip` of them.
    static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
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

/// N-gram hash tables, one per head.
private final class Qwen4ExpNGramEmbedding: Module, ShardedEmbeddingCheckpoint {
    static func isEmbeddingShard(_ name: String) -> Bool {
        name.contains(".ngram_embedding.shards.") || name.contains(".ngram_embedding.shard_")
    }

    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    let headVocabSizes: [Int]
    let multipliers: [Int64]

    // Resident checkpoints use one embedding per head. Backed checkpoints can keep row shards.
    @ModuleInfo(key: "ngram_embedding") var tables: [Module]
    var ngramEmbedding: [Embedding] { tables as? [Embedding] ?? [] }

    // Not parameters: rebuilt from the config, checked in `prepareCheckpoint`.
    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    // Apply the shared scale to the selected rows before dequantization.
    private var _shardScale: MLXArray?

    init(_ args: Qwen4ExpTextConfiguration, pleLayerIndex: Int) {
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads

        // Head g of all layers takes the (g+1)-th prime from ngram_vocab_size_base on.
        let sizes = Qwen4ExpNGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = sizes
        _tables.wrappedValue = sizes.map {
            Embedding(embeddingCount: $0, dimensions: headDim)
        }

        let multipliers = Qwen4ExpNGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4ExpNGramHash.layerSeedPrime * pleLayerIndex)
        self.multipliers = multipliers
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizes.map(Int64.init))
        _offsets = MLXArray(sizes.indices.map { Int64(sizes[..<$0].reduce(0, +)) })
        super.init()
    }

    /// x[t], x[t-1], ... for the new tokens; `history` starts with the n-1 tokens
    /// before them. Older tokens past an EOS read as EOS.
    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        // HF's `_shift_right_ignore_eos`, at the new positions only.
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    func callAsFunction(
        _ ids: MLXArray, cache: ArraysCache?, checkpoint: Qwen4ExpRecurrentCheckpoint? = nil
    ) -> MLXArray {
        let n = ngramSize
        // Slot 3 holds `token ^ eos`: XOR with eos again gives the token, and the
        // zeros that batching puts in a new row read as EOS (no tokens yet).
        // Sampled tokens can arrive as int64; the slot stays int32 so its state keeps one dtype.
        let ids = ids.asType(.int32)
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            cache[3] = keepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }
        if let checkpoint {
            checkpoint.slots[3] = checkpoint.window(history, n: n - 1) ^ eosTokenId
        }

        if ngramSize >= 2,
            qwen4ExpSupportsNGramEmbedding(ngramEmbedding, headsPerNgram: headsPerNgram)
        {
            return qwen4ExpNGramEmbedding(
                history: history, tables: ngramEmbedding, multipliers: multipliers,
                sizes: headVocabSizes, ngramSize: n, headsPerNgram: headsPerNgram,
                eos: eosTokenId)
        }
        let tokens = ngramTokens(history.asType(.int64))

        // Step s gives the hash of the (s+1)-gram.
        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)
        #if canImport(Darwin)
        if let shards = tables as? [FileBackedEmbeddingShard] {
            return FileBackedEmbeddingShard.lookup(
                hashed + _offsets, in: shards, scale: _shardScale)
        }
        #endif

        return concatenated(
            ngramEmbedding.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
            axis: -1)
    }

    #if canImport(Darwin)
    /// Keep a complete, unchanged affine table in checkpoint order. If any mapping fails,
    /// leave the weights untouched for the ordinary per-head path.
    func useShards(
        in weights: inout [String: MLXArray], prefix: String, sources: [String],
        quantization: BaseConfiguration.Quantization, storage: CheckpointTensorStorage
    ) throws -> Bool {
        let scale = weights[prefix + "weight_scale"]
        if let scale, scale.size != 1 || scale.ndim > 2 { return false }
        guard let dimensions = ngramEmbedding.first?.shape.1 else { return false }
        var shards = [FileBackedEmbeddingShard]()
        for path in sources {
            guard let weight = weights[path + ".weight"], let scales = weights[path + ".scales"],
                let biases = weights[path + ".biases"], weights[path + ".weight_scale_inv"] == nil,
                let shard = FileBackedEmbeddingShard(
                    weight: weight, scales: scales, biases: biases, dimensions: dimensions,
                    quantization: quantization, storage: storage)
            else { return false }
            if let first = shards.first,
                shard.weight.shape != first.weight.shape || shard.dtype != first.dtype
            {
                return false
            }
            shards.append(shard)
        }
        guard let first = shards.first,
            first.weight.dim(0) * shards.count >= headVocabSizes.reduce(0, +)
        else { return false }
        try update(
            modules: ModuleChildren(values: ["ngram_embedding": .array(shards.map { .value($0) })]),
            verify: [])
        weights[prefix + "weight_scale"] = nil
        _shardScale = scale.flatMap {
            $0.dtype == first.dtype && $0.item(Float.self) == 1 ? nil : $0
        }
        for (i, shard) in shards.enumerated() {
            for (name, value) in shard.parameters().flattened() {
                weights["\(sources[i]).\(name)"] = nil
                weights["\(prefix)\(i).\(name)"] = value
            }
        }
        return true
    }
    #endif

    /// The constant a checkpoint stores under `name`, rebuilt from the config.
    func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

private final class Qwen4ExpPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpNGramEmbedding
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

    private func shortConv(
        _ x: MLXArray, cache: ArraysCache?, checkpoint: Qwen4ExpRecurrentCheckpoint?
    ) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = keepLast(full, n: n, lengths: cache.currentLengths)
        }
        if let checkpoint {
            checkpoint.slots[2] = checkpoint.window(full, n: n)
        }
        return silu(conv1d(full))
    }

    func callAsFunction(
        _ hidden: MLXArray, ids: MLXArray, cache: ArraysCache?, mask: MLXArray?,
        checkpoint: Qwen4ExpRecurrentCheckpoint? = nil
    ) -> MLXArray {
        var ids = ids
        if let mask {
            // Padding reads as EOS, like the start of a prompt.
            ids = MLX.where(mask, ids, MLXArray(pleEmbedding.eosTokenId, dtype: ids.dtype))
        }
        let embedding = pleEmbedding(ids, cache: cache, checkpoint: checkpoint)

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

        return gated + shortConv(normConv(gated), cache: cache, checkpoint: checkpoint)
    }
}

// MARK: - Model

private final class Qwen4ExpDecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4ExpSparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, layerIndex: Int, separateInject: Bool = false) {
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(args)
        // `ple_layer_ids` counts layers from 1.
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4ExpPLELayer(args, pleLayerIndex: pleIndex)
        }
        _attnHyperConnection.wrappedValue = Qwen4ExpGatedResidual(
            args, separateInject: separateInject)
        _mlpHyperConnection.wrappedValue = Qwen4ExpGatedResidual(
            args, separateInject: separateInject)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        rotary: Qwen4ExpRotary,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        // Decoding one token runs the layer as compiled traces, which merge the elementwise
        // steps. The attention and its caches stay outside: the caches grow every token.
        if h.dim(0) == 1, h.dim(1) <= qwen4ExpKernelRows, convMask == nil {
            // The PLE keeps its own verify checkpoint, which the layer trace does not.
            if isLinear, let cache = cache as? ArraysCache, cache.currentLengths == nil,
                ple == nil || (checkpointAfter ?? h.dim(1)) >= h.dim(1) || !(cache is MambaCache)
            {
                let h = ple.map { h + $0(h, ids: ids, cache: cache, mask: nil) } ?? h
                if let out = decodeLinearLayer(h, cache: cache, checkpointAfter: checkpointAfter) {
                    return out
                }
                precondition(ple == nil, "a PLE layer decodes without a checkpoint")
            }
            if !isLinear, ple == nil, let cache = cache as? CacheList {
                return decodeAttentionLayer(h, mask: mask, cache: cache, rotary: rotary)
            }
        }
        var h = h
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_exp linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            // A speculative verify step keeps the state after its committed tokens.
            let checkpoint: Qwen4ExpRecurrentCheckpoint? =
                if let checkpointAfter, checkpointAfter < h.dim(1), convMask == nil,
                    cache is MambaCache
                {
                    Qwen4ExpRecurrentCheckpoint(split: checkpointAfter)
                } else {
                    nil
                }
            if let ple {
                h = h + ple(h, ids: ids, cache: cache, mask: convMask, checkpoint: checkpoint)
            }
            let (x, inject) = attnHyperConnection(h)
            h = attnHyperConnection.injectResidual(
                h, linearAttn!(x, mask: convMask, cache: cache, checkpoint: checkpoint), inject!)
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_exp attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h)
            h = attnHyperConnection.injectResidual(
                h, selfAttn!(x, mask: mask, cache: cache, rotary: rotary), inject!)
        }

        let (x, inject) = mlpHyperConnection(h)
        // One row outside the layer traces takes the compiled MoE block.
        if x.size == x.dim(-1) {
            return mlpHyperConnection.injectResidual(h, mlp(x), inject!)
        }
        return mlp.forward(x, residual: (h, inject!, mlpHyperConnection))
    }

    // MARK: Compiled decoding

    private var fusionState: [Bool] {
        [linearAttn?.isFused ?? false, selfAttn?.isFused ?? false] + mlp.fusionState
    }
    private var fusedModules: [Module] {
        (linearAttn?.fusedModules ?? []) + (selfAttn?.fusedModules ?? []) + mlp.fusedModules
    }
    private let tracedFusion = Qwen4ExpTracedFusion()

    /// Drop the traces when a projection fusion changed since they were built.
    private func validateTraces() {
        tracedFusion.validate(
            [
                compiledLinearLayer, compiledLinearCheckpointLayer, compiledAttentionInput,
                compiledAttentionOutput,
            ], for: fusionState)
    }

    private let compiledLinearLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil)
        return [layer.mlpBlock(arguments[0], injecting: out, inject!), convState, recurrentState]
    }

    /// A verify step: the states after its first token come back too.
    private let compiledLinearCheckpointLayer = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let checkpoint = Qwen4ExpRecurrentCheckpoint(split: 1)
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        let (out, convState, recurrentState) = layer.linearAttn!.forward(
            x, mask: nil, convState: arguments[1], recurrentState: arguments[2], lengths: nil,
            checkpoint: checkpoint)
        return [
            layer.mlpBlock(arguments[0], injecting: out, inject!), convState, recurrentState,
            checkpoint.slots[0]!,
            checkpoint.slots[1]!,
        ]
    }

    private let compiledAttentionInput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        let (x, inject) = layer.attnHyperConnection(arguments[0])
        return [x, inject!]
    }

    private let compiledAttentionOutput = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { [$0] + $0.fusedModules }
    ) { layer, arguments in
        return [layer.mlpBlock(arguments[0], injecting: arguments[1], arguments[2])]
    }

    /// The MoE block with its hyper-connection, inside a layer trace, after the attention
    /// output `out` is injected into the streams `hyper`.
    private func mlpBlock(_ hyper: MLXArray, injecting out: MLXArray, _ inject: MLXArray)
        -> MLXArray
    {
        let (h, x, mlpInject) = mlpHyperConnection.injectAndMix(hyper, out, inject)
        return mlp.forward(x, residual: (h, mlpInject!, mlpHyperConnection))
    }

    /// A few tokens through the compiled linear layer, or `nil` for a checkpoint it does not
    /// keep: a verify step keeps the states after its first token.
    private func decodeLinearLayer(_ h: MLXArray, cache: ArraysCache, checkpointAfter: Int?)
        -> MLXArray?
    {
        let checkpointed = (checkpointAfter ?? h.dim(1)) < h.dim(1) && cache is MambaCache
        guard !checkpointed || checkpointAfter == 1 else { return nil }
        validateTraces()
        let initial = linearAttn!.initialStates(batch: h.dim(0), dtype: h.dtype)
        let arguments = [h, cache[0] ?? initial.conv, cache[1] ?? initial.recurrent]
        let out =
            checkpointed
            ? compiledLinearCheckpointLayer(self, arguments) : compiledLinearLayer(self, arguments)
        cache[0] = out[1]
        cache[1] = out[2]
        if checkpointed, let cache = cache as? MambaCache {
            cache.saveSpeculativeCheckpoint(states: [out[3], out[4]], advancedBy: 1)
        }
        cache.advance(h.dim(1))
        return out[0]
    }

    private func decodeAttentionLayer(
        _ h: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: CacheList,
        rotary: Qwen4ExpRotary
    ) -> MLXArray {
        validateTraces()
        let input = compiledAttentionInput(self, [h])
        let out = selfAttn!(input[0], mask: mask, cache: cache, rotary: rotary)
        return compiledAttentionOutput(self, [h, out, input[1]])[0]
    }
}

package final class Qwen4ExpModelInner: Module {
    let configuration: Qwen4ExpTextConfiguration
    let hc: Int
    let firstAttention: Int
    let firstLinear: Int

    @ModuleInfo(key: "embed_tokens") package var embedTokens: Embedding
    fileprivate let layers: [Qwen4ExpDecoderLayer]
    // No final norm: the mixer normalizes the streams before it merges them.
    @ModuleInfo(key: "hyper_connection_mixer") fileprivate var hyperConnectionMixer:
        Qwen4ExpGatedResidual

    package init(_ args: Qwen4ExpTextConfiguration) {
        configuration = args
        hc = args.hcCount
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { Qwen4ExpDecoderLayer(args, layerIndex: $0) }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        // Prompt cache files name the indexer key cache.
        Qwen4ExpIndexerKeyCache.register()
        super.init()
    }

    /// The LoRA targets.
    package var decoderLayers: [Module] { layers }

    /// The n-gram tables of the PLE layers. Only lookups read them.
    package var ngramTables: [Embedding] {
        layers.flatMap { $0.ple?.pleEmbedding.ngramEmbedding ?? [] }
    }

    /// The number of fused projections in use.
    package var fusedProjectionCount: Int {
        layers.reduce(0) { count, layer in
            count
                + [layer.linearAttn?.isFused, layer.selfAttn?.isFused, layer.mlp.isFused]
                .count { $0 == true }
        }
    }

    /// Fuse the quantized projections that read the same input; see `Qwen4ExpFusedProjection`.
    package func prepareFusedProjections() throws {
        for layer in layers {
            try layer.linearAttn?.prepareFusedProjection()
            try layer.selfAttn?.prepareFusedProjection()
            try layer.mlp.prepareFusedProjection()
        }
    }

    /// The final hidden states of `ids` `[B, S]`.
    ///
    /// - Parameters:
    ///   - embeddings: the input embeddings, when they hold image features. The n-gram
    ///     embedding still reads `ids`.
    ///   - positions: the (t, h, w) positions `[B, S, 3]` of a prompt with an image. Without
    ///     them, text continues one past the last position the cache keeps.
    package func callAsFunction(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        forward(ids, embeddings: embeddings, cache: cache, positions: positions).mixed
    }

    /// The mixed hidden states and the hyper-connection streams `[B, L, hc * hidden]` they
    /// mix, which an MTP head reads.
    ///
    /// - Parameter checkpointAfter: in a speculative verify step, the tokens it commits; the
    ///   recurrent caches keep their state after them.
    package func forward(
        _ ids: MLXArray, embeddings: MLXArray? = nil, cache: [KVCache]?,
        positions: MLXArray? = nil, checkpointAfter: Int? = nil
    ) -> (mixed: MLXArray, streams: MLXArray) {
        var h = embeddings ?? embedTokens(ids)

        // Each kind of layer shares the mask of its first layer.
        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        // The deltanet and PLE must skip the padding.
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))
        let rotary = rotary(positions: positions, batch: h.dim(0), length: h.dim(1), cache: cache)

        h = tiled(h, repetitions: [1, 1, hc])
        for (i, layer) in layers.enumerated() {
            h = layer(
                h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids, rotary: rotary,
                checkpointAfter: checkpointAfter)
        }
        return (hyperConnectionMixer(h).mixed, h)
    }

    /// The last mixed row of the prompt `ids` `[1, L]` and the streams of every row, which an
    /// MTP head reads, prefilled in the chunks of `prefill`.
    package func prefillStreams(_ ids: MLXArray, cache: [KVCache], prefill: PrefillParameters)
        throws -> (mixed: MLXArray, streams: MLXArray)
    {
        var streams = [MLXArray]()
        let total = ids.dim(1)
        let processed = try prefill.forEachChunk(total: total) { range in
            streams.append(forward(ids[0..., range], cache: cache).streams)
            asyncEval(cache, streams)
        }
        if processed > 0 { eval(cache) }
        let last = forward(ids[0..., processed...], cache: cache)
        streams.append(last.streams)
        prefill.progress?(total, total)
        return (last.mixed[0..., (-1)..., 0...], concatenated(streams, axis: 1))
    }

    private func rotary(positions: MLXArray?, batch: Int, length: Int, cache: [KVCache]?)
        -> Qwen4ExpRotary
    {
        if let positions {
            return .positions(positions)
        }
        guard let keys = (cache?[firstAttention] as? CacheList)?[1] as? Qwen4ExpIndexerKeyCache,
            let last = keys.lastPosition
        else {
            return .cacheOffset
        }
        // Text continues one past the largest position, on every axis.
        let shift = last.max(axis: -1) + 1 - Int32(keys.offset)
        let index = MLXArray.arange(keys.offset, keys.offset + length, dtype: .int32)
        let tokens = broadcast(
            expandedDimensions(index + expandedDimensions(shift, axis: 1), axis: 2),
            to: [batch, length, 3])
        return .shifted(shift, positions: tokens)
    }

    /// The position the next text token of a one-row `cache` takes: one past the largest
    /// position after an image, else the cache offset. Reads the position back from the GPU.
    package func nextPosition(cache: [KVCache]) -> Int {
        guard let keys = (cache[firstAttention] as? CacheList)?[1] as? Qwen4ExpIndexerKeyCache
        else {
            return 0
        }
        guard let last = keys.lastPosition else {
            return keys.offset
        }
        return last.max().item(Int.self) + 1
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    package func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: layers.count { !$0.isLinear })
        }
        return layers.map { layer in
            if layer.isLinear {
                return MambaCache(size: layer.ple == nil ? 2 : 4)
            }
            return CacheList(
                KVCacheSimple(),
                Qwen4ExpIndexerKeyCache(compressRatio: configuration.indexerCompressRatio))
        }
    }
}

// MARK: - Checkpoint

extension Qwen4ExpModelInner {
    /// The components a Qwen4Exp checkpoint can carry.
    package static let components: [ModelComponent: [CheckpointComponent]] = [
        .vision: [
            CheckpointComponent(
                name: "vision_tower",
                namespaces: ["vision_tower", "model.vision_tower", "model.visual", "visual"],
                destination: "vision_tower")
        ]
    ]

    /// The checkpoint names and tensors of this model, under `model.` and `lm_head.`.
    ///
    /// With `vision`, the vision tower's tensors stay, under `vision_tower.`; without it,
    /// they are dropped. The MTP head is always dropped.
    package func prepareCheckpoint(_ checkpoint: ModelCheckpoint, vision: Bool) throws
        -> ModelCheckpoint
    {
        // HF and mlx-vlm (flat layout, `shards.{i}` n-gram names) store these norms as
        // `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
        let fold = checkpoint.weights.keys.contains { key in
            key.hasPrefix("model.language_model.")
                || (key.hasPrefix("language_model.") && key.contains(".ngram_embedding.shards."))
        }

        var checkpoint = try checkpoint.mapNames { Self.checkpointName($0, vision: vision) }
        let shardGroups = Self.ngramShards(in: checkpoint.weights)
        #if canImport(Darwin)
        // Map affine shards before the shared scale transforms their parameters.
        if let storage = checkpoint.tensorStorage, let settings = checkpoint.perLayerQuantization {
            for (prefix, sources) in shardGroups {
                guard let quantization = settings.quantization(layer: sources[0]) else { continue }
                let embedding = try ngramEmbedding(forKey: prefix)
                if try embedding.useShards(
                    in: &checkpoint.weights, prefix: prefix, sources: sources,
                    quantization: quantization, storage: storage)
                {
                    try Self.moveQuantization(
                        &checkpoint, from: sources, to: sources.indices.map { "\(prefix)\($0)" })
                }
            }
        }
        #endif
        var weights = try qwen4ExpSwitchExperts(
            qwen4ExpDecodingFP8(
                filterLMHeadWeights(
                    from: checkpoint.weights,
                    tiedWordEmbeddings: configuration.tieWordEmbeddings)),
            expertCount: configuration.numExperts)

        for key in weights.keys.sorted() {
            let value = weights[key]!

            // The n-gram hash constants: check them against the config, then drop.
            if Self.ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value)
                weights[key] = nil
                continue
            }

            // torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, Self.foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        // Merge the checkpoint's block inject into the mix down.
        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            if Self.quantizedAlike(checkpoint, weights, [down, inject]) {
                try Self.moveQuantization(&checkpoint, from: [down, inject], to: [down])
                Self.mergeLinears(&weights, [down, inject], target: down)
            } else {
                // Quantized apart, as some conversions do: the inject stays its own layer.
                try hyperConnection(at: prefix).keepInjectApart()
            }
        }

        // Split any remaining row shards into one table per head.
        for (prefix, sources) in shardGroups where weights[sources[0] + ".weight"] != nil {
            let sizes = try ngramEmbedding(forKey: prefix).headVocabSizes
            try Self.moveQuantization(
                &checkpoint, from: sources, to: sizes.indices.map { "\(prefix)\($0)" })
            // A quantized table splits its scales and biases by the same rows.
            for name in ["weight", "scales", "biases"]
            where weights["\(sources[0]).\(name)"] != nil {
                let shards = try sources.map { path in
                    guard let shard = weights.removeValue(forKey: "\(path).\(name)") else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_exp: missing \(path).\(name)")
                    }
                    return shard
                }
                for (h, table) in try Self.splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        checkpoint.weights = weights
        return checkpoint
    }

    private static func ngramShards(in weights: [String: MLXArray]) -> [(String, [String])] {
        weights.keys.filter { $0.hasSuffix("ngram_embedding.shards.0.weight") }.sorted().map {
            key in
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.count {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }
            return (prefix, (0 ..< count).map { "\(prefix)shards.\($0)" })
        }
    }

    // Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    /// The model name of a checkpoint tensor or layer, or `nil` to drop it.
    private static func checkpointName(_ name: String, vision: Bool) -> String? {
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") {
            return nil
        }
        for prefix in ["model.visual.", "model.vision_tower.", "visual.", "vision_tower."]
        where name.hasPrefix(prefix) {
            return vision ? "vision_tower." + name.dropFirst(prefix.count) : nil
        }
        var name = name
        // Prefixes: HF `model.language_model.`, mlx-vlm `language_model.`.
        if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }
        // Tensor names and per-layer quantization keys share the same shard prefix.
        return name.replacingOccurrences(
            of: ".ngram_embedding.shard_", with: ".ngram_embedding.shards.")
    }

    private func ngramEmbedding(forKey key: String) throws -> Qwen4ExpNGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, layers.indices.contains(index),
            let ple = layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private func checkNGramConstant(_ key: String, value: MLXArray) throws {
        let table = try ngramEmbedding(forKey: key)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key): the n-gram hash constants rebuilt from the config do not "
                    + "match the checkpoint (\(rebuilt.asArray(Int64.self)) vs "
                    + "\(value.asType(.int64).asArray(Int64.self))); check `seed` and the hash "
                    + "parameters")
        }
    }

    /// Give the layers `destinations` the one quantization the layers `sources` share,
    /// in place of the sources' own settings.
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

    /// Whether the layers `parts` are stored with the same quantization, so they can be merged.
    private static func quantizedAlike(
        _ checkpoint: ModelCheckpoint, _ weights: [String: MLXArray], _ parts: [String]
    ) -> Bool {
        let quantized = parts.map { weights["\($0).scales"] != nil }
        let settings = parts.map { checkpoint.perLayerQuantization?.quantization(layer: $0) }
        return Set(quantized).count == 1 && settings.allSatisfy { $0 == settings[0] }
    }

    /// The hyper-connection a checkpoint name prefix such as `model.layers.3.attn_hyper_connection.`
    /// names.
    private func hyperConnection(at prefix: Substring) throws -> Qwen4ExpGatedResidual {
        guard
            let match = prefix.wholeMatch(
                of: /model\.layers\.(\d+)\.(attn|mlp)_hyper_connection\./),
            let index = Int(match.1), layers.indices.contains(index)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(prefix)block_inject_weight is not in a decoder layer")
        }
        let layer = layers[index]
        return match.2 == "attn" ? layer.attnHyperConnection : layer.mlpHyperConnection
    }

    /// Concatenate the layers `parts` into `target` along the output axis, with their
    /// scales and biases when quantized.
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

    /// Split a table stored as equal row shards into tables of `sizes` rows.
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

// MARK: - MTP

/// A target model whose hyper-connection streams feed a Qwen4Exp MTP head.
package protocol Qwen4ExpMTPTarget: LanguageModel {
    var qwen4ExpModel: Qwen4ExpModelInner { get }
    var qwen4ExpLMHead: Linear? { get }
}

/// Throws unless `target` has the streams and the vocabulary of the head's `configuration`.
/// `weights` with FP8 weights in bfloat16: the blocks scaled by `weight_scale_inv`, and the
/// n-gram tables by their shared `weight_scale`, which also scales quantized tables.
private func qwen4ExpDecodingFP8(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    var weights = weights
    for key in weights.keys.sorted() where key.hasSuffix(".weight_scale_inv") {
        let name = String(key.dropLast("_scale_inv".count))
        let scaleInv = weights.removeValue(forKey: key)!
        if let weight = weights[name] {
            weights[name] = qwen4ExpDequantizedFP8(weight, scaleInv: scaleInv)
        }
    }
    for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.weight_scale") {
        let prefix = key.dropLast("weight_scale".count)
        let scale = weights.removeValue(forKey: key)!
        let identity = scale.size == 1 && scale.item(Float.self) == 1
        for name in weights.keys where name.hasPrefix(prefix) {
            var value = weights[name]!
            if value.dtype == .uint8, name.hasSuffix(".weight") {
                value = fromFP8(value, dtype: scale.dtype)
            }
            if value.dtype.isFloatingPoint {
                // Even a unit scale can promote the parameters to a wider type.
                let unchanged = identity && scale.dtype == value.dtype && scale.ndim <= value.ndim
                weights[name] = unchanged ? value : value * scale
            }
        }
    }
    return weights
}

/// An FP8 weight with one scale for each 128 x 128 block, in bfloat16.
private func qwen4ExpDequantizedFP8(_ weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
    let block = 128
    let (rows, columns) = (weight.dim(0), weight.dim(1))
    let padded = padded(
        fromFP8(weight, dtype: .bfloat16),
        widths: [
            .init((0, (block - rows % block) % block)),
            .init((0, (block - columns % block) % block)),
        ])
    let (paddedRows, paddedColumns) = (padded.dim(0), padded.dim(1))
    let scaled =
        padded.reshaped(paddedRows / block, block, paddedColumns / block, block)
        * scaleInv[0..., .newAxis, 0..., .newAxis]
    return scaled.reshaped(paddedRows, paddedColumns)[..<rows, ..<columns].asType(.bfloat16)
}

/// `weights` with the routed experts in the switch layout `(E, out, in)`: transformers' fused
/// `gate_up_proj` (gate, then up) and `down_proj`, and the experts FP8 checkpoints store one by one,
/// which must be exactly the `expertCount` the configuration names.
private func qwen4ExpSwitchExperts(_ weights: [String: MLXArray], expertCount: Int) throws
    -> [String: MLXArray]
{
    var weights = weights
    var experts = [String: [Int: MLXArray]]()
    for key in weights.keys.sorted() {
        let value = weights[key]!
        if key.hasSuffix("mlp.experts.gate_up_proj") {
            let base = key.dropLast("experts.gate_up_proj".count)
            let mid = value.dim(-2) / 2
            weights[key] = nil
            weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
            weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
        } else if key.hasSuffix("mlp.experts.down_proj") {
            let base = key.dropLast("experts.down_proj".count)
            weights[key] = nil
            weights["\(base)switch_mlp.down_proj.weight"] = value
        } else if let match = key.wholeMatch(
            of: /(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight/)
        {
            weights[key] = nil
            experts["\(match.1).switch_mlp.\(match.3).weight", default: [:]][Int(match.2)!] = value
        }
    }
    for (key, parts) in experts {
        let missing = (0 ..< expertCount).filter { parts[$0] == nil }
        let extra = parts.keys.filter { $0 >= expertCount }.sorted()
        guard missing.isEmpty, extra.isEmpty else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_exp: \(key) has \(parts.count) experts for num_experts \(expertCount)"
                    + (missing.isEmpty ? "" : ", missing \(missing)")
                    + (extra.isEmpty ? "" : ", unexpected \(extra)"))
        }
        weights[key] = stacked((0 ..< expertCount).compactMap { parts[$0] })
    }
    return weights
}

package func qwen4ExpValidateMTPTarget(
    _ target: any Qwen4ExpMTPTarget, configuration: Qwen4ExpTextConfiguration
) throws {
    let model = target.qwen4ExpModel.configuration
    guard model.hiddenSize == configuration.hiddenSize, model.hcCount == configuration.hcCount,
        model.vocabularySize == configuration.vocabularySize
    else {
        throw MTPDrafterCompatibilityError.incompatibleTarget(
            drafter: "Qwen4Exp MTP",
            expected: "\(configuration.hcCount) streams of \(configuration.hiddenSize) and "
                + "\(configuration.vocabularySize) tokens",
            actual: "\(model.hcCount) streams of \(model.hiddenSize) and "
                + "\(model.vocabularySize) tokens")
    }
}

/// `state` with the target's `streams` for the head, which attends over its own caches only.
package func qwen4ExpMTPState(_ state: LMOutput.State?, streams: MLXArray) -> LMOutput.State {
    var state = state ?? LMOutput.State()
    state[mtpLastHiddenStatesKey] = streams
    state[mtpSharedKVSourceIndicesKey] = [:]
    return state
}

/// The target's tensors, which an MTP head checkpoint need not read.
package let qwen4ExpMTPExcludedNamespaces = [
    "model", "language_model.model", "language_model.lm_head", "lm_head", "vision_tower",
    "visual",
]

/// The metadata of a converted head, whose norms hold `1 + w`.
package let qwen4ExpMTPConversionMetadata = [Qwen35CheckpointPolicy.normMetadataKey: "scale"]

/// Whether a head checkpoint was converted with its norms as `1 + w`.
package func qwen4ExpMTPNormsConverted(_ checkpoint: ModelCheckpoint) -> Bool {
    checkpoint.metadata[Qwen35CheckpointPolicy.normMetadataKey] == "scale"
}

/// The MTP head of Qwen4Exp: the embedding of the next token and the streams that predicted
/// it, through one QSA layer with its own caches, and the head's own mixer.
///
/// Each stream is `fc_embedding(norm(embedding)) + fc_hidden(norm(streams))`, the streams
/// normalized together. The head keeps its block inject apart from the mix down projection.
package final class Qwen4ExpMTPPredictor: Module {
    let configuration: Qwen4ExpTextConfiguration

    @ModuleInfo(key: "pre_fc_norm_embedding") private var preFCNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") private var preFCNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") private var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") private var fcHidden: Linear
    @ModuleInfo(key: "layers") private var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") private var hyperConnectionMixer:
        Qwen4ExpGatedResidual

    package init(_ args: Qwen4ExpTextConfiguration) {
        configuration = args
        var head = args
        head.hiddenLayers = max(args.mtpNumHiddenLayers, 1)
        head.layerTypes = Array(repeating: "full_attention", count: head.hiddenLayers)
        head.pleLayerIds = []
        let d = args.hiddenSize
        _preFCNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(dimensions: d, eps: args.rmsNormEps)
        _preFCNormHidden.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: args.hcCount * d, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(d, d, bias: false)
        _fcHidden.wrappedValue = Linear(d, d, bias: false)
        _layers.wrappedValue = (0 ..< head.hiddenLayers).map {
            Qwen4ExpDecoderLayer(head, layerIndex: $0, separateInject: true)
        }
        _hyperConnectionMixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        super.init()
    }

    package func newCache() -> [KVCache] {
        layers.map { _ in CacheList(KVCacheSimple(), Qwen4ExpIndexerKeyCache()) }
    }

    /// The head's streams after its layers, for `tokens` `[B, L]` and the streams `[B, L, hc *
    /// hidden]` that predicted them.
    private func callAsFunction(
        _ tokens: MLXArray, streams: MLXArray, target: any Qwen4ExpMTPTarget, cache: [KVCache]
    ) -> MLXArray {
        let embedding = fcEmbedding(preFCNormEmbedding(target.qwen4ExpModel.embedTokens(tokens)))
        let prefix = Array(streams.shape.dropLast())
        let hidden = fcHidden(
            preFCNormHidden(streams).reshaped(prefix + [configuration.hcCount, -1]))
        var h = (expandedDimensions(embedding, axis: -2) + hidden).reshaped(prefix + [-1])
        let mask = createAttentionMask(h: h, cache: (cache.first as? CacheList)?[0])
        for (layer, layerCache) in zip(layers, cache) {
            h = layer(
                h, mask: mask, convMask: nil, cache: layerCache, ids: tokens,
                rotary: .cacheOffset)
        }
        return h
    }

    /// The token the head predicts after the last row of `streams`.
    private func sample(
        _ streams: MLXArray, target: any Qwen4ExpMTPTarget, sampler: any LogitSampler
    ) -> MLXArray {
        let hidden = hyperConnectionMixer(streams[0..., (-1)..., 0...]).mixed
        guard let head = draftHead(target) else {
            return sampleMTPSeed(
                hidden: hidden, targetEmbedTokens: target.qwen4ExpModel.embedTokens,
                lmHead: target.qwen4ExpLMHead, sampler: sampler)
        }
        let common = head.common(hidden)
        let special = head.special(hidden)
        let skipped = MLXArray.full(
            Array(common.shape.dropLast()) + [head.skipped], values: MLXArray(-Float.infinity),
            dtype: common.dtype)
        let logits = concatenated([common, skipped, special], axis: -1)
        return normalizedMTPColumn(sampler.sample(logits: logits[0..., -1, 0...]))
    }

    /// The rows of the target's output projection the head drafts over: the 65,536 lowest token
    /// ids, which text mostly uses, and the special tokens from the first end token on. The
    /// target verifies every draft over the whole vocabulary.
    private struct DraftHead {
        let source: MLXArray
        let common: QuantizedLinear
        let special: QuantizedLinear
        let skipped: Int
    }

    private static let draftHeadTokens = 65536
    private let draftHeadLock = NSLock()
    private var draftHeadCache: DraftHead?

    private func draftHead(_ target: any Qwen4ExpMTPTarget) -> DraftHead? {
        guard let lmHead = target.qwen4ExpLMHead as? QuantizedLinear,
            type(of: lmHead) == QuantizedLinear.self, lmHead.bias == nil
        else { return nil }
        let first = Self.draftHeadTokens
        let special = configuration.eosTokenId
        guard first < special, special < configuration.vocabularySize else { return nil }
        return draftHeadLock.withLock {
            if let cached = draftHeadCache, cached.source === lmHead.weight { return cached }
            func rows(_ range: Range<Int>) -> QuantizedLinear {
                QuantizedLinear(
                    weight: lmHead.weight[range], scales: lmHead.scales[range],
                    biases: lmHead.biases?[range], groupSize: lmHead.groupSize,
                    bits: lmHead.bits, mode: lmHead.mode)
            }
            let head = DraftHead(
                source: lmHead.weight, common: rows(0 ..< first),
                special: rows(special ..< configuration.vocabularySize),
                skipped: special - first)
            draftHeadCache = head
            return head
        }
    }

    /// Fill the head's caches over the prompt, each token with the streams of the one before,
    /// and draft the token after `firstBonus`.
    package func prepare(
        target: any Qwen4ExpMTPTarget, promptTokens: MLXArray, targetStreams: MLXArray,
        firstBonus: MLXArray, state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        let prompt = normalizedMTPTokenBatch(promptTokens)
        guard prompt.dim(-1) > 0 else { return }
        let shifted = concatenated([prompt[0..., 1...], normalizedMTPColumn(firstBonus)], axis: 1)
        let streams = extend(shifted, streams: targetStreams, target: target, cache: state.cache)
        state.nextPosition = shifted.dim(1)
        state.seedToken = sample(streams, target: target, sampler: sampler)
        state.proposalAppended = 0
    }

    /// Extend the head's caches, which end one token before the target, over `suffixTokens`
    /// and draft the token after `firstBonus`. Each token pairs with the streams of the one
    /// before: the first with `boundaryStreams`, the last row the target held.
    package func resume(
        target: any Qwen4ExpMTPTarget, suffixTokens: MLXArray, suffixStreams: MLXArray,
        boundaryStreams: MLXArray, firstBonus: MLXArray, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> Bool {
        let suffix = normalizedMTPTokenBatch(suffixTokens)
        let length = suffix.dim(-1)
        guard length > 0, suffixStreams.dim(1) >= length, boundaryStreams.dim(1) == 1,
            state.proposalAppended == 0,
            mtpDrafterCache(state.cache, endsAt: state.nextPosition)
        else { return false }

        let tokens = concatenated([suffix, normalizedMTPColumn(firstBonus)], axis: 1)
        let streams = concatenated(
            [boundaryStreams, suffixStreams[0..., ..<length, 0...]], axis: 1)
        let last = extend(tokens, streams: streams, target: target, cache: state.cache)
        state.nextPosition += tokens.dim(1)
        state.seedToken = sample(last, target: target, sampler: sampler)
        state.proposalAppended = 0
        return mtpDrafterCache(state.cache, endsAt: state.nextPosition)
    }

    /// The head's streams of the last chunk after appending `tokens` and the `streams` that
    /// predicted them to `cache`, in prefill chunks so a long prompt never builds its whole
    /// attention at once.
    private func extend(
        _ tokens: MLXArray, streams: MLXArray, target: any Qwen4ExpMTPTarget, cache: [KVCache]
    ) -> MLXArray {
        let total = tokens.dim(1)
        let step = PrefillParameters.defaultStepSize
        var last = MLXArray()
        for start in stride(from: 0, to: total, by: step) {
            let range = start ..< min(start + step, total)
            last = self(
                tokens[0..., range], streams: streams[0..., range, 0...], target: target,
                cache: cache)
            if range.upperBound < total { asyncEval(cache) }
        }
        return last
    }

    /// The draft of the round: the token committed with the last round, or one step from
    /// `lastToken` and the target streams that predicted it.
    package func draft(
        target: any Qwen4ExpMTPTarget, lastToken: MLXArray, lastStreams: MLXArray,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        if let seed = state.seedToken {
            state.seedToken = nil
            state.proposalAppended = 0
            return seed
        }
        let streams = self(
            normalizedMTPColumn(lastToken), streams: lastStreams, target: target,
            cache: state.cache)
        state.proposalAppended = 1
        state.nextPosition += 1
        return sample(streams, target: target, sampler: sampler)
    }

    /// Keep the head's caches to the tokens the target accepted, add the ones it has not seen,
    /// and draft the next token.
    package func commit(
        target: any Qwen4ExpMTPTarget, targetStreams: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let kept = min(acceptedCount, state.proposalAppended)
        let trim = state.proposalAppended - kept
        if trim > 0 {
            trimPromptCache(state.cache, numTokens: trim)
            state.nextPosition -= trim
        }
        var tokens = normalizedMTPColumn(finalToken)
        if acceptedCount > kept {
            tokens = concatenated([draftTokens[0..., kept ..< acceptedCount], tokens], axis: 1)
        }
        let streams = self(
            tokens, streams: targetStreams[0..., kept ... acceptedCount, 0...], target: target,
            cache: state.cache)
        state.nextPosition += tokens.dim(1)
        state.seedToken = sample(streams, target: target, sampler: sampler)
        state.proposalAppended = 0
    }

    /// The head's tensors of a checkpoint, under `mtp.`, with its zero-centred norms as `1 + w`
    /// unless `normsConverted`, and its routed experts checked against `expertCount`.
    package static func prepareCheckpoint(
        _ checkpoint: ModelCheckpoint, normsConverted: Bool, expertCount: Int
    )
        throws -> ModelCheckpoint
    {
        var checkpoint = try checkpoint.mapNames { name in
            for prefix in ["language_model.mtp.", "model.mtp.", "mtp."] where name.hasPrefix(prefix)
            {
                return "mtp." + name.dropFirst(prefix.count)
            }
            return nil
        }
        checkpoint.weights = try qwen4ExpSwitchExperts(
            qwen4ExpDecodingFP8(checkpoint.weights), expertCount: expertCount)
        if !normsConverted {
            for (key, value) in checkpoint.weights where foldedNorms.contains(where: key.hasSuffix)
            {
                checkpoint.weights[key] = value + 1
            }
        }
        return checkpoint
    }

    private static let foldedNorms = [
        "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "hc_norm.weight",
        "q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight",
    ]
}
