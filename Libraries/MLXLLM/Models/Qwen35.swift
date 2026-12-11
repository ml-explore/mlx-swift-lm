//
//  Qwen35.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2026/2/9.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

private enum RopeParametersCodingKey: String, CodingKey {
    case ropeParameters = "rope_parameters"
}

public struct Qwen35TextConfiguration: Codable, Sendable {
    var modelType: String = ""
    public internal(set) var hiddenSize: Int = 4096
    public internal(set) var hiddenLayers: Int = 32
    public internal(set) var intermediateSize: Int = 14336
    public internal(set) var attentionHeads: Int = 32
    public internal(set) var kvHeads: Int = 8
    public internal(set) var linearNumValueHeads: Int = 64
    public internal(set) var linearNumKeyHeads: Int = 16
    public internal(set) var linearKeyHeadDim: Int = 192
    public internal(set) var linearValueHeadDim: Int = 128
    public internal(set) var linearConvKernelDim: Int = 4
    var rmsNormEps: Float = 1e-6
    public internal(set) var vocabularySize: Int = 151_936
    var ropeTheta: Float = 100000.0
    var partialRotaryFactor: Float = 0.25
    var maxPositionEmbeddings: Int = 131072
    var tieWordEmbeddings: Bool = false
    var attentionBias: Bool = false
    public internal(set) var headDim: Int?
    var ropeScaling: [String: StringOrNumber]?
    var fullAttentionInterval: Int = 4
    var layerTypes: [String]?
    /// The attention kind of each layer, `"linear_attention"` or `"full_attention"`.
    public internal(set) var resolvedLayerTypes: [String] = []
    public internal(set) var mtpNumHiddenLayers: Int = 0
    var mtpUseDedicatedEmbeddings: Bool = false

    // MoE fields
    public internal(set) var numExperts: Int = 0
    public internal(set) var numExpertsPerTok: Int = 0
    var decoderSparseStep: Int = 1
    public internal(set) var sharedExpertIntermediateSize: Int = 0
    public internal(set) var moeIntermediateSize: Int = 0
    var normTopkProb: Bool = true

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case decoderSparseStep = "decoder_sparse_step"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopkProb = "norm_topk_prob"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaultRopeParameters: [String: StringOrNumber] = [
            "type": .string("default"),
            "mrope_section": .ints([11, 11, 10]),
            "rope_theta": .float(100000.0),
            "partial_rotary_factor": .float(0.25),
        ]

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4096
        self.hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 32
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 14336
        self.attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 32
        self.kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 8
        self.linearNumValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 64
        self.linearNumKeyHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        self.linearKeyHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 192
        self.linearValueHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        self.linearConvKernelDim =
            try container.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 151_936
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        self.fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
        let layerSchedule = try HybridAttentionSchedule(
            hiddenLayerCount: hiddenLayers,
            fullAttentionInterval: fullAttentionInterval,
            explicitLayerTypes: layerTypes
        )
        self.resolvedLayerTypes = layerSchedule.layerTypes
        self.mtpNumHiddenLayers =
            try container.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0
        self.mtpUseDedicatedEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings) ?? false

        // MoE fields
        self.numExperts = try container.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
        self.numExpertsPerTok =
            try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 0
        self.decoderSparseStep =
            try container.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1
        self.sharedExpertIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 0
        self.moeIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true

        let ropeContainer = try decoder.container(keyedBy: RopeParametersCodingKey.self)
        let ropeParameters = try ropeContainer.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        if var ropeParameters {
            if ropeParameters["type"] == nil, let ropeType = ropeParameters["rope_type"] {
                ropeParameters["type"] = ropeType
            }
            self.ropeTheta = ropeParameters["rope_theta"]?.asFloat() ?? 100000.0
            self.partialRotaryFactor =
                ropeParameters["partial_rotary_factor"]?.asFloat() ?? 0.25
            self.ropeScaling = ropeParameters
        } else {
            self.ropeTheta =
                try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100000.0
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
            self.ropeScaling =
                try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
                ?? defaultRopeParameters
        }

        if self.headDim == nil {
            self.headDim = self.hiddenSize / self.attentionHeads
        }
    }
}

// MARK: - GatedDeltaNet

final class Qwen35GatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear

    // Inference-only physical projection. The four registered modules remain
    // as views so checkpoint, adapter, and parameter paths do not change.
    private let fusedInputProjection = FusedQuantizedLinearProjectionCache()
    var fusedInputProjectionEnabled = qwen35FourGDNEnabled

    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray

    @ModuleInfo(key: "norm") var norm: Qwen3NextRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen35TextConfiguration) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        precondition(
            numVHeads % numKHeads == 0,
            "num_v_heads (\(numVHeads)) must be divisible by num_k_heads (\(numKHeads))"
        )

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )

        _inProjQKV.wrappedValue = Linear(hiddenSize, keyDim * 2 + valueDim, bias: false)
        _inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        _inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)

        _dtBias.wrappedValue = MLXArray.ones([numVHeads])
        let a = MLXRandom.uniform(low: 0, high: 16, [numVHeads])
        _aLog.wrappedValue = log(a)

        _norm.wrappedValue = Qwen3NextRMSNormGated(dimensions: headVDim, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    private static let inputProjectionKeys: Set<String> = [
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
    ]

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer {
            fusedInputProjection.invalidateIfReplacing(
                parameters: parameters, keys: Self.inputProjectionKeys)
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        defer {
            fusedInputProjection.invalidateIfReplacing(
                moduleKey: key, keys: Self.inputProjectionKeys)
        }
        try super.updateModule(key: key, value)
    }

    var hasFusedInputProjection: Bool { fusedInputProjection.isPrepared }

    func fusedProjectionTraceState(
        registering trace: any CompiledTraceInvalidating
    ) -> [Module] {
        fusedInputProjection.traceState(registering: trace)
    }

    /// Build one physical quantized projection while retaining the four named
    /// module paths as storage-sharing views. This runs at most once between
    /// parameter/module updates; failed eligibility checks are not repeated on
    /// every token. The model loader calls this before publishing the model;
    /// forward passes never invoke it.
    @discardableResult
    func prepareFusedInputProjection() throws -> Bool {
        try fusedInputProjection.prepare(
            enabled: fusedInputProjectionEnabled,
            linears: [
                inProjQKV, inProjZ, inProjB, inProjA,
            ]
        ) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "in_proj_qkv": .value(sourceViews[0]),
                    "in_proj_z": .value(sourceViews[1]),
                    "in_proj_b": .value(sourceViews[2]),
                    "in_proj_a": .value(sourceViews[3]),
                ]), verify: [])
        }
    }

    func projectInputs(_ inputs: MLXArray, batch: Int, sequence: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        guard fusedInputProjectionEnabled, let fusedInProj = fusedInputProjection.fused else {
            return (
                inProjQKV(inputs),
                inProjZ(inputs).reshaped(batch, sequence, numVHeads, headVDim),
                inProjB(inputs),
                inProjA(inputs)
            )
        }

        let projected = fusedInProj(inputs)
        let qkvEnd = keyDim * 2 + valueDim
        let zEnd = qkvEnd + valueDim
        let bEnd = zEnd + numVHeads
        let aEnd = bEnd + numVHeads
        return (
            projected[0..., 0..., ..<qkvEnd],
            projected[0..., 0..., qkvEnd ..< zEnd].reshaped(
                batch, sequence, numVHeads, headVDim),
            projected[0..., 0..., zEnd ..< bEnd],
            projected[0..., 0..., bEnd ..< aEnd]
        )
    }

    func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        let convState =
            cache?[0] ?? zeroStates(batch: inputs.dim(0), dtype: inputs.dtype).conv
        let (out, newConvState, newRecState, checkpoint) = forward(
            inputs, convState: convState, recState: cache?[1], mask: mask,
            lengths: cache?.currentLengths, checkpointAfter: checkpointAfter)
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            if let checkpoint, let checkpointAfter {
                cache.saveSpeculativeCheckpoint(
                    convState: checkpoint.conv,
                    recurrentState: checkpoint.recurrent,
                    advancedBy: checkpointAfter)
            }
            cache.advance(inputs.dim(1))
        }
        return out
    }

    /// Zero conv/recurrent state — the shapes `callAsFunction` and
    /// `gatedDeltaUpdate` otherwise build implicitly, made explicit for the
    /// traced decode path.
    func zeroStates(batch: Int, dtype: DType) -> (conv: MLXArray, rec: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numVHeads, headVDim, headKDim], dtype: .float32)
        )
    }

    /// The GDN body with state passed explicitly in and out so it can be
    /// traced. `lengths` keeps each right-padded row's conv state at its last
    /// real token.
    func forward(
        _ x: MLXArray,
        convState: MLXArray,
        recState: MLXArray?,
        mask: MLXArray?,
        lengths: MLXArray? = nil,
        checkpointAfter: Int? = nil
    ) -> (
        output: MLXArray,
        convState: MLXArray,
        recurrentState: MLXArray,
        checkpoint: (conv: MLXArray, recurrent: MLXArray)?
    ) {
        let B = x.dim(0)
        let S = x.dim(1)

        var (qkv, z, b, a) = projectInputs(x, batch: B, sequence: S)

        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let fusedDecode =
            S == 1 && mask == nil && lengths == nil
            && (qkv.dtype == .float16 || qkv.dtype == .bfloat16)
        let (convPre, newConvState) =
            fusedDecode
            ? decodeConv(convState: convState, qkv: qkv)
            : generalConv(convState: convState, qkv: qkv, lengths: lengths)
        let convOut = silu(convPre)

        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = convSplit[0].reshaped(B, S, numKHeads, headKDim)
        let k = convSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let dtype = q.dtype
        let invScale = pow(Float(headKDim), -0.5)
        // rmsNorm adds eps to mean(x^2). The reference l2norm adds 1e-6 to
        // sum(x^2), so divide the eps by the head dim.
        let qkEps = 1e-6 / Float(headKDim)
        let qNormed =
            MLXArray(pow(invScale, 2)).asType(dtype)
            * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: qkEps)
        let kNormed =
            MLXArray(invScale).asType(dtype)
            * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: qkEps)

        let out: MLXArray
        let newRecState: MLXArray
        let checkpoint: (conv: MLXArray, recurrent: MLXArray)?
        if let split = checkpointAfter, split > 0, split < S {
            let prefixMask = mask.map { $0[0..., ..<split] }
            let suffixMask = mask.map { $0[0..., split...] }
            let (prefixOut, prefixState) = gatedDeltaUpdate(
                q: qNormed[0..., ..<split, 0..., 0...],
                k: kNormed[0..., ..<split, 0..., 0...],
                v: v[0..., ..<split, 0..., 0...],
                a: a[0..., ..<split, 0...],
                b: b[0..., ..<split, 0...],
                aLog: aLog,
                dtBias: dtBias,
                state: recState,
                mask: prefixMask,
                useKernel: !training)
            let (suffixOut, suffixState) = gatedDeltaUpdate(
                q: qNormed[0..., split..., 0..., 0...],
                k: kNormed[0..., split..., 0..., 0...],
                v: v[0..., split..., 0..., 0...],
                a: a[0..., split..., 0...],
                b: b[0..., split..., 0...],
                aLog: aLog,
                dtBias: dtBias,
                state: prefixState,
                mask: suffixMask,
                useKernel: !training)
            out = concatenated([prefixOut, suffixOut], axis: 1)
            newRecState = suffixState

            let checkpointConv: MLXArray
            if convKernelSize > 1 {
                let convInput = concatenated([convState, qkv], axis: 1)
                checkpointConv = contiguous(
                    convInput[
                        0..., split ..< (split + convKernelSize - 1), 0...])
            } else {
                checkpointConv = MLXArray.zeros([B, 0, convDim], dtype: qkv.dtype)
            }
            checkpoint = (checkpointConv, prefixState)
        } else {
            (out, newRecState) = gatedDeltaUpdate(
                q: qNormed,
                k: kNormed,
                v: v,
                a: a,
                b: b,
                aLog: aLog,
                dtBias: dtBias,
                state: recState,
                mask: mask,
                useKernel: !training)
            checkpoint = nil
        }

        let gated = norm(out, gate: z)
        return (outProj(gated.reshaped(B, S, -1)), newConvState, newRecState, checkpoint)
    }

    /// The S == 1 depthwise conv as elementwise multiply-adds, so `compile`
    /// folds it into the surrounding segment. f32 accumulation with a single
    /// final round matches `generalConv`'s `Convolution` kernel bit-for-bit
    /// for f16/bf16 (pinned by `Qwen35GDNDecodeBitwiseTests`); the kernel's
    /// own f32 accumulation orders differently, so f32 input stays on
    /// `generalConv`.
    func decodeConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        var acc =
            convState[0..., 0, 0...].asType(.float32)
            * conv1d.weight[0..., 0, 0].asType(.float32)
        for tap in 1 ..< convKernelSize {
            let row =
                tap < convKernelSize - 1
                ? convState[0..., tap, 0...] : qkv[0..., 0, 0...]
            acc = acc + row.asType(.float32) * conv1d.weight[0..., tap, 0].asType(.float32)
        }
        return (
            acc.asType(qkv.dtype).reshaped(convState.dim(0), 1, convDim),
            concatenated([convState[0..., 1..., 0...], qkv], axis: 1)
        )
    }

    /// The sliding-window conv via MLX's `Convolution` kernel — the reference
    /// `decodeConv` is pinned against.
    func generalConv(
        convState: MLXArray, qkv: MLXArray, lengths: MLXArray? = nil
    ) -> (conv: MLXArray, state: MLXArray) {
        let convInput = concatenated([convState, qkv], axis: 1)
        let nKeep = convKernelSize - 1
        let state: MLXArray
        if let lengths {
            let ends = clip(lengths, min: 0, max: qkv.dim(1))
            let positions = (ends[0..., .newAxis] + MLXArray(0 ..< nKeep))[.ellipsis, .newAxis]
            state = takeAlong(convInput, positions, axis: 1)
        } else {
            state = contiguous(convInput[0..., (-nKeep)..., 0...])
        }
        return (conv1d(convInput), state)
    }
}

// MARK: - Attention & MLP

final class Qwen35Attention: Module {
    private static let qkvProjectionKeys: Set<String> = ["q_proj", "k_proj", "v_proj"]

    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    private let fusedQKVProjection = FusedQuantizedLinearProjectionCache()

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: Qwen35TextConfiguration) {
        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.headDim = headDim
        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
        self.rope = initializeRope(
            dims: max(1, ropeDims),
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )

        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer {
            fusedQKVProjection.invalidateIfReplacing(
                parameters: parameters, keys: Self.qkvProjectionKeys)
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        defer {
            fusedQKVProjection.invalidateIfReplacing(
                moduleKey: key, keys: Self.qkvProjectionKeys)
        }
        try super.updateModule(key: key, value)
    }

    var hasFusedQKVProjection: Bool { fusedQKVProjection.isPrepared }

    func fusedProjectionTraceState(
        registering trace: any CompiledTraceInvalidating
    ) -> [Module] {
        fusedQKVProjection.traceState(registering: trace)
    }

    @discardableResult
    func prepareFusedQKVProjection(enabled: Bool = qwen35FourGDNEnabled) throws -> Bool {
        try fusedQKVProjection.prepare(
            enabled: enabled,
            linears: [qProj, kProj, vProj]
        ) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(sourceViews[0]),
                    "k_proj": .value(sourceViews[1]),
                    "v_proj": .value(sourceViews[2]),
                ]), verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let (q, gate, k, values) = projectPreRope(x)

        let offset = positionOffset.map(RoPEOffset.scalar) ?? cache?.ropeOffset
        let queries = applyRotaryPosition(rope, to: q, offset: offset)
        let keys = applyRotaryPosition(rope, to: k, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )

        return mergeHeadsAndProject(attention: output, gate: gate)
    }

    /// Projections up to (not including) rope: `x` → (queries, gate, keys,
    /// values). Rope stays outside the traced decode path on purpose: its
    /// offset moves every token, and a trace would bake it in as a constant.
    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput: MLXArray
        var keys: MLXArray
        var values: MLXArray
        if qwen35FourGDNEnabled, let fusedQKV = fusedQKVProjection.fused {
            let projected = fusedQKV(x)
            let qEnd = attentionHeads * headDim * 2
            let kvDim = kvHeads * headDim
            qProjOutput = projected[0..., 0..., ..<qEnd]
            keys = projected[0..., 0..., qEnd ..< (qEnd + kvDim)]
            values = projected[0..., 0..., (qEnd + kvDim) ..< (qEnd + 2 * kvDim)]
        } else {
            qProjOutput = qProj(x)
            keys = kProj(x)
            values = vProj(x)
        }

        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        return (queries, gate, keys, values)
    }

    /// Attention tail: head merge → output gate → output projection.
    func mergeHeadsAndProject(attention: MLXArray, gate: MLXArray) -> MLXArray {
        let merged =
            attention
            .transposed(0, 2, 1, 3)
            .reshaped(attention.dim(0), attention.dim(2), -1)
        return oProj(sigmoidMultiply(merged, gate))
    }
}

final class Qwen35MLP: Module, UnaryLayer {
    private static let gateUpProjectionKeys: Set<String> = ["gate_proj", "up_proj"]

    let hiddenDimensions: Int

    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    private let fusedGateUpProjection = FusedQuantizedLinearProjectionCache()

    init(dimensions: Int, hiddenDimensions: Int) {
        self.hiddenDimensions = hiddenDimensions
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        defer {
            fusedGateUpProjection.invalidateIfReplacing(
                parameters: parameters, keys: Self.gateUpProjectionKeys)
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        defer {
            fusedGateUpProjection.invalidateIfReplacing(
                moduleKey: key, keys: Self.gateUpProjectionKeys)
        }
        try super.updateModule(key: key, value)
    }

    var hasFusedGateUpProjection: Bool { fusedGateUpProjection.isPrepared }

    func fusedProjectionTraceState(
        registering trace: any CompiledTraceInvalidating
    ) -> [Module] {
        fusedGateUpProjection.traceState(registering: trace)
    }

    @discardableResult
    func prepareFusedGateUpProjection(enabled: Bool = qwen35FourGDNEnabled) throws -> Bool {
        try fusedGateUpProjection.prepare(
            enabled: enabled,
            linears: [gateProj, upProj]
        ) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "gate_proj": .value(sourceViews[0]),
                    "up_proj": .value(sourceViews[1]),
                ]), verify: [])
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if qwen35FourGDNEnabled, let fusedGateUp = fusedGateUpProjection.fused {
            let projected = fusedGateUp(x)
            let gate = projected[.ellipsis, ..<hiddenDimensions]
            let up = projected[.ellipsis, hiddenDimensions ..< (2 * hiddenDimensions)]
            return downProj(swiGLU(gate, up))
        }
        return downProj(swiGLU(gateProj(x), upProj(x)))
    }
}

// MARK: - SparseMoeBlock

final class Qwen35SparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen35MLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen35TextConfiguration) {
        self.normTopkProb = args.normTopkProb
        self.numExperts = args.numExperts
        self.topK = args.numExpertsPerTok

        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts
        )

        _sharedExpert.wrappedValue = Qwen35MLP(
            dimensions: args.hiddenSize,
            hiddenDimensions: args.sharedExpertIntermediateSize
        )
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Decode (S == 1) runs through a compiled trace: fusion merges the
        // elementwise chains into fewer kernels, bit-identically. Prefill
        // stays unfused — it is GEMM-bound and would pay a trace per shape.
        if x.dim(1) != 1 {
            return forward(x)
        }
        return compiledForward(self, x)
    }

    private let compiledForward: CompiledTrace<Qwen35SparseMoeBlock> = CompiledTrace(
        state: { block in
            [block]
                + block.sharedExpert.fusedProjectionTraceState(registering: block.compiledForward)
        },
        body: { block, arguments in
            [block.forward(arguments[0])]
        })

    var compiledDecodeIsCompiled: Bool { compiledForward.isCompiled }

    /// The uncompiled body; an enclosing layer trace inlines it rather than
    /// nesting this block's own compiled wrapper.
    func forward(_ x: MLXArray) -> MLXArray {
        var gates = gate(x)
        gates = MLX.softmax(gates, axis: -1, precise: true)

        let (inds, scores) = moeRouterTopK(
            gates, k: topK, normalize: normTopkProb)

        let tokenCount = x.size / x.dim(-1)
        let flatX = x.reshaped(tokenCount, x.dim(-1))
        let flatIndices = inds.reshaped(tokenCount, topK)
        let flatScores = scores.reshaped(tokenCount, topK)
        let combined = switchMLP.callAndWeightedReduce(
            flatX, flatIndices, weights: flatScores, fuseSortedReduction: true
        ).reshaped(x.shape)

        var sharedY = sharedExpert(x)
        sharedY = sigmoid(sharedExpertGate(x)) * sharedY

        return combined + sharedY
    }
}

// MARK: - Decoder Layer

final class Qwen35DecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    @ModuleInfo(key: "mlp") var mlp: Module

    init(_ args: Qwen35TextConfiguration, layerIdx: Int, forceFullAttention: Bool = false) {
        self.isLinear =
            forceFullAttention
            ? false : args.resolvedLayerTypes[layerIdx] == HybridAttentionSchedule.linearAttention

        if isLinear {
            _linearAttn.wrappedValue = Qwen35GatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen35Attention(args)
        }

        if args.numExperts > 0 {
            _mlp.wrappedValue = Qwen35SparseMoeBlock(args)
        } else {
            _mlp.wrappedValue = Qwen35MLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }

        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionOffset: Int? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        // Single-token unmasked decode runs the layer as one traced function
        // (two for full attention, split at the KV write). Everything else
        // takes the general body below.
        if x.dim(1) == 1, ssmMask == nil {
            if isLinear, let mambaCache = cache as? MambaCache {
                return decodeLinearLayer(x, cache: mambaCache)
            }
            if !isLinear, let cache, usesPlainAttentionCacheRoute(cache) {
                return decodeAttentionLayer(x, mask: attentionMask, cache: cache)
            }
        }

        let r: MLXArray
        if isLinear {
            r = linearAttn!(
                inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache,
                checkpointAfter: checkpointAfter)
        } else {
            r = selfAttn!(
                inputLayerNorm(x), mask: attentionMask, cache: cache,
                positionOffset: positionOffset)
        }

        let h = x + r
        return h + (mlp as! UnaryLayer)(postAttentionLayerNorm(h))
    }

    // MARK: - Compiled decode blocks

    private let compiledLinearLayer: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        state: { layer in
            [layer]
                + (layer.linearAttn?.fusedProjectionTraceState(
                    registering: layer.compiledLinearLayer) ?? [])
                + layer.mlpFusedProjectionTraceState(registering: layer.compiledLinearLayer)
        },
        body: { layer, arguments in
            let (out, newConvState, newRecState) = layer.linearLayerBody(
                x: arguments[0], convState: arguments[1], recState: arguments[2])
            return [out, newConvState, newRecState]
        })

    private let compiledAttentionPre: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        state: { layer in
            [layer]
                + (layer.selfAttn?.fusedProjectionTraceState(
                    registering: layer.compiledAttentionPre) ?? [])
        },
        body: { layer, arguments in
            let (queries, gate, keys, values) = layer.attentionPreBody(x: arguments[0])
            return [queries, gate, keys, values]
        })

    private let compiledAttentionPost: CompiledTrace<Qwen35DecoderLayer> = CompiledTrace(
        state: { layer in
            [layer]
                + layer.mlpFusedProjectionTraceState(registering: layer.compiledAttentionPost)
        },
        body: { layer, arguments in
            [
                layer.attentionPostBody(
                    x: arguments[0], attention: arguments[1], gate: arguments[2])
            ]
        })

    fileprivate func mlpFusedProjectionTraceState(
        registering trace: any CompiledTraceInvalidating
    ) -> [Module] {
        if let denseMLP = mlp as? Qwen35MLP {
            return denseMLP.fusedProjectionTraceState(registering: trace)
        }
        if let moe = mlp as? Qwen35SparseMoeBlock {
            return moe.sharedExpert.fusedProjectionTraceState(registering: trace)
        }
        return []
    }

    /// GDN decode layer as one traced function. A compiled function must be
    /// pure, so conv/recurrent state crosses the boundary explicitly.
    private func decodeLinearLayer(_ x: MLXArray, cache: MambaCache) -> MLXArray {
        let zero = linearAttn!.zeroStates(batch: x.dim(0), dtype: x.dtype)
        let convState = cache[0] ?? zero.conv
        let recState = cache[1] ?? zero.rec

        let out = compiledLinearLayer(self, [x, convState, recState])
        cache[0] = out[1]
        cache[1] = out[2]
        cache.advance(1)
        return out[0]
    }

    /// Full-attention decode layer: two traced functions around the KV write,
    /// which cannot live inside a trace because the cache grows every token.
    private func decodeAttentionLayer(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache
    ) -> MLXArray {
        let projected = compiledAttentionPre(self, [x])
        let attention = attentionCacheStep(
            queries: projected[0], keys: projected[2], values: projected[3],
            cache: cache, mask: mask)
        return compiledAttentionPost(self, [x, attention, projected[1]])[0]
    }

    /// The part of a full-attention decode step that cannot be traced: rope
    /// (its offset moves every token), the KV write, and the SDPA over the
    /// grown cache.
    func attentionCacheStep(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCache, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let attn = selfAttn!
        let offset = cache.ropeOffset
        return attentionWithCacheUpdate(
            queries: applyRotaryPosition(attn.rope, to: queries, offset: offset),
            keys: applyRotaryPosition(attn.rope, to: keys, offset: offset),
            values: values,
            cache: cache,
            scale: attn.scale,
            mask: mask
        )
    }

    // MARK: - Layer bodies

    func linearLayerBody(x: MLXArray, convState: MLXArray, recState: MLXArray) -> (
        MLXArray, MLXArray, MLXArray
    ) {
        let (r, newConvState, newRecState, _) = linearAttn!.forward(
            inputLayerNorm(x), convState: convState, recState: recState, mask: nil)
        let h = x + r
        return (h + mlpForward(postAttentionLayerNorm(h)), newConvState, newRecState)
    }

    /// `linearLayerBody` for an MTP verification step, also returning the
    /// recurrent checkpoint after `checkpointAfter` (0 < it < T) columns. Same
    /// ops as the general layer path, with state passed explicitly.
    func linearLayerVerifyBody(
        x: MLXArray, convState: MLXArray, recState: MLXArray, checkpointAfter: Int
    ) -> (MLXArray, MLXArray, MLXArray, (conv: MLXArray, recurrent: MLXArray)) {
        let (r, newConvState, newRecState, checkpoint) = linearAttn!.forward(
            inputLayerNorm(x), convState: convState, recState: recState, mask: nil,
            checkpointAfter: checkpointAfter)
        let h = x + r
        return (
            h + mlpForward(postAttentionLayerNorm(h)), newConvState, newRecState, checkpoint!
        )
    }

    func attentionPreBody(x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        selfAttn!.projectPreRope(inputLayerNorm(x))
    }

    /// `x` is the layer input — the residual branch around the attention block.
    func attentionPostBody(x: MLXArray, attention: MLXArray, gate: MLXArray) -> MLXArray {
        let r = selfAttn!.mergeHeadsAndProject(attention: attention, gate: gate)
        let h = x + r
        return h + mlpForward(postAttentionLayerNorm(h))
    }

    private func mlpForward(_ x: MLXArray) -> MLXArray {
        if let moe = mlp as? Qwen35SparseMoeBlock {
            return moe.forward(x)
        }
        return (mlp as! UnaryLayer)(x)
    }
}

// MARK: - Text Model

public class Qwen35TextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [Qwen35DecoderLayer]
    let norm: RMSNorm

    let ssmIdx: Int?
    let faIdx: Int?

    init(_ args: Qwen35TextConfiguration) {
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        let layers = (0 ..< args.hiddenLayers).map { layerIdx in
            Qwen35DecoderLayer(args, layerIdx: layerIdx)
        }
        self.layers = layers

        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.ssmIdx = layers.firstIndex(where: { $0.isLinear })
        self.faIdx = layers.firstIndex(where: { !$0.isLinear })

        let segments = CompiledDecodeSegment.schedule(
            linearLayers: layers.map(\.isLinear))
        self.decodeSegments = segments
        self.compiledSegments = CompiledDecodeSegmentCache(
            count: segments.count,
            state: { model, index in
                // Everything `segmentBody` reads: the layers it runs (with
                // any fused projections), the embedding, and the final norm.
                var modules = model.traceState(
                    forLayers: segments[index].layerIndices,
                    registering: model.compiledSegments)
                if index == 0 {
                    modules.append(model.embedTokens)
                }
                if index == segments.count - 1 {
                    modules.append(model.norm)
                }
                return modules
            },
            body: { model, index, arguments in
                model.segmentBody(at: index, arguments)
            })
        self.verifySegments = CompiledVerifySegmentCaches(
            count: segments.count,
            state: { model, index in
                // The same state as the decode segment.
                var modules = model.traceState(
                    forLayers: segments[index].layerIndices,
                    registering: model.verifySegments)
                if index == 0 {
                    modules.append(model.embedTokens)
                }
                if index == segments.count - 1 {
                    modules.append(model.norm)
                }
                return modules
            },
            body: { model, index, checkpointAfter, arguments in
                model.verifySegmentBody(at: index, checkpointAfter: checkpointAfter, arguments)
            })

        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache?]? = nil) -> MLXArray {
        forward(inputs, cache: cache, applyFinalNorm: true)
    }

    /// Backbone hidden states with optional final normalization.
    ///
    /// MTP state emission needs access to both the residual and the final
    /// normalized representation. The paired Qwen MTP head consumes the same
    /// post-final-norm hidden representation used by the target LM head.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache?]? = nil,
        applyFinalNorm: Bool,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        if applyFinalNorm, inputs.dim(1) == 1, let caches = cache,
            let step = decodeStep(inputs, caches)
        {
            return step
        }
        if applyFinalNorm, let caches = cache,
            let step = verifyStep(inputs, caches, checkpointAfter: checkpointAfter)
        {
            return step
        }

        var hiddenStates = embedTokens(inputs)

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let faMask =
            faIdx.map {
                createAttentionMask(h: hiddenStates, cache: cacheArray?[$0])
            } ?? .none
        let ssmMask = ssmIdx.flatMap {
            createSSMMask(h: hiddenStates, cache: cacheArray?[$0] as? MambaCache)
        }

        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask =
                layer.isLinear
                ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask, cache: cacheArray?[i],
                checkpointAfter: checkpointAfter)
        }

        return applyFinalNorm ? norm(hiddenStates) : hiddenStates
    }

    // MARK: - Whole-step decode schedule

    /// One traced piece of a decode step: the tail of the previous
    /// full-attention layer, a run of GDN layers, then the head of the next
    /// one (whose SDPA runs between this segment and the next).
    private let decodeSegments: [CompiledDecodeSegment]
    private let compiledSegments: CompiledDecodeSegmentCache<Qwen35TextModelInner>

    var compiledDecodeSegmentCount: Int { compiledSegments.compiledCount }

    /// Flat argument/result lists because `compile` takes `[MLXArray]`.
    /// In: `[x]` (token ids for segment 0), then `[attention, gate]` when
    /// opening with a full-attention tail, then `[convState, recState]` per
    /// GDN layer. Out: `[x]`, then `[newConvState, newRecState]` per GDN
    /// layer, then `[queries, gate, keys, values]` when closing with a head.
    private func segmentBody(at index: Int, _ args: [MLXArray]) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attention: args[1], gate: args[2])
        }

        var states: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let slot = segment.stateInputOffset + 2 * i
            let (out, newConvState, newRecState) = layers[layerIndex].linearLayerBody(
                x: hiddenStates, convState: args[slot], recState: args[slot + 1])
            hiddenStates = out
            states.append(newConvState)
            states.append(newRecState)
        }

        if let pre = segment.attentionPreLayer {
            let (queries, gate, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            // The next segment needs the attention layer's input for its residual.
            return [hiddenStates] + states + [queries, gate, keys, values]
        }

        if index == decodeSegments.count - 1 {
            hiddenStates = norm(hiddenStates)
        }
        return [hiddenStates] + states
    }

    /// The compile state of a trace that runs `indices`: each layer and any
    /// fused inference-only projections it owns.
    func traceState(
        forLayers indices: [Int],
        registering trace: any CompiledTraceInvalidating
    ) -> [Module] {
        indices.flatMap { index -> [Module] in
            let layer = layers[index]
            return [layer]
                + (layer.linearAttn?.fusedProjectionTraceState(registering: trace) ?? [])
                + (layer.selfAttn?.fusedProjectionTraceState(registering: trace) ?? [])
                + layer.mlpFusedProjectionTraceState(registering: trace)
        }
    }

    /// One decode step through the compiled segments, or nil when this is not
    /// the plain single-token case the schedule assumes — the caller then
    /// takes the general path. Segments split at each KV write: the cache
    /// update's in-place slice_update cannot live inside a trace, and
    /// everything else on a decode step is static-shaped, so the segments
    /// compile concretely.
    private func decodeStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        guard cache.count == layers.count else { return nil }
        // The schedule is only valid when the masks the general path would
        // build both come out empty.
        if let ssmIdx,
            createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil
        {
            return nil
        }
        if let faIdx {
            guard let faCache = cache[faIdx],
                case .none = createAttentionMask(h: inputs, cache: faCache)
            else { return nil }
        }

        // Cache kinds can change mid-generation (`maybeQuantizeKVCache` swaps
        // array entries), so eligibility is re-checked every step.
        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                // No GDN state yet (a single-token prompt): the general path
                // builds the zero states.
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else { return nil }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i], usesPlainAttentionCacheRoute(kv) else { return nil }
            }
        }

        var carry = inputs
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                args.append(mambaCache[0]!)
                args.append(mambaCache[1]!)
            }

            let outputs = compiledSegments(self, at: segmentIndex, args)

            carry = outputs[0]
            for (i, layerIndex) in segment.linearLayers.enumerated() {
                let mambaCache = mambaCaches[layerIndex]!
                mambaCache[0] = outputs[1 + 2 * i]
                mambaCache[1] = outputs[2 + 2 * i]
                mambaCache.advance(1)
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let head = segment.attentionOutputOffset
                let attention = layers[pre].attentionCacheStep(
                    queries: outputs[head], keys: outputs[head + 2],
                    values: outputs[head + 3], cache: cache[pre]!, mask: .none)
                pendingAttention = [attention, outputs[head + 1]]
            }
        }

        return carry
    }

    // MARK: - Short multi-token step (MTP verification)

    /// Widest step `verifyStep` compiles. MTP verification runs
    /// `1 + proposal depth` columns; anything wider keeps the general path
    /// rather than paying a trace per shape.
    static let maxCompiledVerifyWidth = 8

    private let verifySegments: CompiledVerifySegmentCaches<Qwen35TextModelInner>

    var compiledVerifySegmentCount: Int { verifySegments.compiledCount }

    /// `segmentBody` for a `[B, T]` verification step. Each GDN layer emits
    /// `[newConvState, newRecState, checkpointConv, checkpointRec]`, the
    /// checkpoint being the state after the first `checkpointAfter` columns.
    private func verifySegmentBody(
        at index: Int, checkpointAfter: Int, _ args: [MLXArray]
    ) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attention: args[1], gate: args[2])
        }

        var states: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let slot = segment.stateInputOffset + 2 * i
            let (out, newConvState, newRecState, checkpoint) = layers[layerIndex]
                .linearLayerVerifyBody(
                    x: hiddenStates, convState: args[slot], recState: args[slot + 1],
                    checkpointAfter: checkpointAfter)
            hiddenStates = out
            states += [newConvState, newRecState, checkpoint.conv, checkpoint.recurrent]
        }

        if let pre = segment.attentionPreLayer {
            let (queries, gate, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            return [hiddenStates] + states + [queries, gate, keys, values]
        }

        if index == decodeSegments.count - 1 {
            hiddenStates = norm(hiddenStates)
        }
        return [hiddenStates] + states
    }

    /// A short multi-token step through compiled segments, or nil when the
    /// general path must run it. This is the MTP verification shape:
    /// `[lastCommitted, proposals...]` per row, no padded rows, every GDN
    /// layer already holding state. It obeys the same cache constraints as
    /// `decodeStep`: KV writes and SDPA run between segments, GDN state
    /// crosses each segment explicitly, and the recurrent checkpoint the
    /// general path would save is saved from the segment's outputs.
    private func verifyStep(
        _ inputs: MLXArray, _ cache: [KVCache?], checkpointAfter: Int?
    ) -> MLXArray? {
        guard inputs.ndim == 2, cache.count == layers.count else { return nil }
        let width = inputs.dim(1)
        // Only MTP verification asks for a recurrent checkpoint; other short
        // steps (a prompt tail, a short follow-up turn) keep the general path.
        guard width > 1, width <= Self.maxCompiledVerifyWidth,
            let split = checkpointAfter, split > 0, split < width
        else { return nil }
        // The segments run the GDN layers unmasked. `makeMask` returns a mask
        // whenever per-row lengths are set, so padded or length-tracked rows
        // always come back here as non-nil and take the general path.
        if let ssmIdx,
            createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil
        {
            return nil
        }

        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else { return nil }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i], usesPlainAttentionCacheRoute(kv) else { return nil }
            }
        }
        // The general path builds this mask once from the full-attention
        // cache and uses it for every attention layer; so does this one.
        let faMask =
            faIdx.map { createAttentionMask(h: inputs, cache: cache[$0]) } ?? .none

        var carry = inputs
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                args.append(mambaCache[0]!)
                args.append(mambaCache[1]!)
            }

            let outputs = verifySegments(self, at: segmentIndex, checkpointAfter: split, args)

            carry = outputs[0]
            for (i, layerIndex) in segment.linearLayers.enumerated() {
                let mambaCache = mambaCaches[layerIndex]!
                let base = 1 + 4 * i
                mambaCache[0] = outputs[base]
                mambaCache[1] = outputs[base + 1]
                mambaCache.saveSpeculativeCheckpoint(
                    convState: outputs[base + 2],
                    recurrentState: outputs[base + 3],
                    advancedBy: split)
                mambaCache.advance(width)
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                // Four outputs per GDN layer here, not the decode schedule's
                // two, so `attentionOutputOffset` does not apply.
                let head = 1 + 4 * segment.linearLayers.count
                let attention = layers[pre].attentionCacheStep(
                    queries: outputs[head], keys: outputs[head + 2],
                    values: outputs[head + 3], cache: cache[pre]!, mask: faMask)
                pendingAttention = [attention, outputs[head + 1]]
            }
        }

        return carry
    }
}

public class Qwen35TextModel: Module, LLMModel, KVCacheDimensionProvider,
    InputOnlyEmbeddingsProviding
{
    public var inputOnlyEmbeddings: [Embedding] { lmHead == nil ? [] : [model.embedTokens] }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart {
        .compressed(
            headDim: configuration.headDim ?? configuration.hiddenSize
                / configuration.attentionHeads)
    }

    public let model: Qwen35TextModelInner
    /// The text model's geometry.
    public let configuration: Qwen35TextConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Qwen35TextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen35TextModelInner(args)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var out = model(inputs, cache: cache)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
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

    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        let emitDrafterState = state?[mtpEmitFlagKey] ?? false
        let hiddenStates: MLXArray
        if emitDrafterState {
            // The final norm inside `forward` is the same `norm` applied to
            // the same hidden state; requesting it there lets a short
            // verification step run through the compiled segments.
            hiddenStates = model.forward(
                input.tokens, cache: cache, applyFinalNorm: true,
                checkpointAfter: state?[mtpCacheCheckpointIndexKey])
        } else {
            hiddenStates = model(input.tokens, cache: cache)
        }

        let projection: Module = lmHead ?? model.embedTokens
        let projectionInput =
            lastTokenOnly && !emitDrafterState
            ? quantizedVocabularyProjectionInput(hiddenStates, projection: projection)
            : hiddenStates
        let logits: MLXArray
        if let lmHead {
            logits = lmHead(projectionInput)
        } else {
            logits = model.embedTokens.asLinear(projectionInput)
        }

        guard emitDrafterState else {
            return LMOutput(logits: logits)
        }

        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hiddenStates
        outState[mtpSharedKVStatesKey] = qwen35SharedKVState(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVOffsetsKey] = qwen35SharedKVOffsets(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVSourceIndicesKey] =
            model.faIdx.map {
                ["full_attention": $0]
            } ?? [:]
        return LMOutput(logits: logits, state: outState)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            // Full-attention layers honor maxKVSize; GDN / linear layers keep
            // a fixed recurrent state that cannot be token-windowed.
            return try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
        }
    }

    public func prepare() throws {
        for layer in model.layers {
            if let linearAttn = layer.linearAttn {
                _ = try linearAttn.prepareFusedInputProjection()
            }
            if let selfAttn = layer.selfAttn {
                _ = try selfAttn.prepareFusedQKVProjection()
            }
            if let denseMLP = layer.mlp as? Qwen35MLP {
                _ = try denseMLP.prepareFusedGateUpProjection()
            } else if let moe = layer.mlp as? Qwen35SparseMoeBlock {
                _ = try moe.sharedExpert.prepareFusedGateUpProjection()
            }
        }
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen35CheckpointPolicy.excludedTargetNamespaces
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            checkpoint, layout: .text, tiedWordEmbeddings: configuration.tieWordEmbeddings)
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasUnsanitizedConv1d = weights.contains { key, value in
            key.contains("conv1d.weight") && value.dim(-1) != 1
        }
        // MTP tensors are not proof of a raw checkpoint: a converted checkpoint can
        // keep them (the framework uses them for speculative decoding), and shifting
        // its already-shifted norms a second time produces garbage tokens. The conv1d
        // layout is the reliable signal on its own.
        let shouldShiftNormWeights = hasUnsanitizedConv1d

        var weights = Qwen35CheckpointPolicy.targetWeights(weights)

        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        let normKeys = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        for k in Array(weights.keys) {
            guard let v = weights[k] else { continue }
            if k.contains("conv1d.weight") && v.dim(-1) != 1 {
                weights[k] = v.movedAxis(source: 2, destination: 1)
                continue
            }
            if shouldShiftNormWeights
                && normKeys.contains(where: { k.hasSuffix($0) })
                && v.ndim == 1
            {
                weights[k] = v + MLXArray(1, dtype: v.dtype)
            }
        }

        return weights
    }
}

private func qwen35SharedKVState(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: (MLXArray, MLXArray)] {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return [:]
    }
    let state = cache[fullAttentionIndex].state
    guard state.count == 2 else {
        return [:]
    }
    return ["full_attention": (state[0], state[1])]
}

private func qwen35SharedKVOffsets(
    cache: [KVCache]?,
    fullAttentionIndex: Int?
) -> [String: Int]? {
    guard let cache, let fullAttentionIndex, fullAttentionIndex < cache.count else {
        return nil
    }
    return ["full_attention": cache[fullAttentionIndex].offset]
}

extension Qwen35TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen35TextModel: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen35CheckpointPolicy.components
    }
}

extension Qwen35TextModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

// MARK: - Top-level Model

public class Qwen35Model: Module, LLMModel, KVCacheDimensionProvider, InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { languageModel.inputOnlyEmbeddings }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { languageModel.kvCacheStart }

    @ModuleInfo(key: "language_model") var languageModel: Qwen35TextModel

    /// The text backbone's geometry.
    public var configuration: Qwen35TextConfiguration { languageModel.configuration }

    public init(_ args: Qwen35Configuration) {
        let textModel = Qwen35TextModel(args.textConfig)
        self.vocabularySize = textModel.vocabularySize
        self.kvHeads = textModel.kvHeads
        _languageModel.wrappedValue = textModel
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel(input, cache: cache, state: state)
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel.nextTokenLogits(input, cache: cache, state: state)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try languageModel.prepare()
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen35CheckpointPolicy.excludedTargetNamespaces
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            checkpoint, layout: .wrappedText,
            tiedWordEmbeddings: languageModel.configuration.tieWordEmbeddings)
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        let checkpoint = try Qwen35CheckpointPolicy.prepareTarget(
            .init(weights: weights), layout: .wrappedText,
            tiedWordEmbeddings: languageModel.configuration.tieWordEmbeddings)
        return languageModel.sanitize(weights: checkpoint.weights)
    }
}

extension Qwen35Model: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Qwen35Model: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen35CheckpointPolicy.components
    }
}

extension Qwen35Model: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

// MARK: - Chat conventions

// `Qwen35MoEModel` subclasses `Qwen35Model` and inherits both declarations.
extension Qwen35Model {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen35 }
}

extension Qwen35TextModel {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen35 }
}
