//
//  Dory2.swift
//  mlx-swift-lm
//

// NVIDIA Nemotron-Labs Dory 2.0.
//
// Written from NVIDIA's reference code (vLLM PR 69214, branch fladhak/vllm@dory2-rebase-20261103,
// Apache-2.0) and the MLX Python port in netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit
// (MIT, (c) 2026 NetProjects).
//
// An input block, a recurrent block run `n_recurrent_loops` times per token, and an output block.
// Layers are gated delta product, attention without positions, or squared-ReLU MLP.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Dory2Configuration: Codable, Sendable {
    enum LayerType: String, Codable, Sendable {
        case linearAttention = "linear_attention"
        case fullAttention = "full_attention"
        case mlp
    }

    let modelType: String
    let vocabularySize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let hiddenLayers: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let linearNumValueHeads: Int
    let linearValueHeadDim: Int
    let linearNumKeyHeads: Int
    let linearKeyHeadDim: Int
    let linearConvKernelDim: Int
    /// Delta-rule steps per token.
    let linearNumHouseholder: Int
    let inputLayers: Int
    let recurrentLayers: Int
    let outputLayers: Int
    /// Fixed for the life of the model: the cache has one entry per layer and loop.
    let recurrentLoops: Int
    let loopConditioningHiddenSize: Int
    let loopConditioningMaxLoops: Int
    let loopAdapterRank: Int
    let loopInputMixing: Bool
    let layerTypes: [LayerType]
    let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case linearNumHouseholder = "linear_num_householder"
        case inputLayers = "n_input_layers"
        case recurrentLayers = "n_recurrent_layers"
        case outputLayers = "n_output_layers"
        case recurrentLoops = "n_recurrent_loops"
        case loopConditioningHiddenSize = "loop_conditioning_hidden_size"
        case loopConditioningMaxLoops = "loop_conditioning_max_loops"
        case loopAdapterRank = "loop_adapter_rank"
        case loopInputMixing = "loop_input_mixing"
        case layerTypes = "layer_types"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    /// Read, but not kept under these names.
    private enum ReadOnlyKeys: String, CodingKey {
        case blockTypes = "block_types"
        case hiddenAct = "hidden_act"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let readOnly = try decoder.container(keyedBy: ReadOnlyKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "dory2"
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        linearNumHouseholder = try c.decode(Int.self, forKey: .linearNumHouseholder)
        inputLayers = try c.decode(Int.self, forKey: .inputLayers)
        recurrentLayers = try c.decode(Int.self, forKey: .recurrentLayers)
        outputLayers = try c.decode(Int.self, forKey: .outputLayers)
        recurrentLoops = try c.decode(Int.self, forKey: .recurrentLoops)
        loopConditioningHiddenSize = try c.decode(Int.self, forKey: .loopConditioningHiddenSize)
        loopConditioningMaxLoops = try c.decode(Int.self, forKey: .loopConditioningMaxLoops)
        loopAdapterRank = try c.decode(Int.self, forKey: .loopAdapterRank)
        loopInputMixing = try c.decodeIfPresent(Bool.self, forKey: .loopInputMixing) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        // Some conversions use `block_types`, because transformers refuses "mlp" in `layer_types`.
        guard
            let types = try c.decodeIfPresent([LayerType].self, forKey: .layerTypes)
                ?? readOnly.decodeIfPresent([LayerType].self, forKey: .blockTypes)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Dory 2.0 needs layer_types or block_types")
        }
        layerTypes = types

        let activation = try readOnly.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "relu2"
        func require(_ condition: Bool, _ message: String) throws {
            guard condition else {
                throw ModelFactoryError.invalidConfiguration("Dory 2.0 \(message)")
            }
        }
        try require(activation == "relu2", "needs hidden_act relu2, got \(activation)")
        try require(
            inputLayers >= 0 && recurrentLayers >= 1 && outputLayers >= 0
                && inputLayers + recurrentLayers + outputLayers == hiddenLayers
                && layerTypes.count == hiddenLayers,
            "layer blocks and layer types must cover num_hidden_layers")
        try require(
            loopConditioningMaxLoops >= 1
                && (1 ... loopConditioningMaxLoops).contains(recurrentLoops),
            "n_recurrent_loops must be 1 to \(loopConditioningMaxLoops), got \(recurrentLoops)")
        try require(
            linearNumKeyHeads > 0 && linearNumValueHeads % linearNumKeyHeads == 0,
            "linear_num_value_heads must be divisible by linear_num_key_heads")
        try require(
            linearNumHouseholder >= 1 && linearConvKernelDim >= 2,
            "needs at least one delta step and a convolution of 2 or more")
        try require(
            loopConditioningHiddenSize % 2 == 0 && loopAdapterRank >= 0,
            "needs an even loop conditioning size and an adapter rank of 0 or more")
    }

    var recurrentRange: Range<Int> { inputLayers ..< inputLayers + recurrentLayers }
}

// MARK: - Layers

/// `linearNumHouseholder` delta-rule steps per token, run as a gated delta sequence that many
/// times longer. The decay acts on a token's first step; the query reads the state after its last.
final class Dory2GatedDeltaProduct: Module {
    let steps: Int
    let valueHeads: Int
    let keyHeads: Int
    let valueHeadDim: Int
    let keyHeadDim: Int
    let valueDim: Int
    let keyDim: Int
    let kernelSize: Int
    let convDim: Int
    let eps: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "z_proj") var zProj: Linear
    @ModuleInfo(key: "a_proj") var aProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    /// One weight per output channel; the normalization itself is per key head group.
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Dory2Configuration) {
        steps = args.linearNumHouseholder
        valueHeads = args.linearNumValueHeads
        keyHeads = args.linearNumKeyHeads
        valueHeadDim = args.linearValueHeadDim
        keyHeadDim = args.linearKeyHeadDim
        valueDim = valueHeads * valueHeadDim
        keyDim = keyHeads * keyHeadDim
        kernelSize = args.linearConvKernelDim
        convDim = steps * valueDim + (steps + 1) * keyDim
        eps = args.rmsNormEps

        let hidden = args.hiddenSize
        _qProj.wrappedValue = Linear(hidden, keyDim, bias: false)
        _kProj.wrappedValue = Linear(hidden, steps * keyDim, bias: false)
        _vProj.wrappedValue = Linear(hidden, steps * valueDim, bias: false)
        _zProj.wrappedValue = Linear(hidden, valueDim, bias: false)
        _aProj.wrappedValue = Linear(hidden, valueHeads, bias: false)
        _bProj.wrappedValue = Linear(hidden, steps * valueHeads, bias: false)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: kernelSize,
            groups: convDim, bias: false)
        _aLog.wrappedValue = MLXArray.zeros([valueHeads])
        _dtBias.wrappedValue = MLXArray.ones([valueHeads])
        _norm.wrappedValue = RMSNorm(dimensions: valueDim, eps: eps)
        _outProj.wrappedValue = Linear(valueDim, hidden, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: MambaCache?) -> MLXArray {
        let (B, S) = (x.dim(0), x.dim(1))

        var mixed = concatenated([vProj(x), kProj(x), qProj(x)], axis: -1)
        if let mask {
            mixed = MLX.where(mask[.ellipsis, .newAxis], mixed, MLXArray.zeros(like: mixed))
        }
        let convState =
            cache?[0] ?? MLXArray.zeros([B, kernelSize - 1, convDim], dtype: mixed.dtype)
        let convInput = concatenated([convState, mixed], axis: 1)
        if let cache {
            let keep = kernelSize - 1
            if let lengths = cache.currentLengths {
                let ends = clip(lengths, min: 0, max: S)
                let positions =
                    (ends[0..., .newAxis] + MLXArray(0 ..< keep))[.ellipsis, .newAxis]
                cache[0] = takeAlong(convInput, positions, axis: 1)
            } else {
                cache[0] = contiguous(convInput[0..., (-keep)..., 0...])
            }
        }
        let parts = MLX.split(
            silu(conv1d(convInput)),
            indices: [steps * valueDim, steps * (valueDim + keyDim)], axis: -1)

        let v = parts[0].reshaped(B, S * steps, valueHeads, valueHeadDim)
        // L2 normalization: rmsNorm adds its eps to mean(x^2), the reference adds 1e-6 to sum(x^2).
        let scale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 / Float(keyHeadDim)
        let k =
            scale
            * MLXFast.rmsNorm(
                parts[1].reshaped(B, S * steps, keyHeads, keyHeadDim),
                weight: MLXArray.mlxNone, eps: qkEps)
        var q =
            (scale * scale)
            * MLXFast.rmsNorm(
                parts[2].reshaped(B, S, 1, keyHeads, keyHeadDim),
                weight: MLXArray.mlxNone, eps: qkEps)
        var g = gatedDeltaDecay(a: aProj(x), aLog: aLog, dtBias: dtBias)
        if steps > 1 {
            q = concatenated(
                [MLXArray.zeros([B, S, steps - 1, keyHeads, keyHeadDim], dtype: q.dtype), q],
                axis: 2)
            g = concatenated(
                [
                    g[0..., 0..., .newAxis, 0...],
                    MLXArray.ones([B, S, steps - 1, valueHeads], dtype: g.dtype),
                ], axis: 2)
        }

        let (stepOutputs, state) = gatedDeltaUpdate(
            q: q.reshaped(B, S * steps, keyHeads, keyHeadDim), k: k, v: v,
            g: g.reshaped(B, S * steps, valueHeads),
            beta: sigmoid(bProj(x)).reshaped(B, S * steps, valueHeads),
            state: cache?[1],
            mask: mask.map { repeated($0, count: steps, axis: 1) },
            useKernel: !training)
        if let cache {
            cache[1] = state
            cache.advance(S)
        }

        let out = stepOutputs.reshaped(B, S, steps, valueDim)[0..., 0..., steps - 1, 0...]
        let gated = out.asType(.float32) * silu(zProj(x).asType(.float32))
        let normalized = MLXFast.rmsNorm(
            gated.reshaped(B, S, keyHeads, valueDim / keyHeads),
            weight: MLXArray.mlxNone, eps: eps
        ).reshaped(B, S, valueDim)
        return outProj((normalized * norm.weight).asType(x.dtype))
    }
}

/// Grouped-query attention without positional embedding.
final class Dory2Attention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ args: Dory2Configuration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        _qProj.wrappedValue = Linear(args.hiddenSize, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(args.hiddenSize, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(args.hiddenSize, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, args.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, S) = (x.dim(0), x.dim(1))
        let output = attentionWithCacheUpdate(
            queries: qProj(x).reshaped(B, S, heads, headDim).transposed(0, 2, 1, 3),
            keys: kProj(x).reshaped(B, S, kvHeads, headDim).transposed(0, 2, 1, 3),
            values: vProj(x).reshaped(B, S, kvHeads, headDim).transposed(0, 2, 1, 3),
            cache: cache, scale: scale, mask: mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1))
    }
}

final class Dory2MLP: Module {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ args: Dory2Configuration) {
        _upProj.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(args.intermediateSize, args.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(square(relu(upProj(x))))
    }
}

// MARK: - Loop conditioning

/// How one layer is conditioned in one loop.
struct Dory2LayerVectors {
    let scale: MLXArray
    let shift: MLXArray
    let adapterGate: MLXArray?
    let gate: MLXArray

    var arrays: [MLXArray] { [scale, shift, gate] + (adapterGate.map { [$0] } ?? []) }
}

/// How one loop is entered and left.
struct Dory2SeamVectors {
    let entryScale: MLXArray
    let entryShift: MLXArray
    let inputMix: MLXArray?
    let exitGate: MLXArray

    var arrays: [MLXArray] { [entryScale, entryShift, exitGate] + (inputMix.map { [$0] } ?? []) }
}

final class Dory2LoopConditioning: Module {
    @ModuleInfo(key: "gamma_head") var gammaHead: Linear
    @ModuleInfo(key: "beta_head") var betaHead: Linear
    @ModuleInfo(key: "gate_head") var gateHead: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear?
    @ModuleInfo(key: "down_proj") var downProj: Linear?
    @ModuleInfo(key: "adapter_gate") var adapterGate: Linear?

    init(_ args: Dory2Configuration) {
        let (hidden, size, rank) = (
            args.hiddenSize, args.loopConditioningHiddenSize, args.loopAdapterRank
        )
        _gammaHead.wrappedValue = Linear(size, hidden)
        _betaHead.wrappedValue = Linear(size, hidden)
        _gateHead.wrappedValue = Linear(size, hidden)
        if rank > 0 {
            _upProj.wrappedValue = Linear(rank, hidden, bias: false)
            _downProj.wrappedValue = Linear(hidden, rank, bias: false)
            _adapterGate.wrappedValue = Linear(size, rank)
        }
        super.init()
    }

    func vectors(_ c: MLXArray) -> Dory2LayerVectors {
        .init(
            scale: 1 + gammaHead(c), shift: betaHead(c), adapterGate: adapterGate?(c),
            gate: 1 + gateHead(c))
    }

    func modulate(_ normed: MLXArray, _ vectors: Dory2LayerVectors) -> MLXArray {
        let y = vectors.scale * normed + vectors.shift
        guard let upProj, let downProj, let gate = vectors.adapterGate else { return y }
        return y + upProj(gate * downProj(y))
    }
}

/// Turns a loop's position and the loop budget into one conditioning vector.
final class Dory2LoopConditioner: Module {
    let size: Int
    @ModuleInfo var mlp: (Linear, SiLU, Linear)

    init(_ args: Dory2Configuration) {
        size = args.loopConditioningHiddenSize
        _mlp.wrappedValue = (Linear(2 * size, size), SiLU(), Linear(size, size))
        super.init()
    }

    private func embed(_ value: Float) -> MLXArray {
        let half = size / 2
        let frequencies = exp(
            -log(Float(100)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
        let angles = value * frequencies * 100
        return concatenated([cos(angles), sin(angles)])
    }

    func callAsFunction(progress: Float, budget: Float) -> MLXArray {
        let x = concatenated([embed(progress), embed(budget)])
            .asType(mlp.0.bias?.dtype ?? .float32)
        return mlp.2(mlp.1(mlp.0(x)))
    }
}

final class Dory2LoopSeam: Module {
    @ModuleInfo(key: "entry_norm") var entryNorm: RMSNorm
    @ModuleInfo(key: "entry_gamma") var entryGamma: Linear
    @ModuleInfo(key: "entry_beta") var entryBeta: Linear
    @ModuleInfo(key: "exit_gate") var exitGate: Linear
    @ModuleInfo(key: "input_mix") var inputMix: Linear?

    init(_ args: Dory2Configuration) {
        let (hidden, size) = (args.hiddenSize, args.loopConditioningHiddenSize)
        _entryNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: args.rmsNormEps)
        _entryGamma.wrappedValue = Linear(size, hidden)
        _entryBeta.wrappedValue = Linear(size, hidden)
        _exitGate.wrappedValue = Linear(size, hidden)
        if args.loopInputMixing {
            _inputMix.wrappedValue = Linear(size, hidden)
        }
        super.init()
    }

    /// The first loop's exit starts open, later ones closed.
    func vectors(_ c: MLXArray, loop: Int) -> Dory2SeamVectors {
        .init(
            entryScale: 1 + entryGamma(c), entryShift: entryBeta(c), inputMix: inputMix?(c),
            exitGate: (loop == 0 ? 1 : 0) + exitGate(c))
    }

    func enter(_ loopInput: MLXArray, inputHidden: MLXArray, _ vectors: Dory2SeamVectors)
        -> MLXArray
    {
        let x = vectors.entryScale * entryNorm(loopInput) + vectors.entryShift
        guard let mix = vectors.inputMix else { return x }
        return x + mix * inputHidden
    }
}

/// Moves the state toward the block's output by a learned amount per token and channel.
final class Dory2StateUpdate: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    @ParameterInfo(key: "base_alpha_raw") var baseAlphaRaw: MLXArray

    init(_ args: Dory2Configuration) {
        _proj.wrappedValue = Linear(args.hiddenSize, args.hiddenSize)
        _baseAlphaRaw.wrappedValue = MLXArray.zeros([args.hiddenSize])
        super.init()
    }

    func callAsFunction(_ state: MLXArray, proposed: MLXArray, loopInput: MLXArray) -> MLXArray {
        state + sigmoid(proj(loopInput)) * softplus(baseAlphaRaw) * (proposed - state)
    }
}

final class Dory2DecoderLayer: Module {
    let type: Dory2Configuration.LayerType

    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "mixer") var mixer: Module
    @ModuleInfo(key: "loop_conditioning") var loopConditioning: Dory2LoopConditioning?

    init(_ args: Dory2Configuration, index: Int) {
        type = args.layerTypes[index]
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        switch type {
        case .linearAttention: _mixer.wrappedValue = Dory2GatedDeltaProduct(args)
        case .fullAttention: _mixer.wrappedValue = Dory2Attention(args)
        case .mlp: _mixer.wrappedValue = Dory2MLP(args)
        }
        if index >= args.inputLayers {
            _loopConditioning.wrappedValue = Dory2LoopConditioning(args)
        }
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, vectors: Dory2LayerVectors?,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode, ssmMask: MLXArray?,
        cache: KVCache?
    ) -> MLXArray {
        var h = norm(x)
        if let vectors, let loopConditioning {
            h = loopConditioning.modulate(h, vectors)
        }
        switch mixer {
        case let mixer as Dory2GatedDeltaProduct:
            h = mixer(h, mask: ssmMask, cache: cache as? MambaCache)
        case let mixer as Dory2Attention:
            h = mixer(h, mask: attentionMask, cache: cache)
        default:
            h = (mixer as! Dory2MLP)(h)
        }
        if let vectors {
            h = h * vectors.gate
        }
        return x + h
    }
}

// MARK: - Model

/// The conditioning for one loop count. It depends only on the weights, not on the tokens.
final class Dory2LoopVectors {
    /// By loop, then by position in the recurrent block.
    let recurrent: [[Dory2LayerVectors]]
    let output: [Dory2LayerVectors]
    let seams: [Dory2SeamVectors]

    init(recurrent: [[Dory2LayerVectors]], output: [Dory2LayerVectors], seams: [Dory2SeamVectors]) {
        self.recurrent = recurrent
        self.output = output
        self.seams = seams
    }

    var arrays: [MLXArray] {
        recurrent.joined().flatMap(\.arrays) + output.flatMap(\.arrays) + seams.flatMap(\.arrays)
    }
}

public final class Dory2ModelInner: Module {
    let args: Dory2Configuration
    /// Position in the cache of each layer's entry for each loop. Empty for MLP layers.
    let cacheIndices: [[Int]]
    let cacheTypes: [Dory2Configuration.LayerType]
    /// Set by `prepareLoopVectors()`; until then every pass works them out.
    private var preparedVectors: Dory2LoopVectors?

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Dory2DecoderLayer]
    @ModuleInfo(key: "norm_f") var normF: RMSNorm
    @ModuleInfo(key: "loop_conditioner") var loopConditioner: Dory2LoopConditioner
    @ModuleInfo(key: "loop_seam") var loopSeam: Dory2LoopSeam
    @ModuleInfo(key: "state_update") var stateUpdate: Dory2StateUpdate

    init(_ args: Dory2Configuration) {
        self.args = args
        var indices: [[Int]] = []
        var types: [Dory2Configuration.LayerType] = []
        for (index, type) in args.layerTypes.enumerated() {
            let count =
                type == .mlp ? 0 : args.recurrentRange.contains(index) ? args.recurrentLoops : 1
            indices.append(Array(types.count ..< types.count + count))
            types += Array(repeating: type, count: count)
        }
        cacheIndices = indices
        cacheTypes = types

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0 ..< args.hiddenLayers).map { Dory2DecoderLayer(args, index: $0) }
        _normF.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _loopConditioner.wrappedValue = Dory2LoopConditioner(args)
        _loopSeam.wrappedValue = Dory2LoopSeam(args)
        _stateUpdate.wrappedValue = Dory2StateUpdate(args)
        super.init()
    }

    func prepareLoopVectors() {
        let vectors = makeLoopVectors()
        eval(vectors.arrays)
        preparedVectors = vectors
    }

    private func makeLoopVectors() -> Dory2LoopVectors {
        let loops = args.recurrentLoops
        let budget = Float(loops) / Float(args.loopConditioningMaxLoops)
        let conditions = (1 ... loops).map {
            loopConditioner(progress: Float($0) / Float(loops), budget: budget)
        }
        return .init(
            recurrent: conditions.map { c in
                layers[args.recurrentRange].map { $0.loopConditioning!.vectors(c) }
            },
            output: layers[args.recurrentRange.upperBound...].map {
                $0.loopConditioning!.vectors(conditions[loops - 1])
            },
            seams: conditions.enumerated().map { loopSeam.vectors($1, loop: $0) })
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        precondition(
            cache == nil || cache!.count == cacheTypes.count,
            "Dory 2.0 needs one cache per layer and loop, from newCache")
        // Training changes the weights the prepared vectors came from.
        let vectors = training ? makeLoopVectors() : preparedVectors ?? makeLoopVectors()

        let embedded = embedTokens(inputs)
        let attentionCache = cacheTypes.firstIndex(of: .fullAttention).flatMap { cache?[$0] }
        let attentionMask = createAttentionMask(h: embedded, cache: attentionCache)
        let ssmCache = cacheTypes.firstIndex(of: .linearAttention).flatMap { cache?[$0] }
        let ssmMask = createSSMMask(h: embedded, cache: ssmCache as? MambaCache)

        func run(_ index: Int, _ x: MLXArray, _ vectors: Dory2LayerVectors?, loop: Int = 0)
            -> MLXArray
        {
            let slots = cacheIndices[index]
            return layers[index](
                x, vectors: vectors, attentionMask: attentionMask, ssmMask: ssmMask,
                cache: slots.isEmpty ? nil : cache?[slots[loop]])
        }

        var h = embedded
        for index in 0 ..< args.inputLayers {
            h = run(index, h, nil)
        }

        let inputHidden = h
        var state = h
        for loop in 0 ..< args.recurrentLoops {
            let loopInput = state + inputHidden
            let seam = vectors.seams[loop]
            var x =
                loop == 0
                ? loopInput : loopSeam.enter(loopInput, inputHidden: inputHidden, seam)
            for (position, index) in args.recurrentRange.enumerated() {
                x = run(index, x, vectors.recurrent[loop][position], loop: loop)
            }
            let updated = stateUpdate(state, proposed: x, loopInput: loopInput)
            state = state + seam.exitGate * (updated - state)
        }

        h = state
        for (position, index) in (args.recurrentRange.upperBound ..< args.hiddenLayers).enumerated()
        {
            h = run(index, h, vectors.output[position])
        }
        return normF(h)
    }
}

public final class Dory2Model: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public let model: Dory2ModelInner
    let configuration: Dory2Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Dory2Configuration) {
        configuration = args
        vocabularySize = args.vocabularySize
        model = Dory2ModelInner(args)
        kvHeads = model.cacheTypes.map { $0 == .fullAttention ? args.kvHeads : 0 }
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func prepare() throws {
        model.prepareLoopVectors()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(model(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = hiddenStates(input.tokens, cache: cache)
        let projection: Module = lmHead ?? model.embedTokens
        return .init(
            logits: projectLogits(
                quantizedVocabularyProjectionInput(hidden, projection: projection)))
    }

    /// One entry per layer and loop, MLP layers left out. Each loop keeps its own keys and values.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.cacheTypes.map {
            $0 == .fullAttention
                ? try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
                : MambaCache()
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // Conversions made with mlx-vlm put the text model under `language_model.`.
        let prefix = "language_model."
        let unprefixed = Dictionary(
            weights.map { name, value in
                (name.hasPrefix(prefix) ? String(name.dropFirst(prefix.count)) : name, value)
            }, uniquingKeysWith: { first, _ in first })
        var weights = filterLMHeadWeights(
            from: unprefixed, tiedWordEmbeddings: configuration.tieWordEmbeddings)
        // PyTorch stores the depthwise conv as [C, 1, K]; MLX expects [C, K, 1].
        for (name, value) in weights
        where name.hasSuffix("conv1d.weight") && value.ndim == 3 && value.dim(-1) != 1 {
            weights[name] = value.movedAxis(source: 2, destination: 1)
        }
        return weights
    }
}

extension Dory2Model: HiddenStateLanguageModel {
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        lmHead?(hiddenStates) ?? model.embedTokens.asLinear(hiddenStates)
    }
}

extension Dory2Model: LoRAModel {
    public var loraLayers: [Module] { model.layers }
}

// MARK: - Chat conventions

extension Dory2Model {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }

    /// The template opens `<think>` in the generation prompt unless `enable_thinking` is false.
    public var reasoningConfig: ReasoningConfig? {
        ReasoningConfig(
            startDelimiter: "<think>", endDelimiter: "</think>",
            promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true))
    }
}
