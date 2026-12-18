// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Configuration for NemoChonk text checkpoints. The layer pattern counts attention
/// and feed-forward sublayers separately, while the cache has one entry per block.
public struct NemoChonkConfiguration: Codable, Sendable, ModelConfigurationValidating {
    struct GDP: Codable, Sendable {
        struct Decay: Codable, Sendable {
            let activation: String
            let lowerBound: Float?
            enum CodingKeys: String, CodingKey {
                case activation
                case lowerBound = "lower_bound"
            }
        }
        let nQkHeads: Int
        let nVHeads: Int
        let qkHeadDim: Int
        let vHeadDim: Int
        let convKernelSize: Int
        let numHouseholder: Int
        let decay: Decay?
        let outputGate: String?
        enum CodingKeys: String, CodingKey {
            case nQkHeads = "n_qk_heads"
            case nVHeads = "n_v_heads"
            case qkHeadDim = "qk_head_dim"
            case vHeadDim = "v_head_dim"
            case convKernelSize = "conv_kernel_size"
            case numHouseholder = "num_householder"
            case decay
            case outputGate = "output_gate"
        }
    }
    struct DSA: Codable, Sendable {
        let nHeads: Int
        let headDim: Int
        let topK: Int
        let normEps: Float
        let ropeHeadDim: Int?
        enum CodingKeys: String, CodingKey {
            case nHeads = "n_heads"
            case headDim = "head_dim"
            case topK = "topk"
            case normEps = "norm_eps"
            case ropeHeadDim = "rope_head_dim"
        }
    }
    struct MoE: Codable, Sendable {
        let numExperts: Int
        let numExpertsPerTok: Int
        let expertHiddenDim: Int
        let expertLatentDim: Int
        let routedScale: Float
        let renormStrategy: String
        let routerBiasSpace: String
        enum CodingKeys: String, CodingKey {
            case numExperts = "num_experts"
            case numExpertsPerTok = "num_experts_per_tok"
            case expertHiddenDim = "expert_hidden_dim"
            case expertLatentDim = "expert_latent_dim"
            case routedScale = "routed_scale"
            case renormStrategy = "renorm_strategy"
            case routerBiasSpace = "router_bias_space"
        }
    }
    struct Residual: Codable, Sendable {
        struct WideResidual: Codable, Sendable {
            let numResiduals: Int
            let wideEmbedding: Bool?
            enum CodingKeys: String, CodingKey {
                case numResiduals = "num_residuals"
                case wideEmbedding = "wide_embedding"
            }
        }
        let wideResidual: WideResidual
        enum CodingKeys: String, CodingKey {
            case wideResidual = "wide_residual"
        }
    }
    let modelType: String?
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let hybridLayerPattern: String
    let squaredReluTanhClampScale: Float
    let gdp: GDP
    let dsa: DSA
    let moe: MoE
    let residual: Residual
    let tieWordEmbeddings: Bool?
    let unembLogitsInFP32: Bool?
    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case hybridLayerPattern = "hybrid_layer_pattern"
        case squaredReluTanhClampScale = "squared_relu_tanh_clamp_scale"
        case gdp
        case dsa
        case moe
        case residual
        case tieWordEmbeddings = "tie_word_embeddings"
        case unembLogitsInFP32 = "unemb_logits_in_fp32"
    }

    var streams: Int { residual.wideResidual.numResiduals }

    // The pattern counts attention and feed-forward sublayers separately.
    var blocks: [String] {
        var result = [String]()
        for c in hybridLayerPattern {
            if c == "M" || c == "*" {
                result.append(String(c))
            } else if c == "-" || c == "E", result.last?.count == 1 {
                result[result.count - 1].append(c)
            } else {
                return []
            }
        }
        return result
    }

    /// Throws if the layer pattern, head dimensions, or routing settings are unsupported.
    public func validateModelConfiguration() throws {
        func invalid(_ reason: String) -> ModelFactoryError {
            .invalidConfiguration("NemoChonk: " + reason)
        }
        guard !blocks.isEmpty, hybridLayerPattern.count == numHiddenLayers else {
            throw invalid("hybrid_layer_pattern must describe num_hidden_layers sublayers.")
        }
        guard vocabSize > 0, hiddenSize > 0, intermediateSize > 0, streams > 0, rmsNormEps > 0
        else {
            throw invalid("Model dimensions, streams and rms_norm_eps must be positive.")
        }
        guard tieWordEmbeddings != true, residual.wideResidual.wideEmbedding != true else {
            throw invalid("Tied or wide embeddings are unsupported.")
        }
        guard gdp.nQkHeads > 0, gdp.nQkHeads == gdp.nVHeads else {
            throw invalid("gdp.n_qk_heads and gdp.n_v_heads must be equal and positive.")
        }
        guard gdp.qkHeadDim > 0, gdp.vHeadDim > 0, gdp.convKernelSize > 0, gdp.numHouseholder > 0
        else {
            throw invalid("GDP head widths, conv_kernel_size and num_householder must be positive.")
        }
        guard (gdp.decay?.activation ?? "softplus") == "softplus",
            (gdp.outputGate ?? "mamba2") == "mamba2"
        else {
            throw invalid("GDP requires softplus decay and a mamba2 output gate.")
        }
        guard numAttentionHeads > 0, numKeyValueHeads == 1, headDim > 0 else {
            throw invalid("Attention requires positive dimensions and num_key_value_heads = 1.")
        }
        guard dsa.nHeads > 0, dsa.headDim > 0, dsa.topK > 0, dsa.normEps > 0 else {
            throw invalid("DSA n_heads, head_dim, topk and norm_eps must be positive.")
        }
        guard (dsa.ropeHeadDim ?? 0) == 0 else {
            throw invalid("Rotary index keys are unsupported. dsa.rope_head_dim must be zero.")
        }
        guard moe.numExpertsPerTok > 0, moe.numExpertsPerTok <= moe.numExperts else {
            throw invalid("moe.num_experts_per_tok must be between 1 and \(moe.numExperts).")
        }
        guard moe.expertHiddenDim > 0, moe.expertLatentDim > 0 else {
            throw invalid("moe.expert_hidden_dim and moe.expert_latent_dim must be positive.")
        }
        guard moe.renormStrategy == "NORMALIZED_SIGMOID",
            ["score", "logit"].contains(moe.routerBiasSpace)
        else {
            throw invalid("MoE requires NORMALIZED_SIGMOID and router_bias_space score or logit.")
        }
    }
}

// MARK: - Gated DeltaProduct

private let computeDecay: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { aLog, a, dtBias in
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

final class NemoGDP: Module {
    let gdp: NemoChonkConfiguration.GDP
    let eps: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "o_gate") var oGate: Linear
    @ModuleInfo(key: "beta_proj") var betaProj: Linear
    @ModuleInfo(key: "decay_proj") var decayProj: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "o_norm") var oNorm: MLXArray
    let conv1d: Conv1d
    private let inputProjection = FusedQuantizedLinearProjectionCache()

    init(_ args: NemoChonkConfiguration) {
        let gdp = args.gdp
        self.gdp = gdp
        eps = args.rmsNormEps
        let heads = gdp.nQkHeads
        let reflections = gdp.numHouseholder
        let hidden = args.hiddenSize
        let queryWidth = heads * gdp.qkHeadDim
        let valueWidth = heads * gdp.vHeadDim
        let channels = queryWidth + (queryWidth + valueWidth) * reflections
        _qProj.wrappedValue = Linear(hidden, queryWidth, bias: false)
        _kProj.wrappedValue = Linear(hidden, queryWidth * reflections, bias: false)
        _vProj.wrappedValue = Linear(hidden, valueWidth * reflections, bias: false)
        _oGate.wrappedValue = Linear(hidden, valueWidth, bias: false)
        _oProj.wrappedValue = Linear(valueWidth, hidden, bias: false)
        _decayProj.wrappedValue = Linear(hidden, heads, bias: false)
        _betaProj.wrappedValue = Linear(hidden, heads * reflections, bias: false)
        _aLog.wrappedValue = .zeros([heads])
        _dtBias.wrappedValue = .zeros([heads])
        _oNorm.wrappedValue = .ones([valueWidth])
        conv1d = Conv1d(
            inputChannels: channels, outputChannels: channels, kernelSize: gdp.convKernelSize,
            groups: channels, bias: false)
    }

    override func updateModule(key: String, _ value: Any) throws {
        inputProjection.invalidate()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        inputProjection.invalidate()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    @discardableResult
    func prepareProjection() throws -> Bool {
        guard let q = qProj as? QuantizedLinear, q.bits == 4 || q.bits == 8, q.groupSize == 64,
            q.mode == .affine
        else {
            return false
        }
        // oQ4e stores decay and beta separately from the quantized QKV and gate.
        var linears = [qProj, kProj, vProj, oGate]
        if decayProj is QuantizedLinear && betaProj is QuantizedLinear {
            linears += [decayProj, betaProj]
        }
        return try inputProjection.prepare(enabled: true, linears: linears) { views in
            let names = ["q_proj", "k_proj", "v_proj", "o_gate", "decay_proj", "beta_proj"]
            var modules = ModuleChildren()
            for (name, view) in zip(names, views) { modules[name] = .value(view) }
            try update(modules: modules, verify: [])
        }
    }

    private func project(_ x: MLXArray, checkpoint: Bool = false) -> (
        qkv: MLXArray, gate: MLXArray, decay: MLXArray, beta: MLXArray
    ) {
        // Keep FP32 recurrent inputs at decode precision when Metal uses TF32 for two rows.
        if checkpoint, x.dim(1) == 2, qProj.weight.dtype == .float32 {
            let a = project(x[0..., 0 ..< 1])
            let b = project(x[0..., 1...])
            func join(_ first: MLXArray, _ second: MLXArray) -> MLXArray {
                concatenated([first, second], axis: 1)
            }
            return (
                join(a.qkv, b.qkv), join(a.gate, b.gate), join(a.decay, b.decay),
                join(a.beta, b.beta)
            )
        }
        // Use the packed projection for prefill and decode.
        if !training, x.dim(0) == 1, x.dim(1) != 2 || checkpoint,
            let fused = inputProjection.fused, x.dim(1) != 2 || fused.bits == 4
        {
            let channels = conv1d.weight.dim(0)
            let end = channels + gdp.nVHeads * gdp.vHeadDim
            let projected = projectRows(fused, x)
            if projected.dim(-1) == end {
                let parts = split(projected, indices: [channels], axis: -1)
                if x.dim(1) > 2, type(of: decayProj) == Linear.self,
                    type(of: betaProj) == Linear.self,
                    decayProj.bias == nil, betaProj.bias == nil
                {
                    let weights = concatenated([decayProj.weight, betaProj.weight])
                    let factors = split(matmul(x, weights.T), indices: [gdp.nQkHeads], axis: -1)
                    return (parts[0], parts[1], factors[0], factors[1])
                }
                return (parts[0], parts[1], projectRows(decayProj, x), projectRows(betaProj, x))
            }
            let parts = split(projected, indices: [channels, end, end + gdp.nQkHeads], axis: -1)
            return (parts[0], parts[1], parts[2], parts[3])
        }
        return (
            concatenated(
                [projectRows(qProj, x), projectRows(kProj, x), projectRows(vProj, x)], axis: -1),
            projectRows(oGate, x), projectRows(decayProj, x), projectRows(betaProj, x)
        )
    }

    func callAsFunction(_ x: MLXArray, cache: MambaCache?, checkpoint: Bool = false) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let h = gdp.nQkHeads
        let dk = gdp.qkHeadDim
        let dv = gdp.vHeadDim
        let r = gdp.numHouseholder
        let (qkv, gate, decayInput, betaInput) = project(x, checkpoint: checkpoint)
        let history =
            cache?[0]
            ?? MLXArray.zeros([b, gdp.convKernelSize - 1, qkv.dim(-1)], dtype: qkv.dtype)
        let input = concatenated([history, qkv], axis: 1)
        cache?[0] = input[0..., t..., 0...]
        let state = cache?[1] ?? MLXArray.zeros([b, h, dv, dk], dtype: .float32)
        // Keep normalization and the recurrent state in FP32 until all reflections finish.
        if !training, b == 1, dk == 128, dv == 64, r == 3, gdp.convKernelSize == 4,
            input.dtype == .bfloat16, conv1d.weight.dtype == input.dtype, gate.dtype == input.dtype,
            state.dtype == .float32, state.shape == [1, h, dv, dk], oNorm.size == h * dv,
            nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu
        {
            let mixed = split(silu(conv1d(input)), indices: [h * dk, h * dk * (1 + r)], axis: -1)
            var decay = computeDecay(aLog, decayInput.asType(.float32), dtBias.asType(.float32))
            if let lower = gdp.decay?.lowerBound { decay = maximum(decay, exp(lower)) }
            let beta = sigmoid(betaInput.asType(.float32))
            let save = checkpoint && t == 2 && cache != nil
            let (y, next) = nemoNormalizedDelta(
                mixed: mixed, decay: decay, beta: beta, state: state, gate: gate,
                weight: oNorm, eps: eps, save: save)
            if save, let cache {
                cache.saveSpeculativeCheckpoint(
                    convState: input[0..., 1 ..< 4], recurrentState: next[0 ..< 1], advancedBy: 1)
                cache[1] = next[1...]
            } else {
                cache?[1] = next
            }
            return projectRows(oProj, y)
        }
        if !training, t == 1 || (t == 2 && checkpoint && cache != nil), b == 1, dk == 128, dv == 64,
            r == 3, h > 1,
            gdp.convKernelSize == 4, Device.defaultDevice().deviceType == .gpu,
            input.dtype == conv1d.weight.dtype, input.dtype == gate.dtype,
            input.dtype == oNorm.dtype, decayInput.dtype == input.dtype,
            dtBias.dtype == input.dtype || dtBias.dtype == .float32, betaInput.dtype == input.dtype,
            state.dtype == .float32,
            state.shape == [1, h, dv, dk], input.shape == [1, t + 3, h * (dk + r * (dk + dv))],
            [.float32, .float16, .bfloat16].contains(input.dtype)
        {
            let (y, next) = nemoDeltaDecode(
                input: input, conv: conv1d.weight, gate: gate, decay: decayInput,
                beta: betaInput, aLog: aLog, bias: dtBias, norm: oNorm, state: state, eps: eps,
                floor: gdp.decay?.lowerBound.map { exp($0) } ?? 0)
            if t == 2, let cache {
                cache.saveSpeculativeCheckpoint(
                    convState: input[0..., 1 ..< 4], recurrentState: next[0 ..< 1], advancedBy: 1)
                cache[1] = next[1...]
                return projectRows(oProj, y)
            }
            cache?[1] = next
            return oProj(y)
        }
        let mixed = split(silu(conv1d(input)), indices: [h * dk, h * dk * (1 + r)], axis: -1)
        // Combine the query and normalization scales before rounding to Float.
        let queryScale = 1 / Float(dk)
        let keyScale = pow(Float(dk), -0.5)
        let normEps = 1e-6 / Float(dk)
        let q =
            MLXFast.rmsNorm(mixed[0].reshaped(b, t, h, dk), weight: .mlxNone, eps: normEps)
            * queryScale
        let k =
            MLXFast.rmsNorm(mixed[1].reshaped(b, t * r, h, dk), weight: .mlxNone, eps: normEps)
            * keyScale
        let v = mixed[2].reshaped(b, t * r, h, dv)
        var decay = computeDecay(aLog, decayInput, dtBias)
        if let lower = gdp.decay?.lowerBound { decay = maximum(decay, exp(lower)) }
        let beta = sigmoid(betaInput.asType(.float32)).reshaped(b, t * r, h)
        let (y, next): (MLXArray, MLXArray)
        if checkpoint, t == 2, let cache {
            // Only the second row is speculative. Keep both states after the first.
            func step(_ i: Int, _ previous: MLXArray) -> (MLXArray, MLXArray) {
                let token = i ..< (i + 1)
                let reflections = i * r ..< (i + 1) * r
                return nemoDeltaProduct(
                    q: q[0..., token], k: k[0..., reflections], v: v[0..., reflections],
                    decay: decay[0..., token].asType(q.dtype),
                    beta: beta[0..., reflections].asType(q.dtype), state: previous)
            }
            let first = step(0, state)
            cache.saveSpeculativeCheckpoint(
                convState: input[0..., 1 ..< gdp.convKernelSize, 0...],
                recurrentState: first.1, advancedBy: 1)
            let second = step(1, first.1)
            y = concatenated([first.0, second.0], axis: 1)
            next = second.1
        } else {
            (y, next) = nemoDeltaProduct(
                q: q, k: k, v: v, decay: decay.asType(q.dtype),
                beta: beta.asType(q.dtype), state: state)
        }
        cache?[1] = next
        let gated = y * silu(gate).reshaped(b, t, h, dv)
        return projectRows(
            oProj, MLXFast.rmsNorm(gated, weight: .mlxNone, eps: eps).reshaped(b, t, h * dv) * oNorm
        )
    }
}

// MARK: - Sparse attention

// Sparse attention needs every index key, but no values or pooled blocks.
private final class NemoIndexerCache: BaseKVCache, GrowingAuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXLLM.NemoIndexerCache" }
    static let registration = Result { try registerKVCacheType(NemoIndexerCache.self) }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard state.count <= 1,
            state.allSatisfy({ $0.ndim == 4 && $0.dim(1) == 1 && $0.dim(3) > 0 })
        else { throw CorruptState() }
        let headDim: Int?
        if metaState == [""] {
            // Earlier caches stored only the key tensor.
            headDim = state.first?.dim(3)
        } else {
            guard metaState.count == 1, let width = Int(metaState[0]), width > 0,
                state.allSatisfy({ $0.dim(3) == width })
            else { throw CorruptState() }
            headDim = width
        }
        let cache = NemoIndexerCache(headDim: headDim)
        cache.state = state
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Invalid NemoChonk index cache. Expected one key tensor matching the saved head width."
        }
    }

    let headDim: Int?

    init(headDim: Int?) {
        self.headDim = headDim
        super.init()
    }

    override var metaState: [String] {
        get { [(headDim ?? keys?.dim(3)).map(String.init) ?? ""] }
        set { precondition(newValue == metaState) }
    }

    private var keys: MLXArray?
    private let step = 256

    var estimatedGrowth: (bytesPerToken: Int, fixedBytes: Int) {
        guard let keys, keys.dim(2) > 0 else { return (0, 0) }
        let row = keys.nbytes / keys.dim(2)
        return (row, (step - 1) * row)
    }

    func append(_ new: MLXArray) -> MLXArray {
        let end = offset + new.dim(2)
        let buffer: MLXArray
        if let keys, end <= keys.dim(2) {
            buffer = keys
        } else {
            let capacity = (end + step - 1) / step * step
            let extra = MLXArray.zeros(
                [new.dim(0), 1, capacity - offset, new.dim(3)], dtype: new.dtype)
            buffer = offset == 0 ? extra : concatenated(state + [extra], axis: 2)
            keys = buffer
        }
        buffer[.ellipsis, offset ..< end, 0...] = new
        offset = end
        return buffer[.ellipsis, ..<end, 0...]
    }

    override func innerState() -> [MLXArray] { [keys].compactMap { $0 } }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            return [keys[.ellipsis, ..<offset, 0...]]
        }
        set {
            keys = newValue.first
            offset = keys?.dim(2) ?? 0
        }
    }

    override var isTrimmable: Bool { true }

    override func trim(_ n: Int) -> Int {
        let count = Swift.min(offset, Swift.max(0, n))
        offset -= count
        return count
    }

    override func copy() -> any KVCache {
        let cache = NemoIndexerCache(headDim: headDim)
        cache.state = state
        return cache
    }
}

private final class NemoIndexer: Module {
    private let packed: Bool
    let dsa: NemoChonkConfiguration.DSA
    @ModuleInfo(key: "q_input_norm") var inputNorm: LayerNorm
    @ModuleInfo(key: "wq_b") var wq: Linear
    @ModuleInfo var wk: Linear
    @ModuleInfo(key: "k_norm") var keyNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") var weights: Linear

    init(_ args: NemoChonkConfiguration) {
        let dsa = args.dsa
        let hidden = args.hiddenSize
        packed = args.modelType == "mistral_large5"
        self.dsa = dsa
        _inputNorm.wrappedValue = LayerNorm(dimensions: hidden, eps: dsa.normEps)
        _keyNorm.wrappedValue = LayerNorm(dimensions: dsa.headDim, eps: dsa.normEps)
        _wq.wrappedValue = Linear(hidden, dsa.nHeads * dsa.headDim, bias: false)
        _wk.wrappedValue = Linear(hidden, dsa.headDim, bias: false)
        _weights.wrappedValue = Linear(hidden, dsa.nHeads, bias: false)
    }

    func keys(_ x: MLXArray, cache: NemoIndexerCache?) -> MLXArray {
        let key = keyNorm(projectRows(wk, x)).reshaped(x.dim(0), 1, x.dim(1), dsa.headDim)
        return cache?.append(key) ?? key
    }

    func callAsFunction(_ x: MLXArray, keys: MLXArray, offset: Int? = nil) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let q = wq(inputNorm(x)).reshaped(b, t, dsa.nHeads, dsa.headDim)
        let w = weights(x).asType(.float32) * pow(Float(dsa.headDim * dsa.nHeads), -0.5)
        let scores: MLXArray
        if !training,
            let fused = nemoCausalIndexScores(
                q, keys, w, offset: offset, roundScores: packed && q.dtype == .bfloat16)
        {
            scores = fused
        } else {
            scores = causalScores(q, keys, w, offset: offset)
        }
        // The two checkpoint formats partition opposite ends. With tied scores
        // this changes which keys enter attention, not just their order.
        if !packed {
            let start = keys.dim(2) - dsa.topK
            return argPartition(scores, kth: start, axis: -1)[.ellipsis, start...]
        }
        return argPartition(-scores, kth: dsa.topK - 1, axis: -1)[.ellipsis, ..<dsa.topK]
    }

    private func causalScores(
        _ queries: MLXArray, _ keys: MLXArray, _ weights: MLXArray, offset: Int?
    )
        -> MLXArray
    {
        let t = queries.dim(1)
        let dtype = packed ? queries.dtype : DType.float32
        let q = queries.swappedAxes(1, 2).asType(dtype)
        let w = weights.swappedAxes(1, 2)[.ellipsis, .newAxis]
        let kt = keys.asType(dtype).swappedAxes(-1, -2)
        if t == 1 && offset == nil {
            return (maximum(matmul(q, kt).asType(.float32), 0) * w).sum(axis: 1, keepDims: true)
        }
        // Accumulate one index head at a time during prefill to bound score storage.
        func score(_ i: Int) -> MLXArray {
            let range = i ..< i + 1
            return maximum(matmul(q[0..., range], kt).asType(.float32), 0) * w[0..., range]
        }
        var scores = score(0)
        for i in 1 ..< dsa.nHeads { scores = scores + score(i) }
        let mask =
            MLXArray(0 ..< keys.dim(2))
            .<= (MLXArray(0 ..< t) + (offset ?? keys.dim(2) - t))[.ellipsis, .newAxis]
        return which(mask, scores, MLXArray(-Float.infinity))
    }
}

private final class NemoAttention: Module {
    let heads: Int
    let dim: Int
    let indexer: NemoIndexer
    private let inputProjection = FusedQuantizedLinearProjectionCache()
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ args: NemoChonkConfiguration) {
        heads = args.numAttentionHeads
        dim = args.headDim
        indexer = NemoIndexer(args)
        _qProj.wrappedValue = Linear(args.hiddenSize, heads * dim, bias: false)
        _kProj.wrappedValue = Linear(args.hiddenSize, dim, bias: false)
        _vProj.wrappedValue = Linear(args.hiddenSize, dim, bias: false)
        _oProj.wrappedValue = Linear(heads * dim, args.hiddenSize, bias: false)
    }

    override func updateModule(key: String, _ value: Any) throws {
        inputProjection.invalidate()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        inputProjection.invalidate()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    func prepareProjection() throws {
        _ = try inputProjection.prepare(enabled: true, linears: [qProj, kProj, vProj]) { views in
            var modules = ModuleChildren()
            for (name, view) in zip(["q_proj", "k_proj", "v_proj"], views) {
                modules[name] = .value(view)
            }
            try update(modules: modules, verify: [])
        }
    }

    func callAsFunction(_ x: MLXArray, cache: CacheList?) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let qkv: [MLXArray]
        if !training, let fused = inputProjection.fused {
            qkv = split(projectRows(fused, x), indices: [heads * dim, (heads + 1) * dim], axis: -1)
        } else {
            qkv = [projectRows(qProj, x), projectRows(kProj, x), projectRows(vProj, x)]
        }
        let q = qkv[0].reshaped(b, t, heads, dim).swappedAxes(1, 2)
        var k = qkv[1].reshaped(b, 1, t, dim)
        var v = qkv[2].reshaped(b, 1, t, dim)
        let topK = indexer.dsa.topK
        let scale = pow(Float(dim), -0.5)
        let indexCache = cache?[1] as? NemoIndexerCache
        let kv = cache?[0]
        let offset = kv?.offset ?? 0
        let n = offset + t
        let y: MLXArray
        if t == 2 || (t == 1 && n > topK), let plain = kv as? KVCacheSimple {
            let keys = indexer.keys(x, cache: indexCache)
            (k, v) = plain.update(keys: k, values: v)
            // A pair can straddle the sparse threshold. Match the visible prefix
            // of each decode step, including ties at the selection boundary.
            func attendRow(_ i: Int) -> MLXArray {
                let row = i ..< (i + 1)
                let length = offset + i + 1
                let query = q[0..., 0..., row]
                if length <= topK {
                    return MLXFast.scaledDotProductAttention(
                        queries: query, keys: k[0..., 0..., ..<length],
                        values: v[0..., 0..., ..<length], scale: scale, mask: .none)
                }
                let indices = indexer(x[0..., row], keys: keys[0..., 0..., ..<length])
                if !training,
                    let result = nemoIndexedDecode(
                        query: query, keys: k, values: v, indices: indices, scale: scale)
                {
                    return result
                }
                let rows = broadcast(indices.swappedAxes(2, 3), to: [b, 1, topK, dim])
                return MLXFast.scaledDotProductAttention(
                    queries: query, keys: takeAlong(k, rows, axis: 2),
                    values: takeAlong(v, rows, axis: 2), scale: scale, mask: .none)
            }
            y = t == 1 ? attendRow(0) : concatenated([attendRow(0), attendRow(1)], axis: 2)
        } else if n <= topK {
            // Every causal key fits. Save index keys for later decode without scoring them.
            if indexCache != nil { _ = indexer.keys(x, cache: indexCache) }
            y = attentionWithCacheUpdate(
                queries: q, keys: k, values: v, cache: kv, scale: scale,
                mask: t == 1 ? .none : .causal)
        } else {
            let keys = indexer.keys(x, cache: indexCache)
            let plain = kv as? KVCacheSimple
            if let plain { (k, v) = plain.update(keys: k, values: v) }
            // Native caches append each tile. Plain caches already hold the whole prefix.
            let native = plain == nil ? kv : nil
            func attend(_ range: Range<Int>, mask: MLXFast.ScaledDotProductAttentionMaskMode)
                -> MLXArray
            {
                let rows = native == nil ? 0 ..< (offset + range.upperBound) : range
                return attentionWithCacheUpdate(
                    queries: q[0..., 0..., range], keys: k[0..., 0..., rows],
                    values: v[0..., 0..., rows], cache: native, scale: scale, mask: mask)
            }
            var parts = [MLXArray]()
            let prefix = max(0, topK - offset)
            if prefix > 0 { parts.append(attend(0 ..< prefix, mask: .causal)) }
            let tensorTiles =
                native == nil && !training && b == 1 && heads == 16
                && dim == 256 && topK <= 2048 && topK.isMultiple(of: 32)
                && nemoHasTensorOps
            let scoreWidth = tensorTiles ? max(n, heads * topK) : n
            let blockSize = nemoIndexTileSize(rows: t - prefix, batch: b, width: scoreWidth)
            for start in stride(from: prefix, to: t, by: blockSize) {
                let end = min(t, start + blockSize)
                let range = start ..< end
                let length = offset + end
                let indices = indexer(
                    x[0..., range], keys: tensorTiles ? keys : keys[0..., 0..., ..<length],
                    offset: tensorTiles ? offset + start : nil)
                // The dense prefix guarantees at least topK visible rows for every query.
                if tensorTiles,
                    let sparse = nemoSparseAttention(
                        queries: q[0..., 0..., range], keys: k, values: v,
                        indices: indices, scale: scale)
                {
                    parts.append(sparse)
                } else {
                    let causal = createCausalMask(n: range.count, offset: offset + start)
                    let selected = putAlong(
                        MLXArray.zeros([b, 1, range.count, length], dtype: .bool),
                        indices, values: MLXArray(true), axis: -1)
                    parts.append(attend(range, mask: .array(selected & causal)))
                }
            }
            y = parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
        }
        return projectRows(oProj, y.swappedAxes(1, 2).reshaped(b, t, heads * dim))
    }
}

// MARK: - Feed-forward layers

private let clampedActivation = MLXFast.metalKernel(
    name: "nemo_clamp", inputNames: ["x", "scale"], outputNames: ["y"],
    source: """
        uint i = thread_position_in_grid.x;
        float z = max(float(T(scale * tanh(float(x[i]) / scale))), 0.f);
        y[i] = T(z * z);
        """)

private let clampedSquaredReLU: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { x, limit in
    let y = maximum(limit * tanh(x * (1 / limit)), 0)
    return y * y
}

private func squaredReLU(_ x: MLXArray, limit: Float) -> MLXArray {
    if limit > 0, x.dtype == .bfloat16, nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu
    {
        return clampedActivation(
            [x, MLXArray(limit)], template: [("T", x.dtype)], grid: (x.size, 1, 1),
            threadGroup: (256, 1, 1), outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
    }
    if limit > 0 { return clampedSquaredReLU(x, MLXArray(limit).asType(x.dtype)) }
    let y = maximum(x, 0)
    return y * y
}

private final class NemoMLP: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    let limit: Float

    init(_ args: NemoChonkConfiguration, width: Int) {
        _w1.wrappedValue = Linear(args.hiddenSize, width, bias: false)
        _w2.wrappedValue = Linear(width, args.hiddenSize, bias: false)
        limit = args.squaredReluTanhClampScale
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        projectRows(w2, squaredReLU(projectRows(w1, x), limit: limit))
    }
}

private final class NemoExperts: Module {
    @ModuleInfo var w1: SwitchLinear
    @ModuleInfo var w2: SwitchLinear
    let limit: Float

    init(_ args: NemoChonkConfiguration) {
        let moe = args.moe
        _w1.wrappedValue = SwitchLinear(
            inputDims: moe.expertLatentDim, outputDims: moe.expertHiddenDim,
            numExperts: moe.numExperts,
            bias: false)
        _w2.wrappedValue = SwitchLinear(
            inputDims: moe.expertHiddenDim, outputDims: moe.expertLatentDim,
            numExperts: moe.numExperts,
            bias: false)
        limit = args.squaredReluTanhClampScale
    }

    func callAsFunction(_ latent: MLXArray, indices: MLXArray) -> MLXArray {
        var x = expandedDimensions(latent, axes: [-2, -3])
        var idx = indices
        var inverse: MLXArray?
        // Verification must use the same gather as one row. For longer prompts,
        // match MLXLMCommon's shouldSortExpertRoutes thresholds.
        let sorted = indices.dim(1) > 2 && indices.size >= (w1 is QuantizedSwitchLinear ? 16 : 64)
        if sorted { (x, idx, inverse) = gatherSort(x: x, indices: indices) }
        x = squaredReLU(w1(x, idx, sortedIndices: sorted), limit: limit)
        x = w2(x, idx, sortedIndices: sorted)
        if let inverse { x = scatterUnsort(x: x, invOrder: inverse, shape: indices.shape) }
        return x.squeezed(axis: -2)
    }
}

private final class NemoMoE: Module {
    let moe: NemoChonkConfiguration.MoE
    @ModuleInfo var gate: Linear
    @ParameterInfo(key: "router_biases") var routerBiases: MLXArray
    @ModuleInfo(key: "routed_expert_down_proj") var down: Linear
    @ModuleInfo(key: "routed_expert_up_proj") var up: Linear
    @ModuleInfo(key: "routed_expert_norm") var norm: RMSNorm
    @ModuleInfo(key: "switch_mlp") var experts: NemoExperts
    @ModuleInfo(key: "shared_experts") var shared: NemoMLP

    init(_ args: NemoChonkConfiguration) {
        let moe = args.moe
        self.moe = moe
        _gate.wrappedValue = Linear(args.hiddenSize, moe.numExperts, bias: false)
        _routerBiases.wrappedValue = .zeros([moe.numExperts])
        _down.wrappedValue = Linear(args.hiddenSize, moe.expertLatentDim, bias: false)
        _up.wrappedValue = Linear(moe.expertLatentDim, args.hiddenSize, bias: false)
        _norm.wrappedValue = RMSNorm(dimensions: moe.expertLatentDim, eps: args.rmsNormEps)
        _experts.wrappedValue = NemoExperts(args)
        _shared.wrappedValue = NemoMLP(args, width: moe.expertHiddenDim)
    }

    func callAsFunction(_ x: MLXArray, shortcut: MLXArray) -> MLXArray {
        let logits = projectRows(gate, shortcut).asType(.float32)
        let probs = sigmoid(logits)
        let selection = (moe.routerBiasSpace == "logit" ? logits : probs) + routerBiases
        let topExperts = moe.numExpertsPerTok
        let indices: MLXArray
        var weights: MLXArray
        // A sorted top-k changes the BF16 reduction order when combining experts.
        if !training, shortcut.dtype != .bfloat16, supportsFusedRouterTopK(selection, k: topExperts)
        {
            // Bias affects selection only. Keep the sigmoid normalization and its epsilon below.
            (indices, weights) = fusedRouterTopK(
                selection: selection, values: probs, k: topExperts, normalize: false,
                order: .descending)
        } else {
            let order = argPartition(-selection, kth: topExperts - 1, axis: -1)
            indices = order[.ellipsis, ..<topExperts]
            weights = takeAlong(probs, indices, axis: -1)
        }
        weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        weights = (weights * moe.routedScale).asType(shortcut.dtype)
        let y = experts(projectRows(down, shortcut), indices: indices)
        return shared(x) + projectRows(up, norm((y * weights[.ellipsis, .newAxis]).sum(axis: -2)))
    }
}

// MARK: - Wide residual streams

private let mixNorm = MLXFast.metalKernel(
    name: "nemo_mix_norm", inputNames: ["x", "mix", "norm", "eps"], outputNames: ["y"],
    source: """
        const int row = threadgroup_position_in_grid.x;
        const int tid = thread_index_in_threadgroup;
        const int lane = thread_index_in_simdgroup;
        const int group = simdgroup_index_in_threadgroup;
        float value[12], square = 0;
        for (int j = 0; j < 12; ++j) {
            int base = row * Streams * 3072 + j * 256 + tid;
            float sum = 0;
            for (int i = 0; i < 3; ++i) {
                float v = float(x[base + (Streams == 1 ? 0 : i * 3072)]);
                sum = fma(float(T(mix[i])), v, sum);
            }
            value[j] = float(T(sum));
            square = fma(value[j], value[j], square);
        }
        threadgroup float partial[8];
        square = simd_sum(square);
        if (lane == 0) partial[group] = square;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum(lane < 8 ? partial[lane] : 0.f) / 3072.f + eps);
        for (int j = 0; j < 12; ++j) {
            int i = j * 256 + tid;
            y[row * 3072 + i] = T(value[j] * inv * float(norm[i]));
        }
        """)

private func readNorm(_ x: MLXArray, _ mix: MLXArray, _ norm: RMSNorm) -> MLXArray {
    guard !norm.training, x.dtype == .bfloat16, x.dim(3) == 3072,
        x.dim(2) == 1 || x.dim(2) == 3, mix.size == 3, norm.weight.dtype == x.dtype,
        nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu
    else { return norm(readStreams(x, mix)) }
    return mixNorm(
        [x, mix, norm.weight, MLXArray(norm.eps)],
        template: [("T", x.dtype), ("Streams", x.dim(2))],
        grid: (x.dim(0) * x.dim(1) * 256, 1, 1), threadGroup: (256, 1, 1),
        outputShapes: [[x.dim(0), x.dim(1), 3072]], outputDTypes: [x.dtype])[0]
}

private let mergeStreams = MLXFast.metalKernel(
    name: "nemo_residual", inputNames: ["x", "u", "retain", "write"], outputNames: ["y"],
    source: """
        uint i = thread_position_in_grid.x;
        uint base = i / 3072 * 3072;
        for (int j = 0; j < 3; ++j) {
            uint pos = base * 3 + j * 3072 + i % 3072;
            float a = float(x[Streams == 1 ? i : pos]);
            y[pos] = T(fma(float(u[i]), float(write[j]), a * float(retain[j])));
        }
        """)

private let readStreams: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    x, weight in
    (x * expandedDimensions(weight.asType(x.dtype), axis: -1)).sum(axis: 2)
}

private let writeStreams: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
    inputs in
    let x = inputs[0]
    let update = inputs[1]
    let retain = expandedDimensions(inputs[2].asType(x.dtype), axis: -1)
    let write = expandedDimensions(inputs[3].asType(x.dtype), axis: -1)
    return [x * retain + expandedDimensions(update, axis: 2) * write]
}

private final class NemoConnection: Module {
    @ParameterInfo(key: "read_weight") var readWeight: MLXArray
    @ParameterInfo(key: "retain_weight") var retainWeight: MLXArray
    @ParameterInfo(key: "write_weight") var writeWeight: MLXArray

    init(_ count: Int) {
        _readWeight.wrappedValue = MLXArray.ones([count]) / Float(count)
        _retainWeight.wrappedValue = .ones([count])
        _writeWeight.wrappedValue = .ones([count])
    }

    func write(_ x: MLXArray, _ update: MLXArray) -> MLXArray {
        guard !training, x.dtype == .bfloat16, update.dtype == x.dtype,
            x.dim(3) == 3072, x.dim(2) == 1 || x.dim(2) == 3,
            retainWeight.size == 3, writeWeight.size == 3,
            nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu
        else { return writeStreams([x, update, retainWeight, writeWeight])[0] }
        return mergeStreams(
            [x, update, retainWeight, writeWeight],
            template: [("Streams", x.dim(2)), ("T", x.dtype)],
            grid: (update.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[x.dim(0), x.dim(1), 3, 3072]], outputDTypes: [x.dtype])[0]
    }
}

private final class NemoBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "attn_conn") var attnConnection: NemoConnection
    @ModuleInfo(key: "linear_attn") var linear: NemoGDP?
    @ModuleInfo(key: "self_attn") var attention: NemoAttention?
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm?
    @ModuleInfo(key: "ffn_conn") var ffnConnection: NemoConnection?
    @ParameterInfo(key: "shortcut_read_weight") var shortcutWeight: MLXArray?
    @ModuleInfo(key: "shortcut_pre_norm") var shortcutNorm: RMSNorm?
    @ModuleInfo var mlp: Module?

    init(_ args: NemoChonkConfiguration, block: String) {
        func norm() -> RMSNorm { RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) }
        _inputNorm.wrappedValue = norm()
        _attnConnection.wrappedValue = NemoConnection(args.streams)
        if block.first == "M" {
            _linear.wrappedValue = NemoGDP(args)
        } else {
            _attention.wrappedValue = NemoAttention(args)
        }
        if block.count == 2 {
            _postNorm.wrappedValue = norm()
            _ffnConnection.wrappedValue = NemoConnection(args.streams)
            if block.last == "E" {
                _shortcutNorm.wrappedValue = norm()
                _shortcutWeight.wrappedValue = MLXArray.ones([args.streams]) / Float(args.streams)
                _mlp.wrappedValue = NemoMoE(args)
            } else {
                _mlp.wrappedValue = NemoMLP(args, width: args.intermediateSize)
            }
        }
    }

    func callAsFunction(_ streams: MLXArray, cache: KVCache?, checkpoint: Bool) -> MLXArray {
        let x = readNorm(streams, attnConnection.readWeight, inputNorm)
        let update: MLXArray
        if let linear {
            update = linear(x, cache: cache as? MambaCache, checkpoint: checkpoint)
        } else if let attention {
            update = attention(x, cache: cache as? CacheList)
        } else {
            preconditionFailure("Missing NemoChonk attention layer")
        }
        let y = attnConnection.write(streams, update)
        guard let ffnConnection, let postNorm else { return y }
        let input = readNorm(y, ffnConnection.readWeight, postNorm)
        if let moe = mlp as? NemoMoE, let shortcutNorm, let shortcutWeight {
            // Routed experts read the pre-attention streams, shared experts the updated ones.
            let shortcut = readNorm(streams, shortcutWeight, shortcutNorm)
            return ffnConnection.write(y, moe(input, shortcut: shortcut))
        }
        guard let dense = mlp as? NemoMLP else {
            preconditionFailure("Missing NemoChonk feed-forward layer")
        }
        return ffnConnection.write(y, dense(input))
    }
}

private final class NemoChonkModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [NemoBlock]
    @ParameterInfo(key: "head_read_weight") var headReadWeight: MLXArray
    let norm: RMSNorm

    init(_ args: NemoChonkConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        layers = args.blocks.map { NemoBlock(args, block: $0) }
        _headReadWeight.wrappedValue = MLXArray.ones([args.streams]) / Float(args.streams)
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    override func update(
        modules: ModuleChildren, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        var modules = modules
        // Expert-only checkpoints leave gaps for dense blocks. MLXNN expects a
        // dictionary for every block when recursively replacing submodules.
        if case .array(let updates) = modules["layers"],
            updates.contains(where: { if case .dictionary = $0 { true } else { false } })
        {
            modules["layers"] = .array(
                updates.map { item in
                    if case .none = item { return .dictionary([:]) }
                    return item
                })
        }
        return try super.update(
            modules: modules, verify: verify, path: path, modulePath: modulePath)
    }

    func callAsFunction(_ tokens: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(embedTokens(tokens), cache: cache)
    }

    func forward(_ embeddings: MLXArray, cache: [KVCache]?, checkpoint: Bool = false) -> MLXArray {
        let layerCaches = cache?.count == layers.count ? cache : nil
        var streams = expandedDimensions(embeddings, axis: 2)
        for (i, layer) in layers.enumerated() {
            streams = layer(streams, cache: layerCaches?[i], checkpoint: checkpoint)
        }
        return readNorm(streams, headReadWeight, norm)
    }
}

// The prediction head has ordinary residuals and a separate sparse attention cache.
private final class NemoPredictionHead: Module {
    final class Layer: Module {
        @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
        @ModuleInfo(key: "self_attn") var attention: NemoAttention
        @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
        @ModuleInfo(key: "shortcut_pre_norm") var shortcutNorm: RMSNorm
        let mlp: NemoMoE

        init(_ args: NemoChonkConfiguration) {
            func norm() -> RMSNorm { RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps) }
            _inputNorm.wrappedValue = norm()
            _postNorm.wrappedValue = norm()
            _shortcutNorm.wrappedValue = norm()
            _attention.wrappedValue = NemoAttention(args)
            mlp = NemoMoE(args)
        }

        func callAsFunction(_ x: MLXArray, cache: CacheList?) -> MLXArray {
            let y = x + attention(inputNorm(x), cache: cache)
            return y + mlp(postNorm(y), shortcut: shortcutNorm(x))
        }
    }

    @ModuleInfo(key: "norm_e") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "norm_h") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "eagle_linear") var projection: Linear
    let layers: [Layer]
    let norm: RMSNorm

    init(_ args: NemoChonkConfiguration) {
        let width = args.hiddenSize
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: width, eps: args.rmsNormEps)
        _projection.wrappedValue = Linear(2 * width, width, bias: false)
        layers = [Layer(args)]
        norm = RMSNorm(dimensions: width, eps: args.rmsNormEps)
    }

    func callAsFunction(_ embeddings: MLXArray, hidden: MLXArray, cache: CacheList?) -> MLXArray {
        let x = projection(concatenated([embeddingNorm(embeddings), hiddenNorm(hidden)], axis: -1))
        return norm(layers[0](x, cache: cache))
    }
}

/// A text-only NemoChonk model with recurrent and sparse attention blocks.
/// Checkpoint loading skips the optional multi-token prediction weights under `mtp.*`.
public final class NemoChonkModel: Module, KVCacheDimensionProvider, LoRAModel {
    @ModuleInfo private var mtp: NemoPredictionHead?
    private let model: NemoChonkModelInner
    private let fp32Logits: Bool
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    public convenience init(_ args: NemoChonkConfiguration) {
        self.init(args, withMTP: false)
    }

    package init(_ args: NemoChonkConfiguration, withMTP: Bool) {
        if withMTP { _mtp.wrappedValue = NemoPredictionHead(args) }
        _ = NemoIndexerCache.registration
        model = NemoChonkModelInner(args)
        fp32Logits = args.unembLogitsInFP32 == true
        _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        kvHeads = Array(repeating: args.numKeyValueHeads, count: args.blocks.count)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs, cache: cache))
    }

    package func embed(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }

    package func hidden(_ embeddings: MLXArray, cache: [KVCache]?, checkpoint: Bool = false)
        -> MLXArray
    {
        model.forward(embeddings, cache: cache, checkpoint: checkpoint)
    }

    package func logits(_ hidden: MLXArray) -> MLXArray {
        // Cast before projection so close candidates stay distinct during sampling.
        projectRows(lmHead, fp32Logits ? hidden.asType(.float32) : hidden)
    }

    package var hasPredictionHead: Bool { mtp != nil }

    package func draftCache() -> [KVCache] {
        guard let mtp else { return [] }
        let width = mtp.layers[0].attention.indexer.dsa.headDim
        return [CacheList(KVCacheSimple(), NemoIndexerCache(headDim: width))]
    }

    package func predict(
        _ tokens: MLXArray, hidden: MLXArray, cache: [KVCache], sampler: any LogitSampler
    ) -> MLXArray {
        guard let mtp else { preconditionFailure("Missing NemoChonk prediction head") }
        let count = tokens.dim(1)
        let step = PrefillParameters.defaultStepSize
        var last = MLXArray()
        for start in stride(from: 0, to: count, by: step) {
            let range = start ..< min(start + step, count)
            last = mtp(
                embed(tokens[0..., range]), hidden: hidden[0..., range, 0...],
                cache: cache.first as? CacheList)
            if range.upperBound < count { asyncEval(cache) }
        }
        let next = logits(last[0..., (-1)..., 0...])
        return normalizedMTPColumn(sampler.sample(logits: next[0..., 0, 0...]))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = model(input.tokens, cache: cache)
        return .init(logits: logits(quantizedVocabularyProjectionInput(hidden, projection: lmHead)))
    }

    public func prepare() throws {
        for layer in model.layers {
            try layer.linear?.prepareProjection()
            try layer.attention?.prepareProjection()
        }
        if let mtp {
            for layer in mtp.layers { try layer.attention.prepareProjection() }
        }
    }

    package func promptValidationError(_ input: LMInput.Text, cache: [KVCache]) -> String? {
        guard input.masksNothing else {
            return "Mistral 5 requires an unpadded prompt."
        }
        guard cache.count == model.layers.count else {
            return "Mistral 5 requires one cache per layer."
        }
        for (index, layer) in model.layers.enumerated() {
            guard let attention = layer.attention else {
                if !(cache[index] is MambaCache) {
                    return "Mistral 5 layer \(index) requires a recurrent cache."
                }
                continue
            }
            guard let list = cache[index] as? CacheList, list.children.count == 2,
                let keys = list.children[1] as? NemoIndexerCache,
                keys.headDim == nil || keys.headDim == attention.indexer.dsa.headDim
            else {
                return
                    "Mistral 5 layer \(index) requires an attention cache and matching index keys."
            }
            let kv = list.children[0]
            guard
                kv is KVCacheSimple || kv is any QuantizedKVCacheProtocol
                    || kv is any KVCacheAttentionProtocol || kv is any SharedAttentionKVCache,
                !(kv is ChunkedKVCache), kv.maxSize == nil, kv.offset == keys.offset
            else {
                return
                    "Mistral 5 layer \(index) requires unbounded KV and index caches at the same offset."
            }
        }
        return nil
    }

    /// Creates recurrent state and an unbounded cache for sparse attention.
    /// The indexer needs the full prefix even when the KV cache is quantized.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded cache.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        if let capacity = try parameters?.effectiveKVCacheCapacity() {
            throw KVCacheConfigurationError.incompatibleCapacity(
                expected: capacity.maxTokens, count: model.layers.count { $0.attention != nil })
        }
        try NemoIndexerCache.registration.get()
        return model.layers.map { layer in
            guard let attention = layer.attention else { return MambaCache() }
            let headDim = attention.indexer.dsa.headDim
            return CacheList(KVCacheSimple(), NemoIndexerCache(headDim: headDim))
        }
    }

    public var excludedCheckpointNamespaces: [String] { mtp == nil ? ["mtp"] : [] }

    public var loraLayers: [Module] { model.layers }
}
