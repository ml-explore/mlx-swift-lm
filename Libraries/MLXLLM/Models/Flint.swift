// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/flint

// MARK: - Fused projections

/// Quantized projections of one input, run as one matmul while decoding.
///
/// The registered projections become views of the fused weights, so the checkpoint names and
/// the memory stay the same.
private final class FlintFusedProjections {
    private let cache = FusedQuantizedLinearProjectionCache()
    private var views: [Linear] = []

    func prepare(_ linears: [Linear], install: ([Linear]) throws -> Void) throws {
        if !isReady(linears) { cache.invalidate() }
        try cache.prepare(enabled: true, linears: linears) {
            try install($0)
            views = $0
        }
    }

    func invalidate() {
        cache.invalidate()
    }

    /// Whether `linears` are still the installed views. An adapter replaces them.
    func isReady(_ linears: [Linear]) -> Bool {
        cache.isPrepared && zip(linears, views).allSatisfy { $0 === $1 }
    }

    /// The outputs of `linears`, or `nil` when they have to run one by one.
    ///
    /// MLX runs 1 or 2 rows through its matrix-vector kernel, where a result does not depend on
    /// the output size. More rows can take a matrix kernel, chosen by size and GPU, that rounds
    /// differently.
    func callAsFunction(_ x: MLXArray, _ linears: [Linear]) -> [MLXArray]? {
        guard x.size / x.dim(-1) < 3, isReady(linears), let fused = cache.fused else { return nil }
        let output = fused(x)
        var end = 0
        return linears.map {
            let start = end
            end += $0.weight.dim(0)
            return output[.ellipsis, start ..< end]
        }
    }
}

// MARK: - Attention

/// A chunk must not see more keys than single tokens do through a cache smaller than the window.
private func visibleWindow(_ window: Int, _ cache: KVCache?) -> Int {
    min(window, cache?.maxSize ?? window)
}

private final class Attention: Module {
    let headDim: Int
    let scale: Float
    let window: Int?
    let rope: RoPE?

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ParameterInfo(key: "softmax_offset") var sinks: MLXArray
    private let fusedProjections = FlintFusedProjections()

    init(_ args: FlintConfiguration, sliding: Bool) {
        let dim = args.hiddenSize
        let d = args.headDim
        headDim = d
        scale = pow(Float(d), -0.5)
        window = sliding ? args.slidingWindow : nil
        rope = sliding ? RoPE(dimensions: d, traditional: false, base: args.theta) : nil
        _qProj.wrappedValue = Linear(dim, args.attentionHeads * d, bias: false)
        _kProj.wrappedValue = Linear(dim, args.kvHeads * d, bias: false)
        _vProj.wrappedValue = Linear(dim, args.kvHeads * d, bias: false)
        _oProj.wrappedValue = Linear(args.attentionHeads * d, dim, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: d, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: d, eps: args.rmsNormEps)
        _sinks.wrappedValue = MLXArray.zeros([args.attentionHeads])
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        // The fused projection holds a copy of the weights.
        defer { fusedProjections.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { fusedProjections.isReady([qProj, kProj, vProj]) }

    func prepare() throws {
        try fusedProjections.prepare([qProj, kProj, vProj]) { views in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(views[0]), "k_proj": .value(views[1]),
                    "v_proj": .value(views[2]),
                ]), verify: [])
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (b, n) = (x.dim(0), x.dim(1))
        let fused = fusedProjections(x, [qProj, kProj, vProj])
        var q = qNorm((fused?[0] ?? qProj(x)).reshaped(b, n, -1, headDim)).swappedAxes(1, 2)
        var k = kNorm((fused?[1] ?? kProj(x)).reshaped(b, n, -1, headDim)).swappedAxes(1, 2)
        var v = (fused?[2] ?? vProj(x)).reshaped(b, n, -1, headDim).swappedAxes(1, 2)
        if let rope {
            let offset = cache?.ropeOffset
            q = applyRotaryPosition(rope, to: q, offset: offset)
            k = applyRotaryPosition(rope, to: k, offset: offset)
        }

        let output: MLXArray
        if let cache = cache as? QuantizedKVCacheProtocol {
            let (keys, values) = cache.updateQuantized(keys: k, values: v)
            output = quantizedCacheAttention(
                queries: q, quantizedKeys: keys, quantizedValues: values,
                scale: scale, mask: mask, groupSize: cache.groupSize,
                bits: cache.bits, mode: cache.mode, sinks: sinks)
        } else {
            if let cache {
                (k, v) = cache.update(keys: k, values: v)
            }
            // An array mask already holds the window.
            let windowSize =
                if case .causal = mask, let window { visibleWindow(window, cache) } else { -1 }
            output = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, windowSize: windowSize, mask: mask,
                sinks: sinks)
        }
        return oProj(output.swappedAxes(1, 2).reshaped(b, n, -1))
    }
}

// MARK: - Feed-forward

// A routed FP16 product can overflow before the down projection brings it back in range.
private func flintSwiGLU(_ gate: MLXArray, _ up: MLXArray) -> MLXArray {
    if gate.dtype == .float16 {
        return swiGLU(gate.asType(.float32), up.asType(.float32))
    }
    return swiGLU(gate, up)
}

private final class MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    private let fusedProjections = FlintFusedProjections()

    init(_ dim: Int, _ hidden: Int) {
        _gateProj.wrappedValue = Linear(dim, hidden, bias: false)
        _upProj.wrappedValue = Linear(dim, hidden, bias: false)
        _downProj.wrappedValue = Linear(hidden, dim, bias: false)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        defer { fusedProjections.invalidate() }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    var isFused: Bool { fusedProjections.isReady([gateProj, upProj]) }

    func prepare() throws {
        try fusedProjections.prepare([gateProj, upProj]) { views in
            try update(
                modules: ModuleChildren(values: [
                    "gate_proj": .value(views[0]), "up_proj": .value(views[1]),
                ]), verify: [])
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let fused = fusedProjections(x, [gateProj, upProj])
        let product = flintSwiGLU(fused?[0] ?? gateProj(x), fused?[1] ?? upProj(x))
        return downProj(product).asType(x.dtype)
    }
}

private final class FlintNVFP4Experts: QuantizedSwitchLinear {
    @ParameterInfo(key: "global_scale") var globalScale: MLXArray

    init(_ experts: SwitchLinear, globalScale: MLXArray) {
        _globalScale.wrappedValue = globalScale
        super.init(experts, groupSize: 16, bits: 4, mode: .nvfp4)
    }

    override func callAsFunction(
        _ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false
    ) -> MLXArray {
        project(x, indices, sortedIndices: sortedIndices, globalScale: globalScale)
    }
}

private final class SparseMoE: Module, UnaryLayer {
    let topK: Int
    @ModuleInfo var gate: Linear
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray
    @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: MLP

    init(_ args: FlintConfiguration) {
        topK = args.expertsPerToken
        _expertBias.wrappedValue = MLXArray.zeros([args.numExperts])
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _experts.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts, activation: MLXNN.silu, activationProduct: flintSwiGLU)
        _sharedExpert.wrappedValue = MLP(args.hiddenSize, args.sharedExpertIntermediateSize)
    }

    func prepare() throws {
        try sharedExpert.prepare()
        // The router input is float32, which would promote the weight again on every call.
        if type(of: gate) == Linear.self, gate.weight.dtype != .float32 {
            let weight = gate.weight.asType(.float32)
            eval(weight)
            gate.update(parameters: ModuleParameters(values: ["weight": .value(weight)]))
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scores = sigmoid(gate(x.asType(.float32)))
        // The bias selects experts. Their weights come from the original scores.
        let selection = scores + expertBias
        let indices: MLXArray
        let weights: MLXArray
        if !training && supportsFusedRouterTopK(scores, k: topK) {
            (indices, weights) = fusedRouterTopK(
                selection: selection, values: scores, k: topK, normalize: true, order: .descending)
        } else {
            indices = stopGradient(
                MLX.argPartition(-selection, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
            let selected = takeAlong(scores, indices, axis: -1)
            weights = selected / selected.sum(axis: -1, keepDims: true)
        }
        let tokens = x.size / x.dim(-1)
        let routed = experts.callAndWeightedReduce(
            x.reshaped(tokens, -1), indices.reshaped(tokens, topK),
            weights: weights.reshaped(tokens, topK), fuseSortedReduction: true)
        return routed.asType(x.dtype).reshaped(x.shape) + sharedExpert(x)
    }
}

private final class DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: Attention
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    let mlp: UnaryLayer

    init(_ args: FlintConfiguration, index: Int) {
        _attention.wrappedValue = Attention(args, sliding: args.layerTypes[index] == .sliding)
        _inputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        if args.mlpOnlyLayers.contains(index) {
            mlp = MLP(args.hiddenSize, args.intermediateSize)
        } else {
            mlp = SparseMoE(args)
        }
    }

    var fusedProjectionCount: Int {
        let dense = mlp as? MLP ?? (mlp as? SparseMoE)?.sharedExpert
        return [attention.isFused, dense?.isFused == true].count { $0 }
    }

    func prepare() throws {
        try attention.prepare()
        try (mlp as? MLP)?.prepare()
        try (mlp as? SparseMoE)?.prepare()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = x + attention(inputNorm(x), mask: mask, cache: cache)
        return h + mlp(postNorm(h))
    }
}

private final class FlintModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [DecoderLayer]
    let norm: RMSNorm
    let fullIndex: Int?
    let slidingIndex: Int?
    let window: Int

    init(_ args: FlintConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = args.layerTypes.indices.map { DecoderLayer(args, index: $0) }
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        fullIndex = args.layerTypes.firstIndex(of: .full)
        slidingIndex = args.layerTypes.firstIndex(of: .sliding)
        window = args.slidingWindow
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let full = fullIndex.map { createAttentionMask(h: h, cache: cache?[$0]) }
        let sliding = slidingIndex.map { slidingMask(h, cache: cache?[$0]) }
        for (i, layer) in layers.enumerated() {
            let mask = layer.attention.window == nil ? full : sliding
            h = layer(h, mask: mask ?? .none, cache: cache?[i])
        }
        return norm(h)
    }

    /// SDPA skips the keys outside `windowSize`, but it needs them oldest first. A rotating cache
    /// returns them so after a write of several tokens, unless it pins a prefix.
    private func slidingMask(
        _ h: MLXArray, cache: KVCache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if h.dim(1) > 1,
            cache == nil || (cache as? RotatingKVCache)?.preservedPrefixTokens == 0
        {
            return .causal
        }
        return createAttentionMask(
            h: h, cache: cache, windowSize: visibleWindow(window, cache))
    }
}

// MARK: - Model

struct FlintPrompt: Sendable {
    let assistant: Int
    let open: Int
    let close: Int

    init?(tokenizer: any Tokenizer, reasoning: ReasoningConfig?) {
        guard let reasoning, reasoning.startDelimiter == "<think>",
            reasoning.endDelimiter == "</think>",
            let assistant = tokenizer.singleTokenID(for: "<|assistant|>"),
            let open = tokenizer.singleTokenID(for: reasoning.startDelimiter),
            let close = tokenizer.singleTokenID(for: reasoning.endDelimiter)
        else { return nil }
        self.assistant = assistant
        self.open = open
        self.close = close
    }

    func prime(_ tokens: inout [Int], context: [String: any Sendable]?) {
        // Flint can omit <think> after a bare assistant marker and emit only </think>.
        guard tokens.last == assistant, context?["add_generation_prompt"] as? Bool != false else {
            return
        }
        tokens.append(open)
        if context?["enable_thinking"] as? Bool == false { tokens.append(close) }
    }
}

public final class FlintModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }
    public var toolCallFormat: ToolCallFormat? { .glm4 }
    public var reasoningConfig: ReasoningConfig? {
        .init(
            startDelimiter: "<think>", endDelimiter: "</think>",
            promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true))
    }
    public var loraLayers: [Module] { model.layers }

    private let model: FlintModelInner
    private let configuration: FlintConfiguration
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: FlintConfiguration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = Array(repeating: args.kvHeads, count: args.hiddenLayers)
        model = FlintModelInner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(hiddenStates(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = hiddenStates(input.tokens, cache: cache)
        return .init(
            logits: nextTokenVocabularyProjection(
                hidden, head: lmHead, embedding: model.embedTokens))
    }

    var fusedProjectionCount: Int { model.layers.map(\.fusedProjectionCount).reduce(0, +) }

    public func prepare() throws {
        for layer in model.layers { try layer.prepare() }
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try configuration.layerTypes.map { kind in
            if kind == .sliding {
                return try makeSlidingWindowKVCache(
                    parameters: parameters, window: configuration.slidingWindow)
            }
            // Attention sinks need the keys and values or the affine quantized path.
            return try makeAttentionKVCache(parameters: parameters, start: kvCacheStart)
                as? RotatingKVCache ?? DirectAttentionKVCache()
        }
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try normalize(ModelCheckpoint(weights: weights)).weights
    }

    private func normalize(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try source.mapNames(
            using: CheckpointNameMapping([.replacePrefix("language_model", with: "")]))
        var result = filterLMHeadWeights(
            from: checkpoint.weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)
        // RecursiveSI/flint-int4 stores packed affine weights as bytes.
        for (key, value) in result where value.dtype == .uint8 && key.hasSuffix(".weight") {
            guard result[String(key.dropLast(7)) + ".scales"] != nil else { continue }
            guard value.ndim > 0, value.dim(-1).isMultiple(of: 4) else {
                throw ModelFactoryError.invalidConfiguration("Invalid packed width for \(key)")
            }
            result[key] = value.view(dtype: .uint32)
        }
        stackMoEExpertWeights(&result, expertCount: configuration.numExperts)
        if let key = result.keys.first(where: { $0.contains(".experts.") }) {
            throw ModelFactoryError.invalidConfiguration("Incomplete Flint expert group at \(key)")
        }
        for (index, layer) in model.layers.enumerated() where layer.mlp is SparseMoE {
            let key = "model.layers.\(index).mlp.expert_bias"
            if result[key] == nil {
                result[key] = MLXArray.zeros([configuration.numExperts])
            }
        }
        checkpoint.weights = result
        return checkpoint
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = try normalize(checkpoint)
        if checkpoint.weights.keys.contains(where: { $0.hasSuffix(".weight_scale_2") }) {
            try prepareNVFP4(&checkpoint)
        }
        // The INT4 export can pack the embedding table at 8 bits.
        let path = "model.embed_tokens"
        if let embedding = checkpoint.weights[path + ".weight"], embedding.dtype == .uint32,
            let scales = checkpoint.weights[path + ".scales"],
            let quant = checkpoint.perLayerQuantization?.quantization(layer: path),
            quant.bits == 4, embedding.ndim == 2, scales.ndim == 2,
            embedding.dim(1) * 4 == configuration.hiddenSize,
            scales.dim(1) * quant.groupSize == configuration.hiddenSize
        {
            checkpoint.perLayerQuantization?.perLayerQuantization[path] =
                .quantize(.init(groupSize: quant.groupSize, bits: 8))
        }
        return checkpoint
    }

    private func prepareNVFP4(_ checkpoint: inout ModelCheckpoint) throws {
        var replacements = [(String, Module)]()
        for (path, layer) in leafModules().flattened() {
            let key = path + ".weight_scale_2"
            guard checkpoint.weights[path + ".scales"] != nil,
                let q = checkpoint.perLayerQuantization?.quantization(layer: path)
            else { continue }

            // Install the 8-bit routers in the same pass. Updating only the sparse layers
            // later would leave gaps at the start of the decoder array.
            if q.mode == .affine, q.bits == 8, q.groupSize == 64,
                let module = quantizeSingle(layer: layer, groupSize: 64, bits: 8, mode: .affine)
            {
                replacements.append((path, module))
                continue
            }
            guard q.mode == .nvfp4, q.groupSize == 16, q.bits == 4,
                let scale = checkpoint.weights.removeValue(forKey: key),
                checkpoint.weights[path + ".global_scale"] == nil, scale.dtype == .float32
            else {
                throw ModelFactoryError.invalidConfiguration("Invalid NVFP4 scale at \(path)")
            }

            // Nativ stores a multiplier. MLX expects the maximum before FP8 and FP4 scaling.
            let globalScale = scale * (448 * 6)
            let projection: Module
            if let linear = layer as? Linear, scale.ndim == 0 {
                projection = QuantizedLinear(
                    weight: linear.weight, bias: linear.bias, groupSize: 16, bits: 4,
                    mode: .nvfp4, globalScale: globalScale)
            } else if let experts = layer as? SwitchLinear,
                scale.shape == [configuration.numExperts]
            {
                projection = FlintNVFP4Experts(experts, globalScale: globalScale)
            } else {
                throw ModelFactoryError.invalidConfiguration("Unexpected NVFP4 scale at \(path)")
            }
            checkpoint.weights[path + ".global_scale"] = globalScale
            replacements.append((path, projection))
        }
        try update(modules: ModuleChildren.unflattened(replacements), verify: [])
    }
}

extension FlintModel: InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { lmHead == nil ? [] : [model.embedTokens] }
}

extension FlintModel: DenseLayerConversionProviding {
    // Rounding the router weights changes which experts run.
    package func keepsLayerDense(_ path: String) -> Bool { path.hasSuffix(".mlp.gate") }
}

extension FlintModel: HiddenStateLanguageModel {
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        lmHead?(hiddenStates) ?? model.embedTokens.asLinear(hiddenStates)
    }
}

// MARK: - Configuration

public struct FlintConfiguration: Codable, Sendable, ModelConfigurationValidating {
    enum AttentionKind: String, Codable, Sendable {
        case full = "full_attention"
        case sliding = "sliding_attention"
    }

    struct RopeParameters: Codable, Sendable {
        let ropeTheta: Float?
        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
        }
    }

    let hiddenSize: Int
    let hiddenLayers: Int
    let intermediateSize: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let numExperts: Int
    let expertsPerToken: Int
    let moeIntermediateSize: Int
    let sharedExpertIntermediateSize: Int
    let mlpOnlyLayers: [Int]
    let layerTypes: [AttentionKind]
    let slidingWindow: Int
    let rmsNormEps: Float
    let vocabularySize: Int
    private let ropeTheta: Float?
    private let ropeParameters: RopeParameters?
    private let tied: Bool?

    var theta: Float { ropeParameters?.ropeTheta ?? ropeTheta ?? 10_000 }
    var tieWordEmbeddings: Bool { tied ?? false }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case numExperts = "num_experts"
        case expertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case mlpOnlyLayers = "mlp_only_layers"
        case layerTypes = "layer_types"
        case slidingWindow = "sliding_window"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
        case tied = "tie_word_embeddings"
    }

    public func validateModelConfiguration() throws {
        guard hiddenLayers > 0, layerTypes.count == hiddenLayers,
            mlpOnlyLayers.allSatisfy(layerTypes.indices.contains)
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid Flint layer layout")
        }
        guard hiddenSize > 0, vocabularySize > 0, attentionHeads > 0, kvHeads > 0,
            attentionHeads.isMultiple(of: kvHeads), headDim > 0, headDim.isMultiple(of: 2),
            slidingWindow > 0, rmsNormEps > 0, theta > 0
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid Flint attention dimensions")
        }
        guard intermediateSize > 0, moeIntermediateSize > 0, sharedExpertIntermediateSize > 0,
            expertsPerToken > 0, expertsPerToken <= numExperts
        else {
            throw ModelFactoryError.invalidConfiguration("Invalid Flint expert configuration")
        }
    }
}
