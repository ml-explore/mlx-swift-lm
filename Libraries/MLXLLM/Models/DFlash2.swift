// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Configuration of a DFlash 2 draft checkpoint.
public struct DFlash2Configuration: Decodable, Sendable {
    public struct DFlashConfiguration: Decodable, Sendable {
        let maskTokenID: Int
        let targetLayerIDs: [Int]
        let convolutionKernelSize: Int
        let convolutionGroupSize: Int
        let selectorRank: Int
        let selectorTopK: Int
        let attentionMode: String

        enum CodingKeys: String, CodingKey {
            case maskTokenID = "mask_token_id"
            case targetLayerIDs = "target_layer_ids"
            case convolutionKernelSize = "conv_kernel_size"
            case convolutionGroupSize = "conv_group_size"
            case selectorRank = "selector_rank"
            case selectorTopK = "selector_top_k"
            case attentionMode = "attention_mode"
        }
    }

    let architectures: [String]
    let hiddenSize: Int
    let hiddenLayers: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDimensions: Int
    let intermediateSize: Int
    let hiddenActivation: String
    let rmsNormEps: Float
    let vocabularySize: Int
    let ropeTheta: Float
    let layerTypes: [String]
    /// The anchor and the masks after it, one draft per mask.
    let blockSize: Int
    /// The logical layers of the target that `target_layer_ids` index.
    let targetLayerCount: Int
    let dflash: DFlashConfiguration

    enum CodingKeys: String, CodingKey {
        case architectures
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDimensions = "head_dim"
        case intermediateSize = "intermediate_size"
        case hiddenActivation = "hidden_act"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case layerTypes = "layer_types"
        case blockSize = "block_size"
        case targetLayerCount = "num_target_layers"
        case dflash = "dflash_config"
    }
}

extension DFlash2Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        guard architectures.contains("DFlash2DraftModel") else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 requires architecture 'DFlash2DraftModel'.")
        }
        guard hiddenSize > 0, hiddenLayers > 0, headDimensions > 0, kvHeads > 0,
            attentionHeads.isMultiple(of: kvHeads), intermediateSize > 0, rmsNormEps > 0,
            ropeTheta > 0, blockSize > 1,
            dflash.convolutionGroupSize > 0, hiddenSize.isMultiple(of: dflash.convolutionGroupSize),
            (1 ... blockSize).contains(dflash.convolutionKernelSize),
            dflash.selectorRank > 0, (1 ... vocabularySize).contains(dflash.selectorTopK),
            (0 ..< vocabularySize).contains(dflash.maskTokenID)
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 dimensions, convolution, selector, and mask token must be consistent.")
        }
        guard hiddenActivation == "silu", dflash.attentionMode == "gqa",
            layerTypes.count == hiddenLayers, layerTypes.allSatisfy({ $0 == "full_attention" })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 supports SiLU drafts with full GQA attention in every layer.")
        }
        guard !dflash.targetLayerIDs.isEmpty,
            dflash.targetLayerIDs == dflash.targetLayerIDs.sorted(),
            Set(dflash.targetLayerIDs).count == dflash.targetLayerIDs.count,
            dflash.targetLayerIDs.allSatisfy({ (0 ..< targetLayerCount).contains($0) })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "DFlash 2 target layers must be sorted, unique, and within num_target_layers.")
        }
    }
}

/// A target that a DFlash 2 draft reads: its token embeddings, its vocabulary head, and the
/// features of its logical layers.
protocol DFlash2Target: HiddenStateLanguageModel {
    /// The logical layers that `target_layer_ids` index.
    var logicalLayerCount: Int { get }
    var hiddenSize: Int { get }
    var vocabularySize: Int { get }
    func embed(_ tokens: MLXArray) -> MLXArray
}

// MARK: - Draft layers

/// Grouped dynamic depthwise convolution over the positions of one draft block. One projection
/// of the sublayer input gives the kernels of both sides: the input and the output.
final class DFlash2Convolution: Module {
    private let taps: Int
    private let groupSize: Int

    /// `[side, tap, channel]`.
    @ParameterInfo(key: "base_kernel") var baseKernel: MLXArray
    @ModuleInfo(key: "kernel_projection") var kernelProjection: Linear

    init(_ configuration: DFlash2Configuration) {
        let d = configuration.hiddenSize
        self.taps = configuration.dflash.convolutionKernelSize
        self.groupSize = configuration.dflash.convolutionGroupSize
        _baseKernel.wrappedValue = MLXArray.zeros([2, taps, d])
        _kernelProjection.wrappedValue = Linear(d, 2 * taps * (d / groupSize), bias: false)
    }

    /// The convolved input and the output side's dynamic kernel.
    func prepare(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let kernels = kernelProjection(x).reshaped(x.dim(0), x.dim(1), 2, taps, -1)
        return (convolve(x, kernels[0..., 0..., 0], side: 0), kernels[0..., 0..., 1])
    }

    func finish(_ x: MLXArray, kernel: MLXArray) -> MLXArray {
        convolve(x, kernel, side: 1)
    }

    /// `y[t] = sum over k of (base[k] + delta[t, k]) * x[t - k]`, where a group of channels
    /// shares each delta and positions before the block are zero.
    private func convolve(_ x: MLXArray, _ delta: MLXArray, side: Int) -> MLXArray {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
        let groups = d / groupSize
        let blocks = x.reshaped(b, l, groups, groupSize)
        let coefficients =
            baseKernel[side].reshaped(1, 1, taps, groups, groupSize)
            + delta.expandedDimensions(axis: -1)
        var y = coefficients[0..., 0..., 0] * blocks
        for tap in 1 ..< taps {
            let shifted = padded(
                blocks[0..., ..<(l - tap)], widths: [0, [tap, 0], 0, 0])
            y = y + coefficients[0..., 0..., tap] * shifted
        }
        return y.reshaped(b, l, d)
    }
}

private final class DFlash2Attention: Module {
    private let configuration: DFlash2Configuration
    private let scale: Float

    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm

    private let rope: RoPE

    init(_ configuration: DFlash2Configuration) {
        self.configuration = configuration
        let d = configuration.hiddenSize
        let headDimensions = configuration.headDimensions
        self.scale = pow(Float(headDimensions), -0.5)
        _queryProjection.wrappedValue = Linear(
            d, configuration.attentionHeads * headDimensions, bias: false)
        _keyProjection.wrappedValue = Linear(d, configuration.kvHeads * headDimensions, bias: false)
        _valueProjection.wrappedValue = Linear(
            d, configuration.kvHeads * headDimensions, bias: false)
        _outputProjection.wrappedValue = Linear(
            configuration.attentionHeads * headDimensions, d, bias: false)
        _queryNorm.wrappedValue = RMSNorm(dimensions: headDimensions, eps: configuration.rmsNormEps)
        _keyNorm.wrappedValue = RMSNorm(dimensions: headDimensions, eps: configuration.rmsNormEps)
        self.rope = RoPE(
            dimensions: headDimensions, traditional: false, base: configuration.ropeTheta)
    }

    private func heads(_ x: MLXArray, _ count: Int) -> MLXArray {
        x.reshaped(x.dim(0), x.dim(1), count, -1)
    }

    /// Appends the K/V of the committed rows' projected target features.
    func appendContext(_ context: MLXArray, cache: KVCache) {
        let keys = rope(
            keyNorm(heads(keyProjection(context), configuration.kvHeads)).transposed(0, 2, 1, 3),
            offset: cache.offset)
        let values = heads(valueProjection(context), configuration.kvHeads).transposed(0, 2, 1, 3)
        _ = cache.update(keys: keys, values: values)
    }

    /// Every block position attends to the target context and to the whole block.
    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let offset = cache.offset
        let queries = rope(
            queryNorm(heads(queryProjection(x), configuration.attentionHeads))
                .transposed(0, 2, 1, 3),
            offset: offset)
        let keys = rope(
            keyNorm(heads(keyProjection(x), configuration.kvHeads)).transposed(0, 2, 1, 3),
            offset: offset)
        let values = heads(valueProjection(x), configuration.kvHeads).transposed(0, 2, 1, 3)
        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: .none)
        return outputProjection(output.transposed(0, 2, 1, 3).reshaped(x.dim(0), x.dim(1), -1))
    }
}

private final class DFlash2MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(_ configuration: DFlash2Configuration) {
        _gate.wrappedValue = Linear(
            configuration.hiddenSize, configuration.intermediateSize, bias: false)
        _up.wrappedValue = Linear(
            configuration.hiddenSize, configuration.intermediateSize, bias: false)
        _down.wrappedValue = Linear(
            configuration.intermediateSize, configuration.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

private final class DFlash2Layer: Module {
    @ModuleInfo(key: "self_attn") var attention: DFlash2Attention
    @ModuleInfo(key: "mlp") var mlp: DFlash2MLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "attention_conv") var attentionConvolution: DFlash2Convolution
    @ModuleInfo(key: "mlp_conv") var mlpConvolution: DFlash2Convolution

    init(_ configuration: DFlash2Configuration) {
        let d = configuration.hiddenSize
        _attention.wrappedValue = DFlash2Attention(configuration)
        _mlp.wrappedValue = DFlash2MLP(configuration)
        _inputNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _attentionConvolution.wrappedValue = DFlash2Convolution(configuration)
        _mlpConvolution.wrappedValue = DFlash2Convolution(configuration)
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let (attentionInput, attentionKernel) = attentionConvolution.prepare(inputNorm(x))
        let h =
            x
            + attentionConvolution.finish(
                attention(attentionInput, cache: cache), kernel: attentionKernel)
        let (mlpInput, mlpKernel) = mlpConvolution.prepare(postAttentionNorm(h))
        return h + mlpConvolution.finish(mlp(mlpInput), kernel: mlpKernel)
    }
}

/// Scores each pair of candidates at adjacent draft slots with a low-rank transition.
final class DFlash2CandidateSelector: Module {
    @ParameterInfo(key: "predecessor_codebook") var predecessorCodebook: MLXArray
    @ParameterInfo(key: "successor_codebook") var successorCodebook: MLXArray
    @ModuleInfo(key: "hidden_projection") var hiddenProjection: Linear

    init(_ configuration: DFlash2Configuration) {
        let rank = configuration.dflash.selectorRank
        _predecessorCodebook.wrappedValue = MLXArray.zeros([configuration.vocabularySize, rank])
        _successorCodebook.wrappedValue = MLXArray.zeros([configuration.vocabularySize, rank])
        _hiddenProjection.wrappedValue = Linear(configuration.hiddenSize, rank, bias: false)
    }

    /// `[B, slots, K, K]` scores: `unary[e, c] + <A[pred] * project(h[e]), B[candidate[e, c]]>`,
    /// where `pred` is candidate `p` of slot `e - 1`, or the anchor at slot 0.
    func lattice(
        candidates: MLXArray, unary: MLXArray, hidden: MLXArray, anchor: MLXArray
    ) -> MLXArray {
        let (b, slots, k) = (candidates.dim(0), candidates.dim(1), candidates.dim(2))
        let predecessorIDs = concatenated(
            [
                broadcast(anchor.reshaped(b, 1, 1).asType(candidates.dtype), to: [b, 1, k]),
                candidates[0..., ..<(slots - 1)],
            ], axis: 1)
        let context =
            predecessorCodebook[predecessorIDs].asType(.float32)
            * hiddenProjection(hidden).asType(.float32).expandedDimensions(axis: 2)
        let successors = successorCodebook[candidates].asType(.float32)
        return unary.expandedDimensions(axis: 2) + matmul(context, successors.swappedAxes(-1, -2))
    }
}

// MARK: - Draft model

/// DFlash 2 block-diffusion draft: an anchor and `block_size - 1` masks run once through dense
/// layers that attend to K/V projected from target features. Grouped convolutions exchange
/// information between nearby block positions, and a candidate selector walks one coherent path
/// through the top candidates of each slot. The token embeddings and the vocabulary head are the
/// target's.
public final class DFlash2DraftModel: Module, ResumableMTPDrafterModel {
    public let configuration: DFlash2Configuration
    public var maximumBlockSize: Int? { configuration.blockSize }
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    public let requiresGreedySampling = false
    public var targetLayerIds: [Int]? { configuration.dflash.targetLayerIDs }

    @ModuleInfo fileprivate var layers: [DFlash2Layer]
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo(key: "fc") var targetProjection: Linear
    @ModuleInfo(key: "hidden_norm") var targetNorm: RMSNorm
    @ModuleInfo(key: "candidate_selector") var selector: DFlash2CandidateSelector

    public init(_ configuration: DFlash2Configuration) {
        self.configuration = configuration
        let d = configuration.hiddenSize
        _layers.wrappedValue = (0 ..< configuration.hiddenLayers).map { _ in
            DFlash2Layer(configuration)
        }
        _norm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _targetProjection.wrappedValue = Linear(
            d * configuration.dflash.targetLayerIDs.count, d, bias: false)
        _targetNorm.wrappedValue = RMSNorm(dimensions: d, eps: configuration.rmsNormEps)
        _selector.wrappedValue = DFlash2CandidateSelector(configuration)
        super.init()
    }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: layers.map { _ in KVCacheSimple() })
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens _: MLXArray, targetHidden: MLXArray,
        firstBonus _: MLXArray, positionDeltas _: MLXArray?, state: inout MTPDrafterState,
        sampler _: any LogitSampler
    ) {
        precondition(isCompatible(with: target), "DFlash 2 draft and target differ")
        appendContext(targetHidden, state: &state)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: [:],
            positionDeltas: nil, queryOffset: 0, blockSize: blockSize, state: &state,
            sampler: sampler)
    }

    /// Always runs the whole trained block and keeps the first `blockSize - 1` drafts: the block
    /// positions attend to each other, so a shorter block would change every draft.
    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden _: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize: Int, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        let target = dflashTarget(target)
        let drafts = blockSize - 1
        let block = configuration.blockSize
        precondition((1 ..< block).contains(drafts), "DFlash 2 drafts 1 to \(block - 1) tokens")

        let anchor = normalizedMTPColumn(lastToken).asType(.int32)
        let masks = MLXArray.full(
            [anchor.dim(0), block - 1], values: MLXArray(Int32(configuration.dflash.maskTokenID)))
        var x = target.embed(concatenated([anchor, masks], axis: 1))
        for (layer, cache) in zip(layers, state.cache) {
            x = layer(x, cache: cache)
        }
        // The block is transient: only the target features stay in the cache.
        for cache in state.cache { cache.trim(block) }

        let hidden = norm(x)[0..., 1 ... drafts]
        let logits = target.projectLogits(hidden).asType(.float32)
        let candidates = Self.topIndices(logits, count: configuration.dflash.selectorTopK)
        let scores = selector.lattice(
            candidates: candidates, unary: takeAlong(logits, candidates, axis: -1),
            hidden: hidden, anchor: anchor)
        return Self.walk(
            candidates: candidates, scores: scores, vocabularySize: target.vocabularySize,
            sampler: sampler)
    }

    /// Walks one path through the lattice: each slot draws among its candidates, scored after
    /// the previous draw. `candidates` is `[B, slots, K]` and `scores` `[B, slots, K, K]`.
    static func walk(
        candidates: MLXArray, scores: MLXArray, vocabularySize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        let (rows, slots, k) = (candidates.dim(0), candidates.dim(1), candidates.dim(2))
        let empty = MLXArray.full([rows, vocabularySize], values: MLXArray(-Float.infinity))
        var previous = MLXArray.zeros([rows, 1, 1, 1], dtype: .int32)
        var proposals = [MLXArray]()
        for slot in 0 ..< slots {
            let slotScores = takeAlong(
                scores[0..., slot ..< (slot + 1)], broadcast(previous, to: [rows, 1, 1, k]),
                axis: 2
            ).reshaped(rows, k)
            let slotCandidates = candidates[0..., slot]
            let token = normalizedMTPColumn(
                sampler.sample(
                    logits: putAlong(empty, slotCandidates, values: slotScores, axis: -1))
            ).asType(.int32)
            proposals.append(token)
            previous = argMax(slotCandidates .== token, axis: -1).asType(.int32)
                .reshaped(rows, 1, 1, 1)
        }
        return concatenated(proposals, axis: 1)
    }

    public func commitDrafterState(
        target _: any LanguageModel, targetHidden: MLXArray, draftTokens _: MLXArray,
        acceptedCount: Int, finalToken _: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) {
        let committed = acceptedCount + 1
        precondition(
            targetHidden.dim(1) >= committed, "the target did not emit every committed feature")
        appendContext(targetHidden[0..., ..<committed], state: &state)
    }

    /// Drops the context of target rows discarded at the end of the generation. Each context row
    /// pairs with its own target row, so no boundary row is held back.
    public func finalizeDrafterState(
        target _: any LanguageModel, targetBoundaryHidden _: MLXArray,
        targetProcessedTokenCount: Int, discardedTargetTokens: Int, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState
    ) -> Bool {
        guard state.nextPosition == targetProcessedTokenCount + discardedTargetTokens,
            discardedTargetTokens == 0
                || trimPromptCache(state.cache, numTokens: discardedTargetTokens)
                    == discardedTargetTokens
        else { return false }
        state.nextPosition = targetProcessedTokenCount
        return state.cache.allSatisfy { $0.offset == state.nextPosition }
    }

    public func resumeDrafterState(
        target: any LanguageModel, suffixTokens: MLXArray, suffixTargetHidden: MLXArray,
        targetBoundaryHidden _: MLXArray, firstBonus _: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler _: any LogitSampler
    ) -> Bool {
        let suffixLength = normalizedMTPTokenBatch(suffixTokens).dim(-1)
        guard isCompatible(with: target), suffixLength > 0,
            suffixTargetHidden.dim(1) >= suffixLength,
            state.cache.allSatisfy({ $0.offset == state.nextPosition })
        else { return false }
        appendContext(suffixTargetHidden[0..., ..<suffixLength], state: &state)
        return true
    }

    /// Each layer's K/V of the committed rows' features `[B, L, layers * D]`.
    private func appendContext(_ features: MLXArray, state: inout MTPDrafterState) {
        let context = targetNorm(targetProjection(features))
        for (layer, cache) in zip(layers, state.cache) {
            layer.attention.appendContext(context, cache: cache)
        }
        state.nextPosition += features.dim(1)
    }

    private func dflashTarget(_ target: any LanguageModel) -> any DFlash2Target {
        guard let target = target as? any DFlash2Target, isCompatible(with: target) else {
            preconditionFailure("DFlash 2 needs the target it was trained for")
        }
        return target
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard isCompatible(with: target) else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "DFlash2DraftModel",
                expected: "a target with \(configuration.targetLayerCount) logical layers, "
                    + "hidden size \(configuration.hiddenSize), and "
                    + "\(configuration.vocabularySize) tokens",
                actual: String(describing: type(of: target)))
        }
    }

    public func isCompatible(with target: any LanguageModel) -> Bool {
        guard let target = target as? any DFlash2Target else { return false }
        return target.logicalLayerCount == configuration.targetLayerCount
            && target.hiddenSize == configuration.hiddenSize
            && target.vocabularySize == configuration.vocabularySize
    }

    /// Quantizes the dense layers and the target projection to 4 bits. Only drafting reads them
    /// and the target verifies every draft, so this changes acceptance, never the output.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        let quantization = Self.draftQuantization
        var perLayer = checkpoint.perLayerQuantization?.perLayerQuantization ?? [:]
        let paths = checkpoint.weights.compactMap { key, value -> String? in
            guard key.hasSuffix(".weight"), value.ndim == 2,
                key.hasPrefix("layers.") || key == "fc.weight",
                value.dim(1).isMultiple(of: quantization.groupSize)
            else { return nil }
            let path = String(key.dropLast(".weight".count))
            return checkpoint.weights["\(path).scales"] == nil ? path : nil
        }
        for path in paths {
            let (weight, scales, biases) = MLX.quantized(
                checkpoint.weights["\(path).weight"]!, groupSize: quantization.groupSize,
                bits: quantization.bits)
            checkpoint.weights["\(path).weight"] = weight
            checkpoint.weights["\(path).scales"] = scales
            checkpoint.weights["\(path).biases"] = biases
            perLayer[path] = .quantize(quantization)
        }
        checkpoint.perLayerQuantization = .init(
            quantization: checkpoint.perLayerQuantization?.quantization,
            perLayerQuantization: perLayer)
        return checkpoint
    }

    /// The indices of the `count` largest values of the last axis, unordered. The largest values
    /// lie in the `count` blocks of 128 with the largest maxima, so only those are partitioned.
    /// This is 5x faster than a partition of the whole vocabulary.
    static func topIndices(_ x: MLXArray, count: Int) -> MLXArray {
        let width = 128
        let length = x.dim(-1)
        let padding = (width - length % width) % width
        guard length / width > count else {
            return argPartition(-x, kth: count - 1, axis: -1)[.ellipsis, ..<count]
        }
        let blocks = padded(
            x, widths: Array(repeating: 0, count: x.ndim - 1) + [[0, padding]],
            value: MLXArray(-Float.infinity, dtype: x.dtype)
        ).reshaped(Array(x.shape.dropLast()) + [-1, width])
        let top = argPartition(-blocks.max(axis: -1), kth: count - 1, axis: -1)[.ellipsis, ..<count]
        let values = takeAlong(blocks, top.expandedDimensions(axis: -1), axis: -2)
            .reshaped(Array(x.shape.dropLast()) + [count * width])
        let inner = argPartition(-values, kth: count - 1, axis: -1)[.ellipsis, ..<count]
        return takeAlong(top, inner / width, axis: -1) * width + inner % width
    }

    /// Measured on Nanbeige 4.3 3B: 4 bits keep the acceptance of the bfloat16 draft, and
    /// draft in 6.7 ms where 8 bits take 9.0 ms.
    static let draftQuantization = BaseConfiguration.Quantization(groupSize: 64, bits: 4)
}

extension DFlash2DraftModel: MTPDrafterArchitecture {
    /// DFlash 2 checkpoints declare the `model_type` of Qwen3 language models.
    public static let modelTypes = ["qwen3"]
    public static let architecture: String? = "DFlash2DraftModel"

    public convenience init(modelType: String, configuration: Data) throws {
        let configuration = try JSONDecoder.json5().decode(
            DFlash2Configuration.self, from: configuration)
        try configuration.validateModelConfiguration()
        self.init(configuration)
    }
}
