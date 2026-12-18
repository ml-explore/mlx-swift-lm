// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

/// Configuration for the Gemma 4 MTP speculative drafter.
///
/// Mirrors mlx-vlm's `Gemma4AssistantConfig`
/// (`mlx_vlm/speculative/drafters/gemma4_assistant/config.py` at SHA d49d428).
/// Decodes from a HF `config.json` shape.
public struct Gemma4AssistantConfiguration: Codable, Sendable {
    public let textConfiguration: Gemma4TextConfiguration
    public let backboneHiddenSize: Int
    public let modelType: String
    public let tieWordEmbeddings: Bool
    public let useOrderedEmbeddings: Bool
    public let numCentroids: Int
    public let centroidIntermediateTopK: Int
    public let blockSize: Int
    /// Per mlx-vlm config.py: unused by MTP (drafter consumes shared K/V, not
    /// per-layer hidden captures) but kept for API parity with DFlash.
    public let targetLayerIds: [Int]

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case backboneHiddenSize = "backbone_hidden_size"
        case modelType = "model_type"
        case tieWordEmbeddings = "tie_word_embeddings"
        case useOrderedEmbeddings = "use_ordered_embeddings"
        case numCentroids = "num_centroids"
        case centroidIntermediateTopK = "centroid_intermediate_top_k"
        case blockSize = "block_size"
        case targetLayerIds = "target_layer_ids"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textConfiguration = try c.decode(Gemma4TextConfiguration.self, forKey: .textConfiguration)
        backboneHiddenSize =
            try c.decodeIfPresent(Int.self, forKey: .backboneHiddenSize) ?? 1536
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4_assistant"
        tieWordEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        useOrderedEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: .useOrderedEmbeddings) ?? false
        numCentroids = try c.decodeIfPresent(Int.self, forKey: .numCentroids) ?? 2048
        centroidIntermediateTopK =
            try c.decodeIfPresent(Int.self, forKey: .centroidIntermediateTopK) ?? 32
        blockSize = try c.decodeIfPresent(Int.self, forKey: .blockSize) ?? 4
        targetLayerIds = try c.decodeIfPresent([Int].self, forKey: .targetLayerIds) ?? []
    }
}

// MARK: - MaskedEmbedder (use_ordered_embeddings)

/// Centroid-routed sparse LM head used when `use_ordered_embeddings=true`.
///
/// Mirrors mlx-vlm's
/// `mlx_vlm/speculative/drafters/gemma4_assistant/masked_embedder.py`.
///
/// The E-series drafters (`gemma-4-E2B/E4B-it-assistant-bf16`) ship
/// `use_ordered_embeddings=true` and route their logits through this head;
/// the 26B-A4B/31B drafters ship `false` and use the tied `lm_head` matmul
/// instead. The forward is pinned against an independent dense reference by
/// `testMaskedEmbedderSelectedLogitsMatchDense` (no checkpoint required) and
/// exercised end-to-end by the `TEST_E{2,4}B_PAIR`-gated integration tests.
public final class Gemma4AssistantMaskedEmbedder: Module {
    @ModuleInfo(key: "centroids") public var centroids: Linear
    @ParameterInfo(key: "token_ordering") public var tokenOrdering: MLXArray

    public let hiddenSize: Int
    public let vocabSize: Int
    public let numCentroids: Int
    public let topK: Int
    public let vocabSizePerCentroid: Int

    public init(config: Gemma4AssistantConfiguration) {
        let textCfg = config.textConfiguration
        self.hiddenSize = textCfg.hiddenSize
        self.vocabSize = textCfg.vocabularySize
        self.numCentroids = config.numCentroids
        self.topK = config.centroidIntermediateTopK
        self.vocabSizePerCentroid = max(1, vocabSize / max(numCentroids, 1))

        self._centroids.wrappedValue = Linear(hiddenSize, numCentroids, bias: false)
        self._tokenOrdering.wrappedValue = MLXArray.zeros([vocabSize], dtype: .int32)
        super.init()
    }

    /// Centroid-routed sparse logits. Port of mlx-vlm `MaskedEmbedder.__call__`
    /// + `_selected_logits` (`masked_embedder.py`): score the `numCentroids`
    /// clusters, expand the top-K, score only those tokens against the tied
    /// embedding, and scatter back to full vocab with unselected positions
    /// pushed below the selected minimum so they lose argmax/softmax.
    /// `tiedEmbedding` is the embedding *module*, not its `.weight`: a
    /// `QuantizedEmbedding`'s weight is packed and cannot reshape to `H`.
    public func callAsFunction(_ hiddenStates: MLXArray, tiedEmbedding: Embedding) -> MLXArray {
        let b = hiddenStates.dim(0)
        let l = hiddenStates.dim(1)
        let n = topK * vocabSizePerCentroid

        // Top-K clusters (unordered), mirroring argpartition(...)[..., -top_k:].
        let centroidLogits = centroids(hiddenStates)  // [B, L, numCentroids]
        let topkIdx = argPartition(centroidLogits, kth: -topK, axis: -1)[.ellipsis, (-topK)...]

        // Each cluster owns a contiguous block of canonical token IDs.
        let ordering = tokenOrdering.reshaped([numCentroids, vocabSizePerCentroid])
        let selected = ordering.take(topkIdx, axis: 0)
            .reshaped([b, l, n])  // [B, L, N] canonical token IDs

        let selectedLogits = score(
            hidden: hiddenStates, selected: selected, tiedEmbedding: tiedEmbedding)

        // Scatter to full vocab; mask_value kept on-device (no .item() sync).
        let maskValue = selectedLogits.min() - 1
        let out = broadcast(maskValue, to: [b, l, vocabSize]).asType(hiddenStates.dtype)
        return putAlong(out, selected, values: selectedLogits, axis: -1)
    }

    /// `[B, L, N]` logits of the selected token IDs per input row. Scores
    /// straight from stored embedding rows (packed rows stay quantized).
    /// Subclasses, such as rotated or file-backed tables, and unknown layouts
    /// fall back to the embedding's forward.
    private func score(
        hidden: MLXArray, selected: MLXArray, tiedEmbedding: Embedding
    ) -> MLXArray {
        let rows = hidden.dim(0) * hidden.dim(1)
        let n = selected.dim(-1)
        // gatherMN output [rows, N, 1, 1] holds one dot product per pair.
        let lhsIndices = broadcast(
            MLXArray(0 ..< rows).reshaped([rows, 1]), to: [rows, n])
        let rhsIndices = selected.reshaped([rows, n])
        let hiddenRows = hidden.reshaped([rows, 1, hiddenSize])  // [rows] matrices of [1, H]

        let logits: MLXArray
        if type(of: tiedEmbedding) == QuantizedEmbedding.self,
            let quantized = tiedEmbedding as? QuantizedEmbedding,
            let biases = quantized.biases,
            quantized.mode == .affine, quantized.globalScale == nil
        {
            // [vocab] matrices of [1, H] rows, packed along H.
            let packedRows = quantized.weight.reshaped([vocabSize, 1, quantized.weight.dim(-1)])
            logits = MLX.gatherQuantizedMM(
                hiddenRows, packedRows,
                scales: quantized.scales.reshaped([vocabSize, 1, -1]),
                biases: biases.reshaped([vocabSize, 1, -1]),
                lhsIndices: lhsIndices, rhsIndices: rhsIndices,
                transpose: true, groupSize: quantized.groupSize, bits: quantized.bits,
                mode: quantized.mode)
        } else if type(of: tiedEmbedding) == Embedding.self {
            // [vocab] matrices of [H, 1] columns, one per embedding row.
            let weightColumns = tiedEmbedding.weight.reshaped([vocabSize, hiddenSize, 1])
            logits = MLX.gatherMM(
                hiddenRows, weightColumns, lhsIndices: lhsIndices, rhsIndices: rhsIndices)
        } else {
            return scoreThroughEmbeddingForward(
                hidden: hidden, selected: selected, tiedEmbedding: tiedEmbedding)
        }
        return logits.squeezed(axes: [-2, -1]).reshaped(hidden.dim(0), hidden.dim(1), n)
    }

    /// Fallback: gather dequantized rows through the embedding's forward and
    /// dot them against the hidden rows.
    private func scoreThroughEmbeddingForward(
        hidden: MLXArray, selected: MLXArray, tiedEmbedding: Embedding
    ) -> MLXArray {
        let b = hidden.dim(0)
        let l = hidden.dim(1)
        let n = selected.dim(-1)
        let selectedEmb =
            tiedEmbedding(selected.reshaped([-1]))
            .reshaped([b, l, n, hiddenSize])  // [B, L, N, H]
        return matmul(
            hidden.expandedDimensions(axis: -2),  // [B, L, 1, H]
            selectedEmb.swappedAxes(-1, -2)  // [B, L, H, N]
        ).squeezed(axis: -2)  // [B, L, N]
    }
}

// MARK: - Inner draft module

/// The drafter's inner module — mirrors the Python `_DraftInner` so weight
/// keys (`model.embed_tokens.weight`, `model.layers.N.*`, `model.norm.weight`)
/// load without remapping.
///
/// Class is public so it can appear as a property type on
/// ``Gemma4AssistantDraftModel``; members are internal because they reference
/// internal-scoped Gemma 4 building blocks (`Gemma4TextDecoderLayer`,
/// `Gemma4RMSNormZeroShift`).
public final class Gemma4AssistantDraftInner: Module {
    public let config: Gemma4TextConfiguration

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Gemma4TextDecoderLayer]
    @ModuleInfo(key: "norm") var norm: Gemma4RMSNormZeroShift

    public init(_ textConfig: Gemma4TextConfiguration) {
        self.config = textConfig
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: textConfig.vocabularySize,
            dimensions: textConfig.hiddenSize)
        self._layers.wrappedValue = (0 ..< textConfig.hiddenLayers).map {
            Gemma4TextDecoderLayer(config: textConfig, layerIdx: $0, kvSharedOnly: true)
        }
        self._norm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: textConfig.hiddenSize, eps: textConfig.rmsNormEps)
        super.init()
    }
}

// MARK: - Drafter

/// The Gemma 4 MTP drafter — a 4-layer Q-only assistant that cross-attends to
/// the target model's last full-attention and last sliding-attention K/V to
/// propose K-1 tokens per round.
///
/// Mirrors mlx-vlm's `Gemma4AssistantDraftModel` at
/// `mlx_vlm/speculative/drafters/gemma4_assistant/gemma4_assistant.py`
/// (SHA d49d428). Conforms to `MTPDrafterModel`; consumed by
/// `MTPSpeculativeTokenIterator` (Phase B).
public final class Gemma4AssistantDraftModel: Module, MTPDrafterModel {
    public let config: Gemma4AssistantConfiguration

    @ModuleInfo(key: "model") public var model: Gemma4AssistantDraftInner
    @ModuleInfo(key: "pre_projection") public var preProjection: Linear
    @ModuleInfo(key: "post_projection") public var postProjection: Linear
    @ModuleInfo(key: "lm_head") public var lmHead: Linear?
    @ModuleInfo(key: "masked_embedding") public var maskedEmbedding: Gemma4AssistantMaskedEmbedder?

    public init(_ config: Gemma4AssistantConfiguration) {
        self.config = config
        let textCfg = config.textConfiguration
        self._model.wrappedValue = Gemma4AssistantDraftInner(textCfg)
        self._preProjection.wrappedValue = Linear(
            2 * config.backboneHiddenSize, textCfg.hiddenSize, bias: false)
        self._postProjection.wrappedValue = Linear(
            textCfg.hiddenSize, config.backboneHiddenSize, bias: false)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(
                textCfg.hiddenSize, textCfg.vocabularySize, bias: false)
        }
        if config.useOrderedEmbeddings {
            self._maskedEmbedding.wrappedValue = Gemma4AssistantMaskedEmbedder(config: config)
        }
        super.init()
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard let provider = target as? any Gemma4BackboneProviding else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Gemma4AssistantDraftModel",
                expected: "a Gemma 4 VLM target",
                actual: String(describing: type(of: target))
            )
        }

        func mismatch(_ property: String, expected: String, actual: String)
            -> MTPDrafterCompatibilityError
        {
            .incompatibleTarget(
                drafter: "Gemma4AssistantDraftModel",
                expected: "\(property) \(expected)",
                actual: "\(type(of: target)) with \(property) \(actual)")
        }

        let backbone = provider.textBackbone
        let targetConfig = backbone.config
        let draftConfig = config.textConfiguration
        guard targetConfig.hiddenSize == config.backboneHiddenSize else {
            throw mismatch(
                "hiddenSize", expected: "\(config.backboneHiddenSize)",
                actual: "\(targetConfig.hiddenSize)")
        }
        guard targetConfig.vocabularySize == draftConfig.vocabularySize else {
            throw mismatch(
                "vocabularySize", expected: "\(draftConfig.vocabularySize)",
                actual: "\(targetConfig.vocabularySize)")
        }

        let sourceCount = backbone.firstKVSharedLayerIdx
        guard sourceCount > 0, sourceCount <= backbone.layers.count else {
            throw mismatch(
                "KV-owning layer count", expected: "in 1...\(backbone.layers.count)",
                actual: "\(sourceCount)")
        }
        let sourceLayers = backbone.layers.prefix(sourceCount)
        var targetAttention: [String: Gemma4TextAttention] = [:]
        // The target emits drafter state only when both KV types are available.
        for layerType in ["full_attention", "sliding_attention"] {
            guard let source = sourceLayers.last(where: { $0.layerType == layerType }) else {
                throw mismatch(
                    "\(layerType) KV source", expected: "in the KV-owning layer prefix",
                    actual: "missing")
            }
            targetAttention[layerType] = source.selfAttention
        }

        for layer in model.layers {
            guard let source = targetAttention[layer.layerType] else {
                throw mismatch(
                    "drafter layer type", expected: "full_attention or sliding_attention",
                    actual: layer.layerType)
            }
            let attention = layer.selfAttention
            guard source.numHeads > 0, source.numKVHeads > 0,
                attention.numHeads > 0, attention.numKVHeads > 0
            else {
                throw mismatch(
                    "\(layer.layerType) head counts", expected: "positive query and KV counts",
                    actual: "target Q=\(source.numHeads), KV=\(source.numKVHeads); "
                        + "drafter Q=\(attention.numHeads), KV=\(attention.numKVHeads)")
            }
            guard source.headDim == attention.headDim else {
                throw mismatch(
                    "\(layer.layerType) headDim", expected: "\(attention.headDim)",
                    actual: "\(source.headDim)")
            }
            guard source.numKVHeads == attention.numKVHeads else {
                throw mismatch(
                    "\(layer.layerType) numKVHeads", expected: "\(attention.numKVHeads)",
                    actual: "\(source.numKVHeads)")
            }
            guard attention.numHeads % source.numKVHeads == 0 else {
                throw mismatch(
                    "\(layer.layerType) drafter query heads",
                    expected: "a multiple of \(source.numKVHeads)",
                    actual: "\(attention.numHeads)")
            }
        }

        guard draftConfig.slidingWindow > 0 else {
            throw mismatch(
                "drafter slidingWindow", expected: "greater than 0",
                actual: "\(draftConfig.slidingWindow)")
        }
        let targetWindow = targetConfig.slidingWindow > 0 ? targetConfig.slidingWindow : 4096
        guard targetWindow <= draftConfig.slidingWindow else {
            throw mismatch(
                "effective target slidingWindow", expected: "at most \(draftConfig.slidingWindow)",
                actual: "\(targetWindow)")
        }
    }

    public func draftBlock(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)],
        positionDeltas _: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        sampler: any LogitSampler
    ) -> MLXArray {
        precondition(blockSize >= 2, "blockSize must be >= 2 (K-1 drafted + 1 bonus)")

        // Derive target-bound constants inline per round. Mirrors mlx-vlm's
        // walk (gemma4_assistant.py:79-101): for Gemma 4 the input embedding
        // lives under `.language_model.model.embed_tokens`. The target is
        // any Gemma 4 - family VLM that exposes the shared text backbone via
        // `Gemma4BackboneProviding` (`Gemma4`: E-series, 26B-A4B, 31B;
        // `Gemma4Unified`: 12B). Stateless wrt target by construction (no
        // ivars retain anything derived from `target`).
        guard let provider = target as? Gemma4BackboneProviding else {
            fatalError(
                "Gemma4AssistantDraftModel.draftBlock: target is not a Gemma 4 VLM "
                    + "(got \(type(of: target)))")
        }
        let backbone = provider.textBackbone
        let inputEmbed = backbone.embedTokens
        let embedScale = backbone.embedScale

        // tok shape: [B, 1]
        var tok =
            lastToken.ndim == 1 ? lastToken.reshaped([lastToken.dim(0), 1]) : lastToken
        var hPrev = lastHidden
        var tokens: [MLXArray] = []
        tokens.reserveCapacity(blockSize - 1)

        for _ in 0 ..< (blockSize - 1) {
            let tokEmbed =
                inputEmbed(tok) * MLXArray(embedScale, dtype: hPrev.dtype)
            let inputsEmbeds = concatenated([tokEmbed, hPrev], axis: -1)
            let (newHidden, logits) = forwardHidden(
                inputsEmbeds: inputsEmbeds,
                sharedKV: sharedKV,
                queryOffset: queryOffset
            )
            hPrev = newHidden
            // logits: [B, L, vocab]; take last step → [B, vocab]
            let lastStepLogits = logits[0..., -1, 0...]
            let nextTok = sampler.sample(logits: lastStepLogits)
            tok = nextTok.ndim == 1 ? nextTok.reshaped([nextTok.dim(0), 1]) : nextTok
            tokens.append(tok)
        }
        return concatenated(tokens, axis: 1)
    }

    /// One drafter forward — pre-projection, layer loop with shared K/V,
    /// final norm, post-projection, and lm_head application.
    ///
    /// Exposed at `@_spi(Testing)` scope so fixture-parity tests (Rung 2/3)
    /// can compare per-call outputs to Python reference without going through
    /// the autoregressive `draftBlock` loop. Not part of the public API.
    @_spi(Testing) public func forwardHidden(
        inputsEmbeds: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)],
        queryOffset: Int
    ) -> (lastHidden: MLXArray, logits: MLXArray) {
        let textCfg = config.textConfiguration
        var h = preProjection(inputsEmbeds)
        let queryLen = h.dim(1)

        // Per-layer-type masks; KV tensor shape is [B, H, S, D] so axis -2 = seq.
        let fullKvLen = sharedKV["full_attention"].map { $0.0.dim(-2) } ?? 0
        let slidingKvLen = sharedKV["sliding_attention"].map { $0.0.dim(-2) } ?? 0
        // Production invariant: the target's sliding-attention KV cache is
        // capped at `slidingWindow` by `RotatingKVCache(maxSize:keep:)` (see
        // `Gemma4TextLanguageModel.newCache`), so `slidingKvLen` is always
        // bounded by `textCfg.slidingWindow`. That bound is what makes the
        // bidirectional sliding-window mask's early-exit branch
        // (`windowSize >= kvLen` → all-zeros mask) fire on every production
        // call. If this invariant ever changes — e.g. a different cache
        // policy that lets the sliding KV grow past `slidingWindow` — the
        // mask helper's `windowSize >= kvLen` branch would NOT fire, and the
        // helper's non-degenerate path produces an absolute-position mask
        // that does not match the distance-from-`queryOffset` mask the
        // drafter actually needs. Catching the violation here is much louder
        // than a silently wrong attention pattern downstream.
        precondition(
            slidingKvLen <= textCfg.slidingWindow,
            "sliding KV length \(slidingKvLen) exceeds slidingWindow \(textCfg.slidingWindow) — "
                + "the production invariant that lets the bidirectional sliding-window "
                + "mask early-exit to all-zeros has been violated"
        )
        let fullMask = createBidirectionalMask(
            queryLen: queryLen, kvLen: fullKvLen, dtype: h.dtype)
        let slidingMask = createBidirectionalSlidingWindowMask(
            queryLen: queryLen, kvLen: slidingKvLen,
            windowSize: textCfg.slidingWindow, dtype: h.dtype)

        for layer in model.layers {
            guard let kvPair = sharedKV[layer.layerType] else {
                fatalError("Gemma4 drafter: missing sharedKV for layer_type \(layer.layerType)")
            }
            let kvState = Gemma4SharedKVState.regular(
                keys: kvPair.0, values: kvPair.1)
            let layerMask: MLXFast.ScaledDotProductAttentionMaskMode =
                layer.layerType == "full_attention"
                ? .array(fullMask)
                : .array(slidingMask)
            let (out, _, _) = layer(
                h, mask: layerMask, cache: nil, perLayerInput: nil,
                sharedKV: kvState, offset: .scalar(queryOffset))
            h = out
        }

        h = model.norm(h)
        let lastHidden = postProjection(h)

        let logits: MLXArray
        if let maskedEmbedding {
            logits = maskedEmbedding(h, tiedEmbedding: model.embedTokens)
        } else if config.tieWordEmbeddings {
            logits = model.embedTokens.asLinear(h)
        } else {
            guard let lmHead else {
                fatalError("Gemma4 drafter: lm_head missing despite tieWordEmbeddings=false")
            }
            logits = lmHead(h)
        }
        return (lastHidden, logits)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: config.tieWordEmbeddings)
        if let tokenOrdering = sanitized["masked_embedding.token_ordering"] {
            sanitized["masked_embedding.token_ordering"] = tokenOrdering.asType(.int32)
        }
        return sanitized
    }
}

extension Gemma4AssistantDraftModel: MTPDrafterArchitecture {
    /// `gemma4_unified_assistant`, the drafter of the 12B `gemma4_unified` target,
    /// differs only in a `text_config` that `Gemma4TextConfiguration` decodes.
    public static let modelTypes = ["gemma4_assistant", "gemma4_unified_assistant"]

    public convenience init(modelType: String, configuration: Data) throws {
        self.init(try JSONDecoder().decode(Gemma4AssistantConfiguration.self, from: configuration))
    }
}
