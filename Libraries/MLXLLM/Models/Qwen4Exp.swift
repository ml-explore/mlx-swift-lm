// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
//
// Qwen3.8-Flash-Next and Qwen4 MoE, text only. The configuration and backbone are in
// MLXLMCommon (`Models/Qwen4Exp.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public typealias Qwen4ExpConfiguration = MLXLMCommon.Qwen4ExpConfiguration

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider,
    InputOnlyEmbeddingsProviding
{
    public var inputOnlyEmbeddings: [Embedding] {
        model.ngramTables + (lmHead == nil ? [] : [model.embedTokens])
    }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    let configuration: Qwen4ExpTextConfiguration
    @ModuleInfo(key: "model") private var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    public init(_ args: Qwen4ExpConfiguration) {
        let text = args.text
        configuration = text
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _model.wrappedValue = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs, cache: cache))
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

    /// For an MTP drafter, every row's logits and the hyper-connection streams it reads.
    private func forward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?, lastTokenOnly: Bool
    ) -> LMOutput {
        guard state?[mtpEmitFlagKey] == true else {
            let hidden = model(input.tokens, cache: cache)
            let projection: Module = lmHead ?? model.embedTokens
            return .init(
                logits: logits(
                    lastTokenOnly
                        ? quantizedVocabularyProjectionInput(hidden, projection: projection)
                        : hidden))
        }
        let (hidden, streams) = model.forward(
            input.tokens, cache: cache, checkpointAfter: state?[mtpCacheCheckpointIndexKey])
        return LMOutput(logits: logits(hidden), state: qwen4ExpMTPState(state, streams: streams))
    }

    /// With an MTP drafter, the streams of every prompt row and the logits of the last.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard state?[mtpEmitFlagKey] == true else {
            return try prepareInChunks(input, cache: cache, state: state, prefill: prefill)
        }
        let tokens = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        guard !cache.isEmpty, tokens.dim(0) == 1, input.text.mask == nil else {
            // In one forward, so the drafter still reads the streams of every prompt row.
            var prefill = prefill
            prefill.chunking = .unchunked
            return try prepareInChunks(input, cache: cache, state: state, prefill: prefill)
        }
        let (hidden, streams) = try model.prefillStreams(tokens, cache: cache, prefill: prefill)
        return .logits(
            LMOutput(logits: logits(hidden), state: qwen4ExpMTPState(state, streams: streams)))
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context.
    ///
    /// - Throws: `KVCacheConfigurationError.incompatibleCapacity` for a bounded KV cache:
    ///   the QSA indexer needs every past key.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    public var excludedCheckpointNamespaces: [String] {
        ["mtp", "model.mtp", "language_model.mtp"]
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try model.prepareCheckpoint(checkpoint, vision: false)
    }
}

// MARK: - LoRA

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] {
        model.decoderLayers
    }
}

// MARK: - MTP

/// One verify step rewinds by its rejected draft: the recurrent caches keep a checkpoint.
extension Qwen4ExpModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 1 }
}

/// ``Qwen4ExpModel/prepare(_:cache:state:prefill:)`` collects the streams of every prompt chunk for an MTP drafter.
extension Qwen4ExpModel: MTPChunkedPromptPrefillModel {}

extension Qwen4ExpModel: Qwen4ExpMTPTarget {
    package var qwen4ExpModel: Qwen4ExpModelInner { model }
    package var qwen4ExpLMHead: Linear? { lmHead }
}

extension Qwen4ExpModel: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Qwen4ExpModelInner.components
    }
}

// MARK: - Chat conventions

// The checkpoint's template prompts Qwen3-Coder XML calls inside `<think>` turns.
// No hard-budget transition has been measured for this model.
extension Qwen4ExpModel {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}
