// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/qwen4_exp
//
// The shared Qwen4, Qwen4-MoE, and Qwen3.8-Flash-Next configuration and text backbone
// live in MLXLMCommon (`Models/Qwen4Exp.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    package let configuration: Qwen4ExpTextConfiguration
    @ModuleInfo(key: "model") package var model: Qwen4ExpModelInner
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
        Qwen4ExpIndexerKeyCache.register()
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model.projectLogits(model(inputs, cache: cache), lmHead: lmHead)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.newCache(parameters: parameters)
    }

    public var excludedCheckpointNamespaces: [String] {
        Qwen4ExpCheckpoint.excludedTextNamespaces
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try Qwen4ExpCheckpoint.prepare(checkpoint, model: model, configuration: configuration)
    }
}

extension Qwen4ExpModel: HiddenStateLanguageModel {
    package func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    package func projectLogits(_ hiddenStates: MLXArray) -> MLXArray {
        model.projectLogits(hiddenStates, lmHead: lmHead)
    }
}

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen4ExpModel {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}
