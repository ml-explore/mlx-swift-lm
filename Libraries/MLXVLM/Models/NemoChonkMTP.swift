// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The prediction head of a Mistral 5 Nano checkpoint, drafting one token a round.
///
/// The head lives in the target's checkpoint under `language_model.mtp.*`. This drafter reads
/// only those tensors, and the target's input embeddings and output projection do the rest of
/// the work, so pass the same loaded model to the iterator as the target.
final class NemoChonkMTPDraftModel: Module, StatefulMTPDrafterModel {
    private let checkpoint: NemoChonkCheckpoint

    @ModuleInfo(key: "mtp") var head: NemoPredictionHead

    init(checkpoint: NemoChonkCheckpoint) throws {
        guard checkpoint.supportsMTP else {
            throw ModelFactoryError.invalidConfiguration(
                "The Mistral 5 Nano checkpoint has no compatible prediction head.")
        }
        self.checkpoint = checkpoint
        _head.wrappedValue = NemoPredictionHead(checkpoint.language)
        super.init()
    }

    var maximumBlockSize: Int? { 2 }
    var requiresSharedTargetKV: Bool { false }
    var requiresPromptPrefill: Bool { true }

    func validateCompatibility(with target: any LanguageModel) throws {
        guard let nano = target as? NemoChonkVLM,
            Self.sameConfiguration(nano.checkpoint.language, checkpoint.language)
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Mistral 5 Nano",
                expected: "a Mistral 5 Nano target of the same configuration",
                actual: String(describing: type(of: target)))
        }
    }

    private static func sameConfiguration(
        _ a: NemoChonkConfiguration, _ b: NemoChonkConfiguration
    ) -> Bool {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        guard let a = try? encoder.encode(a), let b = try? encoder.encode(b) else { return false }
        return a == b
    }

    private func language(of target: any LanguageModel) -> NemoChonkModel {
        (target as! NemoChonkVLM).language
    }

    func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        var state = MTPDrafterState(cache: head.newCache())
        if let prefill = parameters?.prefill {
            // The target owns the public progress callbacks.
            state.promptPrefill = .init(stepSize: prefill.stepSize, chunking: prefill.chunking)
        }
        return state
    }

    func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas: MLXArray?, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        // Pair each target output with its successor, including the first sampled token.
        let ids = normalizedMTPTokenBatch(promptTokens)
        let shifted = concatenated([ids[0..., 1...], normalizedMTPColumn(firstBonus)], axis: 1)
        // The iterator checks cancellation before storing the prepared state.
        guard
            let seed = try? language(of: target).prefillPrediction(
                head, tokens: shifted, hidden: targetHidden, cache: state.cache,
                prefill: state.promptPrefill, sampler: sampler)
        else { return }
        state.seedToken = seed
        state.nextPosition = shifted.dim(1)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        language(of: target).predict(
            head, tokens: normalizedMTPColumn(lastToken), hidden: lastHidden,
            cache: head.newCache(), sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray {
        if let seed = state.seedToken {
            state.seedToken = nil
            return seed
        }
        state.nextPosition += 1
        return language(of: target).predict(
            head, tokens: normalizedMTPColumn(lastToken), hidden: lastHidden,
            cache: state.cache, sampler: sampler)
    }

    func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        // The head advances only over committed tokens, so its cache never needs a rewind.
        let final = normalizedMTPColumn(finalToken)
        let tokens = acceptedCount == 0 ? final : concatenated([draftTokens, final], axis: 1)
        state.seedToken = language(of: target).predict(
            head, tokens: tokens, hidden: targetHidden[0..., 0 ... acceptedCount, 0...],
            cache: state.cache, sampler: sampler)
        state.nextPosition += tokens.dim(1)
    }

    var excludedCheckpointNamespaces: [String] {
        ["language_model.model", "language_model.lm_head", "vision_tower", "multi_modal_projector"]
    }

    func prepareCheckpoint(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpoint.prepareHead(source)
    }
}

extension NemoChonkMTPDraftModel: MTPDrafterArchitecture {
    static var modelTypes: [String] { ["mistral_large5"] }

    static var registry: MTPDrafterTypeRegistry.Kind { .visionLanguage }

    convenience init(modelType: String, configuration: Data) throws {
        try self.init(checkpoint: NemoChonkCheckpoint(data: configuration))
    }
}
