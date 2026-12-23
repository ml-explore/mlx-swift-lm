// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The MTP head of a Qwen4 MoE checkpoint, drafting one token a round for a target that reads
/// images and video. Media turns run without speculation.
///
/// The head reads the target's hyper-connection streams. The target rewinds a rejected draft
/// with the recurrent checkpoint it keeps in the verify step.
public final class Qwen4MoEMTPDraftModel: Module, ResumableMTPDrafterModel {
    let configuration: Qwen4ExpTextConfiguration
    public let maximumBlockSize: Int? = 2
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    private let normsConverted: Bool

    @ModuleInfo(key: "mtp") var mtp: Qwen4ExpMTPPredictor

    /// - Parameters:
    ///   - configuration: the configuration of the target, which the head shares.
    ///   - normsConverted: whether the head stores its norms as `1 + w`.
    public init(_ configuration: Qwen4ExpConfiguration, normsConverted: Bool = false) {
        self.configuration = configuration.text
        self.normsConverted = normsConverted
        _mtp.wrappedValue = Qwen4ExpMTPPredictor(configuration.text)
        super.init()
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        guard let target = target as? any Qwen4ExpMTPTarget else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen4MoEMTPDraftModel", expected: "a Qwen4Exp target",
                actual: String(describing: type(of: target)))
        }
        try qwen4ExpValidateMTPTarget(target, configuration: configuration)
    }

    public func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: mtp.newCache())
    }

    public func prepareDrafterState(
        target: any LanguageModel, promptTokens: MLXArray, targetHidden: MLXArray,
        firstBonus: MLXArray, positionDeltas _: MLXArray?, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        mtp.prepare(
            target: target as! any Qwen4ExpMTPTarget, promptTokens: promptTokens,
            targetStreams: targetHidden, firstBonus: firstBonus, state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?, queryOffset: Int,
        blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target, lastToken: lastToken, lastHidden: lastHidden, sharedKV: sharedKV,
            positionDeltas: positionDeltas, queryOffset: queryOffset, blockSize: blockSize,
            state: &state, sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset _: Int, blockSize _: Int, state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        mtp.draft(
            target: target as! any Qwen4ExpMTPTarget, lastToken: lastToken,
            lastStreams: lastHidden, state: &state, sampler: sampler)
    }

    public func commitDrafterState(
        target: any LanguageModel, targetHidden: MLXArray, draftTokens: MLXArray,
        acceptedCount: Int, finalToken: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) {
        mtp.commit(
            target: target as! any Qwen4ExpMTPTarget, targetStreams: targetHidden,
            draftTokens: draftTokens, acceptedCount: acceptedCount, finalToken: finalToken,
            state: &state, sampler: sampler)
    }

    public func finalizeDrafterState(
        target _: any LanguageModel, targetBoundaryHidden _: MLXArray,
        targetProcessedTokenCount: Int, discardedTargetTokens: Int, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState
    ) -> Bool {
        finalizeShiftedMTPDrafterState(
            targetProcessedTokenCount: targetProcessedTokenCount,
            discardedTargetTokens: discardedTargetTokens, state: &state)
    }

    public func rewindDrafterState(by count: Int, state: inout MTPDrafterState) -> Bool {
        rewindShiftedMTPDrafterState(by: count, state: &state)
    }

    public func resumeDrafterState(
        target: any LanguageModel, suffixTokens: MLXArray, suffixTargetHidden: MLXArray,
        targetBoundaryHidden: MLXArray, firstBonus: MLXArray, positionDeltas _: MLXArray?,
        state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> Bool {
        mtp.resume(
            target: target as! any Qwen4ExpMTPTarget, suffixTokens: suffixTokens,
            suffixStreams: suffixTargetHidden, boundaryStreams: targetBoundaryHidden,
            firstBonus: firstBonus, state: &state, sampler: sampler)
    }

    public var excludedCheckpointNamespaces: [String] { qwen4ExpMTPExcludedNamespaces }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try Qwen4ExpMTPPredictor.prepareCheckpoint(
            checkpoint, normsConverted: normsConverted || qwen4ExpMTPNormsConverted(checkpoint),
            expertCount: configuration.numExperts)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }
}

extension Qwen4MoEMTPDraftModel: ModelConversionMetadataProvider {
    public var modelConversionMetadata: [String: String] { qwen4ExpMTPConversionMetadata }
}

extension Qwen4MoEMTPDraftModel: MTPDrafterArchitecture {
    public static var modelTypes: [String] { ["qwen4_exp", "qwen4_moe"] }

    public static var registry: MTPDrafterTypeRegistry.Kind { .visionLanguage }

    public convenience init(modelType: String, configuration: Data) throws {
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: configuration)
        // Drafters load through their own registry, which does not validate.
        try configuration.validateModelConfiguration()
        self.init(configuration)
    }
}
