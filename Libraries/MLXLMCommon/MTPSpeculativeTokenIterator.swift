// Copyright © 2026 Apple Inc.

import Foundation
import MLX

enum MTPInitializationError: Error, LocalizedError {
    // Only emitted by the initial staging probe, before target prefill.
    case unsupportedSpeculativeCache

    var errorDescription: String? {
        switch self {
        case .unsupportedSpeculativeCache:
            "MTP speculative decoding requires a stageable main KV cache."
        }
    }
}

func batchedGreedyMTPVerification(
    logits: MLXArray, draftTokens: MLXArray
) -> (tokens: [Int], accepted: Int, finalToken: MLXArray) {
    let targetTokens = argMax(logits, axis: -1)
    // Materialize drafts and target samples together with one GPU readback.
    let tokens = concatenated([draftTokens.asType(targetTokens.dtype), targetTokens])
        .asArray(Int.self)
    let numDraft = draftTokens.size
    var accepted = 0
    while accepted < numDraft, tokens[accepted] == tokens[numDraft + accepted] {
        accepted += 1
    }
    return (
        Array(tokens[numDraft ..< (numDraft + accepted + 1)]), accepted,
        targetTokens[accepted].reshaped([1])
    )
}

// Row i matters only if all earlier drafts matched. In that case the draft prefix
// gives the processor exactly the history it would have seen decoding one row at a time.
private func processDrafts(
    _ logits: MLXArray, drafts: MLXArray, processor: any LogitProcessor
) -> MLXArray {
    var trial = processor.copy()
    var rows = [MLXArray]()
    for i in 0 ..< drafts.size {
        rows.append(trial.process(logits: logits[i ..< (i + 1)]))
        trial.didSample(token: drafts[i ..< (i + 1)])
    }
    rows.append(trial.process(logits: logits[drafts.size...]))
    return concatenated(rows)
}

/// Generator of tokens using MTP (Multi-Token Prediction) speculative
/// decoding.
///
/// Parallels ``SpeculativeTokenIterator`` but for Gemma 4 - style drafters
/// that share K/V with the target model and produce K - 1 candidate tokens
/// per round in a single ``MTPDrafterModel/draftBlock(target:lastToken:lastHidden:sharedKV:positionDeltas:queryOffset:blockSize:sampler:)`` call (rather
/// than K sequential single-token calls). Every per-round input —
/// `lastToken`, `lastHidden`, `sharedKV`, `positionIds` — is threaded as a
/// method argument, with the target's last hidden state and per-`layer_type`
/// shared K/V extracted from the ``LMOutput/State`` emitted by the target on
/// the previous main-model call.
/// If the drafter needs its own KV cache (Qwen MTP or DSpark), that cache is owned by
/// this iterator, prefilled over the shifted prompt, and reconciled against
/// accepted target tokens after every verify pass; it is never stored on the
/// shared drafter model.
///
/// The iterator pre-populates each main-model call's incoming `state` with
/// ``mtpEmitFlagKey`` set to `true`, opting the target into populating
/// ``mtpLastHiddenStatesKey`` and ``mtpSharedKVStatesKey`` on its returned
/// ``LMOutput/state``. If the target ever returns nil or partial state
/// (for example when a shared-KV drafter can no longer read regular K/V), the
/// iterator transparently switches into a
/// single-token "passthrough" mode for the remainder of generation —
/// a mid-generation capability loss never crashes or corrupts the stream.
///
/// At a nonzero temperature the drafter draws from the target sampler's distribution, and the
/// verifier keeps each draft with the probability-ratio rule, so the emitted tokens follow the
/// target's sampling distribution exactly.
///
/// Port of `_speculative_walk` from mlx-vlm/generate.py at SHA `d49d428`,
/// with no-mutation-during-eval idioms (state is threaded through method
/// args; drafter holds no target-derived state — the target and optional
/// per-stream drafter cache are passed as parameters to `draftBlock(...)` so
/// drafter instances are safe to share across iterators).
public struct MTPSpeculativeTokenIterator: TokenIteratorProtocol {

    var y: LMInput.Text

    let mainModel: any LanguageModel
    let drafter: any MTPDrafterModel

    var mainState: LMOutput.State?
    let mainCacheStorage: KVCacheStorage
    var mainCache: [KVCache] { mainCacheStorage.cache }
    var kvCachePlan: KVCachePlan { mainCacheStorage.plan }
    var drafterState: MTPDrafterState?
    private var continuationToResume: MTPDrafterContinuation?
    private var finalizedContinuation: MTPDrafterContinuation?

    /// The caches recorded where the prefill paused, each with the target's hidden state of the
    /// last token it holds, so a resumable drafter can return there with it.
    package private(set) var prefillCheckpoints: [PrefillCheckpoint] = []

    /// Hidden state of the final token currently represented by the target
    /// cache. This is the architecture-neutral seam a resumable drafter uses
    /// to bridge a later prompt suffix.
    private var targetBoundaryHidden: MLXArray?
    private var lastVerifyHidden: MLXArray?
    private var lastVerifyStart = 0
    private var lastVerifyAccepted = 0

    var processor: LogitProcessor?
    let sampler: LogitSampler
    let logProbabilityTopK: Int?
    let logProbabilitySource: LogProbabilitySource

    /// Whether reported log probabilities read the logits before the processor.
    private var reportsModelLogits: Bool {
        logProbabilityTopK != nil && logProbabilitySource == .model
    }

    /// Log probabilities for the token returned by the most recent ``next()`` call.
    public private(set) var lastLogProbabilities: DeferredTokenLogProbabilities?

    /// Sampler handed to ``MTPDrafterModel/draftBlock``: the base sampler,
    /// wrapped to mask suppressed token IDs when the target has any.
    /// `draftBlock` receives no ``LogitProcessor``, and an unsuppressed
    /// draft of a suppressed token would always be rejected by the
    /// verifier, wasting draft slots.
    let draftSampler: LogitSampler

    /// The draft sampler when the target samples at a nonzero temperature: drafts are then kept
    /// with the probability-ratio rule, and the emitted tokens follow the target's distribution.
    private let proposalSampler: DraftProposalSampler?

    /// The sampler the drafter's own state updates draw with.
    private var drafterSampler: any LogitSampler { proposalSampler ?? sampler }

    public var tokenCount: Int { telemetry.emittedTokenCount }
    public let maxTokens: Int?
    /// Total tokens proposed per round (`blockSize - 1` drafted, plus the
    /// bonus token from the previous verify). Mirrors mlx-vlm's
    /// `draft_block_size` parameter. With adaptive sizing, the largest block.
    public let blockSize: Int

    /// Chooses the block of each round up to `blockSize` when sizing is adaptive.
    private var blockSizer: MTPBlockSizer?

    private var pendingTokens = [Int]()
    /// The verifier's log probabilities for `pendingTokens`, when requested.
    private var pendingLogProbabilities = [DeferredTokenLogProbabilities]()
    private var pendingIndex = 0
    /// Number of pending tokens already represented by `mainCache`. The last
    /// verifier sample is not committed until a later forward pass.
    private var committedPendingTokenCount = 0

    /// Set to `true` when the iterator detects that the target can no
    /// longer emit drafter state (typically due to KV cache quantization
    /// converting `Gemma4SharedKVState.regular` to `.quantized`). Once set,
    /// `next()` runs single-token generation against the main model only —
    /// no further `speculateRound` calls. Sticky: never reverts to `false`.
    private var passthrough = false
    private var passthroughLoggedOnce = false

    /// Verify-position index in the prior round's emitted hidden that
    /// produced the newly-accepted bonus's logit prediction. Set at the end
    /// of each `speculateRound()`. `nil` on the first round means slice the
    /// last position (round 1's `lastHidden` has shape `[B, 1, hidden]`, so
    /// last-position == only-position == the correct slot). Round 2+ slices
    /// at this index, mirroring mlx-lm's `verify.hidden[:, accepted : accepted + 1, :]`.
    /// Mismatch (e.g. unconditional last-position) is silent: drafter still
    /// produces tokens, but they're conditioned on the wrong slot → less
    /// coherent drafts → lower acceptance, especially at higher blockSize.
    private var lastRoundAccepted: Int? = nil

    public var promptPrefillTime: TimeInterval = 0.0
    private var telemetry = SpeculativeDecodingTelemetry()
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 ? telemetry : nil
    }

    public var evictedTokenCount: Int {
        KVCacheTree.leaves(in: mainCache).map(\.cache.evictedTokenCount).max() ?? 0
    }

    public var reasoningTokenCount: Int? {
        (processor as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
    }

    public mutating func recordEmittedToken(_ token: Int) {
        processor?.didEmit(token: token)
    }

    /// Target-owned continuation state with transient MTP exchange values
    /// removed. Model-owned anchors such as VLM M-RoPE deltas remain intact.
    public var state: LMOutput.State? {
        persistentTargetState(from: mainState)
    }

    public mutating func discardGeneratedToken() {
        telemetry.discardGeneratedToken()
    }

    // Optional instrumentation used by acceptance-rate floor tests.
    // Public read-only so test cases can compute `acceptedCount /
    // proposedCount` after the stream drains.
    public private(set) var acceptedCount: Int = 0
    public private(set) var proposedCount: Int = 0

    // Reason recorded the first time sticky-passthrough engaged, or nil if
    // the iterator stayed speculative for the full stream. Surfaced through
    // ``MTPStatsCollecting`` so `generateLoopTask` can include it on the
    // emitted `.info` event.
    public private(set) var passthroughReason: String?

    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [KVCache]? = nil,
        parameters: GenerateParameters,
        blockSize: Int,
        blockSizing: MTPBlockSizing = .fixed,
        components: GenerationComponents = .init()
    ) throws {
        try drafter.validateCompatibility(with: mainModel)

        let kvCachePlan = try parameters.kvCachePlan()
        try self.init(
            input: input,
            mainModel: mainModel,
            drafter: drafter,
            mainCacheStorage: KVCacheStorage(
                mainCache ?? (try mainModel.newCache(parameters: parameters)), plan: kvCachePlan),
            parameters: parameters,
            blockSize: blockSize,
            blockSizing: blockSizing,
            components: components)
    }

    package init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCacheStorage: KVCacheStorage,
        mainState: LMOutput.State? = nil,
        mtpContinuation: MTPDrafterContinuation? = nil,
        parameters: GenerateParameters,
        blockSize: Int,
        blockSizing: MTPBlockSizing = .fixed,
        components: GenerationComponents = .init(),
        checkpointsAt checkpointPositions: [Int] = []
    ) throws {
        try drafter.validateCompatibility(with: mainModel)

        guard !mainModel.capabilities.contains(.blockDiffusion) else {
            throw GenerateError.unsupportedSpeculativeDecoding(
                String(describing: type(of: mainModel)))
        }
        if (mainModel as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "Speculative decoding is not supported on a pipeline-parallel model.")
        }

        guard blockSize >= 2 else {
            throw KVCacheError(
                message:
                    "MTPSpeculativeTokenIterator requires blockSize >= 2 (1 bonus + K-1 drafted)"
            )
        }
        let kvCachePlan = mainCacheStorage.plan
        let mainCacheStorage = try kvCachePlan.validated(mainCacheStorage)
        let mainCache = mainCacheStorage.cache
        self.y = input.text
        self.mainModel = mainModel
        self.drafter = drafter

        self.mainCacheStorage = mainCacheStorage
        self.mainState = mainState
        self.continuationToResume = mtpContinuation
        self.drafterState =
            mtpContinuation?.state
            ?? (drafter as? any StatefulMTPDrafterModel)?
            .makeState(parameters: parameters)

        self.sampler = parameters.sampler()
        self.logProbabilityTopK = parameters.logProbabilities.map { Swift.max($0, 0) }
        self.logProbabilitySource = parameters.logProbabilitySource
        try components.validate(parameters: parameters)
        self.processor = components.logitProcessor(parameters: parameters, model: mainModel)
        // Draft proposals bypass the iterator's processor chain, so suppressed
        // ids have to be masked at the drafter's own sampler: a proposal the
        // verifier will always reject is a wasted speculation slot.
        let suppressor = makeSuppressTokensProcessor(model: mainModel)
        if let distribution = self.sampler as? any LogitDistributionSampler {
            // Separate from the sampler's stream, which draws the first token from the same seed.
            let proposalSampler = DraftProposalSampler(
                distribution: distribution, suppressor: suppressor,
                randomState: parameters.seed.map { MLXRandom.RandomState(seed: $0 &+ 1) }
                    ?? MLXRandom.RandomState())
            self.proposalSampler = proposalSampler
            self.draftSampler = proposalSampler
        } else if let suppressor {
            self.proposalSampler = nil
            self.draftSampler = SuppressTokensSampler(base: self.sampler, suppressor: suppressor)
        } else {
            self.proposalSampler = nil
            self.draftSampler = self.sampler
        }

        self.maxTokens = parameters.maxTokens
        // A round presents `blockSize` positions at once, and a sliding layer can only show a
        // query the `maxSize` entries before it. Past that the extra drafts still decode
        // correctly -- masks are position-relative and the staged view is clamped -- but the
        // deepest ones attend over less context than the verifier gave them, so acceptance
        // stops meaning what the stats say it means. Clamp rather than trap: the block size is
        // a tuning knob, not a correctness input.
        let drafterBlockSize = Swift.min(blockSize, drafter.maximumBlockSize ?? blockSize)
        let effectiveBlockSize = Swift.min(
            drafterBlockSize, Self.maximumBlockSize(for: mainCache))
        self.blockSize = effectiveBlockSize
        if blockSizing == .adaptive {
            self.blockSizer = MTPBlockSizer(maximumBlockSize: effectiveBlockSize)
        }

        // Probe by opening a round at the width rounds will actually use and discarding it,
        // rather than duplicating the leaf classification as a predicate that could drift from
        // it. Hybrid targets with bounded recurrent rollback are the typed
        // exception and perform the round in place.
        let nativeRewindDepth =
            (mainModel as? any SpeculativeCacheRewindModel)?
            .maximumNativeTargetCacheRewind ?? 0
        let usesNativeHybridRewind =
            nativeRewindDepth >= effectiveBlockSize - 1
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy {
                $0 is MambaCache || $0.isTrimmable(after: effectiveBlockSize)
            }
        if !usesNativeHybridRewind {
            guard
                let probe = self.mainCacheStorage.beginRound(
                    maximumPositions: effectiveBlockSize)
            else {
                throw MTPInitializationError.unsupportedSpeculativeCache
            }
            self.mainCacheStorage.rollback(probe)
        }

        let prefillStart = Date.timeIntervalSinceReferenceDate
        var mtpPrefill = parameters.prefill
        let preservesChunking =
            (mainModel as? any MTPChunkedPromptPrefillModel)?.supportsChunkedPromptPrefill ?? false
        if (drafter.requiresPromptPrefill || continuationToResume != nil) && !preservesChunking {
            // The target must expose one hidden row per prompt token so a
            // private MTP cache can be filled or resumed over the suffix.
            // Until model-specific chunk aggregation is available, use the
            // reference single-forward computation for this architecture.
            mtpPrefill.stepSize = Int.max
            mtpPrefill.chunking = .unchunked
        }
        try prepare(input: input, prefill: mtpPrefill, checkpointsAt: checkpointPositions)
        self.promptPrefillTime = Date.timeIntervalSinceReferenceDate - prefillStart

        if drafter.requiresGreedySampling, parameters.temperature != 0 {
            switchToPassthrough(
                reason:
                    "the selected block drafter requires temperature == 0; generating without speculation"
            )
        }
    }

    static let missingSharedKVSourcesReason =
        "main model did not report which cache entries its shared K/V came from; continuing "
        + "without speculation"

    /// The tightest sliding window among the cache's layers, or `nil` when no layer slides.
    static func narrowestSlidingWindow(in cache: [KVCache]) -> Int? {
        KVCacheTree.leaves(in: cache)
            .compactMap { leaf -> Int? in
                guard case .rotating(let rotating) = leaf.kind else { return nil }
                return rotating.maxSize
            }
            .min()
    }

    /// The widest round the narrowest sliding layer can present coherently: one bonus plus a
    /// window's worth of drafts. Unbounded when no layer slides.
    static func maximumBlockSize(for cache: [KVCache]) -> Int {
        guard let narrowest = narrowestSlidingWindow(in: cache) else { return .max }
        return Swift.max(2, narrowest + 1)
    }

    /// Prefill the main model with the prompt. The drafter's own state starts
    /// empty; its first-round conditioning inputs come from the prefill's
    /// `LMOutput.state`.
    ///
    /// - Parameter checkpointPositions: ascending positions in `input` where prefill stops to
    ///   record ``prefillCheckpoints``. The input must then be text only. They are recorded only
    ///   when the drafter needs every prompt hidden state, which `init` makes the prefill emit.
    mutating func prepare(
        input: LMInput, prefill: PrefillParameters = .init(),
        checkpointsAt checkpointPositions: [Int] = []
    ) throws {
        processor?.prompt(input.text.tokens)
        prefill.prefix?(mainCacheStorage.processedTokenCount)
        let cachePositionBeforePrefill = mainCacheStorage.processedTokenCount
        let needsFullPromptHidden = drafter.requiresPromptPrefill || continuationToResume != nil

        var persistentState = persistentTargetState(from: mainState)
        // Hidden states of the prompt tokens prefilled before the remainder.
        var prefilledHidden: [MLXArray] = []
        var remainder = input
        var remainderPrefill = prefill
        if !checkpointPositions.isEmpty, needsFullPromptHidden {
            (remainder, persistentState, prefilledHidden) = try prefillToCheckpoints(
                input, at: checkpointPositions, state: persistentState, prefill: prefill)
            let total = input.text.cacheSequenceLength
            remainderPrefill = prefill.pass(
                after: total - remainder.text.cacheSequenceLength, of: total)
        }
        let inputLength = remainder.text.cacheSequenceLength

        var prefillState = persistentState ?? LMOutput.State()
        prefillState[mtpEmitFlagKey] = true
        prefillState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        // Stateful drafters and warm continuations need one hidden row per
        // prompt token, so their `prepare` call receives the emit flag. Other
        // drafters are primed by the explicit one-token follow-up below.

        let incomingPrefillState: LMOutput.State? =
            needsFullPromptHidden ? prefillState : persistentState
        switch try mainModel.prepare(
            remainder, cache: mainCache, state: incomingPrefillState, prefill: remainderPrefill)
        {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "Main model prepare returned more tokens than it received")
            mainCacheStorage.commitProcessedTokens(inputLength - remainingLength)
            y = tokens
            // Final prompt position not yet evaluated -- run one forward to
            // produce the bonus token AND prime drafter state.
            let result = mainModel(y[text: .newAxis], cache: mainCache, state: prefillState)
            mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
            let modelLogits = result.logits[0..., -1, 0...]
            let logits =
                processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
                ?? modelLogits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            mainState = result.state
            // Prefill emits too, and a multi-token prefill presents a sliding layer more than its
            // window just as a verify pass does. Nothing was rejected here, so only the head
            // clamp applies -- but a snapshot that cannot be placed against the entries at all is
            // refused here for the same reason it is mid-stream, and before anything reads it.
            if !reconcileSharedKVState(
                &mainState, discarding: 0,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
            {
                switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                mainState = nil
            }
            // Yield the bonus to the iterator's consumer. Without this,
            // the iterator silently starts 1 position ahead of an
            // equivalent autoregressive run, violating speculative
            // decoding's bit-exact-equivalence-to-greedy guarantee.
            pendingTokens.append(token.item(Int.self))
            recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])

            // the model reported per-chunk progress; the bonus forward above
            // consumed the remainder of the prompt
            let total = input.text.tokens.size
            prefill.progress?(total, total)
        case .logits(let prefillResult):
            mainCacheStorage.commitProcessedTokens(inputLength)
            // Some `prepare` implementations evaluate the final position
            // themselves and return logits directly; their `state` here may
            // or may not carry drafter state depending on whether the model
            // override threads it.
            let modelLogits = prefillResult.logits[0..., -1, 0...]
            let logits =
                processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
                ?? modelLogits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            mainState = prefillResult.state
            let placeable = reconcileSharedKVState(
                &mainState, discarding: 0,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
            if !placeable {
                switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                mainState = nil
            }

            // If prefill didn't emit drafter state, do one more forward call
            // with the just-sampled bonus token to prime the state. The cost
            // is one extra token's forward pass; acceptable. Skipped once the
            // snapshot has been refused: it exists only to obtain drafter
            // state, and this stream has stopped having a use for any.
            let missingRequiredDrafterState =
                mainState?[mtpLastHiddenStatesKey] == nil
                || (drafter.requiresSharedTargetKV
                    && mainState?[mtpSharedKVStatesKey] == nil)
            if placeable, missingRequiredDrafterState {
                var primeState = mainState ?? prefillState
                primeState[mtpEmitFlagKey] = true
                let primed = mainModel(y[text: .newAxis], cache: mainCache, state: primeState)
                mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
                mainState = primed.state
                if !reconcileSharedKVState(
                    &mainState, discarding: 0,
                    lengths: mainCacheStorage.emittedLength(forLeaf:))
                {
                    switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
                    mainState = nil
                }
                // Resample bonus from this forward's logits so the chain stays
                // coherent at this position (the cache offset moves by 1, so
                // we must re-pick the bonus from the new step's logits).
                let newModelLogits = primed.logits[0..., -1, 0...]
                let newLogits =
                    processor?.process(logits: newModelLogits, keepingInput: reportsModelLogits)
                    ?? newModelLogits
                let newToken = sampler.sample(logits: newLogits)
                processor?.didSample(token: newToken)
                y = .init(tokens: newToken)
                // Yield BOTH bonuses to the consumer, in sample order.
                // `token` is the prefill-position-N sample (consumed by the
                // re-prime forward, now committed in cache); `newToken` is
                // the prefill-position-N+1 sample that becomes the input
                // to the first speculateRound.
                pendingTokens.append(token.item(Int.self))
                pendingTokens.append(newToken.item(Int.self))
                recordLogProbabilities(
                    of: [token, newToken], model: [modelLogits, newModelLogits],
                    processed: [logits, newLogits])
                committedPendingTokenCount = 1
            } else {
                // Prefill state already carried drafter keys; the single
                // bonus is the input to the first speculateRound.
                pendingTokens.append(token.item(Int.self))
                recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])
            }
        }

        let promptLength = input.text.tokens.dim(-1)
        if !prefilledHidden.isEmpty, let remainderHidden = mainState?[mtpLastHiddenStatesKey] {
            mainState?[mtpLastHiddenStatesKey] = concatenated(
                prefilledHidden + [remainderHidden], axis: 1)
        }
        if let targetHidden = mainState?[mtpLastHiddenStatesKey], targetHidden.dim(1) > 0 {
            targetBoundaryHidden = targetHidden[0..., (-1)..., 0...]
        }

        if let continuation = continuationToResume {
            defer { continuationToResume = nil }
            guard continuation.targetProcessedTokenCount == cachePositionBeforePrefill,
                let resumableDrafter = drafter as? any ResumableMTPDrafterModel,
                var currentDrafterState = drafterState,
                let suffixTargetHidden = mainState?[mtpLastHiddenStatesKey],
                suffixTargetHidden.dim(1) >= promptLength
            else {
                switchToPassthrough(
                    reason:
                        "MTP continuation is missing target suffix state or is not aligned; continuing without speculation"
                )
                return
            }

            proposalSampler?.discardProposals()
            let resumed = resumableDrafter.resumeDrafterState(
                target: mainModel,
                suffixTokens: input.text.tokens,
                suffixTargetHidden: suffixTargetHidden[0..., ..<promptLength, 0...],
                targetBoundaryHidden: continuation.targetBoundaryHidden,
                firstBonus: y.tokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            guard resumed else {
                switchToPassthrough(
                    reason:
                        "MTP drafter refused the warm continuation; continuing without speculation"
                )
                return
            }
            drafterState = currentDrafterState
        } else if drafter.requiresPromptPrefill {
            guard cachePositionBeforePrefill == 0,
                let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
                var currentDrafterState = drafterState,
                let targetHidden = mainState?[mtpLastHiddenStatesKey],
                targetHidden.dim(1) >= promptLength
            else {
                switchToPassthrough(
                    reason:
                        "stateful MTP drafter cannot initialize from a warm target suffix; continuing without speculation"
                )
                return
            }
            proposalSampler?.discardProposals()
            statefulDrafter.prepareDrafterState(
                target: mainModel,
                promptTokens: input.text.tokens,
                targetHidden: targetHidden,
                firstBonus: y.tokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            drafterState = currentDrafterState
        } else if cachePositionBeforePrefill > 0,
            drafter is any StatefulMTPDrafterModel
        {
            switchToPassthrough(
                reason:
                    "stateful MTP drafter has no warm continuation; continuing without speculation"
            )
        }

        try kvCachePlan.applyAndValidate(to: mainCacheStorage)
    }

    /// Prefills `input` up to each of `positions`, records ``prefillCheckpoints`` there, and
    /// returns the rest of the input with the state to prefill it with and the hidden states of
    /// the tokens prefilled.
    ///
    /// Each piece emits a hidden state for each of its tokens, as the whole prompt would, so the
    /// drafter still receives one for every prompt token.
    private mutating func prefillToCheckpoints(
        _ input: LMInput, at positions: [Int], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> (rest: LMInput, state: LMOutput.State?, hidden: [MLXArray]) {
        precondition(
            input.image == nil && input.video == nil && input.audio == nil
                && input.text.mask == nil,
            "a prefill checkpoint splits text-only input")
        let total = input.text.cacheSequenceLength
        precondition(
            positions.allSatisfy { (0 ..< total).contains($0) },
            "a prefill checkpoint leaves at least the last input token to sample from")
        precondition(
            zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 },
            "prefill checkpoints are ascending")

        var state = state
        var hidden: [MLXArray] = []
        // A checkpoint before any prefill holds the boundary the cache already ends at.
        var boundaryHidden = continuationToResume?.targetBoundaryHidden
        var start = 0
        for position in positions {
            if position > start {
                let piece = LMInput(text: input.text[.ellipsis, start ..< position])
                var pieceState = state ?? LMOutput.State()
                pieceState[mtpEmitFlagKey] = true
                pieceState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
                let output = try evaluate(
                    piece, state: pieceState, prefill: prefill.pass(after: start, of: total))
                state = persistentTargetState(from: output)
                // A prepare that evaluates part of the piece itself leaves rows out, and the
                // drafter cannot follow the target without them.
                guard let pieceHidden = output?[mtpLastHiddenStatesKey],
                    pieceHidden.dim(1) == position - start
                else {
                    prefillCheckpoints.removeAll()
                    return (LMInput(text: input.text[.ellipsis, position...]), state, [])
                }
                hidden.append(pieceHidden)
                // A slice, or an unevaluated copy, would keep the piece's hidden states alive
                // with the checkpoint.
                let boundary = contiguous(pieceHidden[0..., (-1)..., 0...])
                asyncEval(boundary)
                boundaryHidden = boundary
            }
            if kvCachePlan.requiresRealizedCheckpoint {
                try kvCachePlan.applyAndValidate(to: mainCacheStorage)
            }
            if let checkpoint = mainCacheStorage.checkpoint() {
                prefillCheckpoints.append(
                    PrefillCheckpoint(
                        cache: checkpoint, state: state, boundaryHidden: boundaryHidden))
            }
            start = position
        }
        return (LMInput(text: input.text[.ellipsis, start...]), state, hidden)
    }

    /// Evaluates all of `input` into the main cache and returns the target's output state.
    private mutating func evaluate(
        _ input: LMInput, state: LMOutput.State, prefill: PrefillParameters
    ) throws -> LMOutput.State? {
        let length = input.text.cacheSequenceLength
        switch try mainModel.prepare(input, cache: mainCache, state: state, prefill: prefill) {
        case .tokens(let remaining):
            mainCacheStorage.commitProcessedTokens(length - remaining.cacheSequenceLength)
            guard remaining.cacheSequenceLength > 0 else { return state }
            let output = mainModel(remaining[text: .newAxis], cache: mainCache, state: state)
            mainCacheStorage.commitProcessedTokens(remaining.cacheSequenceLength)
            return output.state
        case .logits(let output):
            mainCacheStorage.commitProcessedTokens(length)
            return output.state
        }
    }

    /// Single round: draft `blockSize - 1` tokens, verify with main, accept
    /// the longest matching prefix, emit the bonus correction.
    mutating func speculateRound() {
        guard !passthrough else { return }
        // A prior all-accepted round may keep one recurrent checkpoint until
        // its pending output is drained so early finalization can rewind it.
        discardSpeculativePromptCacheCheckpoints(mainCache)

        let roundStart = ContinuousClock.now
        let drafts = (blockSizer?.blockSize ?? blockSize) - 1

        // A speculative round can emit up to `numDraft + 1` tokens: the
        // accepted draft prefix plus the verifier's correction/bonus token.
        // Keep the whole pending buffer within the remaining output budget.
        let numDraft: Int
        if let maxTokens {
            let remaining = maxTokens - tokenCount
            guard remaining > 0 else { return }
            numDraft = Swift.min(remaining - 1, drafts)
        } else {
            numDraft = drafts
        }
        guard numDraft > 0 else {
            if let step = passthroughStep(maintainingDrafterState: true) {
                pendingTokens.append(step.token)
                if let logProbabilities = step.logProbabilities {
                    pendingLogProbabilities.append(logProbabilities)
                }
            }
            // The step's hidden state has one position, which the next round drafts from.
            lastRoundAccepted = nil
            blockSizer?.record(drafted: 0, accepted: 0, duration: roundStart.duration(to: .now))
            return
        }

        guard let state = mainState,
            let lastHidden = state[mtpLastHiddenStatesKey]
        else {
            switchToPassthrough(reason: "main model did not emit drafter state")
            return
        }
        let sharedKV = state[mtpSharedKVStatesKey] ?? [:]
        if drafter.requiresSharedTargetKV, sharedKV["full_attention"] == nil {
            switchToPassthrough(reason: "main model did not emit shared target K/V")
            return
        }

        // Attention-only targets verify through a staged round. Hybrid targets
        // with bounded recurrent rollback rewind in place; the typed capability
        // and cache topology keep that exception fail-closed.
        let nativeRewindDepth =
            (mainModel as? any SpeculativeCacheRewindModel)?
            .maximumNativeTargetCacheRewind ?? 0
        // The full verify write must remain rewindable, including the committed bonus.
        let nativeHybridRewind =
            nativeRewindDepth >= numDraft
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy { $0 is MambaCache || $0.isTrimmable(after: numDraft + 1) }
        let round =
            nativeHybridRewind
            ? nil : mainCacheStorage.beginRound(maximumPositions: numDraft + 1)
        guard nativeHybridRewind || round != nil else {
            switchToPassthrough(
                reason: "main KV cache cannot stage a speculative round; continuing without "
                    + "speculation")
            mainState = nil
            return
        }

        // Slice the hidden at the slot that produced the newly-accepted
        // bonus's prediction. Round 1: last (and only) position. Round 2+:
        // index `lastRoundAccepted`, matching mlx-lm's
        // `verify.hidden[:, accepted : accepted + 1, :]` semantic.
        let bonusSlotHidden: MLXArray
        if let idx = lastRoundAccepted {
            bonusSlotHidden = lastHidden[0..., idx ..< (idx + 1), 0...]
        } else {
            bonusSlotHidden = lastHidden[0..., (-1)..., 0...]
        }

        let queryOffset =
            state[mtpSharedKVOffsetsKey]?["full_attention"]
            ?? mainCacheStorage.processedTokenCount

        // Invariant: the snapshot the drafter attends over describes the emitted sequence and
        // nothing else. A global layer's entry spans the whole stream; a sliding layer's spans
        // its window. Both are exact, because the commit that decided what the cache kept also
        // reconciled the snapshot. `dim()` is shape metadata (no eval, no GPU sync).
        assert(
            {
                guard let sources = state[mtpSharedKVSourceIndicesKey] else { return false }
                return sharedKV.allSatisfy { key, entry in
                    guard let leaf = sources[key] else { return false }
                    return entry.0.dim(-2) == mainCacheStorage.emittedLength(forLeaf: leaf)
                }
            }(),
            """
            stale sharedKV: spans \(sharedKV.mapValues { $0.0.dim(-2) }) do not match the \
            emitted lengths implied by a timeline of \(mainCacheStorage.processedTokenCount)
            """
        )

        let bonusToken = y.tokens
        let draftTokens: MLXArray
        if let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState
        {
            draftTokens = statefulDrafter.draftBlock(
                target: mainModel,
                lastToken: bonusToken,
                lastHidden: bonusSlotHidden,
                sharedKV: sharedKV,
                positionDeltas: state[mtpPositionDeltasKey],
                queryOffset: queryOffset,
                blockSize: numDraft + 1,  // total round size: bonus + numDraft
                state: &currentDrafterState,
                sampler: draftSampler
            )
            drafterState = currentDrafterState
        } else {
            draftTokens = drafter.draftBlock(
                target: mainModel,
                lastToken: bonusToken,
                lastHidden: bonusSlotHidden,
                sharedKV: sharedKV,
                positionDeltas: state[mtpPositionDeltasKey],
                queryOffset: queryOffset,
                blockSize: numDraft + 1,  // total round size: bonus + numDraft
                sampler: draftSampler
            )
        }
        // draftTokens shape [B, numDraft] -> flatten to [numDraft].
        let flatDraftTokens = draftTokens.flattened()

        // A drafter draws every draft through the sampler, or none: then it drafts without
        // drawing, and each proposal is the draft itself.
        let proposal = proposalSampler?.takeProposals()
        guard proposal.map({ $0.dim(0) == numDraft }) ?? true else {
            if let round { mainCacheStorage.rollback(round) }
            switchToPassthrough(
                reason: "MTP drafter drew a different number of proposals than it drafted; "
                    + "continuing without speculation")
            return
        }

        // Verify pass: main model evaluates [bonus, draft_1, ..., draft_numDraft]
        // in one forward call, emitting state for next round.
        var verifyState = state
        verifyState[mtpEmitFlagKey] = true
        verifyState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let verifyTokens = concatenated([bonusToken, flatDraftTokens])
        let verifyInput = LMInput.Text(tokens: verifyTokens)
        let verifyStart = verifyInput.tokens.dim(0) - (numDraft + 1)
        verifyState[mtpCacheCheckpointIndexKey] = nativeHybridRewind ? 1 : nil
        let verifyCache = nativeHybridRewind ? mainCache : round!.caches
        let mainResult = mainModel(
            verifyInput[text: .newAxis], cache: verifyCache, state: verifyState)
        let mainLogits = mainResult.logits
        mainState = mainResult.state

        var accepted = 0
        let emittedFinalToken: MLXArray
        if sampler is ArgMaxSampler, processor?.supportsDraftReplay ?? true {
            let modelLogits = mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...]
            // Match the token dtype that ArgMaxSampler passes to didSample.
            let drafts = flatDraftTokens.asType(.uint32)
            let replay = processor != nil && !(processor is SuppressTokensProcessor)
            let logits: MLXArray
            if replay, let processor {
                logits = processDrafts(modelLogits, drafts: drafts, processor: processor)
            } else {
                logits =
                    processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
                    ?? modelLogits
            }
            let result = batchedGreedyMTPVerification(
                logits: logits, draftTokens: drafts)
            pendingTokens.append(contentsOf: result.tokens)
            accepted = result.accepted
            if replay {
                for i in 0 ..< accepted {
                    processor?.didSample(token: drafts[i ..< (i + 1)])
                }
                processor?.didSample(token: result.finalToken)
            }
            recordLogProbabilities(
                of: [MLXArray(result.tokens)], model: [modelLogits[0 ..< (accepted + 1)]],
                processed: [logits[0 ..< (accepted + 1)]])
            emittedFinalToken = result.finalToken
        } else if let proposalSampler {
            (accepted, emittedFinalToken) = verifyBySpeculativeSampling(
                logits: mainLogits[0, verifyStart ..< (verifyStart + numDraft + 1), 0...],
                drafts: flatDraftTokens, proposal: proposal, sampler: proposalSampler)
        } else {
            eval(flatDraftTokens)
            let draftTokensList = flatDraftTokens.asArray(Int.self)

            var finalToken: MLXArray?
            var emittedTokens = [MLXArray]()
            var emittedLogits = [MLXArray]()
            for i in 0 ..< numDraft {
                var logits = mainLogits[0..., verifyStart + i, 0...]
                logits = processor?.process(logits: logits) ?? logits
                let targetToken = sampler.sample(logits: logits)
                eval(targetToken)
                let targetTokenValue = targetToken.item(Int.self)
                processor?.didSample(token: targetToken)
                pendingTokens.append(targetTokenValue)
                emittedTokens.append(targetToken)
                emittedLogits.append(logits)
                guard targetTokenValue == draftTokensList[i] else {
                    finalToken = targetToken
                    break
                }
                accepted += 1
            }

            // Only the all-accepted path samples the bonus row. On rejection the
            // mismatching target sample above is already the emitted correction.
            if finalToken == nil {
                var logits = mainLogits[0..., verifyStart + accepted, 0...]
                logits = processor?.process(logits: logits) ?? logits
                let bonus = sampler.sample(logits: logits)
                eval(bonus)
                processor?.didSample(token: bonus)
                pendingTokens.append(bonus.item(Int.self))
                emittedTokens.append(bonus)
                emittedLogits.append(logits)
                finalToken = bonus
            }
            recordLogProbabilities(
                of: emittedTokens,
                model: [mainLogits[0, verifyStart ..< (verifyStart + emittedTokens.count), 0...]],
                processed: emittedLogits)
            emittedFinalToken = finalToken!
        }
        committedPendingTokenCount = accepted

        proposedCount += numDraft
        acceptedCount += accepted
        lastRoundAccepted = accepted
        if let verifyHidden = mainResult.state?[mtpLastHiddenStatesKey] {
            lastVerifyHidden = verifyHidden
            lastVerifyStart = verifyStart
            lastVerifyAccepted = accepted
            targetBoundaryHidden =
                verifyHidden[0..., (verifyStart + accepted) ..< (verifyStart + accepted + 1), 0...]
        }
        telemetry.recordRound(
            drafted: numDraft,
            accepted: accepted,
            targetVerified: numDraft + 1,
            draftModelCalls: 1
        )

        if let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState
        {
            proposalSampler?.discardProposals()
            statefulDrafter.commitDrafterState(
                target: mainModel,
                targetHidden: mainResult.state?[mtpLastHiddenStatesKey] ?? lastHidden,
                draftTokens: draftTokens,
                acceptedCount: accepted,
                finalToken: emittedFinalToken,
                positionDeltas: mainResult.state?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            drafterState = currentDrafterState
        }

        let rejected = numDraft - accepted
        let snapshotPlaced: Bool
        if nativeHybridRewind {
            if rejected == 0 {
                mainCacheStorage.commitProcessedTokens(verifyInput.cacheSequenceLength)
            } else {
                let rewound = rewindSpeculativePromptCache(
                    mainCache, numTokens: rejected)
                precondition(
                    rewound == rejected,
                    "Target advertised native speculative rewind depth \(nativeRewindDepth), but rewound \(rewound) of \(rejected) positions"
                )
                // Rewind attention and recurrent state together. Checkpointed
                // recurrent caches restore an atomic step; bounded trimmable
                // recurrent caches can discard a wider rejected suffix.
                mainCacheStorage.commitProcessedTokens(accepted + 1)
            }
            snapshotPlaced = reconcileSharedKVState(
                &mainState, discarding: rejected,
                lengths: mainCacheStorage.emittedLength(forLeaf:))
        } else {
            // Staged layers never held rejected rows; write-through layers clamp back over them.
            let commit = mainCacheStorage.commit(round!, retaining: accepted + 1)
            snapshotPlaced = reconcileSharedKVState(
                &mainState, discarding: rejected,
                lengths: { commit.emittedLengths[$0] })
        }

        guard snapshotPlaced else {
            switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
            mainState = nil
            y = .init(tokens: emittedFinalToken)
            return
        }

        // Dynamic cache quantization may convert regular K/V to quantized K/V,
        // at which point the target's emit-hook cannot provide full_attention
        // shared K/V and the next round transitions to passthrough.
        kvCachePlan.apply(to: mainCacheStorage)
        blockSizer?.record(
            drafted: numDraft, accepted: accepted, duration: roundStart.duration(to: .now))

        y = .init(tokens: emittedFinalToken)
    }

    /// Keeps each draft with the probability-ratio rule and queues the kept drafts and the token
    /// after them, so the emitted tokens follow the target's sampling distribution exactly.
    ///
    /// - Parameters:
    ///   - rows: the verify logits `[numDraft + 1, V]`.
    ///   - drafts: the `numDraft` draft tokens.
    ///   - proposal: the distributions the drafts were drawn from, or `nil` when the drafter
    ///     drafted without drawing.
    /// - Returns: the number of kept drafts, and the correction or bonus token after them.
    private mutating func verifyBySpeculativeSampling(
        logits rows: MLXArray, drafts: MLXArray, proposal: MLXArray?,
        sampler proposals: DraftProposalSampler
    ) -> (accepted: Int, finalToken: MLXArray) {
        let numDraft = drafts.dim(0)
        let proposal = proposal ?? deterministicProposal(drafts: drafts, width: rows.dim(-1))
        let distribution = proposals.distribution
        let randomState = proposals.randomState

        // A stateless processor lets every row be decided with one readback.
        if processor == nil || processor is SuppressTokensProcessor {
            let logits =
                processor?.process(logits: rows, keepingInput: reportsModelLogits) ?? rows
            let target = distribution.logProbabilities(logits: logits)
            let decisions = speculativeSamplingDecisions(
                target: target[..<numDraft], proposal: proposal, drafts: drafts,
                randomState: randomState)
            let finals = concatenated([
                decisions.corrections, categorical(target[numDraft...], key: randomState),
            ])
            let values = concatenated([
                drafts.asType(.int32), decisions.kept.asType(.int32), finals.asType(.int32),
            ]).asArray(Int.self)
            let accepted = (0 ..< numDraft).first { values[numDraft + $0] == 0 } ?? numDraft
            let tokens = Array(values[..<accepted]) + [values[2 * numDraft + accepted]]
            pendingTokens.append(contentsOf: tokens)
            recordLogProbabilities(
                of: [MLXArray(tokens)], model: [rows[0 ..< (accepted + 1)]],
                processed: [logits[0 ..< (accepted + 1)]])
            return (accepted, finals[accepted ..< (accepted + 1)])
        }

        // Other processors see each emitted token before the next row.
        let draftValues = drafts.asArray(Int.self)
        var emittedTokens = [MLXArray]()
        var emittedLogits = [MLXArray]()
        func emit(_ token: MLXArray, value: Int, logits: MLXArray) {
            processor?.didSample(token: token)
            pendingTokens.append(value)
            emittedTokens.append(token)
            emittedLogits.append(logits)
        }
        defer {
            recordLogProbabilities(
                of: emittedTokens, model: [rows[..<emittedTokens.count]], processed: emittedLogits)
        }
        var accepted = 0
        while true {
            var logits = rows[accepted ..< (accepted + 1)]
            logits = processor?.process(logits: logits) ?? logits
            let target = distribution.logProbabilities(logits: logits)
            guard accepted < numDraft else {
                let bonus = categorical(target, key: randomState)
                emit(bonus, value: bonus.item(Int.self), logits: logits)
                return (accepted, bonus)
            }
            let draft = drafts[accepted ..< (accepted + 1)]
            let decision = speculativeSamplingDecisions(
                target: target, proposal: proposal[accepted ..< (accepted + 1)], drafts: draft,
                randomState: randomState)
            guard decision.kept.item(Bool.self) else {
                let correction = decision.corrections
                emit(correction, value: correction.item(Int.self), logits: logits)
                return (accepted, correction)
            }
            emit(draft, value: draftValues[accepted], logits: logits)
            accepted += 1
        }
    }

    /// Switch to single-token generation for the remainder of the stream.
    /// Sticky — once flipped, `next()` never returns to speculation.
    private mutating func switchToPassthrough(reason: String) {
        if !passthroughLoggedOnce {
            // Log one-time only so a quantization-onset round doesn't spam.
            // The Swift stdlib `print` is intentional here: the iterator is
            // a low-level component without access to a logger.
            print("[MTPSpeculativeTokenIterator] passthrough mode: \(reason)")
            passthroughLoggedOnce = true
        }
        passthroughReason = reason
        passthrough = true
        discardSpeculativePromptCacheCheckpoints(mainCache)
        mainState?[mtpEmitFlagKey] = false
        mainState?[mtpTargetLayerIdsKey] = nil
        mainState?[mtpCacheCheckpointIndexKey] = nil
        mainState?[mtpLastHiddenStatesKey] = nil
        mainState?[mtpSharedKVStatesKey] = nil
        mainState?[mtpSharedKVSourceIndicesKey] = nil
        mainState?[mtpSharedKVOffsetsKey] = nil
        mainState?[mtpPositionDeltasKey] = nil
    }

    /// One single-token forward step against the main model.
    ///
    /// Sticky passthrough leaves the drafter alone. A one-token generation
    /// tail can instead advance stateful drafter state as an empty proposal,
    /// preserving an exact continuation at the final target boundary.
    private mutating func passthroughStep(
        maintainingDrafterState: Bool = false
    ) -> (token: Int, logProbabilities: DeferredTokenLogProbabilities?)? {
        if let maxTokens, tokenCount >= maxTokens { return nil }

        var stepState = mainState
        if maintainingDrafterState {
            stepState = stepState ?? LMOutput.State()
            stepState?[mtpEmitFlagKey] = true
            stepState?[mtpTargetLayerIdsKey] = drafter.targetLayerIds
            stepState?[mtpCacheCheckpointIndexKey] = nil
        }
        let result = mainModel(y[text: .newAxis], cache: mainCache, state: stepState)
        mainState = result.state
        mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
        telemetry.recordPlainStep()
        // A drafting round may follow, so its snapshot must fit the cache as after any commit.
        if !reconcileSharedKVState(
            &mainState, discarding: 0,
            lengths: mainCacheStorage.emittedLength(forLeaf:))
        {
            switchToPassthrough(reason: Self.missingSharedKVSourcesReason)
            mainState = nil
        }
        let modelLogits = result.logits[0..., -1, 0...]
        let logits =
            processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
            ?? modelLogits
        let token = sampler.sample(logits: logits)
        processor?.didSample(token: token)
        var settled = [token]

        if !passthrough, maintainingDrafterState,
            let statefulDrafter = drafter as? any StatefulMTPDrafterModel,
            var currentDrafterState = drafterState,
            let targetHidden = result.state?[mtpLastHiddenStatesKey],
            targetHidden.dim(1) > 0
        {
            proposalSampler?.discardProposals()
            statefulDrafter.commitDrafterState(
                target: mainModel,
                targetHidden: targetHidden,
                draftTokens: MLXArray.zeros([0], dtype: token.dtype),
                acceptedCount: 0,
                finalToken: token,
                positionDeltas: result.state?[mtpPositionDeltasKey],
                state: &currentDrafterState,
                sampler: drafterSampler)
            drafterState = currentDrafterState
            targetBoundaryHidden = targetHidden[0..., (-1)..., 0...]
            // Evaluate the commit with the token: plain steps in a row would otherwise grow one
            // lazy graph, which pins its inputs and is paid for by the next drafting round.
            settled += currentDrafterState.arrays
        } else if !passthrough, maintainingDrafterState,
            drafter is any StatefulMTPDrafterModel
        {
            switchToPassthrough(
                reason:
                    "MTP drafter could not follow the final target-only token; continuation discarded"
            )
        }
        eval(settled)
        let tokenInt = token.item(Int.self)

        y = .init(tokens: token)
        kvCachePlan.apply(to: mainCacheStorage)
        return (
            tokenInt,
            DeferredTokenLogProbabilities.recording(
                [token], from: [logProbabilitySource.logits(model: modelLogits, processed: logits)],
                topK: logProbabilityTopK
            ).first
        )
    }

    /// Records the verifier's log probabilities for tokens just queued in `pendingTokens`.
    private mutating func recordLogProbabilities(
        of tokens: [MLXArray], model: [MLXArray], processed: [MLXArray]
    ) {
        pendingLogProbabilities += DeferredTokenLogProbabilities.recording(
            tokens, from: logProbabilitySource.logits(model: model, processed: processed),
            topK: logProbabilityTopK)
    }

    /// Returns the next queued token and makes its log probabilities current.
    private mutating func dequeuePendingToken() -> Int {
        lastLogProbabilities =
            logProbabilityTopK == nil ? nil : pendingLogProbabilities[pendingIndex]
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return token
    }

    /// Generates the next token with the main model alone and makes its log probabilities current.
    private mutating func emitPassthroughStep() -> Int? {
        guard let step = passthroughStep() else { return nil }
        lastLogProbabilities = step.logProbabilities
        telemetry.recordGeneratedToken()
        return step.token
    }

    public mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }

        // Drain the pending buffer first — before the passthrough branch. A
        // stand-down at the end of `init` leaves the prepare-time bonus
        // sitting here, already committed to the cache (`y` is the token
        // after it). Short-circuiting to `passthroughStep()` would drop it and
        // start the stream one position ahead of an equivalent autoregressive
        // run. Rounds that flip passthrough mid-stream always clear the buffer
        // first, so this reordering is a no-op for them.
        if pendingIndex < pendingTokens.count {
            return dequeuePendingToken()
        }

        if passthrough {
            return emitPassthroughStep()
        }

        // Run a new speculation round (may transition to passthrough).
        pendingTokens.removeAll(keepingCapacity: true)
        pendingLogProbabilities.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        autoreleasepool { speculateRound() }

        if pendingTokens.isEmpty {
            // speculateRound chose passthrough -- fall through.
            return passthrough ? emitPassthroughStep() : nil
        }

        return dequeuePendingToken()
    }

}

extension MTPSpeculativeTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        defer { processor?.finalizeGeneration() }
        // A fully consumed all-accepted round can still retain the recurrent
        // checkpoint used for early-finalization rollback. Release it even
        // when no committed lookahead remains.
        var discardedTargetTokens = 0
        defer {
            discardSpeculativePromptCacheCheckpoints(mainCache)
            finalizeDrafterContinuation(discardedTargetTokens: discardedTargetTokens)
        }
        let consumed = Swift.min(pendingIndex, committedPendingTokenCount)
        let lookahead = committedPendingTokenCount - consumed
        guard lookahead > 0 else { return }

        let usesNativeHybridRewind =
            ((mainModel as? any SpeculativeCacheRewindModel)?
                .maximumNativeTargetCacheRewind ?? 0) >= blockSize - 1
            && mainCache.contains { $0 is MambaCache }
            && mainCache.allSatisfy { $0.isTrimmable || $0 is MambaCache }
        let rewound: Int
        if usesNativeHybridRewind {
            let trimmed = mainCacheStorage.trim(lookahead)
            rewound = trimmed > 0 ? trimmed : mainCacheStorage.rewindSpeculative(lookahead)
        } else {
            // A staged round keeps what a wrapped ring needs to undo committed lookahead exactly.
            rewound = mainCacheStorage.rewindLastRound(lookahead)
        }
        discardedTargetTokens = rewound
        if rewound == lookahead, let lastVerifyHidden {
            let retainedAccepted = lastVerifyAccepted - lookahead
            targetBoundaryHidden =
                lastVerifyHidden[
                    0...,
                    (lastVerifyStart + retainedAccepted)
                        ..< (lastVerifyStart + retainedAccepted + 1),
                    0...
                ]
        } else if rewound != lookahead {
            // The target cache itself remains authoritative, but there is no
            // exact hidden-state witness from which a drafter may resume.
            targetBoundaryHidden = nil
        }
        // The only site that ignores the result, and the only one that can: the stream is over,
        // so nothing reads the snapshot after this. Everywhere else a refusal stops speculation.
        reconcileSharedKVState(
            &mainState, discarding: rewound,
            lengths: mainCacheStorage.emittedLength(forLeaf:))
    }

    private mutating func finalizeDrafterContinuation(discardedTargetTokens: Int) {
        finalizedContinuation = nil
        guard !passthrough else { return }
        guard let resumableDrafter = drafter as? any ResumableMTPDrafterModel else { return }
        guard mainCacheStorage.processedTokenCount > 0 else { return }
        guard var currentDrafterState = drafterState, let targetBoundaryHidden else {
            passthroughReason =
                "MTP continuation boundary could not be normalized; continuation discarded"
            return
        }

        guard
            resumableDrafter.finalizeDrafterState(
                target: mainModel,
                targetBoundaryHidden: targetBoundaryHidden,
                targetProcessedTokenCount: mainCacheStorage.processedTokenCount,
                discardedTargetTokens: discardedTargetTokens,
                positionDeltas: mainState?[mtpPositionDeltasKey],
                state: &currentDrafterState)
        else {
            passthroughReason =
                "MTP drafter state could not be normalized; continuation discarded"
            return
        }

        // The continuation crosses back from the generation task only after
        // all of its lazy MLX values have been settled.
        eval([targetBoundaryHidden] + currentDrafterState.arrays)

        drafterState = currentDrafterState
        finalizedContinuation = MTPDrafterContinuation(
            state: currentDrafterState,
            targetBoundaryHidden: targetBoundaryHidden,
            targetProcessedTokenCount: mainCacheStorage.processedTokenCount)
    }
}

package protocol MTPDrafterContinuationProviding {
    var mtpDrafterContinuation: MTPDrafterContinuation? { get }
}

extension MTPSpeculativeTokenIterator: MTPDrafterContinuationProviding {
    package var mtpDrafterContinuation: MTPDrafterContinuation? {
        finalizedContinuation
    }
}

extension MTPSpeculativeTokenIterator: MTPStatsCollecting {
    public var proposedDraftTokens: Int { proposedCount }
    public var acceptedDraftTokens: Int { acceptedCount }
}

extension MTPSpeculativeTokenIterator {
    /// Test-only setter for the canonical `LogitProcessor`. Lets regression
    /// tests install a recording probe AFTER `init` (which calls `prepare`
    /// and would otherwise consume the prepare-time bonus before the probe
    /// is observable). Used by the emit-only invariant regression tests in
    /// `MTPSpeculativeTokenIteratorTests` (CI-scoped) and
    /// `MTPIteratorEndToEndDiagnosticTests` (31B end-to-end).
    @_spi(Testing) public mutating func _setProcessorForTesting(
        _ processor: LogitProcessor?
    ) {
        self.processor = processor
    }

    /// Test-only getter for the canonical `LogitProcessor` so regression
    /// tests can inspect its post-drain state (e.g., a recording probe's
    /// accumulated didSample log).
    @_spi(Testing) public var _processorForTesting: LogitProcessor? {
        processor
    }
}

extension MTPDrafterState {
    /// The arrays that hold the drafter's state, for evaluation.
    fileprivate var arrays: [MLXArray] {
        cache.flatMap(\.state) + [seedToken, seedHidden].compactMap { $0 }
    }
}

/// Remove MTP's transient target↔drafter exchange values while retaining
/// model-owned continuation state such as Qwen VLM M-RoPE anchors.
private func persistentTargetState(from state: LMOutput.State?) -> LMOutput.State? {
    guard var state else { return nil }
    state[mtpEmitFlagKey] = nil
    state[mtpCacheCheckpointIndexKey] = nil
    state[mtpLastHiddenStatesKey] = nil
    state[mtpSharedKVStatesKey] = nil
    state[mtpSharedKVSourceIndicesKey] = nil
    state[mtpSharedKVOffsetsKey] = nil
    state[mtpPositionDeltasKey] = nil
    return state.isEmpty ? nil : state
}

/// Bring the emitted MTP shared-K/V snapshot into line with what the cache actually kept.
///
/// The verify pass emits K/V spanning its whole chunk, materialized before acceptance is known,
/// and a sliding layer is presented more than its window on purpose so every query in the chunk
/// still sees a full one. The drafter has no cache of its own and attends over this snapshot
/// bidirectionally, so both excesses have to go: the rejected tail, then the head beyond what the
/// layer can still describe.
///
/// Order matters. Dropping the tail first and clamping the head second leaves a sliding entry
/// with a full window; clamping first would leave it `discarding` rows short, every round.
///
/// - Parameters:
///   - discarding: trailing positions the commit did not keep.
///   - lengths: for the cache entry behind a given key, how much of the emitted sequence it still
///     describes — the whole stream for a global layer, the trailing window for a sliding one.
///
/// No-op when `state` is nil or carries no snapshot (the quantization-onset round emits none).
/// Returns `false` when the snapshot cannot be placed against cache entries at all, which is a
/// signal to stop speculating rather than reconcile against a guess. Cost is metadata-only: every
/// slice is a lazy view consumed by the next `draftBlock` like the rest of the round's inputs.
@discardableResult
func reconcileSharedKVState(
    _ state: inout LMOutput.State?, discarding: Int, lengths: (Int) -> Int
) -> Bool {
    guard let sharedKV = state?[mtpSharedKVStatesKey] else { return true }
    guard let sources = state?[mtpSharedKVSourceIndicesKey],
        sharedKV.keys.allSatisfy({ sources[$0] != nil })
    else { return false }

    state?[mtpSharedKVStatesKey] = sharedKV.reduce(into: [:]) { result, entry in
        let (key, kv) = entry
        var length = kv.0.dim(-2)
        if discarding > 0 {
            length = Swift.max(0, length - discarding)
        }
        let bound = lengths(sources[key]!)
        let start = Swift.max(0, length - bound)
        result[key] = (
            kv.0[.ellipsis, start ..< length, 0...],
            kv.1[.ellipsis, start ..< length, 0...]
        )
    }
    if discarding > 0, let offsets = state?[mtpSharedKVOffsetsKey] {
        state?[mtpSharedKVOffsetsKey] = offsets.mapValues {
            Swift.max(0, $0 - discarding)
        }
    }
    return true
}
