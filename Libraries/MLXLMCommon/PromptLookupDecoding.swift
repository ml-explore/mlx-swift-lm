// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Bounded, model-free speculation from token frequencies in the recent context.
///
/// The longest matching n-gram proposes its most frequent continuation when it meets both
/// thresholds. Each proposed token extends the context for the next one, so a draft chains
/// frequent continuations and need not appear verbatim in the history. The target model
/// verifies every draft before it can enter the output. No auxiliary weights are loaded.
public struct PromptLookupConfiguration: Sendable, Equatable {
    /// Maximum proposed tokens per verification, excluding the carried target token.
    public var maxDraftTokens: Int
    /// Longest context key, from one through four tokens.
    public var maxNGramLength: Int
    /// Shortest context key to consider.
    public var minNGramLength: Int
    /// Maximum number of recent tokens indexed, independently of the model's KV capacity.
    ///
    /// The index allocates about 100 bytes per token and n-gram order up front: about 6 MiB
    /// with the defaults and about 390 MiB at the largest size and order.
    public var contextSize: Int
    /// Minimum observed repetitions of the proposed context and continuation together.
    public var minimumOccurrences: Int
    /// Minimum fraction of a context's occurrences followed by the proposed token.
    public var minimumConfidence: Float
    /// Verify only the drafts that measured round times and acceptance say pay, and decode
    /// without drafts while none do.
    ///
    /// Each round verifies the prefix of the proposal expected to emit tokens fastest, priced by
    /// recent round times, including the plain decoding step. The choice follows measured times,
    /// so two runs can verify different rounds and, near tied logits, emit different tokens.
    public var adaptive: Bool

    public init(
        maxDraftTokens: Int = 4, maxNGramLength: Int = 4, minNGramLength: Int = 1,
        contextSize: Int = 16_384, minimumOccurrences: Int = 1,
        minimumConfidence: Float = 0.5, adaptive: Bool = true
    ) {
        self.maxDraftTokens = maxDraftTokens
        self.maxNGramLength = maxNGramLength
        self.minNGramLength = minNGramLength
        self.contextSize = contextSize
        self.minimumOccurrences = minimumOccurrences
        self.minimumConfidence = minimumConfidence
        self.adaptive = adaptive
    }

    func validate() throws {
        guard (1 ... 256).contains(maxDraftTokens),
            (1 ... 4).contains(maxNGramLength),
            (1 ... maxNGramLength).contains(minNGramLength),
            (maxNGramLength + 1 ... 1_048_576).contains(contextSize),
            minimumOccurrences > 0, minimumOccurrences <= contextSize,
            minimumConfidence.isFinite, (0 ... 1).contains(minimumConfidence)
        else { throw PromptLookupError.invalidConfiguration }
    }
}

/// Invalid input to prompt-lookup generation. Validation precedes cache mutation.
public enum PromptLookupError: Error, LocalizedError {
    case invalidConfiguration
    case invalidInput

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration:
            "Prompt lookup requires 1...256 draft tokens, n-gram lengths in 1...4, "
                + "a context of maxNGramLength + 1...1048576 tokens, a positive occurrence "
                + "threshold within that context, and confidence in 0...1."
        case .invalidInput:
            "Prompt lookup requires one nonempty token sequence."
        }
    }
}

/// Generates tokens using a bounded n-gram index and staged target verification.
///
/// Sampling always uses the target distribution. Greedy verification without processors
/// performs one batched argmax and readback; other modes apply processors and sample in order.
/// Batched model kernels can differ numerically from single-token kernels near tied logits.
///
/// Attention caches use staged rounds, including wrapped sliding windows. Recurrent caches,
/// which cannot drop positions, verify from a checkpoint and replay the accepted prefix after a
/// rejection. Caches that cannot checkpoint and media inputs continue through ordinary decoding.
/// Rounds stop at a dynamic compression threshold, so each position sees the cache
/// representation ordinary decoding would use. As with ``TokenIterator``, do not advance
/// copies of an iterator concurrently: they share the model and cache storage. If you stop
/// iterating before `next()` returns `nil` and keep the cache, call ``finish()`` first.
///
/// > Important: Verification passes the model state through every proposed token, and a
/// > staged rejection rewinds only the cache. Use this iterator only with models whose
/// > ``LMOutput/State`` a decode step does not rewrite, as with ``SpeculativeTokenIterator``.
/// > Positional anchors resolved against the cache offset, such as M-RoPE deltas, qualify.
public struct PromptLookupTokenIterator: TokenIteratorProtocol {
    private var base: TokenIterator
    /// The index, and how the target verifies what it proposes. `nil` when the cache cannot take
    /// back a rejected proposal.
    private let lookup: (index: PromptLookupIndex, verification: Verification)?
    private let configuration: PromptLookupConfiguration
    private let batchGreedy: Bool
    private var proposal: [Int] = []
    /// The length of the context that proposed each token of ``proposal``.
    private var proposalOrders: [Int] = []
    private var pending: [Int] = []
    private var pendingProbabilities: [DeferredTokenLogProbabilities?] = []
    private var pendingIndex = 0
    private var committedPending = 0
    private var rewind = Rewind.trim
    private var speculativePending = false
    private var knownToken: Int?
    /// Chooses the drafts each round verifies. `nil` unless adaptive.
    private var sizer: SpeculativeBlockSizer?
    var now: () -> ContinuousClock.Instant = { .now }
    /// Accumulate only time inside the iterator, excluding pauses between calls to next().
    private var lastRound: (orders: [Int], accepted: Int, duration: Duration, afterStep: Bool)?
    /// A proposal the sizer left unverified, the context length of each draft, and how many
    /// drafts the tokens emitted since matched.
    private var unverified: (drafts: [Int], orders: [Int], matched: Int)?
    private var lastMemoryClear = 0
    private var finished = false
    private var telemetry = SpeculativeDecodingTelemetry()

    public private(set) var tokenCount = 0
    public var maxTokens: Int? { base.maxTokens }
    public var state: LMOutput.State? { base.state }
    public var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { telemetry }
    public private(set) var lastLogProbabilities: DeferredTokenLogProbabilities?
    public var evictedTokenCount: Int { base.evictedTokenCount }
    public var reasoningTokenCount: Int? { base.reasoningTokenCount }
    /// Ordinary decode steps, including lookup misses and unsupported cache topologies.
    public private(set) var fallbackTokenCount = 0
    /// Lookups that produced no usable continuation.
    public private(set) var lookupMissCount = 0
    /// Proposals the adaptive policy left unverified, as a plain step was expected to be faster.
    public private(set) var suppressedLookupCount = 0

    var cacheStorage: KVCacheStorage { base.cacheStorage }
    package var prefillCheckpoints: [PrefillCheckpoint] { base.prefillCheckpoints }
    var cache: [KVCache] { base.cache }

    /// - Parameters:
    ///   - input: Input still needing prefill, which can be a suffix of a cached prompt.
    ///     Tokens may be `[L]` or `[1, L]`.
    ///   - model: Target language model.
    ///   - cache: Optional cache to continue.
    ///   - state: Positional state associated with the cache.
    ///   - parameters: Sampling, prefill, token limit, and cache configuration.
    ///   - components: Optional logit processors and validation.
    ///   - configuration: Lookup capacity, confidence, and draft limits.
    ///   - history: Complete logical prompt when `input` contains only an uncached suffix.
    public init(
        input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
        state: LMOutput.State? = nil, parameters: GenerateParameters,
        components: GenerationComponents = .init(),
        configuration: PromptLookupConfiguration = .init(), history: [Int]? = nil
    ) throws {
        try configuration.validate()
        let plan = try parameters.kvCachePlan()
        try self.init(
            input: input, model: model,
            cacheStorage: KVCacheStorage(
                try cache ?? model.newCache(parameters: parameters), plan: plan),
            state: state, parameters: parameters, components: components,
            configuration: configuration, history: history)
    }

    package init(
        input: LMInput, model: any LanguageModel, cacheStorage: KVCacheStorage,
        state: LMOutput.State? = nil, parameters: GenerateParameters,
        components: GenerationComponents = .init(),
        configuration: PromptLookupConfiguration = .init(), history: [Int]? = nil,
        checkpointsAt checkpointPositions: [Int] = [],
        checkpointsBeforeRemainder: Bool = false
    ) throws {
        try configuration.validate()
        // VLM processors prepare `[1, L]`; LLM processors prepare `[L]`. Both are one
        // sequence. The model keeps the rank its processor produced.
        let tokens = input.text.tokens
        guard tokens.size > 0,
            tokens.ndim == 1 || (tokens.ndim == 2 && tokens.dim(0) == 1)
        else {
            throw PromptLookupError.invalidInput
        }
        self.configuration = configuration
        let base = try TokenIterator(
            input: input, model: model, cacheStorage: cacheStorage, state: state,
            parameters: parameters, components: components, checkpointsAt: checkpointPositions,
            checkpointsBeforeRemainder: checkpointsBeforeRemainder)
        self.base = base
        self.batchGreedy = parameters.temperature == 0 && base.processor == nil

        let start = Date.timeIntervalSinceReferenceDate
        self.lookup = Verification(cacheStorage, input: input).map {
            let index = PromptLookupIndex(
                capacity: configuration.contextSize, maximumOrder: configuration.maxNGramLength)
            index.append(contentsOf: history ?? input.text.tokens.asArray(Int.self))
            return (index, $0)
        }
        if configuration.adaptive, lookup != nil {
            // Drafts from longer contexts are kept more often, so each length is a kind.
            sizer = SpeculativeBlockSizer(
                maximumBlockSize: configuration.maxDraftTokens + 1,
                kinds: configuration.maxNGramLength + 1)
        }
        proposal.reserveCapacity(configuration.maxDraftTokens + 1)
        proposalOrders.reserveCapacity(configuration.maxDraftTokens + 1)
        pending.reserveCapacity(configuration.maxDraftTokens + 1)
        self.base.promptPrefillTime += Date.timeIntervalSinceReferenceDate - start
    }

    public mutating func next() -> Int? {
        guard !finished else { return nil }
        guard maxTokens.map({ tokenCount < $0 }) ?? true else {
            finish()
            return nil
        }
        if pendingIndex == pending.count {
            // Conversion may replace cache leaves and invalidate their restore points.
            if rewind.defersCompression { base.kvCachePlan.apply(to: cacheStorage) }
            pending.removeAll(keepingCapacity: true)
            pendingProbabilities.removeAll(keepingCapacity: true)
            pendingIndex = 0
            committedPending = 0
            rewind = .trim
            speculativePending = false
            autoreleasepool { advance() }
        }
        guard pendingIndex < pending.count else { return nil }
        let token = pending[pendingIndex]
        lastLogProbabilities = pendingProbabilities[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        if speculativePending { telemetry.recordGeneratedToken() }
        return token
    }

    private mutating func advance() {
        let start = sizer == nil ? nil : now()
        defer {
            if let start {
                let elapsed = start.duration(to: now())
                lastRound?.duration += elapsed
            }
        }
        let indexedCurrent = knownToken != nil
        if let knownToken { lookup?.index.append(knownToken) }
        guard let lookup, propose(indexedCurrent: indexedCurrent),
            let pass = beginPass(lookup.verification)
        else {
            // A step from a verified token waits for nothing, so it joins the round that
            // verified the token.
            if !indexedCurrent { startRound() }
            singleStep(indexedCurrent: indexedCurrent)
            compareUnverified(with: pending)
            if sizer != nil, unverified == nil, !proposal.isEmpty {
                unverified = (proposal, Array(proposalOrders.prefix(proposal.count)), 0)
            }
            return
        }
        startRound()
        let orders = Array(proposalOrders.prefix(proposal.count))
        let accepted = verify(pass, indexedCurrent: indexedCurrent)
        lastRound = (orders, accepted, .zero, !indexedCurrent)
        compareUnverified(with: pending)
    }

    /// Compares the unverified proposal with the tokens that followed it, and gives the sizer
    /// what they show once one differs or all matched. The sizer learns how often drafts would
    /// be kept without paying for rounds that would not pay.
    private mutating func compareUnverified(with tokens: [Int]) {
        guard let (drafts, orders, matched) = unverified else { return }
        var accepted = matched
        for token in tokens {
            guard token == drafts[accepted] else { break }
            accepted += 1
            guard accepted < drafts.count else { break }
        }
        if accepted < drafts.count, accepted - matched == tokens.count {
            unverified?.matched = accepted
        } else {
            sizer?.observe(drafts: orders, accepted: accepted)
            unverified = nil
        }
    }

    /// Fills ``proposal`` with the drafts to verify, and returns whether there are any. A proposal
    /// left unverified stays in ``proposal``.
    private mutating func propose(indexedCurrent: Bool) -> Bool {
        proposal.removeAll(keepingCapacity: true)
        guard let lookup else { return false }
        let remaining = maxTokens.map { $0 - tokenCount } ?? (configuration.maxDraftTokens + 1)
        let count = Swift.min(
            configuration.maxDraftTokens, remaining - 1, positionsBeforeCompression - 1)
        guard count > 0 else { return false }

        lookup.index.draft(
            maximumTokens: count + (indexedCurrent ? 0 : 1),
            minimumOrder: configuration.minNGramLength,
            minimumOccurrences: configuration.minimumOccurrences,
            minimumConfidence: configuration.minimumConfidence, into: &proposal,
            orders: &proposalOrders)
        // The async pipeline's carried token is not yet on the CPU. Skip its guess and
        // verify the remaining guesses against the actual token, without stalling the GPU.
        if !indexedCurrent && !proposal.isEmpty {
            proposal.removeFirst()
            proposalOrders.removeFirst()
        }
        guard !proposal.isEmpty else {
            lookupMissCount += 1
            return false
        }
        if let sizer {
            let drafts = sizer.blockSize(drafting: proposalOrders) - 1
            guard drafts > 0 else {
                suppressedLookupCount += 1
                return false
            }
            proposal.removeLast(proposal.count - drafts)
            proposalOrders.removeLast(proposalOrders.count - drafts)
        }
        return true
    }

    private mutating func startRound() {
        if let lastRound {
            sizer?.record(
                drafts: lastRound.orders, accepted: lastRound.accepted,
                duration: lastRound.duration, afterStep: lastRound.afterStep)
        }
        lastRound = ([], 0, .zero, false)
    }

    /// Opens a pass for the proposal, shortening it until a staged round fits.
    private mutating func beginPass(_ verification: Verification) -> Pass? {
        switch verification {
        case .staged:
            while !proposal.isEmpty {
                if let round = cacheStorage.beginRound(maximumPositions: proposal.count + 1) {
                    return .staged(round)
                }
                proposal.removeLast()
            }
            return nil
        case .replayed:
            return cacheStorage.checkpoint().map { .replayed($0, base.state) }
        }
    }

    /// Positions a round can verify before ordinary decoding would compress the cache.
    ///
    /// Ordinary decoding compresses once an uncompressed leaf's offset passes the start, so a
    /// round must not run later positions against the uncompressed entries.
    private var positionsBeforeCompression: Int {
        guard !cacheStorage.isApplicationTerminal,
            let start = base.kvCachePlan.configuration?.strategy.compressionStart
        else { return .max }
        let offsets = KVCacheTree.leaves(in: cache).compactMap { leaf -> Int? in
            guard case .simple(let simple) = leaf.kind, simple.offset <= start else { return nil }
            return simple.offset
        }
        return offsets.min().map { start + 1 - $0 } ?? .max
    }

    /// Verifies the proposal and returns the number of drafts the target kept.
    private mutating func verify(_ pass: Pass, indexedCurrent: Bool) -> Int {
        let current = base.y.tokens
        let input = LMInput.Text(tokens: concatenated([current, MLXArray(proposal)]))
        let result: LMOutput
        switch pass {
        case .staged(let round):
            result = base.model(input[text: .newAxis], cache: round.caches, state: base.state)
        case .replayed:
            result = base.model(input[text: .newAxis], cache: cache, state: base.state)
            cacheStorage.commitProcessedTokens(proposal.count + 1)
        }
        base.state = result.state
        let accepted: Int
        let correction: Int
        pendingProbabilities.append(base.deferredLogProbabilities)
        if batchGreedy {
            let tokens = argMax(result.logits.squeezed(axis: 0), axis: -1)
            eval(tokens, current)
            let values = tokens.asArray(Int.self)
            let count = zip(values, proposal).prefix { $0 == $1 }.count
            pending.append(current.item(Int.self))
            pending += values.prefix(count)
            accepted = count
            correction = values[count]
            let rows = DeferredTokenLogProbabilities.recording(
                [tokens[...count]], from: [result.logits[0, ...count, 0...]],
                topK: base.logProbabilityTopK)
            pendingProbabilities += (0 ..< count).map { rows.isEmpty ? nil : rows[$0] }
            base.deferredLogProbabilities = rows.last
        } else {
            eval(result.logits, current)
            pending.append(current.item(Int.self))
            var count = 0
            var final = 0
            for position in 0 ... proposal.count {
                let logits = result.logits[0..., position ... position, 0...]
                let sampled = base.convertToToken(logits: logits)
                eval(sampled)
                final = sampled.item(Int.self)
                guard position < proposal.count, final == proposal[position] else { break }
                pending.append(final)
                pendingProbabilities.append(base.deferredLogProbabilities)
                count += 1
            }
            accepted = count
            correction = final
        }

        if !indexedCurrent { lookup?.index.append(pending[0]) }
        for token in pending.dropFirst() { lookup?.index.append(token) }
        base.y = .init(tokens: MLXArray([correction]))
        knownToken = correction
        switch pass {
        case .staged(let round):
            cacheStorage.commit(round, retaining: accepted + 1)
            rewind = .round
        case .replayed(let checkpoint, let state) where accepted == proposal.count:
            rewind = .replay(checkpoint, pending, state)
        case .replayed(let checkpoint, let state):
            // The replay reads the correction too, so it is also the step that follows it.
            pending.append(correction)
            pendingProbabilities.append(base.deferredLogProbabilities)
            lookup?.index.append(correction)
            let output = replay(pending[...], from: checkpoint, state: state)
            base.y = .init(tokens: base.convertToToken(logits: output.logits))
            knownToken = nil
            rewind = .replay(checkpoint, pending, state)
        }
        committedPending = pending.count
        speculativePending = true
        telemetry.recordRound(
            drafted: proposal.count, accepted: accepted, targetVerified: proposal.count + 1,
            draftModelCalls: 0)
        asyncEval([base.y.tokens] + cache.flatMap { $0.state })
        if tokenCount == 0 || tokenCount - lastMemoryClear >= 256 {
            MLX.Memory.clearCache()
            lastMemoryClear = tokenCount
        }
        return accepted
    }

    private mutating func singleStep(indexedCurrent: Bool) {
        base.tokenCount = tokenCount
        guard let token = base.next() else { return }
        if tokenCount % 256 == 0 { lastMemoryClear = tokenCount }
        if !indexedCurrent { lookup?.index.append(token) }
        knownToken = nil
        pending.append(token)
        pendingProbabilities.append(base.lastLogProbabilities)
        committedPending = 1
        fallbackTokenCount += 1
    }

    /// Ends generation and removes verified tokens that ``next()`` has not returned from the
    /// cache, so the cache holds exactly the prompt and the returned tokens.
    ///
    /// Call it on the iterator value you advanced before you reuse its cache after stopping
    /// early. Later calls to ``next()`` return `nil`, and further calls have no effect.
    /// Streaming generation and ``ChatSession`` call it for you.
    public mutating func finish() {
        guard !finished else { return }
        finished = true
        let lookahead = committedPending - Swift.min(pendingIndex, committedPending)
        if lookahead > 0 {
            switch rewind {
            case .trim:
                cacheStorage.trim(lookahead)
            case .round:
                cacheStorage.rewindLastRound(lookahead)
            case .replay(let checkpoint, let tokens, let state):
                replay(tokens.dropLast(lookahead), from: checkpoint, state: state)
            }
            committedPending -= lookahead
        }
        // Nothing rewinds after this, so do not keep sliding-window snapshots alive.
        cacheStorage.discardLastRound()
        base.kvCachePlan.apply(to: cacheStorage)
        base.finalizeGeneration()
    }

    /// Returns the cache to `checkpoint` and runs `tokens` through the model again, so that
    /// recurrent state holds them and nothing the target rejected after them.
    ///
    /// - Returns: The logits after the last token. Unread logits cost nothing, as MLX evaluates
    ///   only what is read.
    @discardableResult
    private mutating func replay(
        _ tokens: ArraySlice<Int>, from checkpoint: KVCacheStorage.Checkpoint,
        state: LMOutput.State?
    ) -> LMOutput {
        let restored = cacheStorage.restore(checkpoint)
        precondition(restored, "a verification checkpoint must restore the cache it saved")
        let input = LMInput.Text(tokens: MLXArray(Array(tokens)))
        let output = base.model.nextTokenLogits(input[text: .newAxis], cache: cache, state: state)
        cacheStorage.commitProcessedTokens(tokens.count)
        base.state = output.state
        return output
    }

    public mutating func recordEmittedToken(_ token: Int) {
        base.recordEmittedToken(token)
    }

    public mutating func discardGeneratedToken() {
        // The token collector retains stop tokens even when the text stream suppresses them.
        if speculativePending { telemetry.discardGeneratedToken() }
    }
}

extension PromptLookupTokenIterator {
    /// How a verification pass keeps only the prefix of the proposal the target accepts.
    private enum Verification {
        /// Every leaf is attention: the pass writes a staged round and commits the prefix.
        case staged
        /// Recurrent state cannot drop positions: the pass starts from a checkpoint, and a
        /// rejection returns there and replays the accepted prefix.
        case replayed

        /// The verification `storage` supports for text `input`, or `nil` when it supports none.
        init?(_ storage: KVCacheStorage, input: LMInput) {
            guard input.image == nil, input.video == nil, input.audio == nil else { return nil }
            let leaves = KVCacheTree.leaves(in: storage.cache)
            if !leaves.isEmpty, leaves.count == storage.cache.count,
                leaves.allSatisfy({ $0.path.count == 1 && $0.isAttentionCache })
            {
                self = .staged
            } else if storage.canCheckpoint {
                self = .replayed
            } else {
                return nil
            }
        }
    }

    /// A verification pass in flight.
    private enum Pass {
        case staged(KVCacheRound)
        /// The cache and model state from before the pass.
        case replayed(KVCacheStorage.Checkpoint, LMOutput.State?)
    }

    /// How ``finish()`` takes back verified tokens that ``next()`` has not returned.
    private enum Rewind {
        /// Ordinary steps, which a trim undoes.
        case trim
        /// A staged round, which the storage's record of its commit undoes.
        case round
        /// A replayed pass: its checkpoint, the tokens it kept and the model state before it.
        case replay(KVCacheStorage.Checkpoint, [Int], LMOutput.State?)

        /// Whether cache compression waits until the pass's tokens are returned, because
        /// converting a leaf invalidates what undoes the pass.
        var defersCompression: Bool {
            if case .trim = self { false } else { true }
        }
    }
}

extension PromptLookupTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        finish()
    }
}

func makeTokenIterator(
    input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
    state: LMOutput.State? = nil, parameters: GenerateParameters,
    components: GenerationComponents = .init()
) throws -> any TokenIteratorProtocol {
    let plan = try parameters.kvCachePlan()
    return try makeTokenIterator(
        input: input, model: model,
        cacheStorage: KVCacheStorage(
            try cache ?? model.newCache(parameters: parameters), plan: plan),
        state: state, parameters: parameters, components: components
    ).iterator
}

func makeTokenIterator(
    input: LMInput, model: any LanguageModel, cacheStorage: KVCacheStorage,
    state: LMOutput.State? = nil, parameters: GenerateParameters,
    components: GenerationComponents = .init(), history: [Int]? = nil,
    checkpointsAt checkpointPositions: [Int] = [],
    checkpointsBeforeRemainder: Bool = false
) throws -> (iterator: any TokenIteratorProtocol, checkpoints: [PrefillCheckpoint]) {
    if let configuration = parameters.promptLookup {
        let iterator = try PromptLookupTokenIterator(
            input: input, model: model, cacheStorage: cacheStorage, state: state,
            parameters: parameters, components: components, configuration: configuration,
            history: history, checkpointsAt: checkpointPositions,
            checkpointsBeforeRemainder: checkpointsBeforeRemainder)
        return (iterator, iterator.prefillCheckpoints)
    }
    let iterator = try TokenIterator(
        input: input, model: model, cacheStorage: cacheStorage, state: state,
        parameters: parameters, components: components, checkpointsAt: checkpointPositions,
        checkpointsBeforeRemainder: checkpointsBeforeRemainder)
    return (iterator, iterator.prefillCheckpoints)
}
