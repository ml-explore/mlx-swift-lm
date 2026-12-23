// Copyright © 2025 Apple Inc.

import Foundation
import MLX

#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Validation failures for speculative-decoding configuration.
public enum SpeculativeDecodingConfigurationError: Error, Sendable, Equatable, LocalizedError {
    case invalidMTPBlockSize(Int)

    public var errorDescription: String? {
        switch self {
        case .invalidMTPBlockSize(let value):
            "MTP verification block size must be at least 2; received \(value)."
        }
    }
}

/// Configuration for speculative decoding in a `ChatSession`.
///
/// Speculative decoding uses a small draft model to propose candidate tokens
/// that the main model then verifies in a single forward pass, providing a
/// speedup with no quality degradation when both models fit comfortably in memory.
///
/// Both models must share the same tokenizer vocabulary.
///
/// Example usage:
/// ```swift
/// let main  = try await LLMModelFactory.shared.loadContainer(configuration: mainConfig)
/// let draft = try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
///
/// let session = ChatSession(
///     main,
///     speculativeDecoding: SpeculativeDecodingConfig(draftModel: draft, numDraftTokens: 5)
/// )
/// ```
///
/// To avoid loading a draft model that would exceed a memory policy, pass a
/// byte estimate and a loader closure:
///
/// ```swift
/// let session = ChatSession(
///     main,
///     speculativeDecoding: SpeculativeDecodingConfig(
///         draftModelBytes: estimatedDraftBytes,
///         memoryPolicy: .recommendedWorkingSet
///     ) {
///         try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
///     }
/// )
/// ```
public struct SpeculativeDecodingConfig: Sendable {

    package enum DraftModelSource: Sendable {
        case loaded(ModelContainer)
        case deferred(bytes: Int, @Sendable () async throws -> ModelContainer)
    }

    package enum Strategy: Sendable {
        case draftModel(DraftModelSource)
        case mtp(MTPDrafterContainer, blockSize: Int, sizing: MTPBlockSizing)
    }

    package let strategy: Strategy

    /// The lightweight model used to propose candidate tokens, when it was provided eagerly.
    ///
    /// Configurations initialized with a loader closure return `nil` because the
    /// draft model is loaded asynchronously by ``ChatSession`` only when speculation
    /// is admitted by the memory policy. MTP configurations also return `nil`
    /// because their drafter uses ``MTPDrafterContainer`` instead.
    public var draftModel: ModelContainer? {
        if case .draftModel(.loaded(let draftModel)) = strategy {
            return draftModel
        }
        return nil
    }

    /// Number of candidate tokens proposed per verification cycle.
    ///
    /// The draft-model initializers default to 5. For MTP configurations this
    /// is `blockSize - 1`, because the verification block also includes the
    /// target model's current token.
    public let numDraftTokens: Int

    /// Optional memory policy used to decide whether auxiliary-model speculation should run.
    /// Pass `.recommendedWorkingSet` to fall back to regular generation when
    /// the combined main and draft model parameters exceed the recommended
    /// working set.
    public let memoryPolicy: SpeculativeDecodingMemoryPolicy?

    public init(
        draftModel: ModelContainer,
        numDraftTokens: Int = 5,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil
    ) {
        self.strategy = .draftModel(.loaded(draftModel))
        self.numDraftTokens = numDraftTokens
        self.memoryPolicy = memoryPolicy
    }

    /// Initialize speculative decoding with a draft model loader.
    ///
    /// When a memory policy is present, `draftModelBytes` lets `ChatSession`
    /// decide whether to use speculative decoding before it loads the draft
    /// model. This is the preferred initializer when the draft model may not fit
    /// comfortably beside the main model.
    ///
    /// - Parameters:
    ///   - draftModelBytes: estimated resident parameter bytes for the draft model
    ///   - numDraftTokens: number of tokens proposed by the draft model per verification cycle
    ///   - memoryPolicy: optional memory policy used before loading the draft model
    ///   - loadDraftModel: closure that loads the draft model only if speculation is admitted
    public init(
        draftModelBytes: Int,
        numDraftTokens: Int = 5,
        memoryPolicy: SpeculativeDecodingMemoryPolicy? = nil,
        loadDraftModel: @escaping @Sendable () async throws -> ModelContainer
    ) {
        self.strategy = .draftModel(
            .deferred(bytes: max(0, draftModelBytes), loadDraftModel))
        self.numDraftTokens = numDraftTokens
        self.memoryPolicy = memoryPolicy
    }

    /// Initialize speculative decoding with an MTP drafter.
    ///
    /// - Parameters:
    ///   - mtpDrafter: drafter that proposes `blockSize - 1` tokens per verification cycle
    ///   - blockSize: total number of tokens in each verification block, or the largest block
    ///     when `blockSizing` is ``MTPBlockSizing/adaptive``
    ///   - blockSizing: whether every round verifies `blockSize` tokens, or the block expected
    ///     to emit tokens fastest
    /// - Throws: ``SpeculativeDecodingConfigurationError/invalidMTPBlockSize(_:)``
    ///   when `blockSize` is smaller than 2.
    public init(
        mtpDrafter: MTPDrafterContainer,
        blockSize: Int = 2,
        blockSizing: MTPBlockSizing = .fixed
    ) throws {
        guard blockSize >= 2 else {
            throw SpeculativeDecodingConfigurationError.invalidMTPBlockSize(blockSize)
        }

        self.strategy = .mtp(mtpDrafter, blockSize: blockSize, sizing: blockSizing)
        self.numDraftTokens = blockSize - 1
        self.memoryPolicy = nil
    }

    package var estimatedDraftModelBytes: Int? {
        guard case .draftModel(.deferred(let bytes, _)) = strategy else {
            return nil
        }
        return bytes
    }

    package func loadDraftModel() async throws -> ModelContainer {
        guard case .draftModel(let source) = strategy else {
            preconditionFailure("MTP speculation does not use a draft ModelContainer")
        }

        switch source {
        case .loaded(let draftModel):
            return draftModel
        case .deferred(_, let load):
            return try await load()
        }
    }
}

/// Simplified API for multi-turn conversations with LLMs and VLMs.
///
/// For example:
///
/// ```swift
/// let modelContainer = try await loadModelContainer(id: "mlx-community/Qwen3-4B-4bit")
/// let session = ChatSession(modelContainer)
/// print(try await session.respond(to: "What are two things to see in San Francisco?"))
/// print(try await session.respond(to: "How about a great place to eat?"))
/// ```
///
/// To enable speculative decoding for faster generation, pass a `SpeculativeDecodingConfig`:
///
/// ```swift
/// let draft = try await LLMModelFactory.shared.loadContainer(configuration: draftConfig)
/// let session = ChatSession(
///     modelContainer,
///     speculativeDecoding: SpeculativeDecodingConfig(draftModel: draft)
/// )
/// ```
///
/// - Note: `ChatSession` is not thread-safe. Each session should be used from a single
///   task/thread at a time. The underlying `ModelContainer` handles thread safety for
///   model operations.
/// - Note: A session retains its structured transcript, including referenced media,
///   until ``clear()`` is called. Long-running VLM sessions should clear or replace
///   the session when that retained context is no longer needed.
public final class ChatSession {

    private struct Conversation {
        var messages: [Chat.Message]
        // Do not repeatedly rebuild the transcript after an MTP attempt fails.
        var allowsMTPRecovery = true
        /// Exact tokens represented by the main KV cache when its count
        /// matches the model-cache progress. An empty value paired with
        /// nonzero progress is an invalidated ledger and forces a rebuild.
        var cachedTokens: [Int]

        /// Tokens returned by the previous generation but not yet represented
        /// by `cachedTokens`. This is normally empty; a speculative round can
        /// leave its final verifier sample here.
        var uncommittedTokens: [Int] = []

        /// `false` after ``ChatSession/fork(history:)`` or
        /// ``ChatSession/PromptCache/attach(_:)`` pairs the cache with a
        /// transcript it was not built from. Until the next prompt is reconciled,
        /// only an exact token match can reuse it.
        var transcriptBuiltCache = true

        /// Prefixes of `cachedTokens` and the prefill state that represents them, kept for a
        /// later prompt that rewrites what followed and diverges past where a trim reaches.
        var checkpoints = Checkpoints()

        struct Checkpoint {
            let tokens: [Int]
            let prefill: PrefillCheckpoint
        }

        /// The places a later prompt rewrites from.
        struct Checkpoints {
            /// After the instructions and the tools. Every prompt with the same instructions and
            /// tools starts here, so a fork that starts another conversation resumes from it.
            var preamble: Checkpoint?
            /// Before the reply to the last user message. A template that drops past reasoning
            /// rewrites from here on the next user turn.
            var turn: Checkpoint?
            /// Before the latest reply to tool results. A template can render that reply's call
            /// differently from how the model wrote it, so the next tool step rewrites from here.
            var step: Checkpoint?

            var all: [Checkpoint] { [preamble, turn, step].compactMap { $0 } }

            func copy(from source: KVCacheStorage, to destination: KVCacheStorage) -> Checkpoints {
                func copy(_ checkpoint: Checkpoint) -> Checkpoint {
                    Checkpoint(
                        tokens: checkpoint.tokens,
                        prefill: PrefillCheckpoint(
                            cache: source.copyCheckpoint(checkpoint.prefill.cache, to: destination),
                            state: checkpoint.prefill.state))
                }
                return Checkpoints(
                    preamble: preamble.map(copy), turn: turn.map(copy), step: step.map(copy))
            }

            /// Move the turn checkpoint only when a later fork saves at least as many
            /// tokens as an earlier fork would have to replay from the preamble.
            func shouldCheckpointAppend(_ count: Int, promptLength: Int) -> Bool {
                guard count >= PrefillParameters.defaultStepSize, let turn else { return false }
                let replay = turn.tokens.count - (preamble?.tokens.count ?? 0)
                return promptLength - turn.tokens.count >= replay
            }

            /// The longest checkpoint that `tokens` starts with and leaves a token to sample from.
            func longest(prefixing tokens: [Int]) -> Checkpoint? {
                all.filter { $0.tokens.count < tokens.count && tokens.starts(with: $0.tokens) }
                    .max { $0.tokens.count < $1.tokens.count }
            }

            /// The checkpoint matching `length` that `tokens` starts with.
            func checkpoint(prefixing tokens: [Int], length: Int) -> Checkpoint? {
                all.first { $0.tokens.count == length && tokens.starts(with: $0.tokens) }
            }

            /// Drops each checkpoint that `tokens` no longer starts with.
            mutating func keep(prefixing tokens: [Int]) {
                if let preamble, !tokens.starts(with: preamble.tokens) { self.preamble = nil }
                if let turn, !tokens.starts(with: turn.tokens) { self.turn = nil }
                if let step, !tokens.starts(with: step.tokens) { self.step = nil }
            }

            /// Records `checkpoint` before the reply to a `role` message. A user turn starts
            /// over, so it also drops the step checkpoint of the turn before it.
            mutating func record(_ checkpoint: Checkpoint, answering role: Chat.Message.Role) {
                if role == .tool {
                    step = checkpoint
                } else {
                    turn = checkpoint
                    step = nil
                }
            }
        }

        @discardableResult
        mutating func record(
            _ assistant: AssistantGeneration,
            generatedTokens: [Int],
            processedTokenCount: Int
        ) -> Bool {
            guard assistant.shouldRecord else {
                // A cancelled or semantically empty generation has no
                // assistant turn to replay. Its cache may nevertheless
                // contain generated or lookahead tokens, so invalidate
                // the ledger and rebuild from the retained messages.
                cachedTokens.removeAll()
                uncommittedTokens.removeAll()
                checkpoints = .init()
                return false
            }

            let cachedTokenCount = cachedTokens.count
            if processedTokenCount >= cachedTokenCount,
                processedTokenCount - cachedTokenCount <= generatedTokens.count
            {
                let committedGeneratedTokenCount = processedTokenCount - cachedTokenCount
                cachedTokens.append(
                    contentsOf: generatedTokens.prefix(committedGeneratedTokenCount))
                uncommittedTokens = Array(
                    generatedTokens.dropFirst(committedGeneratedTokenCount))
            } else {
                // The iterator/cache relationship could not be proven
                // (for example, a speculative iterator retained
                // un-emitted lookahead).
                cachedTokens.removeAll()
                uncommittedTokens.removeAll()
                checkpoints = .init()
            }

            // A turn that produced only reasoning appends an empty assistant message.
            // That is deliberate: it keeps user/assistant alternation for strict
            // templates and keeps the user's turn in the transcript.
            var message = Chat.Message.assistant(
                assistant.content,
                toolCalls: assistant.toolCalls.isEmpty ? nil : assistant.toolCalls)
            message.prefilledReasoningStartDelimiter = assistant.prefilledReasoningStartDelimiter
            message.reasoning =
                assistant.finishedReasoning.isEmpty ? nil : assistant.finishedReasoning
            messages.append(message)
            return true
        }

        /// Prefills the tokens of a tool-result prompt that the next result cannot change.
        ///
        /// It renders the transcript with `results`, and again with a placeholder for
        /// the result of the next call, and prefills the tokens both renders share. It
        /// decides as a response does, so the response that follows only appends. Media
        /// skips it, and so do results that answer every call.
        ///
        /// - Parameter render: renders messages that follow the leading messages.
        /// - Returns: the number of tokens prefilled.
        @discardableResult
        mutating func prefill(
            _ results: [Chat.Message],
            into cache: KVCacheStorage, state: inout LMOutput.State?,
            model: any LanguageModel, parameters: PrefillParameters,
            policy: PromptCacheReusePolicy, format: ToolCallFormat?,
            render: ([Chat.Message]) async throws -> LMInput
        ) async throws -> Int {
            let messages = self.messages + results
            guard let calls = self.messages.last?.tool?.calls,
                results.count < calls.count,
                !messages.contains(where: {
                    !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
                })
            else { return 0 }

            let next = calls[results.count]
            let withResults = try await render(messages)
            // Not empty: a template can skip an empty message.
            let withNext = try await render(
                messages + [.tool("pending", id: next.id, name: next.function.name)])
            guard withResults.text.mask == nil, withNext.text.mask == nil else { return 0 }
            let stable = zip(
                withResults.text.tokens.asArray(Int.self), withNext.text.tokens.asArray(Int.self)
            ).prefix { $0 == $1 }.map(\.0)

            let pipelineStage = (model as? any PipelineParallelModel)?.pipelineStage
            let localCheckpoint = checkpoints.longest(prefixing: stable)
            let localMaxTrimCount = cache.cache.map(\.maxTrimCount).min() ?? 0
            let (syncedMaxTrimCount, syncedCheckpointLength) = ChatSession.coordinatedCacheLimits(
                stage: pipelineStage,
                maxTrimCount: localMaxTrimCount,
                checkpointLength: localCheckpoint?.tokens.count)
            let decision = policy.decide(
                turn: PromptCacheTurn(
                    promptTokens: stable,
                    carriesModelState: state != nil,
                    isToolResultContinuation: transcriptBuiltCache,
                    previousGenerationUncommittedTokens: uncommittedTokens,
                    structuredToolCallCount: format?.promptCacheStructuredToolCallCount(
                        in: messages)),
                cache: PromptCacheState(
                    cachedTokens: cachedTokens,
                    processedTokenCount: cache.processedTokenCount,
                    mainCacheIsAligned: cache.processedTokenCount == cachedTokens.count,
                    maxTrimCount: syncedMaxTrimCount,
                    checkpointLength: syncedCheckpointLength))

            let start: Int
            switch decision {
            // A protocol rule keeps tokens the render cannot reproduce. The response
            // could not extend a cache prefilled past them.
            case .appendSuffix(let suffixStart, let represented) where represented == stable:
                start = suffixStart
            case .trimToCommonPrefix(let length, let trimCount):
                let trimmed =
                    cache.trim(trimCount) == trimCount && cache.processedTokenCount == length
                guard pipelineStage?.allTrue(trimmed) ?? trimmed else {
                    // A partial trim leaves no ledger; the response rebuilds.
                    cachedTokens.removeAll()
                    return 0
                }
                start = length
            case .restoreCheckpoint(let length):
                let checkpoint = checkpoints.checkpoint(prefixing: stable, length: length)
                let restored =
                    checkpoint.map {
                        cachedTokens.starts(with: $0.tokens) && cache.restore($0.prefill.cache)
                    } ?? false
                guard pipelineStage?.allTrue(restored) ?? restored, let checkpoint else {
                    cachedTokens.removeAll()
                    return 0
                }
                state = checkpoint.prefill.state
                start = length
            default:
                return 0
            }
            cachedTokens = Array(stable.prefix(start))
            uncommittedTokens.removeAll()
            checkpoints.keep(prefixing: cachedTokens)

            // If the next result changes these tokens after all, the response must be
            // able to return to `start`: to a checkpoint, or by a trim, which does not
            // return carried model state.
            let suffix = Array(stable[start...])
            let canRewind =
                checkpoints.longest(prefixing: stable) != nil
                || (state == nil
                    && cache.cache.allSatisfy { $0.isTrimmable(after: suffix.count) })
            guard !suffix.isEmpty, pipelineStage?.allTrue(canRewind) ?? canRewind else {
                return 0
            }

            // Each piece writes all of its tokens or none, and returns the state that follows
            // them, so cancelling between pieces keeps exactly the pieces that finished.
            var parameters = parameters
            parameters.progress = nil
            parameters.checksCancellation = false
            let pieceLength = parameters.chunkLength(forChunking: suffix.count) ?? suffix.count
            var end = start
            while end < stable.count {
                try Task.checkCancellation()
                let piece = Array(stable[end ..< min(end + pieceLength, stable.count)])
                cachedTokens.removeAll()
                state = try model.prefill(
                    LMInput(tokens: MLXArray(piece)), into: cache, state: state,
                    parameters: parameters)
                eval(cache.cache)
                end += piece.count
                cachedTokens = Array(stable.prefix(end))
            }
            return suffix.count
        }
    }

    private struct AssistantGeneration {
        var prefilledReasoningStartDelimiter: String? = nil
        var content = ""
        var toolCalls: [ToolCall] = []
        var rejectedToolCalls: [RejectedToolCall] = []
        var stopReason: GenerateStopReason?
        var wasTerminatedByConsumer = false

        /// Whether any `.reasoning` arrived.
        ///
        /// Reasoning stays out of ``content``. It is tracked so a turn that produced
        /// only thinking, such as one that hit `maxTokens` mid-thought, is not mistaken
        /// for an empty generation and rolled back along with the user's message.
        var producedReasoning = false

        /// Reasoning the model finished: an answer or a tool call followed it, or the
        /// step ended at a safe point. Recorded beside the message for templates that
        /// replay it.
        var finishedReasoning = ""

        /// Reasoning with nothing after it yet. A turn that ends here was cut off
        /// mid-thought, and replaying it would present the thought as complete.
        var openReasoning = ""

        var shouldRecord: Bool {
            (!content.isEmpty || !toolCalls.isEmpty || producedReasoning)
                && rejectedToolCalls.isEmpty
                && !wasTerminatedByConsumer
                && stopReason != .cancelled
        }

        mutating func consume(_ item: Generation) {
            // A step that ends at a safe point stops where its cache does, so its thought is
            // complete as far as the cache goes. Recording it lets the next step continue.
            if item.chunk != nil || item.toolCall != nil
                || item.info?.stopReason.isSafePoint == true
            {
                finishedReasoning += openReasoning
                openReasoning = ""
            }
            if let chunk = item.chunk {
                content += chunk
            }
            if let reasoning = item.reasoning {
                producedReasoning = true
                openReasoning += reasoning
            }
            if let toolCall = item.toolCall {
                toolCalls.append(toolCall)
            }
            if let rejection = item.rejectedToolCall {
                rejectedToolCalls.append(rejection)
            }
            if let info = item.info {
                stopReason = info.stopReason
            }
        }
    }

    /// All mutable continuation state for one realized model cache.
    ///
    /// `KVCacheStorage` provides shared ownership of the cache array because
    /// dynamic compression replaces array elements. Conversation state lives
    /// at the same boundary so cache progress and its exact token ledger cannot
    /// be accidentally separated when the session is carried across turns.
    private struct RealizedCache {
        let main: KVCacheStorage
        var draft: KVCacheStorage?
        var state: LMOutput.State?
        var mtpDrafterContinuation: MTPDrafterContinuation?
        var conversation: Conversation?

        init(
            cache: consuming [KVCache],
            draft: consuming [KVCache]? = nil,
            state: LMOutput.State? = nil,
            mtpDrafterContinuation: MTPDrafterContinuation? = nil,
            conversation: Conversation? = nil,
            plan: KVCachePlan
        ) {
            self.main = KVCacheStorage(cache, plan: plan)
            self.draft = draft.map { KVCacheStorage($0, plan: plan) }
            self.state = state
            self.mtpDrafterContinuation = mtpDrafterContinuation
            self.conversation = conversation
        }

        init(
            main: KVCacheStorage,
            draft: KVCacheStorage? = nil,
            state: LMOutput.State? = nil,
            mtpDrafterContinuation: MTPDrafterContinuation? = nil,
            conversation: Conversation? = nil
        ) {
            self.main = main
            self.draft = draft
            self.state = state
            self.mtpDrafterContinuation = mtpDrafterContinuation
            self.conversation = conversation
        }

        func requirePlan(_ requested: KVCachePlan) throws {
            guard main.plan == requested,
                draft.map({ $0.plan == requested }) ?? true
            else {
                throw ChatSessionError.kvCacheConfigurationChanged(
                    previous: main.plan.configuration,
                    requested: requested.configuration)
            }
        }

        /// A copy that shares no mutable state with this cache.
        func copy() -> RealizedCache {
            let mtpContinuation = mtpDrafterContinuation.map { continuation in
                var copied = continuation
                copied.state.cache = continuation.state.cache.map { $0.copy() }
                return copied
            }
            let copiedMain = main.copy()
            var conversation = conversation
            if let checkpoints = conversation?.checkpoints {
                conversation?.checkpoints = checkpoints.copy(from: main, to: copiedMain)
            }
            return RealizedCache(
                main: copiedMain, draft: draft?.copy(), state: state,
                mtpDrafterContinuation: mtpContinuation, conversation: conversation)
        }

        /// The tokens the main cache holds, or `nil` when the ledger cannot vouch for them.
        ///
        /// A cache restored without its transcript has no ledger, and an invalidated ledger is
        /// empty while the cache still holds tokens.
        var representedTokens: [Int]? {
            guard let conversation,
                conversation.cachedTokens.count == main.processedTokenCount
            else { return nil }
            return conversation.cachedTokens
        }
    }

    /// What a step had when its prefill began, so a step that stops before it records can
    /// return there: a cancelled prefill keeps neither its writes nor anything that tracks them.
    private struct PrefillStart {
        let main: KVCacheStorage
        let mainCheckpoint: KVCacheStorage.Checkpoint
        let draft: (storage: KVCacheStorage, checkpoint: KVCacheStorage.Checkpoint)?
        let state: LMOutput.State?
        let mtpDrafterContinuation: MTPDrafterContinuation?
        /// The tokens the main cache holds, for a session with a transcript.
        let cachedTokens: [Int]?
        let allowsMTPRecovery: Bool?
    }

    private enum CacheContent {
        /// `state` is the per-call model state (e.g. M-RoPE rope deltas)
        /// from the last prefill against this cache. It must survive across
        /// turns: without it, a model that anchors positions on carried
        /// state re-derives them from a cold start on the next turn.
        case empty
        case kvcache(RealizedCache)
        case history([Chat.Message])
        /// A raw cache a stopped prefill left unusable, with no transcript to rebuild it from.
        case invalidated

        var isRealized: Bool {
            if case .kvcache = self { true } else { false }
        }

        /// A copy that shares no mutable state with this cache.
        func copy() -> CacheContent {
            guard case .kvcache(let stored) = self else { return self }
            return .kvcache(stored.copy())
        }

        /// A copy of this cache paired with `history`, a transcript it was not built from.
        ///
        /// Equal tokens prove equal cache contents only for text: a media
        /// placeholder renders the same tokens for different pixels. A
        /// transcript with media on either side therefore starts cold, and
        /// nothing is copied.
        func replacingTranscript(with history: [Chat.Message]) -> CacheContent {
            guard case .kvcache(let stored) = self,
                let conversation = stored.conversation,
                !conversation.messages.carriesMedia, !history.carriesMedia
            else {
                return .history(history)
            }
            var copied = stored.copy()
            copied.conversation?.messages = history
            copied.conversation?.transcriptBuiltCache = false
            return .kvcache(copied)
        }

        /// The conversation this cache holds, or `nil` when it holds none or continues a fragment.
        var transcript: [Chat.Message]? {
            switch self {
            case .empty, .invalidated: nil
            case .history(let history): history
            case .kvcache(let stored): stored.conversation?.messages
            }
        }

        /// Moves the realized cache out and keeps its conversation.
        mutating func detach() -> PromptCacheSnapshot? {
            guard case .kvcache(let stored) = self else { return nil }
            self = stored.conversation.map { .history($0.messages) } ?? .empty
            return PromptCacheSnapshot(
                cache: stored.main.cache, state: stored.state, tokens: stored.representedTokens)
        }

        /// A copy of the cache as it stood at the checkpoint `place` selects, or `nil` when the
        /// session kept no checkpoint there. The cache itself is untouched.
        func snapshot(
            at place: KeyPath<Conversation.Checkpoints, Conversation.Checkpoint?>
        ) -> PromptCacheSnapshot? {
            guard case .kvcache(let stored) = self,
                stored.conversation?.checkpoints[keyPath: place] != nil
            else { return nil }
            let copy = stored.copy()
            guard let checkpoint = copy.conversation?.checkpoints[keyPath: place],
                copy.main.restore(checkpoint.prefill.cache),
                copy.main.processedTokenCount == checkpoint.tokens.count
            else { return nil }
            return PromptCacheSnapshot(
                cache: copy.main.cache, state: checkpoint.prefill.state, tokens: checkpoint.tokens)
        }

        /// `promptCache` paired with `transcript`, a conversation it was not built from.
        ///
        /// The pairing follows ``replacingTranscript(with:)``: the cache is reused only as far as
        /// the rendered prompt reproduces its tokens, and a transcript with media starts cold.
        /// Without tokens there is nothing to match, so the cache continues as a fragment, which
        /// only a session holding no transcript can do.
        static func adopting(
            _ promptCache: consuming PromptCacheSnapshot,
            transcript: [Chat.Message]?,
            plan: KVCachePlan
        ) throws -> CacheContent {
            let cache = try plan.validated(promptCache.cache)
            // Each response uses the cache on another thread.
            eval(cache)
            guard let tokens = promptCache.tokens else {
                guard transcript?.isEmpty ?? true else {
                    throw KVCacheError(
                        message: "A prompt cache without tokens cannot resume a transcript")
                }
                return .kvcache(.init(cache: cache, state: promptCache.state, plan: plan))
            }

            // Equal placeholder tokens cannot prove equal media; a text transcript renders none.
            let transcript = transcript ?? []
            guard !transcript.carriesMedia else { return .history(transcript) }

            let main = KVCacheStorage(cache, plan: plan, processedTokenCount: tokens.count)
            guard main.nativeAttentionOffsetsAreAligned else {
                throw KVCacheError(
                    message: "Prompt cache tokens do not match the positions its cache holds")
            }
            var conversation = Conversation(messages: transcript, cachedTokens: tokens)
            conversation.transcriptBuiltCache = false
            return .kvcache(.init(main: main, state: promptCache.state, conversation: conversation))
        }
    }

    private let model: ModelContainer
    public var instructions: String?
    private let steeringRequests = SessionSteering()
    private let cacheContent: SerialAccessContainer<CacheContent>
    private let loadedDraftModel: SerialAccessContainer<ModelContainer?>
    public var processing: UserInput.Processing
    public var generateParameters: GenerateParameters

    /// Optional behavioral components (e.g. a custom ``LogitProcessor``) applied
    /// on each generation. The `logitProcessorFactory` is invoked fresh for
    /// every ``respond(to:role:images:videos:audios:)`` so stateful processors
    /// do not leak state across turns.
    public var components: GenerationComponents

    public var additionalContext: [String: any Sendable]?
    public var tools: [ToolSpec]?

    /// Optional automatic dispatcher for accepted tool calls.
    ///
    /// Automatic dispatch is fail-closed: only calls naming a function declared
    /// in ``tools`` can reach this callback. If `tools` is `nil` or empty, every
    /// tool-call-shaped model output is rejected without invoking the callback.
    ///
    /// ``ToolCallPolicy/dispatch`` in ``generateParameters`` sets when and how
    /// the calls run. See <doc:tool-dispatch>.
    public var toolDispatch: (@Sendable (ToolCall) async throws -> String)?

    /// Speculative decoding configuration, nil if disabled.
    public let speculativeDecoding: SpeculativeDecodingConfig?

    /// Unified KV / recurrent-cache status for this session.
    ///
    /// If the session owns a realized cache, this reports its actual request,
    /// topology, strategy state, and progress. Otherwise it reports the cache
    /// planned by the current ``generateParameters``.
    public nonisolated(nonsending) func cacheStatus() async throws -> KVCacheStatus {
        let parameters = generateParameters
        if let realized = await cacheContent.read({ cache -> KVCacheStatus? in
            guard case .kvcache(let stored) = cache else { return nil }
            return KVCacheStatus(
                cache: stored.main.cache,
                plan: stored.main.plan,
                phase: .realized,
                processedTokenCount: stored.main.processedTokenCount,
                checkpoint: stored.conversation.flatMap { conversation in
                    let checkpoints = conversation.checkpoints.all
                    return checkpoints.map(\.prefill.cache.processedTokenCount).max().map {
                        .init(
                            tokens: $0,
                            memory: checkpoints.map(\.prefill.cache.retainedBytes).reduce(0, +))
                    }
                })
        }) {
            return realized
        }
        return try await model.cacheStatus(parameters: parameters)
    }

    /// Initialize the `ChatSession`.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContainer,
        instructions: String? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = model
        self.instructions = instructions
        self.cacheContent = .init(.empty)
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession`.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContext,
        instructions: String? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = ModelContainer(context: model)
        self.instructions = instructions
        self.cacheContent = .init(.empty)
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with an existing message history.
    ///
    /// This enables "Prompt Re-hydration" for persistent chat applications.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session
    ///   - history: The full array of messages to restore (including system prompt)
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContainer,
        instructions: String? = nil,
        history: [Chat.Message],
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = model
        self.instructions = instructions
        self.cacheContent = .init(.history(history))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with an existing message history.
    ///
    /// This enables "Prompt Re-hydration" for persistent chat applications.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session
    ///   - history: The full array of messages to restore (including system prompt)
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContext,
        instructions: String? = nil,
        history: [Chat.Message],
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = ModelContainer(context: model)
        self.instructions = instructions
        self.cacheContent = .init(.history(history))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with a pre-built KV cache.
    ///
    /// This enables prefix caching: build a KV cache from a long shared context (e.g. a
    /// system prompt and document) once, save it via ``PromptCache/save(to:)``, and restore it
    /// across multiple sessions to avoid re-prefilling the same tokens each time.
    ///
    /// > Important: If the cache was built from a session that already included system
    /// > instructions, do not pass the same `instructions` here — they would be
    /// > re-tokenized on each call to ``respond(to:role:images:videos:audios:)`` without matching
    /// > KV state, producing incoherent output.
    ///
    /// > Important: Prefer the initializer that takes a `promptCache`. A cache and the model state
    /// > that belongs with it must travel together: passing `cache: snapshot.cache` while dropping
    /// > `snapshot.state` compiles, but positions later tokens as if the cached prefix contained no
    /// > images. Models that carry a position anchor throw ``ContinuationStateError`` rather than
    /// > continue without it.
    ///
    /// > Important: A raw cache does not carry the structured chat transcript.
    /// > This initializer therefore preserves fragment-based continuation behavior.
    /// > Use a history initializer when later turns must re-render the full conversation.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContainer``
    ///   - instructions: optional system instructions for the session — leave `nil` if the
    ///     cache already encodes a system prompt
    ///   - cache: a non-empty `[KVCache]`, matching the given model — from
    ///     ``loadPromptCacheSnapshot(url:)`` if it was saved to disk
    ///   - state: the model state captured with that cache; pass `snapshot.state` whenever the
    ///     cache came from a snapshot
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContainer,
        instructions: String? = nil,
        cache: consuming [KVCache],
        state: LMOutput.State? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = model
        self.instructions = instructions
        // Each response uses the cache on another thread, and a fork shares its arrays.
        eval(cache)
        self.cacheContent = .init(
            .kvcache(
                .init(
                    cache: cache,
                    state: state,
                    plan: (try? generateParameters.kvCachePlan()) ?? .disabled)))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with a pre-built KV cache.
    ///
    /// This enables prefix caching: build a KV cache from a long shared context (e.g. a
    /// system prompt and document) once, save it via ``PromptCache/save(to:)``, and restore it
    /// across multiple sessions to avoid re-prefilling the same tokens each time.
    ///
    /// > Important: If the cache was built from a session that already included system
    /// > instructions, do not pass the same `instructions` here — they would be
    /// > re-tokenized on each call to ``respond(to:role:images:videos:audios:)`` without matching
    /// > KV state, producing incoherent output.
    ///
    /// > Important: Prefer the initializer that takes a `promptCache`. A cache and the model state
    /// > that belongs with it must travel together: passing `cache: snapshot.cache` while dropping
    /// > `snapshot.state` compiles, but positions later tokens as if the cached prefix contained no
    /// > images. Models that carry a position anchor throw ``ContinuationStateError`` rather than
    /// > continue without it.
    ///
    /// > Important: A raw cache does not carry the structured chat transcript.
    /// > This initializer therefore preserves fragment-based continuation behavior.
    /// > Use a history initializer when later turns must re-render the full conversation.
    ///
    /// - Parameters:
    ///   - model: the ``ModelContext``
    ///   - instructions: optional system instructions for the session — leave `nil` if the
    ///     cache already encodes a system prompt
    ///   - cache: a non-empty `[KVCache]`, matching the given model — from
    ///     ``loadPromptCacheSnapshot(url:)`` if it was saved to disk
    ///   - state: the model state captured with that cache; pass `snapshot.state` whenever the
    ///     cache came from a snapshot
    ///   - speculativeDecoding: optional speculative decoding configuration for faster generation
    ///   - generateParameters: parameters that control generation
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    ///   - processing: media processing configuration for images/videos
    ///   - tools: optional tool specifications
    ///   - toolDispatch: optional tool dispatch -- required for toolcalls if streaming strings rather than details
    ///   - additionalContext: optional model-specific context
    public init(
        _ model: ModelContext,
        instructions: String? = nil,
        cache: consuming [KVCache],
        state: LMOutput.State? = nil,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.model = ModelContainer(context: model)
        self.instructions = instructions
        // Each response uses the cache on another thread, and a fork shares its arrays.
        eval(cache)
        self.cacheContent = .init(
            .kvcache(
                .init(
                    cache: cache,
                    state: state,
                    plan: (try? generateParameters.kvCachePlan()) ?? .disabled)))
        self.loadedDraftModel = .init(speculativeDecoding?.draftModel)
        self.processing = processing
        self.generateParameters = generateParameters
        self.components = components
        self.tools = tools
        self.toolDispatch = toolDispatch
        self.additionalContext = additionalContext
        self.speculativeDecoding = speculativeDecoding
    }

    /// Initialize the `ChatSession` with a prompt cache and the model state that belongs with it.
    ///
    /// This is the preferred way to start a session from a saved cache: the snapshot keeps the KV
    /// arrays and the model state together, so neither can be dropped. Read one from disk with
    /// ``loadPromptCacheSnapshot(url:)``, or build one in process with
    /// ``PromptCacheSnapshot/init(cache:metadata:state:tokens:)``.
    ///
    /// Models that do not carry model state simply ignore it, so this works for any model.
    ///
    /// > Important: A snapshot carries the cache and model state, not the structured chat
    /// > transcript, so this initializer uses fragment-based continuation. A later
    /// > image-bearing turn continues warm from the cached prefix rather than rebuilding and
    /// > re-rendering earlier messages. Positions stay correct, but the prompt differs — and on
    /// > vision encoders that attend across image boundaries so do the new
    /// > image's features, since it is encoded alone rather than beside the cached one.
    /// > Use a history initializer when later turns must re-render the full conversation.
    public convenience init(
        _ model: ModelContainer,
        instructions: String? = nil,
        promptCache: consuming PromptCacheSnapshot,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            model,
            instructions: instructions,
            cache: promptCache.cache,
            state: promptCache.state,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// Initialize the `ChatSession` with a prompt cache and the model state that belongs with it.
    ///
    /// See ``init(_:instructions:promptCache:speculativeDecoding:generateParameters:components:processing:additionalContext:tools:toolDispatch:)-(ModelContainer,_,_,_,_,_,_,_,_,_)``
    /// for the continuation behavior a snapshot implies.
    public convenience init(
        _ model: ModelContext,
        instructions: String? = nil,
        promptCache: consuming PromptCacheSnapshot,
        speculativeDecoding: SpeculativeDecodingConfig? = nil,
        generateParameters: GenerateParameters = .init(),
        components: GenerationComponents = .init(),
        processing: UserInput.Processing = .init(resize: CGSize(width: 512, height: 512)),
        additionalContext: [String: any Sendable]? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) {
        self.init(
            ModelContainer(context: model),
            instructions: instructions,
            promptCache: promptCache,
            speculativeDecoding: speculativeDecoding,
            generateParameters: generateParameters,
            components: components,
            processing: processing,
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    /// A session configured like `source` that starts from `cache`.
    private init(forking source: ChatSession, cache: CacheContent) {
        self.model = source.model
        self.instructions = source.instructions
        self.cacheContent = .init(cache)
        // The same configuration loads the same draft model, so the sessions share it.
        self.loadedDraftModel = source.loadedDraftModel
        self.processing = source.processing
        self.generateParameters = source.generateParameters
        self.components = source.components
        self.tools = source.tools
        self.toolDispatch = source.toolDispatch
        self.additionalContext = source.additionalContext
        self.speculativeDecoding = source.speculativeDecoding
    }

    /// Produces a response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image],
        videos: [UserInput.Video],
        audios: [UserInput.Audio]
    ) async throws -> String {
        var output = ""
        for try await chunk in streamResponse(
            to: prompt, role: role, images: images, videos: videos, audios: audios
        ) {
            output += chunk
        }
        return output
    }

    /// Produces a response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - image: optional image (for use with VLMs)
    ///   - video: optional video (for use with VLMs)
    ///   - audio: optional audio (for use with VLMs)
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to prompt: String,
        role: Chat.Message.Role = .user,
        image: UserInput.Image? = nil,
        video: UserInput.Video? = nil,
        audio: UserInput.Audio? = nil
    ) async throws -> String {
        try await respond(
            to: prompt,
            role: role,
            images: image.map { [$0] } ?? [],
            videos: video.map { [$0] } ?? [],
            audios: audio.map { [$0] } ?? []
        )
    }

    /// Produces a response after appending a batch of structured chat messages.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Important: Initializing a new session from history must prefill that
    ///   history once. Reuse the same session with this method for subsequent
    ///   tool or agent turns to avoid repeatedly pre-filling the accumulated
    ///   transcript.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: the model's response
    nonisolated(nonsending) public func respond(
        to messages: [Chat.Message]
    ) async throws -> String {
        var output = ""
        for try await chunk in streamResponse(to: messages) {
            output += chunk
        }
        return output
    }

    /// Produces a streaming response to a prompt as Strings.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of string chunks from the model
    /// - Throws: ``RejectedToolCallError`` if the model emits a rejected tool
    ///   call, or an error produced during generation.
    public func streamResponse(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = []
    ) -> AsyncThrowingStream<String, Error> {
        streamMap(
            to: prompt, role: role, images: images, videos: videos, audios: audios,
            failOnRejectedToolCall: true
        ) { $0.chunk }
    }

    /// Produces a streaming response after appending a batch of structured chat messages.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: a stream of string chunks from the model
    /// - Throws: ``RejectedToolCallError`` if the model emits a rejected tool
    ///   call, or an error produced during generation.
    public func streamResponse(
        to messages: [Chat.Message]
    ) -> AsyncThrowingStream<String, Error> {
        streamMap(messages: messages, failOnRejectedToolCall: true) { $0.chunk }
    }

    /// Produces a streaming response to a prompt as `Generation`.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - role: the message role (defaults to `.user`)
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of `Generation` from the model
    ///
    /// Rejected calls are emitted as ``Generation/rejectedToolCall(_:)``. When
    /// automatic tool dispatch is configured, the stream instead throws
    /// ``RejectedToolCallError`` before dispatching any call from that turn.
    public func streamDetails(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
    ) -> AsyncThrowingStream<Generation, Error> {
        streamMap(to: prompt, role: role, images: images, videos: videos, audios: audios) {
            $0
        }
    }

    /// Produces a streaming response after appending a batch of structured chat messages as `Generation`.
    ///
    /// Use this to continue an existing session with non-user roles, such as one
    /// or more tool results, while preserving the session's KV cache.
    ///
    /// - Parameter messages: chat messages to append before generation
    /// - Returns: a stream of `Generation` from the model
    ///
    /// Rejected calls are emitted as ``Generation/rejectedToolCall(_:)``. When
    /// automatic tool dispatch is configured, the stream instead throws
    /// ``RejectedToolCallError`` before dispatching any call from that turn.
    public func streamDetails(
        to messages: [Chat.Message]
    ) -> AsyncThrowingStream<Generation, Error> {
        streamMap(messages: messages) {
            $0
        }
    }

    /// Stream details through a fresh composed handler for each generation pass.
    ///
    /// The transformer configures a copy of the session's parameters for this
    /// request, including automatic tool restarts. Its output must forward all
    /// base generation events so the session can maintain its transcript and cache.
    public func observe<T: GenerationTransformer>(
        to prompt: String,
        role: Chat.Message.Role = .user,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
        using transformer: T
    ) -> AsyncThrowingStream<T.Handler.Output, Error> {
        streamMap(
            messages: [
                .init(role: role, content: prompt, images: images, videos: videos, audios: audios)
            ],
            transformer: transformer
        ) { $0 }
    }

    /// Stream transformed details after appending structured messages.
    ///
    /// The transformer applies only to this request. The session retains its
    /// transcript and KV cache, including across automatic tool restarts.
    public func observe<T: GenerationTransformer>(
        to messages: [Chat.Message],
        using transformer: T
    ) -> AsyncThrowingStream<T.Handler.Output, Error> {
        streamMap(messages: messages, transformer: transformer) { $0 }
    }

    /// Identifies one response created by this session.
    ///
    /// Read ``ChatSession/latestResponse`` immediately after creating a response
    /// to capture its ID, then pass it to ``ChatSession/steer(_:policy:response:)``.
    public struct ResponseID: Hashable, Sendable {
        let rawValue: UUID
    }

    /// The response created most recently by this session, or `nil` when none
    /// is outstanding.
    ///
    /// Stream creation registers the response synchronously, before inference
    /// starts. `respond` registers its response when the async method begins.
    public var latestResponse: ResponseID? {
        steeringRequests.latestResponse
    }

    /// Whether the response is open to steering.
    ///
    /// Input validation and queue limits still apply. The answer can change
    /// before the next call because a response can finish at any time.
    ///
    /// - Parameter response: a response to test, or `nil` for the response
    ///   ``steer(_:policy:response:)`` would target by default.
    public func canSteer(_ response: ResponseID? = nil) -> Bool {
        steeringRequests.canSteer(response)
    }

    /// Add an instruction to a running response without waiting for inference.
    ///
    /// Use with `respond`, `streamResponse`, `streamDetails`, or `observe`. Call from the
    /// session's isolation domain, just like its other methods. Instructions are
    /// accepted in order and joined with blank lines into one user message.
    /// A ``SteeringPolicy/nextSafeBoundary`` request promotes the pending batch;
    /// emitted output is retained.
    ///
    /// - Parameters:
    ///   - text: the instruction. Whitespace-only text throws
    ///     ``SteeringError/emptyInstruction``.
    ///   - policy: when the instruction may enter the model's context.
    ///   - response: the response to steer. The default targets the response
    ///     that owns the cache, then the oldest response still accepting input.
    ///     Pass a ``ResponseID`` from ``latestResponse`` when a session can have
    ///     more than one response outstanding.
    /// - Returns: an acceptance ID. `streamDetails` and `observe` report
    ///   ``SteeringEvent/applied(_:)`` once the instruction reaches the
    ///   model, or ``SteeringEvent/failed(_:)`` if it cannot.
    /// - Throws: ``SteeringError`` when the instruction is not accepted.
    ///   Acceptance failures never affect a running response.
    ///
    /// At most ``SteeringLimits/maxPendingInstructions`` instructions and
    /// ``SteeringLimits/maxPendingBytes`` bytes may be pending.
    @discardableResult
    public func steer(
        _ text: String, policy: SteeringPolicy = .nextSafeBoundary, response: ResponseID? = nil
    ) throws -> UUID {
        try steeringRequests.steer(text, policy: policy, response: response)
    }

    /// End a running response at its next safe point and keep what it generated.
    ///
    /// Cancelling the stream's consumer rolls the turn back: the prompt and the
    /// partial reply leave the transcript, and the next call prefills the whole
    /// conversation again. An interrupted response instead records the reply up to
    /// that point, so the next call continues the same cache. Its stream finishes
    /// normally, and the step it ends reports ``GenerateStopReason/interrupted``.
    ///
    /// The response stops as a steered step does, inside a thought too. With
    /// `toolDispatch`, calls the model already made run first, and the step that
    /// answers their results stops at its first safe point. Instructions the
    /// response has not applied are reported as ``SteeringEvent/failed(_:)``.
    ///
    /// - Parameter response: the response to interrupt. The default targets the
    ///   response ``steer(_:policy:response:)`` would target.
    /// - Throws: ``SteeringError/noActiveResponse`` or ``SteeringError/responseEnded``
    ///   when no response is running.
    public func interrupt(response: ResponseID? = nil) throws {
        try steeringRequests.interrupt(response)
    }

    /// Produces a streaming response to a prompt by transforming the
    /// raw `Generation` values.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - images: list of images (for use with VLMs)
    ///   - videos: list of videos (for use with VLMs)
    ///   - audios: list of audios (for use with VLMs)
    /// - Returns: a stream of transformed values from the model
    private func streamMap<R: Sendable>(
        to prompt: String,
        role: Chat.Message.Role,
        images: [UserInput.Image] = [],
        videos: [UserInput.Video] = [],
        audios: [UserInput.Audio] = [],
        failOnRejectedToolCall: Bool = false,
        transform: @Sendable @escaping (Generation) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        streamMap(
            messages: [
                .init(role: role, content: prompt, images: images, videos: videos, audios: audios)
            ],
            failOnRejectedToolCall: failOnRejectedToolCall,
            transform: transform
        )
    }

    private func streamMap<R: Sendable>(
        messages: [Chat.Message],
        failOnRejectedToolCall: Bool = false,
        transform: @Sendable @escaping (Generation) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        streamMap(
            messages: messages, failOnRejectedToolCall: failOnRejectedToolCall,
            transformer: TextGenerationTransformer(), transform: transform)
    }

    private func streamMap<T: GenerationTransformer, R: Sendable>(
        messages: [Chat.Message],
        failOnRejectedToolCall: Bool = false,
        transformer: T,
        transform: @Sendable @escaping (T.Handler.Output) -> R?
    ) -> AsyncThrowingStream<R, Error> {
        let (stream, continuation) = AsyncThrowingStream<R, Error>.makeStream()
        let steering = SteeringControl()
        steeringRequests.register(steering)

        var parameters = generateParameters
        transformer.configure(&parameters)

        let task = Task {
            [
                model,
                instructions, processing, tools, toolDispatch,
                additionalContext, cacheContent, loadedDraftModel, generateParameters = parameters,
                components, speculativeDecoding, steeringRequests
            ] in
            defer {
                steering.finish()
                steeringRequests.remove(steering)
            }
            do {
                // Automatic dispatch must always be schema-authorized. Treat a missing
                // declaration list as an empty allowlist when a dispatcher is installed,
                // rather than allowing the processor's schema-less parsing mode.
                let toolValidationSchemas: [ToolSpec]? =
                    toolDispatch == nil ? tools : (tools ?? [])

                try await cacheContent.update { cache in
                    steeringRequests.start(steering)

                    // these are all Sendable
                    let processor = await model.processor
                    let tokenizer = await model.tokenizer
                    let modelConfiguration = await model.configuration

                    var leadingMessages: [Chat.Message] = []
                    if let instructions {
                        leadingMessages.append(.system(instructions))
                    }

                    // prepare the cache, if needed.  note:
                    // this is using the LanguageModel (not Sendable) outside
                    // the protective lock.  Assuming the weights are not
                    // being mutated behind the scenes, this will obey the MLXArray
                    // contract that they be evaluated if used across threads.
                    // This is internal to the implementation and this technique
                    // should not be used in calling code.
                    //
                    // The benefit is that callers can be running multiple
                    // ChatSessions in parallel, as long as the instances
                    // are distinct.  In particular the KVCache cannot
                    // be shared and that is the lock that is held here.

                    let model = await model.perform { context in
                        SendableBox(context.model)
                    }.consume()
                    let kvCachePlan = try generateParameters.kvCachePlan()

                    var kvCache: KVCacheStorage
                    var draftKVCache: KVCacheStorage?
                    // Per-call model state (e.g. M-RoPE rope deltas) carried
                    // across turns alongside the KV cache; updated after each
                    // model step and stored back at the end of the turn.
                    var lmState: LMOutput.State?
                    var mtpDrafterContinuation: MTPDrafterContinuation?
                    var conversation: Conversation?
                    switch cache {
                    case .invalidated:
                        throw ChatSessionError.noHistoryAvailable

                    case .empty:
                        kvCache = KVCacheStorage(
                            try model.newCache(parameters: generateParameters), plan: kvCachePlan)
                        conversation = Conversation(messages: [], cachedTokens: [])

                    case .kvcache(let stored):
                        let realizedStatus = KVCacheStatus(
                            cache: stored.main.cache,
                            plan: stored.main.plan,
                            phase: .realized,
                            processedTokenCount: stored.main.processedTokenCount)
                        let desiredStatus = try model.cacheStatus(
                            parameters: generateParameters)

                        // The plan captures the typed/legacy strategy and capacity; the
                        // realized layer kinds additionally catch layout changes the plan
                        // alone cannot see.
                        if var restored = stored.conversation,
                            stored.main.plan != kvCachePlan
                                || realizedStatus.layers.map(\.kind)
                                    != desiredStatus.layers.map(\.kind)
                        {
                            // Cache-affecting generation parameters changed. Because a
                            // structured transcript is retained, rebuild the cache from it
                            // rather than silently continuing with the old cache policy.
                            restored.cachedTokens.removeAll()
                            restored.uncommittedTokens.removeAll()
                            restored.checkpoints = .init()
                            kvCache = KVCacheStorage(
                                try model.newCache(parameters: generateParameters),
                                plan: kvCachePlan)
                            draftKVCache = nil
                            lmState = nil
                            mtpDrafterContinuation = nil
                            conversation = restored
                        } else {
                            // Either the realized policy is unchanged, or this is a
                            // restored raw cache with no transcript to rebuild from.
                            // In the latter case, requirePlan rejects a changed policy.
                            try stored.requirePlan(kvCachePlan)
                            kvCache = stored.main
                            draftKVCache = stored.draft
                            lmState = stored.state
                            mtpDrafterContinuation = stored.mtpDrafterContinuation
                            conversation = stored.conversation
                        }

                    case .history(let history):
                        // the KVCache is represented by a chat history
                        kvCache = KVCacheStorage(
                            try model.newCache(parameters: generateParameters), plan: kvCachePlan)
                        conversation = Conversation(messages: history, cachedTokens: [])
                    }

                    let executionStream = StreamOrDevice.default.stream
                    var needsExecutionFence = false
                    defer {
                        if needsExecutionFence { executionStream.synchronize() }
                    }
                    var pendingMessages = messages
                    var applyingSteering: [SteeringControl.Request] = []

                    // Reports instructions this response accepted but will not apply.
                    // Steering is an input channel: a failure here reports the
                    // instruction and leaves the response to finish normally.
                    @Sendable func reportSteeringFailure(
                        _ requests: [SteeringControl.Request], _ reason: SteeringError
                    ) {
                        guard !requests.isEmpty else { return }
                        let failure = SteeringFailure(
                            ids: requests.map(\.id), instructions: requests.map(\.text),
                            reason: reason)
                        if let value = transform(.init(generation: .steering(.failed(failure)))) {
                            _ = continuation.yield(value)
                        }
                    }

                    // A raw restored cache has no transcript to continue from, so this
                    // response cannot be steered. Answer future callers immediately and
                    // report anything accepted before the cache was known.
                    reportSteeringFailure(
                        steering.setSteerable(conversation != nil), .notSteerable)

                    // How this model's generated token stream relates to a chat
                    // template re-render is a property of its response protocol,
                    // not of the session.
                    let promptCachePolicy = PromptCacheReusePolicy(
                        protocolRules: modelConfiguration.toolCallFormat?
                            .promptCacheReuseRules(tokenizer: tokenizer) ?? [])

                    // loop can restart on tool calls
                    restart: while !pendingMessages.isEmpty {
                        var speculativeDecodingFallbackReason: SpeculativeDecodingFallbackReason?
                        let messageCheckpoint = conversation?.messages.count
                        let committedToolResults =
                            Array(pendingMessages.prefix { $0.role == .tool })
                        var dispatchedResults: [Chat.Message] = []
                        var recordedStep = false
                        var finishedStep = false
                        // Set once a prefill may write the cache. One that stops partway leaves
                        // positions its timeline and the carried state do not account for.
                        var prefillStarted = false
                        // Where that prefill began, when the step can return there.
                        var prefillStart: PrefillStart?
                        defer {
                            if !recordedStep, let messageCheckpoint {
                                conversation?.messages.removeSubrange(messageCheckpoint...)
                                conversation?.messages.append(contentsOf: committedToolResults)
                                mtpDrafterContinuation = nil
                                conversation?.cachedTokens.removeAll()
                                conversation?.uncommittedTokens.removeAll()
                            }
                            if recordedStep && !finishedStep {
                                conversation?.messages.append(contentsOf: dispatchedResults)
                            }
                            if !recordedStep, prefillStarted {
                                let start = prefillStart
                                // A drafter's state changes only after the main cache commits.
                                let mainMoved =
                                    start.map {
                                        $0.main.processedTokenCount
                                            != $0.mainCheckpoint.processedTokenCount
                                    } ?? true
                                if let start, start.main.restore(start.mainCheckpoint) {
                                    kvCache = start.main
                                    draftKVCache = start.draft.flatMap {
                                        $0.storage.restore($0.checkpoint) ? $0.storage : nil
                                    }
                                    lmState = start.state
                                    mtpDrafterContinuation =
                                        mainMoved ? nil : start.mtpDrafterContinuation
                                    if let tokens = start.cachedTokens {
                                        conversation?.cachedTokens = tokens
                                        conversation?.checkpoints.keep(prefixing: tokens)
                                    }
                                    if let allowsMTPRecovery = start.allowsMTPRecovery {
                                        conversation?.allowsMTPRecovery = allowsMTPRecovery
                                    }
                                    cache = .kvcache(
                                        .init(
                                            main: kvCache, draft: draftKVCache,
                                            state: lmState,
                                            mtpDrafterContinuation: mtpDrafterContinuation,
                                            conversation: conversation))
                                } else if let conversation {
                                    // The next response rebuilds from the transcript.
                                    cache = .history(conversation.messages)
                                } else {
                                    cache = .invalidated
                                }
                            } else if recordedStep || cache.isRealized {
                                cache = .kvcache(
                                    .init(
                                        main: kvCache, draft: draftKVCache,
                                        state: lmState,
                                        mtpDrafterContinuation: mtpDrafterContinuation,
                                        conversation: conversation))
                            }
                        }
                        let isToolResultContinuation =
                            pendingMessages.contains { $0.role == .tool }
                            && conversation?.messages.last?.tool?.calls?.isEmpty == false
                            && conversation?.transcriptBuiltCache == true
                        let templateMessages: [Chat.Message]
                        let conversationMessageCountBeforePending: Int?
                        if var currentConversation = conversation {
                            conversationMessageCountBeforePending =
                                currentConversation.messages.count
                            currentConversation.messages.append(contentsOf: pendingMessages)
                            templateMessages = leadingMessages + currentConversation.messages
                            conversation = currentConversation
                        } else {
                            conversationMessageCountBeforePending = nil
                            // A cache restored without its transcript cannot be reconciled
                            // against a complete chat template. Preserve the legacy prefix
                            // continuation behavior for this explicitly low-level API.
                            templateMessages = leadingMessages + pendingMessages
                        }
                        try Task.checkCancellation()
                        let containsNewMedia = pendingMessages.contains {
                            !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
                        }
                        let structuredToolCallCount = modelConfiguration.toolCallFormat?
                            .promptCacheStructuredToolCallCount(in: templateMessages)

                        let userInput = UserInput(
                            chat: templateMessages,
                            processing: processing,
                            tools: tools, additionalContext: additionalContext)
                        needsExecutionFence = true
                        let preparedInput = try await processor.prepare(input: userInput)
                        var input = preparedInput
                        // The whole prompt, not `input`: the cache may leave less than the
                        // prefill to prefill. Read before the prefill is queued.
                        let reasoningPrimedInside = promptPrimesReasoning(
                            input: preparedInput, modelConfiguration: modelConfiguration,
                            tokenizer: tokenizer)
                        var prefilledReasoningStartDelimiter: String?
                        // Where this turn's prefill pauses to checkpoint the cache, in `input`, and
                        // the role of the message whose reply follows that checkpoint.
                        var checkpointPosition: Int?
                        var checkpointAnswers = Chat.Message.Role.user
                        var checkpointBeforeRemainder = false
                        // Where it pauses after the instructions and the tools, in `input`.
                        var preambleCheckpointPosition: Int?
                        pendingMessages.removeAll()

                        let speculativeMemoryEvaluation: SpeculativeDecodingMemoryEvaluation?
                        if let speculativeDecoding,
                            let memoryPolicy = speculativeDecoding.memoryPolicy,
                            let draftModelBytes = speculativeDecoding.estimatedDraftModelBytes
                        {
                            speculativeMemoryEvaluation = memoryPolicy.evaluate(
                                mainModelBytes:
                                    SpeculativeDecodingMemoryPolicy.modelWeightBytes(model),
                                draftModelBytes: draftModelBytes)
                        } else {
                            speculativeMemoryEvaluation = nil
                        }
                        let willFallBackBeforeLoadingDraft =
                            speculativeMemoryEvaluation.map {
                                !$0.shouldUseSpeculativeDecoding && $0.action != .fail
                            } ?? false

                        let mtpDrafter: (any MTPDrafterModel)?
                        if let speculativeDecoding,
                            case .mtp(let drafterContainer, _, _) = speculativeDecoding.strategy
                        {
                            mtpDrafter = await drafterContainer.perform { context in
                                SendableBox(context.model)
                            }.consume()
                        } else {
                            mtpDrafter = nil
                        }
                        let usesMTP = mtpDrafter != nil
                        let speculationIsEligibleForParameters: Bool
                        if let mtpDrafter {
                            speculationIsEligibleForParameters =
                                !mtpDrafter.requiresGreedySampling
                                || generateParameters.temperature == 0
                        } else {
                            speculationIsEligibleForParameters = speculativeDecoding != nil
                        }
                        if let mtpDrafter, speculationIsEligibleForParameters {
                            try mtpDrafter.validateCompatibility(with: model)
                        }

                        let mtpIsStateful = mtpDrafter is any StatefulMTPDrafterModel
                        let mtpSupportsResumption =
                            mtpDrafter is any ResumableMTPDrafterModel
                        let mtpContinuationIsAligned =
                            mtpDrafterContinuation?.targetProcessedTokenCount
                            == kvCache.processedTokenCount
                        let mtpSpeculativeStateIsReady =
                            !mtpIsStateful
                            || (mtpSupportsResumption && mtpContinuationIsAligned)

                        var reusedMainCacheWithoutDraft = false
                        // A raw prompt cache has no transcript from which a stateful MTP drafter
                        // can rebuild private state. Preserve the authoritative target cache and
                        // continue target-only unless an aligned continuation exists.
                        var requiresMainOnlyContinuation =
                            usesMTP && mtpIsStateful && conversation == nil
                            && kvCache.processedTokenCount > 0
                            && !mtpSpeculativeStateIsReady
                        // Prompt tokens this turn does not prefill because the cache
                        // already represents them. Reported to the caller on `.info`.
                        var cachedPromptTokenCount = 0
                        // Read off the prepared input, not `input`: the latter may be narrowed to
                        // a token-only suffix below, which would hide media the model still sees.
                        let carriesPreparedMedia =
                            preparedInput.image != nil || preparedInput.video != nil
                            || preparedInput.audio != nil
                        if var currentConversation = conversation {
                            let promptTokenIds = preparedInput.text.tokens.asArray(Int.self)
                            if reasoningPrimedInside {
                                prefilledReasoningStartDelimiter =
                                    modelConfiguration.reasoningConfig?.startDelimiter
                            }
                            let cachedTokenIds = currentConversation.cachedTokens
                            assert(
                                kvCache.nativeAttentionOffsetsAreAligned,
                                "Main attention cache offsets diverged from model-cache progress")
                            let mainCacheIsAligned =
                                kvCache.processedTokenCount == cachedTokenIds.count
                            let ordinaryDraftCacheIsAligned: Bool
                            if let draftKVCache {
                                assert(
                                    draftKVCache.nativeAttentionOffsetsAreAligned,
                                    "Draft attention cache offsets diverged from model-cache progress"
                                )
                                ordinaryDraftCacheIsAligned =
                                    draftKVCache.processedTokenCount == cachedTokenIds.count
                            } else {
                                // Tentatively reuse the main cache. If speculative
                                // decoding is admitted below, both caches are rebuilt
                                // from `preparedInput`; a fallback can keep this suffix.
                                ordinaryDraftCacheIsAligned = true
                            }

                            let speculativeReuseCapability: SpeculativeCacheReuseCapability
                            if usesMTP {
                                if !mtpSpeculativeStateIsReady {
                                    speculativeReuseCapability = .mainOnlyFallback
                                } else if mtpIsStateful {
                                    speculativeReuseCapability = .appendOnly
                                } else {
                                    speculativeReuseCapability = .reusable
                                }
                            } else if draftKVCache != nil {
                                speculativeReuseCapability =
                                    ordinaryDraftCacheIsAligned ? .reusable : .unavailable
                            } else if speculativeDecoding != nil {
                                speculativeReuseCapability = .rebuildableFromPrompt
                            } else {
                                speculativeReuseCapability = .unavailable
                            }

                            let turn = PromptCacheTurn(
                                promptTokens: promptTokenIds,
                                carriesNewMedia: containsNewMedia,
                                carriesPreparedMedia: carriesPreparedMedia,
                                carriesAttentionMask: input.text.mask != nil,
                                carriesModelState: lmState != nil,
                                isToolResultContinuation: isToolResultContinuation,
                                previousGenerationUncommittedTokens:
                                    currentConversation.uncommittedTokens,
                                structuredToolCallCount: structuredToolCallCount,
                                usesSpeculativeDecoding: speculationIsEligibleForParameters,
                                canSplitPreparedMedia: model is PreparedInputSplitting,
                                canRewindModelState: model is ModelStateRewinding)
                            let pipelineStage = (model as? any PipelineParallelModel)?.pipelineStage
                            let localCheckpoint = currentConversation.checkpoints.longest(
                                prefixing: promptTokenIds)
                            let localMaxTrimCount =
                                (kvCache.cache + (draftKVCache?.cache ?? []))
                                .map(\.maxTrimCount).min() ?? 0
                            let (syncedMaxTrimCount, syncedCheckpointLength) =
                                Self.coordinatedCacheLimits(
                                    stage: pipelineStage,
                                    maxTrimCount: localMaxTrimCount,
                                    checkpointLength: localCheckpoint?.tokens.count)
                            let cacheState = PromptCacheState(
                                cachedTokens: cachedTokenIds,
                                processedTokenCount: kvCache.processedTokenCount,
                                mainCacheIsAligned: mainCacheIsAligned,
                                speculativeReuseCapability: speculativeReuseCapability,
                                maxTrimCount: syncedMaxTrimCount,
                                checkpointLength: syncedCheckpointLength)

                            var decision = promptCachePolicy.decide(
                                turn: turn, cache: cacheState)

                            if mtpSupportsResumption, !mtpSpeculativeStateIsReady,
                                currentConversation.allowsMTPRecovery,
                                kvCache.processedTokenCount > 0,
                                speculationIsEligibleForParameters,
                                !carriesPreparedMedia, !isToolResultContinuation
                            {
                                decision = .rebuild
                            }

                            // Splitting a prepared input can fail before anything is
                            // applied: only the model can carve a media-carrying suffix,
                            // and it declines any boundary it cannot prove equivalent to
                            // a cold prefill. An append-media turn and a rewind whose
                            // prompt carries media both feed through it, so a cache is
                            // only trimmed behind a boundary that held.
                            var mediaSuffixInput: LMInput?
                            let splitBoundary: Int? =
                                switch decision {
                                case .appendMediaSuffix(let suffixStart, _):
                                    suffixStart
                                case .trimToCommonPrefix(let commonPrefixLength, _),
                                    .trimToCommonPrefixMainOnly(let commonPrefixLength, _):
                                    carriesPreparedMedia ? commonPrefixLength : nil
                                default:
                                    nil
                                }
                            if let splitBoundary {
                                let splitInput = (model as? PreparedInputSplitting)?
                                    .splitPreparedInput(
                                        preparedInput, droppingFirst: splitBoundary)
                                // Only the exact tokens the boundary names may be prefilled;
                                // the ledger below advances on the strength of that boundary.
                                if let splitInput,
                                    splitInput.text.tokens.asArray(Int.self)
                                        == Array(promptTokenIds[splitBoundary...])
                                {
                                    mediaSuffixInput = splitInput
                                } else {
                                    decision = .rebuild
                                }
                            }

                            // Rewinding can fail while being applied: a cache may trim
                            // fewer tokens than requested, or refuse a checkpoint.
                            // Verify and downgrade to a rebuild before prefilling.
                            switch decision {
                            case .trimToCommonPrefix(let commonPrefixLength, let trimCount):
                                let mainTrimmed = kvCache.trim(trimCount)
                                let draftTrimmed = draftKVCache.map { $0.trim(trimCount) }
                                let mainTrimIsAligned =
                                    mainTrimmed == trimCount
                                    && kvCache.processedTokenCount == commonPrefixLength
                                let draftTrimIsAligned =
                                    draftKVCache.map { draftCache in
                                        draftTrimmed == trimCount
                                            && draftCache.processedTokenCount == commonPrefixLength
                                    } ?? true
                                if !(mainTrimIsAligned && draftTrimIsAligned) {
                                    decision = .rebuild
                                }
                            case .trimToCommonPrefixMainOnly(let commonPrefixLength, let trimCount):
                                let mainTrimmed = kvCache.trim(trimCount)
                                if mainTrimmed != trimCount
                                    || kvCache.processedTokenCount != commonPrefixLength
                                {
                                    decision = .rebuild
                                }
                            case .restoreCheckpoint(let prefixLength):
                                if let checkpoint = currentConversation.checkpoints.checkpoint(
                                    prefixing: promptTokenIds, length: prefixLength),
                                    cachedTokenIds.starts(with: checkpoint.tokens),
                                    kvCache.restore(checkpoint.prefill.cache)
                                {
                                    lmState = checkpoint.prefill.state
                                } else {
                                    decision = .rebuild
                                }
                            default:
                                break
                            }
                            // Carried state must follow a trimmed cache back, which the
                            // model may decline for what is kept and dropped.
                            switch decision {
                            case .trimToCommonPrefix(let commonPrefixLength, _),
                                .trimToCommonPrefixMainOnly(let commonPrefixLength, _):
                                if let carried = lmState {
                                    if let rewound = (model as? ModelStateRewinding)?.rewoundState(
                                        carried,
                                        keeping: Array(promptTokenIds[..<commonPrefixLength]),
                                        dropping: Array(cachedTokenIds[commonPrefixLength...]))
                                    {
                                        lmState = rewound
                                    } else {
                                        decision = .rebuild
                                    }
                                }
                            default:
                                break
                            }
                            if let pipelineStage, pipelineStage.size > 1,
                                pipelineStage.allAny(decision == .rebuild)
                            {
                                decision = .rebuild
                            }
                            if decision.rewinds, !currentConversation.transcriptBuiltCache {
                                // A fork shares its source's arrays. A copy keeps only
                                // the prefix, so the next write does not copy the rest.
                                let copied = kvCache.copy()
                                currentConversation.checkpoints = currentConversation.checkpoints
                                    .copy(
                                        from: kvCache, to: copied)
                                kvCache = copied
                                draftKVCache = draftKVCache?.copy()
                            }

                            // Keep the processor's rank, so a warm turn feeds the model the
                            // shape a cold turn does: [L] for LLMs, [1, L] for most VLMs.
                            func promptSuffix(from start: Int) -> LMInput {
                                LMInput(tokens: preparedInput.text.tokens[.ellipsis, start...])
                            }

                            switch decision {
                            case .prefillAll:
                                break

                            case .appendSuffix(let suffixStart, _):
                                input = promptSuffix(from: suffixStart)
                                cachedPromptTokenCount = suffixStart

                            case .appendSuffixToMain(let suffixStart, _):
                                input = promptSuffix(from: suffixStart)
                                cachedPromptTokenCount = suffixStart
                                // The speculative state does not represent the
                                // same continuation path. Preserve the authoritative
                                // target cache and use it alone for this turn.
                                draftKVCache = nil
                                mtpDrafterContinuation = nil
                                requiresMainOnlyContinuation = true

                            case .appendMediaSuffix(let suffixStart, _):
                                // A declined split was downgraded to `.rebuild`
                                // above, so this is always populated here.
                                if let mediaSuffixInput {
                                    input = mediaSuffixInput
                                }
                                cachedPromptTokenCount = suffixStart

                            case .trimToCommonPrefix(let prefixLength, _),
                                .restoreCheckpoint(let prefixLength):
                                // A declined split was downgraded to `.rebuild` above, so a
                                // media-carrying rewind always has its model-carved suffix.
                                input = mediaSuffixInput ?? promptSuffix(from: prefixLength)
                                cachedPromptTokenCount = prefixLength

                            case .trimToCommonPrefixMainOnly(let commonPrefixLength, _):
                                input = mediaSuffixInput ?? promptSuffix(from: commonPrefixLength)
                                cachedPromptTokenCount = commonPrefixLength
                                draftKVCache = nil
                                mtpDrafterContinuation = nil
                                requiresMainOnlyContinuation = true

                            case .rebuild:
                                currentConversation.checkpoints = .init()
                                kvCache = KVCacheStorage(
                                    try model.newCache(parameters: generateParameters),
                                    plan: kvCachePlan)
                                draftKVCache = nil
                                lmState = nil
                                mtpDrafterContinuation = nil
                            }

                            reusedMainCacheWithoutDraft =
                                !usesMTP && decision.reusesCachedPrefix
                                && speculationIsEligibleForParameters
                                && !willFallBackBeforeLoadingDraft
                                && draftKVCache == nil

                            // Usually the rendered prompt, but a protocol rule may
                            // keep generated tokens the cold render cannot reproduce.
                            switch decision {
                            case .appendSuffix(_, let representedTokens),
                                .appendSuffixToMain(_, let representedTokens),
                                .appendMediaSuffix(_, let representedTokens):
                                currentConversation.cachedTokens = representedTokens
                            case .prefillAll, .trimToCommonPrefix, .trimToCommonPrefixMainOnly,
                                .restoreCheckpoint, .rebuild:
                                currentConversation.cachedTokens = promptTokenIds
                            }
                            currentConversation.uncommittedTokens.removeAll()
                            currentConversation.transcriptBuiltCache = true
                            currentConversation.checkpoints.keep(
                                prefixing: currentConversation.cachedTokens)
                            conversation = currentConversation

                            let supportsCheckpoint: Bool
                            let needsCheckpoint: Bool
                            if let pipelineStage, pipelineStage.size > 1 {
                                let flags = pipelineStage.allMin([
                                    kvCache.supportsCheckpoint ? 1 : 0,
                                    kvCache.needsCheckpoint ? 0 : 1,
                                ])
                                supportsCheckpoint = flags[0] == 1
                                needsCheckpoint = supportsCheckpoint && flags[1] == 0
                            } else {
                                supportsCheckpoint = kvCache.supportsCheckpoint
                                needsCheckpoint = kvCache.needsCheckpoint
                            }
                            // A cache that trims back to any prefix needs no checkpoint to
                            // rewrite a turn. It still records the preamble, for
                            // `cache.preamble()`: its checkpoint holds only where to trim.
                            let canCheckpointPreamble =
                                generateParameters.prefill.chunking == .balanced
                                && !containsNewMedia && !carriesPreparedMedia
                                && draftKVCache == nil && input.text.mask == nil
                                && supportsCheckpoint
                            let canCheckpoint = canCheckpointPreamble && needsCheckpoint

                            // A fork past a long append, or one that sends it again, resumes
                            // before its last token. The prefill already stops there.
                            if canCheckpoint, templateMessages.last?.role == .user,
                                decision.reusesCachedPrefix, !decision.rewinds,
                                currentConversation.checkpoints.turn != nil
                            {
                                checkpointBeforeRemainder = currentConversation.checkpoints
                                    .shouldCheckpointAppend(
                                        input.text.cacheSequenceLength,
                                        promptLength: currentConversation.cachedTokens.count)
                            } else if canCheckpoint, let answering = templateMessages.last?.role,
                                answering == .user || answering == .tool
                            {
                                // A rewrite can drop prefilled reasoning or change a tool call.
                                // An attached cache has no turn checkpoint yet, so its first
                                // user turn takes one here, as a cold turn does.
                                let prefilledReasoning = modelConfiguration.reasoningConfig?
                                    .prefilledBlock(
                                        endingPrompt: promptTokenIds, tokenizer: tokenizer)
                                let heldBack = max(1, prefilledReasoning?.tokenCount ?? 0)
                                if input.text.cacheSequenceLength >= heldBack {
                                    checkpointPosition = input.text.cacheSequenceLength - heldBack
                                    checkpointAnswers = answering
                                }
                            }

                            // As in mlx-lm's server, the system prompt ends where this prompt parts
                            // from the instructions followed by an empty user message. Every
                            // conversation with these instructions and tools starts there, so a fork
                            // that starts another conversation resumes after it.
                            if currentConversation.checkpoints.preamble == nil,
                                canCheckpointPreamble,
                                templateMessages.last?.role == .user, let instructions,
                                let system = try? tokenizer.applyChatTemplate(
                                    messages: [
                                        ["role": "system", "content": instructions],
                                        ["role": "user", "content": ""],
                                    ],
                                    tools: tools, additionalContext: additionalContext)
                            {
                                let shared = zip(system, promptTokenIds).prefix { $0 == $1 }.count
                                // At 0 the cache already stops there, as one attached does.
                                let position = shared - cachedPromptTokenCount
                                if position >= 0,
                                    position < checkpointPosition ?? input.text.cacheSequenceLength
                                {
                                    preambleCheckpointPosition = position
                                }
                            }
                        }

                        guard input.text.tokens.size > 0 else {
                            throw ChatSessionError.emptyPreparedInput
                        }

                        try await loadOnDemandComponents(
                            pendingOnDemandComponents(
                                of: model, among: ModelComponent.needed(by: input)))
                        prefillStarted = true
                        // A raw cache cannot rebuild, so it pays for any copy. A transcript
                        // rebuilds instead, so it checkpoints only when that copies nothing.
                        let heldTokens = conversation.map {
                            Array($0.cachedTokens.prefix(kvCache.processedTokenCount))
                        }
                        if conversation == nil
                            || !(kvCache.checkpointCopiesState
                                || draftKVCache?.checkpointCopiesState == true),
                            (heldTokens?.count ?? kvCache.processedTokenCount)
                                == kvCache.processedTokenCount,
                            let mainCheckpoint = kvCache.checkpoint()
                        {
                            prefillStart = PrefillStart(
                                main: kvCache, mainCheckpoint: mainCheckpoint,
                                draft: draftKVCache.flatMap { draft in
                                    draft.checkpoint().map { (draft, $0) }
                                },
                                state: lmState, mtpDrafterContinuation: mtpDrafterContinuation,
                                cachedTokens: heldTokens,
                                allowsMTPRecovery: conversation?.allowsMTPRecovery)
                        }

                        // Select the token iterator based on speculative decoding configuration.
                        typealias GenerationRun = (
                            events: AsyncStream<T.Handler.Output>,
                            task: Task<SendableBox<RecordedGenerationResult>, Never>
                        )
                        let generation: GenerationRun
                        func startGeneration(_ iterator: consuming any TokenIteratorProtocol)
                            -> GenerationRun
                        {
                            // The prefill is done, and a pending checkpoint would copy on eviction.
                            prefillStart = nil
                            var base = TextToolTokenLoopHandler(
                                tokenizer: tokenizer,
                                stopStrings: modelConfiguration.effectiveStopStrings,
                                format: modelConfiguration.toolCallFormat ?? .json,
                                tools: toolValidationSchemas,
                                toolCallPolicy: generateParameters.toolCallPolicy,
                                reasoning: modelConfiguration.reasoningConfig.map {
                                    (config: $0, primedInside: reasoningPrimedInside)
                                })
                            base.cachedPromptTokenCount = cachedPromptTokenCount
                            base.speculativeDecodingFallbackReason =
                                speculativeDecodingFallbackReason
                            return MLXLMCommon.generateTaskRecordingTokens(
                                promptTokenCount: input.text.tokens.size,
                                modelConfiguration: modelConfiguration,
                                tokenizer: tokenizer,
                                iterator: iterator,
                                steering: steering,
                                handler: transformer.makeHandler(wrapping: base))
                        }

                        func defaultGeneration() throws -> GenerationRun {
                            // Seed the carried state and read back the post-prefill state so the
                            // next turn, or the next tool restart, anchors correctly.
                            let (iterator, prefillCheckpoints) = try makeTokenIterator(
                                input: input, model: model, cacheStorage: kvCache,
                                state: lmState,
                                parameters: generateParameters, components: components,
                                history: generateParameters.promptLookup.map { _ in
                                    preparedInput.text.tokens.asArray(Int.self)
                                },
                                checkpointsAt: [preambleCheckpointPosition, checkpointPosition]
                                    .compactMap { $0 },
                                checkpointsBeforeRemainder: checkpointBeforeRemainder)
                            lmState = iterator.state
                            if let tokens = conversation?.cachedTokens {
                                let preambleLength = preambleCheckpointPosition.map {
                                    cachedPromptTokenCount + $0
                                }
                                for prefill in prefillCheckpoints {
                                    let length = prefill.cache.processedTokenCount
                                    let checkpoint = Conversation.Checkpoint(
                                        tokens: Array(tokens.prefix(length)), prefill: prefill)
                                    if length == preambleLength {
                                        conversation?.checkpoints.preamble = checkpoint
                                    } else {
                                        conversation?.checkpoints.record(
                                            checkpoint, answering: checkpointAnswers)
                                    }
                                }
                            }

                            return startGeneration(iterator)
                        }

                        // Carried model state is safe to speculate on: the anchors position from
                        // the cache offset, which a rejected proposal rewinds along with the KV
                        // rows. Media is not — the draft would have to prefill the same images.
                        //
                        // A warm main cache with no draft cache is recoverable only when
                        // `reusedMainCacheWithoutDraft` says both can be rebuilt from the full
                        // input below. Without that ledger — a session restored from a snapshot —
                        // there is nothing to re-prefill the draft from, and handing mismatched
                        // caches to the iterator would throw rather than fall back.
                        let mtpStateIsRecoverable =
                            !mtpIsStateful || kvCache.processedTokenCount == 0
                            || (mtpDrafterContinuation?.targetProcessedTokenCount
                                == kvCache.processedTokenCount)
                        let draftCacheIsRecoverable =
                            usesMTP
                            ? mtpStateIsRecoverable
                            : draftKVCache != nil || kvCache.processedTokenCount == 0
                                || reusedMainCacheWithoutDraft
                        if carriesPreparedMedia || !draftCacheIsRecoverable {
                            // Drop the draft cache as `.appendSuffixToMain` does: retaining it
                            // would leave it at an offset the main cache never visits.
                            draftKVCache = nil
                            mtpDrafterContinuation = nil
                            requiresMainOnlyContinuation = true
                        }

                        if let diffusionModel = model as? any BlockDiffusionLanguageModel {
                            guard speculativeDecoding == nil else {
                                throw GenerateError.unsupportedSpeculativeDecoding(
                                    String(describing: type(of: model)))
                            }
                            let iterator = try BlockDiffusionTokenIterator(
                                input: input, model: diffusionModel, cacheStorage: kvCache,
                                parameters: generateParameters, components: components)
                            generation = startGeneration(iterator)
                        } else if !speculationIsEligibleForParameters
                            || requiresMainOnlyContinuation
                        {
                            if speculativeDecoding != nil {
                                if !speculationIsEligibleForParameters {
                                    speculativeDecodingFallbackReason = .unsupportedSampling
                                } else if carriesPreparedMedia {
                                    speculativeDecodingFallbackReason = .unsupportedMedia
                                } else {
                                    speculativeDecodingFallbackReason = .unavailableContinuation
                                }
                            }
                            generation = try defaultGeneration()
                        } else if let speculativeDecoding,
                            case .mtp(_, let blockSize, let sizing) = speculativeDecoding.strategy,
                            let drafter = mtpDrafter
                        {
                            conversation?.allowsMTPRecovery = false
                            do {
                                let iterator = try MTPSpeculativeTokenIterator(
                                    input: input,
                                    mainModel: model,
                                    drafter: drafter,
                                    mainCacheStorage: kvCache,
                                    mainState: lmState,
                                    mtpContinuation: mtpDrafterContinuation,
                                    parameters: generateParameters,
                                    blockSize: blockSize,
                                    blockSizing: sizing,
                                    components: components
                                )

                                generation = startGeneration(iterator)
                            } catch MTPInitializationError.unsupportedSpeculativeCache {
                                mtpDrafterContinuation = nil
                                speculativeDecodingFallbackReason = .unsupportedCache
                                generation = try defaultGeneration()
                            }
                        } else if let speculativeDecoding {
                            var shouldFallBackBeforeLoadingDraft = false
                            if let memoryEvaluation = speculativeMemoryEvaluation {
                                if !memoryEvaluation.shouldUseSpeculativeDecoding {
                                    if memoryEvaluation.action == .fail {
                                        throw SpeculativeDecodingMemoryError(
                                            evaluation: memoryEvaluation)
                                    }

                                    shouldFallBackBeforeLoadingDraft = true
                                }
                            }

                            if shouldFallBackBeforeLoadingDraft {
                                speculativeDecodingFallbackReason = .memoryBudgetExceeded
                                generation = try defaultGeneration()
                            } else {
                                let cachedDraftContainer = await loadedDraftModel.read { $0 }
                                let draftContainer: ModelContainer
                                if let cachedDraftContainer {
                                    draftContainer = cachedDraftContainer
                                } else {
                                    draftContainer = try await speculativeDecoding.loadDraftModel()
                                }

                                let draftModel = await draftContainer.perform { context in
                                    SendableBox(context.model)
                                }.consume()

                                guard !draftModel.capabilities.contains(.blockDiffusion) else {
                                    throw GenerateError.unsupportedSpeculativeDecoding(
                                        String(describing: type(of: draftModel)))
                                }

                                let memoryEvaluation = speculativeDecoding.memoryPolicy?.evaluate(
                                    mainModel: model,
                                    draftModel: draftModel)

                                if let memoryEvaluation,
                                    !memoryEvaluation.shouldUseSpeculativeDecoding
                                {
                                    if memoryEvaluation.action == .fail {
                                        throw SpeculativeDecodingMemoryError(
                                            evaluation: memoryEvaluation)
                                    }

                                    speculativeDecodingFallbackReason = .memoryBudgetExceeded
                                    generation = try defaultGeneration()
                                } else {
                                    if cachedDraftContainer == nil {
                                        await loadedDraftModel.update { storedDraftModel in
                                            if storedDraftModel == nil {
                                                storedDraftModel = draftContainer
                                            }
                                        }
                                    }

                                    if reusedMainCacheWithoutDraft {
                                        // The main cache took a suffix-only path, but
                                        // speculation was admitted without a matching
                                        // draft cache. Rebuild both from the full input.
                                        kvCache = KVCacheStorage(
                                            try model.newCache(parameters: generateParameters),
                                            plan: kvCachePlan)
                                        draftKVCache = nil
                                        lmState = nil
                                        input = preparedInput
                                        cachedPromptTokenCount = 0
                                        try await loadOnDemandComponents(
                                            pendingOnDemandComponents(
                                                of: model, among: ModelComponent.needed(by: input)))
                                    }

                                    // Allocate the draft KV cache once and reuse it across turns,
                                    // exactly like the main model's KV cache.
                                    if draftKVCache == nil {
                                        draftKVCache = KVCacheStorage(
                                            try draftModel.newCache(
                                                parameters: generateParameters),
                                            plan: kvCachePlan)
                                    }

                                    let iterator = try SpeculativeTokenIterator(
                                        input: input,
                                        mainModel: model,
                                        draftModel: draftModel,
                                        mainCacheStorage: kvCache,
                                        draftCacheStorage: draftKVCache!,
                                        mainState: lmState,
                                        parameters: generateParameters,
                                        numDraftTokens: speculativeDecoding.numDraftTokens,
                                        components: components
                                    )
                                    // Carry the post-prefill state, as the standard path does,
                                    // so the next turn keeps its anchor.
                                    lmState = iterator.state

                                    generation = startGeneration(iterator)
                                }
                            }
                        } else {
                            // Standard path for stateful, media, or unsynchronized cache input.
                            generation = try defaultGeneration()
                        }

                        var toolCalls = toolDispatch.map {
                            ToolCallBatch(
                                options: generateParameters.toolCallPolicy.dispatch, dispatch: $0)
                        }
                        var assistant = AssistantGeneration(
                            prefilledReasoningStartDelimiter: prefilledReasoningStartDelimiter)

                        func emit(_ value: R) -> Bool {
                            if case .terminated = continuation.yield(value) {
                                assistant.wasTerminatedByConsumer = true
                                generation.task.cancel()
                                return false
                            }
                            return true
                        }

                        if !applyingSteering.isEmpty {
                            let applied = Generation.steering(.applied(applyingSteering.map(\.id)))
                            applyingSteering.removeAll()
                            if let value = transform(.init(generation: applied)) { _ = emit(value) }
                        }

                        for await event in generation.events {
                            if let item = event.generation {
                                assistant.consume(item)

                                if let toolCall = item.toolCall, toolCalls != nil {
                                    toolCalls?.append(toolCall)
                                    continue
                                }
                                // The step will throw, so stop the calls it already started.
                                if item.rejectedToolCall != nil { toolCalls?.cancel() }
                            }
                            if let value = transform(event), !emit(value) { break }
                        }

                        // The generation task is unstructured, so cancellation of
                        // this task (stream onTermination) does not propagate to
                        // it. Without an explicit cancel, awaiting its value
                        // would wait for the FULL generation while holding the
                        // cache lock — deadlocking the session's next call (e.g.
                        // a caller that cancels mid-stream and immediately asks
                        // again). The generate loop checks Task.isCancelled per
                        // token, so this stops it promptly.
                        if Task.isCancelled {
                            assistant.wasTerminatedByConsumer = true
                            generation.task.cancel()
                        }

                        // wait for the task to complete -- this is important in
                        // the case where we broke the loop early as the generation
                        // work may continue (briefly) and use the KVCache
                        let generationResult = await generation.task.value
                        needsExecutionFence = false
                        let completedGeneration = generationResult.consume()
                        let generatedTokens = completedGeneration.generatedTokens
                        lmState = completedGeneration.state
                        mtpDrafterContinuation =
                            completedGeneration.mtpDrafterContinuation

                        if var currentConversation = conversation {
                            let recordedAssistant = currentConversation.record(
                                assistant,
                                generatedTokens: generatedTokens,
                                processedTokenCount: kvCache.processedTokenCount)
                            if !recordedAssistant {
                                // The target ledger is invalidated below, so an MTP witness tied
                                // to that boundary must not escape this generation pass.
                                mtpDrafterContinuation = nil
                                if let conversationMessageCountBeforePending {
                                    // A cancelled or empty generation did not commit an
                                    // assistant turn. Roll back this restart's pending input
                                    // so a later request cannot produce invalid role sequences
                                    // such as user/user on strict chat templates.
                                    currentConversation.messages.removeSubrange(
                                        conversationMessageCountBeforePending...)
                                    currentConversation.messages.append(
                                        contentsOf: committedToolResults)
                                }
                            }
                            if mtpDrafterContinuation != nil {
                                currentConversation.allowsMTPRecovery = true
                            }
                            conversation = currentConversation
                        }

                        // Commit the whole continuation aggregate before any tool dispatch,
                        // restart, or error path can leave this generation pass.
                        cache = .kvcache(
                            .init(
                                main: kvCache,
                                draft: draftKVCache,
                                state: lmState,
                                mtpDrafterContinuation: mtpDrafterContinuation,
                                conversation: conversation))
                        recordedStep = true

                        if let rejection = assistant.rejectedToolCalls.first,
                            failOnRejectedToolCall || toolDispatch != nil
                        {
                            throw RejectedToolCallError(rejection)
                        }

                        // dispatch all tool calls from this generation pass
                        if let batch = toolCalls.take(), !batch.isEmpty, !Task.isCancelled {
                            let calls = batch.calls
                            if conversation == nil {
                                pendingMessages.append(.assistant("", toolCalls: calls))
                            }
                            try await batch.results { result in
                                pendingMessages.append(result)
                                dispatchedResults.append(result)
                                if generateParameters.toolCallPolicy.dispatch.contains(
                                    .prefillResult),
                                    speculativeDecoding == nil, draftKVCache == nil
                                {
                                    needsExecutionFence = true
                                    // Only a saving: if it fails, the next step prefills the results.
                                    _ = try? await conversation?.prefill(
                                        dispatchedResults, into: kvCache, state: &lmState,
                                        model: model,
                                        parameters: generateParameters.prefill,
                                        policy: promptCachePolicy,
                                        format: modelConfiguration.toolCallFormat
                                    ) { messages in
                                        try await processor.prepare(
                                            input: UserInput(
                                                chat: leadingMessages + messages,
                                                processing: processing, tools: tools,
                                                additionalContext: additionalContext))
                                    }
                                }
                            }
                        }

                        try Task.checkCancellation()
                        // Let the assistant answer tool results before adding a user turn.
                        // An interrupted response takes no more instructions.
                        if !pendingMessages.contains(where: { $0.role == .tool }) {
                            applyingSteering = try steering.take(
                                closeIfEmpty: pendingMessages.isEmpty)
                        }
                        if !applyingSteering.isEmpty {
                            // This step cannot carry the instructions into a new user
                            // message. Report them and let the response finish; the
                            // client still has its output and can resubmit.
                            let blocked: SteeringError?
                            if conversation == nil {
                                blocked = .notSteerable
                            } else if !assistant.toolCalls.isEmpty && toolDispatch == nil {
                                blocked = .toolResultsRequired
                            } else if !assistant.shouldRecord {
                                blocked = .emptyResponse
                            } else {
                                blocked = nil
                            }

                            if let blocked {
                                reportSteeringFailure(applyingSteering, blocked)
                                applyingSteering.removeAll()
                            } else {
                                pendingMessages.append(
                                    .user(applyingSteering.map(\.text).joined(separator: "\n\n")))
                            }
                        }
                        finishedStep = true
                    }

                    // Instructions accepted after the last step drained the mailbox,
                    // including a batch this response reported as failed above.
                    reportSteeringFailure(try steering.closeAndTake(), .responseEnded)

                    // Store the carried state back alongside the KV cache so
                    // the next turn resumes with correct position anchoring.
                    cache = .kvcache(
                        .init(
                            main: kvCache,
                            draft: draftKVCache,
                            state: lmState,
                            mtpDrafterContinuation: mtpDrafterContinuation,
                            conversation: conversation))

                    continuation.finish()
                }
            } catch {
                // Close the mailbox before the consumer observes the error, so a
                // client that reacts by steering is told the response has ended.
                steering.finish()
                continuation.finish(throwing: error)
            }
        }

        steering.setTask(task)
        continuation.onTermination = { termination in
            if case .cancelled = termination {
                steering.cancel()
                task.cancel()
            }
        }

        return stream
    }

    /// Produces a streaming response to a prompt.
    ///
    /// - Parameters:
    ///   - prompt: the user prompt
    ///   - image: optional image (for use with VLMs)
    ///   - video: optional video (for use with VLMs)
    ///   - audio: optional audio (for use with VLMs)
    /// - Returns: a stream of string chunks from the model
    public func streamResponse(
        to prompt: String,
        image: UserInput.Image? = nil,
        video: UserInput.Video? = nil,
        audio: UserInput.Audio? = nil
    ) -> AsyncThrowingStream<String, Error> {
        streamResponse(
            to: prompt,
            images: image.map { [$0] } ?? [],
            videos: video.map { [$0] } ?? [],
            audios: audio.map { [$0] } ?? [],
        )
    }

    /// Clear the session history and cache, preserving system instructions.
    public func clear() async {
        await cacheContent.update { cache in
            cache = .empty
        }
    }

    /// Evict inference caches while retaining the conversation and session configuration.
    ///
    /// Waits for current generation to finish. The next response rebuilds context from the
    /// transcript, as a session initialized with that history would. This does not preserve
    /// exact warm-cache continuation or clear the process-wide allocator cache. Retained media
    /// and caches shared with forks may keep memory alive. To resume warm instead, move the
    /// cache out with ``PromptCache/detach()`` and back with ``PromptCache/attach(_:)``.
    ///
    /// - Throws: ``ChatSessionError/noHistoryAvailable`` for a raw cache without a transcript.
    public nonisolated(nonsending) func evict() async throws {
        try await cacheContent.update { cache in
            guard case .kvcache(let stored) = cache else { return }
            guard stored.conversation != nil else {
                throw ChatSessionError.noHistoryAvailable
            }
            _ = cache.detach()
        }
    }

    /// Prefill tool results while the calls after them still run.
    ///
    /// Use this when the application runs tools itself. After a response ends with
    /// tool calls, pass the results that have returned, in call order, while the
    /// calls after them still run. The session prefills the tokens a later result
    /// cannot change, so the response that delivers every result prefills only the
    /// rest. Send that response the same result messages.
    ///
    /// It prefills nothing when that is not safe: the conversation carries media, the
    /// session uses speculative decoding, the response format keeps tokens the chat
    /// template does not render, or the cache can neither trim the tokens nor return to
    /// a checkpoint before them. It also prefills nothing when `results` answer every
    /// call. A response in progress finishes first. See <doc:tool-dispatch>.
    ///
    /// Cancelling the task stops the prefill between pieces of at most the prefill step size
    /// and throws `CancellationError`. The pieces it completed stay in the cache, so the next
    /// response does not prefill them.
    ///
    /// - Returns: the number of tokens prefilled.
    @discardableResult
    public nonisolated(nonsending) func prefill(
        toolResults results: [Chat.Message]
    ) async throws -> Int {
        guard speculativeDecoding == nil else { return 0 }
        let results = SendableBox(results)
        return try await cacheContent.update {
            [model, instructions, processing, tools, additionalContext, generateParameters]
            cache in
            guard case .kvcache(var stored) = cache, stored.draft == nil,
                stored.main.plan == (try generateParameters.kvCachePlan())
            else { return 0 }

            let configuration = await model.configuration
            let tokenizer = await model.tokenizer
            let processor = await model.processor
            let languageModel = await model.perform { SendableBox($0.model) }.consume()
            let leadingMessages: [Chat.Message] = instructions.map { [.system($0)] } ?? []
            // Wait for queued work on the cache before releasing it, as a response does.
            let executionStream = StreamOrDevice.default.stream
            defer { executionStream.synchronize() }
            defer { cache = .kvcache(stored) }
            return try await stored.conversation?.prefill(
                results.consume(), into: stored.main, state: &stored.state,
                model: languageModel, parameters: generateParameters.prefill,
                policy: PromptCacheReusePolicy(
                    protocolRules: configuration.toolCallFormat?
                        .promptCacheReuseRules(tokenizer: tokenizer) ?? []),
                format: configuration.toolCallFormat
            ) { messages in
                try await processor.prepare(
                    input: UserInput(
                        chat: leadingMessages + messages, processing: processing, tools: tools,
                        additionalContext: additionalContext))
            } ?? 0
        }
    }

    /// Create a session that starts from a copy of this session's cache.
    ///
    /// Each session continues without affecting the other. Copying is cheap: they share the
    /// cache's arrays until one of them writes. Once either loads the draft model for
    /// speculative decoding, both use it.
    ///
    /// Without `history`, the new session continues this conversation, which branches it.
    /// With `history`, it holds that conversation instead. Its first response keeps only the
    /// part of the cache that its prompt starts with, and prefills the rest of the prompt.
    /// Conversations that share instructions and tools therefore prefill them once:
    ///
    /// ```swift
    /// let session = ChatSession(model, instructions: instructions, tools: tools)
    /// _ = try await session.respond(to: "What time is it?")
    ///
    /// let next = await session.fork(history: [])
    /// _ = try await next.respond(to: "What is the weather like?")
    /// ```
    ///
    /// A transcript with images, videos or audios, in either session, starts from an empty
    /// cache: their placeholder tokens are the same for different media, so they cannot
    /// prove the cached prefix matches.
    ///
    /// The new session copies this session's configuration, which can be changed before it
    /// responds. A response in progress finishes before the cache is copied.
    ///
    /// - Parameter history: the conversation the new session holds, or `nil` to continue
    ///   this one
    /// - Returns: a session that owns a copy of this session's cache
    public nonisolated(nonsending) func fork(history: [Chat.Message]? = nil) async -> ChatSession {
        let forked = await cacheContent.read { cache in
            SendableBox(history.map(cache.replacingTranscript) ?? cache.copy())
        }.consume()
        return ChatSession(forking: self, cache: forked)
    }

    /// The session's prompt cache: copies of its checkpoints, and moving the cache in and out.
    ///
    /// ```swift
    /// // Keep where an idle conversation stands, also across a relaunch:
    /// if let turn = await session.cache.turn() {
    ///     try savePromptCache(url: url, snapshot: turn)
    /// }
    ///
    /// // Later:
    /// let resumed = ChatSession(model, instructions: instructions, history: history)
    /// try await resumed.cache.attach(loadPromptCacheSnapshot(url: url))
    /// ```
    public var cache: PromptCache { PromptCache(session: self) }

    /// Move this session's cache out, keeping the conversation it holds.
    @available(*, deprecated, renamed: "cache.detach()")
    public nonisolated(nonsending) func detachCache() async -> sending PromptCacheSnapshot? {
        await cache.detach()
    }

    /// Copy this session's cache as it stood after the instructions and the tools.
    @available(*, deprecated, renamed: "cache.preamble()")
    public nonisolated(nonsending) func preambleCache() async -> sending PromptCacheSnapshot? {
        await cache.preamble()
    }

    /// Continue from a cache built elsewhere, such as one taken with ``PromptCache/detach()``.
    @available(*, deprecated, renamed: "cache.attach(_:)")
    public nonisolated(nonsending) func attachCache(
        _ promptCache: consuming PromptCacheSnapshot
    ) async throws {
        try await cache.attach(promptCache)
    }

    /// Wait for registered response runners and exclusive access to the KVCache.
    ///
    /// Use this after cancelling a stream consumer to await inference and GPU cleanup.
    nonisolated(nonsending) public func synchronize() async {
        await steeringRequests.synchronize()
        await cacheContent.read { _ in }
    }

    /// Return the legacy runtime-only view of the configured KV-cache strategy.
    ///
    /// The report is `nil` until a typed or legacy cache configuration exists,
    /// or when the session currently stores history rather than a realized cache.
    @available(*, deprecated, message: "Use cacheStatus() for unified cache diagnostics.")
    public func kvCacheRuntimeReport() async throws -> KVCacheRuntimeReport? {
        let kvCachePlan = try generateParameters.kvCachePlan()
        return try await cacheContent.read { cache in
            guard case .kvcache(let stored) = cache else { return nil }
            try stored.requirePlan(kvCachePlan)
            _ = try stored.main.plan.validated(stored.main.cache)
            return stored.main.plan.report(for: stored.main)
        }
    }

    /// Visit the current cache value, if realized as a `[KVCache]`.
    ///
    /// This method is meant for test support.
    func withCache<R: Sendable>(_ body: @Sendable ([KVCache]?) async throws -> R) async rethrows
        -> R?
    {
        try await cacheContent.read { cache in
            switch cache {
            case .kvcache(let stored):
                return try await body(stored.main.cache)
            default:
                return try await body(nil)
            }
        }
    }

    /// Return model-wide cache progress for test support.
    func cacheProgress() async -> (main: Int, draft: Int?)? {
        await cacheContent.read { cache in
            guard case .kvcache(let stored) = cache else { return nil }
            return (
                main: stored.main.processedTokenCount,
                draft: stored.draft?.processedTokenCount
            )
        }
    }

    /// Synchronizes cache rewind limits across pipeline ranks so every rank makes the same
    /// cache reuse decision.
    private static func coordinatedCacheLimits(
        stage: PipelineStage?,
        maxTrimCount: Int,
        checkpointLength: Int?
    ) -> (maxTrimCount: Int, checkpointLength: Int?) {
        guard let stage, stage.size > 1 else {
            return (maxTrimCount, checkpointLength)
        }
        let clampedTrim = Int32(clamping: maxTrimCount)
        let clampedCheckpoint = checkpointLength.map { Int32(clamping: $0) } ?? -1
        let synced = stage.allMin([clampedTrim, clampedCheckpoint])
        return (Int(synced[0]), synced[1] >= 0 ? Int(synced[1]) : nil)
    }

    /// Saves the current KV cache to disk.
    @available(*, deprecated, renamed: "cache.save(to:)")
    public func saveCache(to url: URL) async throws {
        try await cache.save(to: url)
    }
}

/// Errors thrown by ``ChatSession``.
public enum ChatSessionError: LocalizedError {
    /// ``ChatSession/PromptCache/save(to:)`` was called before any generation occurred.
    case noCacheAvailable
    /// A raw cache has no transcript from which to rebuild after eviction, or after a
    /// cancelled prefill left it unusable.
    case noHistoryAvailable
    /// The processor produced no tokens for generation.
    case emptyPreparedInput
    /// The cache was realized under a different KV-cache configuration.
    case kvCacheConfigurationChanged(
        previous: KVCacheConfiguration?,
        requested: KVCacheConfiguration?
    )

    public var errorDescription: String? {
        switch self {
        case .noCacheAvailable:
            "No KV cache is available. Call respond() or streamResponse() before cache.save(to:)."
        case .noHistoryAvailable:
            "Cannot rebuild a cache without its conversation history. Clear the session to start a new conversation, or restore the prompt cache in a new session."
        case .emptyPreparedInput:
            "The chat template produced no uncached tokens for generation."
        case .kvCacheConfigurationChanged:
            "KV-cache configuration changed after the session cache was realized. Clear the session or respond() to rebuild the cache from its retained transcript."
        }
    }
}

extension [Chat.Message] {
    /// Whether any message carries images, videos or audios.
    ///
    /// Their placeholder tokens are the same for different media, so a transcript that
    /// carries any cannot be matched to a cache token by token.
    fileprivate var carriesMedia: Bool {
        contains { !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty }
    }
}

extension ChatSession {
    /// A view of a ``ChatSession``'s prompt cache, from ``ChatSession/cache``.
    ///
    /// Each method waits for a response in progress to finish. The copies, ``preamble()`` and
    /// ``turn()``, leave the session's cache as it is. A copy holds the cache, its model state
    /// and the tokens it represents, so ``savePromptCache(url:snapshot:)`` can write it and
    /// ``attach(_:)`` can resume from it, in this session or another one of the same model.
    public struct PromptCache {
        fileprivate let session: ChatSession

        /// Copy the cache as it stood after the instructions and the tools.
        ///
        /// Every conversation with the same instructions and tools starts with these tokens, so a
        /// new conversation can continue from the copy instead of prefilling them, also after a
        /// relaunch:
        ///
        /// ```swift
        /// if let preamble = await session.cache.preamble() {
        ///     try savePromptCache(url: url, snapshot: preamble)
        /// }
        ///
        /// // Later, or after a relaunch:
        /// let next = ChatSession(model, instructions: instructions, tools: tools)
        /// try await next.cache.attach(loadPromptCacheSnapshot(url: url))
        /// _ = try await next.respond(to: "What is the weather like?")  // prefills only the message
        /// ```
        ///
        /// A conversation with other instructions or tools reuses only the tokens it shares with
        /// the copy. A session that continues from the copy takes the checkpoints of a session
        /// that prefilled the preamble, so its next turns and its forks resume from the same
        /// places.
        ///
        /// - Returns: the copy, or `nil` when the session kept no checkpoint after the
        ///   instructions, as before its first response to a user message
        public nonisolated(nonsending) func preamble() async -> sending PromptCacheSnapshot? {
            await session.cacheContent.read { cache in
                SendableBox(cache.snapshot(at: \.preamble))
            }.consume()
        }

        /// Copy the cache as it stood before the reply to the last user message.
        ///
        /// Every later prompt of the conversation starts with these tokens, even when the chat
        /// template renders the reply differently, as when it drops the reply's reasoning. A
        /// session that holds the conversation and continues from the copy therefore prefills
        /// only that reply and what follows it, for any cache: one that cannot trim, such as a
        /// rotated sliding window or the state of a recurrent layer, resumes too.
        ///
        /// ```swift
        /// // Keep an idle conversation, also across a relaunch:
        /// if let turn = await session.cache.turn() {
        ///     try savePromptCache(url: url, snapshot: turn)
        /// }
        ///
        /// // Later:
        /// let resumed = ChatSession(model, instructions: instructions, history: history)
        /// try await resumed.cache.attach(loadPromptCacheSnapshot(url: url))
        /// ```
        ///
        /// The session keeps this checkpoint only for a cache that cannot trim back to every
        /// prefix. A cache that can trim needs none: ``detach()`` on a ``ChatSession/fork(history:)``
        /// gives the whole cache, and the next prompt trims it to where the two differ.
        ///
        /// - Returns: the copy, or `nil` when the session kept no checkpoint before the reply,
        ///   as for a cache that can trim, a prompt with media, or a session with a draft model
        public nonisolated(nonsending) func turn() async -> sending PromptCacheSnapshot? {
            await session.cacheContent.read { cache in
                SendableBox(cache.snapshot(at: \.turn))
            }.consume()
        }

        /// Move the cache out, keeping the conversation it holds.
        ///
        /// The session can still respond: without a cache, its next response prefills the whole
        /// conversation, as after ``ChatSession/evict()``. Attaching the snapshot again with
        /// ``attach(_:)`` can avoid that, so an application can keep the caches of idle
        /// conversations outside their sessions — on disk with
        /// ``savePromptCache(url:snapshot:)``, for example — and bring one back when its
        /// conversation resumes. Moving copies nothing, and the snapshot can be handed to
        /// another task to write.
        ///
        /// The snapshot carries the tokens its cache represents, or none when the session cannot
        /// vouch for them, as for a session restored from a raw cache.
        ///
        /// The snapshot omits the draft cache and any MTP drafter continuation. After
        /// reattaching it, the session may reuse a matching main cache prefix with or without
        /// speculation, depending on the drafter. Some drafters require a full prefill to resume
        /// speculation.
        ///
        /// The snapshot also omits checkpoints. If the prompt diverges beyond where the cache
        /// can trim, as when a template drops a past reply's reasoning, the session rebuilds
        /// the cache after an attach. ``turn()`` gives a copy that resumes such a cache.
        ///
        /// - Returns: the session's cache, or `nil` when it holds none
        public nonisolated(nonsending) func detach() async -> sending PromptCacheSnapshot? {
            await session.cacheContent.update { cache in
                SendableBox(cache.detach())
            }.consume()
        }

        /// Continue from a cache built elsewhere, such as one taken with ``detach()``.
        ///
        /// The cache replaces the one the session holds, and its tokens are matched to the prompt
        /// the session renders, as for ``ChatSession/fork(history:)``: the next response reuses
        /// the cache up to the first token that differs and prefills the rest. A cache saved to
        /// disk therefore resumes its conversation in a new session:
        ///
        /// ```swift
        /// let promptCache = try loadPromptCacheSnapshot(url: url)
        /// let session = ChatSession(model, instructions: instructions, history: history)
        /// try await session.cache.attach(promptCache)
        /// ```
        ///
        /// A transcript with images, videos or audios starts from an empty cache instead: their
        /// placeholder tokens are the same for different media, so they cannot prove the cache
        /// matches. A snapshot without tokens has nothing to match, so it continues as a
        /// fragment, like a session created with a `promptCache`, and only a session without a
        /// transcript accepts it.
        ///
        /// The cache must come from this model. The next response rebuilds a cache whose plan or
        /// layer kinds differ from the ones the session's ``ChatSession/generateParameters``
        /// create, as it does when a cached conversation's configuration changes.
        ///
        /// - Parameter promptCache: the cache to continue from
        /// - Throws: if the cache does not fit the session's cache configuration, its tokens
        ///   disagree with the positions it holds, or it has no tokens and the session holds a
        ///   transcript
        public nonisolated(nonsending) func attach(
            _ promptCache: consuming PromptCacheSnapshot
        ) async throws {
            let plan = try session.generateParameters.kvCachePlan()
            let promptCache = SendableBox(promptCache)
            try await session.cacheContent.update { cache in
                cache = try .adopting(
                    promptCache.consume(), transcript: cache.transcript, plan: plan)
            }
        }

        /// Save the cache to disk.
        ///
        /// Use ``loadPromptCacheSnapshot(url:)`` and an initializer that accepts a `promptCache`
        /// to restore the saved cache and model state in a future session.
        ///
        /// > Important: This saves the KV state and the tokens it represents, not the structured
        /// > transcript retained by `ChatSession`. A session created with the loaded snapshot
        /// > therefore uses fragment-based continuation and is not suitable for
        /// > conversation-aware structured tool continuations. Persist the messages separately,
        /// > restore them with a history initializer, and hand that session the snapshot with
        /// > ``attach(_:)`` when the transcript is required.
        ///
        /// - Parameter url: the file URL to write the cache to
        /// - Throws: ``ChatSessionError/noCacheAvailable`` if no generation has occurred yet,
        ///   or any error thrown by the underlying file write
        public func save(to url: URL) async throws {
            try await session.cacheContent.read { cache in
                switch cache {
                case .kvcache(let stored):
                    try savePromptCache(
                        url: url, cache: stored.main.cache, state: stored.state,
                        tokens: stored.representedTokens)
                default:
                    throw ChatSessionError.noCacheAvailable
                }
            }
        }
    }
}
