// Copyright © 2025 Apple Inc.

import Foundation

/// How a newly rendered prompt should be reconciled with the tokens a live
/// KV cache already represents.
///
/// A decision describes *what* to do; applying it (trimming, rebuilding,
/// prefilling) belongs to whoever owns the caches.
enum PromptCacheReuseDecision: Equatable {

    /// Feed the whole prompt. The cache holds nothing worth reusing.
    case prefillAll

    /// The cache already represents a usable prefix. Feed only
    /// `promptTokens[suffixStart...]`; afterwards the cache represents
    /// `representedTokens`.
    ///
    /// `representedTokens` is not necessarily the rendered prompt. A response
    /// protocol may keep generated tokens that a cold template render cannot
    /// reproduce, in which case the ledger diverges from the render by design.
    case appendSuffix(suffixStart: Int, representedTokens: [Int])

    /// Feed a suffix into the main cache while discarding unusable speculative
    /// state (an ordinary draft cache or an MTP continuation). The current
    /// generation must use the main model only.
    case appendSuffixToMain(suffixStart: Int, representedTokens: [Int])

    /// The cache already represents a usable prefix, but this turn introduces
    /// new media, so a plain token slice would drop the payload that belongs
    /// to the suffix. Ask the model to split its own prepared input at
    /// `suffixStart`; afterwards the cache represents `representedTokens`.
    ///
    /// Only the model knows which part of a prepared input belongs to the
    /// suffix, so this decision -- like ``trimToCommonPrefix`` -- can fail while
    /// being applied. A model that declines the split must be downgraded to
    /// ``rebuild`` before prefilling.
    case appendMediaSuffix(suffixStart: Int, representedTokens: [Int])

    /// Rewind every cache by `trimCount` (down to `commonPrefixLength`), then
    /// feed `promptTokens[commonPrefixLength...]`.
    case trimToCommonPrefix(commonPrefixLength: Int, trimCount: Int)

    /// Rewind only the target cache, discard speculative state, and continue
    /// target-only from the common prefix.
    case trimToCommonPrefixMainOnly(commonPrefixLength: Int, trimCount: Int)

    /// Return the main cache and its carried model state to the checkpoint
    /// taken after `prefixLength` tokens, then feed `promptTokens[prefixLength...]`.
    /// A cache that refuses the checkpoint must be downgraded to ``rebuild``.
    case restoreCheckpoint(prefixLength: Int)

    /// The cache cannot be reconciled with this prompt. Discard it, drop any
    /// carried model state, and feed the whole prompt.
    case rebuild

    /// `true` when a non-empty cached prefix is carried into this turn.
    var reusesCachedPrefix: Bool {
        switch self {
        case .appendSuffix, .appendSuffixToMain, .appendMediaSuffix, .trimToCommonPrefix,
            .trimToCommonPrefixMainOnly, .restoreCheckpoint:
            return true
        case .prefillAll, .rebuild:
            return false
        }
    }

    /// `true` when applying this decision drops cached positions past the reused prefix.
    var rewinds: Bool {
        switch self {
        case .trimToCommonPrefix, .trimToCommonPrefixMainOnly, .restoreCheckpoint:
            return true
        case .prefillAll, .appendSuffix, .appendSuffixToMain, .appendMediaSuffix, .rebuild:
            return false
        }
    }
}

/// The prompt-side facts of one turn that affect cache reuse.
struct PromptCacheTurn: Sendable {
    /// The full rendered prompt for this turn.
    var promptTokens: [Int]

    /// This turn's messages introduce new media, so the cached text prefix is
    /// no longer a valid prefix of the model's actual input.
    var carriesNewMedia: Bool = false

    /// The prepared input contains image/video/audio tensors, which a rewind can
    /// only feed through the model's own split.
    var carriesPreparedMedia: Bool = false

    /// The prepared input carries an explicit attention mask; a partial prefill
    /// would apply it against the wrong positions.
    var carriesAttentionMask: Bool = false

    /// Per-call model state (e.g. M-RoPE deltas) is carried across turns. Such
    /// state describes the tokens the cache holds, so a rewind must take it back
    /// too.
    var carriesModelState: Bool = false

    /// This turn appends tool results to a transcript whose last assistant
    /// message issued tool calls, i.e. the generation loop is resuming rather
    /// than starting a new exchange.
    ///
    /// Response protocols that keep private per-turn state in the cache use
    /// this to recognize a restart they can splice onto.
    var isToolResultContinuation: Bool = false

    /// Generated tokens returned to the previous caller but not yet represented
    /// by the main cache. Speculative iterators can leave their final verifier
    /// sample in this state.
    var previousGenerationUncommittedTokens: [Int] = []

    /// Number of structured assistant tool-call messages represented by the
    /// rendered prompt. A protocol can compare this with raw control-token
    /// occurrences to reject ambiguous boundaries introduced by message text.
    var structuredToolCallCount: Int?

    /// The session is configured to use a draft model when possible. Protocol
    /// rules use this to avoid resuming from a private main-cache path with a
    /// missing or divergent draft cache.
    var usesSpeculativeDecoding: Bool = false

    /// The model can split a prepared input into a media-carrying suffix, so an
    /// append-only media turn, or a rewind whose prompt carries media, has a way
    /// to reuse the cached prefix. The session
    /// reports the capability here rather than the policy inspecting the model,
    /// which keeps the decision table free of MLX and session types.
    ///
    /// Capability is not a guarantee: the split may still be declined for a
    /// specific input, which the caller handles when applying the decision.
    var canSplitPreparedMedia: Bool = false

    /// The model can rewind its carried state to a shorter prefix, so that state
    /// does not stand in the way of rewinding the cache.
    ///
    /// Capability is not a guarantee: the model may still decline for a specific
    /// prefix, which the caller handles when applying the decision.
    var canRewindModelState: Bool = false
}

/// What speculative-cache reuse can safely accompany the authoritative main cache.
enum SpeculativeCacheReuseCapability: Sendable {
    /// Aligned speculative state can follow both suffix appends and target rewinds.
    case reusable

    /// Aligned speculative state can follow suffix appends, but a rewind must
    /// discard it and continue with the main cache only.
    case appendOnly

    /// Missing ordinary draft-model state can be reconstructed from the full prompt.
    case rebuildableFromPrompt

    /// Speculative state cannot be used, but the valid main cache may continue alone.
    case mainOnlyFallback

    /// Speculative state can neither be reused nor reconstructed for this prompt.
    case unavailable

    /// Whether an existing speculative continuation can be used without rebuilding it.
    var canContinueWithoutRebuild: Bool {
        switch self {
        case .reusable, .appendOnly:
            true
        case .rebuildableFromPrompt, .mainOnlyFallback, .unavailable:
            false
        }
    }
}

/// What the caches currently hold.
struct PromptCacheState: Sendable {
    /// Exact tokens the main cache represents, per the session's ledger. Empty
    /// means the ledger was invalidated and nothing may be spliced onto.
    var cachedTokens: [Int]

    /// Authoritative logical position of the main cache — the model-wide
    /// timeline maintained by ``KVCacheStorage``, not a per-entry offset.
    var processedTokenCount: Int

    /// The main cache's timeline agrees with the ledger length.
    var mainCacheIsAligned: Bool = false

    /// The valid operations available for the auxiliary speculative state.
    var speculativeReuseCapability: SpeculativeCacheReuseCapability = .unavailable

    /// Exact rewind limit across all participating layers.
    var maxTrimCount: Int = 0

    /// The length of a candidate checkpoint. Applying a restore must verify its
    /// token prefix and cache compatibility before reusing it.
    var checkpointLength: Int?

    /// The speculative state can return to the candidate checkpoint with the main cache.
    var speculativeStateFollowsCheckpoint = false
}

/// One reusability rule.
///
/// Returning `nil` means "this rule does not apply"; the policy then consults
/// the next rule. This is the extension point for response protocols whose
/// on-device token stream is not reproducible by a chat-template render.
protocol PromptCacheReuseRule: Sendable {
    func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision?
}

/// Decides how to reuse a KV cache across turns by consulting an ordered list
/// of rules.
///
/// The policy is free of MLX and session state, so the whole decision table can
/// be unit tested directly and the caller's only job is to *apply* the result.
struct PromptCacheReusePolicy: Sendable {

    /// Rules that apply to every model, in priority order.
    static let standardRules: [any PromptCacheReuseRule] = [
        ExtendCachedPrefixRule(),
        AppendOnlyMediaRule(),
        RewindToCommonPrefixRule(),
        RestoreCheckpointRule(),
    ]

    private let rules: [any PromptCacheReuseRule]

    /// - Parameter protocolRules: rules contributed by the model's response
    ///   protocol. They are consulted before the standard rules, because a
    ///   protocol that keeps unrenderable state in the cache must claim the
    ///   turn before generic prefix comparison is attempted on token streams
    ///   that are not comparable.
    init(protocolRules: [any PromptCacheReuseRule] = []) {
        self.rules = protocolRules + Self.standardRules
    }

    func decide(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision {
        for rule in rules {
            if let decision = rule.reuse(turn: turn, cache: cache) {
                return decision
            }
        }
        return .rebuild
    }
}

// MARK: - Standard rules

/// Appends the trailing tokens when the prompt strictly extends the cache.
struct ExtendCachedPrefixRule: PromptCacheReuseRule {
    func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision? {
        guard !cache.cachedTokens.isEmpty,
            cache.mainCacheIsAligned,
            !turn.carriesNewMedia,
            !turn.carriesAttentionMask,
            turn.promptTokens.count > cache.cachedTokens.count,
            turn.promptTokens.starts(with: cache.cachedTokens)
        else {
            return nil
        }

        if turn.usesSpeculativeDecoding {
            switch cache.speculativeReuseCapability {
            case .reusable, .appendOnly, .rebuildableFromPrompt:
                return .appendSuffix(
                    suffixStart: cache.cachedTokens.count,
                    representedTokens: turn.promptTokens)
            case .mainOnlyFallback:
                return .appendSuffixToMain(
                    suffixStart: cache.cachedTokens.count,
                    representedTokens: turn.promptTokens)
            case .unavailable:
                return nil
            }
        }

        return .appendSuffix(
            suffixStart: cache.cachedTokens.count, representedTokens: turn.promptTokens)
    }
}

/// Appends the trailing tokens when a turn adds media to an otherwise unchanged
/// transcript.
///
/// An append-only media turn extends the cached prefix exactly as a text turn
/// does, so ``ExtendCachedPrefixRule`` would accept it but for its
/// `carriesNewMedia` guard: a plain token slice drops the media payload that
/// belongs to the suffix. The split itself is the model's job, so this rule only
/// fires when the session reports the model can perform it.
///
/// Unlike ``ExtendCachedPrefixRule`` this rule does **not** require the absence
/// of an attention mask. A VL processor may pair media with an all-ones mask, so
/// refusing masks here would disable the path for exactly the inputs it exists to
/// serve. Distinguishing that benign mask from a real padding mask needs the
/// model's own layout knowledge, so the check belongs to the splitter, which
/// refuses anything that is not all-ones.
struct AppendOnlyMediaRule: PromptCacheReuseRule {
    func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision? {
        guard turn.carriesNewMedia,
            turn.canSplitPreparedMedia,
            !turn.usesSpeculativeDecoding,
            !cache.cachedTokens.isEmpty,
            cache.mainCacheIsAligned,
            turn.promptTokens.count > cache.cachedTokens.count,
            turn.promptTokens.starts(with: cache.cachedTokens)
        else {
            return nil
        }

        return .appendMediaSuffix(
            suffixStart: cache.cachedTokens.count, representedTokens: turn.promptTokens)
    }
}

/// Trims back to the longest common prefix.
///
/// A turn with media rewinds only through the model's split, which carries the media
/// after the cut. A reasoning model needs it on every media turn: its template drops the
/// reasoning of the reply before, so the prompt diverges where that reply began.
///
/// Declines when the trim is unsafe or out of reach, leaving the turn to a
/// checkpoint or, failing that, the policy's rebuild.
struct RewindToCommonPrefixRule: PromptCacheReuseRule {
    func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision? {
        // A cache at position zero has nothing to rewind and nothing to
        // invalidate, so the prompt is simply prefilled into it.
        guard cache.processedTokenCount != 0 else {
            return .prefillAll
        }

        let commonPrefixLength = zip(turn.promptTokens, cache.cachedTokens)
            .prefix { $0 == $1 }
            .count
        let trimCount = cache.cachedTokens.count - commonPrefixLength

        let canRewind =
            commonPrefixLength > 0
            && commonPrefixLength < turn.promptTokens.count
            && trimCount > 0
            && cache.mainCacheIsAligned
            && trimCount <= cache.maxTrimCount
            && (!turn.carriesNewMedia || turn.canSplitPreparedMedia)
            && (!turn.carriesPreparedMedia || turn.canSplitPreparedMedia)
            && !turn.carriesAttentionMask
            && (!turn.carriesModelState || turn.canRewindModelState)

        // The template changed an already-cached portion of the transcript, or
        // this input carries state/media that a trim cannot rewind safely.
        guard canRewind else { return nil }

        if turn.usesSpeculativeDecoding {
            switch cache.speculativeReuseCapability {
            case .reusable, .rebuildableFromPrompt:
                return .trimToCommonPrefix(
                    commonPrefixLength: commonPrefixLength, trimCount: trimCount)
            case .appendOnly, .mainOnlyFallback:
                return .trimToCommonPrefixMainOnly(
                    commonPrefixLength: commonPrefixLength, trimCount: trimCount)
            case .unavailable:
                return .rebuild
            }
        }

        return .trimToCommonPrefix(commonPrefixLength: commonPrefixLength, trimCount: trimCount)
    }
}

/// Returns to a checkpoint when the cache cannot trim back to where the prompt
/// diverges, as when a template drops a past reply's reasoning. Unlike a trim,
/// a restore also returns the model state carried with the cache.
struct RestoreCheckpointRule: PromptCacheReuseRule {
    func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision? {
        guard let checkpointLength = cache.checkpointLength,
            checkpointLength > 0,
            checkpointLength <= cache.cachedTokens.count,
            checkpointLength < turn.promptTokens.count,
            cache.mainCacheIsAligned,
            // A restore returns the main cache, so speculative state may follow it
            // only when it returns with it or is rebuilt from the prompt.
            !turn.usesSpeculativeDecoding
                || cache.speculativeReuseCapability == .rebuildableFromPrompt
                || cache.speculativeStateFollowsCheckpoint,
            !turn.carriesNewMedia,
            !turn.carriesPreparedMedia,
            !turn.carriesAttentionMask,
            turn.promptTokens.starts(with: cache.cachedTokens.prefix(checkpointLength))
        else {
            return nil
        }
        return .restoreCheckpoint(prefixLength: checkpointLength)
    }
}
