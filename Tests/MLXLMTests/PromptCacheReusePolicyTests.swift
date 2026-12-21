// Copyright © 2025 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// Unit tests for the protocol-agnostic cache-reuse rules that `ChatSession`
/// applies at the start of every turn. The policy is pure, so the whole
/// decision table is exercised without a model, a tokenizer, or a KV cache.
@Suite
struct PromptCacheReusePolicyTests {

    // MARK: - Fixtures

    private func turn(
        prompt: [Int],
        newMedia: Bool = false,
        preparedMedia: Bool = false,
        attentionMask: Bool = false,
        modelState: Bool = false,
        toolResultContinuation: Bool = false,
        speculative: Bool = false,
        canSplitMedia: Bool = false,
        canRewindState: Bool = false
    ) -> PromptCacheTurn {
        PromptCacheTurn(
            promptTokens: prompt,
            carriesNewMedia: newMedia,
            carriesPreparedMedia: preparedMedia,
            carriesAttentionMask: attentionMask,
            carriesModelState: modelState,
            isToolResultContinuation: toolResultContinuation,
            usesSpeculativeDecoding: speculative,
            canSplitPreparedMedia: canSplitMedia,
            canRewindModelState: canRewindState)
    }

    /// A cache whose model-wide timeline agrees with `cached`, unless
    /// `processed` overrides it.
    private func alignedCache(
        _ cached: [Int],
        processed: Int? = nil,
        speculativeReuseCapability: SpeculativeCacheReuseCapability = .unavailable,
        trimmable: Bool = true
    ) -> PromptCacheState {
        let processedTokenCount = processed ?? cached.count
        return PromptCacheState(
            cachedTokens: cached,
            processedTokenCount: processedTokenCount,
            mainCacheIsAligned: processedTokenCount == cached.count,
            speculativeReuseCapability: speculativeReuseCapability,
            maxTrimCount: trimmable ? cached.count : 0)
    }

    // MARK: - Fresh and empty caches

    @Test func `an empty cache prefills the whole prompt`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3]), cache: alignedCache([]))

        #expect(decision == .prefillAll)
        #expect(decision.reusesCachedPrefix == false)
    }

    @Test func `a populated cache with an invalidated ledger rebuilds`() {
        // A cancelled generation clears the ledger but leaves tokens in the
        // cache: there is nothing to splice onto and the cache is stale.
        let cache = PromptCacheState(
            cachedTokens: [],
            processedTokenCount: 12,
            mainCacheIsAligned: false,
            maxTrimCount: 12)

        #expect(
            PromptCacheReusePolicy().decide(turn: turn(prompt: [1, 2, 3]), cache: cache) == .rebuild
        )
    }

    // MARK: - Prefix extension

    @Test func `a prompt extending the cache appends only its suffix`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4, 5]), cache: alignedCache([1, 2, 3]))

        #expect(decision == .appendSuffix(suffixStart: 3, representedTokens: [1, 2, 3, 4, 5]))
        #expect(decision.reusesCachedPrefix)
    }

    @Test func `an identical prompt has no suffix to append and rebuilds`() {
        // No new tokens: the common prefix spans the whole prompt, so there is
        // nothing to prefill and nothing safe to rewind to.
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3]), cache: alignedCache([1, 2, 3])) == .rebuild)
    }

    @Test func `a misaligned draft cache blocks suffix reuse`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], speculative: true),
            cache: alignedCache([1, 2, 3], speculativeReuseCapability: .unavailable))

        #expect(decision == .rebuild)
    }

    @Test func `a missing ordinary draft remains tentatively rebuildable`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], speculative: true),
            cache: alignedCache(
                [1, 2, 3], speculativeReuseCapability: .rebuildableFromPrompt))

        #expect(decision == .appendSuffix(suffixStart: 3, representedTokens: [1, 2, 3, 4]))
    }

    @Test func `new media invalidates the cached text prefix`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], newMedia: true), cache: alignedCache([1, 2, 3]))

        #expect(decision == .rebuild)
    }

    // MARK: - Append-only media turns

    @Test func `an append-only media turn appends its suffix when the model can split`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], newMedia: true, canSplitMedia: true),
            cache: alignedCache([1, 2, 3]))

        #expect(
            decision == .appendMediaSuffix(suffixStart: 3, representedTokens: [1, 2, 3, 4]))
        #expect(decision.reusesCachedPrefix)
    }

    /// A VL processor pairs media with an all-ones mask as a matter of course, so
    /// the media path must not inherit ``ExtendCachedPrefixRule``'s mask guard --
    /// doing so would disable it for exactly the inputs it serves. Telling a
    /// benign mask from a real padding mask needs the model's layout knowledge,
    /// so that check belongs to the splitter.
    @Test func `a benign attention mask does not block the media split`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(
                prompt: [1, 2, 3, 4], newMedia: true, attentionMask: true, canSplitMedia: true),
            cache: alignedCache([1, 2, 3]))

        #expect(
            decision == .appendMediaSuffix(suffixStart: 3, representedTokens: [1, 2, 3, 4]))
    }

    @Test func `a model that cannot split keeps the rebuild on a media turn`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3, 4], newMedia: true, canSplitMedia: false),
                cache: alignedCache([1, 2, 3])) == .rebuild)
    }

    @Test func `speculative decoding blocks the media split`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(
                    prompt: [1, 2, 3, 4], newMedia: true, speculative: true,
                    canSplitMedia: true),
                cache: alignedCache([1, 2, 3])) == .rebuild)
    }

    /// A reasoning model's template drops the reply's reasoning, so a media turn after a reply
    /// diverges where the reply began. The model's split carries the new media after the cut.
    @Test func `a media turn that diverges from the cache rewinds through the model's split`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(
                prompt: [1, 2, 9, 9], newMedia: true, preparedMedia: true, canSplitMedia: true),
            cache: alignedCache([1, 2, 3]))

        #expect(decision == .trimToCommonPrefix(commonPrefixLength: 2, trimCount: 1))
    }

    @Test func `a misaligned draft cache blocks the media split`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(
                    prompt: [1, 2, 3, 4], newMedia: true, speculative: true,
                    canSplitMedia: true),
                cache: alignedCache([1, 2, 3], speculativeReuseCapability: .unavailable))
                == .rebuild)
    }

    @Test func `an explicit attention mask blocks suffix reuse`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], attentionMask: true), cache: alignedCache([1, 2, 3]))

        #expect(decision == .rebuild)
    }

    @Test func `aligned resumable MTP state appends only the suffix`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], speculative: true),
            cache: alignedCache([1, 2, 3], speculativeReuseCapability: .appendOnly))

        #expect(decision == .appendSuffix(suffixStart: 3, representedTokens: [1, 2, 3, 4]))
    }

    @Test func `missing MTP continuation preserves the target prefix target-only`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 4], speculative: true),
            cache: alignedCache([1, 2, 3], speculativeReuseCapability: .mainOnlyFallback))

        #expect(
            decision
                == .appendSuffixToMain(
                    suffixStart: 3, representedTokens: [1, 2, 3, 4]))
    }

    // MARK: - Rewind to the common prefix

    @Test func `a divergent prompt rewinds to the common prefix`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 9, 9]), cache: alignedCache([1, 2, 3, 4, 5]))

        #expect(decision == .trimToCommonPrefix(commonPrefixLength: 2, trimCount: 3))
        #expect(decision.reusesCachedPrefix)
    }

    @Test func `a fully divergent prompt rebuilds rather than rewinding to nothing`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [9, 9, 9]), cache: alignedCache([1, 2, 3])) == .rebuild)
    }

    @Test func `stateful MTP rewind keeps only the authoritative target cache`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 9, 9], speculative: true),
            cache: alignedCache(
                [1, 2, 3, 4, 5], speculativeReuseCapability: .appendOnly))

        #expect(
            decision
                == .trimToCommonPrefixMainOnly(
                    commonPrefixLength: 2, trimCount: 3))
    }

    @Test func `stateless MTP can follow a target rewind`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 9, 9], speculative: true),
            cache: alignedCache([1, 2, 3, 4, 5], speculativeReuseCapability: .reusable))

        #expect(decision == .trimToCommonPrefix(commonPrefixLength: 2, trimCount: 3))
    }

    @Test(arguments: [
        SpeculativeCacheReuseCapability.reusable, .appendOnly,
        .rebuildableFromPrompt, .mainOnlyFallback,
    ])
    func `speculative rewinds respect the exact cache rewind limit`(
        capability: SpeculativeCacheReuseCapability
    ) {
        var cache = alignedCache([1, 2, 3, 4, 5], speculativeReuseCapability: capability)
        cache.maxTrimCount = 2

        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 9, 9], speculative: true), cache: cache) == .rebuild)
    }

    @Test(arguments: [
        "new media", "prepared media", "attention mask", "model state", "not trimmable",
    ])
    func `a rewind is refused when it cannot be performed safely`(blocker: String) {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(
                prompt: [1, 2, 9, 9],
                newMedia: blocker == "new media",
                preparedMedia: blocker == "prepared media",
                attentionMask: blocker == "attention mask",
                modelState: blocker == "model state"),
            cache: alignedCache([1, 2, 3, 4, 5], trimmable: blocker != "not trimmable"))

        #expect(decision == .rebuild)
    }

    @Test func `prepared media rewinds through the model's split when it has one`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 9, 9], preparedMedia: true, canSplitMedia: true),
            cache: alignedCache([1, 2, 3, 4, 5]))

        #expect(decision == .trimToCommonPrefix(commonPrefixLength: 2, trimCount: 3))
    }

    @Test func `model state rewinds with the cache when the model can rewind it`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 9, 9], modelState: true, canRewindState: true),
            cache: alignedCache([1, 2, 3, 4, 5]))

        #expect(decision == .trimToCommonPrefix(commonPrefixLength: 2, trimCount: 3))
    }

    @Test func `rewindable model state does not lift the other blockers`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(
                prompt: [1, 2, 9, 9], preparedMedia: true, modelState: true,
                canRewindState: true),
            cache: alignedCache([1, 2, 3, 4, 5]))

        #expect(decision == .rebuild)
    }

    // MARK: - Restore a checkpoint

    /// The previous prompt was `[1, 2, 3]`, checkpointed before its last token, and its reply
    /// `[7, 8]` is out of reach of a trim.
    private func checkpointedCache(
        checkpoint: Int = 2, trimmable: Bool = false,
        speculativeReuseCapability: SpeculativeCacheReuseCapability = .unavailable
    ) -> PromptCacheState {
        var cache = alignedCache(
            [1, 2, 3, 7, 8], speculativeReuseCapability: speculativeReuseCapability,
            trimmable: trimmable)
        cache.checkpointLength = checkpoint
        return cache
    }

    @Test func `a reply a trim cannot reach is dropped by restoring the checkpoint`() {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(prompt: [1, 2, 3, 9, 4]), cache: checkpointedCache())

        #expect(decision == .restoreCheckpoint(prefixLength: 2))
        #expect(decision.reusesCachedPrefix)
        #expect(decision.rewinds)
    }

    @Test func `a trim that reaches the common prefix keeps more than the checkpoint`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3, 7, 9]), cache: checkpointedCache(trimmable: true))
                == .trimToCommonPrefix(commonPrefixLength: 4, trimCount: 1))
    }

    @Test func `a restore carries the model state a trim cannot`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3, 9, 4], modelState: true),
                cache: checkpointedCache(trimmable: true))
                == .restoreCheckpoint(prefixLength: 2))
    }

    @Test(arguments: ["diverged", "prepared media", "attention mask", "new media", "draft"])
    func `a checkpoint is restored only when it is safe`(blocker: String) {
        let decision = PromptCacheReusePolicy().decide(
            turn: turn(
                prompt: blocker == "diverged" ? [1, 9, 3, 9, 4] : [1, 2, 3, 9, 4],
                newMedia: blocker == "new media",
                preparedMedia: blocker == "prepared media",
                attentionMask: blocker == "attention mask",
                speculative: blocker == "draft"),
            cache: checkpointedCache(
                speculativeReuseCapability: blocker == "draft" ? .reusable : .unavailable))

        #expect(decision == .rebuild)
    }

    @Test(arguments: [false, true])
    func `a checkpoint is restored under media the model can split`(newMedia: Bool) {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(
                    prompt: [1, 2, 3, 9, 4], newMedia: newMedia, preparedMedia: true,
                    canSplitMedia: true),
                cache: checkpointedCache())
                == .restoreCheckpoint(prefixLength: 2))
    }

    @Test(arguments: [SpeculativeCacheReuseCapability.appendOnly, .mainOnlyFallback])
    func `a checkpoint is not restored under speculative state it cannot carry`(
        capability: SpeculativeCacheReuseCapability
    ) {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3, 9, 4], speculative: true),
                cache: checkpointedCache(speculativeReuseCapability: capability))
                == .rebuild)
    }

    @Test func `a checkpoint is restored when the draft is rebuilt from the prompt`() {
        #expect(
            PromptCacheReusePolicy().decide(
                turn: turn(prompt: [1, 2, 3, 9, 4], speculative: true),
                cache: checkpointedCache(speculativeReuseCapability: .rebuildableFromPrompt))
                == .restoreCheckpoint(prefixLength: 2))
    }

    // MARK: - Rule composition

    @Test func `a protocol rule is consulted before the standard rules`() {
        // A response protocol whose token stream is not reproducible by the
        // chat template must be able to claim a turn that the standard rules
        // would otherwise resolve by prefix comparison.
        struct ClaimEverythingRule: PromptCacheReuseRule {
            func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision?
            {
                .appendSuffix(suffixStart: 0, representedTokens: [42])
            }
        }

        let policy = PromptCacheReusePolicy(protocolRules: [ClaimEverythingRule()])

        #expect(
            policy.decide(turn: turn(prompt: [1, 2, 3, 4]), cache: alignedCache([1, 2, 3]))
                == .appendSuffix(suffixStart: 0, representedTokens: [42]))
    }

    @Test func `a declining protocol rule leaves the standard behavior intact`() {
        struct DecliningRule: PromptCacheReuseRule {
            func reuse(turn: PromptCacheTurn, cache: PromptCacheState) -> PromptCacheReuseDecision?
            {
                nil
            }
        }

        let withRule = PromptCacheReusePolicy(protocolRules: [DecliningRule()])
        let standard = PromptCacheReusePolicy()
        let turn = turn(prompt: [1, 2, 3, 4])
        let cache = alignedCache([1, 2, 3])

        #expect(
            withRule.decide(turn: turn, cache: cache) == standard.decide(turn: turn, cache: cache))
    }
}
