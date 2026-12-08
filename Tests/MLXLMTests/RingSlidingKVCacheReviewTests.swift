// DO NOT CHECK IN
//
// These are repro cases in the form of a test suite meant as demonstration only.
// The tests are LLM generated, potentially with human guidance and editing.
// They may be useful to come up with your own tests (if needed) and reproduce
// the discussed issues.
//
// Note: neither the tests or the discussion is a guarantee that these are bugs.
// Please use your own judgement and if they are not real issues, add discussion
// to the PR to explain.

import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// Review repro: RingSlidingKVCache marks the reference prefix only on the first
/// single-token step, while upstream mlx-vlm fixes it from the prompt length.
final class RingSlidingKVCacheReviewTests: XCTestCase {

    private func chunk(_ length: Int) -> (MLXArray, MLXArray) {
        (
            MLXArray.zeros([1, 2, length, 4]),
            MLXArray.zeros([1, 2, length, 4])
        )
    }

    /// Speculative verification feeds the main model `numDraft + 1 >= 2` tokens per
    /// round, so the window never engages and the cache grows without bound.
    func testMultiTokenOnlyDecodeNeverEngagesWindow() {
        let window = 4
        let cache = RingSlidingKVCache(windowSize: window)
        let prompt = 10
        let (pk, pv) = chunk(prompt)
        _ = cache.update(keys: pk, values: pv)

        var lastKeysLength = 0
        for _ in 0 ..< 20 {
            let (k, v) = chunk(3)
            let (keys, _) = cache.update(keys: k, values: v)
            lastKeysLength = keys.dim(2)
            _ = cache.trim(1)  // one rejected draft per round
        }
        // Upstream (prefill fixed at 10) would bound attention to prompt + window = 14.
        XCTAssertNotNil(cache.prefillLength, "prefix boundary never marked")
        XCTAssertLessThanOrEqual(lastKeysLength, prompt + window + 2)
    }

    /// A follow-up prompt appended to a warm cache (ChatSession `.appendSuffix`) is
    /// treated as decode tokens: everything but the last `window` positions is dropped.
    func testFollowUpPromptLongerThanWindowIsEvicted() {
        let window = 4
        let cache = RingSlidingKVCache(windowSize: window)
        let (pk, pv) = chunk(10)
        _ = cache.update(keys: pk, values: pv)
        for _ in 0 ..< 6 {
            let (k, v) = chunk(1)
            _ = cache.update(keys: k, values: v)
        }
        let followUp = 12
        let (fk, fv) = chunk(followUp)
        _ = cache.update(keys: fk, values: fv)

        // Next decode step sees prompt-1 prefix + last `window` positions only.
        let (dk, dv) = chunk(1)
        let (keys, _) = cache.update(keys: dk, values: dv)
        XCTAssertEqual(cache.prefillLength, 10)
        XCTAssertGreaterThanOrEqual(
            keys.dim(2), 10 + 6 + followUp,
            "follow-up prompt tokens were evicted from the cache")
    }
}
