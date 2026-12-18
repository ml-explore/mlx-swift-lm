// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Keys and values whose channels all hold the sequence position, wide enough to quantize.
private func positionedKV(_ positions: Range<Int>) -> (MLXArray, MLXArray) {
    let values = positions.flatMap { Array(repeating: Float($0), count: 64) }
    let array = MLXArray(values, [1, 1, positions.count, 64])
    return (array, -array)
}

private func windowPositions(_ cache: KVCache) -> [Int] {
    guard let ring = cache as? RotatingKVCache, let view = ring.logicalView(tail: 8) else {
        return []
    }
    return view.0[0, 0, 0..., 0].asArray(Float.self).map { Int($0) }
}

/// A compression plan that has not reached its start yet, so every apply still runs.
private func pendingPlan() throws -> KVCachePlan {
    KVCachePlan(
        configuration: KVCacheConfiguration(
            strategy: .affine(try AffineKVCacheConfiguration(bits: 4, compressionStart: 1_000)),
            compatibility: .allowPartial))
}

/// A full-attention layer next to a sliding window that has turned over in place: a prefill
/// past the window, then single-token decode steps.
private func wrappedStorage(plan: KVCachePlan) -> KVCacheStorage {
    let storage = KVCacheStorage(
        [KVCacheSimple(), RotatingKVCache(maxSize: 8, keep: 0)], plan: plan)
    let (keys, values) = positionedKV(0 ..< 20)
    for entry in storage.cache { _ = entry.update(keys: keys, values: values) }
    storage.commitProcessedTokens(20)
    for position in 20 ..< 30 {
        let (keys, values) = positionedKV(position ..< (position + 1))
        for entry in storage.cache { _ = entry.update(keys: keys, values: values) }
        storage.commitProcessedTokens(1)
    }
    return storage
}

@Suite("KVCachePlan staged round record")
struct KVCachePlanRoundRecordTests {

    /// Generation applies the plan after every commit and rewinds unreturned positions when it
    /// stops. An apply that converted nothing must leave that rewind intact. A commit of one
    /// position writes the turned-over window in place, so only the round's record can undo it.
    @Test(arguments: [(1, 1), (3, 1), (4, 2)])
    func applyThatConvertsNothingKeepsTheRoundRewindable(retaining: Int, rewinding: Int) throws {
        let plan = try pendingPlan()
        let live = wrappedStorage(plan: plan)
        let oracle = wrappedStorage(plan: plan)

        let round = try #require(live.beginRound(maximumPositions: 4))
        let (keys, values) = positionedKV(30 ..< 34)
        for entry in round.caches { _ = entry.update(keys: keys, values: values) }
        live.commit(round, retaining: retaining)

        plan.apply(to: live)
        #expect(!live.isApplicationTerminal)
        #expect(live.cache[0] is KVCacheSimple)

        #expect(live.rewindLastRound(rewinding) == rewinding)

        let emitted = 30 + retaining - rewinding
        if emitted > 30 {
            let (kept, keptValues) = positionedKV(30 ..< emitted)
            for entry in oracle.cache { _ = entry.update(keys: kept, values: keptValues) }
            oracle.commitProcessedTokens(emitted - 30)
        }

        #expect(live.processedTokenCount == oracle.processedTokenCount)
        #expect(live.cache[0].offset == oracle.cache[0].offset)
        #expect(windowPositions(live.cache[1]) == Array((emitted - 8) ..< emitted))
        #expect(windowPositions(live.cache[1]) == windowPositions(oracle.cache[1]))
    }
}
