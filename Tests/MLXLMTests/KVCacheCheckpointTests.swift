// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXScriptedLM
import XCTest

@testable import MLXLMCommon

final class KVCacheCheckpointTests: XCTestCase {
    private final class CountingCache: KVCacheSimple {
        var copies = 0
        override func copy() -> any KVCache {
            copies += 1
            return super.copy()
        }
    }

    private func rows(_ positions: Range<Int>) -> MLXArray {
        MLXArray(positions.map(Float.init)).reshaped(1, 1, positions.count, 1)
    }

    /// A storage over a sliding window, a global layer, and recurrent state that has seen
    /// `positions`. The recurrent state holds the last position it saw.
    private func storage(_ positions: Range<Int>) -> KVCacheStorage {
        let storage = KVCacheStorage(
            [RotatingKVCache(maxSize: 8), KVCacheSimple(), MambaCache()], plan: .disabled)
        write(positions, into: storage)
        return storage
    }

    /// Writes `positions` into every leaf. Without `commit`, the timeline stays behind, as after
    /// a prefill that stopped between chunks.
    private func write(
        _ positions: Range<Int>, into storage: KVCacheStorage, commit: Bool = true
    ) {
        for position in positions {
            let row = rows(position ..< position + 1)
            for entry in KVCacheTree.leaves(in: storage.cache).map(\.cache) {
                if let recurrent = entry as? MambaCache {
                    recurrent[0] = MLXArray(Float(position))
                    recurrent.offset += 1
                } else {
                    _ = entry.update(keys: row, values: row)
                }
            }
        }
        if commit { storage.commitProcessedTokens(positions.count) }
    }

    private func contents(_ storage: KVCacheStorage) -> [[[Float]]] {
        storage.cache.map { $0.state.map { $0.asArray(Float.self) } }
    }

    private func assertSameContents(
        _ actual: KVCacheStorage, _ expected: KVCacheStorage, line: UInt = #line
    ) {
        XCTAssertEqual(actual.processedTokenCount, expected.processedTokenCount, line: line)
        XCTAssertEqual(actual.cache.map(\.offset), expected.cache.map(\.offset), line: line)
        XCTAssertEqual(contents(actual), contents(expected), line: line)
    }

    func testRestoreReturnsAWrappedWindowAndRecurrentStateToTheCheckpoint() throws {
        let live = storage(0 ..< 12)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(12 ..< 20, into: live)
        XCTAssertFalse(canTrimPromptCache(live.cache, numTokens: 8))

        XCTAssertTrue(live.restore(checkpoint))

        let reference = storage(0 ..< 12)
        assertSameContents(live, reference)
        write(12 ..< 13, into: live)
        write(12 ..< 13, into: reference)
        assertSameContents(live, reference)
    }

    func testCheckpointCanBeRestoredAgain() throws {
        let live = storage(0 ..< 12)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(12 ..< 20, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        write(30 ..< 40, into: live)

        XCTAssertTrue(live.restore(checkpoint))
        assertSameContents(live, storage(0 ..< 12))
    }

    func testRestoreRefusesACheckpointAheadOfTheTimelineAndChangesNothing() throws {
        let live = storage(0 ..< 4)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        let earlier = KVCacheStorage(
            [RotatingKVCache(maxSize: 8), KVCacheSimple(), MambaCache()], plan: .disabled)
        write(0 ..< 2, into: earlier)
        let before = contents(earlier)

        XCTAssertFalse(earlier.canRestore(checkpoint))
        XCTAssertFalse(earlier.restore(checkpoint))
        XCTAssertEqual(earlier.processedTokenCount, 2)
        XCTAssertEqual(contents(earlier), before)
    }

    func testRestoreRefusesAnotherLayout() throws {
        let checkpoint = try XCTUnwrap(storage(0 ..< 4).checkpoint())
        let other = KVCacheStorage([KVCacheSimple(), MambaCache()], plan: .disabled)
        write(0 ..< 6, into: other)

        XCTAssertFalse(other.restore(checkpoint))
        XCTAssertEqual(other.processedTokenCount, 6)
    }

    func testTrimmableEntriesNeedNoCheckpoint() throws {
        let live = KVCacheStorage([KVCacheSimple(), KVCacheSimple()], plan: .disabled)
        write(0 ..< 6, into: live)
        XCTAssertFalse(live.needsCheckpoint)
        XCTAssertTrue(storage(0 ..< 6).needsCheckpoint)

        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(6 ..< 10, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        XCTAssertEqual(live.cache.map(\.offset), [6, 6])
    }

    func testNestedCheckpointNeverCopiesGlobalHistory() throws {
        let global = CountingCache()
        let transcript = TranscriptKVCache(tokens: Array(0 ..< 12))
        let live = KVCacheStorage(
            [CacheList(CacheList(MambaCache(), global), RotatingKVCache(maxSize: 8)), transcript],
            plan: .disabled, processedTokenCount: 0)
        write(0 ..< 12, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        XCTAssertEqual(global.copies, 0)
        write(12 ..< 20, into: live)
        transcript.append(Array(12 ..< 20))

        XCTAssertTrue(live.restore(checkpoint))
        XCTAssertEqual(global.offset, 12)
        XCTAssertEqual(transcript.tokens, Array(0 ..< 12))
        let leaves = KVCacheTree.leaves(in: live.cache)
        XCTAssertEqual(leaves.map(\.path), [[0, 0, 0], [0, 0, 1], [0, 1]])
        XCTAssertEqual(leaves.map { $0.cache.offset }, [12, 12, 12])
        XCTAssertEqual(global.copies, 0)
    }

    func testCheckpointCountsAndRestoresRecurrentBatchMetadata() throws {
        let entry = ArraysCache(size: 1, leftPadding: [1, 0])
        entry[0] = MLXArray.zeros([2, 3])
        entry.prepare(lengths: [3, 4])
        let live = KVCacheStorage([entry], plan: .disabled)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        XCTAssertEqual(
            checkpoint.retainedBytes,
            6 * MemoryLayout<Float>.size + 4 * MemoryLayout<Int32>.size)

        entry.filter(batchIndices: MLXArray([1]))
        XCTAssertTrue(live.restore(checkpoint))

        let restored = try XCTUnwrap(live.cache[0] as? ArraysCache)
        XCTAssertEqual(restored[0]?.shape, [2, 3])
        XCTAssertEqual(restored.leftPadding?.asArray(Int32.self), [1, 0])
        XCTAssertEqual(restored.lengths?.asArray(Int32.self), [3, 4])
    }

    func testUnknownLeafDeclinesWithoutCallingCopy() {
        let live = KVCacheStorage([BaseKVCache()], plan: .disabled)
        XCTAssertFalse(live.needsCheckpoint)
        XCTAssertNil(live.checkpoint())
    }

    func testRotatingCheckpointExcludesTemporaryPrefillRows() throws {
        let entry = RotatingKVCache(maxSize: 8, keep: 2, rewindCapacity: 4)
        let live = KVCacheStorage([entry], plan: .disabled)
        let prefill = rows(0 ..< 128)
        _ = entry.update(keys: prefill, values: prefill)
        live.commitProcessedTokens(128)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        XCTAssertEqual(checkpoint.retainedBytes, 2 * 12 * MemoryLayout<Float>.size)
        let reference = entry.copy()
        write(128 ..< 140, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        for position in 128 ..< 132 {
            let row = rows(position ..< position + 1)
            let actual = live.cache[0].update(keys: row, values: row)
            let expected = reference.update(keys: row, values: row)
            XCTAssertTrue(all(actual.0 .== expected.0).item(Bool.self))
            XCTAssertTrue(all(actual.1 .== expected.1).item(Bool.self))
        }
    }

    func testRotatingCheckpointSurvivesSingleTokenAttendWrites() throws {
        for attend in [false, true] {
            // A requested capacity defers the checkpoint copy until a write evicts.
            let entry = try KVCacheConfiguration.Capacity(maxTokens: 4, preservedPrefixTokens: 0)
                .makeRotatingCache(rewindCapacity: 2)
            let live = KVCacheStorage([entry], plan: .disabled)
            let prefill = rows(0 ..< 3)
            _ = entry.update(keys: prefill, values: prefill)
            live.commitProcessedTokens(3)
            let checkpoint = try XCTUnwrap(live.checkpoint())
            let reference = entry.copy()
            for position in 3 ..< 10 {
                let row = rows(position ..< position + 1)
                if attend {
                    _ = entry.updateAndAttend(
                        queries: row, keys: row, values: row, scale: 1, mask: .none)
                } else {
                    _ = entry.update(keys: row, values: row)
                }
                live.commitProcessedTokens(1)
            }
            XCTAssertTrue(live.restore(checkpoint), "attend: \(attend)")
            let row = rows(3 ..< 4)
            let actual = live.cache[0].update(keys: row, values: row)
            let expected = reference.update(keys: row, values: row)
            XCTAssertEqual(actual.0.asArray(Float.self), expected.0.asArray(Float.self))
            XCTAssertEqual(actual.1.asArray(Float.self), expected.1.asArray(Float.self))
        }
    }

    private func requested(maxSize: Int) throws -> RotatingKVCache {
        try KVCacheConfiguration.Capacity(maxTokens: maxSize).makeRotatingCache()
    }

    /// Asserts both storages present the same attention history to their next token.
    private func assertSameNextAttention(
        _ actual: KVCacheStorage, _ expected: KVCacheStorage, line: UInt = #line
    ) {
        XCTAssertEqual(actual.processedTokenCount, expected.processedTokenCount, line: line)
        let row = rows(actual.processedTokenCount ..< actual.processedTokenCount + 1)
        for (actual, expected) in zip(actual.cache, expected.cache) {
            let (actualKeys, actualValues) = actual.update(keys: row, values: row)
            let (expectedKeys, expectedValues) = expected.update(keys: row, values: row)
            XCTAssertEqual(
                actualKeys.asArray(Float.self), expectedKeys.asArray(Float.self), line: line)
            XCTAssertEqual(
                actualValues.asArray(Float.self), expectedValues.asArray(Float.self), line: line)
        }
    }

    func testRestoreDropsWritesPastTheTimeline() throws {
        let live = storage(0 ..< 4)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(4 ..< 6, into: live)
        write(6 ..< 11, into: live, commit: false)

        XCTAssertTrue(live.restore(checkpoint))
        assertSameContents(live, storage(0 ..< 4))
    }

    func testRequestedCapacityDropsWritesPastTheTimeline() throws {
        for (written, evicts) in [(7, false), (14, true)] {
            func makeStorage() throws -> KVCacheStorage {
                KVCacheStorage([try requested(maxSize: 8), KVCacheSimple()], plan: .disabled)
            }
            let live = try makeStorage()
            write(0 ..< 5, into: live)
            let checkpoint = try XCTUnwrap(live.checkpoint())
            write(5 ..< 6, into: live)
            write(6 ..< written, into: live, commit: false)
            XCTAssertEqual(live.cache[0].evictedTokenCount > 0, evicts)

            XCTAssertTrue(live.restore(checkpoint))
            let reference = try makeStorage()
            write(0 ..< 5, into: reference)
            assertSameNextAttention(live, reference)
        }
    }

    func testRequestedCapacityTrimsBackToACheckpointWithoutACopy() throws {
        let live = KVCacheStorage([try requested(maxSize: 16), KVCacheSimple()], plan: .disabled)
        write(0 ..< 6, into: live)
        // A later write can evict, so the session still has to take a checkpoint.
        XCTAssertTrue(live.needsCheckpoint)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        XCTAssertEqual(checkpoint.retainedBytes, 0)

        write(6 ..< 14, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        XCTAssertEqual(checkpoint.retainedBytes, 0)

        let reference = KVCacheStorage(
            [try requested(maxSize: 16), KVCacheSimple()], plan: .disabled)
        write(0 ..< 6, into: reference)
        assertSameNextAttention(live, reference)
    }

    func testRequestedCapacityIsCopiedOnceItEvicts() throws {
        let entry = try requested(maxSize: 8)
        let live = KVCacheStorage([entry], plan: .disabled)
        write(0 ..< 12, into: live)
        XCTAssertTrue(live.needsCheckpoint)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        XCTAssertEqual(checkpoint.retainedBytes, 2 * 8 * MemoryLayout<Float>.size)
        let reference = KVCacheStorage([entry.copy()], plan: .disabled, processedTokenCount: 12)

        write(12 ..< 20, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        assertSameNextAttention(live, reference)
    }

    func testRequestedCapacityFilledToItsSizeStillTrimsBack() throws {
        let live = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 4, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(4 ..< 8, into: live)

        XCTAssertEqual(checkpoint.retainedBytes, 0)
        XCTAssertTrue(live.restore(checkpoint))
        let reference = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 4, into: reference)
        assertSameNextAttention(live, reference)
    }

    func testRequestedCapacityCopiesItsCheckpointBeforeItEvicts() throws {
        let live = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(6 ..< 12, into: live)
        XCTAssertEqual(checkpoint.retainedBytes, 2 * 6 * MemoryLayout<Float>.size)

        let reference = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: reference)
        XCTAssertTrue(live.restore(checkpoint))
        assertSameContents(live, reference)

        write(6 ..< 12, into: live)
        XCTAssertTrue(live.restore(checkpoint))
        assertSameNextAttention(live, reference)
    }

    func testRequestedCapacityCopiesItsCheckpointBeforeAPrefillEvicts() throws {
        let entry = try requested(maxSize: 8)
        let live = KVCacheStorage([entry], plan: .disabled)
        write(0 ..< 6, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        for chunk in [6 ..< 12, 12 ..< 16] {
            _ = entry.update(keys: rows(chunk), values: rows(chunk))
            live.commitProcessedTokens(chunk.count)
        }
        XCTAssertEqual(checkpoint.retainedBytes, 2 * 6 * MemoryLayout<Float>.size)

        XCTAssertTrue(live.restore(checkpoint))
        let reference = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: reference)
        assertSameNextAttention(live, reference)
    }

    func testCopiedRequestedCapacityCopiesAnIndependentCheckpoint() throws {
        let live = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        let fork = live.copy()
        let forkCheckpoint = live.copyCheckpoint(checkpoint, to: fork)
        XCTAssertEqual(checkpoint.retainedBytes, 0)
        XCTAssertEqual(forkCheckpoint.retainedBytes, 0)

        let prefixBytes = 2 * 6 * MemoryLayout<Float>.size
        write(6 ..< 12, into: fork)
        XCTAssertEqual(checkpoint.retainedBytes, 0)
        XCTAssertEqual(forkCheckpoint.retainedBytes, prefixBytes)

        write(30 ..< 36, into: live)
        XCTAssertEqual(checkpoint.retainedBytes, prefixBytes)
        XCTAssertEqual(forkCheckpoint.retainedBytes, prefixBytes)
        XCTAssertTrue(live.restore(checkpoint))
        XCTAssertTrue(fork.restore(forkCheckpoint))
        let reference = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: reference)
        assertSameContents(live, reference)
        assertSameNextAttention(fork, reference)
    }

    func testForkOfMaterializedCheckpointReusesTheSnapshot() throws {
        let live = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        write(6 ..< 12, into: live)

        let fork = live.copy()
        let forkCheckpoint = live.copyCheckpoint(checkpoint, to: fork)
        let originalArrays = checkpoint.innerState()
        let forkArrays = forkCheckpoint.innerState()
        XCTAssertEqual(originalArrays.count, 2)
        XCTAssertEqual(forkArrays.count, originalArrays.count)
        for (original, copied) in zip(originalArrays, forkArrays) {
            XCTAssertTrue(original === copied)
        }

        XCTAssertTrue(fork.restore(forkCheckpoint))
        let reference = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: reference)
        assertSameNextAttention(fork, reference)
    }

    func testRequestedCapacityTrimmedBelowItsCheckpointDropsIt() throws {
        let live = KVCacheStorage([try requested(maxSize: 8)], plan: .disabled)
        write(0 ..< 6, into: live)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        live.trim(3)
        write(3 ..< 12, into: live)
        let before = contents(live)

        XCTAssertEqual(checkpoint.retainedBytes, 0)
        XCTAssertFalse(live.canRestore(checkpoint))
        XCTAssertFalse(live.restore(checkpoint))
        XCTAssertEqual(live.processedTokenCount, 12)
        XCTAssertEqual(contents(live), before)
    }

    func testEqualLeafCountsWithDifferentPathsCannotRestore() throws {
        let live = storage(0 ..< 4)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        live.replace(with: [CacheList(live.cache[0], live.cache[1]), live.cache[2]])
        XCTAssertFalse(live.restore(checkpoint))
        XCTAssertEqual(live.processedTokenCount, 4)
    }

    private func append(_ count: Int, to cache: VarianceNormalizedKVCache) {
        let row = MLXArray((0 ..< count * 32).map { Float(($0 * 13) % 101) / 101 })
            .reshaped(1, 1, count, 32)
        cache.updateForAttention(keys: row, values: row)
        eval(cache)
    }

    func testTileCheckpointRetainsOnlyRawTailAcrossSlabCompaction() throws {
        let entry = VarianceNormalizedKVCache(tileSize: 32)
        append(165, to: entry)
        let tail = entry.checkpoint()
        XCTAssertEqual(tail.retainedBytes, 2 * 5 * 32 * MemoryLayout<Float>.size)
        XCTAssertEqual(entry.maxTrimCount, 5)
        XCTAssertFalse(entry.isTrimmable(after: .max))
        let live = KVCacheStorage([entry], plan: .disabled)
        XCTAssertTrue(live.needsCheckpoint)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        let reference = entry.state.map { $0[.ellipsis] }

        for _ in 0 ..< 2 {
            append(32 * 35, to: entry)
            live.commitProcessedTokens(32 * 35)
            XCTAssertTrue(live.restore(checkpoint))
            XCTAssertEqual(entry.offset, 165)
            XCTAssertEqual(entry.state.count, reference.count)
            for (actual, expected) in zip(entry.state, reference) {
                XCTAssertTrue(all(actual .== expected).item(Bool.self))
            }
        }
        append(32 * 32, to: entry)
        XCTAssertEqual(entry.checkpoint().retainedBytes, tail.retainedBytes)
    }

    func testConversionToTileCacheRefusesAnUnsavedRawTail() throws {
        let simple = KVCacheSimple()
        let row = MLXArray.zeros([1, 1, 5, 32])
        _ = simple.update(keys: row, values: row)
        let live = KVCacheStorage([simple], plan: .disabled)
        let checkpoint = try XCTUnwrap(live.checkpoint())
        live.replace(with: [simple.toVarianceNormalized(tileSize: 32)])
        XCTAssertFalse(live.restore(checkpoint))
        XCTAssertEqual(live.processedTokenCount, 5)
    }

    func testPlannedTileCompressionRequiresACheckpointForGlobalCaches() throws {
        let configuration = KVCacheConfiguration(strategy: .varianceNormalized(.memoryFirst))
        let live = KVCacheStorage(
            [KVCacheSimple()], plan: KVCachePlan(configuration: configuration))
        XCTAssertTrue(live.needsCheckpoint)
    }
}
