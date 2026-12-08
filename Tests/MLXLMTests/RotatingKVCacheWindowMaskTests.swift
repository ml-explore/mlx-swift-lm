// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Each query's visible token ids for an `n`-token write, read from the mask and the keys the
/// write returns. Keys carry their token position.
private func visibleTokens(
    _ cache: RotatingKVCache, history: Int, n: Int, windowSize: Int
) -> [(visible: [Int], held: [Int])] {
    let mask = cache.makeMask(n: n, windowSize: windowSize, returnArray: false)
    let kv = MLXArray(Int32(history) ..< Int32(history + n)).reshaped(1, 1, n, 1)
    let (keys, _) = cache.update(keys: kv, values: kv)
    let ids = keys[0, 0, 0..., 0].asArray(Int32.self).map(Int.init)
    return (0 ..< n).map { row in
        let allowed: [Bool]
        switch mask {
        case .array(let array):
            allowed = (array.ndim == 1 ? array : array[row]).asArray(Bool.self)
        case .causal:
            // Scaled dot-product attention aligns a causal mask to the last key.
            allowed = ids.indices.map { $0 <= ids.count - n + row }
        default:
            allowed = Array(repeating: true, count: ids.count)
        }
        let end = history + row + 1
        let held = ids.filter { $0 < end }.sorted()
        let visible = ids.indices.filter { allowed[$0] }.map { ids[$0] }.sorted()
        return (visible, held)
    }
}

@Suite struct RotatingKVCacheWindowMaskTests {

    /// A model window narrower than the cache shows the last `windowSize` tokens the cache
    /// holds, whatever the cache pins.
    @Test func narrowerWindowSeesOnlyTheLastTokens() {
        for size in [4, 8] {
            for keep in Set([0, 1, size / 2, size - 1]).sorted() {
                for windowSize in Set([1, 2, size / 2, size - 1]).sorted() {
                    for rewindCapacity in [0, 2] {
                        for history in [0, size - 1, size, size + 1, 2 * size + 3] {
                            for step in [1, size + 1] {
                                for trim in [0, 3] {
                                    for n in [1, 3] {
                                        let cache = RotatingKVCache(
                                            maxSize: size, keep: keep,
                                            rewindCapacity: rewindCapacity)
                                        for start in stride(from: 0, to: history, by: step) {
                                            let end = Swift.min(start + step, history)
                                            let kv = MLXArray(Int32(start) ..< Int32(end))
                                                .reshaped(1, 1, end - start, 1)
                                            _ = cache.update(keys: kv, values: kv)
                                        }
                                        cache.trim(trim)
                                        let position = cache.offset
                                        let rows = visibleTokens(
                                            cache, history: position, n: n,
                                            windowSize: windowSize)
                                        for (row, seen) in rows.enumerated() {
                                            let end = position + row + 1
                                            let expected = seen.held.filter {
                                                $0 >= end - windowSize
                                            }
                                            #expect(
                                                seen.visible == expected,
                                                "size \(size) keep \(keep) window \(windowSize) reserve \(rewindCapacity) history \(history) step \(step) trim \(trim) n \(n) row \(row)"
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The case that first showed it: after the first wrap the new token sits in the slot
    /// after the pinned prefix, and the two newest tokens are 7 and 8.
    @Test func decodeAfterWrapSeesTheNewestTokens() {
        let cache = RotatingKVCache(maxSize: 8, keep: 4)
        for position in 0 ..< 8 {
            let kv = MLXArray([Int32(position)]).reshaped(1, 1, 1, 1)
            _ = cache.update(keys: kv, values: kv)
        }
        let seen = visibleTokens(cache, history: 8, n: 1, windowSize: 2)
        #expect(seen[0].visible == [7, 8])
    }
}
