// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("TurboQuant restore group size")
struct TurboQuantRestoreGroupSizeTests {

    /// Affine keys saved with a group size other than the default keep it through a restore,
    /// so the next token is quantized and read with the scales the file holds.
    @Test(arguments: [32, 128])
    func restoredCacheKeepsTheKeyGroupSize(groupSize: Int) throws {
        let headDim = 128
        let cache = TurboQuantKVCache(keyBits: 8, valueBits: 4, keyGroupSize: groupSize)
        _ = cache.update(
            keys: MLXRandom.normal([1, 2, 16, headDim], key: MLXRandom.key(1)),
            values: MLXRandom.normal([1, 2, 16, headDim], key: MLXRandom.key(2)))

        let scale = 1 / Float(headDim).squareRoot()
        func step(_ cache: TurboQuantKVCache, seed: UInt64) -> MLXArray {
            cache.compressedAttention(
                queries: MLXRandom.normal([1, 4, 1, headDim], key: MLXRandom.key(seed)),
                keys: MLXRandom.normal([1, 2, 1, headDim], key: MLXRandom.key(seed + 1)),
                values: MLXRandom.normal([1, 2, 1, headDim], key: MLXRandom.key(seed + 2)),
                scale: scale)
        }
        _ = step(cache, seed: 10)
        #expect(cache.isCompressed)
        #expect(cache.keyGroupSize == groupSize)

        let restored = try #require(
            TurboQuantKVCache.restore(state: cache.state, metaState: cache.metaState)
                as? TurboQuantKVCache)
        try #require(restored.keyGroupSize == groupSize)

        let expected = step(cache, seed: 20)
        let output = step(restored, seed: 20)
        #expect(output.shape == expected.shape)
        #expect(allClose(output, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self))

        let (keys, _) = try #require(restored.currentKeyValues())
        let (expectedKeys, _) = try #require(cache.currentKeyValues())
        #expect(allClose(keys, expectedKeys, rtol: 1e-3, atol: 1e-3).item(Bool.self))
    }
}
