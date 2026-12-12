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

    /// Scales that do not divide the packed keys into a supported group size are refused
    /// instead of reaching the quantized kernels.
    @Test
    func restoreRefusesScalesThatGiveNoGroupSize() throws {
        let cache = TurboQuantKVCache(keyBits: 8, valueBits: 4, keyGroupSize: 32)
        _ = cache.update(
            keys: MLXRandom.normal([1, 2, 16, 128], key: MLXRandom.key(1)),
            values: MLXRandom.normal([1, 2, 16, 128], key: MLXRandom.key(2)))
        _ = cache.compressedAttention(
            queries: MLXRandom.normal([1, 4, 1, 128], key: MLXRandom.key(3)),
            keys: MLXRandom.normal([1, 2, 1, 128], key: MLXRandom.key(4)),
            values: MLXRandom.normal([1, 2, 1, 128], key: MLXRandom.key(5)),
            scale: 1 / Float(128).squareRoot())
        // The affine key scales and biases hold 128 / 32 = 4 values per row. Five give no whole
        // group of the 128 packed keys.
        let state = cache.state.map { array in
            array.ndim == 4 && array.dim(-1) == 4
                ? MLXArray.ones(Array(array.shape.dropLast()) + [5], dtype: array.dtype) : array
        }
        #expect(state.contains { $0.ndim == 4 && $0.dim(-1) == 5 })
        #expect(throws: (any Error).self) {
            _ = try TurboQuantKVCache.restore(state: state, metaState: cache.metaState)
        }
        // A scalar in their place has no last axis to read.
        let scalars = cache.state.map { array in
            array.ndim == 4 && array.dim(-1) == 4 ? MLXArray(Float(1)).asType(array.dtype) : array
        }
        #expect(throws: (any Error).self) {
            _ = try TurboQuantKVCache.restore(state: scalars, metaState: cache.metaState)
        }
    }
}
