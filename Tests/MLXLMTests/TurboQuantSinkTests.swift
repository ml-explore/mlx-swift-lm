// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private let headDim = 64
private let scale: Float = 0.125

private func random(_ heads: Int, _ length: Int, seed: UInt64) -> MLXArray {
    MLXRandom.normal([1, heads, length, headDim], key: MLXRandom.key(seed))
}

/// A cache of `length` rows, packed by its last one.
private func packedCache(
    keyBits: Int, valueBits: Int, keyHeads: Int, length: Int
) -> TurboQuantKVCache {
    let cache = TurboQuantKVCache(bits: valueBits, keyBits: keyBits, valueBits: valueBits)
    let keys = random(keyHeads, length, seed: 1).asType(.float16)
    let values = random(keyHeads, length, seed: 2).asType(.float16)
    cache.updateForAttention(
        keys: keys[.ellipsis, ..<(length - 1), 0...],
        values: values[.ellipsis, ..<(length - 1), 0...])
    cache.updateForAttention(
        keys: keys[.ellipsis, (length - 1)..., 0...],
        values: values[.ellipsis, (length - 1)..., 0...])
    return cache
}

@Suite(.serialized)
struct TurboQuantSinkTests {
    /// An array mask materializes the scores, no mask and a causal one go to the decode kernels.
    @Test(arguments: [(0, 4), (8, 4), (8, 3), (4, 4)], [(1, 60), (1, 300), (4, 60), (4, 300)])
    func kernelsMatchMaterializedScores(
        bits: (keys: Int, values: Int), size: (length: Int, context: Int)
    ) {
        let heads = 6
        let sinks = MLXArray([-2, 0, 2, 4, 6, 8] as [Float])
        let cache = packedCache(
            keyBits: bits.keys, valueBits: bits.values, keyHeads: 2, length: size.context)
        let queries = random(heads, size.length, seed: 3)
        let mask = createCausalMask(n: size.length, offset: size.context - size.length)

        func attend(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, _ sinks: MLXArray?)
            -> MLXArray
        {
            cache.attend(
                queries: queries, scale: scale, mask: mask, sinks: sinks)
        }
        let expected = attend(.array(mask), sinks)
        let output = attend(size.length == 1 ? .none : .causal, sinks)

        #expect(allClose(output, expected, rtol: 5e-3, atol: 5e-3).item(Bool.self))
        #expect(!allClose(output, attend(.array(mask), nil), atol: 0.05).item(Bool.self))
    }

    /// Repeating the keys for 64 query heads would take 400 MB here.
    @Test(arguments: [false, true])
    func keysAreNotRepeatedForQueryHeads(masked: Bool) {
        let heads = 64
        let length = 16_384
        let cache = packedCache(keyBits: 0, valueBits: 4, keyHeads: 8, length: length)
        let queries = random(heads, 1, seed: 3)
        eval(queries, cache.state)

        let before = Memory.activeMemory
        Memory.peakMemory = 0
        let output = cache.attend(
            queries: queries, scale: scale,
            mask: masked ? .array(MLXArray.ones([1, 1, 1, length], dtype: .bool)) : .none,
            sinks: MLXArray.zeros([heads]))
        eval(output)

        #expect(Memory.peakMemory - before < 200_000_000)
    }
}
