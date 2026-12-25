// Copyright © 2026 Apple Inc.

import MLX
import Testing

@testable import MLXLMCommon

@Suite(.serialized)
struct AttentionScoreSoftCapTests {
    private static let cap: Float = 1
    private static let scale: Float = 0.125

    private func random(_ heads: Int, _ count: Int, _ seed: UInt64) -> MLXArray {
        MLXRandom.normal([1, heads, count, 64], key: MLXRandom.key(seed))
    }

    /// Attention over the cache's decoded keys and values.
    private func reference(
        _ cache: KVCache, _ queries: MLXArray,
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode, cap: Float?
    ) throws -> MLXArray {
        let (keys, values) = try #require(cache.currentKeyValues())
        var scores = attentionScores(queries: queries, keys: keys, scale: Self.scale)
        if let cap { scores = tanh(scores / cap) * cap }
        let weights = softmax(applyAttentionMask(scores: scores, mask: mask), axis: -1)
        return attentionValues(weights: weights, values: values, queryHeadCount: queries.dim(1))
    }

    private func expectCapped(_ cache: any SharedAttentionKVCache, length: Int) throws {
        let queries = random(4, length, 7)
        let total = cache.offset
        let causal = MLXArray.tri(length, m: total, k: total - length, type: Bool.self)
        for mask: MLXFast.ScaledDotProductAttentionMaskMode in [.none, .causal, .array(causal)] {
            let output = cache.attend(
                queries: queries, scale: Self.scale, mask: mask, scoreSoftCap: Self.cap)
            let expected = try reference(cache, queries, mask, cap: Self.cap)
            let uncapped = try reference(cache, queries, mask, cap: nil)

            #expect(output.shape == [1, 4, length, 64])
            #expect(abs(output - expected).max().item(Float.self) < 1e-3)
            #expect(abs(uncapped - expected).max().item(Float.self) > 1e-2)
        }
    }

    /// 0 key bits keep raw keys and 8 use affine keys. Chunks of 16 and more decode the cache.
    @Test(arguments: [0, 8, 4], [1, 4, 20])
    func turboQuant(keyBits: Int, length: Int) throws {
        let cache = TurboQuantKVCache(bits: 4, keyBits: keyBits, valueBits: 4)
        cache.updateForAttention(keys: random(2, 40, 1), values: random(2, 40, 2))
        cache.updateForAttention(keys: random(2, 1, 3), values: random(2, 1, 4))
        if length > 1 {
            cache.updateForAttention(
                keys: random(2, length - 1, 5), values: random(2, length - 1, 6))
        }
        try #require(cache.isCompressed)
        try expectCapped(cache, length: length)
    }

    @Test func turboQuantBeforeCompression() throws {
        let cache = TurboQuantKVCache(bits: 4)
        cache.updateForAttention(keys: random(2, 8, 1), values: random(2, 8, 2))
        try #require(!cache.isCompressed)
        try expectCapped(cache, length: 8)
    }

    /// Chunks of 64 and more take the fused kernel when scores are not capped.
    @Test(arguments: [1, 4, 64])
    func varianceNormalized(length: Int) throws {
        let cache = VarianceNormalizedKVCache(tileSize: 32, keyBits: 4, valueBits: 4)
        cache.updateForAttention(keys: random(2, 72, 1), values: random(2, 72, 2))
        try expectCapped(cache, length: length)
    }
}
