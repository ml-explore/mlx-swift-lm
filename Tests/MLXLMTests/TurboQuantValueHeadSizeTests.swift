// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Attention layers whose values are narrower than their keys, as in DeepSeek-V3's MLA
/// (keys 192, values 128).
@Suite("TurboQuant value head size")
struct TurboQuantValueHeadSizeTests {
    let keyHeadDim = 192
    let valueHeadDim = 128

    private func filledLayer(seed: UInt64) -> KVCacheSimple {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXRandom.normal([1, 2, 24, keyHeadDim], key: MLXRandom.key(seed)),
            values: MLXRandom.normal([1, 2, 24, valueHeadDim], key: MLXRandom.key(seed + 1)))
        return cache
    }

    /// Six layers, so the two in the middle are not boundary layers.
    @Test(arguments: [(4, 4), (0, 4), (8, 3)])
    func narrowerValuesKeepTheLayerUsable(keyBits: Int, valueBits: Int) throws {
        var caches: [KVCache] = (0 ..< 6).map { filledLayer(seed: UInt64($0) * 2) }
        let reference = caches.map { $0.copy() }

        maybeTurboQuantizeKVCache(
            cache: &caches, keyBits: keyBits, valueBits: valueBits, quantizedKVStart: 0)

        for layer in [2, 3] {
            try #require(caches[layer] is KVCacheSimple, "layer \(layer) was converted")
        }
        #expect(!caches.contains { $0 is TurboQuantKVCache })

        let queries = MLXRandom.normal([1, 4, 1, keyHeadDim], key: MLXRandom.key(100))
        let keys = MLXRandom.normal([1, 2, 1, keyHeadDim], key: MLXRandom.key(101))
        let values = MLXRandom.normal([1, 2, 1, valueHeadDim], key: MLXRandom.key(102))
        let scale = 1 / Float(keyHeadDim).squareRoot()

        for (cache, original) in zip(caches, reference) {
            let output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale)
            #expect(output.shape == [1, 4, 1, valueHeadDim])

            let (allKeys, allValues) = original.update(keys: keys, values: values)
            let expected = MLXFast.scaledDotProductAttention(
                queries: queries, keys: allKeys, values: allValues, scale: scale, mask: .none)
            #expect(allClose(output, expected, rtol: 0.1, atol: 0.1).item(Bool.self))
        }
    }

    @Test func reportNamesTheShapeAndStrictValidationRefusesIt() throws {
        let caches: [KVCache] = (0 ..< 6).map { filledLayer(seed: UInt64($0) * 2) }
        let turbo = try TurboQuantKVCacheConfiguration(
            keyPrecision: .fourBit, valuePrecision: .fourBit)

        let report = kvCacheRuntimeReport(
            cache: caches,
            configuration: KVCacheConfiguration(
                strategy: .turboQuant(turbo), compatibility: .allowPartial))
        for layer in [2, 3] {
            #expect(report.layers[layer].state == .skipped)
            #expect(report.layers[layer].reason == .unsupportedShape)
        }

        #expect(throws: KVCacheConfigurationError.self) {
            try validateKVCacheCompatibility(
                caches,
                configuration: KVCacheConfiguration(
                    strategy: .turboQuant(turbo), compatibility: .requireAllLayers))
        }
    }
}
