// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

private let layerCount = 6
private let prompt: [Int32] = (0 ..< 40).map { Int32(($0 * 7 + 3) % 64) }
/// Single tokens, then a chunk below and one above the length that decodes the whole cache.
private let chunks: [[Int32]] = [[11], [29], [5, 41, 2, 17], (0 ..< 20).map { Int32($0 * 3) }]

/// Head dimension 64 and two query heads per key-value head. `weight` replaces the parameters
/// for which it returns a value.
private func tinyModel(
    _ type: String, _ fields: String,
    weight: (_ name: String, _ value: MLXArray, _ key: MLXArray) -> MLXArray?
) async throws -> any LanguageModel {
    let configuration = """
        {"model_type": "\(type)", "hidden_size": 256, "num_hidden_layers": \(layerCount),
         "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2,
         "rms_norm_eps": 1e-5, "vocab_size": 64, \(fields)}
        """
    let model = try await LLMTypeRegistry.shared.createModel(
        configuration: Data(configuration.utf8), modelType: type)
    let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
    let weights = parameters.enumerated().map { index, entry in
        (entry.0, weight(entry.0, entry.1, MLXRandom.key(UInt64(index))) ?? entry.1)
    }
    model.update(parameters: ModuleParameters.unflattened(weights))
    eval(model)
    return model
}

private func tinyBitnet() async throws -> any LanguageModel {
    try await tinyModel("bitnet", #""tie_word_embeddings": true"#) { name, value, key in
        if value.dtype == .uint8 {
            // Four values of 0...2 per byte, which the kernel reads as -1...1.
            let parts = MLXRandom.randInt(low: 0, high: 3, [4] + value.shape, key: key)
            let shifts = MLXArray([Int32(1), 4, 16, 64]).reshaped(4, 1, 1)
            return (parts * shifts).sum(axis: 0).asType(.uint8)
        }
        if name.hasSuffix("weight_scale") {
            // The initializer's value is float64, which the GPU does not support.
            return MLXArray([Float(1) / 16])
        }
        return name.contains("embed_tokens") ? MLXRandom.normal(value.shape, key: key) * 0.1 : nil
    }
}

/// A low cap, so that attention without it gives other logits.
private func tinyGemma2() async throws -> any LanguageModel {
    let fields = """
        "head_dim": 64, "attn_logit_softcapping": 1.0, "final_logit_softcapping": 30.0,
        "query_pre_attn_scalar": 64.0
        """
    return try await tinyModel("gemma2", fields) { _, value, key in
        value.ndim == 2 ? MLXRandom.normal(value.shape, key: key) * 0.06 : nil
    }
}

private func logits(_ model: any LanguageModel, _ tokens: [Int32], _ cache: [KVCache]?)
    -> MLXArray
{
    let result = model(MLXArray(tokens).reshaped(1, tokens.count), cache: cache)
    eval(result)
    return result[0, -1]
}

/// Counts how often the model asks for all keys and values in full precision.
private final class RebuildCountingCache: VarianceNormalizedKVCache {
    var rebuilds = 0

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        rebuilds += 1
        return super.update(keys: keys, values: values)
    }
}

/// Bitnet and Gemma 2 decode through compressed caches.
@Suite(.serialized)
struct CompressedKVCacheDecodeTests {
    /// Runs the prompt, compresses the cache as generation does, and compares every later chunk
    /// with the logits of the same tokens without a cache.
    ///
    /// - Parameter tolerance: share of the range of the logits.
    private func decode(
        _ model: any LanguageModel, _ cache: inout [KVCache], kvBits: Int? = nil,
        kvScheme: String? = nil, tolerance: Float
    ) {
        _ = logits(model, prompt, cache)
        maybeQuantizeKVCache(cache: &cache, kvBits: kvBits, kvScheme: kvScheme)

        var tokens = prompt
        for chunk in chunks {
            tokens += chunk
            let output = logits(model, chunk, cache)
            let expected = logits(model, tokens, nil)
            let difference = abs(output - expected).max().item(Float.self)
            let range = (expected.max() - expected.min()).item(Float.self)
            #expect(
                difference <= tolerance * range,
                "\(tokens.count) tokens: difference \(difference), range \(range)")
        }
        #expect(cache.allSatisfy { $0.offset == tokens.count })
    }

    @Test func bitnetAffine() async throws {
        let model = try await tinyBitnet()
        var cache = try model.newCache(parameters: nil)
        decode(model, &cache, kvBits: 8, tolerance: 0.05)
        #expect(cache.allSatisfy { $0 is QuantizedKVCache })
    }

    @Test func bitnetTurboQuant() async throws {
        let model = try await tinyBitnet()
        var cache = try model.newCache(parameters: nil)
        decode(model, &cache, kvScheme: "turbo8v4", tolerance: 0.4)
        #expect(cache.allSatisfy { ($0 as? TurboQuantKVCache)?.isCompressed == true })
    }

    /// 0 key bits keep raw keys. "turbo4" keeps two layers at each end in an 8 bit affine cache.
    @Test(arguments: [("turbo0v4", 6), ("turbo8v4", 6), ("turbo4", 2)])
    func gemma2TurboQuant(scheme: String, turboLayers: Int) async throws {
        let model = try await tinyGemma2()
        var cache = try model.newCache(parameters: nil)
        decode(model, &cache, kvScheme: scheme, tolerance: 0.2)

        let turbo = cache.compactMap { $0 as? TurboQuantKVCache }
        #expect(turbo.count == turboLayers)
        #expect(turbo.allSatisfy { $0.isCompressed })
    }

    @Test(arguments: ["bitnet", "gemma2"])
    func varianceNormalized(type: String) async throws {
        let model = try await type == "bitnet" ? tinyBitnet() : tinyGemma2()
        let counting = (0 ..< layerCount).map { _ in
            RebuildCountingCache(tileSize: 32, keyBits: 4, valueBits: 4)
        }
        var cache: [KVCache] = counting
        decode(model, &cache, tolerance: 0.4)
        #expect(counting.allSatisfy { $0.rebuilds == 0 })
    }
}
