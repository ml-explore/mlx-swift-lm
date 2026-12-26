// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct DeepseekV3LatentAttentionTests {

    private static let heads = 2
    private static let nope = 32
    private static let rope = 8
    private static let valueDim = 32
    private static let latent = 64

    private static func model() throws -> DeepseekV3Model {
        let json = """
            {
                "model_type": "deepseek_v3", "vocab_size": 64, "hidden_size": 64,
                "intermediate_size": 64, "moe_intermediate_size": 32, "num_hidden_layers": 2,
                "num_attention_heads": \(heads), "num_key_value_heads": \(heads),
                "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
                "n_group": 2, "topk_group": 1, "norm_topk_prob": true,
                "routed_scaling_factor": 1.0, "first_k_dense_replace": 1, "moe_layer_freq": 1,
                "q_lora_rank": 32, "kv_lora_rank": \(latent), "qk_rope_head_dim": \(rope),
                "qk_nope_head_dim": \(nope), "v_head_dim": \(valueDim), "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0, "max_position_embeddings": 1024, "attention_bias": false
            }
            """
        return DeepseekV3Model(
            try JSONDecoder().decode(DeepseekV3Configuration.self, from: Data(json.utf8)))
    }

    /// Random weights under the names of a checkpoint with one `kv_b_proj` per layer.
    private static func joinedWeights(of model: DeepseekV3Model) -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (index, (name, value)) in model.parameters().flattened()
            .sorted(by: { $0.0 < $1.0 }).enumerated()
        {
            let key = MLXRandom.key(UInt64(index))
            if name.hasSuffix("unembed_out.weight") { continue }
            if name.hasSuffix("embed_q.weight") {
                weights[name.replacingOccurrences(of: "embed_q", with: "kv_b_proj")] =
                    MLXRandom.normal([heads * (nope + valueDim), latent], key: key) * 0.2
            } else {
                weights[name] = MLXRandom.normal(value.shape, key: key) * 0.2
            }
        }
        return weights
    }

    private static func load(
        _ weights: [String: MLXArray],
        quantization: BaseConfiguration.PerLayerQuantization? = nil
    ) throws -> DeepseekV3Model {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appending(component: "model.safetensors"))
        let model = try model()
        try loadWeights(
            modelDirectory: directory, model: model, perLayerQuantization: quantization)
        return model
    }

    /// Attention with per-head keys and values taken from `kv_b_proj`, without a cache.
    private static func perHeadAttention(
        _ x: MLXArray, attention: DeepseekV3Attention, projection: MLXArray
    ) throws -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let qAProj = try #require(attention.qAProj)
        let qALayerNorm = try #require(attention.qALayerNorm)
        let qBProj = try #require(attention.qBProj)
        let q = qBProj(qALayerNorm(qAProj(x)))
            .reshaped(batch, length, heads, -1).transposed(0, 2, 1, 3)
        let compressed = split(attention.kvAProjWithMqa(x), indices: [latent], axis: -1)
        let kv = attention.kvALayerNorm(compressed[0]).matmul(projection.T)
            .reshaped(batch, length, heads, -1).transposed(0, 2, 1, 3)
        let positions = attention.rope(
            compressed[1].reshaped(batch, length, 1, rope).transposed(0, 2, 1, 3), offset: 0)
        let queries = concatenated(
            [q[.ellipsis, ..<nope], attention.rope(q[.ellipsis, nope...], offset: 0)], axis: -1)
        let keys = concatenated(
            [kv[.ellipsis, ..<nope], repeated(positions, count: heads, axis: 1)], axis: -1)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: kv[.ellipsis, nope...],
            scale: attention.scale, mask: .causal)
        return attention.oProj(output.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
    }

    @Test(arguments: [12, DeepseekV3Attention.expandedMinimumLength + 8])
    func `a joined projection gives the per-head attention`(length: Int) throws {
        let weights = Self.joinedWeights(of: try Self.model())
        let attention = try Self.load(weights).model.layers[0].selfAttn
        let projection = try #require(weights["model.layers.0.self_attn.kv_b_proj.weight"])
        let x = MLXRandom.normal([1, length, 64], key: MLXRandom.key(100))

        let expected = try Self.perHeadAttention(x, attention: attention, projection: projection)
        let output = attention(x, mask: .causal, cache: KVCacheSimple())
        #expect(allClose(output, expected, atol: 1e-4).item(Bool.self))
    }

    @Test func `the cache holds one latent row per token`() throws {
        let model = try Self.load(Self.joinedWeights(of: try Self.model()))
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray(0 ..< 5).reshaped(1, 5), cache: cache))
        for layer in cache {
            #expect(layer.state.map(\.shape) == [[1, 1, 5, 72], [1, 1, 5, 64]])
        }
    }

    @Test(arguments: [0, 64, 1024])
    func `long and short chunks share a cache`(maxKVSize: Int) throws {
        let model = try Self.load(Self.joinedWeights(of: try Self.model()))
        let long = DeepseekV3Attention.expandedMinimumLength
        let tokens = (MLXArray(0 ..< (long + 20)) * 7 % 64).reshaped(1, -1)
        func logits(_ chunks: [Int]) throws -> MLXArray {
            let cache = try model.newCache(
                parameters: .init(maxKVSize: maxKVSize == 0 ? nil : maxKVSize))
            var start = 0
            var last = MLXArray(0)
            for chunk in chunks {
                last = model(tokens[0..., start ..< (start + chunk)], cache: cache)
                eval(last)
                start += chunk
            }
            return last[0..., -1]
        }
        // The window of a rotating cache depends on the chunks, so the last ones are equal.
        let expanded = try logits([long, 18, 1, 1])
        let latent = try logits([100, long - 100, 18, 1, 1])
        #expect(allClose(expanded, latent, atol: 1e-3).item(Bool.self))
    }

    @Test(arguments: [12, DeepseekV3Attention.expandedMinimumLength + 8])
    func `a quantized joined projection keeps its precision`(length: Int) throws {
        var weights = Self.joinedWeights(of: try Self.model())
        var settings = [String: BaseConfiguration.QuantizationOption]()
        let name = "model.layers.0.self_attn.kv_b_proj"
        let original = try #require(weights["\(name).weight"])
        let (packed, scales, biases) = quantized(original, groupSize: 32, bits: 6)
        weights["\(name).weight"] = packed
        weights["\(name).scales"] = scales
        weights["\(name).biases"] = biases
        settings[name] = .quantize(.init(groupSize: 32, bits: 6))

        let model = try Self.load(
            weights,
            quantization: .init(
                quantization: .init(groupSize: 64, bits: 4), perLayerQuantization: settings))
        let attention = model.model.layers[0].selfAttn
        #expect(attention.embedQ is QuantizedMultiLinear)
        #expect(attention.unembedOut is QuantizedMultiLinear)
        #expect(model.model.layers[1].selfAttn.embedQ is MultiLinear)

        // Compare with the projection the checkpoint describes, not with the original one.
        let stored = dequantized(packed, scales: scales, biases: biases, groupSize: 32, bits: 6)
        let x = MLXRandom.normal([2, length, 64], key: MLXRandom.key(100))
        let expected = try Self.perHeadAttention(x, attention: attention, projection: stored)
        let output = attention(x, mask: .causal, cache: nil)
        let error = sqrt((output - expected).square().mean() / expected.square().mean())
        #expect(error.item(Float.self) < 0.01)
    }

    @Test func `the split names of mlx-lm load as they are`() throws {
        let reference = try Self.load(Self.joinedWeights(of: try Self.model()))
        let weights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        #expect(weights["model.layers.0.self_attn.embed_q.weight"]?.shape == [2, 64, 32])
        #expect(weights["model.layers.0.self_attn.unembed_out.weight"]?.shape == [2, 32, 64])

        let model = try Self.load(weights)
        let tokens = MLXArray(0 ..< 9).reshaped(1, 9)
        #expect(
            allClose(model(tokens, cache: nil), reference(tokens, cache: nil)).item(Bool.self))
    }
}
