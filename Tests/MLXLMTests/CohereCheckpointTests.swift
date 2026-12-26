// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct CohereCheckpointTests {

    private static func model(_ extra: String = "") throws -> CohereModel {
        let json = """
            {
                "model_type": "cohere", "hidden_size": 16, "num_hidden_layers": 1,
                "intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
                "vocab_size": 32, "layer_norm_eps": 1e-5, "logit_scale": 0.0625,
                "rope_theta": 10000.0\(extra)
            }
            """
        return CohereModel(
            try JSONDecoder().decode(CohereConfiguration.self, from: Data(json.utf8)))
    }

    private static func norms(_ extra: String = "") throws -> Set<String> {
        Set(try model(extra).parameters().flattened().map(\.0).filter { $0.contains("norm") })
    }

    @Test func `the norms have a bias only if the configuration asks for it`() throws {
        let weights: Set = ["model.norm.weight", "model.layers.0.input_layernorm.weight"]
        let biases: Set = ["model.norm.bias", "model.layers.0.input_layernorm.bias"]
        #expect(try Self.norms() == weights)
        #expect(try Self.norms(#", "layer_norm_bias": true"#) == weights.union(biases))
    }

    @Test func `query and key norms have a weight row for every head`() throws {
        let attention = "model.layers.0.self_attn"
        let shapes = Dictionary(
            uniqueKeysWithValues: try Self.model(#", "use_qk_norm": true"#)
                .parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(shapes["\(attention).q_norm.weight"] == [4, 4])
        #expect(shapes["\(attention).k_norm.weight"] == [2, 4])
        #expect(try Self.norms().contains { $0.contains("self_attn") } == false)
    }

    @Test func `query and key norms standardize each head before its weight`() throws {
        let model = try Self.model(#", "use_qk_norm": true"#)
        let attention = model.model.layers[0].attention
        let norm = try #require(attention.qNorm)
        let weight = MLXArray(0 ..< 16).reshaped(4, 4).asType(.float32) / 8 + 0.5
        try norm.update(
            parameters: ModuleParameters.unflattened(["weight": weight]), verify: .all)

        let x = MLXRandom.normal([1, 3, 4, 4], key: MLXRandom.key(1)) * 3 + 2
        let centered = x - x.mean(axis: -1, keepDims: true)
        let variance = centered.square().mean(axis: -1, keepDims: true)
        let expected = weight * centered / sqrt(variance + 1e-5)
        #expect(allClose(norm(x), expected, atol: 1e-4).item(Bool.self))

        // Standardized queries and keys don't depend on the scale of their projections.
        let input = MLXRandom.normal([1, 5, 16], key: MLXRandom.key(2))
        let before = attention(input, mask: .causal, cache: nil)
        for projection in [attention.wq, attention.wk] {
            try projection.update(
                parameters: ModuleParameters.unflattened(["weight": projection.weight * 50]),
                verify: .all)
        }
        let after = attention(input, mask: .causal, cache: nil)
        #expect(allClose(before, after, atol: 1e-2).item(Bool.self))
    }
}
