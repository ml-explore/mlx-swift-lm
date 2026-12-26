// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct CohereCheckpointTests {

    private static func norms(_ extra: String = "") throws -> Set<String> {
        let json = """
            {
                "model_type": "cohere", "hidden_size": 16, "num_hidden_layers": 1,
                "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 2,
                "vocab_size": 32, "layer_norm_eps": 1e-5, "logit_scale": 0.0625,
                "rope_theta": 10000.0\(extra)
            }
            """
        let model = CohereModel(
            try JSONDecoder().decode(CohereConfiguration.self, from: Data(json.utf8)))
        return Set(model.parameters().flattened().map(\.0).filter { $0.contains("norm") })
    }

    @Test func `the norms have a bias only if the configuration asks for it`() throws {
        let weights: Set = ["model.norm.weight", "model.layers.0.input_layernorm.weight"]
        let biases: Set = ["model.norm.bias", "model.layers.0.input_layernorm.bias"]
        #expect(try Self.norms() == weights)
        #expect(try Self.norms(#", "layer_norm_bias": true"#) == weights.union(biases))
    }
}
