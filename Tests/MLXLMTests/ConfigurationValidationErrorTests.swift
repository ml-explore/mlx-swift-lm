// Copyright © 2026 Apple Inc.

import Foundation
import MLXLLM
import MLXLMCommon
import Testing

/// Configuration values the models cannot run with are refused as
/// `ModelFactoryError.invalidConfiguration`, not as a JSON decoding failure.
@Suite struct ConfigurationValidationErrorTests {

    private static var dense: [String: Any] {
        [
            "hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16,
            "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 32,
            "max_position_embeddings": 64,
        ]
    }

    private func decode<T: Decodable>(
        _ type: T.Type, _ base: [String: Any], _ extra: [String: Any]
    ) throws -> T {
        let json = base.merging(extra) { _, new in new }
        return try JSONDecoder().decode(type, from: JSONSerialization.data(withJSONObject: json))
    }

    @Test func ropeScalingWithoutAFactorIsAnInvalidConfiguration() {
        let scaling: [String: Any] = ["rope_scaling": ["rope_type": "linear"]]
        #expect(throws: ModelFactoryError.self) {
            try decode(LlamaConfiguration.self, Self.dense, scaling)
        }
        #expect(throws: ModelFactoryError.self) {
            try decode(ApertusConfiguration.self, Self.dense, scaling)
        }
        #expect(throws: ModelFactoryError.self) {
            try decode(InternLM2Configuration.self, Self.dense, scaling)
        }
    }

    @Test func nemotronHWithoutALayerPatternIsAnInvalidConfiguration() {
        let nemotron: [String: Any] = [
            "vocab_size": 32, "hidden_size": 8, "num_attention_heads": 2,
            "num_key_value_heads": 1, "mamba_num_heads": 2, "mamba_head_dim": 4,
            "ssm_state_size": 4, "conv_kernel": 4, "n_groups": 1,
        ]
        #expect(throws: ModelFactoryError.self) {
            try decode(NemotronHConfiguration.self, nemotron, [:])
        }
    }
}
