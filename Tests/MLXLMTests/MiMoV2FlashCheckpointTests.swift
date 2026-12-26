// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct MiMoV2FlashCheckpointTests {

    private static func model() throws -> MiMoV2FlashModel {
        let json = """
            {
                "model_type": "mimo_v2_flash", "num_experts_per_tok": 2,
                "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 0],
                "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
                "sliding_window_size": 4, "vocab_size": 32, "hidden_size": 16,
                "intermediate_size": 32, "moe_intermediate_size": 16, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "n_shared_experts": null,
                "n_routed_experts": 4, "routed_scaling_factor": null, "topk_method": "noaux_tc",
                "scoring_func": "sigmoid", "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
                "max_position_embeddings": 64, "layernorm_epsilon": 1e-5, "rope_theta": 10000.0,
                "swa_rope_theta": 10000.0, "swa_num_attention_heads": 2,
                "swa_num_key_value_heads": 1, "head_dim": 8, "v_head_dim": 8, "swa_head_dim": 8,
                "swa_v_head_dim": 8, "partial_rotary_factor": 1.0
            }
            """
        return MiMoV2FlashModel(
            try JSONDecoder().decode(MiMoV2FlashConfiguration.self, from: Data(json.utf8)))
    }

    /// The published checkpoint has a sink bias in the sliding window layers only.
    @Test func `only the layers with a sink have its bias`() throws {
        let model = try Self.model()
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(
            weights.keys.filter { $0.contains("sink") }
                == ["model.layers.1.self_attn.attention_sink_bias"])
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        #expect(model(MLXArray([1, 2, 3])[.newAxis], cache: nil).shape == [1, 3, 32])
    }

    /// Conversion saved a sink bias for every layer while each had the parameter.
    @Test func `a folder with a sink bias in every layer loads`() throws {
        let model = try Self.model()
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        weights["model.layers.0.self_attn.attention_sink_bias"] = MLXArray.ones([2])
        let sink = MLXArray([Float(0.25), 0.5])
        weights["model.layers.1.self_attn.attention_sink_bias"] = sink

        let sanitized = model.sanitize(weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])

        let kept = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(kept["model.layers.0.self_attn.attention_sink_bias"] == nil)
        let loaded = try #require(kept["model.layers.1.self_attn.attention_sink_bias"])
        #expect(allClose(loaded, sink).item(Bool.self))
    }
}
