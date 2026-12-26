// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

/// Moonlight, GigaChat 3 and Kanana 2 are `deepseek_v3` checkpoints with a null `q_lora_rank`,
/// a plain query projection and a single expert group.
struct DeepseekV3QueryProjectionTests {

    private static func model(qLoraRank: String) throws -> DeepseekV3Model {
        let json = """
            {
                "model_type": "deepseek_v3", "vocab_size": 32, "hidden_size": 8,
                "intermediate_size": 16, "moe_intermediate_size": 8, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 2, "n_routed_experts": 4,
                "n_shared_experts": 1, "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1,
                "norm_topk_prob": true, "routed_scaling_factor": 1.0,
                "first_k_dense_replace": 1, "moe_layer_freq": 1, "q_lora_rank": \(qLoraRank),
                "kv_lora_rank": 4, "qk_rope_head_dim": 2, "qk_nope_head_dim": 2,
                "v_head_dim": 4, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                "max_position_embeddings": 128, "attention_bias": false
            }
            """
        return DeepseekV3Model(
            try JSONDecoder().decode(DeepseekV3Configuration.self, from: Data(json.utf8)))
    }

    private static func queryProjections(qLoraRank: String) throws -> Set<String> {
        let prefix = "model.layers.0.self_attn.q_"
        return Set(
            try model(qLoraRank: qLoraRank).parameters().flattened().map(\.0)
                .filter { $0.hasPrefix(prefix) }.map { String($0.dropFirst(prefix.count)) })
    }

    @Test func `a null rank selects the plain query projection`() throws {
        #expect(try Self.queryProjections(qLoraRank: "null") == ["proj.weight"])
        #expect(
            try Self.queryProjections(qLoraRank: "4")
                == ["a_proj.weight", "a_layernorm.weight", "b_proj.weight"])
    }

    @Test func `a single expert group picks the best experts`() throws {
        let model = try Self.model(qLoraRank: "null")
        let gate = try #require(model.model.layers[1].mlp as? DeepseekV3MoE).gate
        gate.weight = MLXRandom.normal([4, 8], key: MLXRandom.key(1))
        gate.e_score_correction_bias = MLXArray([0.3, 0, 0, -0.2] as [Float])

        let x = MLXRandom.normal([1, 6, 8], key: MLXRandom.key(2))
        let scores = sigmoid(x.matmul(gate.weight.T))
        let expected = argSort(-(scores + gate.e_score_correction_bias), axis: -1)[
            .ellipsis, ..<2]
        let weights = takeAlong(scores, expected, axis: -1)

        let (experts, routed) = gate(x)
        let order = argSort(
            -takeAlong(scores + gate.e_score_correction_bias, experts, axis: -1), axis: -1)
        #expect(
            arrayEqual(takeAlong(experts, order, axis: -1), expected.asType(experts.dtype))
                .item(Bool.self))
        #expect(
            allClose(
                takeAlong(routed, order, axis: -1),
                weights / weights.sum(axis: -1, keepDims: true)
            ).item(Bool.self))

        let logits = model(MLXArray([1, 2, 3] as [Int32]).reshaped(1, 3), cache: nil)
        #expect(logits.shape == [1, 3, 32])
        #expect(isNaN(logits).any().item(Bool.self) == false)
    }
}
