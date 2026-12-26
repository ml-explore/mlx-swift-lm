// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

struct BailingMoeLing15Tests {

    /// The settings of Ling-lite-1.5, which name neither a score function nor expert groups.
    private static func model() throws -> BailingMoeModel {
        let json = """
            {
                "model_type": "bailing_moe", "first_k_dense_replace": 0, "hidden_size": 16,
                "intermediate_size": 32, "max_position_embeddings": 128,
                "moe_intermediate_size": 16, "num_experts": 8, "num_shared_experts": 2,
                "norm_topk_prob": true, "num_attention_heads": 2, "num_experts_per_tok": 3,
                "num_hidden_layers": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-6,
                "rope_scaling": null, "rope_theta": 600000, "tie_word_embeddings": false,
                "use_bias": false, "use_qkv_bias": false, "vocab_size": 32, "norm_head": false
            }
            """
        return BailingMoeModel(
            try JSONDecoder().decode(BailingMoeConfiguration.self, from: Data(json.utf8)))
    }

    @Test func `the router has no expert bias`() throws {
        let gate = try Self.model().parameters().flattened().map(\.0)
            .filter { $0.contains(".gate.") }
        #expect(gate == ["model.layers.0.mlp.gate.gate_proj.weight"])
    }

    @Test func `the router weighs experts by a softmax over all of them`() throws {
        let model = try Self.model()
        let block = try #require(model.model.layers[0].mlp as? BailingMoeSparseMoeBlock)
        let x = MLXRandom.normal([1, 6, 16], key: MLXRandom.key(1))
        let scores = softmax(block.gate(x), axis: -1)
        let expected = argSort(-scores, axis: -1)[.ellipsis, ..<3]
        let kept = takeAlong(scores, expected, axis: -1)

        let (experts, weights) = block.gate.groupSelect(x)
        let order = argSort(-weights, axis: -1)
        #expect(
            arrayEqual(takeAlong(experts, order, axis: -1), expected.asType(experts.dtype))
                .item(Bool.self))
        #expect(
            allClose(
                takeAlong(weights, order, axis: -1), kept / kept.sum(axis: -1, keepDims: true)
            ).item(Bool.self))

        let logits = model(MLXArray([1, 2, 3] as [Int32]).reshaped(1, 3), cache: nil)
        #expect(logits.shape == [1, 3, 32])
    }
}
