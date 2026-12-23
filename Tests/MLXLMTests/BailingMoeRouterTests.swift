// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

struct BailingMoeRouterTests {

    static let configuration = """
        {
          "model_type": "bailing_moe",
          "hidden_size": 4,
          "intermediate_size": 8,
          "moe_intermediate_size": 8,
          "num_experts": 8,
          "num_shared_experts": 1,
          "norm_topk_prob": true,
          "num_attention_heads": 2,
          "num_experts_per_tok": 2,
          "num_hidden_layers": 1,
          "num_key_value_heads": 2,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000,
          "vocab_size": 16,
          "first_k_dense_replace": 0,
          "use_bias": false,
          "use_qkv_bias": false,
          "use_qk_norm": false,
          "tie_word_embeddings": false,
          "partial_rotary_factor": 1.0,
          "moe_router_enable_expert_bias": true,
          "routed_scaling_factor": 2.5,
          "score_function": "sigmoid",
          "n_group": 2,
          "topk_group": 1
        }
        """

    /// A router whose logits for the first input vector are `logits`, with `bias` as the expert bias.
    static func gate(logits: [Float], bias: [Float]) throws -> BailingMoeGate {
        let arguments = try JSONDecoder().decode(
            BailingMoeConfiguration.self, from: Data(configuration.utf8))
        let gate = BailingMoeGate(arguments)
        var weight = [Float](repeating: 0, count: 8 * 4)
        for (expert, logit) in logits.enumerated() { weight[expert * 4] = logit }
        try gate.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": MLXArray(weight, [8, 4]),
                "expert_bias": MLXArray(bias),
            ]), verify: .noUnusedKeys)
        return gate
    }

    static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    @Test func `the expert bias picks the experts but does not weigh them`() throws {
        // Group 0 holds the larger scores and is kept. Inside it the bias lifts experts 2 and 3
        // above 0 and 1, so they are chosen, yet their weights come from the scores alone.
        let logits: [Float] = [2, 1, 0.5, 0, 1.5, 0.2, -0.5, -1]
        let bias: [Float] = [0, 0, 0.3, 0.5, 0, 0, 0, 0]
        let gate = try Self.gate(logits: logits, bias: bias)

        let x = MLXArray([1, 0, 0, 0] as [Float], [1, 1, 4])
        let (indices, weights) = gate.groupSelect(x)

        let chosen = indices.reshaped(-1).asArray(Int32.self).map(Int.init)
        #expect(Set(chosen) == [2, 3])

        let scores = chosen.map { Self.sigmoid(logits[$0]) }
        let total = scores.reduce(0, +)
        let expected = scores.map { $0 / total * 2.5 }
        let actual = weights.reshaped(-1).asArray(Float.self)
        for (got, want) in zip(actual, expected) {
            #expect(abs(got - want) < 1e-5)
        }
    }

    @Test func `a router without bias weighs the chosen experts by their scores`() throws {
        let logits: [Float] = [2, 1, 0.5, 0, 1.5, 0.2, -0.5, -1]
        let gate = try Self.gate(logits: logits, bias: [Float](repeating: 0, count: 8))

        let x = MLXArray([1, 0, 0, 0] as [Float], [1, 1, 4])
        let (indices, weights) = gate.groupSelect(x)

        let chosen = indices.reshaped(-1).asArray(Int32.self).map(Int.init)
        #expect(Set(chosen) == [0, 1])
        let scores = chosen.map { Self.sigmoid(logits[$0]) }
        let total = scores.reduce(0, +)
        for (got, want) in zip(
            weights.reshaped(-1).asArray(Float.self), scores.map { $0 / total * 2.5 })
        {
            #expect(abs(got - want) < 1e-5)
        }
    }
}
