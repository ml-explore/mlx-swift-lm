// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM

@Suite("Phi-3.5-MoE routing")
struct PhiMoERoutingTests {

    /// The router is the identity, so the input holds the gates.
    private static func makeBlock() throws -> PhiMoESparseMoeBlock {
        let json = """
            {
              "model_type": "phimoe", "vocab_size": 32, "hidden_size": 4, "intermediate_size": 8,
              "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
              "max_position_embeddings": 128, "original_max_position_embeddings": 128,
              "rms_norm_eps": 1e-5, "num_local_experts": 4, "num_experts_per_tok": 2,
              "rope_theta": 10000.0, "router_jitter_noise": 0.01
            }
            """
        let config = try JSONDecoder().decode(PhiMoEConfiguration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 35)) {
            let block = PhiMoESparseMoeBlock(config)
            block.update(
                parameters: ModuleParameters.unflattened(["gate.weight": MLXArray.eye(4)]))
            eval(block)
            return block
        }
    }

    /// The experts and weights are those of `sparsemixer` in mlx-lm for the same gates.
    @Test(
        "Experts are weighted as in the reference",
        arguments: [
            ([5, 1, 0, 0], [0, 1], [1.0, 1.0]),
            ([3, 2.99, 2.95, -1], [0, 1], [0.339988, 0.509999]),
            ([-1, -1.01, -1.5, -4], [0, 1], [0.5025, 1.0]),
            ([0.5, 0.495, 0.1, 0.099], [0, 1], [0.50125, 1.0]),
            ([-0.2, 0.001, 0.00099, -3], [1, 2], [0.500003, 1.0]),
        ] as [([Float], [Int32], [Float])])
    func weights(gates: [Float], experts: [Int32], weights: [Float]) throws {
        let block = try Self.makeBlock()
        let x = MLXArray(gates, [1, 1, 4])

        let outputs = block.switchMLP(x, MLXArray(experts, [1, 1, 2]))
        let expected = (outputs * MLXArray(weights, [1, 1, 2, 1])).sum(axis: -2)

        #expect(allClose(block(x), expected, rtol: 1e-4, atol: 1e-5).item(Bool.self))
    }
}
