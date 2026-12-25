// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct JambaExpertTests {

    private static func configuration(hiddenSize: Int = 16, experts: Int = 4) throws
        -> JambaConfiguration
    {
        let json = """
            {
                "model_type": "jamba", "hidden_size": \(hiddenSize), "intermediate_size": 32,
                "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
                "attn_layer_offset": 1, "attn_layer_period": 2, "expert_layer_offset": 1,
                "expert_layer_period": 2, "mamba_d_conv": 4, "mamba_d_state": 16,
                "mamba_expand": 2, "num_experts": \(experts), "num_experts_per_tok": 2,
                "rms_norm_eps": 1e-6, "max_position_embeddings": 64, "vocab_size": 32,
                "tie_word_embeddings": true
            }
            """
        return try JSONDecoder().decode(JambaConfiguration.self, from: Data(json.utf8))
    }

    /// Checkpoints keep each expert apart, under `feed_forward.experts`.
    private static func checkpoint(of model: JambaModel) -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (key, value) in model.parameters().flattened() {
            let parts = key.components(separatedBy: ".switch_mlp.")
            guard parts.count == 2 else {
                weights[key] = value
                continue
            }
            for expert in 0 ..< value.dim(0) {
                weights["\(parts[0]).experts.\(expert).\(parts[1])"] = value[expert]
            }
        }
        return weights
    }

    @Test func `a checkpoint with experts loads`() throws {
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let source = JambaModel(try Self.configuration())
            let tokens = MLXArray([1, 2, 3, 4])[.newAxis]
            let expected = source(tokens, cache: nil)

            // The second and the fourth layer have experts.
            let weights = Self.checkpoint(of: source)
            for layer in 0 ..< 4 {
                let prefix = "model.layers.\(layer).feed_forward"
                #expect((weights["\(prefix).gate_proj.weight"] != nil) == (layer % 2 == 0))
                #expect((weights["\(prefix).experts.3.up_proj.weight"] != nil) == (layer % 2 == 1))
                #expect((weights["\(prefix).router.weight"] != nil) == (layer % 2 == 1))
            }

            let model = JambaModel(try Self.configuration())
            try model.update(
                parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)),
                verify: [.all])
            #expect(allClose(model(tokens, cache: nil), expected).item(Bool.self))
        }
    }

    /// As in transformers, the weights are the two largest of the softmax over all experts.
    @Test(arguments: [DType.float32, .bfloat16])
    func `the experts are weighted by the softmax over all of them`(dtype: DType) throws {
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let block = JambaSparseMoeBlock(try Self.configuration(hiddenSize: 4))
            block.update(
                parameters: ModuleParameters.unflattened(["router.weight": MLXArray.eye(4)]))
            block.apply { $0.asType(dtype) }
            let gates = MLXArray([1, 0.5, 0, 0] as [Float], [1, 1, 4]).asType(dtype)

            let outputs = block.switchMLP(gates, MLXArray([0, 1] as [Int32], [1, 1, 2]))
            let weights = softmax(gates.asType(.float32), axis: -1)[.ellipsis, ..<2]
            let expected = (outputs * weights[.ellipsis, .newAxis]).sum(axis: -2)
            #expect(
                allClose(block(gates).asType(.float32), expected, rtol: 2e-2, atol: 1e-3)
                    .item(Bool.self))
        }
    }
}
