// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

/// LoRA training runs a model without a cache. The forward must mask later tokens there too.
struct UncachedForwardMaskTests {

    struct Subject: CustomTestStringConvertible, Sendable {
        let testDescription: String
        let make: @Sendable () throws -> any LLMModel
    }

    static let subjects = [
        Subject(testDescription: "GraniteMoeHybrid") {
            GraniteMoeHybridModel(try decode(graniteJSON))
        },
        Subject(testDescription: "NemotronH") { NemotronHModel(try decode(nemotronJSON)) },
        Subject(testDescription: "AfMoE") { AfMoEModel(try decode(afmoeJSON)) },
    ]

    /// Longer than the sliding window of the AfMoE model.
    static let tokens: [Int32] = [3, 14, 15, 9, 26, 5, 30, 8, 7, 29, 2, 23]

    @Test(arguments: subjects)
    func `a later token does not change earlier logits`(_ subject: Subject) throws {
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let model = try subject.make()
            var changed = Self.tokens
            changed[changed.count - 1] = 11
            let first = Self.logits(model, Self.tokens, cache: nil)
            let second = Self.logits(model, changed, cache: nil)
            let difference = abs(first - second)[0..., ..<(Self.tokens.count - 1)].max()
            #expect(difference.item(Float.self) < 1e-5)
        }
    }

    @Test(arguments: subjects)
    func `logits match a forward with a cache`(_ subject: Subject) throws {
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let model = try subject.make()
            let uncached = Self.logits(model, Self.tokens, cache: nil)
            let cached = Self.logits(
                model, Self.tokens, cache: try model.newCache(parameters: nil))
            #expect(abs(uncached - cached).max().item(Float.self) < 1e-5)
        }
    }

    static func logits(_ model: any LLMModel, _ tokens: [Int32], cache: [KVCache]?) -> MLXArray {
        model(MLXArray(tokens)[.newAxis], cache: cache).asType(.float32)
    }

    static func decode<T: Decodable>(_ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    static let graniteJSON = """
        {
            "model_type": "granitemoehybrid", "vocab_size": 32, "hidden_size": 16,
            "intermediate_size": 32, "num_hidden_layers": 4,
            "max_position_embeddings": 128, "num_attention_heads": 2,
            "num_key_value_heads": 1, "attention_bias": false,
            "embedding_multiplier": 1.0, "attention_multiplier": 1.0,
            "logits_scaling": 1.0, "residual_multiplier": 1.0,
            "layer_types": ["mamba", "attention", "mamba", "attention"],
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "shared_intermediate_size": 16,
            "mamba_n_heads": 2, "mamba_d_head": 16, "mamba_d_state": 32,
            "mamba_d_conv": 4, "mamba_n_groups": 1,
            "mlp_bias": false, "position_embedding_type": "rope",
            "tie_word_embeddings": true
        }
        """

    static let nemotronJSON = """
        {
            "model_type": "nemotron_h", "vocab_size": 32, "hidden_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "mamba_num_heads": 2, "mamba_head_dim": 16, "ssm_state_size": 32,
            "conv_kernel": 4, "n_groups": 1, "intermediate_size": 64,
            "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 32,
            "n_routed_experts": 4, "num_experts_per_tok": 2,
            "hybrid_override_pattern": "M*-*", "layer_norm_epsilon": 1e-5,
            "n_group": 1, "topk_group": 1
        }
        """

    static let afmoeJSON = """
        {
            "model_type": "afmoe", "vocab_size": 32, "hidden_size": 16,
            "intermediate_size": 32, "moe_intermediate_size": 16, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "rms_norm_eps": 1e-6, "num_experts": 4, "num_experts_per_tok": 2,
            "num_shared_experts": 1, "num_dense_layers": 2, "n_group": 1, "topk_group": 1,
            "layer_types": ["sliding_attention", "full_attention",
                            "sliding_attention", "full_attention"],
            "sliding_window": 8, "tie_word_embeddings": true
        }
        """
}
