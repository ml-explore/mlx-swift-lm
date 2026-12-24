// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// Every key the configurations under test require.
private let requiredKeys = """
    "model_type": "test", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-05,
    "vocab_size": 100, "max_position_embeddings": 4096, "original_max_position_embeddings": 4096,
    "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
    "attention_multiplier": 1.0, "embedding_multiplier": 1.0, "logits_scaling": 1.0,
    "residual_multiplier": 1.0, "num_experts": 4, "num_local_experts": 4,
    "num_experts_per_tok": 2, "decoder_sparse_step": 1, "mlp_only_layers": [],
    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 2, "sliding_window": 128
    """

struct RopeSettingsTests {
    private func configuration<C: Decodable>(_: C.Type, _ rope: String) throws -> C {
        try JSONDecoder().decode(C.self, from: Data("{\(requiredKeys), \(rope)}".utf8))
    }

    private let defaultParameters = """
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}
        """

    @Test func ropeThetaIsReadFromRopeParameters() throws {
        let rope = defaultParameters
        #expect(try configuration(LlamaConfiguration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(Qwen2Configuration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(Qwen3Configuration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(Qwen3MoEConfiguration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(Qwen3NextConfiguration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(SmolLM3Configuration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(GraniteConfiguration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(GPTOSSConfiguration.self, rope).ropeTheta == 500_000)
        #expect(try configuration(Phi3Configuration.self, rope).ropeTheta == 500_000)
    }

    @Test func theDefaultRopeTypeAddsNoScaling() throws {
        let rope = defaultParameters
        #expect(try configuration(LlamaConfiguration.self, rope).ropeScaling == nil)
        #expect(try configuration(Qwen2Configuration.self, rope).ropeScaling == nil)
        #expect(try configuration(GPTOSSConfiguration.self, rope).ropeScaling == nil)
        #expect(try configuration(Phi3Configuration.self, rope).ropeScaling == nil)
    }

    @Test func llama3ScalingIsReadFromRopeParameters() throws {
        let entry = """
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
            """
        let new = try configuration(
            LlamaConfiguration.self,
            #""rope_parameters": {"rope_theta": 500000.0, \#(entry)}"#)
        let old = try configuration(
            LlamaConfiguration.self,
            #""rope_theta": 500000.0, "rope_scaling": {\#(entry)}"#)

        func rotated(_ configuration: LlamaConfiguration) -> MLXArray {
            let rope = initializeRope(
                dims: 16, base: configuration.ropeTheta, traditional: false,
                scalingConfig: configuration.ropeScaling, maxPositionEmbeddings: 131_072)
            return rope(MLXArray.ones([1, 1, 4, 16]), offset: 1000)
        }
        #expect(rotated(new).allClose(rotated(old)).item(Bool.self))
    }

    @Test func yarnAndLongRopeScalingAreReadFromRopeParameters() throws {
        let yarn = try configuration(
            GPTOSSConfiguration.self,
            """
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 150000.0, "factor": 32.0,
                "original_max_position_embeddings": 4096, "truncate": false,
                "attention_factor": null}
            """)
        #expect(yarn.ropeScaling?["rope_type"] == .string("yarn"))
        #expect(yarn.ropeScaling?["factor"]?.asFloat() == 32)

        let longRope = try configuration(
            Phi3Configuration.self,
            """
            "rope_parameters": {"rope_type": "longrope", "rope_theta": 10000.0,
                "short_factor": [1.05, 1.1], "long_factor": [1.2, 1.3]}
            """)
        #expect(longRope.ropeScaling?.type == "longrope")
        #expect(longRope.ropeScaling?.shortFactor == [1.05, 1.1])
        #expect(longRope.ropeScaling?.longFactor == [1.2, 1.3])
    }

    @Test func thePartialRotaryFactorIsReadFromRopeParameters() throws {
        let rope = """
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25}
            """
        #expect(try configuration(Qwen3NextConfiguration.self, rope).partialRotaryFactor == 0.25)
        #expect(try configuration(Phi3Configuration.self, rope).partialRotaryFactor == 0.25)
    }

    @Test func ropeScalingTakesPrecedenceOverRopeParameters() throws {
        let both = try configuration(
            Qwen2Configuration.self,
            """
            "rope_theta": 20000.0, "rope_scaling": {"rope_type": "linear", "factor": 2.0},
            "rope_parameters": {"rope_type": "linear", "factor": 4.0, "rope_theta": 30000.0}
            """)
        #expect(both.ropeScaling?["factor"]?.asFloat() == 2)
        #expect(both.ropeTheta == 20_000)
    }

    @Test func dynamicScalingInRopeParametersKeepsTheDefaultEmbedding() throws {
        let rope = """
            "rope_parameters": {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 500000.0}
            """
        let llama = try configuration(LlamaConfiguration.self, rope)
        #expect(llama.ropeTheta == 500_000)
        #expect(llama.ropeScaling == nil)
        #expect(try configuration(Qwen2Configuration.self, rope).ropeScaling == nil)
    }

    @Test func aPhiEntryWithUnusedValuesStillLoads() throws {
        let phi = try configuration(
            Phi3Configuration.self,
            """
            "rope_scaling": {"type": "longrope", "short_factor": [1.0], "long_factor": [1.1],
                "long_mscale": null, "note": {"unused": true}}
            """)
        #expect(phi.ropeScaling?.type == "longrope")
        #expect(phi.ropeScaling?.longFactor == [1.1])
        #expect(phi.ropeScaling?.longMScale == nil)
    }

    @Test func anEmptyRopeScalingLeavesTheParametersInCharge() throws {
        let qwen = try configuration(
            Qwen2Configuration.self,
            """
            "rope_scaling": {},
            "rope_parameters": {"rope_type": "linear", "factor": 4.0, "rope_theta": 30000.0}
            """)
        #expect(qwen.ropeScaling?["factor"]?.asFloat() == 4)
        #expect(qwen.ropeTheta == 30_000)
    }

    @Test func anEmptyRopeScalingAddsNoScaling() throws {
        let alone = try configuration(LlamaConfiguration.self, #""rope_scaling": {}"#)
        #expect(alone.ropeScaling == nil)

        let rope = #""rope_scaling": {}, "# + defaultParameters
        let llama = try configuration(LlamaConfiguration.self, rope)
        #expect(llama.ropeScaling == nil)
        #expect(llama.ropeTheta == 500_000)
        #expect(try configuration(Qwen2Configuration.self, rope).ropeScaling == nil)
    }

    @Test func theFullAttentionEntryIsReadWhenParametersDifferByLayerType() throws {
        let qwen = try configuration(
            Qwen3Configuration.self,
            """
            "rope_parameters": {
                "full_attention": {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000.0},
                "sliding_attention": null}
            """)
        #expect(qwen.ropeTheta == 500_000)
        #expect(qwen.ropeScaling?["factor"]?.asFloat() == 2)
    }
}
