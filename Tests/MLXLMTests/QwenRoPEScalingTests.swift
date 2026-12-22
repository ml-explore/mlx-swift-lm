// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Qwen2 and Qwen3 MoE read rope_scaling under either key")
struct QwenRoPEScalingTests {
    private static let headDim = 8

    private func qwen2Rope(_ ropeScaling: String) throws -> any RoPELayer {
        let json = """
            {
                "hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16,
                "num_attention_heads": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-6,
                "vocab_size": 32, "rope_theta": 10000\(ropeScaling)
            }
            """
        let args = try JSONDecoder().decode(Qwen2Configuration.self, from: Data(json.utf8))
        return Qwen2Attention(args).rope
    }

    private func qwen3MoERope(_ ropeScaling: String) throws -> any RoPELayer {
        let json = """
            {
                "model_type": "qwen3_moe", "hidden_size": 8, "num_hidden_layers": 1,
                "intermediate_size": 16, "num_attention_heads": 1, "num_key_value_heads": 1,
                "head_dim": 8, "num_experts": 2, "num_experts_per_tok": 1,
                "decoder_sparse_step": 1, "mlp_only_layers": [], "moe_intermediate_size": 8,
                "rms_norm_eps": 1e-6, "vocab_size": 32, "rope_theta": 10000\(ropeScaling)
            }
            """
        let args = try JSONDecoder().decode(Qwen3MoEConfiguration.self, from: Data(json.utf8))
        return Qwen3MoEAttention(args, layerIdx: 0).rope
    }

    /// The output of `rope` for a fixed input at position 128.
    private func rotated(_ rope: any RoPELayer) -> MLXArray {
        let x = MLXArray((0 ..< 16).map { Float($0) / 16 + 0.1 }, [1, 1, 2, Self.headDim])
        return rope(x, offset: 128)
    }

    private func expectSame(
        _ a: MLXArray, _ b: MLXArray, sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(allClose(a, b, atol: 1e-5).item(Bool.self), sourceLocation: sourceLocation)
    }

    private func expectDifferent(
        _ a: MLXArray, _ b: MLXArray, sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(!allClose(a, b, atol: 1e-3).item(Bool.self), sourceLocation: sourceLocation)
    }

    @Test("Linear scaling applies under type and rope_type")
    func linearScalingAppliesUnderEitherKey() throws {
        let scaled = RoPE(dimensions: Self.headDim, traditional: false, base: 10000, scale: 0.25)
        let expected = rotated(scaled)

        for make in [qwen2Rope, qwen3MoERope] {
            let none = rotated(try make(""))
            expectDifferent(none, expected)
            let underType = rotated(
                try make(#", "rope_scaling": {"type": "linear", "factor": 4}"#))
            expectSame(underType, expected)
            let underRopeType = rotated(
                try make(#", "rope_scaling": {"rope_type": "linear", "factor": 4}"#))
            expectSame(underRopeType, expected)
        }
    }

    @Test("Scaling that is not linear is no longer ignored")
    func yarnScalingApplies() throws {
        let yarn =
            #", "rope_scaling": {"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 32768}"#
        for make in [qwen2Rope, qwen3MoERope] {
            expectDifferent(rotated(try make(yarn)), rotated(try make("")))
        }
    }

    /// Outputs of mlx-lm's `initialize_rope` (mlx 0.33.0) for the input in `matchesMlxLm` at the
    /// given position: head dimension 8, base 10000, `max_position_embeddings` 32768. Angles at
    /// position 40000 are only good to about 3e-4 in float32.
    private static let reference: [(String, Int, [Float])] = [
        (
            "", 5,
            [
                0.9549744, -0.1435125, 0.6336336, 0.8930672, 0.2824937, 1.016966, 0.8292704,
                0.5285161, -0.09571058, 0.4073738, -0.475356, -0.7966371, -0.9752311, -0.9271613,
                -0.9228124, -0.6740316, -0.8582656, -0.6367352, 0.2999578, 0.6737412, 0.4441413,
                0.7665366, 0.9827614, 0.7971628,
            ]
        ),
        (
            #", "rope_scaling": {"rope_type": "linear", "factor": 4}"#, 128,
            [
                -0.5491553, -0.3048849, 0.3894851, 0.8784736, 0.830787, -0.9807452, 0.9682367,
                0.5524334, 0.8347026, 0.103729, -0.2196064, -0.7786714, -0.5133302, 1.007384,
                -1.014554, -0.6947088, -0.9605049, 0.1010394, 0.04236106, 0.6531967, 0.1063564,
                -0.9913633, 1.026645, 0.8140821,
            ]
        ),
        (
            #", "rope_scaling": {"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 32768}"#,
            128,
            [
                -0.817613, 0.1471649, -0.6487839, 0.9689226, -0.7857018, 1.160124, 0.9955789,
                0.6762862, -0.4139193, 0.1695966, 0.8094043, -0.8473305, 1.036144, -1.140561,
                -0.8613236, -0.8329638, 1.100343, -0.4696863, -0.9404901, 0.6976951, 0.0003822436,
                1.032865, 0.6959108, 0.9620801,
            ]
        ),
        (
            #", "rope_scaling": {"rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 32768}"#,
            40000,
            [
                -1.073318, 0.4473033, 0.3684742, 1.08987, 0.3657946, -1.080493, -1.129745,
                0.4564614, 0.7305865, -0.712793, -0.5583889, -1.004101, 0.8433076, 0.9064045,
                1.041737, -0.6352786, 0.5053656, 0.919904, 0.7278906, 0.8851004, -0.9774258,
                -0.6642224, -0.9159634, 0.7930787,
            ]
        ),
        (
            #", "rope_scaling": {"rope_type": "yarn", "factor": 2, "original_max_position_embeddings": 4096}"#,
            3000,
            [
                -0.2334176, 1.019098, -0.2147103, -0.4912135, -1.039014, -0.4093306, -1.095128,
                0.9950233, -0.8610006, -1.07658, 0.02143796, 0.6537248, 0.5971972, 0.1168748,
                1.109794, -0.904315, 0.861717, 1.050022, 0.1724612, -0.7946326, 0.5703292,
                0.1813728, -1.085121, 0.7837161,
            ]
        ),
    ]

    @Test("The rotation matches mlx-lm")
    func matchesMlxLm() throws {
        let x = sin(
            0.37 * MLXArray((0 ..< 24).map { Float($0) }, [1, 1, 3, Self.headDim]))
        for (scaling, offset, values) in Self.reference {
            let expected = MLXArray(values, [1, 1, 3, Self.headDim])
            for make in [qwen2Rope, qwen3MoERope] {
                let rope = try make(scaling)
                let actual = rope(x, offset: offset)
                let close = allClose(actual, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self)
                #expect(close, "scaling \(scaling) at position \(offset)")
            }
        }
    }

    @Test("An unsupported rope type is rejected when the model is created")
    func unsupportedTypeIsRejected() async {
        let rope = #""rope_scaling": {"rope_type": "not_supported", "factor": 2.0}"#
        let configurations = [
            (
                "qwen2",
                #"{"hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16, "num_attention_heads": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "vocab_size": 32, \#(rope)}"#
            ),
            (
                "qwen3_moe",
                #"{"hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 8, "num_experts": 2, "num_experts_per_tok": 1, "decoder_sparse_step": 1, "mlp_only_layers": [], "moe_intermediate_size": 8, "rms_norm_eps": 1e-6, "vocab_size": 32, \#(rope)}"#
            ),
        ]
        for (modelType, json) in configurations {
            do {
                _ = try await LLMTypeRegistry.shared.createModel(
                    configuration: Data(json.utf8), modelType: modelType)
                Issue.record("\(modelType) accepted an unsupported rope type")
            } catch ModelFactoryError.invalidConfiguration {
            } catch {
                Issue.record("\(modelType): unexpected error \(error)")
            }
        }
    }
}
