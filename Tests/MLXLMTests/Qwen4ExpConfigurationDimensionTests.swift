// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// Sizes a Qwen4Exp model cannot be built with are refused as configuration errors. Each of them
/// used to stop the process on a division by zero, a negative shape or an impossible reshape.
@Suite struct Qwen4ExpConfigurationDimensionTests {

    private func configuration(_ key: String, _ value: Int) throws -> Qwen4ExpConfiguration {
        var root = try #require(
            JSONSerialization.jsonObject(with: Data(Qwen4ExpReferenceValues.configuration.utf8))
                as? [String: Any])
        var text = try #require(root["text_config"] as? [String: Any])
        text[key] = value
        root["text_config"] = text
        return try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: JSONSerialization.data(withJSONObject: root))
    }

    @Test(arguments: [
        "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size",
        "num_experts", "linear_num_key_heads", "linear_num_value_heads",
        "linear_conv_kernel_dim", "hc_count", "indexer_head_dim", "ple_conv_kernel_size",
    ])
    func sizesMustBePositive(key: String) throws {
        for value in [0, -1] {
            #expect(throws: ModelFactoryError.self, "\(key) = \(value)") {
                try configuration(key, value).validateModelConfiguration()
            }
        }
    }

    @Test(arguments: [
        "moe_intermediate_size", "shared_expert_intermediate_size", "linear_key_head_dim",
        "linear_value_head_dim", "hc_lowrank", "indexer_n_heads",
    ])
    func sizesMustNotBeNegative(key: String) throws {
        #expect(throws: ModelFactoryError.self, "\(key) = -1") {
            try configuration(key, -1).validateModelConfiguration()
        }
        try configuration(key, 0).validateModelConfiguration()
    }

    @Test(arguments: [
        ("num_key_value_heads", 3), ("num_attention_heads", 3), ("linear_num_value_heads", 3),
        ("linear_num_key_heads", 3), ("num_experts_per_tok", 9), ("num_experts_per_tok", 0),
        ("head_dim", 31), ("head_dim", 6),
    ])
    func sizesMustFitEachOther(key: String, value: Int) throws {
        #expect(throws: ModelFactoryError.self, "\(key) = \(value)") {
            try configuration(key, value).validateModelConfiguration()
        }
    }

    @Test(arguments: [
        ("num_experts_per_tok", 8), ("num_experts_per_tok", 1), ("hc_count", 3),
        ("hidden_size", 48), ("linear_key_head_dim", 15), ("indexer_n_heads", 3),
        ("linear_conv_kernel_dim", 1),
    ])
    func sizesTheModelRunsWithStayValid(key: String, value: Int) throws {
        try configuration(key, value).validateModelConfiguration()
    }

    @Test func theRegistryRefusesABadSizeBeforeBuildingTheModel() async throws {
        var root = try #require(
            JSONSerialization.jsonObject(with: Data(Qwen4ExpReferenceValues.configuration.utf8))
                as? [String: Any])
        var text = try #require(root["text_config"] as? [String: Any])
        text["linear_num_key_heads"] = 0
        root["text_config"] = text
        let data = try JSONSerialization.data(withJSONObject: root)
        await #expect(throws: ModelFactoryError.self) {
            _ = try await LLMTypeRegistry.shared.createModel(
                configuration: data, modelType: "qwen4_exp")
        }
    }
}
