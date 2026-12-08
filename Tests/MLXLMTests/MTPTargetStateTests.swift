// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// A tiny Qwen 3.5 VLM with one linear-attention layer and one full-attention layer, and its
/// MTP drafter. The target positions a warm cache from the anchor it carries in its state.
private func hybridQwen35VLM() throws -> (Qwen35, Qwen35VLMNextNDraftModel) {
    let json = """
        {
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 16, "num_hidden_layers": 2,
            "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "linear_num_value_heads": 2, "linear_num_key_heads": 1,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 2,
            "rms_norm_eps": 1e-6, "vocab_size": 16, "max_position_embeddings": 64,
            "tie_word_embeddings": true, "full_attention_interval": 2,
            "mtp_num_hidden_layers": 1,
            "rope_parameters": {
              "type": "default", "rope_theta": 100000.0, "partial_rotary_factor": 0.25
            }
          },
          "vision_config": {
            "model_type": "qwen3_5_vit", "depth": 1, "hidden_size": 16,
            "intermediate_size": 32, "out_hidden_size": 16, "num_heads": 2, "patch_size": 2,
            "spatial_merge_size": 1, "temporal_patch_size": 1, "num_position_embeddings": 16
          }
        }
        """
    let configuration = try JSONDecoder().decode(
        Qwen35Configuration.self, from: Data(json.utf8))
    return (Qwen35(configuration), Qwen35VLMNextNDraftModel(configuration))
}

private let ropeDeltasKey = LMOutput.Key<MLXArray>("qwen35.ropeDeltas")

@Suite("MTP keeps the target's own state")
struct MTPTargetStateTests {

    @Test("Decoding without speculation keeps the target's position anchor")
    func passthroughKeepsAnchor() throws {
        let (target, drafter) = try hybridQwen35VLM()
        // After a prompt of 6, a window of 8 cannot take a round of 2 in place, and the
        // recurrent layer cannot stage one, so the stream goes on one token at a time.
        let parameters = GenerateParameters(maxTokens: 4, maxKVSize: 8, temperature: 0)
        let prompt = LMInput(tokens: MLXArray((1 ... 6).map { Int32($0) }))
        let cache = try target.newCache(parameters: parameters)
        try #require(cache.contains { $0 is MambaCache })
        try #require(cache.contains { $0 is RotatingKVCache })

        var plain = try TokenIterator(input: prompt, model: target, parameters: parameters)
        let expected = Array(AnyIterator { plain.next() })

        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: target, drafter: drafter, mainCache: cache,
            parameters: parameters, blockSize: 2)
        let output = Array(AnyIterator { iterator.next() })

        #expect(iterator.passthroughReason != nil)
        #expect(output == expected)
        #expect(iterator.state?[ropeDeltasKey] != nil)
    }

    @Test("A warm cache resumes with the state saved beside it")
    func resumesWithSavedState() throws {
        let (target, drafter) = try hybridQwen35VLM()
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0)
        let cache = try target.newCache(parameters: parameters)
        var first = try TokenIterator(
            input: LMInput(tokens: MLXArray([Int32(1), 2, 3])), model: target, cache: cache,
            parameters: parameters)
        while first.next() != nil {}
        let state = try #require(first.state)
        let suffix = LMInput(tokens: MLXArray([Int32(4), 5]))

        var plain = try TokenIterator(
            input: suffix, model: target, cache: cache.map { $0.copy() }, state: state,
            parameters: parameters)
        let expected = Array(AnyIterator { plain.next() })

        var iterator = try MTPSpeculativeTokenIterator(
            input: suffix, mainModel: target, drafter: drafter,
            mainCache: cache.map { $0.copy() }, mainState: state, parameters: parameters,
            blockSize: 2)
        let output = Array(AnyIterator { iterator.next() })

        #expect(output == expected)
        #expect(iterator.state?[ropeDeltasKey] != nil)
    }
}
