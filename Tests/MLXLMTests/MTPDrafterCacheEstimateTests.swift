// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

@Suite struct MTPDrafterCacheEstimateTests {

    // MARK: - LFM2 DSpark

    private static let lfm2TargetJSON = """
        {
          "model_type": "lfm2", "vocab_size": 32, "hidden_size": 8,
          "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
          "max_position_embeddings": 128, "norm_eps": 1e-5, "conv_bias": false,
          "conv_L_cache": 3, "block_dim": 8, "intermediate_size": 24,
          "block_multiple_of": 8, "block_ffn_dim_multiplier": 1.0,
          "block_auto_adjust_ff_dim": false, "layer_types": ["conv", "full_attention"],
          "rope_theta": 1000000.0
        }
        """

    private static let lfm2DraftJSON = """
        {
          "architectures": ["Lfm2DSparkDraftModel"], "model_type": "qwen3",
          "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
          "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 16,
          "hidden_act": "silu", "rms_norm_eps": 1e-6, "vocab_size": 32,
          "rope_theta": 1000000.0, "max_position_embeddings": 128,
          "layer_types": ["full_attention", "full_attention"], "block_size": 3,
          "dflash_config": {
            "mask_token_id": 31, "target_layer_ids": [0, 1], "num_target_layers": 2
          },
          "markov_rank": 4, "rope_is_neox_style": false,
          "enable_confidence_head": true, "markov_head_type": "vanilla"
        }
        """

    @Test func lfm2EstimateMatchesTheCacheTheDrafterActuallyFills() throws {
        let target = LFM2Model(
            try JSONDecoder().decode(LFM2Configuration.self, from: Data(Self.lfm2TargetJSON.utf8)))
        let drafter = LFM2DSparkDraftModel(
            try JSONDecoder().decode(
                LFM2DSparkConfiguration.self, from: Data(Self.lfm2DraftJSON.utf8)))
        let estimate = try #require(drafter.cacheEstimate(parameters: nil))

        let prompt = MLXArray((0 ..< 100).map { Int32($0 % 32) }).reshaped(1, 100)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        emitState[mtpTargetLayerIdsKey] = [0, 1]
        let prefill = target(LMInput.Text(tokens: prompt), cache: nil, state: emitState)
        let hidden = try #require(prefill.state?[mtpLastHiddenStatesKey])
        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target, promptTokens: prompt, targetHidden: hidden,
            firstBonus: MLXArray([Int32(5)]), positionDeltas: nil, state: &state,
            sampler: GenerateParameters(temperature: 0).sampler())
        eval(state.cache.flatMap { $0.innerState() })

        // Two layers, one KV head of dim 4, keys and values in float32: 32 bytes per token per layer.
        let allocatedTokens = state.cache.first?.innerState().first?.dim(2) ?? 0
        let allocatedBytes = state.cache.reduce(0) {
            $0 + $1.innerState().reduce(0) { $0 + $1.nbytes }
        }
        #expect(allocatedBytes / allocatedTokens == estimate.bytesPerToken)
        #expect(estimate.bytesPerToken == 64)
        // The proposal block of three tokens stays reserved on every layer.
        #expect(estimate.layers.count == 2)
        #expect(estimate.layers.allSatisfy { $0.fixedBytes == 3 * 32 })
        #expect(estimate.bytes(tokens: 100) == 100 * 64 + 2 * 3 * 32)
    }

    // MARK: - Qwen MTP

    private static func qwenTextJSON(mtpLayers: Int) -> String {
        """
        {
          "model_type": "qwen3_5_text", "hidden_size": 16, "num_hidden_layers": 1,
          "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
          "head_dim": 8, "linear_num_value_heads": 2, "linear_num_key_heads": 1,
          "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 2,
          "rms_norm_eps": 1e-6, "vocab_size": 16, "rope_theta": 100000.0,
          "partial_rotary_factor": 0.25, "max_position_embeddings": 64,
          "tie_word_embeddings": true, "attention_bias": false, "full_attention_interval": 1,
          "mtp_num_hidden_layers": \(mtpLayers), "mtp_use_dedicated_embeddings": false,
          "num_experts": 0, "num_experts_per_tok": 0, "moe_intermediate_size": 16,
          "shared_expert_intermediate_size": 16,
          "rope_parameters": {
            "type": "default", "rope_theta": 100000.0, "partial_rotary_factor": 0.25
          }
        }
        """
    }

    @Test func qwenMTPEstimateReservesOneProposalPerLayer() throws {
        let configuration = try JSONDecoder().decode(
            MLXLLM.Qwen35TextConfiguration.self, from: Data(Self.qwenTextJSON(mtpLayers: 2).utf8))
        let estimate = try #require(
            Qwen35MTPDraftModel(configuration).cacheEstimate(parameters: nil))

        // One KV head of dim 8, keys and values in float32: 64 bytes per token per layer.
        #expect(estimate.layers.count == 2)
        #expect(estimate.bytesPerToken == 2 * 64)
        #expect(estimate.layers.allSatisfy { $0.fixedBytes == 64 })
    }

    @Test func qwenVLMNextNEstimateReservesOneProposalPerLayer() throws {
        let configuration = try JSONDecoder().decode(
            MLXVLM.Qwen35Configuration.TextConfiguration.self,
            from: Data(Self.qwenTextJSON(mtpLayers: 1).utf8))
        let estimate = try #require(
            Qwen35VLMNextNDraftModel(configuration).cacheEstimate(parameters: nil))

        #expect(estimate.layers.count == 1)
        #expect(estimate.bytesPerToken == 64)
        #expect(estimate.layers.allSatisfy { $0.fixedBytes == 64 })
    }

    // MARK: - Inkling 2 DSpark

    private static let inklingDraftJSON = """
        {
          "mtp_config": {
            "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 16,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "local_layer_ids": [0],
            "sliding_window_size": 8, "block_size": 3, "markov_rank": 4,
            "markov_head_type": "rnn_hidden", "target_layer_ids": [0, 1, 2]
          },
          "text_config": { "vocab_size": 32, "final_logit_softcapping": 30.0 }
        }
        """

    @Test func inklingEstimateReservesTheDraftBlock() throws {
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.inklingDraftJSON.utf8))
        let estimate = try #require(
            Inkling2DSparkDraftModel(configuration).cacheEstimate(parameters: nil))

        #expect(estimate.layers.count == 2)
        #expect(estimate.bytesPerToken == 2 * 32)
        #expect(estimate.layers.allSatisfy { $0.fixedBytes == 3 * 32 })
    }

    // MARK: - Container

    @Test func containerTellsStatelessFromUnknownFromKnown() async throws {
        let configuration = ModelConfiguration(id: "test-drafter")

        let stateless = MTPDrafterContainer(
            context: .init(configuration: configuration, model: StatelessDrafter()))
        let statelessEstimate = try #require(await stateless.cacheEstimate())
        #expect(statelessEstimate.layers.isEmpty)
        #expect(statelessEstimate.bytes(tokens: 32_768) == 0)

        let unknown = MTPDrafterContainer(
            context: .init(configuration: configuration, model: UnknownDrafter()))
        #expect(await unknown.cacheEstimate() == nil)

        let known = MTPDrafterContainer(
            context: .init(configuration: configuration, model: KnownDrafter()))
        let knownEstimate = try #require(await known.cacheEstimate())
        #expect(knownEstimate.bytesPerToken == 8)
    }

    // MARK: - Transient reserve

    @Test func transientTokensReserveBytesWithoutChangingTheRate() {
        let cache = KVCacheSimple()
        let probe = MLXArray.zeros([1, 1, 7, 4], dtype: .float32)
        _ = cache.update(keys: probe, values: probe)

        let estimate = GenerationEstimator.Cache(probed: [cache], transientTokens: 3)
        #expect(estimate.bytesPerToken == 32)
        #expect(estimate.bytes(tokens: 10) == 10 * 32 + 3 * 32)
        #expect(estimate.maxTokens(fittingIn: 13 * 32) == 10)

        let plain = GenerationEstimator.Cache(probed: [cache])
        #expect(plain.bytes(tokens: 10) == 10 * 32)
    }
}

// MARK: - Fakes

private final class StatelessDrafter: Module, MTPDrafterModel {
    func validateCompatibility(with target: any LanguageModel) throws {}
    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray { lastToken }
}

private final class UnknownDrafter: Module, StatefulMTPDrafterModel {
    func validateCompatibility(with target: any LanguageModel) throws {}
    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { .init(cache: []) }
    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray { lastToken }
    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray { lastToken }
}

private final class KnownDrafter: Module, StatefulMTPDrafterModel {
    func validateCompatibility(with target: any LanguageModel) throws {}
    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { .init(cache: []) }
    func cacheEstimate(parameters: GenerateParameters?) -> GenerationEstimator.Cache? {
        .init(layers: [
            .init(
                path: [0], kind: .attention(maxSize: nil), strategy: .fullPrecision,
                bytesPerToken: 8, fixedBytes: 0, capacity: nil)
        ])
    }
    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler: any LogitSampler
    ) -> MLXArray { lastToken }
    func draftBlock(
        target: any LanguageModel, lastToken: MLXArray, lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)], positionDeltas: MLXArray?,
        queryOffset: Int, blockSize: Int, state: inout MTPDrafterState, sampler: any LogitSampler
    ) -> MLXArray { lastToken }
}
