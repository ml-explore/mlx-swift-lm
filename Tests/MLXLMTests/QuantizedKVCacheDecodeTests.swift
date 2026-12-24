import Foundation
import MLX
import MLXLLM
import Testing

@testable import MLXLMCommon

/// Models that read the cache themselves have to take a `QuantizedKVCache`: the generation
/// loop swaps one in after the prompt, and `QuantizedKVCache.update` traps.
@Suite(.serialized)
struct QuantizedKVCacheDecodeTests {
    /// Prefills a prompt, decodes one token on the full-precision cache, then does the same
    /// on a cache quantized to 8 bits after the prompt and compares the two logits.
    private func expectDecodeThroughQuantizedCache(
        _ model: any LLMModel, vocabularySize: Int,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        eval(model)
        let prompt = MLXArray((0 ..< 24).map { $0 % vocabularySize }).reshaped(1, 24)
        let next = MLXArray([5]).reshaped(1, 1)

        let reference: [KVCache] = try model.newCache(parameters: nil)
        eval(model(prompt, cache: reference))
        let expected = model(next, cache: reference)
        eval(expected)

        var cache: [KVCache] = try model.newCache(parameters: nil)
        eval(model(prompt, cache: cache))
        maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 64, quantizedKVStart: 0)
        #expect(
            KVCacheTree.leaves(in: cache).contains { $0.cache is QuantizedKVCache },
            "the cache was not quantized", sourceLocation: sourceLocation)

        let logits = model(next, cache: cache)
        eval(logits)
        #expect(logits.shape == expected.shape, sourceLocation: sourceLocation)

        let difference = MLX.abs(logits - expected).max().item(Float.self)
        let scale = MLX.abs(expected).max().item(Float.self)
        #expect(
            difference < 0.05 * scale, "difference \(difference) of \(scale)",
            sourceLocation: sourceLocation)
    }

    @Test("Gemma2 decodes through a quantized KV cache")
    func gemma2() throws {
        let json = """
            {"hidden_size": 128, "num_hidden_layers": 2, "intermediate_size": 256,
             "num_attention_heads": 2, "head_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 64,
             "num_key_value_heads": 1, "attn_logit_softcapping": 50.0,
             "final_logit_softcapping": 30.0, "query_pre_attn_scalar": 64.0}
            """
        let model = Gemma2Model(
            try JSONDecoder().decode(Gemma2Configuration.self, from: Data(json.utf8)))
        try expectDecodeThroughQuantizedCache(model, vocabularySize: 64)
    }

    @Test("Apertus decodes through a quantized KV cache")
    func apertus() throws {
        let json = """
            {"hidden_size": 128, "num_hidden_layers": 2, "intermediate_size": 256,
             "num_attention_heads": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-5,
             "vocab_size": 64, "max_position_embeddings": 128}
            """
        let model = ApertusModel(
            try JSONDecoder().decode(ApertusConfiguration.self, from: Data(json.utf8)))
        try expectDecodeThroughQuantizedCache(model, vocabularySize: 64)
    }

    @Test("BaichuanM1 decodes through a quantized KV cache")
    func baichuanM1() throws {
        let json = """
            {"vocab_size": 64, "hidden_size": 128, "intermediate_size": 256,
             "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
             "rope_theta": 10000.0, "sliding_window": 8, "sliding_window_layers": [],
             "conv_window": 2, "rms_norm_eps": 1e-6, "num_swa_attention_heads": 2,
             "num_swa_key_value_heads": 1, "tie_word_embeddings": true}
            """
        let model = BaichuanM1Model(
            try JSONDecoder().decode(BaichuanM1Configuration.self, from: Data(json.utf8)))
        try expectDecodeThroughQuantizedCache(model, vocabularySize: 64)
    }
}
