// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXScriptedLM
import MLXVLM
import Testing

private struct PseudoWordLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        PseudoWordTokenizer(vocabularySize: 64)
    }
}

/// The extra EOS tokens of a model loaded from a folder that has no `generation_config.json`.
private func extraEOSTokens<C: Decodable>(
    of config: String, processor: String? = nil, decodedAs _: C.Type, model: (C) -> Module
) async throws -> Set<String> {
    let directory = FileManager.default.temporaryDirectory
        .appending(component: "turn-end-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }

    try Data(config.utf8).write(to: directory.appending(component: "config.json"))
    let decoded = try JSONDecoder().decode(C.self, from: Data(config.utf8))
    let weights = Dictionary(uniqueKeysWithValues: model(decoded).parameters().flattened())
    try save(arrays: weights, url: directory.appending(component: "model.safetensors"))

    if let processor {
        try Data(processor.utf8).write(
            to: directory.appending(component: "preprocessor_config.json"))
        let context = try await VLMModelFactory.shared.load(
            from: directory, using: PseudoWordLoader())
        return context.configuration.extraEOSTokens
    }
    let context = try await LLMModelFactory.shared.load(
        from: directory, using: PseudoWordLoader())
    return context.configuration.extraEOSTokens
}

@Test func gemmaStopsAtTheEndOfTurnWithoutAGenerationConfig() async throws {
    let config = """
        {"model_type": "gemma3_text", "hidden_size": 16, "num_hidden_layers": 1,
         "intermediate_size": 32, "num_attention_heads": 2, "head_dim": 8,
         "vocab_size": 64, "num_key_value_heads": 1, "sliding_window_pattern": 1,
         "eos_token_id": 1}
        """
    let tokens = try await extraEOSTokens(
        of: config, decodedAs: Gemma3TextConfiguration.self, model: { Gemma3TextModel($0) })
    #expect(tokens.contains("<end_of_turn>"))
}

@Test func gemmaWithImagesStopsAtTheEndOfTurnWithoutAGenerationConfig() async throws {
    let config = """
        {"model_type": "gemma3", "mm_tokens_per_image": 4, "eos_token_id": 1,
         "text_config": {"model_type": "gemma3_text", "hidden_size": 16, "num_hidden_layers": 1,
          "intermediate_size": 32, "sliding_window": 8, "num_attention_heads": 2,
          "num_key_value_heads": 1, "head_dim": 8, "query_pre_attn_scalar": 8, "vocab_size": 64},
         "vision_config": {"model_type": "siglip_vision_model", "num_hidden_layers": 1,
          "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
          "patch_size": 4, "image_size": 16}}
        """
    let processor = """
        {"processor_class": "Gemma3Processor", "image_processor_type": "Gemma3ImageProcessor",
         "do_normalize": true, "do_rescale": true, "do_resize": true,
         "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_seq_length": 4,
         "resample": 2, "rescale_factor": 0.00392156862745098, "size": {"height": 16, "width": 16}}
        """
    let tokens = try await extraEOSTokens(
        of: config, processor: processor, decodedAs: Gemma3Configuration.self,
        model: { Gemma3($0) })
    #expect(tokens.contains("<end_of_turn>"))
}

@Test func phiStopsAtTheEndOfTurnWithoutAGenerationConfig() async throws {
    let config = """
        {"model_type": "phi3", "hidden_size": 16, "num_hidden_layers": 1,
         "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
         "vocab_size": 64, "rms_norm_eps": 1e-05, "max_position_embeddings": 128,
         "original_max_position_embeddings": 128, "eos_token_id": 1}
        """
    let tokens = try await extraEOSTokens(
        of: config, decodedAs: Phi3Configuration.self, model: { Phi3Model($0) })
    #expect(tokens.contains("<|end|>"))
}
