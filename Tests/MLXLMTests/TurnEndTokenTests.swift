// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXScriptedLM
import Testing

private struct PseudoWordLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        PseudoWordTokenizer(vocabularySize: 64)
    }
}

@Test func gemmaStopsAtTheEndOfTurnWithoutAGenerationConfig() async throws {
    let directory = FileManager.default.temporaryDirectory
        .appending(component: "turn-end-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }

    let config = """
        {"model_type": "gemma3_text", "hidden_size": 16, "num_hidden_layers": 1,
         "intermediate_size": 32, "num_attention_heads": 2, "head_dim": 8,
         "vocab_size": 64, "num_key_value_heads": 1, "sliding_window_pattern": 1,
         "eos_token_id": 1}
        """
    try Data(config.utf8).write(to: directory.appending(component: "config.json"))
    let decoded = try JSONDecoder().decode(
        Gemma3TextConfiguration.self, from: Data(config.utf8))
    let weights = Dictionary(
        uniqueKeysWithValues: Gemma3TextModel(decoded).parameters().flattened())
    try save(arrays: weights, url: directory.appending(component: "model.safetensors"))

    let context = try await LLMModelFactory.shared.load(
        from: directory, using: PseudoWordLoader())
    #expect(context.configuration.extraEOSTokens.contains("<end_of_turn>"))
}
