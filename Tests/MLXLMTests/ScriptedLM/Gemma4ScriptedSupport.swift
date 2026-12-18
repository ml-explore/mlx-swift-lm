// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import Testing

@testable import MLXVLM

/// Soft tokens per image and per video frame in the tiny Gemma 4 setup.
let gemma4ImageSoftTokens = 9
let gemma4VideoSoftTokensPerFrame = 8

private func gemma4TokenId(_ token: String, _ tokenizer: ScriptedTokenizer) throws -> Int {
    try #require(tokenizer.convertTokenToId(token), "\(token) is not in the vocabulary")
}

/// A tiny random-weight Gemma 4 whose media token ids come from `tokenizer`.
///
/// Patch 48 with no pooling. Video frames are always 432x432 (`videoFixedSize`), a 9x9
/// patch grid, so the position table holds 16 positions per side.
func tinyGemma4(tokenizer: ScriptedTokenizer) throws -> Gemma4 {
    let vocabularySize = tokenizer.vocabulary.size
    let json = """
        {
          "model_type": "gemma4",
          "image_token_id": \(try gemma4TokenId("<|image|>", tokenizer)),
          "video_token_id": \(try gemma4TokenId("<|video|>", tokenizer)),
          "boi_token_id": \(try gemma4TokenId("<|image>", tokenizer)),
          "eoi_token_id": \(try gemma4TokenId("<image|>", tokenizer)),
          "vision_soft_tokens_per_video_frame": \(gemma4VideoSoftTokensPerFrame),
          "text_config": {
            "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "global_head_dim": 32, "vocab_size": \(vocabularySize),
            "vocab_size_per_layer_input": \(vocabularySize),
            "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 8,
            "sliding_window": 512, "sliding_window_pattern": 2, "max_position_embeddings": 2048
          },
          "vision_config": {
            "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
            "num_attention_heads": 2, "head_dim": 8, "patch_size": 48,
            "default_output_length": \(gemma4ImageSoftTokens), "pooling_kernel_size": 1,
            "position_embedding_size": 16
          }
        }
        """
    let model = Gemma4(try JSONDecoder().decode(Gemma4Configuration.self, from: Data(json.utf8)))
    eval(model)
    return model
}

/// A `Gemma4Processor` matching ``tinyGemma4(tokenizer:)``: an image fits a budget of 9
/// soft tokens, so a 64x64 image becomes 144x144 pixels and 9 tokens.
func tinyGemma4Processor(tokenizer: ScriptedTokenizer) throws -> Gemma4Processor {
    let json = """
        {
          "processor_class": "Gemma4Processor",
          "do_normalize": true,
          "image_seq_length": \(gemma4ImageSoftTokens),
          "max_soft_tokens": \(gemma4ImageSoftTokens),
          "patch_size": 48, "pooling_kernel_size": 1,
          "image_token_id": \(try gemma4TokenId("<|image|>", tokenizer)),
          "video_token_id": \(try gemma4TokenId("<|video|>", tokenizer)),
          "boi_token_id": \(try gemma4TokenId("<|image>", tokenizer)),
          "eoi_token_id": \(try gemma4TokenId("<image|>", tokenizer)),
          "video_soft_tokens_per_frame": \(gemma4VideoSoftTokensPerFrame),
          "video_max_frames": 8
        }
        """
    return Gemma4Processor(
        try JSONDecoder().decode(Gemma4ProcessorConfiguration.self, from: Data(json.utf8)),
        tokenizer: tokenizer)
}

/// A scenario with the real Gemma 4 processor and the tiny model.
func gemma4Scenario(
    _ transcript: Transcript, template: MinimalChatTemplate = MinimalChatTemplate(media: .gemma4)
) async throws -> ScriptedScenario<Gemma4> {
    try await ScriptedScenario(
        transcript: transcript, template: template,
        messageGenerator: Gemma4MessageGenerator(),
        processor: { try tinyGemma4Processor(tokenizer: $0) },
        innerModel: { try tinyGemma4(tokenizer: $0) })
}
