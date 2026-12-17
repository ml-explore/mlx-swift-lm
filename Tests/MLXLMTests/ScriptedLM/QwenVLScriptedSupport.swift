// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import Testing

@testable import MLXVLM

/// A tiny random-weight Qwen2.5-VL whose media token ids come from `tokenizer`.
///
/// Patch 16 and merge 2: a 64x64 image is a 4x4 patch grid and 4 image tokens.
func tinyQwen25VL(tokenizer: ScriptedTokenizer) throws -> Qwen25VL {
    func id(_ token: String) throws -> Int {
        try #require(tokenizer.convertTokenToId(token), "\(token) is not in the vocabulary")
    }
    let json = """
        {
            "model_type": "qwen2_5_vl",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": \(tokenizer.vocabulary.size),
            "max_position_embeddings": 4096,
            "rope_theta": 1000000.0,
            "rope_traditional": false,
            "tie_word_embeddings": false,
            "sliding_window": 32768,
            "use_sliding_window": false,
            "max_window_layers": 2,
            "image_token_id": \(try id("<|image_pad|>")),
            "video_token_id": \(try id("<|video_pad|>")),
            "vision_start_token_id": \(try id("<|vision_start|>")),
            "vision_end_token_id": \(try id("<|vision_end|>")),
            "vision_token_id": \(try id("<|vision_start|>")),
            "rope_scaling": { "type": "mrope", "mrope_section": [2, 3, 3] },
            "vision_config": {
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 64,
                "num_heads": 2,
                "patch_size": 16,
                "spatial_patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "window_size": 64,
                "fullatt_block_indexes": [1],
                "tokens_per_second": 2,
                "in_chans": 3
            }
        }
        """
    let model = Qwen25VL(
        try JSONDecoder().decode(Qwen25VLConfiguration.self, from: Data(json.utf8)))
    eval(model)
    return model
}

/// A `Qwen25VLProcessor` matching ``tinyQwen25VL(tokenizer:)``. Images up to 256x256 keep
/// their size; larger ones are scaled down to that budget.
func tinyQwen25VLProcessor(tokenizer: ScriptedTokenizer) throws -> Qwen25VLProcessor {
    let json = """
        {
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "min_pixels": 1024, "max_pixels": 65536,
            "merge_size": 2, "patch_size": 16, "temporal_patch_size": 2,
            "image_processor_type": "Qwen2VLImageProcessor"
        }
        """
    return Qwen25VLProcessor(
        try JSONDecoder().decode(Qwen25VLProcessorConfiguration.self, from: Data(json.utf8)),
        tokenizer: tokenizer)
}

/// A scenario with the real Qwen2.5-VL processor and the tiny model.
func qwen25VLScenario(
    _ transcript: Transcript, template: MinimalChatTemplate = MinimalChatTemplate(media: .qwenVL)
) async throws -> ScriptedScenario<Qwen25VL> {
    try await ScriptedScenario(
        transcript: transcript, template: template,
        messageGenerator: Qwen2VLMessageGenerator(),
        processor: { try tinyQwen25VLProcessor(tokenizer: $0) },
        innerModel: { try tinyQwen25VL(tokenizer: $0) })
}
