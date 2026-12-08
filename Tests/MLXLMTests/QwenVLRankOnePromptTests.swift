// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

/// A prompt may come as `[L]` or `[1, L]`. Both must prefill alike, short or windowed, with or
/// without an image.
@Suite struct QwenVLRankOnePromptTests {
    private static let visionConfig = """
        "vision_config": {
            "model_type": "qwen3_vl", "depth": 2, "hidden_size": 32, "intermediate_size": 64,
            "out_hidden_size": 64, "num_heads": 2, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "num_position_embeddings": 64
        }
        """

    private static let ids = """
        "image_token_id": 500, "video_token_id": 501, "vision_start_token_id": 502,
        "vision_end_token_id": 503, "vocab_size": 512
        """

    private func makeQwen3VL() throws -> Qwen3VL {
        let json = """
            {
                "model_type": "qwen3_vl", \(Self.ids),
                "text_config": {
                    "model_type": "qwen3_vl", "hidden_size": 64, "num_hidden_layers": 2,
                    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "vocab_size": 512, "max_position_embeddings": 4096,
                    "rms_norm_eps": 1e-6, "rope_theta": 100000.0,
                    "rope_scaling": {"type": "default", "mrope_section": [4, 2, 2]}
                },
                \(Self.visionConfig)
            }
            """
        let config = try JSONDecoder().decode(Qwen3VLConfiguration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen3VL(config) }
    }

    private func makeQwen35() throws -> Qwen35 {
        let json = """
            {
                "model_type": "qwen3_5_vl", \(Self.ids),
                "text_config": {
                    "model_type": "qwen3_5", "hidden_size": 64, "num_hidden_layers": 2,
                    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 32, "vocab_size": 512, "full_attention_interval": 2,
                    "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32, "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4, "max_position_embeddings": 4096,
                    "rope_parameters": {
                        "type": "default", "mrope_section": [8, 4, 4], "rope_theta": 100000.0,
                        "partial_rotary_factor": 1.0
                    }
                },
                \(Self.visionConfig)
            }
            """
        let config = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35(config) }
    }

    private struct NoLogits: Error {}

    /// Last-position logits of a cold prefill.
    private func logits(
        _ model: some LanguageModel, _ tokens: MLXArray, image: LMInput.ProcessedImage?,
        stepSize: Int?
    ) throws -> MLXArray {
        let prefill = stepSize.map { PrefillParameters(stepSize: $0) } ?? PrefillParameters()
        let result = try model.prepare(
            LMInput(text: .init(tokens: tokens), image: image),
            cache: model.newCache(parameters: nil), state: nil, prefill: prefill)
        guard case .logits(let output) = result else { throw NoLogits() }
        return output.logits[0..., -1, 0...]
    }

    /// 18 tokens; with an image, its run of 4 merged tokens is in the middle.
    private func prompt(image: Bool) -> [Int32] {
        let text = (0 ..< 14).map { Int32(($0 * 13 + 7) % 480) }
        guard image else { return text + [11, 12, 13, 14] }
        return Array(text[..<6]) + [502, 500, 500, 500, 500] + Array(text[6...])
    }

    private func expectRanksAgree(_ model: some LanguageModel) throws {
        try withRandomState(MLXRandom.RandomState(seed: 7)) {
            // Grid (1, 4, 4) with merge size 2: four merged tokens.
            let image = LMInput.ProcessedImage(
                pixels: MLXRandom.normal([16, 3 * 2 * 16 * 16]), frames: [THW(1, 4, 4)])
            for withImage in [false, true] {
                let ids = MLXArray(prompt(image: withImage))
                // nil keeps the prompt in one window; 8 splits it.
                for stepSize in [nil, 8] as [Int?] {
                    let pixels = withImage ? image : nil
                    let flat = try logits(model, ids, image: pixels, stepSize: stepSize)
                    let batched = try logits(
                        model, ids[.newAxis, 0...], image: pixels, stepSize: stepSize)
                    #expect(
                        abs(flat - batched).max().item(Float.self) <= 1e-5,
                        "image \(withImage), step size \(String(describing: stepSize))")
                }
            }
        }
    }

    @Test func qwen3VL() throws {
        try expectRanksAgree(makeQwen3VL())
    }

    @Test func qwen35() throws {
        try expectRanksAgree(makeQwen35())
    }
}
