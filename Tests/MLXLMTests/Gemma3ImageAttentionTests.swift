// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// The soft tokens of one image attend to each other in both directions, as in transformers
/// (`create_causal_mask_mapping` of Gemma 3). Text and other images stay causal.
struct Gemma3ImageAttentionTests {

    private static let image = Gemma3.imageTokenId
    /// Two images of four soft tokens, at 3 ..< 7 and 9 ..< 13.
    private static let tokens =
        [2, 5, 9] + Array(repeating: image, count: 4) + [11, 7]
        + Array(repeating: image, count: 4) + [8, 13, 21]

    /// A tiny model in which each soft token depends on its own quarter of the image.
    private static func model() throws -> Gemma3 {
        let json = """
            {
                "model_type": "gemma3", "mm_tokens_per_image": 4,
                "text_config": {
                    "model_type": "gemma3_text", "hidden_size": 32, "num_hidden_layers": 6,
                    "intermediate_size": 64, "sliding_window": 8, "num_attention_heads": 2,
                    "num_key_value_heads": 1, "head_dim": 16, "query_pre_attn_scalar": 16
                },
                "vision_config": {
                    "model_type": "siglip_vision_model", "num_hidden_layers": 1,
                    "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
                    "patch_size": 4, "image_size": 16
                }
            }
            """
        let model = Gemma3(
            try JSONDecoder().decode(Gemma3Configuration.self, from: Data(json.utf8)))
        // Without attention in the vision tower the patches do not mix.
        let blocked = model.parameters().flattened()
            .filter { $0.0.contains("vision_tower") && $0.0.contains("self_attn.out_proj") }
            .map { ($0.0, MLXArray.zeros(like: $0.1)) }
        #expect(blocked.count == 2)
        model.update(parameters: ModuleParameters.unflattened(blocked))
        eval(model)
        return model
    }

    /// The logits of the whole prompt from one forward.
    private static func logits(_ model: Gemma3, _ pixels: MLXArray) throws -> MLXArray {
        try output(model, pixels, .init(chunking: .unchunked))
    }

    private static func output(_ model: Gemma3, _ pixels: MLXArray, _ prefill: PrefillParameters)
        throws -> MLXArray
    {
        let input = LMInput(
            text: .init(tokens: MLXArray(tokens)[.newAxis]), image: .init(pixels: pixels))
        let result = try model.prepare(
            input, cache: try model.newCache(parameters: nil), state: nil, prefill: prefill)
        guard case .logits(let output) = result else {
            throw VLMError.processing("Expected logits from the prefill")
        }
        return output.logits[0].asType(.float32)
    }

    @Test func `an image token attends to the later tokens of its image only`() throws {
        try withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = try Self.model()
            let pixels = MLXRandom.normal([2, 3, 16, 16])
            // The last quarter of the second image, which only its last soft token reads.
            let changed = pixels + 0
            changed[1, 0..., 8..., 8...] = MLXRandom.normal([3, 8, 8])

            let difference = try abs(Self.logits(model, pixels) - Self.logits(model, changed))
                .max(axis: -1).asArray(Float.self)

            #expect(difference[..<9].allSatisfy { $0 < 1e-5 })
            #expect(difference[9...].allSatisfy { $0 > 1e-3 })
        }
    }

    /// Chunks of 2 are shorter than an image, and 5 ends inside one.
    @Test(arguments: [2, 5, 8])
    func `chunks give the logits of one forward`(stepSize: Int) throws {
        try withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = try Self.model()
            let pixels = MLXRandom.normal([2, 3, 16, 16])
            let whole = try Self.logits(model, pixels)
            let chunked = try Self.output(model, pixels, .init(stepSize: stepSize))
            #expect(abs(whole[-1] - chunked[-1]).max().item(Float.self) < 1e-3)
        }
    }
}
