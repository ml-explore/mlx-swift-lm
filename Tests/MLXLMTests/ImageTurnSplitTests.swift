// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// A turn that adds an image to a cached conversation prefills only its own tokens and
/// image. Prefilling the first turn and then the split of the whole prompt on one cache
/// must give the logits of one cold prefill: any feature that depends on a dropped image,
/// or any position that ignores the cache, shows up as a difference.
///
/// Tiny random models; no weights are downloaded.
@Suite struct ImageTurnSplitTests {

    /// A model under test, with the payload of one of its images.
    struct Subject: CustomTestStringConvertible, Sendable {
        let name: String
        let make: @Sendable () throws -> any LanguageModel & PreparedInputSplitting
        let imageTokenId: Int
        let tokensPerImage: Int
        /// Plain text ids, away from every special id of the model.
        let text: Range<Int>
        let image: @Sendable () -> LMInput.ProcessedImage

        var testDescription: String { name }
    }

    static let subjects: [Subject] = [
        Subject(
            name: "MuseGlimmer", make: { try MuseGlimmerForwardTests.model() },
            imageTokenId: 7, tokensPerImage: 4, text: 9 ..< 60,
            image: {
                .init(pixels: MLXRandom.normal([16, 2 * 3 * 14 * 14]), frames: [THW(1, 4, 4)])
            }),
        Subject(
            name: "Inkling2",
            make: { try Inkling2ModelTests.makeModel(json: inkling2JSON) },
            imageTokenId: 40, tokensPerImage: 4, text: 1 ..< 40,
            image: { .init(pixels: MLXRandom.normal([16, 2 * 2 * 3]), frames: [THW(1, 4, 4)]) }),
        Subject(
            name: "LFM3VL", make: { LFM3VL(try decode(LFM3VLConfiguration.self, lfm3VLJSON)) },
            imageTokenId: 10, tokensPerImage: 4, text: 12 ..< 31,
            image: { .init(pixels: MLXRandom.normal([16, 24]), frames: [THW(1, 4, 4)]) }),
        Subject(
            name: "LFM2VL", make: { LFM2VL(try decode(LFM2VLConfiguration.self, lfm2VLJSON)) },
            imageTokenId: 396, tokensPerImage: 4, text: 1 ..< 300,
            image: { .init(pixels: MLXRandom.normal([1, 4, 8 * 8 * 3]), frames: [THW(1, 2, 2)]) }),
        Subject(
            name: "Idefics3",
            make: { Idefics3(try decode(Idefics3Configuration.self, idefics3JSON)) },
            imageTokenId: 10, tokensPerImage: 4, text: 11 ..< 100,
            image: { .init(pixels: MLXRandom.normal([1, 16, 16, 3])) }),
        Subject(
            name: "GraniteDocling",
            make: {
                GraniteDocling(try decode(GraniteDoclingConfiguration.self, graniteDoclingJSON))
            },
            imageTokenId: 9, tokensPerImage: 4, text: 10 ..< 50,
            image: { .init(pixels: MLXRandom.normal([1, 16, 16, 3])) }),
        Subject(
            name: "Gemma3", make: { Gemma3(try decode(Gemma3Configuration.self, gemma3JSON)) },
            imageTokenId: Gemma3.imageTokenId, tokensPerImage: 4, text: 1 ..< 1000,
            image: { .init(pixels: MLXRandom.normal([1, 3, 16, 16]), frames: [THW(1, 16, 16)]) }),
    ]

    /// How many times its own rounding a split may drift. Each model rounds differently, so
    /// the bar is the drift of a plain text continuation of the same model; a feature or
    /// position error is tens of times larger.
    private static let roundingMargin: Float = 5

    @Test(arguments: subjects)
    func imageTurnMatchesColdPrefill(_ subject: Subject) throws {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try subject.make()
            let first = subject.image()
            let second = subject.image()
            let firstTurn = text(4, subject, seed: 1) + run(subject) + text(5, subject, seed: 2)
            let tokens =
                firstTurn + text(3, subject, seed: 3) + run(subject) + text(3, subject, seed: 4)
            let full = input(tokens, image: combined([first, second]))

            let cold = try lastLogits(model, full, cache: try model.newCache(parameters: nil))

            let cache = try model.newCache(parameters: nil)
            _ = try lastLogits(model, input(firstTurn, image: first), cache: cache)
            let suffix = try #require(
                model.splitPreparedInput(full, droppingFirst: firstTurn.count))
            #expect(suffix.text.tokens.asArray(Int.self) == Array(tokens[firstTurn.count...]))
            let kept = try #require(suffix.image?.pixels)
            #expect(
                kept.shape == second.pixels.shape && arrayEqual(kept, second.pixels).item(Bool.self)
            )
            let warm = try lastLogits(model, suffix, cache: cache)

            let drift = abs(warm - cold).max().item(Float.self)
            let rounding = try textContinuationDrift(model, subject)
            #expect(
                drift <= Self.roundingMargin * rounding,
                "warm and cold logits differ by \(drift); a text continuation by \(rounding)")
        }
    }

    @Test(arguments: subjects)
    func textTurnMatchesColdPrefill(_ subject: Subject) throws {
        try withRandomState(MLXRandom.RandomState(seed: 4)) {
            let model = try subject.make()
            let image = subject.image()
            let firstTurn = text(4, subject, seed: 1) + run(subject) + text(5, subject, seed: 2)
            let tokens = firstTurn + text(6, subject, seed: 5)
            let full = input(tokens, image: image)

            let cold = try lastLogits(model, full, cache: try model.newCache(parameters: nil))

            let cache = try model.newCache(parameters: nil)
            _ = try lastLogits(model, input(firstTurn, image: image), cache: cache)
            let suffix = try #require(
                model.splitPreparedInput(full, droppingFirst: firstTurn.count))
            #expect(suffix.image == nil)
            let warm = try lastLogits(model, suffix, cache: cache)

            let drift = abs(warm - cold).max().item(Float.self)
            let rounding = try textContinuationDrift(model, subject)
            #expect(
                drift <= Self.roundingMargin * rounding,
                "warm and cold logits differ by \(drift); a text continuation by \(rounding)")
        }
    }

    @Test(arguments: subjects)
    func splitRefusesACutInsideAnImage(_ subject: Subject) throws {
        let model = try subject.make()
        let tokens = text(3, subject, seed: 6) + run(subject) + text(3, subject, seed: 7)
        let full = input(tokens, image: subject.image())

        #expect(
            model.splitPreparedInput(full, droppingFirst: 3 + subject.tokensPerImage / 2) == nil)
        #expect(model.splitPreparedInput(full, droppingFirst: 3) != nil)
    }

    // MARK: - Fixtures

    /// How far a warm continuation of plain text is from a cold prefill: the model's rounding.
    private func textContinuationDrift(_ model: any LanguageModel, _ subject: Subject) throws
        -> Float
    {
        let prefix = text(15, subject, seed: 8)
        let tokens = prefix + text(9, subject, seed: 9)
        func plain(_ tokens: [Int]) -> LMInput {
            let ids = MLXArray(tokens).expandedDimensions(axis: 0)
            return LMInput(text: .init(tokens: ids))
        }
        let cold = try lastLogits(model, plain(tokens), cache: try model.newCache(parameters: nil))
        let cache = try model.newCache(parameters: nil)
        _ = try lastLogits(model, plain(prefix), cache: cache)
        let warm = try lastLogits(model, plain(Array(tokens[prefix.count...])), cache: cache)
        return max(abs(warm - cold).max().item(Float.self), 1e-5)
    }

    private func text(_ count: Int, _ subject: Subject, seed: Int) -> [Int] {
        (0 ..< count).map { subject.text.lowerBound + ($0 * 13 + seed * 7) % subject.text.count }
    }

    private func run(_ subject: Subject) -> [Int] {
        Array(repeating: subject.imageTokenId, count: subject.tokensPerImage)
    }

    private func combined(_ images: [LMInput.ProcessedImage]) -> LMInput.ProcessedImage {
        let frames = images.compactMap(\.frames)
        return .init(
            pixels: concatenated(images.map(\.pixels), axis: 0),
            frames: frames.isEmpty ? nil : frames.flatMap { $0 })
    }

    private func input(_ tokens: [Int], image: LMInput.ProcessedImage) -> LMInput {
        let ids = MLXArray(tokens).expandedDimensions(axis: 0)
        return LMInput(text: .init(tokens: ids), image: image)
    }

    private func lastLogits(_ model: any LanguageModel, _ input: LMInput, cache: [any KVCache])
        throws -> MLXArray
    {
        guard
            case .logits(let output) = try model.prepare(
                input, cache: cache, state: nil, prefill: .init(stepSize: 512))
        else {
            throw VLMError.processing("Expected logits from the prefill")
        }
        return output.logits[0, -1].asType(.float32)
    }
}

private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(type, from: Data(json.utf8))
}

private let inkling2JSON = Inkling2ModelTests.tinyJSON.replacingOccurrences(
    of: "\"model_type\": \"inkling2_loop\",",
    with: """
        "model_type": "inkling2_loop", "image_token_id": 40,
        "vision_config": {
          "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
          "native_patch_size": 2, "adapter_merge_size": 2, "posemb_grid_size": 4,
          "projection_hidden_dim": 16
        },
        """)

private let lfm3VLJSON = """
    {"text_config": {"model_type":"lfm3", "vocab_size":32,
      "hidden_size":16, "num_hidden_layers":2, "num_attention_heads":2,
      "num_key_value_heads":1, "head_dim":8, "intermediate_size":24,
      "layer_types":["conv","full_attention"]},
     "vision_config": {"hidden_size":16, "intermediate_size":24,
      "num_attention_heads":2, "num_key_value_heads":1, "patch_size":2,
      "temporal_patch_size":2, "spatial_merge_size":2, "in_channels":3,
      "conv_kernel_size":3, "norm_eps":0.00001, "num_hidden_layers":2,
      "layer_types":["conv","full_attention"],
      "rope_parameters":{"rope_type":"axial","rope_theta":1000000}},
     "image_token_id":10, "video_token_id":11, "downsample_factor":2,
     "projector_hidden_size":64, "projector_bias":true,
     "projector_layer_norm_eps":0.00001, "projector_hidden_act":"gelu"}
    """

private let lfm2VLJSON = """
    {
        "model_type": "lfm2-vl",
        "downsample_factor": 1,
        "projector_hidden_size": 32,
        "projector_use_layernorm": false,
        "text_config": {
            "model_type": "lfm2", "hidden_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 500
        },
        "vision_config": {
            "model_type": "siglip2_navit", "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 8, "image_size": 32
        }
    }
    """

private let gemma3JSON = """
    {
        "model_type": "gemma3", "mm_tokens_per_image": 4,
        "text_config": {
            "model_type": "gemma3_text", "hidden_size": 32, "num_hidden_layers": 6,
            "intermediate_size": 64, "sliding_window": 8, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 16, "query_pre_attn_scalar": 16
        },
        "vision_config": {
            "model_type": "siglip_vision_model", "num_hidden_layers": 1, "hidden_size": 32,
            "intermediate_size": 64, "num_attention_heads": 2, "patch_size": 4, "image_size": 16
        }
    }
    """

private let idefics3JSON = """
    {
        "model_type": "idefics3", "image_token_index": 10, "image_token_id": 10,
        "vocab_size": 100, "scale_factor": 2,
        "text_config": {
            "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2,
            "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "vocab_size": 100, "rms_norm_eps": 1e-5, "rope_theta": 10000,
            "max_position_embeddings": 512
        },
        "vision_config": {
            "model_type": "siglip_vision_model", "hidden_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 64, "patch_size": 4, "image_size": 16
        }
    }
    """

private let graniteDoclingJSON = """
    {
        "model_type": "granite_docling", "image_token_id": 9,
        "text_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 50,
            "attention_multiplier": 0.125, "embedding_multiplier": 12, "logits_scaling": 4,
            "residual_multiplier": 0.25
        },
        "vision_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "image_size": 16, "patch_size": 4,
            "out_hidden_size": 16, "scale_factor": 2, "deepstack_visual_indexes": [0, 1]
        }
    }
    """
