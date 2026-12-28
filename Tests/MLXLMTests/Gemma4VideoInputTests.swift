// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

// MARK: - Video input for the base Gemma 4 (`gemma4`) VLM
//
// Gemma 4 has no separate video encoder: each frame runs through the same vision
// tower as images and is trimmed to the smaller per-frame video budget
// (`vision_soft_tokens_per_video_frame`, 70 for E4B) before scattering onto the
// `<video>` soft-token positions (`video_token_id`, 258884). These tests cover the
// wiring on the non-unified `Gemma4` class and its `Gemma4Processor`.

struct Gemma4VideoInputTests {

    /// `Gemma4Configuration` decodes `video_token_id` when present and leaves it nil
    /// otherwise (older text+vision checkpoints keep working unchanged).
    @Test("Gemma4Configuration decodes video_token_id")
    func decodesVideoTokenId() throws {
        let withVideo = try Self.decodeConfig(videoTokenLine: "\"video_token_id\": 258884,")
        #expect(withVideo.videoTokenId == 258884)
        #expect(withVideo.visionSoftTokensPerVideoFrame == 70)

        let withoutVideo = try Self.decodeConfig(videoTokenLine: "")
        #expect(withoutVideo.videoTokenId == nil)
    }

    /// With the per-frame video budget >= the vision tower's output length there is no
    /// truncation, so the same pixels fed as an image and as a video produce identical
    /// logits — proving video reuses the vision tower and scatters at `video_token_id`.
    @Test("Image and video pixels scatter identically (no truncation)")
    func imageAndVideoAgree() throws {
        let model = Gemma4(try Self.makeTinyConfig(videoSoftTokens: 4))
        eval(model)

        let imageTokenId = 100
        let videoTokenId = 101
        func prompt(_ mm: Int) -> [Int] { [5, 6, mm, mm, mm, mm, 7, 8] }
        // 8x8 with patch_size 4 → a 2x2 patch grid → 4 soft tokens per image
        // under the aspect-preserving tower (which emits patch-count tokens).
        let pixels = (MLXArray(0 ..< 192).reshaped([1, 3, 8, 8]).asType(.float32)) / 192.0

        func lastLogits(mm: Int, asVideo: Bool) throws -> MLXArray {
            let tokens = MLXArray(prompt(mm).map { Int32($0) }).expandedDimensions(axis: 0)
            let text = LMInput.Text(tokens: tokens)
            let input =
                asVideo
                ? LMInput(text: text, video: LMInput.ProcessedVideo(pixels: pixels))
                : LMInput(text: text, image: LMInput.ProcessedImage(pixels: pixels))
            let result = try model.prepare(
                input, cache: try model.newCache(parameters: nil), state: nil,
                prefill: .init(stepSize: 1024))
            guard case .logits(let out) = result else {
                Issue.record("Expected .logits from Gemma4.prepare (multimodal branch)")
                return MLXArray(0)
            }
            let logits = out.logits[0..., -1, 0...]
            eval(logits)
            return logits
        }

        let imageLogits = try lastLogits(mm: imageTokenId, asVideo: false)
        let videoLogits = try lastLogits(mm: videoTokenId, asVideo: true)
        #expect(imageLogits.shape == [1, 200])
        #expect(
            allClose(imageLogits, videoLogits, rtol: 1e-5, atol: 1e-5).item(Bool.self),
            "Video pixels must scatter through the vision tower identically to image pixels.")
    }

    /// A multi-frame video is trimmed to `visionSoftTokensPerVideoFrame` tokens per
    /// frame, so a 2-frame clip with budget 2 scatters exactly 4 tokens.
    @Test("Multi-frame video truncates to the per-frame budget")
    func videoTruncatesPerFrame() throws {
        let softPerFrame = 2
        let numFrames = 2
        let videoTokenId = 101
        let model = Gemma4(try Self.makeTinyConfig(videoSoftTokens: softPerFrame))
        eval(model)

        var tokens: [Int32] = [5, 6]
        tokens += Array(repeating: Int32(videoTokenId), count: numFrames * softPerFrame)
        tokens += [7]
        let text = LMInput.Text(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        // 8x8 frames → 4 tower tokens per frame, truncated to the budget of 2.
        let pixels =
            (MLXArray(0 ..< (numFrames * 3 * 8 * 8)).reshaped([numFrames, 3, 8, 8])
                .asType(.float32)) / 400.0
        let input = LMInput(text: text, video: LMInput.ProcessedVideo(pixels: pixels))

        let result = try model.prepare(
            input, cache: try model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 1024))
        guard case .logits(let out) = result else {
            Issue.record("Expected .logits from Gemma4.prepare")
            return
        }
        eval(out.logits)
        #expect(out.logits.shape == [1, tokens.count, 200])
    }

    /// `Gemma4Processor.processVideos` samples/preprocesses frames into a
    /// `[totalFrames, C, H, W]` tensor, with per-video counts that sum to the frame axis.
    @Test("Processor extracts video frames to [F, C, H, W]")
    func processorExtractsFrames() async throws {
        let processor = Gemma4Processor(
            try Self.makeProcessorConfig(), tokenizer: VideoTestTokenizer())

        let (pixels, frameCounts) = try await processor.processVideos(
            [Self.clip(seconds: 0 ..< 4, width: 64, height: 64)], processing: nil)
        eval(pixels)

        #expect(frameCounts.count == 1)
        #expect(pixels.dim(0) == frameCounts.reduce(0, +))
        #expect(pixels.dim(0) >= 1)
        #expect(Array(pixels.shape.dropFirst()) == [3, 384, 384])
    }

    /// Every soft token of a frame reaches the prompt: 1280x720 becomes 528x288, 11x6
    /// tokens. A square of 9x9 tokens lost its last row to the budget of 70.
    @Test("Frames keep their aspect ratio within the budget")
    func framesFitTheBudget() async throws {
        let config = try Self.makeProcessorConfig()
        let processor = Gemma4Processor(config, tokenizer: VideoTestTokenizer())
        for (width, height) in [(1280, 720), (720, 1280), (64, 64), (1920, 200)] {
            let (pixels, _) = try await processor.processVideos(
                [Self.clip(seconds: 0 ..< 2, width: width, height: height)], processing: nil)
            let count = config.softTokenCount(height: pixels.dim(2), width: pixels.dim(3))
            #expect(count <= config.videoSoftTokensPerFrame, "\(width)x\(height)")
            if width == 1280 {
                #expect(Array(pixels.shape.dropFirst()) == [3, 288, 528])
            }
        }
    }

    /// The prompt names the time of each frame, counted from the start of its video.
    @Test("Each frame follows its time in the prompt")
    func framesFollowTheirTime() async throws {
        let video = 258_884
        let processor = Gemma4Processor(
            try Self.makeProcessorConfig(),
            tokenizer: VideoTestTokenizer(promptTokens: [7, video, 8, video, 9]))
        var input = UserInput(
            prompt: "",
            videos: [
                Self.clip(seconds: 0 ..< 3, width: 1280, height: 720),
                Self.clip(seconds: 0 ..< 2, width: 64, height: 64),
            ])
        input.processing = .init(resize: CGSize(width: 32, height: 32))
        input.processing.video = .init(targetFrames: 3)

        let prepared = try await processor.prepare(input: input)

        var expected = [7]
        func append(_ label: String, tokens: Int) {
            expected += label.unicodeScalars.map { Int($0.value) }
            expected += [255_999] + Array(repeating: video, count: tokens) + [258_882]
        }
        append("00:00 ", tokens: 66)
        append(" 00:01 ", tokens: 66)
        append(" 00:02 ", tokens: 66)
        expected.append(8)
        append("00:00 ", tokens: 64)
        append(" 00:01 ", tokens: 64)
        expected.append(9)
        #expect(prepared.text.tokens.asArray(Int.self) == expected)
    }

    /// Videos of different sizes share one padded array, and only the real part of a
    /// frame reaches the model.
    @Test("Padding of a smaller frame does not reach the model")
    func paddingIsIgnored() throws {
        let model = Gemma4(try Self.makeTinyConfig(videoSoftTokens: 4))
        eval(model)
        let tokens = MLXArray([5, 101, 101, 101, 101, 6, 101, 101, 7] as [Int32])[.newAxis, 0...]
        let large = MLXArray(0 ..< 192).reshaped([1, 3, 8, 8]).asType(.float32) / 192
        let small = large[0..., 0..., 0..., ..<4]

        func logits(_ pixels: MLXArray, _ frames: [THW]?) throws -> MLXArray {
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens), video: .init(pixels: pixels, frames: frames)),
                cache: try model.newCache(parameters: nil), state: nil,
                prefill: .init(stepSize: 1024))
            guard case .logits(let out) = result else {
                Issue.record("Expected .logits from Gemma4.prepare")
                return MLXArray(0)
            }
            return out.logits
        }
        func padded(with value: Float) -> MLXArray {
            concatenated([
                large, MLX.padded(small, widths: [0, 0, 0, [0, 4]], value: MLXArray(value)),
            ])
        }

        let sizes = [THW(1, 8, 8), THW(1, 8, 4)]
        #expect(
            allClose(try logits(padded(with: 0), sizes), try logits(padded(with: 1), sizes))
                .item(Bool.self))
    }

    // MARK: - Helpers

    /// One frame per second of `seconds`.
    private static func clip(seconds: Range<Int>, width: Int, height: Int) -> UserInput.Video {
        .frames(
            seconds.map {
                UserInput.VideoFrame(
                    image: .ciImage(
                        CIImage(color: CIColor(red: 0.3, green: 0.5, blue: 0.7))
                            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))),
                    timeStamp: CMTime(value: Int64($0), timescale: 1))
            })
    }

    private static func makeTinyConfig(videoSoftTokens: Int) throws -> Gemma4Configuration {
        try decodeConfig(
            videoTokenLine: "\"video_token_id\": 101,",
            extraLines: "\"vision_soft_tokens_per_video_frame\": \(videoSoftTokens),")
    }

    /// Tiny `gemma4` config. `pooling_kernel_size 1` + `default_output_length 4` make the
    /// vision tower emit 4 soft tokens per frame regardless of patch count.
    private static func decodeConfig(videoTokenLine: String, extraLines: String = "") throws
        -> Gemma4Configuration
    {
        let json = """
            {
              "model_type": "gemma4",
              "image_token_id": 100,
              \(videoTokenLine)
              \(extraLines)
              "text_config": {
                "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                "global_head_dim": 32, "vocab_size": 200, "vocab_size_per_layer_input": 200,
                "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 8,
                "sliding_window": 16, "sliding_window_pattern": 2, "max_position_embeddings": 512
              },
              "vision_config": {
                "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "head_dim": 8, "patch_size": 4,
                "default_output_length": 4, "pooling_kernel_size": 1, "position_embedding_size": 8
              }
            }
            """
        return try JSONDecoder().decode(Gemma4Configuration.self, from: Data(json.utf8))
    }

    static func makeProcessorConfig() throws -> Gemma4ProcessorConfiguration {
        let json = """
            {
              "processor_class": "Gemma4Processor",
              "do_normalize": true,
              "image_seq_length": 280,
              "image_token_id": 258880,
              "video_token_id": 258884,
              "video_soft_tokens_per_frame": 70
            }
            """
        return try JSONDecoder().decode(Gemma4ProcessorConfiguration.self, from: Data(json.utf8))
    }
}

/// Minimal tokenizer for `Gemma4Processor`: the chat template gives `promptTokens`, and
/// text becomes one token per character.
private struct VideoTestTokenizer: Tokenizer {
    var promptTokens: [Int] = []
    let vocabularySize: Int = 8
    let bosToken: String? = nil
    let eosToken: String? = nil
    let eosTokenId: Int? = 1
    let unknownToken: String? = nil
    let unknownTokenId: Int? = 0

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value) }
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { Int(token) }
    func convertIdToToken(_ id: Int) -> String? { String(id) }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { promptTokens }
}
