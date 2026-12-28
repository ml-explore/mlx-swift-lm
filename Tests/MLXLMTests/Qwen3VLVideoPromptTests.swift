// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Qwen3-VL reads the time of a video from the prompt: each temporal patch is a vision
/// block of its own, after the time it shows.
struct Qwen3VLVideoPromptTests {

    @Test("Each temporal patch follows its time")
    func patchesFollowTheirTime() async throws {
        let tokenizer = MarkerTokenizer(prompt: "A<start><video><end>B<start><video><end>C")
        let processor = Qwen3VLProcessor(try Self.processorConfiguration(), tokenizer: tokenizer)
        var input = UserInput(prompt: "", videos: [Self.clip(frames: 5), Self.clip(frames: 2)])
        input.processing.video = .init(targetFrames: 5)

        let prepared = try await processor.prepare(input: input)

        // Frames are half a second apart, and the fifth fills a patch alone.
        let block = "<start><video><end>"
        let expected =
            "A<0.2 seconds>\(block)<1.2 seconds>\(block)<2.0 seconds>\(block)"
            + "B<0.2 seconds>\(block)C"
        #expect(prepared.text.tokens.asArray(Int.self) == tokenizer.tokens(expected))
        let frames = try #require(prepared.video?.frames)
        #expect(frames.map(\.values.0) == [1, 1, 1, 1])
        #expect(prepared.video?.pixels.dim(0) == frames.map(\.product).reduce(0, +))
    }

    @Test("The vision tower gives separate patches the same features")
    func separatePatchesKeepTheirFeatures() throws {
        let configuration = try JSONDecoder().decode(
            Qwen3VLConfiguration.VisionConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "qwen3_vl", "depth": 2, "hidden_size": 32,
                    "intermediate_size": 64, "out_hidden_size": 64, "num_heads": 2,
                    "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
                    "num_position_embeddings": 64, "deepstack_visual_indexes": [0]
                }
                """.utf8))
        let tower = withRandomState(MLXRandom.RandomState(seed: 1)) {
            Qwen3VLVision.VisionModel(configuration)
        }
        let pixels = MLXRandom.uniform(0 ..< 1, [48, 1536], key: MLXRandom.key(2))

        let joint = tower(pixels, gridTHW: [THW(3, 4, 4)])
        let separate = tower(pixels, gridTHW: Array(repeating: THW(1, 4, 4), count: 3))

        #expect(allClose(joint.0, separate.0, atol: 1e-5).item(Bool.self))
        #expect(allClose(joint.1[0], separate.1[0], atol: 1e-5).item(Bool.self))
    }

    @Test("Each temporal patch takes its positions after the text before it")
    func patchPositions() {
        // text, start, 2x2 video tokens, end, text, start, 2x2 video tokens, end
        let tokens: [Int32] = [1, 502, 501, 501, 501, 501, 503, 2, 502, 501, 501, 501, 501, 503]
        let (positions, _) = Qwen3VLLanguage.getRopeIndex(
            inputIds: MLXArray(tokens, [1, tokens.count]), imageGridTHW: nil,
            videoGridTHW: [THW(1, 4, 4), THW(1, 4, 4)], spatialMergeSize: 2,
            imageTokenId: 500, videoTokenId: 501, visionStartTokenId: 502)

        #expect(
            positions[0, 0].asArray(Int.self) == [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9])
        #expect(
            positions[1, 0].asArray(Int.self) == [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9])
        #expect(
            positions[2, 0].asArray(Int.self) == [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9])
    }

    /// Two frames per second.
    private static func clip(frames: Int) -> UserInput.Video {
        .frames(
            (0 ..< frames).map {
                UserInput.VideoFrame(
                    image: .ciImage(
                        CIImage(color: .gray).cropped(
                            to: CGRect(x: 0, y: 0, width: 32, height: 32))),
                    timeStamp: CMTime(value: Int64($0), timescale: 2))
            })
    }

    private static func processorConfiguration() throws -> Qwen3VLProcessorConfiguration {
        try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self,
            from: Data(
                """
                {
                    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                    "min_pixels": 1024, "max_pixels": 1024, "merge_size": 2,
                    "patch_size": 16, "temporal_patch_size": 2,
                    "image_processor_type": "Qwen2VLImageProcessor"
                }
                """.utf8))
    }
}

/// One token per character, and one for each of the vision markers.
private struct MarkerTokenizer: Tokenizer {
    let prompt: String

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    /// The tokens of `text`, where the markers have short names.
    func tokens(_ text: String) -> [Int] {
        var text = text[...]
        var result: [Int] = []
        while let character = text.first {
            if let (marker, token) = [("<start>", 1), ("<video>", 2), ("<end>", 3)]
                .first(where: { text.hasPrefix($0.0) })
            {
                result.append(token)
                text.removeFirst(marker.count)
            } else {
                result.append(Int(character.unicodeScalars.first!.value))
                text.removeFirst()
            }
        }
        return result
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        tokens(
            text.replacingOccurrences(of: "<|vision_start|>", with: "<start>")
                .replacingOccurrences(of: "<|video_pad|>", with: "<video>")
                .replacingOccurrences(of: "<|vision_end|>", with: "<end>"))
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        tokens(prompt)
    }
}
