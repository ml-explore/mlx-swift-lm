// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen3VLProcessorTests: XCTestCase {

    private struct ProcessorTokenizer: Tokenizer {
        let promptTokens: [Int]

        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            if text.contains("<|vision_start|>") {
                return [90, 91, 92] + (addSpecialTokens ? [99] : [])
            }
            return [1, 2, 3]
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            promptTokens
        }
    }

    private func makeProcessor(promptTokens: [Int]) throws -> Qwen3VLProcessor {
        let json = """
            {
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5],
              "min_pixels": 1024,
              "max_pixels": 1024,
              "merge_size": 2,
              "patch_size": 16,
              "temporal_patch_size": 2,
              "image_processor_type": "Qwen2VLImageProcessor"
            }
            """
        let config = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self, from: Data(json.utf8))
        return Qwen3VLProcessor(
            config, tokenizer: ProcessorTokenizer(promptTokens: promptTokens))
    }

    func testTextOnlyInputDoesNotCarryRedundantAttentionMask() async throws {
        let processor = try makeProcessor(promptTokens: [1, 2, 3])

        let prepared = try await processor.prepare(input: UserInput(prompt: "hello"))

        XCTAssertEqual(prepared.text.tokens.shape, [1, 3])
        XCTAssertNil(prepared.text.mask)
        XCTAssertNil(prepared.image)
        XCTAssertNil(prepared.video)
    }

    /// No Qwen VL model reads the mask, and a mask stops `ChatSession` from reusing the
    /// cache, so a follow-up to an image would prefill the whole conversation again.
    func testImageInputCarriesNoAttentionMaskAndKeepsMediaPayload() async throws {
        let json = Data(
            """
            {
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5],
              "min_pixels": 1024,
              "max_pixels": 1024,
              "merge_size": 2,
              "patch_size": 16,
              "temporal_patch_size": 2,
              "image_processor_type": "Qwen2VLImageProcessor"
            }
            """.utf8)
        let tokenizer = ProcessorTokenizer(promptTokens: [90, 91, 92])
        let processors: [(String, any UserInputProcessor)] = [
            (
                "Qwen2VL",
                Qwen2VLProcessor(
                    try JSONDecoder().decode(Qwen2VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
            (
                "Qwen25VL",
                Qwen25VLProcessor(
                    try JSONDecoder().decode(Qwen25VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
            (
                "Qwen3VL",
                Qwen3VLProcessor(
                    try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: json),
                    tokenizer: tokenizer)
            ),
        ]
        let image = CIImage(color: .black).cropped(
            to: CGRect(x: 0, y: 0, width: 32, height: 32))
        var input = UserInput(prompt: "describe", images: [.ciImage(image)])
        input.processing = .init(minPixels: 1024, maxPixels: 1024)

        for (name, processor) in processors {
            let prepared = try await processor.prepare(input: input)

            XCTAssertEqual(prepared.text.tokens.asArray(Int32.self), [90, 91, 92], name)
            XCTAssertNil(prepared.text.mask, name)
            XCTAssertNotNil(prepared.image, name)
            XCTAssertNil(prepared.video, name)
        }
    }

    /// The frames of a video share 24,576 areas of `patch_size * merge_size` squared, so a
    /// longer video gets smaller frames.
    func testVideoFramesShareOneBudget() async throws {
        let json = """
            {
              "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
              "min_pixels": 4096, "max_pixels": 1048576, "merge_size": 2,
              "patch_size": 4, "temporal_patch_size": 2,
              "image_processor_type": "Qwen2VLImageProcessor"
            }
            """
        let processor = Qwen3VLProcessor(
            try JSONDecoder().decode(
                Qwen3VLProcessorConfiguration.self, from: Data(json.utf8)),
            tokenizer: ProcessorTokenizer(promptTokens: [90, 91, 92]))

        /// The size of a frame, and the pixels of all frames.
        func pixels(frames count: Int, maxPixels: Int? = nil) async throws -> (Int, Int) {
            let frame = CIImage(color: .gray).cropped(
                to: CGRect(x: 0, y: 0, width: 640, height: 360))
            let video = UserInput.Video.frames(
                (0 ..< count).map {
                    .init(image: .ciImage(frame), timeStamp: CMTime(value: Int64($0), timescale: 2))
                })
            var input = UserInput(prompt: "describe", videos: [video])
            input.processing = .init(video: .init(targetFrames: count), maxPixels: maxPixels)
            let prepared = try await processor.prepare(input: input)
            let grids = try XCTUnwrap(prepared.video?.frames)
            let size = grids[0].h * grids[0].w * 16
            return (size, grids.map(\.t).reduce(0, +) * 2 * size)
        }

        let budget = 24_576 * 64
        let (shortFrame, _) = try await pixels(frames: 4)
        XCTAssertGreaterThan(shortFrame, 70_000)
        XCTAssertLessThanOrEqual(shortFrame, 1280 * 64)
        for count in [59, 60, 480] {
            let (_, total) = try await pixels(frames: count)
            XCTAssertLessThanOrEqual(total, budget, "\(count) frames")
            XCTAssertGreaterThan(total, budget / 2, "\(count) frames")
        }
        // A limit from the caller is for each frame, as before.
        let (chosenFrame, _) = try await pixels(frames: 60, maxPixels: 1280 * 64)
        XCTAssertEqual(chosenFrame, shortFrame)
    }
}
