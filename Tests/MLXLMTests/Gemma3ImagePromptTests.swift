// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt around an image, against `Gemma3Processor` in transformers, which replaces
/// `<start_of_image>` with `\n\n<start_of_image>...<end_of_image>\n\n` before it tokenizes.
struct Gemma3ImagePromptTests {

    /// Renders a fixed prompt. Like the Gemma tokenizer, it has one token per run of newlines.
    private struct NewlineRunTokenizer: Tokenizer {
        static let word = 5
        let prompt: [Int]

        /// `\n` is 107, `\n\n` is 108, and so on.
        static func run(_ count: Int) -> Int { 106 + count }

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            precondition(text.allSatisfy { $0 == "\n" })
            return text.isEmpty ? [] : [Self.run(text.count)]
        }

        func convertIdToToken(_ id: Int) -> String? {
            (107 ... 116).contains(id) ? String(repeating: "\n", count: id - 106) : "word"
        }

        func convertTokenToId(_ token: String) -> Int? { nil }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.compactMap(convertIdToToken).joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { prompt }
    }

    private static let word = NewlineRunTokenizer.word
    private static let start = 255999
    private static let image = [255999, 262144, 262144, 262144, 262144, 256000]
    private static func run(_ count: Int) -> Int { NewlineRunTokenizer.run(count) }

    static let cases: [(prompt: [Int], images: Int, expected: [Int])] = [
        // The chat template: `user\n<start_of_image>Describe`.
        (
            [word, run(1), start, word], 1,
            [word, run(3)] + image + [run(2), word]
        ),
        // Text on both sides.
        ([word, start, word], 1, [word, run(2)] + image + [run(2), word]),
        // The text after the image starts with a newline.
        ([word, start, run(1), word], 1, [word, run(2)] + image + [run(3), word]),
        // Two images in a row share one run of newlines.
        (
            [word, run(1), start, start, word], 2,
            [word, run(3)] + image + [run(4)] + image + [run(2), word]
        ),
        // Nothing around the image.
        ([start], 1, [run(2)] + image + [run(2)]),
    ]

    @Test(arguments: cases)
    func `an image is framed as in training`(prompt: [Int], images: Int, expected: [Int])
        async throws
    {
        let configuration = try JSONDecoder().decode(
            Gemma3ProcessorConfiguration.self,
            from: Data(
                """
                {
                    "processor_class": "Gemma3Processor",
                    "image_processor_type": "Gemma3ImageProcessor", "do_normalize": true,
                    "do_rescale": true, "do_resize": true, "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5], "image_seq_length": 4, "resample": 2,
                    "rescale_factor": 0.00392156862745098, "size": {"height": 8, "width": 8}
                }
                """.utf8))
        let processor = Gemma3Processor(
            configuration, tokenizer: NewlineRunTokenizer(prompt: prompt))
        let image = CIImage(color: .gray).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8))

        let input = try await processor.prepare(
            input: UserInput(
                prompt: "", images: Array(repeating: .ciImage(image), count: images)))

        #expect(input.text.tokens.asArray(Int.self) == expected)
    }
}
