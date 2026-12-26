// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

/// Every character is a token, and so is each of the image tokens. Encoding adds a BOS token.
private struct SpellingTokenizer: Tokenizer {
    static let specials = ["<s>": 1, "[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13]

    var bosToken: String? { "<s>" }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var tokens = addSpecialTokens ? [1] : []
        var rest = Substring(text)
        while let character = rest.first {
            if let (special, id) = Self.specials.first(where: { rest.hasPrefix($0.key) }) {
                tokens.append(id)
                rest = rest.dropFirst(special.count)
            } else {
                tokens.append(100 + Int(character.unicodeScalars.first!.value))
                rest = rest.dropFirst()
            }
        }
        return tokens
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { id in
            Self.specials.first { $0.value == id }?.key ?? String(UnicodeScalar(id - 100)!)
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { Self.specials[token] }
    func convertIdToToken(_ id: Int) -> String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var text = "<s>"
        for message in messages {
            text += "<\(message["role"] as? String ?? "")>"
            if let content = message["content"] as? String {
                text += content
            }
            for part in message["content"] as? [[String: String]] ?? [] {
                text += part["type"] == "image" ? "[IMG]" : part["text"] ?? ""
            }
        }
        return encode(text: text, addSpecialTokens: false)
    }
}

@Suite("Pixtral image input")
struct PixtralImageInputTests {

    private static func mistral3() throws -> Mistral3VLMProcessor {
        let json = """
            {
              "image_processor": {
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "size": { "longest_edge": 1540 }, "patch_size": 14
              },
              "image_token": "[IMG]", "image_break_token": "[IMG_BREAK]",
              "image_end_token": "[IMG_END]", "patch_size": 14, "spatial_merge_size": 2
            }
            """
        return Mistral3VLMProcessor(
            try JSONDecoder().decode(
                Mistral3VLMProcessorConfiguration.self, from: Data(json.utf8)),
            tokenizer: SpellingTokenizer())
    }

    private static func image(_ width: Int, _ height: Int) -> UserInput.Image {
        .ciImage(
            CIImage(color: CIColor(red: 0.5, green: 0.25, blue: 0.75))
                .cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    /// The sizes are those of `get_resize_output_image_size` in transformers.
    @Test(
        "Mistral 3 sees an image in the size the checkpoint asks for",
        arguments: [
            (1540, 1078, 1540, 1092), (1920, 1080, 1540, 868), (1000, 3001, 532, 1540),
            (300, 200, 308, 224), (224, 224, 224, 224), (1, 1, 28, 28),
        ])
    func mistral3Size(width: Int, height: Int, expectedWidth: Int, expectedHeight: Int)
        async throws
    {
        let input = try await Self.mistral3().prepare(
            input: UserInput(chat: [.user("Read it", images: [Self.image(width, height)])]))

        let image = try #require(input.image)
        #expect(image.pixels.shape == [1, 3, expectedHeight, expectedWidth])
        #expect(image.frames?.map(\.h) == [expectedHeight])
        #expect(image.frames?.map(\.w) == [expectedWidth])
    }

    @Test("The rows of an image are marked and the text around it is kept")
    func mistral3Prompt() async throws {
        let input = try await Self.mistral3().prepare(
            input: UserInput(chat: [
                .system("Be brief."), .user("Read it", images: [Self.image(80, 50)]),
            ]))

        let prompt = SpellingTokenizer().decode(
            tokenIds: input.text.tokens.asArray(Int.self), skipSpecialTokens: false)
        #expect(
            prompt
                == "<s><system>Be brief.<user>[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]Read it"
        )
    }

    @Test("A placeholder written in the text is an error")
    func placeholderInText() async throws {
        let processor = try Self.mistral3()
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(
                input: UserInput(chat: [
                    .user("What does [IMG] mean?", images: [Self.image(80, 50)])
                ]))
        }
    }
}
