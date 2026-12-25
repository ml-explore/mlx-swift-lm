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

    /// The files of `mlx-community/pixtral-12b-4bit`, without the keys that nothing reads.
    private static let pixtralPreprocessorJSON = """
        {
          "do_normalize": true, "do_rescale": true, "do_resize": true,
          "image_mean": [0.48145466, 0.4578275, 0.40821073],
          "image_processor_type": "PixtralImageProcessor",
          "image_std": [0.26862954, 0.26130258, 0.27577711],
          "patch_size": { "height": 16, "width": 16 }, "processor_class": "PixtralProcessor",
          "rescale_factor": 0.00392156862745098, "size": { "longest_edge": 1024 }
        }
        """

    private static let pixtralConfigJSON = """
        {
          "image_token_index": 10, "model_type": "pixtral",
          "text_config": {
            "hidden_size": 5120, "head_dim": 128, "intermediate_size": 14336,
            "max_position_embeddings": 1024000, "model_type": "mistral", "num_hidden_layers": 40,
            "num_key_value_heads": 8, "rms_norm_eps": 1e-05, "rope_theta": 1000000000.0,
            "vocab_size": 131072
          },
          "vision_config": {
            "head_dim": 64, "image_size": 1024, "intermediate_size": 4096,
            "model_type": "pixtral", "patch_size": 16, "rope_theta": 10000.0
          },
          "vision_feature_layer": -1, "vision_feature_select_strategy": "full"
        }
        """

    private static let nestedProcessorJSON = """
        {
          "image_processor": {
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "size": { "longest_edge": 1024 }, "patch_size": 16
          },
          "image_token": "[IMG]", "patch_size": 16
        }
        """

    private static func pixtral(_ json: String = nestedProcessorJSON) throws -> PixtralProcessor {
        PixtralProcessor(
            try JSONDecoder().decode(PixtralProcessorConfiguration.self, from: Data(json.utf8)),
            tokenizer: SpellingTokenizer())
    }

    private static func prompt(_ input: LMInput) -> String {
        SpellingTokenizer().decode(
            tokenIds: input.text.tokens.asArray(Int.self), skipSpecialTokens: false)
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

    @Test("Pixtral does not enlarge an image", arguments: [(224, 224), (1920, 1080), (300, 200)])
    func pixtralSize(width: Int, height: Int) throws {
        let expected = [224: [224, 224], 1920: [576, 1024], 300: [208, 304]]
        let input = try Self.pixtral().prepare(
            input: UserInput(chat: [.user("Read it", images: [Self.image(width, height)])]))

        #expect(input.image?.pixels.shape == [1, 3] + (expected[width] ?? []))
    }

    @Test("Pixtral gets the whole conversation")
    func pixtralConversation() throws {
        let input = try Self.pixtral().prepare(
            input: UserInput(chat: [
                .system("Be brief."), .user("I am Ann."), .assistant("Hello."),
                .user("Who am I?"),
            ]))

        #expect(
            Self.prompt(input)
                == "<s><system>Be brief.<user>I am Ann.<assistant>Hello.<user>Who am I?")
    }

    @Test("The image of an earlier message stays in that message")
    func pixtralImageInHistory() throws {
        let input = try Self.pixtral().prepare(
            input: UserInput(chat: [
                .user("Look", images: [Self.image(30, 30)]), .assistant("Done."),
                .user("What was it?"),
            ]))

        #expect(
            Self.prompt(input)
                == "<s><user>[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Look<assistant>Done.<user>What was it?"
        )
    }

    @Test("A part holds its text under both keys that the Pixtral templates read")
    func pixtralParts() throws {
        let message = PixtralMessageGenerator().generate(
            message: .user("Look", images: [Self.image(30, 30)]))

        let content = try #require(message["content"] as? [[String: String]])
        #expect(
            content == [["type": "image"], ["type": "text", "text": "Look", "content": "Look"]])
    }

    @Test("The configuration files of Pixtral 12B load")
    func publishedPixtralConfiguration() throws {
        let config = try JSONDecoder().decode(
            PixtralConfiguration.self, from: Data(Self.pixtralConfigJSON.utf8))
        #expect(config.textConfig.numAttentionHeads == 32)
        #expect(config.visionConfig.hiddenSize == 1024)
        #expect(config.visionConfig.numHiddenLayers == 24)
        #expect(config.visionConfig.numAttentionHeads == 16)

        let input = try Self.pixtral(Self.pixtralPreprocessorJSON).prepare(
            input: UserInput(chat: [.user("Read it", images: [Self.image(1920, 1080)])]))
        #expect(input.image?.pixels.shape == [1, 3, 576, 1024])
    }
}
