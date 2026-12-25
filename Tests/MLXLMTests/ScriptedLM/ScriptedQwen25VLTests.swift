// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import Testing

@testable import MLXVLM

/// A real Qwen2.5-VL processor and a tiny random-weight Qwen2.5-VL, driven by a script.
@Suite(.serialized)
struct ScriptedQwen25VLTests {

    static let parameters = GenerateParameters(maxTokens: 32, temperature: 0)

    static func count(_ token: String, in tokens: [Int], _ tokenizer: ScriptedTokenizer)
        throws -> Int
    {
        let id = try #require(tokenizer.convertTokenToId(token))
        return tokens.filter { $0 == id }.count
    }

    static func prepares<M>(_ scenario: ScriptedScenario<M>) -> [ForwardCall] {
        scenario.model.callLog.calls.filter { $0.kind == .prepare }
    }

    @Test func `an image turn then a text turn follow the script`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant("It is red."),
                .user("Are you sure?"),
                .assistant("Yes."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "Yes.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[0].media?.image?.frames == [THW(1, 4, 4)])
        #expect(
            try Self.count("<|image_pad|>", in: prepares[0].inputTokens, scenario.tokenizer) == 4)
        #expect(prepares[1].media == nil, "a text turn carries no media")
        #expect(prepares[1].cacheOffsetBefore > 0)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    /// A stray placeholder in unscripted output would return in the next prompt as an image
    /// token with no image.
    @Test func `media placeholders are blocked after a script`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant(.init("It is red.", terminator: .none)),
            ]))
        let blocked = scenario.model.scripts.blockedUnscriptedTokens
        for token in MediaPlaceholders.qwenVL.specialTokens + ["<|user|>"] {
            let id = try #require(scenario.tokenizer.convertTokenToId(token))
            #expect(blocked.contains(id), "\(token) is not blocked")
        }
    }

    @Test func `prompt endings come from the processor`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant("It is red."),
            ]))
        let ending = try #require(scenario.model.scripts.promptEndings[0])
        #expect(try Self.count("<|image_pad|>", in: ending, scenario.tokenizer) == 4)
        #expect(
            scenario.tokenizer.decode(tokenIds: ending, skipSpecialTokens: false).hasSuffix(
                "What color is this?<|end|><|assistant|>"))
    }

    @Test func `a new image on a later turn prefills only that image`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant("It is red."),
                .user("And this one?", images: [.solid(.blue, width: 128, height: 64)]),
                .assistant("It is blue."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "It is blue.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[1].cacheOffsetBefore > 0, "the split keeps the first turn's cache")
        #expect(prepares[1].media?.image?.frames == [THW(1, 4, 8)], "only the new image")
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test(arguments: [ScriptedImage.Source.ciImage, .png, .array])
    func `every image source gives the same prompt`(source: ScriptedImage.Source) async throws {
        let transcript = Transcript([
            .user("Describe it.", images: [.gradient(.red, .blue, width: 96, height: 64)]),
            .assistant("A gradient."),
        ])
        var sourced = transcript
        sourced.turns[0] = .user(
            "Describe it.",
            images: [.gradient(.red, .blue, width: 96, height: 64, source: source)])

        let reference = try await qwen25VLScenario(transcript)
        let scenario = try await qwen25VLScenario(sourced)
        #expect(scenario.model.scripts.promptEndings == reference.model.scripts.promptEndings)

        let session = scenario.chatSession(generateParameters: Self.parameters)
        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "A gradient.")
        #expect(Self.prepares(scenario).first?.media?.image?.frames == [THW(1, 4, 6)])
    }

    @Test func `two images in one turn`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("Compare these.", images: [.solid(.red), .solid(.green)]),
                .assistant("Red and green."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "Red and green.")
        let prepare = try #require(Self.prepares(scenario).first)
        #expect(prepare.media?.image?.frames == [THW(1, 4, 4), THW(1, 4, 4)])
        #expect(try Self.count("<|image_pad|>", in: prepare.inputTokens, scenario.tokenizer) == 8)
    }

    @Test func `an image over the pixel budget is scaled down`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What is this?", images: [.solid(.gray, width: 512, height: 512)]),
                .assistant("Gray."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0]) == "Gray.")
        // The 65536-pixel budget is 256x256: a 16x16 patch grid.
        #expect(Self.prepares(scenario).first?.media?.image?.frames == [THW(1, 16, 16)])
    }

    @Test func `a video turn follows the script`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("What happens?", videos: [.frames(count: 4, framesPerSecond: 2)]),
                .assistant("The color changes."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "The color changes.")
        let prepare = try #require(Self.prepares(scenario).first)
        let frames = try #require(prepare.media?.video?.frames)
        #expect(frames.count == 1)
        // One video token per merged 2x2 patch.
        let pads = try Self.count("<|video_pad|>", in: prepare.inputTokens, scenario.tokenizer)
        #expect(pads == frames[0].product / 4)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    // MARK: - Sessions with media in history

    static let redThenText = Transcript([
        .user("What color is this?", images: [.solid(.red)]),
        .assistant("It is red."),
        .user("Are you sure?"),
        .assistant("Yes."),
    ])

    @Test func `a tool call in an image turn restarts on the cache`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user("Look this up.", images: [.solid(.red)]),
                .assistant(toolCalls: [Transcript.call("lookup", ["color": "red"])]),
                .tool("a red square"),
                .assistant("It is a red square."),
            ]),
            template: MinimalChatTemplate(toolCallFormat: .json, media: .qwenVL))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "It is a red square.")
        #expect(scenario.toolDispatcher.isComplete)

        // The tool result adds no media, so the restart appends to the cache.
        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[0].media?.image?.frames == [THW(1, 4, 4)])
        #expect(prepares[1].cacheOffsetBefore > 0)
        #expect(prepares[1].media == nil)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `after clear the image turn is prefilled again`() async throws {
        let scenario = try await qwen25VLScenario(Self.redThenText)
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        await session.clear()
        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.map(\.cacheOffsetBefore) == [0, 0])
        #expect(prepares.map { $0.media?.image?.frames } == [[THW(1, 4, 4)], [THW(1, 4, 4)]])
    }

    @Test func `a fork continues on a copy of the cache`() async throws {
        let scenario = try await qwen25VLScenario(Self.redThenText)
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        let forked = await session.fork()
        #expect(try await forked.respond(toUserTurn: turns[1]) == "Yes.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "Yes.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 3)
        #expect(prepares.dropFirst().allSatisfy { $0.cacheOffsetBefore > 0 && $0.media == nil })
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    /// Placeholder tokens are the same for different pixels, so a fork with media in its
    /// history cannot prove the cache matches and starts empty.
    @Test func `a fork with media in its history starts from an empty cache`() async throws {
        let scenario = try await qwen25VLScenario(Self.redThenText)
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        let forked = await session.fork(history: [
            try turns[0].chatMessage(), .assistant("It is red."),
        ])
        #expect(try await forked.respond(toUserTurn: turns[1]) == "Yes.")

        let prepare = try #require(Self.prepares(scenario).last)
        #expect(prepare.cacheOffsetBefore == 0)
        #expect(prepare.media?.image?.frames == [THW(1, 4, 4)])
    }

    // MARK: - More media

    @Test func `an image label is written before the image`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user(
                    "Which is red?",
                    images: [.solid(.red, label: "left"), .solid(.blue, label: "a|b")]),
                .assistant("The left one."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "The left one.")
        let prepare = try #require(Self.prepares(scenario).first)
        let prompt = scenario.tokenizer.decode(
            tokenIds: prepare.inputTokens, skipSpecialTokens: false)
        #expect(prompt.contains("[left]<|vision_start|>"))
        // A label with a marker character is left out.
        #expect(!prompt.contains("a|b"))
        #expect(prepare.media?.image?.frames == [THW(1, 4, 4), THW(1, 4, 4)])
    }

    @Test func `an image and a video in one turn`() async throws {
        let scenario = try await qwen25VLScenario(
            Transcript([
                .user(
                    "Does the video match the image?", images: [.solid(.red)],
                    videos: [.frames(count: 2, colors: [.red])]),
                .assistant("Yes, both are red."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "Yes, both are red.")
        let prepare = try #require(Self.prepares(scenario).first)
        #expect(prepare.media?.image?.frames == [THW(1, 4, 4)])
        #expect(prepare.media?.video?.frames?.count == 1)
        let prompt = scenario.tokenizer.decode(
            tokenIds: prepare.inputTokens, skipSpecialTokens: false)
        let image = try #require(prompt.range(of: "<|image_pad|>"))
        let video = try #require(prompt.range(of: "<|video_pad|>"))
        #expect(image.lowerBound < video.lowerBound, "images come before videos")
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    /// A video file goes through the AVAsset path. The transcript cannot describe a file, so
    /// the turn is found by order rather than by its prompt ending.
    @Test func `a video file follows the script`() async throws {
        let url = try #require(Bundle.module.url(forResource: "1080p_30", withExtension: "mov"))
        let scenario = try await qwen25VLScenario(
            Transcript([.user("What happens?"), .assistant("Something moves.")]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(to: "What happens?", video: .url(url)) == "Something moves.")
        let prepare = try #require(Self.prepares(scenario).first)
        let frames = try #require(prepare.media?.video?.frames)
        #expect(frames.count == 1)
        let pads = try Self.count("<|video_pad|>", in: prepare.inputTokens, scenario.tokenizer)
        #expect(pads == frames[0].product / 4)
    }
}
