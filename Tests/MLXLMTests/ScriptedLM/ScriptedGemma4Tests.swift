// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import Testing

@testable import MLXVLM

/// A real Gemma 4 processor and a tiny random-weight Gemma 4, driven by a script.
///
/// Gemma 4 expands each image placeholder into begin-of-image, the soft tokens, and
/// end-of-image, by token id. Its image frames are in pixels, not patches.
@Suite(.serialized)
struct ScriptedGemma4Tests {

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

    @Test func `the scripted model has Gemma 4's capabilities`() {
        // Erase the static type so the casts are checked at runtime.
        let type: Any.Type = ScriptedLogitsModel<Gemma4>.self
        #expect(type is PreparedInputSplitting.Type)
        #expect(!(type is ModelStateRewinding.Type))
    }

    @Test func `an image turn then a text turn follow the script`() async throws {
        let scenario = try await gemma4Scenario(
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
        #expect(prepares[0].media?.image?.frames == [THW(1, 144, 144)])
        let tokens = prepares[0].inputTokens
        #expect(
            try Self.count("<|image|>", in: tokens, scenario.tokenizer) == gemma4ImageSoftTokens)
        #expect(try Self.count("<|image>", in: tokens, scenario.tokenizer) == 1)
        #expect(try Self.count("<image|>", in: tokens, scenario.tokenizer) == 1)
        #expect(prepares[1].media == nil)
        #expect(prepares[1].cacheOffsetBefore > 0)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `a new image on a later turn prefills only that image`() async throws {
        let scenario = try await gemma4Scenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant("It is red."),
                .user("And this one?", images: [.solid(.blue)]),
                .assistant("It is blue."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "It is blue.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[1].cacheOffsetBefore > 0, "the split keeps the first turn's cache")
        #expect(prepares[1].media?.image?.frames == [THW(1, 144, 144)], "only the new image")
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `images keep their aspect ratio within the budget`() async throws {
        let scenario = try await gemma4Scenario(
            Transcript([
                .user(
                    "Compare these.",
                    images: [.solid(.red), .solid(.green, width: 128, height: 64)]),
                .assistant("Red and green."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "Red and green.")
        let prepare = try #require(Self.prepares(scenario).first)
        // 128x64 scaled to fit 9 patches of 48 pixels: 2x4 patches, 8 soft tokens.
        #expect(prepare.media?.image?.frames == [THW(1, 144, 144), THW(1, 96, 192)])
        #expect(try Self.count("<|image|>", in: prepare.inputTokens, scenario.tokenizer) == 17)
        #expect(try Self.count("<|image>", in: prepare.inputTokens, scenario.tokenizer) == 2)
    }

    @Test func `a video turn follows the script`() async throws {
        let scenario = try await gemma4Scenario(
            Transcript([
                .user("What happens?", videos: [.frames(count: 4, framesPerSecond: 2)]),
                .assistant("The color changes."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "The color changes.")
        let prepare = try #require(Self.prepares(scenario).first)
        // Gemma 4 reports no video frames; the pixels are [frames, 3, 432, 432].
        let pixels = try #require(prepare.media?.video?.pixels)
        #expect(Array(pixels.dropFirst()) == [3, 432, 432])
        let frames = pixels[0]
        let tokens = prepare.inputTokens
        #expect(
            try Self.count("<|video|>", in: tokens, scenario.tokenizer)
                == frames * gemma4VideoSoftTokensPerFrame)
        #expect(try Self.count("<|image>", in: tokens, scenario.tokenizer) == frames)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `a fork with media in its history starts from an empty cache`() async throws {
        let scenario = try await gemma4Scenario(
            Transcript([
                .user("What color is this?", images: [.solid(.red)]),
                .assistant("It is red."),
                .user("Are you sure?"),
                .assistant("Yes."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "It is red.")
        let forked = await session.fork(history: [
            try turns[0].chatMessage(), .assistant("It is red."),
        ])
        #expect(try await forked.respond(toUserTurn: turns[1]) == "Yes.")

        let prepare = try #require(Self.prepares(scenario).last)
        #expect(prepare.cacheOffsetBefore == 0)
        #expect(prepare.media?.image?.frames == [THW(1, 144, 144)])
    }
}
