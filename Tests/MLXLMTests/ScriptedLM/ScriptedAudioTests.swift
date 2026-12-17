// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXLMCommon
import MLXScriptedLM
import Testing

/// Audio through `ChatSession` and the scripted processor, which passes decoded samples to
/// the model as `LMInput.audio`. No model in the library reads audio yet, so these check what
/// reaches the model and how `ChatSession` treats audio turns.
@Suite(.serialized)
struct ScriptedAudioTests {

    static let parameters = GenerateParameters(maxTokens: 32, temperature: 0)

    static func processing(sampleRate: Double = 16_000) -> UserInput.Processing {
        var processing = UserInput.Processing()
        processing.audio.sampleRate = sampleRate
        return processing
    }

    static func scenario(_ transcript: Transcript, sampleRate: Double = 16_000) throws
        -> ScriptedScenario<Gemma3TextModel>
    {
        try ScriptedScenario(
            transcript: transcript, processing: processing(sampleRate: sampleRate)
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
    }

    static func prepares<M>(_ scenario: ScriptedScenario<M>) -> [ForwardCall] {
        scenario.model.callLog.calls.filter { $0.kind == .prepare }
    }

    @Test func `audio samples reach the model`() async throws {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone(440, seconds: 0.5)]),
                .assistant("A tone."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0]) == "A tone.")
        let media = try #require(Self.prepares(scenario).first?.media)
        #expect(media.audio?.features == [8_000])
        #expect(media.image == nil)
    }

    @Test func `clips in one turn are joined`() async throws {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone(440, seconds: 0.5), .silence(seconds: 0.25)]),
                .assistant("A tone, then quiet."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
                == "A tone, then quiet.")
        #expect(Self.prepares(scenario).first?.media?.audio?.features == [12_000])
    }

    @Test(arguments: [16_000.0, 8_000.0])
    func `a WAV clip is decoded at the session's sample rate`(sampleRate: Double) async throws {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone(440, seconds: 0.25, source: .wav)]),
                .assistant("A tone."),
            ]),
            sampleRate: sampleRate)
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(
            try await session.respond(toUserTurn: scenario.transcript.userTurns[0]) == "A tone.")
        let samples = try #require(Self.prepares(scenario).first?.media?.audio?.features?.first)
        #expect(abs(samples - Int(sampleRate / 4)) <= 2)
    }

    @Test func `a text turn after an audio turn reuses the cache`() async throws {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone()]),
                .assistant("A tone."),
                .user("Again?"),
                .assistant("No."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "A tone.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "No.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[1].cacheOffsetBefore > 0)
        #expect(prepares[1].media == nil)
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    /// The wrapped text model cannot split prepared input, so `ChatSession` cannot keep the
    /// cache under new media and prefills everything again, with every clip.
    @Test func `a new clip on a later turn prefills again without a splitting model`()
        async throws
    {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone(440, seconds: 0.5)]),
                .assistant("A tone."),
                .user("And this?", audios: [.silence(seconds: 0.25)]),
                .assistant("Nothing."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "A tone.")
        #expect(try await session.respond(toUserTurn: turns[1]) == "Nothing.")

        let prepares = Self.prepares(scenario)
        #expect(prepares.count == 2)
        #expect(prepares[1].cacheOffsetBefore == 0)
        #expect(prepares[1].media?.audio?.features == [12_000])
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `a fork with audio in its history starts from an empty cache`() async throws {
        let scenario = try Self.scenario(
            Transcript([
                .user("Listen.", audios: [.tone()]),
                .assistant("A tone."),
                .user("Again?"),
                .assistant("No."),
            ]))
        let session = scenario.chatSession(generateParameters: Self.parameters)
        let turns = scenario.transcript.userTurns

        #expect(try await session.respond(toUserTurn: turns[0]) == "A tone.")
        let forked = await session.fork(history: [
            try turns[0].chatMessage(), .assistant("A tone."),
        ])
        #expect(try await forked.respond(toUserTurn: turns[1]) == "No.")

        let prepare = try #require(Self.prepares(scenario).last)
        #expect(prepare.cacheOffsetBefore == 0)
        #expect(prepare.media?.audio?.features == [16_000])
    }
}
