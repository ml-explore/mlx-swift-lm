// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

// MARK: - Audio input for Gemma 4 12B (`gemma4_unified`)
//
// The unified model has no audio encoder: the processor cuts the 16 kHz waveform into frames of
// 640 samples, one soft token each, and expands each `<|audio|>` placeholder to
// `<|audio>` + one `<|audio|>` per frame + `<audio|>`, as `Gemma4UnifiedProcessor` does in
// Transformers.

struct Gemma4UnifiedAudioTests {
    @Test("an audio clip becomes zero-padded 640-sample frames between the audio markers")
    func audioClipBecomesFramesBetweenMarkers() async throws {
        let config: Gemma4UnifiedProcessorConfiguration = try JSONDecoder().decode(
            Gemma4UnifiedProcessorConfiguration.self,
            from: Data(#"{ "processor_class": "Gemma4UnifiedProcessor" }"#.utf8))
        let processor = Gemma4UnifiedProcessor(
            config, tokenizer: PartTokenizer(audioTokenId: config.audioTokenId))
        let samples = MLXArray((0 ..< 1000).map { Float($0) / 1000 })
        let input = UserInput(chat: [
            .user("What do I say?", audios: [.array(samples.materialized())])
        ])

        let prepared = try await processor.prepare(input: input)

        let tokens = prepared.text.tokens.asArray(Int.self)
        #expect(
            tokens == [
                config.boaTokenId, config.audioTokenId, config.audioTokenId, config.eoaTokenId,
                PartTokenizer.textToken,
            ])
        let frames = try #require(prepared.audio?.features)
        #expect(frames.shape == [2, 640])
        #expect(frames[0, 1].item(Float.self) == 0.001)
        #expect(frames[1, 359].item(Float.self) == 0.999)
        #expect(frames[1, 360...].sum().item(Float.self) == 0)
    }

    @Test("a prompt without audio carries no audio placeholder")
    func promptWithoutAudioCarriesNoPlaceholder() async throws {
        let config: Gemma4UnifiedProcessorConfiguration = try JSONDecoder().decode(
            Gemma4UnifiedProcessorConfiguration.self,
            from: Data(#"{ "processor_class": "Gemma4UnifiedProcessor" }"#.utf8))
        let processor = Gemma4UnifiedProcessor(
            config, tokenizer: PartTokenizer(audioTokenId: config.audioTokenId))

        let prepared = try await processor.prepare(input: UserInput(chat: [.user("hello")]))

        #expect(prepared.text.tokens.asArray(Int.self) == [PartTokenizer.textToken])
        #expect(prepared.audio == nil)
    }
}

/// Renders each content part of each message as one token, so a test sees which parts the
/// message generator emitted.
private struct PartTokenizer: Tokenizer {
    static let textToken = 40
    let audioTokenId: Int
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [Self.textToken] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { message in
            (message["content"] as? [[String: String]] ?? []).compactMap { part in
                switch part["type"] {
                case "audio": audioTokenId
                case "text": Self.textToken
                default: nil
                }
            }
        }
    }
}
