// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXGuidedGeneration
import Testing

@testable import MLXFoundationModels

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ForecastArgs {
    @Guide(description: "City name.")
    var city: String
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct FlashlightArgs {
    @Guide(description: "Whether the light is on.")
    var on: Bool
}

/// Compiles the tool-calling structural tag and feeds it text byte by byte, so a change in
/// the structural-tag format the vendored xgrammar accepts shows up here rather than only
/// with a real model. The tag matches text, so a byte tokenizer is enough.
@Suite
struct ToolCallingGrammarMatchTests {

    private static let endOfSequence: Int32 = 255

    private func makeGrammar() throws -> String {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return "" }
        return try SchemaConverter.encodeToolCallingGrammar(tools: [
            Transcript.ToolDefinition(
                name: "get_forecast", description: "Get the forecast",
                parameters: ForecastArgs.generationSchema),
            Transcript.ToolDefinition(
                name: "set_flashlight", description: "Turn the flashlight on or off",
                parameters: FlashlightArgs.generationSchema),
        ])
    }

    /// Whether the grammar accepts `text` followed by the end of sequence.
    private func accepts(_ text: String) throws -> Bool {
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let tokenizer = try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: Self.endOfSequence)
        let constraint = try GrammarConstraint(tokenizer: tokenizer, structuralTag: makeGrammar())
        do {
            for byte in text.utf8 {
                _ = try constraint.commitToken(Int32(byte))
            }
            return try constraint.commitToken(Self.endOfSequence).isTerminated
        } catch GrammarError.commitFailed {
            return false
        }
    }

    @Test
    func wrappedCallIsAccepted() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(
            try accepts(
                "<tool_call>\n{\"name\": \"get_forecast\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"
            ))
    }

    @Test
    func bareCallIsAccepted() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(try accepts("{\"name\": \"set_flashlight\", \"arguments\": {\"on\": true}}"))
    }

    @Test
    func unknownToolIsRejected() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(try !accepts("{\"name\": \"delete_files\", \"arguments\": {}}"))
    }

    @Test
    func argumentsOutsideTheSchemaAreRejected() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(try !accepts("{\"name\": \"set_flashlight\", \"arguments\": {\"on\": 1}}"))
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
