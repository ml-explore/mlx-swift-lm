// Copyright © 2026 Apple Inc.

import Foundation
import MLXLLM
import Testing

@testable import MLXLMCommon

/// A chat template declared by the model or set on ``ModelConfiguration`` replaces
/// the checkpoint's when prompts are rendered.
@Suite
struct ChatTemplateOverrideTests {
    private static let dir = URL(fileURLWithPath: "/tmp/chat-template-tests-fixture")

    /// Returns `[0]` for its own template and `[1]` for a template it is given.
    private struct RecordingTokenizer: Tokenizer {
        let rendersGivenTemplates: Bool

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            [0]
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            chatTemplate: String,
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            rendersGivenTemplates ? [1] : [0]
        }
    }

    private struct PlainTokenizer: Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            [0]
        }
    }

    private static let messages: [[String: any Sendable]] = [["role": "user", "content": "Hi"]]

    @Test func resolvedPreservesTheTemplate() {
        var configuration = ModelConfiguration(id: "x")
        #expect(configuration.chatTemplate == nil)
        configuration.chatTemplate = "{{ messages }}"
        let resolved = configuration.resolved(
            modelDirectory: Self.dir, tokenizerDirectory: Self.dir)
        #expect(resolved.chatTemplate == "{{ messages }}")
        #expect(configuration != ModelConfiguration(id: "x"))
    }

    @Test func aSetTemplateIsRendered() throws {
        let tokenizer = RecordingTokenizer(rendersGivenTemplates: true)
        #expect(
            try tokenizer.applyChatTemplate(
                messages: Self.messages, overridingTemplate: "{{ messages }}", tools: nil,
                additionalContext: nil) == [1])
        #expect(
            try tokenizer.applyChatTemplate(
                messages: Self.messages, overridingTemplate: nil, tools: nil,
                additionalContext: nil) == [0])
    }

    @Test func aTokenizerWithoutATemplateEngineRendersItsOwn() throws {
        #expect(
            try PlainTokenizer().applyChatTemplate(
                messages: Self.messages, overridingTemplate: "{{ messages }}", tools: nil,
                additionalContext: nil) == [0])
    }

    @Test func deepseekV4TemplateReadsThinkingMode() {
        let template = DeepseekV4ChatTemplate.jinja
        #expect(template.contains("thinking_mode == 'thinking'"))
        #expect(template.contains("<｜DSML｜") || template.contains("'｜DSML｜'"))
        #expect(!template.hasSuffix("\n"))
    }
}
