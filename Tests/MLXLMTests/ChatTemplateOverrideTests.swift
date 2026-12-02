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
    private struct RecordingTokenizer: ChatTemplateRendering {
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

    @Test func aTokenizerWithoutATemplateEngineRejectsAGivenTemplate() throws {
        #expect(throws: TokenizerError.self) {
            try PlainTokenizer().applyChatTemplate(
                messages: Self.messages, overridingTemplate: "{{ messages }}", tools: nil,
                additionalContext: nil)
        }
        #expect(
            try PlainTokenizer().applyChatTemplate(
                messages: Self.messages, overridingTemplate: nil, tools: nil,
                additionalContext: nil) == [0])
    }

    /// Declares DSML tool calls and a template of its own, like DeepSeek-V4.
    private struct BundledTemplateModel: ChatConventionsProviding {
        var toolCallFormat: ToolCallFormat? { .deepseekV4 }
        var chatTemplate: String? { "bundled" }
    }

    private static func checkpoint(_ files: [String: String]) throws -> URL {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appending(component: "chat-template-override-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (name, contents) in files {
            try contents.write(
                to: directory.appending(component: name), atomically: true, encoding: .utf8)
        }
        return directory
    }

    private static func tokenizerConfig(chatTemplate: String) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: ["chat_template": chatTemplate])
        return String(decoding: data, as: UTF8.self)
    }

    @Test func theModelTemplateReplacesAMissingOrToollessTemplate() throws {
        let model = BundledTemplateModel()

        let none = try Self.checkpoint([:])
        defer { try? FileManager.default.removeItem(at: none) }
        #expect(model.chatTemplate(replacingTemplateIn: none) == "bundled")

        let toolless = try Self.checkpoint([
            "tokenizer_config.json": try Self.tokenizerConfig(chatTemplate: "{{ messages }}")
        ])
        defer { try? FileManager.default.removeItem(at: toolless) }
        #expect(model.chatTemplate(replacingTemplateIn: toolless) == "bundled")
    }

    @Test func aCheckpointTemplateThatPromptsTheModelFormatIsKept() throws {
        let model = BundledTemplateModel()
        let dsml = "{%- set dsml_token = '｜DSML｜' -%}<{{ dsml_token }}tool_calls>"

        let config = try Self.checkpoint([
            "tokenizer_config.json": try Self.tokenizerConfig(chatTemplate: dsml)
        ])
        defer { try? FileManager.default.removeItem(at: config) }
        #expect(model.chatTemplate(replacingTemplateIn: config) == nil)

        let sidecar = try Self.checkpoint(["chat_template.jinja": dsml])
        defer { try? FileManager.default.removeItem(at: sidecar) }
        #expect(model.chatTemplate(replacingTemplateIn: sidecar) == nil)
    }

    @Test func aModelWithoutATemplateReplacesNothing() throws {
        struct PlainModel: ChatConventionsProviding {}
        let none = try Self.checkpoint([:])
        defer { try? FileManager.default.removeItem(at: none) }
        #expect(PlainModel().chatTemplate(replacingTemplateIn: none) == nil)
    }

    @Test func deepseekV4TemplateReadsThinkingMode() {
        let template = DeepseekV4ChatTemplate.jinja
        #expect(template.contains("thinking_mode == 'thinking'"))
        #expect(template.contains("<｜DSML｜") || template.contains("'｜DSML｜'"))
        #expect(!template.hasSuffix("\n"))
    }
}
