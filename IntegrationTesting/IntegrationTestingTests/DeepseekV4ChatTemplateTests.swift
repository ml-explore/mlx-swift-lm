// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Testing
import Tokenizers

private let deepseekV4Downloader: any Downloader = #hubDownloader()
private let deepseekV4TokenizerLoader: any TokenizerLoader = #huggingFaceTokenizerLoader()

/// swift-transformers renders ``DeepseekV4ChatTemplate`` exactly as Python's Jinja does.
///
/// The expected strings come from `tools/deepseek-v4-chat-template.py`, which renders
/// the same conversations (tool calls, tool results, thinking on and off) with jinja2
/// in the environment Hugging Face transformers uses and checks each against
/// DeepSeek's own encoder. Rendering goes through the tokenizer's
/// `applyChatTemplate(messages:chatTemplate:tools:additionalContext:)`, the path
/// `LLMModelFactory` uses, so whichever swift-jinja swift-transformers resolves is
/// the one tested.
struct DeepseekV4ChatTemplateTests {
    private struct Case {
        let name: String
        let context: [String: any Sendable]
        let expected: String
    }

    private static func fixture() throws -> (template: String, cases: [Case]) {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tools/deepseek-v4-chat-template.json")
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let fixture = try #require(object as? [String: Any])
        let template = try #require(fixture["template"] as? String)
        let cases = try #require(fixture["cases"] as? [[String: Any]]).map { entry in
            Case(
                name: try #require(entry["name"] as? String),
                context: try #require(sendable(entry["context"] as Any) as? [String: any Sendable]),
                expected: try #require(entry["expected"] as? String))
        }
        return (template, cases)
    }

    /// JSON as the Swift values a caller passes, with booleans kept apart from numbers.
    private static func sendable(_ value: Any) -> any Sendable {
        switch value {
        case let number as NSNumber where CFGetTypeID(number) == CFBooleanGetTypeID():
            return number.boolValue
        case let number as NSNumber:
            return number.intValue
        case let string as String:
            return string
        case let array as [Any]:
            return array.map(sendable)
        case let object as [String: Any]:
            return object.mapValues(sendable)
        default:
            return String(describing: value)
        }
    }

    private static func tokenizer() async throws -> any MLXLMCommon.Tokenizer {
        let directory = try await deepseekV4Downloader.download(
            id: "deepseek-ai/DeepSeek-V4-Flash",
            revision: "60d8d70770c6776ff598c94bb586a859a38244f1",
            matching: ["tokenizer.json", "tokenizer_config.json"],
            useLatest: false, progressHandler: { _ in })
        return try await deepseekV4TokenizerLoader.load(from: directory)
    }

    @Test func fixtureMatchesTheShippedTemplate() throws {
        #expect(try Self.fixture().template == DeepseekV4ChatTemplate.jinja)
    }

    @Test func swiftTransformersRendersWhatPythonJinjaRenders() async throws {
        let cases = try Self.fixture().cases
        #expect(cases.count >= 5)
        let tokenizer = try #require(
            try await Self.tokenizer() as? any MLXLMCommon.ChatTemplateRendering)
        for testCase in cases {
            var context = testCase.context
            let messages = try #require(
                context.removeValue(forKey: "messages") as? [[String: any Sendable]])
            let tools = context.removeValue(forKey: "tools") as? [[String: any Sendable]]
            // The tokenizer supplies these from tokenizer_config.json and its own argument.
            let bosToken = context.removeValue(forKey: "bos_token") as? String
            let addGenerationPrompt = context.removeValue(forKey: "add_generation_prompt") as? Bool
            #expect(bosToken == "<｜begin▁of▁sentence｜>")
            #expect(addGenerationPrompt == true)

            let rendered = try tokenizer.applyChatTemplate(
                messages: messages, chatTemplate: DeepseekV4ChatTemplate.jinja, tools: tools,
                additionalContext: context.isEmpty ? nil : context)
            #expect(
                rendered == tokenizer.encode(text: testCase.expected, addSpecialTokens: false),
                "\(testCase.name)")
            #expect(
                tokenizer.decode(tokenIds: rendered, skipSpecialTokens: false)
                    == testCase.expected, "\(testCase.name)")
        }
    }
}
