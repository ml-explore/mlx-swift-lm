// Copyright © 2026 Apple Inc.

import Foundation
import Jinja
import MLXLLM
import Testing

/// swift-jinja renders ``DeepseekV4ChatTemplate`` exactly as Python's Jinja does.
///
/// The expected strings come from `tools/deepseek-v4-chat-template.py`, which renders
/// the same conversations (tool calls, tool results, thinking on and off) with
/// jinja2 in the environment Hugging Face transformers uses. swift-transformers
/// renders chat templates with these same options.
struct DeepseekV4ChatTemplateTests {
    private struct Fixture: Decodable {
        struct Case: Decodable {
            let name: String
            let context: [String: Jinja.Value]
            let expected: String
        }

        let template: String
        let cases: [Case]
    }

    private static func fixture() throws -> Fixture {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tools/deepseek-v4-chat-template.json")
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    @Test func fixtureMatchesTheShippedTemplate() throws {
        #expect(try Self.fixture().template == DeepseekV4ChatTemplate.jinja)
    }

    @Test func swiftJinjaRendersWhatPythonJinjaRenders() throws {
        let fixture = try Self.fixture()
        #expect(fixture.cases.count >= 5)
        let template = try Jinja.Template(
            DeepseekV4ChatTemplate.jinja, with: .init(lstripBlocks: true, trimBlocks: true))
        for testCase in fixture.cases {
            let rendered = try template.render(testCase.context)
            #expect(rendered == testCase.expected, "\(testCase.name)")
        }
    }
}
