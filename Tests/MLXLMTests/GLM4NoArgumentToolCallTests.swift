// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// GLM-4.5 and later write a call without arguments as just the name between the tags.
@Suite("GLM4 tool calls without arguments")
struct GLM4NoArgumentToolCallTests {
    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": ["name": "get_time"] as [String: any Sendable],
        ]
    ]

    private func run(_ text: String, tools: [[String: any Sendable]]?) -> ToolCallProcessor {
        let processor = ToolCallProcessor(format: .glm4, tools: tools)
        _ = processor.processChunk(text)
        processor.processEOS()
        return processor
    }

    @Test("a bare name is a call with no arguments")
    func bareName() {
        let processor = run("<tool_call>get_time</tool_call>", tools: Self.tools)

        #expect(processor.toolCalls.map(\.function.name) == ["get_time"])
        #expect(processor.toolCalls.first?.function.arguments.isEmpty == true)
    }

    @Test("a bare name followed by a line break is a call with no arguments")
    func bareNameWithLineBreak() {
        let processor = run("<tool_call>get_time\n</tool_call>", tools: Self.tools)

        #expect(processor.toolCalls.map(\.function.name) == ["get_time"])
    }

    @Test("a bare name works when no tools are declared")
    func bareNameWithoutTools() {
        let processor = run("<tool_call>get_time</tool_call>", tools: nil)

        #expect(processor.toolCalls.map(\.function.name) == ["get_time"])
    }

    @Test("a bare name that is not a declared tool is not a call")
    func undeclaredName() {
        let processor = run("<tool_call>delete_all</tool_call>", tools: Self.tools)

        #expect(processor.toolCalls.isEmpty)
    }

    @Test(
        "JSON or code between the tags is not a name",
        arguments: [#"{"name":"get_time","arguments":{}}"#, "get_time()", #""get_time""#])
    func syntaxIsNotAName(text: String) {
        let processor = run("<tool_call>\(text)</tool_call>", tools: nil)

        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.count == 1)
    }

    @Test("free text between the tags is not a call")
    func freeText() {
        let processor = run("<tool_call>I will check the time</tool_call>", tools: nil)

        #expect(processor.toolCalls.isEmpty)
    }

    @Test("a call with arguments is unchanged")
    func callWithArguments() {
        let processor = run(
            "<tool_call>get_time<arg_key>zone</arg_key><arg_value>UTC</arg_value></tool_call>",
            tools: Self.tools)

        #expect(processor.toolCalls.map(\.function.name) == ["get_time"])
        #expect(processor.toolCalls.first?.function.arguments["zone"] == .string("UTC"))
    }
}
