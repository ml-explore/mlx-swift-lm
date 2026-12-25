// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@Suite("LFM2 tool names")
struct LFM2ToolNameTests {

    private static func calls(_ call: String, tools names: [String]) -> [ToolCall] {
        let tools: [[String: any Sendable]] = names.map { name in
            [
                "type": "function",
                "function": [
                    "name": name,
                    "parameters": [
                        "type": "object",
                        "properties": ["city": ["type": "string"] as [String: any Sendable]]
                            as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
        }
        let processor = ToolCallProcessor(format: .lfm2, tools: tools)
        _ = processor.processChunk("<|tool_call_start|>[\(call)]<|tool_call_end|>")
        processor.processEOS()
        return processor.toolCalls
    }

    @Test(
        "A declared name is kept whole",
        arguments: ["get-weather", "weather.get", "mcp__weather__get", "a/b"])
    func declaredName(name: String) {
        let calls = Self.calls("\(name)(city='75001')", tools: [name])

        #expect(calls.map(\.function.name) == [name])
        // A string only because the schema of this tool says so.
        #expect(calls.first?.function.arguments["city"] == .string("75001"))
    }

    @Test("The longest declared name wins")
    func longestName() {
        let calls = Self.calls("get-weather(city='Paris')", tools: ["weather", "get-weather"])

        #expect(calls.map(\.function.name) == ["get-weather"])
    }

    @Test("A qualifier before a declared name is still skipped")
    func qualifier() {
        let calls = Self.calls("functions.weather(city='Paris')", tools: ["weather"])

        #expect(calls.map(\.function.name) == ["weather"])
    }

    @Test("A declared name at the end of another identifier does not match")
    func partOfIdentifier() {
        let parser = PythonicToolCallParser()
        let tools: [[String: any Sendable]] = [
            ["function": ["name": "weather"] as [String: any Sendable]]
        ]

        let call = parser.parse(content: "get_weather(city='Paris')", tools: tools)

        #expect(call?.function.name == "get_weather")
    }
}
