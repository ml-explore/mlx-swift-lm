// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

struct MiniMaxM2ValueWhitespaceTests {

    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "edit",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "old_text": ["type": "string"] as [String: any Sendable],
                        "count": ["type": "integer"] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    ]

    private func argument(_ name: String, written value: String) throws -> JSONValue? {
        let content =
            "<minimax:tool_call>\n<invoke name=\"edit\"><parameter name=\"\(name)\">\(value)"
            + "</parameter>\n</invoke>\n</minimax:tool_call>"
        let call = try #require(
            MiniMaxM2ToolCallParser().parse(content: content, tools: Self.tools))
        return call.function.arguments[name]
    }

    @Test(arguments: [
        "    return total\n        + tax", "\treturn total", "key: value  ", "  ",
    ])
    func `a value keeps the spaces around it`(value: String) throws {
        #expect(try argument("old_text", written: value) == .string(value))
        #expect(try argument("old_text", written: "\n\(value)\n") == .string(value))
    }

    @Test func `spaces around a number do not matter`() throws {
        #expect(try argument("count", written: " 3 ") == .int(3))
        #expect(try argument("count", written: "\n3\n") == .int(3))
    }
}
