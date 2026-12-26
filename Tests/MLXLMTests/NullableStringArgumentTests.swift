// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

/// Arguments that a tool declares as a string or null.
struct NullableStringArgumentTests {

    enum Dialect: String, CaseIterable {
        case qwen, miniMax, miniCPM, glm, gemma4

        var format: ToolCallFormat {
            switch self {
            case .qwen: .xmlFunction
            case .miniMax: .minimaxM2
            case .miniCPM: .miniCPM5
            case .glm: .glm4
            case .gemma4: .gemma4
            }
        }

        /// A call of `read` whose argument `path` has this text. Gemma marks strings.
        func call(_ text: String, isString: Bool = false) -> String {
            switch self {
            case .qwen:
                """
                <tool_call>
                <function=read>
                <parameter=path>
                \(text)
                </parameter>
                </function>
                </tool_call>
                """
            case .miniMax:
                """
                <minimax:tool_call>
                <invoke name="read">
                <parameter name="path">\(text)</parameter>
                </invoke>
                </minimax:tool_call>
                """
            case .miniCPM:
                "<function name=\"read\"><param name=\"path\">\(text)</param></function>"
            case .glm:
                "<tool_call>read<arg_key>path</arg_key><arg_value>\(text)</arg_value></tool_call>"
            case .gemma4:
                "<|tool_call>call:read{path:"
                    + (isString ? "<|\"|>\(text)<|\"|>" : text) + "}<tool_call|>"
            }
        }
    }

    private static let nullable: [[String: any Sendable]] = [
        ["type": ["string", "null"]],
        ["anyOf": [["type": "string"], ["type": "null"]] as [[String: any Sendable]]],
        ["$ref": "#/$defs/text"],
    ]

    private static func path(
        _ dialect: Dialect, _ text: String, schema: [String: any Sendable]
    ) -> JSONValue? {
        let parameters: [String: any Sendable] = [
            "type": "object", "properties": ["path": schema],
            "$defs": ["text": ["type": ["string", "null"]] as [String: any Sendable]],
        ]
        let function: [String: any Sendable] = ["name": "read", "parameters": parameters]
        let processor = ToolCallProcessor(
            format: dialect.format, tools: [["type": "function", "function": function]])
        _ = processor.processChunk(text)
        processor.processEOS()
        return processor.toolCalls.first?.function.arguments["path"]
    }

    @Test(arguments: Dialect.allCases)
    func `null is null`(dialect: Dialect) {
        for schema in Self.nullable.prefix(2) {
            #expect(Self.path(dialect, dialect.call("null"), schema: schema) == .null)
        }
    }

    @Test(arguments: Dialect.allCases)
    func `null is null for a type from the definitions`(dialect: Dialect) {
        #expect(Self.path(dialect, dialect.call("null"), schema: Self.nullable[2]) == .null)
    }

    @Test(arguments: Dialect.allCases)
    func `null is null next to a string and a number`(dialect: Dialect) {
        let schema: [String: any Sendable] = ["type": ["string", "integer", "null"]]
        #expect(Self.path(dialect, dialect.call("null"), schema: schema) == .null)
        let text = Self.path(dialect, dialect.call("notes.txt", isString: true), schema: schema)
        #expect(text == .string("notes.txt"))
    }

    @Test(arguments: Dialect.allCases)
    func `null is null for a nullable string`(dialect: Dialect) {
        let schema: [String: any Sendable] = ["type": "string", "nullable": true]
        #expect(Self.path(dialect, dialect.call("null"), schema: schema) == .null)
        let text = Self.path(dialect, dialect.call("notes.txt", isString: true), schema: schema)
        #expect(text == .string("notes.txt"))
    }

    @Test(
        arguments: Dialect.allCases,
        ["{\"a\": 1}", "[1, 2]", "12", "true", "None", "nullable", "NULL", "Null"])
    func `other text stays text`(dialect: Dialect, text: String) {
        for schema in Self.nullable.prefix(2) {
            #expect(
                Self.path(dialect, dialect.call(text, isString: true), schema: schema)
                    == .string(text))
        }
    }

    @Test(arguments: Dialect.allCases)
    func `null stays text for a plain string`(dialect: Dialect) {
        let call = dialect.call("null", isString: true)
        #expect(Self.path(dialect, call, schema: ["type": "string"]) == .string("null"))
    }

    @Test func `marked null stays text`() {
        #expect(
            Self.path(
                .gemma4, Dialect.gemma4.call("null", isString: true), schema: Self.nullable[0])
                == .string("null"))
        #expect(
            Self.path(
                .miniCPM, Dialect.miniCPM.call("<![CDATA[null]]>"), schema: Self.nullable[0])
                == .string("null"))
    }
}
