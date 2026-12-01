// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// DSML tool calls as DeepSeek-V4 writes them (`encoding/encoding_dsv4.py` in
/// deepseek-ai/DeepSeek-V4-Flash). The bars in the markers are U+FF5C.
@Suite("DeepSeek-V4 DSML tool calls")
struct DeepSeekV4ToolCallTests {

    private static let tools: [[String: any Sendable]] = [
        [
            "type": "function",
            "function": [
                "name": "get_weather",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "city": ["type": "string"] as [String: any Sendable],
                        "days": ["type": "integer"] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ],
        [
            "type": "function",
            "function": [
                "name": "search",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "query": ["type": "string"] as [String: any Sendable],
                        "filter": ["type": "object"] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ],
    ]

    private static let weatherCall = """
        <｜DSML｜tool_calls>
        <｜DSML｜invoke name="get_weather">
        <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
        <｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
        </｜DSML｜invoke>
        </｜DSML｜tool_calls>
        """

    private static let twoCalls = """
        <｜DSML｜tool_calls>
        <｜DSML｜invoke name="get_weather">
        <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
        </｜DSML｜invoke>
        <｜DSML｜invoke name="search">
        <｜DSML｜parameter name="query" string="true">museums</｜DSML｜parameter>
        </｜DSML｜invoke>
        </｜DSML｜tool_calls>
        """

    private func chunks(_ text: String, size: Int) -> [String] {
        var result: [String] = []
        var index = text.startIndex
        while index < text.endIndex {
            let end = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
            result.append(String(text[index ..< end]))
            index = end
        }
        return result
    }

    private func expectWeather(_ call: ToolCall?) {
        #expect(call?.function.name == "get_weather")
        #expect(call?.function.arguments["city"] == .string("Paris"))
        #expect(call?.function.arguments["days"] == .int(3))
    }

    // MARK: - Parser

    @Test func `the parser reads a complete call`() throws {
        let parser = ToolCallFormat.deepseekV4.createParser()
        #expect(parser.startTag == "<｜DSML｜tool_calls>")
        #expect(parser.endTag == "</｜DSML｜tool_calls>")
        let calls = parser.parseFrame(content: Self.weatherCall, tools: Self.tools)
        #expect(calls.count == 1)
        expectWeather(calls.first)
    }

    @Test func `a string parameter is the raw text`() throws {
        let content = """
            <｜DSML｜tool_calls>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">  42
            {"not": "json"}</｜DSML｜parameter>
            </｜DSML｜invoke>
            </｜DSML｜tool_calls>
            """
        let call = try #require(DeepSeekV4ToolCallParser().parse(content: content, tools: nil))
        #expect(call.function.arguments["query"] == .string("  42\n{\"not\": \"json\"}"))
    }

    @Test func `a non-string parameter is JSON, nested values included`() throws {
        let content = """
            <｜DSML｜tool_calls>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">museums</｜DSML｜parameter>
            <｜DSML｜parameter name="filter" string="false">{"tags": ["art", "free"], "range": {"min": 1, "max": 2.5}, "open": true, "note": null}</｜DSML｜parameter>
            </｜DSML｜invoke>
            </｜DSML｜tool_calls>
            """
        let call = try #require(
            DeepSeekV4ToolCallParser().parse(content: content, tools: Self.tools))
        #expect(
            call.function.arguments["filter"]
                == .object([
                    "tags": .array([.string("art"), .string("free")]),
                    "range": .object(["min": .int(1), "max": .double(2.5)]),
                    "open": .bool(true),
                    "note": .null,
                ]))
        #expect(call.function.arguments["query"] == .string("museums"))
    }

    @Test func `a repeated parameter or stray text makes the block malformed`() {
        let parser = DeepSeekV4ToolCallParser()
        let repeated = """
            <｜DSML｜tool_calls>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">a</｜DSML｜parameter>
            <｜DSML｜parameter name="query" string="true">b</｜DSML｜parameter>
            </｜DSML｜invoke>
            </｜DSML｜tool_calls>
            """
        #expect(parser.parseFrame(content: repeated, tools: nil).isEmpty)
        let stray = Self.twoCalls.replacingOccurrences(
            of: "</｜DSML｜invoke>\n<｜DSML｜invoke name=\"search\">",
            with: "</｜DSML｜invoke>\nthen\n<｜DSML｜invoke name=\"search\">")
        #expect(parser.parseFrame(content: stray, tools: nil).isEmpty)
    }

    @Test func `an invoke closes only between parameters`() throws {
        let parser = DeepSeekV4ToolCallParser()
        let content = """
            <｜DSML｜tool_calls>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">a</｜DSML｜invoke>b</｜DSML｜parameter>
            </｜DSML｜invoke>
            </｜DSML｜tool_calls>
            """
        let calls = parser.parseFrame(content: content, tools: nil)
        #expect(calls.count == 1)
        #expect(calls.first?.function.arguments["query"] == .string("a</｜DSML｜invoke>b"))
    }

    @Test func `a truncated invoke rejects the whole block`() {
        let parser = DeepSeekV4ToolCallParser()
        let truncated = """
            <｜DSML｜tool_calls>
            <｜DSML｜invoke name="get_weather">
            <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
            </｜DSML｜invoke>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">museums</｜DSML｜parameter>
            </｜DSML｜tool_calls>
            """
        #expect(parser.parseFrame(content: truncated, tools: nil).isEmpty)
    }

    // MARK: - Processor

    @Test func `a complete call is extracted and nothing leaks`() throws {
        let processor = ToolCallProcessor(format: .deepseekV4, tools: Self.tools)
        let visible = processor.processChunk("Checking.\n\n" + Self.weatherCall)
        processor.processEOS()
        #expect(visible == "Checking.\n\n")
        #expect(processor.toolCalls.count == 1)
        expectWeather(processor.toolCalls.first)
        #expect(processor.rejectedToolCalls.isEmpty)
    }

    @Test(arguments: [1, 2, 3, 5, 8])
    func `a streamed call is extracted from any chunking`(size: Int) throws {
        for tools in [Self.tools, nil] as [[[String: any Sendable]]?] {
            let processor = ToolCallProcessor(format: .deepseekV4, tools: tools)
            var visible = ""
            for chunk in chunks("Checking.\n\n" + Self.weatherCall + "\nDone.", size: size) {
                visible += processor.processChunk(chunk) ?? ""
            }
            visible += processor.processEOS(returnBufferedText: true) ?? ""
            #expect(processor.toolCalls.count == 1, "size \(size)")
            expectWeather(processor.toolCalls.first)
            #expect(visible == "Checking.\n\n\nDone.", "size \(size)")
            #expect(!visible.contains("DSML"))
        }
    }

    @Test func `two calls in one block are both extracted in order`() throws {
        for size in [1, 4, Self.twoCalls.count] {
            let processor = ToolCallProcessor(format: .deepseekV4, tools: Self.tools)
            for chunk in chunks(Self.twoCalls, size: size) {
                _ = processor.processChunk(chunk)
            }
            processor.processEOS()
            #expect(processor.toolCalls.map(\.function.name) == ["get_weather", "search"])
            #expect(processor.toolCalls.last?.function.arguments["query"] == .string("museums"))
        }
    }

    // MARK: - Missing opening marker (vllm-project/vllm#48931)

    @Test func `an invoke without the block opener is recovered`() throws {
        // vLLM's reproduction, byte for byte apart from the tool and its argument.
        let text =
            #"<｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"#
        for size in [1, 3, text.count] {
            let processor = ToolCallProcessor(format: .deepseekV4, tools: Self.tools)
            var visible = ""
            for chunk in chunks("Let me look.\n" + text + "\nDone.", size: size) {
                visible += processor.processChunk(chunk) ?? ""
            }
            visible += processor.processEOS(returnBufferedText: true) ?? ""

            #expect(processor.toolCalls.count == 1, "size \(size)")
            #expect(processor.toolCalls.first?.function.name == "get_weather")
            #expect(processor.toolCalls.first?.function.arguments["city"] == .string("Paris"))
            #expect(visible == "Let me look.\n\nDone.", "size \(size)")
            #expect(processor.rejectedToolCalls.isEmpty)
            #expect(processor.recoveryEvents.map(\.dialect) == [.dsmlInvoke])
            #expect(processor.recoveryEvents.map(\.repair) == [.missingOuterOpen])
        }
    }

    @Test func `orphan invokes at the end of generation are recovered`() throws {
        let text = """
            <｜DSML｜invoke name="get_weather">
            <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
            </｜DSML｜invoke>
            <｜DSML｜invoke name="search">
            <｜DSML｜parameter name="query" string="true">museums</｜DSML｜parameter>
            </｜DSML｜invoke>

            """
        let processor = ToolCallProcessor(format: .deepseekV4, tools: Self.tools)
        for chunk in chunks(text, size: 2) {
            #expect(processor.processChunk(chunk).map { $0.contains("DSML") } != true)
        }
        processor.processEOS()
        #expect(processor.toolCalls.map(\.function.name) == ["get_weather", "search"])
        #expect(processor.recoveryEvents.count == 2)
    }

    @Test func `an orphan invoke is not recovered for another format or without tools`() {
        let text =
            #"<｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter></｜DSML｜invoke>"#
        let other = ToolCallProcessor(format: .json, tools: Self.tools)
        _ = other.processChunk(text)
        other.processEOS()
        #expect(other.toolCalls.isEmpty)

        let undeclared = ToolCallProcessor(format: .deepseekV4)
        _ = undeclared.processChunk(text)
        undeclared.processEOS()
        #expect(undeclared.toolCalls.isEmpty)
    }

    @Test func `an orphan invoke of an undeclared tool is rejected, not executed`() {
        let text =
            #"<｜DSML｜invoke name="rm_rf"><｜DSML｜parameter name="path" string="true">/</｜DSML｜parameter></｜DSML｜invoke> ok"#
        let processor = ToolCallProcessor(format: .deepseekV4, tools: Self.tools)
        let visible = processor.processChunk(text) ?? ""
        processor.processEOS()
        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.first?.toolName == "rm_rf")
        #expect(!visible.contains("DSML"))
    }

    @Test func `deepseek_v4 is a serializable format`() {
        #expect(ToolCallFormat.deepseekV4.rawValue == "deepseek_v4")
        #expect(ToolCallFormat(rawValue: "deepseek_v4") == .deepseekV4)
    }
}
