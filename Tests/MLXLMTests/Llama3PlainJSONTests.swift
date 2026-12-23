// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@Suite("Llama 3 tool call parser leaves plain JSON alone")
struct Llama3PlainJSONTests {

    private let record = #"{"name":"Alice","age":30}"#

    private func weatherTool() -> [[String: any Sendable]] {
        [["function": ["name": "get_weather"] as [String: any Sendable]]]
    }

    @Test("A JSON object with a name is not a call without parameters")
    func objectWithoutParametersIsNotACall() {
        let parser = Llama3ToolCallParser()
        #expect(parser.parse(content: record, tools: nil) == nil)
        #expect(parser.parseEOS(record, tools: nil).isEmpty)
        #expect(parser.parseEOS("[\(record)]", tools: nil).isEmpty)
    }

    @Test("A call with empty parameters is still a call")
    func emptyParametersAreStillACall() throws {
        let parser = Llama3ToolCallParser()
        let call = try #require(
            parser.parse(content: #"{"name":"get_time","parameters":{}}"#, tools: nil))
        #expect(call.function.name == "get_time")
        #expect(call.function.arguments.isEmpty)

        let calls = parser.parseEOS(#"{"name":"get_time","arguments":{}}"#, tools: nil)
        #expect(calls.map(\.function.name) == ["get_time"])
    }

    @Test("A declared tool without arguments is still a call")
    func declaredToolWithoutArgumentsIsACall() throws {
        let parser = Llama3ToolCallParser()
        let content = #"{"name":"get_weather"}"#
        let call = try #require(parser.parse(content: content, tools: weatherTool()))
        #expect(call.function.name == "get_weather")
        #expect(call.function.arguments.isEmpty)
        #expect(parser.parseEOS(content, tools: weatherTool()).count == 1)
        #expect(parser.parse(content: content, tools: nil) == nil)
        #expect(parser.parse(content: #"{"name":"other"}"#, tools: weatherTool()) == nil)
    }

    @Test(
        "A JSON answer stays text through the processor",
        arguments: [false, true])
    func jsonAnswerStaysText(declaresTools: Bool) {
        let processor = ToolCallProcessor(
            format: .llama3, tools: declaresTools ? weatherTool() : nil)
        var text = ""
        for chunk in [#"{"name":"Ali"#, #"ce","age":30}"#] {
            text += processor.processChunk(chunk) ?? ""
        }
        text += processor.processEOS(returnBufferedText: true) ?? ""

        #expect(processor.toolCalls.isEmpty)
        #expect(text == record)
    }
}
