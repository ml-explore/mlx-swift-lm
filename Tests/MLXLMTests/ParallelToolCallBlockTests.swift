// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

struct ParallelToolCallBlockTests {
    private let miniMaxTwoCalls = """
        <minimax:tool_call>
        <invoke name="get_weather"><parameter name="city">Paris</parameter></invoke>
        <invoke name="get_time"></invoke>
        </minimax:tool_call>
        """

    private let kimiTwoCalls =
        "<|tool_calls_section_begin|>"
        + "<|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{\"q\":\"a\"}<|tool_call_end|>"
        + "<|tool_call_begin|>functions.lookup:1<|tool_call_argument_begin|>{\"q\":\"b\"}<|tool_call_end|>"
        + "<|tool_calls_section_end|>"

    private func feed(_ text: String, format: ToolCallFormat, pieceSize: Int) -> [ToolCall] {
        let processor = ToolCallProcessor(format: format)
        var rest = Substring(text)
        while !rest.isEmpty {
            let piece = rest.prefix(pieceSize)
            rest = rest.dropFirst(piece.count)
            _ = processor.processChunk(String(piece))
        }
        processor.processEOS()
        return processor.toolCalls
    }

    @Test("both invokes of one MiniMax block arrive in a single chunk")
    func miniMaxBothInvokes() {
        let calls = feed(miniMaxTwoCalls, format: .minimaxM2, pieceSize: 10_000)

        #expect(calls.map(\.function.name) == ["get_weather", "get_time"])
        #expect(calls.first?.function.arguments["city"] == .string("Paris"))
    }

    @Test("both invokes of one MiniMax block arrive while streaming")
    func miniMaxBothInvokesWhileStreaming() {
        let calls = feed(miniMaxTwoCalls, format: .minimaxM2, pieceSize: 7)

        #expect(calls.map(\.function.name) == ["get_weather", "get_time"])
    }

    @Test("a MiniMax block with one invoke still yields one call")
    func miniMaxSingleInvoke() {
        let text =
            "<minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Paris</parameter></invoke></minimax:tool_call>"
        let calls = feed(text, format: .minimaxM2, pieceSize: 10_000)

        #expect(calls.map(\.function.name) == ["get_weather"])
        #expect(calls.first?.function.arguments["city"] == .string("Paris"))
    }

    @Test("both calls of one Kimi section arrive in a single chunk")
    func kimiBothCalls() {
        let calls = feed(kimiTwoCalls, format: .kimiK2, pieceSize: 10_000)

        #expect(calls.map(\.function.name) == ["lookup", "lookup"])
        #expect(calls.map { $0.function.arguments["q"] } == [.string("a"), .string("b")])
    }

    @Test("both calls of one Kimi section arrive while streaming")
    func kimiBothCallsWhileStreaming() {
        let calls = feed(kimiTwoCalls, format: .kimiK2, pieceSize: 7)

        #expect(calls.map { $0.function.arguments["q"] } == [.string("a"), .string("b")])
    }

    @Test("a Kimi section with one call still yields one call")
    func kimiSingleCall() {
        let text =
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{\"q\":\"a\"}<|tool_call_end|><|tool_calls_section_end|>"
        let calls = feed(text, format: .kimiK2, pieceSize: 10_000)

        #expect(calls.map(\.function.name) == ["lookup"])
        #expect(calls.first?.function.arguments["q"] == .string("a"))
    }

    @Test("a MiniMax block cut off before its closing tag keeps every invoke")
    func miniMaxBlockWithoutClosingTag() {
        let text = String(miniMaxTwoCalls.dropLast("</minimax:tool_call>".count))
        let calls = feed(text, format: .minimaxM2, pieceSize: 10_000)

        #expect(calls.map(\.function.name) == ["get_weather", "get_time"])
    }

    @Test("a Kimi section cut off before its closing tag keeps every call")
    func kimiSectionWithoutClosingTag() {
        let text = String(kimiTwoCalls.dropLast("<|tool_calls_section_end|>".count))
        let calls = feed(text, format: .kimiK2, pieceSize: 10_000)

        #expect(calls.map { $0.function.arguments["q"] } == [.string("a"), .string("b")])
    }

    @Test("a Kimi section with an unreadable call is rejected as a whole")
    func kimiSectionWithUnreadableCall() {
        let text =
            "<|tool_calls_section_begin|>"
            + "<|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{\"q\":<|tool_call_end|>"
            + "<|tool_call_begin|>functions.lookup:1<|tool_call_argument_begin|>{\"q\":\"b\"}<|tool_call_end|>"
            + "<|tool_calls_section_end|>"
        let processor = ToolCallProcessor(format: .kimiK2)
        _ = processor.processChunk(text)
        processor.processEOS()

        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.count == 1)
    }
}
