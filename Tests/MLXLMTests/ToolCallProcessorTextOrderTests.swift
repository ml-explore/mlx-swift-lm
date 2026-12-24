// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXLMCommon

@Suite("Text order around a held brace")
struct ToolCallProcessorTextOrderTests {
    private static let tools: [[String: any Sendable]] = [
        ["function": ["name": "weather"] as [String: any Sendable]]
    ]

    /// The whole text, every split into two chunks, and one character at a time.
    private func chunkings(of text: String) -> [[String]] {
        let characters = Array(text)
        let pairs = (1 ..< characters.count).map {
            [String(characters[..<$0]), String(characters[$0...])]
        }
        return [[text]] + pairs + [characters.map(String.init)]
    }

    /// Outputs in source order, with neighbouring response pieces joined.
    private func outputs(_ chunks: [String], format: ToolCallFormat) -> [String] {
        let processor = ToolCallProcessor(format: format, tools: Self.tools)
        var outputs = chunks.flatMap { processor.processChunkOutputs($0) }
        outputs += processor.processEOSOutputs()

        var joined: [String] = []
        var text = ""
        for output in outputs {
            switch output {
            case .response(let piece):
                text += piece
            case .toolCall(let call):
                joined += [text, "call: \(call.function.name)"]
                text = ""
            case .rejectedToolCall:
                joined += [text, "rejected"]
                text = ""
            }
        }
        return joined + [text]
    }

    @Test(
        "Text after a held brace does not overtake it",
        arguments: [
            "<div className={`btn ${kind}`}>ok</div>\n",
            "Use {`hi`} in JSX.\n",
            "const set = {`a`, `b`};\n",
            "Send {\"name\": name} to it.\n",
            "{ <think>why</think> } done",
            "Type {\n```\nx\n```\n}\n",
            "Vec<`T`>\n",
        ])
    func textKeepsItsOrder(_ text: String) {
        for format in [ToolCallFormat.json, .llama3] {
            for chunks in chunkings(of: text) {
                #expect(outputs(chunks, format: format) == [text], "\(format) \(chunks)")
            }
        }
    }

    @Test(
        "A broken call held when the lexer sets text apart is still rejected",
        arguments: [
            (ToolCallFormat.json, "a <tool_cal", "a "),
            (ToolCallFormat.llama3, "{ {\"name\":\"weather\",\"parameters\":{}} ", ""),
        ])
    func brokenCallIsRejectedInPlace(_ format: ToolCallFormat, _ broken: String, _ before: String) {
        for chunks in chunkings(of: broken + "`x`") {
            #expect(outputs(chunks, format: format) == [before, "rejected", "`x`"], "\(chunks)")
        }
    }

    @Test("A brace stays ahead of the call that follows it")
    func braceBeforeRecoveredCall() {
        let text = "a { <function=weather><parameter=city>Paris</parameter></function> b"
        for chunks in chunkings(of: text) {
            #expect(
                outputs(chunks, format: .json) == ["a { ", "call: weather", " b"], "\(chunks)")
        }
    }
}
