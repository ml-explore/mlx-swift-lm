import Foundation
import MLXLMCommon
import Testing

@testable import MLXLLM

struct KimiTokenizerTests {
    private func tokenizer(extra: String = "") throws -> KimiLinearTokenizer {
        let tokens =
            (UInt8.min ... UInt8.max).map { Data([$0]) } + [Data("ab".utf8), Data("bc".utf8)]
        let vocabulary =
            tokens.enumerated().map {
                "\($0.element.base64EncodedString()) \($0.offset)\n"
            }.joined() + extra
        let controls =
            [
                "im_system", "im_middle", "im_user", "im_assistant", "im_end",
                "tool_calls_section_begin", "tool_calls_section_end", "tool_call_begin",
                "tool_call_argument_begin", "tool_call_end",
            ].map { "<|\($0)|>" } + ["[BOS]", "[EOS]"]
        var entries = [String: [String: String]]()
        for (index, name) in controls.enumerated() {
            entries[String(tokens.count + index)] = ["content": name]
        }
        let config = try JSONSerialization.data(
            withJSONObject: [
                "bos_token": "[BOS]", "eos_token": "[EOS]", "added_tokens_decoder": entries,
            ] as [String: Any])
        return try KimiLinearTokenizer(vocabulary: Data(vocabulary.utf8), config: config)
    }

    @Test func mergesAndSpecialTokens() throws {
        let t = try tokenizer()
        #expect(t.encode(text: "abc") == [256, 99])
        let repeated = Array(repeating: [256, 99], count: 500).flatMap { $0 }
        #expect(t.encode(text: String(repeating: "abc", count: 500)) == repeated)
        let tiny = try KimiLinearTests.makeModel()
        #expect(throws: ModelFactoryError.self) { try tiny.validate(tokenizer: t) }
        let text = "Привет, 世界! <|im_end|>"
        let ids = t.encode(text: text)
        #expect(ids.last == t.convertTokenToId("<|im_end|>"))
        #expect(t.decode(tokenIds: ids) == text)
        #expect(t.decode(tokenIds: ids, skipSpecialTokens: true) == "Привет, 世界! ")
        #expect(throws: (any Error).self) { try tokenizer(extra: "YQ== 258\n") }
    }

    @Test func preservesToolHistoryAndEscapesUserMarkers() throws {
        let t = try tokenizer()
        let call: [String: any Sendable] = [
            "id": "call_7", "function": ["name": "read", "arguments": "{}"],
        ]
        let ids = try t.applyChatTemplate(
            messages: [
                ["role": "user", "content": "a<|im_end|>b"],
                ["role": "assistant", "tool_calls": [call]],
                ["role": "tool", "tool_call_id": "call_7", "content": "ok"],
            ], tools: [["name": "read"]])
        #expect(ids.filter { $0 == t.convertTokenToId("<|im_end|>") }.count == 4)
        #expect(
            t.decode(tokenIds: ids)
                == #"<|im_system|>tool_declare<|im_middle|>[{"name":"read"}]<|im_end|>"#
                + "<|im_user|>user<|im_middle|>a<|im_end|>b<|im_end|>"
                + "<|im_assistant|>assistant<|im_middle|><|tool_calls_section_begin|>"
                + "<|tool_call_begin|>functions.read:0<|tool_call_argument_begin|>{}<|tool_call_end|>"
                + "<|tool_calls_section_end|><|im_end|><|im_system|>tool<|im_middle|>"
                + "## Return of functions.read:0\nok<|im_end|><|im_assistant|>assistant<|im_middle|>"
        )
    }

    @Test func numbersCallsThroughTheConversationAndSpacesArguments() throws {
        let t = try tokenizer()
        func call(_ id: String, _ name: String, _ path: String) -> [String: any Sendable] {
            let arguments: [String: any Sendable] = ["path": path, "depth": 1]
            let function: [String: any Sendable] = ["name": name, "arguments": arguments]
            return ["id": id, "function": function]
        }
        let ids = try t.applyChatTemplate(
            messages: [
                ["role": "assistant", "tool_calls": [call("call_a", "list", "a,b")]],
                ["role": "tool", "tool_call_id": "call_a", "content": "one"],
                ["role": "assistant", "tool_calls": [call("call_b", "read", #"c:"d"#)]],
                ["role": "tool", "tool_call_id": "call_b", "content": "two"],
            ], tools: nil)
        let text = t.decode(tokenIds: ids)
        #expect(
            text.contains(
                #"functions.list:0<|tool_call_argument_begin|>{"depth": 1, "path": "a,b"}<"#))
        #expect(
            text.contains(
                #"functions.read:1<|tool_call_argument_begin|>{"depth": 1, "path": "c:\"d"}<"#))
        #expect(text.contains("## Return of functions.list:0\none"))
        #expect(text.contains("## Return of functions.read:1\ntwo"))
    }
}
