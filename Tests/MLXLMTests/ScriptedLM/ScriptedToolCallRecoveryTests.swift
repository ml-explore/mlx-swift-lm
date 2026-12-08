// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXLMCommon
import MLXScriptedLM
import Testing

struct TranscriptEditTests {

    @Test func `edits change the text in order`() {
        let text = "<tool_call>{}</tool_call>"
        #expect(Transcript.Edit.prefix("<think>\n").apply(to: text) == "<think>\n" + text)
        #expect(Transcript.Edit.suffix("!").apply(to: text) == text + "!")
        #expect(Transcript.Edit.remove("</tool_call>").apply(to: text) == "<tool_call>{}")
        #expect(
            Transcript.Edit.replace("{}", with: "{x}").apply(to: text)
                == "<tool_call>{x}</tool_call>")
        #expect(Transcript.Edit.truncateAfter("{").apply(to: text) == "<tool_call>{")
        #expect(Transcript.Edit.truncateBefore("{").apply(to: text) == "<tool_call>")
        #expect(Transcript.Edit.truncateAfter("missing").apply(to: text) == text)
        #expect(Transcript.Edit.dropLast(2).apply(to: text) == "<tool_call>{}</tool_cal")
        #expect(Transcript.Edit.rewrite("raw").apply(to: text) == "raw")
    }

    @Test func `edits and dialects round-trip through JSON`() throws {
        let json = #"""
            {
              "turns": [
                { "assistant": {
                    "tool_calls": [ { "name": "time", "arguments": { "when": "now" } } ],
                    "dialect": "gemma4",
                    "edits": [
                      { "prefix": "<think>\n" },
                      { "replace": "a", "with": "b" },
                      { "remove": "<tool_call|>" },
                      { "truncate_after": "x" },
                      { "truncate_before": "y" },
                      { "drop_last": 2 },
                      { "rewrite": "z" }
                    ]
                } }
              ]
            }
            """#
        let decoded = try JSONDecoder().decode(Transcript.self, from: Data(json.utf8))
        let expected = Transcript([
            .assistant(
                toolCalls: [Transcript.call("time", ["when": "now"])], dialect: .gemma4,
                edits: [
                    .prefix("<think>\n"), .replace("a", with: "b"), .remove("<tool_call|>"),
                    .truncateAfter("x"), .truncateBefore("y"), .dropLast(2), .rewrite("z"),
                ])
        ])
        #expect(decoded == expected)

        let data = try JSONEncoder().encode(expected)
        #expect(try JSONDecoder().decode(Transcript.self, from: data) == expected)
    }

    @Test func `a JSON dialect is the format's raw value`() throws {
        let json = #"{ "turns": [ { "assistant": { "text": "x", "dialect": "xml_function" } } ] }"#
        let decoded = try JSONDecoder().decode(Transcript.self, from: Data(json.utf8))
        #expect(decoded.assistantTurns.first?.dialect == .xmlFunction)
    }

    @Test func `an edited turn emits the edited text`() throws {
        let transcript = Transcript([
            .user("What time is it?"),
            .assistant(
                toolCalls: [Transcript.call("time", ["when": "now"])],
                edits: [.prefix("<think>\n"), .remove("</tool_call>")]),
        ])
        let tokenizer = ScriptedTokenizer(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: .json),
            specials: ["<think>", "</think>"])
        let script = try transcript.scripts(tokenizer: tokenizer)[0]

        #expect(script.last == tokenizer.eosTokenId)
        #expect(
            tokenizer.decode(tokenIds: Array(script.dropLast()), skipSpecialTokens: false)
                == "<think>\n<tool_call>\n{\"name\":\"time\",\"arguments\":{\"when\":\"now\"}}\n")
        #expect(script.first == tokenizer.convertTokenToId("<think>"))
    }

    @Test func `a dialect writes the calls in another format`() throws {
        let transcript = Transcript([
            .assistant(toolCalls: [Transcript.call("time", ["when": "now"])], dialect: .mistral)
        ])
        let tokenizer = ScriptedTokenizer(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: .json))
        let script = try transcript.scripts(tokenizer: tokenizer)[0]
        #expect(
            tokenizer.decode(tokenIds: Array(script.dropLast()), skipSpecialTokens: false)
                == #"[TOOL_CALLS]time[ARGS]{"when":"now"}"#)
    }

    @Test func `a dialect without a renderer throws`() {
        let transcript = Transcript([
            .assistant(toolCalls: [Transcript.call("time")], dialect: .gptOSS)
        ])
        let tokenizer = ScriptedTokenizer(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: .json))
        #expect(throws: TranscriptError.unsupportedDialect(.gptOSS)) {
            try transcript.scripts(tokenizer: tokenizer)
        }
    }
}

/// How the library handled one damaged tool call.
enum RecoveryOutcome: Equatable, Sendable {
    case dispatched
    case rejected(RejectedToolCall.Reason)
    /// No call and no rejection: the call text reached the response.
    case text
}

struct RecoveryCase: Sendable, CustomTestStringConvertible {
    let name: String
    var format: ToolCallFormat = .json
    var dialect: ToolCallFormat? = nil
    var edits: [Transcript.Edit] = []
    var policy: ToolCallRecoveryPolicy = .conservative
    var declared = true
    let expected: RecoveryOutcome

    var testDescription: String { "\(name) (\(policy))" }
}

@Suite(.serialized)
struct ScriptedToolCallRecoveryTests {

    static let call = Transcript.call("time", ["when": "now"])
    static let think: [Transcript.Edit] = [.prefix("<think>\n"), .suffix("\n</think>")]

    /// Each case is one damaged turn. Outcomes are the library's behavior on main.
    static let cases: [RecoveryCase] = [
        .init(name: "clean", expected: .dispatched),
        .init(name: "gemma4 dialect", dialect: .gemma4, expected: .dispatched),
        .init(name: "mistral dialect", dialect: .mistral, expected: .dispatched),
        .init(name: "xmlFunction dialect", dialect: .xmlFunction, expected: .dispatched),
        .init(
            name: "unframed qwen function", dialect: .xmlFunction,
            edits: [.remove("<tool_call>\n"), .remove("\n</tool_call>")], expected: .dispatched),
        .init(
            name: "gemma4 dialect without recovery", dialect: .gemma4, policy: .disabled,
            expected: .rejected(.malformedSyntax)),
        .init(name: "missing close tag", edits: [.remove("</tool_call>")], expected: .dispatched),
        .init(
            name: "dialect missing its close tag", dialect: .gemma4,
            edits: [.remove("<tool_call|>")], expected: .rejected(.incompleteOutput)),
        .init(
            name: "dialect missing its close tag", dialect: .gemma4,
            edits: [.remove("<tool_call|>")], policy: .permissive, expected: .dispatched),
        .init(
            name: "truncated", edits: [.truncateAfter("\"when\":")],
            expected: .rejected(.incompleteOutput)),
        .init(
            name: "malformed arguments", edits: [.replace("\"now\"", with: "now")],
            expected: .rejected(.malformedSyntax)),
        .init(
            name: "missing tool name", edits: [.replace("\"name\":\"time\",", with: "")],
            expected: .rejected(.missingToolName)),
        .init(name: "undeclared tool", declared: false, expected: .rejected(.undeclaredTool)),
        .init(name: "inside closed reasoning", edits: think, expected: .text),
        .init(
            name: "dialect inside closed reasoning", dialect: .gemma4, edits: think, expected: .text
        ),
        .init(
            name: "inside a code fence", edits: [.prefix("```\n"), .suffix("\n```")],
            expected: .text),
        .init(
            name: "prose before the call", edits: [.prefix("Let me check. ")], expected: .dispatched
        ),
        .init(
            name: "markerless declared args", dialect: .mistral, edits: [.remove("[TOOL_CALLS]")],
            expected: .text),
        .init(
            name: "markerless declared args", dialect: .mistral, edits: [.remove("[TOOL_CALLS]")],
            policy: .permissive, expected: .dispatched),
        .init(
            name: "bare JSON", edits: [.remove("<tool_call>\n"), .remove("\n</tool_call>")],
            expected: .dispatched),
        .init(
            name: "stringified arguments",
            edits: [.replace(#"{"when":"now"}"#, with: #""{\"when\":\"now\"}""#)],
            expected: .dispatched),
        .init(
            name: "multi-line payload",
            edits: [
                .replace(#"{"name":"time","#, with: "{\n  \"name\": \"time\",\n"),
                .replace(#""arguments":"#, with: "  \"arguments\": "),
                .replace("}}", with: "}\n}"),
            ], expected: .dispatched),
    ]

    static func outcome(of recoveryCase: RecoveryCase) async throws -> RecoveryOutcome {
        let transcript = Transcript([
            .user("What time is it?"),
            .assistant(
                toolCalls: [call], dialect: recoveryCase.dialect, edits: recoveryCase.edits),
        ])
        let tools =
            recoveryCase.declared
            ? nil : Transcript([.assistant(toolCalls: [Transcript.call("other")])]).inferredTools
        let scenario = try ScriptedScenario(
            transcript: transcript,
            template: MinimalChatTemplate(toolCallFormat: recoveryCase.format),
            tools: tools, specials: ["<think>", "</think>"]
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }

        var parameters = GenerateParameters(maxTokens: 96, temperature: 0)
        parameters.toolCallPolicy = ToolCallPolicy(recovery: recoveryCase.policy)
        let session = ChatSession(
            scenario.context, generateParameters: parameters, tools: scenario.tools)

        var calls: [ToolCall] = []
        var rejections: [RejectedToolCall] = []
        for try await item in session.streamDetails(to: "What time is it?", images: [], videos: [])
        {
            if let call = item.toolCall { calls.append(call) }
            if let rejection = item.rejectedToolCall { rejections.append(rejection) }
        }

        if let rejection = rejections.first, calls.isEmpty { return .rejected(rejection.reason) }
        if calls.count == 1, rejections.isEmpty {
            #expect(calls[0].function.name == "time")
            return .dispatched
        }
        #expect(calls.isEmpty && rejections.isEmpty, "calls: \(calls), rejections: \(rejections)")
        return .text
    }

    @Test(arguments: cases)
    func `damaged tool calls are recovered, rejected, or left as text`(
        recoveryCase: RecoveryCase
    ) async throws {
        #expect(try await Self.outcome(of: recoveryCase) == recoveryCase.expected)
    }

    /// PR #707: Qwen3 sometimes opens `<think>` and goes straight to a call without closing
    /// it. Remove `withKnownIssue` when that fix lands.
    @Test func `a call opening an unclosed reasoning span is dispatched`() async throws {
        await withKnownIssue("dispatching a call in an unclosed <think> needs #707") {
            let outcome = try await Self.outcome(
                of: .init(
                    name: "unclosed reasoning", edits: [.prefix("<think>\n")], expected: .dispatched
                ))
            #expect(outcome == .dispatched)
        }
    }

    @Test func `ChatSession dispatches a recovered call and continues the script`() async throws {
        let transcript = Transcript([
            .user("What time is it?"),
            .assistant(toolCalls: [Self.call], dialect: .gemma4),
            .tool("11:35am 11/1/2026"),
            .assistant("It is 11:35am."),
            .user("thanks"),
            .assistant("you are welcome."),
        ])
        let scenario = try ScriptedScenario(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: .json)
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
        let session = scenario.chatSession(
            generateParameters: GenerateParameters(maxTokens: 96, temperature: 0))

        #expect(try await session.respond(to: "What time is it?") == "It is 11:35am.")
        #expect(try await session.respond(to: "thanks") == "you are welcome.")
        #expect(scenario.toolDispatcher.isComplete)
    }

    @Test func `a rejected call fails the response`() async throws {
        let transcript = Transcript([
            .user("What time is it?"),
            .assistant(toolCalls: [Self.call], edits: [.truncateAfter("\"when\":")]),
        ])
        let scenario = try ScriptedScenario(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: .json)
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
        let session = scenario.chatSession(
            generateParameters: GenerateParameters(maxTokens: 96, temperature: 0))

        await #expect(throws: RejectedToolCallError.self) {
            try await session.respond(to: "What time is it?")
        }
        #expect(scenario.toolDispatcher.dispatches.isEmpty)
    }
}
