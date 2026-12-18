// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXLMCommon
import MLXScriptedLM
import Testing

/// Canonical JSON for comparing arguments, so `2` and `2.0` compare equal.
private func canonical(_ call: ToolCall) -> String {
    let data = try! JSONSerialization.data(
        withJSONObject: call.function.arguments.mapValues(\.anyValue), options: [.sortedKeys])
    return call.function.name + String(decoding: data, as: UTF8.self)
}

struct ScriptedToolCallRendererTests {

    static let call = Transcript.call(
        "time", ["when": "now", "offset": 2, "precise": true, "scale": 1.5, "tags": ["a", "b"]])

    static let tools = try! Transcript([.assistant(toolCalls: [call])]).inferredTools

    @Test(arguments: ScriptedToolCallRenderer.supportedFormats)
    func `the library parser reads the rendered call back`(format: ToolCallFormat) throws {
        let renderer = try #require(ScriptedToolCallRenderer(format: format))
        let text = try renderer.render(Self.call)

        let processor = ToolCallProcessor(format: format, tools: Self.tools)
        let leaked = processor.processChunk(text) ?? ""
        processor.processEOS()

        #expect(leaked.isEmpty)
        #expect(processor.toolCalls.map(canonical) == [canonical(Self.call)])
    }

    @Test(arguments: ScriptedToolCallRenderer.supportedFormats)
    func `null arguments read back as null`(format: ToolCallFormat) throws {
        let calls = [
            Transcript.call("f", ["z": NSNull(), "n": NSNull()]),
            Transcript.call("f", ["z": NSNull(), "n": 2]),
        ]
        let tools = try Transcript([.assistant(toolCalls: calls)]).inferredTools
        let renderer = try #require(ScriptedToolCallRenderer(format: format))

        for call in calls {
            let processor = ToolCallProcessor(format: format, tools: tools)
            let leaked = processor.processChunk(try renderer.render(call)) ?? ""
            processor.processEOS()

            #expect(leaked.isEmpty)
            #expect(processor.toolCalls.map(canonical) == [canonical(call)])
        }
    }

    @Test func `rendering is deterministic and sorts keys`() throws {
        let renderer = try #require(ScriptedToolCallRenderer(format: .xmlFunction))
        let text = try renderer.render(Transcript.call("f", ["b": 1, "a": "x"]))
        #expect(
            text
                == "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n"
                + "<parameter=b>\n1\n</parameter>\n</function>\n</tool_call>")
        #expect(try renderer.render(Transcript.call("f", ["b": 1, "a": "x"])) == text)
    }

    @Test func `gemma4 writes nested values in its own dialect`() throws {
        let renderer = try #require(ScriptedToolCallRenderer(format: .gemma4))
        let call = Transcript.call(
            "f",
            [
                "where": ["city": "Paris", "near": ["a", 1] as [any Sendable]]
                    as [String: any Sendable],
                "n": 2, "ok": true,
            ])
        let q = "<|\"|>"
        #expect(
            try renderer.render(call)
                == "<|tool_call>call:f{n:2,ok:true,where:{city:\(q)Paris\(q),near:[\(q)a\(q),1]}}"
                + "<tool_call|>")
    }

    @Test(arguments: [true, false])
    func `the gemma4 parser reads nested values back`(declared: Bool) throws {
        let call = Transcript.call(
            "f",
            ["where": ["city": "Paris, France", "tags": ["a", "b"]] as [String: any Sendable]])
        let renderer = try #require(ScriptedToolCallRenderer(format: .gemma4))
        let tools = declared ? try Transcript([.assistant(toolCalls: [call])]).inferredTools : nil

        let processor = ToolCallProcessor(format: .gemma4, tools: tools)
        let leaked = processor.processChunk(try renderer.render(call)) ?? ""
        processor.processEOS()

        #expect(leaked.isEmpty)
        #expect(processor.toolCalls.map(canonical) == [canonical(call)])
    }

    @Test func `formats without a renderer are rejected`() {
        #expect(ScriptedToolCallRenderer(format: .gptOSS) == nil)
    }

    @Test func `the template renders history tool calls in its format`() throws {
        let template = MinimalChatTemplate(toolCallFormat: .gemma4)
        #expect(template.specialTokens.contains("<|tool_call>"))
        #expect(template.toolCallFormat == .gemma4)

        let message = DefaultMessageGenerator().generate(
            message: .assistant("", toolCalls: [Transcript.call("time", ["when": "now"])]))
        let segments = try template.render(
            messages: [message], tools: nil, additionalContext: ["add_generation_prompt": false])
        #expect(
            segments == [
                "<|assistant|>", "<|tool_call>call:time{when:<|\"|>now<|\"|>}<tool_call|>",
                "<|end|>",
            ])
    }
}

struct TranscriptToolCallTests {

    static let transcript = Transcript([
        .user("What time is it?"),
        .assistant(toolCalls: [Transcript.call("time", ["when": "now"])]),
        .tool("11:35am 11/1/2026"),
        .assistant("It is 11:35am."),
    ])

    static let json = #"""
        {
          "turns": [
            { "user": "What time is it?" },
            { "assistant": { "tool_calls": [ { "name": "time", "arguments": { "when": "now" } } ] } },
            { "tool": "11:35am 11/1/2026" },
            { "assistant": "It is 11:35am." }
          ]
        }
        """#

    @Test func `decodes tool calls and results from JSON`() throws {
        let decoded = try JSONDecoder().decode(Transcript.self, from: Data(Self.json.utf8))
        #expect(decoded == Self.transcript)
    }

    @Test func `round-trips tool calls through JSON`() throws {
        let transcript = Transcript([
            .assistant("checking", toolCalls: [Transcript.call("time", ["when": "now"], id: "1")]),
            .tool("11:35", name: "time"),
        ])
        let data = try JSONEncoder().encode(transcript)
        #expect(try JSONDecoder().decode(Transcript.self, from: data) == transcript)
    }

    @Test func `tool results pair with calls in order`() throws {
        let transcript = Transcript([
            .assistant(toolCalls: [Transcript.call("a"), Transcript.call("b")]),
            .tool("ra"),
            .tool("rb", name: "b"),
        ])
        let exchanges = try transcript.toolExchanges()
        #expect(exchanges.map(\.call.function.name) == ["a", "b"])
        #expect(exchanges.map(\.result) == ["ra", "rb"])
    }

    @Test func `a result without a call or with the wrong name throws`() {
        #expect(throws: TranscriptError.toolResultWithoutCall("r")) {
            try Transcript([.user("hi"), .tool("r")]).toolExchanges()
        }
        #expect(throws: TranscriptError.toolResultNameMismatch(call: "a", result: "b")) {
            try Transcript([.assistant(toolCalls: [Transcript.call("a")]), .tool("r", name: "b")])
                .toolExchanges()
        }
    }

    @Test func `inferred tools type and require the arguments`() throws {
        let transcript = Transcript([
            .assistant(toolCalls: [
                Transcript.call("f", ["s": "x", "n": 1, "z": NSNull(), "u": NSNull()]),
                Transcript.call("f", ["s": "y", "n": 2.5, "b": true, "z": 3, "u": NSNull()]),
            ])
        ])
        let tools = try transcript.inferredTools
        #expect(tools.count == 1)

        let function = try #require(tools[0]["function"] as? [String: any Sendable])
        let parameters = try #require(function["parameters"] as? [String: any Sendable])
        let properties = try #require(parameters["properties"] as? [String: any Sendable])
        func type(_ key: String) -> String? {
            (properties[key] as? [String: any Sendable])?["type"] as? String
        }
        #expect(function["name"] as? String == "f")
        #expect(type("s") == "string")
        #expect(type("n") == "number")
        #expect(type("b") == "boolean")
        #expect(type("u") == "null")
        #expect(
            (properties["z"] as? [String: any Sendable])?["type"] as? [String] == [
                "integer", "null",
            ])
        #expect(parameters["required"] as? [String] == ["n", "s", "u", "z"])
    }

    @Test func `inferred tools reject mixed argument types`() throws {
        func infer(_ a: any Sendable, _ b: any Sendable) throws {
            _ = try Transcript([
                .assistant(toolCalls: [
                    Transcript.call("search", ["query": a]),
                    Transcript.call("search", ["query": b, "n": NSNull()]),
                ])
            ]).inferredTools
        }
        let error = TranscriptError.mixedArgumentTypes(
            tool: "search", parameter: "query", types: ["integer", "string"])
        #expect(throws: error) { try infer("42", 42) }
        #expect(throws: error) { try infer(42, "42") }

        let pairs: [(any Sendable, any Sendable)] = [
            ("true", true), (1, true), (["a"], ["k": "v"]),
        ]
        for (a, b) in pairs {
            #expect(throws: TranscriptError.self) { try infer(a, b) }
            #expect(throws: TranscriptError.self) { try infer(b, a) }
        }
    }

    @Test func `the scripted call is the template's rendering then EOS`() throws {
        let template = MinimalChatTemplate(toolCallFormat: .json)
        let tokenizer = ScriptedTokenizer(transcript: Self.transcript, template: template)
        let scripts = try Self.transcript.scripts(tokenizer: tokenizer)
        let eos = try #require(tokenizer.eosTokenId)

        let wire = try #require(ScriptedToolCallRenderer(format: .json))
            .render(Self.transcript.toolCalls[0])
        #expect(scripts[0] == tokenizer.encode(text: wire, addSpecialTokens: false) + [eos])
        #expect(
            tokenizer.decode(tokenIds: scripts[0], skipSpecialTokens: false) == wire + "<|end|>")
    }
}

struct ScriptedToolDispatcherTests {

    static func dispatcher() -> ScriptedToolDispatcher {
        ScriptedToolDispatcher(exchanges: [
            .init(call: Transcript.call("time", ["when": "now"]), result: "11:35")
        ])
    }

    @Test func `a matching call gets the scripted result`() {
        let dispatcher = Self.dispatcher()
        #expect(dispatcher.dispatch(Transcript.call("time", ["when": "now"], id: "x")) == "11:35")
        #expect(dispatcher.mismatches.isEmpty)
        #expect(dispatcher.isComplete)
    }

    @Test func `a different call is recorded but still gets the scripted result`() {
        let dispatcher = Self.dispatcher()
        #expect(dispatcher.dispatch(Transcript.call("time", ["when": "later"])) == "11:35")
        #expect(dispatcher.mismatches.count == 1)
        #expect(dispatcher.mismatches.first?.expected?.function.arguments["when"] == .string("now"))
        #expect(!dispatcher.isComplete)
    }

    @Test func `a call past the script gets an error result`() {
        let dispatcher = Self.dispatcher()
        _ = dispatcher.dispatch(Transcript.call("time", ["when": "now"]))
        let extra = Transcript.call("date")
        #expect(dispatcher.dispatch(extra) == ScriptedToolDispatcher.unscriptedResult(for: extra))
        #expect(dispatcher.mismatches.map(\.call) == [extra])
        #expect(dispatcher.mismatches.first?.expected == nil)
    }

    @Test func `unused results are reported`() {
        let dispatcher = Self.dispatcher()
        #expect(dispatcher.remaining.count == 1)
        #expect(!dispatcher.isComplete)
    }
}

@Suite(.serialized)
struct ScriptedToolCallSessionTests {

    static let transcript = Transcript([
        .user("What time is it?"),
        .assistant(toolCalls: [Transcript.call("time", ["when": "now"])]),
        .tool("11:35am 11/1/2026"),
        .assistant("It is 11:35am."),
        .user("thanks"),
        .assistant("you are welcome."),
    ])

    static let formats = ScriptedToolCallRenderer.supportedFormats

    static func scenario(_ format: ToolCallFormat) throws -> ScriptedScenario<Gemma3TextModel> {
        try ScriptedScenario(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: format)
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
    }

    static let parameters = GenerateParameters(maxTokens: 64, temperature: 0)

    @Test(arguments: formats)
    func `ChatSession dispatches the scripted call and replies`(format: ToolCallFormat) async throws
    {
        let scenario = try Self.scenario(format)
        #expect(scenario.context.configuration.toolCallFormat == format)
        let session = scenario.chatSession(generateParameters: Self.parameters)

        #expect(try await session.respond(to: "What time is it?") == "It is 11:35am.")
        #expect(try await session.respond(to: "thanks") == "you are welcome.")

        let dispatcher = scenario.toolDispatcher
        #expect(dispatcher.isComplete)
        #expect(dispatcher.dispatches.map(\.call.function.name) == ["time"])
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test(arguments: formats)
    func `the restart after a tool call reuses the cache`(format: ToolCallFormat) async throws {
        let scenario = try Self.scenario(format)
        let session = scenario.chatSession(generateParameters: Self.parameters)
        _ = try await session.respond(to: "What time is it?")

        let prepares = scenario.model.callLog.calls.filter { $0.kind == .prepare }
        #expect(prepares.count == 4)
        #expect(prepares[1].cacheOffsetBefore > 0, "the tool restart should reuse the cache")
        #expect(scenario.model.callLog.calls.last?.cursor?.turn == 1)
    }

    @Test(arguments: formats)
    func `ChatSession dispatches every call in a turn`(format: ToolCallFormat) async throws {
        let transcript = Transcript([
            .user("Where and when?"),
            .assistant(
                toolCalls: [
                    Transcript.call("time", ["when": "now"]),
                    Transcript.call("place", ["near": ["city": "Paris"]]),
                ]),
            .tool("11:35am"),
            .tool("Paris"),
            .assistant("Paris, 11:35am."),
            .user("thanks"),
            .assistant("you are welcome."),
        ])
        let scenario = try ScriptedScenario(
            transcript: transcript, template: MinimalChatTemplate(toolCallFormat: format)
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
        // Two calls run past the suite's maxTokens in the longer formats.
        let longest = scenario.model.scripts.scripts.map(\.count).max() ?? 0
        let session = scenario.chatSession(
            generateParameters: GenerateParameters(maxTokens: longest + 8, temperature: 0))

        #expect(try await session.respond(to: "Where and when?") == "Paris, 11:35am.")
        #expect(try await session.respond(to: "thanks") == "you are welcome.")
        let dispatcher = scenario.toolDispatcher
        #expect(dispatcher.isComplete, "mismatches: \(dispatcher.mismatches)")
        #expect(dispatcher.dispatches.map(\.call.function.name) == ["time", "place"])
        #expect(scenario.model.callLog.inputMismatches.isEmpty)
    }

    @Test func `streamed details report the scripted tool call`() async throws {
        let scenario = try Self.scenario(.json)
        let session = ChatSession(
            scenario.context, generateParameters: Self.parameters, tools: scenario.tools)

        var calls: [ToolCall] = []
        for try await item in session.streamDetails(
            to: "What time is it?", images: [], videos: [])
        {
            if let call = item.toolCall { calls.append(call) }
        }
        #expect(calls.map(canonical) == Self.transcript.toolCalls.map(canonical))
    }

    @Test(arguments: formats)
    func `tool call tags and specials are blocked after the script`(format: ToolCallFormat) throws {
        let scenario = try ScriptedScenario(
            transcript: Self.transcript, template: MinimalChatTemplate(toolCallFormat: format),
            specials: ["<think>", "</think>"]
        ) {
            scriptedTestInnerModel(vocabularySize: $0)
        }
        let renderer = try #require(ScriptedToolCallRenderer(format: format))
        let blocked = scenario.model.scripts.blockedUnscriptedTokens
        for tag in renderer.specialTokens + ["<think>", "</think>"] {
            let id = try #require(scenario.tokenizer.vocabulary.specialID(tag))
            #expect(blocked.contains(id), "\(tag) is not blocked")
        }
    }

    @Test func `a transcript with tool calls needs a tool call format`() {
        #expect(throws: TranscriptError.noToolCallFormat) {
            try ScriptedScenario(transcript: Self.transcript) {
                scriptedTestInnerModel(vocabularySize: $0)
            }
        }
    }
}
