// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import XCTest

@testable import MLXLMCommon

/// Regression test for the tool-call round trip: after dispatching tool calls,
/// the restarted generation must see BOTH the assistant message that made the
/// calls and the role:"tool" results. Chat templates that render tool results
/// by forward-scanning from an assistant message carrying `tool_calls`
/// (e.g. Gemma 4) otherwise drop the results from the rendered prompt.
public class ChatSessionToolRoundTripTests: XCTestCase {

    /// Ignores token ids and decodes a scripted string instead: the first
    /// generation pass yields a JSON tool call, later passes yield plain text.
    /// Stateful across passes, hence a class; calls are serialized by the
    /// session's generation task.
    private final class ScriptedToolCallTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
        private struct MissingUserQuery: Error {}
        private struct ConsecutiveToolAndUser: Error {}

        private let requiresUserQuery: Bool
        private let toolCallPrefix: String
        private let rejectUserAfterTool: Bool
        private let toolCallPasses: Int
        private let plainScript = "It is sunny in Paris today."
        private var pass = 0

        init(
            requiresUserQuery: Bool = true, toolCallPrefix: String = "",
            rejectUserAfterTool: Bool = false, toolCallPasses: Int = 1
        ) {
            self.requiresUserQuery = requiresUserQuery
            self.toolCallPrefix = toolCallPrefix
            self.rejectUserAfterTool = rejectUserAfterTool
            self.toolCallPasses = toolCallPasses
        }

        private var toolCallScript: String {
            toolCallPrefix
                + #"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#
        }

        let vocabularySize = 100
        private let _eosTokenId = 101
        private let _unknownTokenId = 102

        var bosToken: String? = nil
        var eosToken: String? = nil
        var eosTokenId: Int? { _eosTokenId }
        var unknownToken: String? = nil
        var unknownTokenId: Int? { _unknownTokenId }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            guard
                !requiresUserQuery
                    || messages.contains(where: { $0["role"] as? String == "user" })
            else {
                throw MissingUserQuery()
            }
            if rejectUserAfterTool {
                for (previous, current) in zip(messages, messages.dropFirst()) {
                    if previous["role"] as? String == "tool",
                        current["role"] as? String == "user"
                    {
                        throw ConsecutiveToolAndUser()
                    }
                }
            }
            pass += 1
            return encode(text: "")
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            (0 ..< 8).map { _ in Int.random(in: 1 ..< vocabularySize) }
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            let script = pass <= toolCallPasses ? toolCallScript : plainScript
            return String(script.prefix(min(tokenIds.count * 4, script.count)))
        }

        func convertTokenToId(_ token: String) -> Int? { 1 }
        func convertIdToToken(_ id: Int) -> String? { "x" }
    }

    private final class MessageLog: @unchecked Sendable {
        private let lock = NSLock()
        private var passes: [[Chat.Message]] = []

        func record(_ messages: [Chat.Message]) {
            lock.lock()
            passes.append(messages)
            lock.unlock()
        }

        var all: [[Chat.Message]] {
            lock.lock()
            defer { lock.unlock() }
            return passes
        }
    }

    private struct RecordingMessageGenerator: MessageGenerator {
        let log: MessageLog

        func generate(messages: [Chat.Message]) -> [Message] {
            log.record(messages)
            return DefaultMessageGenerator().generate(messages: messages)
        }
    }

    private actor DispatchGate {
        private var released = false
        private var waiter: CheckedContinuation<Void, Never>?

        func wait() async {
            if !released { await withCheckedContinuation { waiter = $0 } }
        }

        func release() {
            released = true
            waiter?.resume()
            waiter = nil
        }
    }

    private final class DispatchLog: @unchecked Sendable {
        private let lock = NSLock()
        private var calls: [ToolCall] = []

        func record(_ call: ToolCall) {
            lock.lock()
            calls.append(call)
            lock.unlock()
        }

        var all: [ToolCall] {
            lock.lock()
            defer { lock.unlock() }
            return calls
        }
    }

    private static func makeContext(
        tokenizer: any Tokenizer, messageGenerator: MessageGenerator
    ) -> ModelContext {
        let config = Gemma3TextConfiguration.smallConfiguration(
            vocabularySize: 100)
        let model = Gemma3TextModel(config)
        quantize(model: model, groupSize: 64, bits: 4)
        eval(model)

        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test", toolCallFormat: .json),
            messageGenerator: messageGenerator)
        return .init(
            configuration: processor.configuration,
            model: model,
            processor: processor,
            tokenizer: tokenizer)
    }

    private static let weatherTool: ToolSpec = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": [
                "type": "object",
                "properties": [
                    "city": ["type": "string"] as [String: any Sendable]
                ] as [String: any Sendable],
                "required": ["city"],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    func testRestartedGenerationSeesAssistantToolCallsBeforeResults() async throws {
        let log = MessageLog()
        let dispatched = DispatchLog()
        let tokenizer = ScriptedToolCallTokenizer()
        let context = Self.makeContext(
            tokenizer: tokenizer,
            messageGenerator: RecordingMessageGenerator(log: log))

        let session = ChatSession(
            context,
            generateParameters: GenerateParameters(maxTokens: 24),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                dispatched.record(call)
                return #"{"forecast": "sunny"}"#
            })

        let reply = try await session.respond(to: "What's the weather in Paris?")
        XCTAssertFalse(reply.isEmpty)

        // The scripted tool call was parsed and dispatched once.
        XCTAssertEqual(dispatched.all.count, 1)
        XCTAssertEqual(dispatched.all.first?.function.name, "get_weather")
        XCTAssertEqual(dispatched.all.first?.function.arguments["city"], .string("Paris"))

        // A restart happened, and its rendered transcript pairs the tool
        // result with the assistant message that made the call (the shape
        // asserted by ToolCallIdTests).
        let passes = log.all
        XCTAssertGreaterThanOrEqual(passes.count, 2)
        let restart = try XCTUnwrap(passes.last)
        XCTAssertTrue(
            restart.contains { $0.role == .user },
            "conversation-aware templates must retain the user query on tool continuation")

        let toolIndex = try XCTUnwrap(
            restart.lastIndex { $0.role == .tool },
            "restarted generation must include the tool result")
        XCTAssertEqual(restart[toolIndex].content, #"{"forecast": "sunny"}"#)

        guard toolIndex > 0 else {
            XCTFail("tool result was rendered with no preceding assistant tool_calls message")
            return
        }
        let assistant = restart[toolIndex - 1]
        XCTAssertEqual(assistant.role, .assistant)

        let rendered = DefaultMessageGenerator().generate(message: assistant)
        let toolCalls = try XCTUnwrap(
            rendered["tool_calls"] as? [[String: any Sendable]],
            "assistant message before the tool result must carry tool_calls")
        XCTAssertEqual(toolCalls.count, 1)
        let function = try XCTUnwrap(toolCalls.first?["function"] as? [String: any Sendable])
        XCTAssertEqual(function["name"] as? String, "get_weather")
    }

    func testImmediateSteeringAfterToolWaitsForAssistant() async throws {
        try await checkSteeringAfterTool(policy: .nextSafeBoundary)
    }

    func testQueuedSteeringAfterToolWaitsForAssistant() async throws {
        try await checkSteeringAfterTool(policy: .nextStepBoundary)
    }

    func testSteeringWaitsThroughConsecutiveToolCalls() async throws {
        try await checkSteeringAfterTool(policy: .nextSafeBoundary, toolCallPasses: 2)
    }

    private func checkSteeringAfterTool(
        policy: SteeringPolicy, toolCallPasses: Int = 1
    ) async throws {
        let log = MessageLog()
        let gate = DispatchGate()
        let (dispatchStarted, started) = AsyncStream<Void>.makeStream()
        let context = Self.makeContext(
            tokenizer: ScriptedToolCallTokenizer(
                rejectUserAfterTool: true, toolCallPasses: toolCallPasses),
            messageGenerator: RecordingMessageGenerator(log: log))
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 24),
            tools: [Self.weatherTool],
            toolDispatch: { _ in
                started.yield(())
                await gate.wait()
                return "sunny"
            })
        let stream = session.streamDetails(to: "Weather?")
        var iterator = dispatchStarted.makeAsyncIterator()
        _ = await iterator.next()
        let id = try session.steer("Be concise", policy: policy)
        await gate.release()

        var applied: [UUID] = []
        for try await event in stream {
            if case .steering(.applied(let ids)) = event { applied += ids }
        }
        XCTAssertEqual(applied, [id])
        let passes = log.all
        XCTAssertEqual(passes.count, toolCallPasses + 2)
        guard passes.count == toolCallPasses + 2 else { return }
        for index in 1 ... toolCallPasses {
            XCTAssertEqual(passes[index].last?.role, .tool)
            XCTAssertEqual(passes[index].last?.content, "sunny")
        }
        let expectedRoles: [Chat.Message.Role] =
            [.user] + Array(repeating: [.assistant, .tool], count: toolCallPasses).flatMap { $0 }
            + [.assistant, .user]
        XCTAssertEqual(passes.last?.map(\.role), expectedRoles)
        XCTAssertEqual(passes.last?.last?.content, "Be concise")
    }

    func testTokenObservationOrdersEachAutomaticToolPassBeforeItsCompletion() async throws {
        let log = MessageLog()
        let dispatched = DispatchLog()
        let context = Self.makeContext(
            tokenizer: ScriptedToolCallTokenizer(),
            messageGenerator: RecordingMessageGenerator(log: log))
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 24, temperature: 0),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                dispatched.record(call)
                return #"{"forecast": "sunny"}"#
            })
        var passTokens = 0
        var completions = 0
        var reply = ""
        for try await event in session.observe(
            to: "What's the weather in Paris?",
            using: .logProbabilities(topCount: 2))
        {
            if event.logProbabilities != nil { passTokens += 1 }
            if let generation = event.generation {
                if let chunk = generation.chunk { reply += chunk }
                if let info = generation.info {
                    XCTAssertEqual(passTokens, info.generationTokenCount)
                    XCTAssertGreaterThan(passTokens, 0)
                    passTokens = 0
                    completions += 1
                }
            }
        }
        XCTAssertFalse(reply.isEmpty)
        XCTAssertEqual(dispatched.all.count, 1)
        XCTAssertEqual(completions, 2)
        XCTAssertEqual(passTokens, 0)
    }

    func testCustomTransformerGetsFreshHandlerForEachAutomaticToolPass() async throws {
        let dispatched = DispatchLog()
        let context = Self.makeContext(
            tokenizer: ScriptedToolCallTokenizer(), messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 24, temperature: 0),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                dispatched.record(call)
                return #"{"forecast": "sunny"}"#
            })
        let factories = TransformerFactoryCount()
        var tokens = 0
        var completions = 0
        var reply = ""
        for try await event in session.observe(
            to: "What's the weather in Paris?",
            using: TokenCountingTransformer(factories: factories))
        {
            switch event {
            case .token(let index):
                tokens += 1
                XCTAssertEqual(index, tokens)
            case .output(let generation, let count):
                XCTAssertNil(generation.toolCall)
                if let chunk = generation.chunk { reply += chunk }
                if let info = generation.info {
                    XCTAssertEqual(tokens, count)
                    XCTAssertEqual(tokens, info.generationTokenCount)
                    XCTAssertGreaterThan(tokens, 0)
                    tokens = 0
                    completions += 1
                }
            }
        }
        XCTAssertFalse(reply.isEmpty)
        XCTAssertEqual(dispatched.all.count, 1)
        XCTAssertEqual(factories.value, 2)
        XCTAssertEqual(completions, 2)
        XCTAssertEqual(tokens, 0)
    }

    func testEvictPreservesStructuredToolCallsForTheNextResult() async throws {
        let log = MessageLog()
        let context = Self.makeContext(
            tokenizer: ScriptedToolCallTokenizer(toolCallPasses: 2),
            messageGenerator: RecordingMessageGenerator(log: log))
        // The first turn renders the system prompt alone, then the whole prompt.
        let session = ChatSession(
            context, instructions: "Use the weather tool",
            generateParameters: GenerateParameters(maxTokens: 24), tools: [Self.weatherTool])
        var call: ToolCall?
        for try await item in session.streamDetails(to: "Weather in Paris?") {
            if let toolCall = item.toolCall { call = toolCall }
        }
        let toolCall = try XCTUnwrap(call)

        try await session.evict()

        let reply = try await session.respond(to: [
            .tool("sunny", id: toolCall.id, name: toolCall.function.name)
        ])
        XCTAssertFalse(reply.isEmpty)
        let messages = try XCTUnwrap(log.all.last)
        XCTAssertEqual(messages.map(\.role), [.system, .user, .assistant, .tool])
        XCTAssertEqual(messages.first?.content, "Use the weather tool")
        XCTAssertEqual(messages.last?.content, "sunny")
        let rendered = DefaultMessageGenerator().generate(message: messages[2])
        let calls = try XCTUnwrap(rendered["tool_calls"] as? [[String: any Sendable]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: any Sendable])
        XCTAssertEqual(function["name"] as? String, "get_weather")
    }

    func testGenerationPolicyControlsValidationBeforeAutomaticDispatch() async throws {
        let restrictedTool: ToolSpec = [
            "type": "function",
            "function": [
                "name": "get_weather",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "city": ["type": "string", "enum": ["Rome"]] as [String: any Sendable]
                    ],
                    "required": ["city"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
        for validation in ToolCallValidationPolicy.allCases {
            let dispatched = DispatchLog()
            let context = Self.makeContext(
                tokenizer: ScriptedToolCallTokenizer(),
                messageGenerator: DefaultMessageGenerator())
            var policy = ToolCallPolicy(recovery: .disabled)
            if validation == .strict { policy.validation = .strict }
            let session = ChatSession(
                context,
                generateParameters: .init(maxTokens: 24, toolCallPolicy: policy),
                tools: [restrictedTool],
                toolDispatch: { call in
                    dispatched.record(call)
                    return "sunny"
                })
            do {
                _ = try await session.respond(to: "Weather in Paris?")
                XCTAssertEqual(validation, .permissive)
                XCTAssertEqual(dispatched.all.count, 1)
                XCTAssertEqual(dispatched.all.first?.function.arguments["city"], .string("Paris"))
            } catch let error as RejectedToolCallError {
                XCTAssertEqual(validation, .strict)
                XCTAssertEqual(error.rejection.reason, .invalidArguments)
                XCTAssertTrue(dispatched.all.isEmpty)
            }
        }
    }

    func testRawCacheToolRestartPreservesLegacyFragmentShape() async throws {
        let log = MessageLog()
        let tokenizer = ScriptedToolCallTokenizer(
            requiresUserQuery: false,
            toolCallPrefix: "Checking the tool. ")
        let context = Self.makeContext(
            tokenizer: tokenizer,
            messageGenerator: RecordingMessageGenerator(log: log))
        let parameters = GenerateParameters(maxTokens: 40)
        let rawCache = try context.model.newCache(parameters: parameters)
        let session = ChatSession(
            context,
            cache: rawCache,
            generateParameters: parameters,
            tools: [Self.weatherTool],
            toolDispatch: { _ in #"{"forecast": "sunny"}"# })

        _ = try await session.respond(to: "What's the weather in Paris?")

        let passes = log.all
        XCTAssertGreaterThanOrEqual(passes.count, 2)
        let restart = try XCTUnwrap(passes.last)
        XCTAssertFalse(
            restart.contains { $0.role == .user },
            "raw KV caches cannot reconstruct and replay their original transcript")

        let toolIndex = try XCTUnwrap(restart.lastIndex { $0.role == .tool })
        guard toolIndex > 0 else {
            XCTFail("tool result was rendered with no preceding assistant message")
            return
        }
        XCTAssertEqual(restart[toolIndex - 1].role, .assistant)
        XCTAssertEqual(
            restart[toolIndex - 1].content,
            "",
            "generated text is already represented by the raw cache and must not be replayed")
    }
}
