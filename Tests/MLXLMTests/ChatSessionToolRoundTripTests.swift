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
        private let toolCallSuffix: String
        private let rejectUserAfterTool: Bool
        private let toolCallPasses: Int
        private let onToolCallsWritten: (@Sendable () -> Void)?
        private let plainScript = "It is sunny in Paris today."
        private var pass = 0
        private var reportedToolCallsWritten = false

        init(
            requiresUserQuery: Bool = true, toolCallPrefix: String = "",
            toolCallSuffix: String = "",
            rejectUserAfterTool: Bool = false, toolCallPasses: Int = 1,
            onToolCallsWritten: (@Sendable () -> Void)? = nil
        ) {
            self.requiresUserQuery = requiresUserQuery
            self.toolCallPrefix = toolCallPrefix
            self.toolCallSuffix = toolCallSuffix
            self.rejectUserAfterTool = rejectUserAfterTool
            self.toolCallPasses = toolCallPasses
            self.onToolCallsWritten = onToolCallsWritten
        }

        private var toolCallScript: String {
            toolCallPrefix
                + #"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#
                + toolCallSuffix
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
            let text = String(script.prefix(min(tokenIds.count * 4, script.count)))
            // Runs on the generation thread, before the parser sees the last call.
            if script == toolCallScript, text == script, !reportedToolCallsWritten {
                reportedToolCallsWritten = true
                onToolCallsWritten?()
            }
            return text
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

    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false

        func set() { lock.withLock { value = true } }
        var isSet: Bool { lock.withLock { value } }
    }

    /// Serves `base`'s attention caches and sums every token it sees: in a recurrent
    /// cache layer, as model state, or both.
    private final class SummingModel: Module, LanguageModel {
        static let carriedSum = LMOutput.Key<Int>("toolRoundTrip.carriedSum")
        let base: any LanguageModel
        let recurrent: Bool
        let carriesState: Bool
        private var sums: [(offset: Int, cached: Int?, carried: Int?)] = []

        init(_ base: any LanguageModel, recurrent: Bool = true, carriesState: Bool = false) {
            self.base = base
            self.recurrent = recurrent
            self.carriesState = carriesState
            super.init()
        }

        /// The cached and carried sums after the cache last reached `offset`.
        func sums(at offset: Int) -> (cached: Int?, carried: Int?)? {
            sums.last { $0.offset == offset }.map { ($0.cached, $0.carried) }
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            let tokens = input.tokens.asArray(Int.self).reduce(0, +)
            var cached: Int?
            if recurrent, let layer = cache?.last as? MambaCache {
                cached = (layer[0]?.item(Int.self) ?? 0) + tokens
                layer[0] = MLXArray(cached ?? 0)
                layer.offset += input.tokens.dim(-1)
            }
            var carried: LMOutput.State?
            if carriesState {
                carried = LMOutput.State()
                carried?[Self.carriedSum] = (state?[Self.carriedSum] ?? 0) + tokens
            }
            let attention = cache.map { recurrent ? Array($0.dropLast()) : $0 }
            let logits = base(input, cache: attention, state: nil).logits
            sums.append((attention?.first?.offset ?? 0, cached, carried?[Self.carriedSum]))
            return LMOutput(logits: logits, state: carried)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters) + (recurrent ? [MambaCache()] : [])
        }
    }

    /// Records the token each cache position holds, as its writes leave them.
    private final class TokenLedgerModel: Module, LanguageModel {
        let base: any LanguageModel
        private(set) var tokens: [Int] = []

        init(_ base: any LanguageModel) {
            self.base = base
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            tokens =
                Array(tokens.prefix(cache?.first?.offset ?? 0)) + input.tokens.asArray(Int.self)
            return base(input, cache: cache, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters)
        }
    }

    /// Prefills `base`'s prompts two positions at a time. While `cancelsPrefill` is set, it
    /// cancels the task that prefills once the first chunk is in the cache.
    private final class CancellingPrefillModel: Module, LanguageModel {
        let base: any LanguageModel
        var cancelsPrefill = false

        init(_ base: any LanguageModel) {
            self.base = base
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            var prefill = prefill
            prefill.stepSize = 2
            prefill.chunking = .remainder
            if cancelsPrefill {
                prefill.progress = { _, _ in withUnsafeCurrentTask { $0?.cancel() } }
            }
            return try base.prepare(input, cache: cache, state: state, prefill: prefill)
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            base(input, cache: cache, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters)
        }
    }

    private static func makeModel() -> Gemma3TextModel {
        let config = Gemma3TextConfiguration.smallConfiguration(
            vocabularySize: 100)
        let model = Gemma3TextModel(config)
        quantize(model: model, groupSize: 64, bits: 4)
        eval(model)
        return model
    }

    private static func makeContext(
        tokenizer: any Tokenizer, messageGenerator: MessageGenerator,
        model: any LanguageModel = makeModel()
    ) -> ModelContext {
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

    func testWhenWrittenConcurrentDispatchOverlapsGenerationAndKeepsCallOrder() async throws {
        let log = MessageLog()
        let romeStarted = DispatchSemaphore(value: 0)
        let parisStarted = DispatchGate()
        let overlappedGeneration = Flag()
        let romeCall =
            #"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#
        // Holds the step open once both calls are written. Only a call that
        // started while the model generated can release it.
        let tokenizer = ScriptedToolCallTokenizer(
            toolCallPrefix: romeCall,
            onToolCallsWritten: {
                if romeStarted.wait(timeout: .now() + 10) == .success {
                    overlappedGeneration.set()
                }
            })
        let context = Self.makeContext(
            tokenizer: tokenizer,
            messageGenerator: RecordingMessageGenerator(log: log))

        let session = ChatSession(
            context,
            generateParameters: GenerateParameters(
                maxTokens: 48, toolCallPolicy: .init(dispatch: [.whenWritten, .concurrent])),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                guard case .string(let city) = call.function.arguments["city"] else {
                    return "unknown"
                }
                if city == "Rome" {
                    romeStarted.signal()
                    // Rome ends only after Paris starts, so the calls must overlap.
                    await parisStarted.wait()
                } else {
                    await parisStarted.release()
                }
                return "\(city) is sunny"
            })

        _ = try await session.respond(to: "What's the weather in Rome and Paris?")

        XCTAssertTrue(overlappedGeneration.isSet, "Rome must start while the step generates")
        let restart = try XCTUnwrap(log.all.last)
        XCTAssertEqual(
            restart.filter { $0.role == .tool }.map(\.content),
            ["Rome is sunny", "Paris is sunny"])
    }

    func testRejectedCallCancelsCallsStartedWhenWritten() async throws {
        let romeStarted = DispatchSemaphore(value: 0)
        let romeCancelled = expectation(description: "Rome is cancelled")
        let parisStarted = expectation(description: "Paris never starts")
        parisStarted.isInverted = true
        // The undeclared call is parsed last, after Rome has started.
        let tokenizer = ScriptedToolCallTokenizer(
            toolCallPrefix:
                #"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#,
            toolCallSuffix: #"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#,
            onToolCallsWritten: { _ = romeStarted.wait(timeout: .now() + 10) })
        let context = Self.makeContext(
            tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator())

        let session = ChatSession(
            context,
            generateParameters: GenerateParameters(maxTokens: 64),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                guard call.function.arguments["city"] == .string("Rome") else {
                    parisStarted.fulfill()
                    return "Paris is sunny"
                }
                romeStarted.signal()
                do {
                    try await Task.sleep(for: .seconds(60))
                } catch {
                    romeCancelled.fulfill()
                    throw error
                }
                return "Rome is sunny"
            })
        session.generateParameters.toolCallPolicy.dispatch = [.whenWritten]

        do {
            _ = try await session.respond(to: "What's the weather in Rome and Paris?")
            XCTFail("expected the undeclared call to end the response")
        } catch let error as RejectedToolCallError {
            XCTAssertEqual(error.rejection.toolName, "get_time")
        }
        await fulfillment(of: [romeCancelled, parisStarted], timeout: 1)
    }

    /// Renders each message to fixed tokens, so a longer transcript extends a
    /// shorter one exactly. Steps without a tool result write two calls.
    private final class FixedTemplateTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
        typealias Messages = [[String: any Sendable]]

        private let lock = NSLock()
        private let rewrite: @Sendable (Messages) throws -> Messages
        private var answersTools = false
        private var rendered: [[Int]] = []
        private let calls =
            #"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#
            + #"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#
        private let answer = "Both are sunny."

        var renders: [[Int]] { lock.withLock { rendered } }
        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil

        /// - Parameter rewrite: plays a template's own logic before the render.
        init(rewrite: @escaping @Sendable (Messages) throws -> Messages = { $0 }) {
            self.rewrite = rewrite
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let messages = try rewrite(messages)
            let roles = ["system": 1, "user": 2, "assistant": 3, "tool": 4]
            var tokens: [Int] = []
            for message in messages {
                let text =
                    (message["content"] as? String ?? "")
                    + String(repeating: "#", count: (message["tool_calls"] as? [Any])?.count ?? 0)
                tokens.append(roles[message["role"] as? String ?? ""] ?? 5)
                tokens += text.unicodeScalars.map { Int($0.value % 80) + 10 }
                tokens.append(95)
            }
            tokens.append(3)
            lock.withLock {
                answersTools = messages.contains { $0["role"] as? String == "tool" }
                rendered.append(tokens)
            }
            return tokens
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1] }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            let script = lock.withLock { answersTools } ? answer : calls
            return String(script.prefix(min(tokenIds.count * 4, script.count)))
        }

        func convertTokenToId(_ token: String) -> Int? { 1 }
        func convertIdToToken(_ id: Int) -> String? { "x" }
    }

    /// Runs one response with two calls and returns the last step's report.
    private func respondWithTwoCalls(
        _ options: ToolDispatchOptions, tokenizer: FixedTemplateTokenizer
    ) async throws -> (info: GenerateCompletionInfo, results: [String]) {
        let log = MessageLog()
        let romeReturned = DispatchGate()
        let session = ChatSession(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: RecordingMessageGenerator(log: log)),
            generateParameters: GenerateParameters(
                maxTokens: 48, toolCallPolicy: .init(dispatch: options)),
            tools: [Self.weatherTool],
            toolDispatch: { call in
                guard call.function.arguments["city"] == .string("Paris") else {
                    await romeReturned.release()
                    return "Rome is sunny"
                }
                // Paris still runs while the session handles Rome's result.
                await romeReturned.wait()
                try await Task.sleep(for: .milliseconds(50))
                return "Paris is sunny"
            })

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "Weather in Rome and Paris?", images: [], videos: [])
        {
            if case .info(let completion) = generation { info = completion }
        }
        let results = try XCTUnwrap(log.all.last).filter { $0.role == .tool }.map(\.content)
        return (try XCTUnwrap(info), results)
    }

    func testPrefillResultLeavesOnlyTheLastResultToTheNextStep() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let (info, results) = try await respondWithTwoCalls(
            [.concurrent, .prefillResult], tokenizer: tokenizer)
        XCTAssertEqual(results, ["Rome is sunny", "Paris is sunny"])

        // Renders: the first step, Rome's result with and without the next call,
        // then the step that answers both results.
        let renders = tokenizer.renders
        guard renders.count == 4 else {
            return XCTFail("expected 4 renders, got \(renders.count)")
        }
        let throughRome = renders[1].dropLast()
        XCTAssertEqual(Array(renders[2].prefix(throughRome.count)), Array(throughRome))
        // The step that answers prefills only Paris's result.
        XCTAssertEqual(info.cachedPromptTokenCount, throughRome.count)
        XCTAssertEqual(info.promptTokenCount, renders[3].count - throughRome.count)

        // Without the option the next step prefills both results.
        let baseline = try await respondWithTwoCalls(
            [.concurrent], tokenizer: FixedTemplateTokenizer())
        XCTAssertEqual(baseline.results, results)
        XCTAssertLessThan(baseline.info.cachedPromptTokenCount, throughRome.count)
    }

    func testFailedEarlyPrefillLeavesTheResultsToTheNextStep() async throws {
        // A strict template refuses a call without its result.
        let tokenizer = FixedTemplateTokenizer { messages in
            guard let step = messages.lastIndex(where: { $0["tool_calls"] != nil }) else {
                return messages
            }
            let calls = (messages[step]["tool_calls"] as? [Any])?.count ?? 0
            let results = messages[step...].filter { $0["role"] as? String == "tool" }.count
            guard results == calls else { throw MissingToolResult() }
            return messages
        }
        let (info, results) = try await respondWithTwoCalls(
            [.concurrent, .prefillResult], tokenizer: tokenizer)
        XCTAssertEqual(results, ["Rome is sunny", "Paris is sunny"])
        XCTAssertEqual(
            info.cachedPromptTokenCount + info.promptTokenCount, tokenizer.renders.last?.count)
    }

    private struct MissingToolResult: Error {}

    /// Ends a response with two calls, prefills Rome's result while Paris runs, then
    /// answers with `rome` as Rome's result.
    private func prefillRomeThenAnswer(
        _ context: ModelContext, parameters: GenerateParameters = GenerateParameters(maxTokens: 48),
        speculativeDecoding: SpeculativeDecodingConfig? = nil, rome: String = "Rome is sunny"
    ) async throws -> (prefilled: Int, info: GenerateCompletionInfo) {
        let session = ChatSession(
            context, speculativeDecoding: speculativeDecoding, generateParameters: parameters,
            tools: [Self.weatherTool])
        var calls: [ToolCall] = []
        for try await generation in session.streamDetails(
            to: "Weather in Rome and Paris?", images: [], videos: [])
        {
            if case .toolCall(let call) = generation { calls.append(call) }
        }
        XCTAssertEqual(calls.count, 2)
        let (romeCall, parisCall) = (try XCTUnwrap(calls.first), try XCTUnwrap(calls.last))

        // The application runs Paris itself; Rome has returned.
        let prefilled = try await session.prefill(toolResults: [
            .tool("Rome is sunny", id: romeCall.id, name: "get_weather")
        ])

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(to: [
            .tool(rome, id: romeCall.id, name: "get_weather"),
            .tool("Paris is sunny", id: parisCall.id, name: "get_weather"),
        ]) {
            if case .info(let completion) = generation { info = completion }
        }
        return (prefilled, try XCTUnwrap(info))
    }

    /// Asserts that the answering step prefilled only Paris's result.
    private func assertPrefillsOnlyParis(
        _ info: GenerateCompletionInfo, renders: [[Int]],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard renders.count == 4 else {
            return XCTFail("expected 4 renders, got \(renders.count)", file: file, line: line)
        }
        let throughRome = renders[1].count - 1
        XCTAssertEqual(info.cachedPromptTokenCount, throughRome, file: file, line: line)
        XCTAssertEqual(
            info.promptTokenCount, renders[3].count - throughRome, file: file, line: line)
    }

    func testApplicationPrefillsResultsWhileItsLaterToolsRun() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator()))
        XCTAssertGreaterThan(prefilled, 0)
        assertPrefillsOnlyParis(info, renders: tokenizer.renders)
    }

    func testRotatingCacheThatWrappedPrefillsResultsEarly() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator()),
            parameters: GenerateParameters(
                maxTokens: 48, kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: 24))))
        XCTAssertGreaterThan(tokenizer.renders.first?.count ?? 0, 24, "the cache must wrap")
        XCTAssertGreaterThan(prefilled, 0)
        assertPrefillsOnlyParis(info, renders: tokenizer.renders)
    }

    func testHybridModelPrefillsResultsEarlyAndKeepsItsStateExact() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = SummingModel(Self.makeModel())
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model))
        XCTAssertGreaterThan(prefilled, 0)
        assertPrefillsOnlyParis(info, renders: tokenizer.renders)
        let prompt = try XCTUnwrap(tokenizer.renders.last)
        XCTAssertEqual(model.sums(at: prompt.count)?.cached, prompt.reduce(0, +))
    }

    func testModelStatePrefillsResultsEarlyAndStaysExact() async throws {
        // Every attention cache can trim, but a trim would not rewind the carried state.
        let tokenizer = FixedTemplateTokenizer()
        let model = SummingModel(Self.makeModel(), recurrent: false, carriesState: true)
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model))
        XCTAssertGreaterThan(prefilled, 0)
        assertPrefillsOnlyParis(info, renders: tokenizer.renders)
        let prompt = try XCTUnwrap(tokenizer.renders.last)
        XCTAssertEqual(model.sums(at: prompt.count)?.carried, prompt.reduce(0, +))
    }

    func testChangedResultReturnsToTheCheckpoint() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = SummingModel(Self.makeModel())
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model),
            rome: "Rome is rainy")
        XCTAssertGreaterThan(prefilled, 0)
        let renders = tokenizer.renders
        let throughRome = try XCTUnwrap(renders.dropFirst().first).count - 1
        // The recurrent state cannot trim, so the step resumes before the reply.
        XCTAssertGreaterThan(info.cachedPromptTokenCount, 0)
        XCTAssertLessThan(info.cachedPromptTokenCount, throughRome)
        let prompt = try XCTUnwrap(renders.last)
        XCTAssertEqual(model.sums(at: prompt.count)?.cached, prompt.reduce(0, +))
    }

    func testDraftModelSessionPrefillsBothCachesEarlyAndKeepsSpeculating() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = TokenLedgerModel(Self.makeModel())
        let draft = TokenLedgerModel(Self.makeModel())
        let (prefilled, info) = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(
                    context: Self.makeContext(
                        tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(),
                        model: draft))))
        XCTAssertGreaterThan(prefilled, 0)
        assertPrefillsOnlyParis(info, renders: tokenizer.renders)
        XCTAssertNotNil(info.speculativeDecodingTelemetry)
        XCTAssertNil(info.speculativeDecodingFallbackReason)
        let prompt = try XCTUnwrap(tokenizer.renders.last)
        XCTAssertEqual(Array(model.tokens.prefix(prompt.count)), prompt)
        XCTAssertEqual(Array(draft.tokens.prefix(prompt.count)), prompt)
    }

    func testCancelledPrefillKeepsTheChunksItCompleted() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = CancellingPrefillModel(Self.makeModel())
        // The test awaits each use before the next.
        nonisolated(unsafe) let session = ChatSession(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model),
            generateParameters: GenerateParameters(maxTokens: 48), tools: [Self.weatherTool])
        var calls: [ToolCall] = []
        for try await generation in session.streamDetails(
            to: "Weather in Rome and Paris?", images: [], videos: [])
        {
            if case .toolCall(let call) = generation { calls.append(call) }
        }
        let (romeCall, parisCall) = (try XCTUnwrap(calls.first), try XCTUnwrap(calls.last))
        let rome = Chat.Message.tool("Rome is sunny", id: romeCall.id, name: "get_weather")

        model.cancelsPrefill = true
        let prefill = Task { try await session.prefill(toolResults: [rome]) }
        do {
            _ = try await prefill.value
            XCTFail("the prefill must stop when its task is cancelled")
        } catch is CancellationError {}
        model.cancelsPrefill = false

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(to: [
            rome, .tool("Paris is sunny", id: parisCall.id, name: "get_weather"),
        ]) {
            if case .info(let completion) = generation { info = completion }
        }
        let answer = try XCTUnwrap(info)
        let renders = tokenizer.renders
        // Past the first prompt by the chunk the prefill completed, short of Rome's result.
        XCTAssertGreaterThan(answer.cachedPromptTokenCount, try XCTUnwrap(renders.first).count)
        XCTAssertLessThan(answer.cachedPromptTokenCount, renders[1].count - 1)
        XCTAssertEqual(
            answer.cachedPromptTokenCount + answer.promptTokenCount, renders.last?.count)
    }

    func testCancelledPrefillLeavesTheDraftCacheWhereTheMainCacheStops() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = CancellingPrefillModel(Self.makeModel())
        let draft = TokenLedgerModel(Self.makeModel())
        // The test awaits each use before the next.
        nonisolated(unsafe) let session = ChatSession(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(
                    context: Self.makeContext(
                        tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(),
                        model: draft))),
            generateParameters: GenerateParameters(maxTokens: 48), tools: [Self.weatherTool])
        var calls: [ToolCall] = []
        for try await generation in session.streamDetails(
            to: "Weather in Rome and Paris?", images: [], videos: [])
        {
            if case .toolCall(let call) = generation { calls.append(call) }
        }
        let (romeCall, parisCall) = (try XCTUnwrap(calls.first), try XCTUnwrap(calls.last))
        let rome = Chat.Message.tool("Rome is sunny", id: romeCall.id, name: "get_weather")

        model.cancelsPrefill = true
        let prefill = Task { try await session.prefill(toolResults: [rome]) }
        do {
            _ = try await prefill.value
            XCTFail("the prefill must stop when its task is cancelled")
        } catch is CancellationError {}
        model.cancelsPrefill = false

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(to: [
            rome, .tool("Paris is sunny", id: parisCall.id, name: "get_weather"),
        ]) {
            if case .info(let completion) = generation { info = completion }
        }
        let answer = try XCTUnwrap(info)
        let renders = tokenizer.renders
        XCTAssertGreaterThan(answer.cachedPromptTokenCount, try XCTUnwrap(renders.first).count)
        XCTAssertNotNil(answer.speculativeDecodingTelemetry)
        XCTAssertNil(answer.speculativeDecodingFallbackReason)
        let prompt = try XCTUnwrap(renders.last)
        XCTAssertEqual(Array(draft.tokens.prefix(prompt.count)), prompt)
    }

    func testResponseAfterOneCancelledInItsPrefillReadsTheWholePrompt() async throws {
        let tokenizer = FixedTemplateTokenizer()
        let model = CancellingPrefillModel(Self.makeModel())
        let session = ChatSession(
            Self.makeContext(
                tokenizer: tokenizer, messageGenerator: DefaultMessageGenerator(), model: model),
            generateParameters: GenerateParameters(maxTokens: 48), tools: [Self.weatherTool])
        for try await _ in session.streamDetails(to: "Weather in Rome?", images: [], videos: []) {}

        model.cancelsPrefill = true
        do {
            for try await _ in session.streamDetails(
                to: "And in Paris, Berlin and Madrid?", images: [], videos: [])
            {}
            XCTFail("the response must stop when its prefill is cancelled")
        } catch is CancellationError {}
        model.cancelsPrefill = false

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "And in Lisbon?", images: [], videos: [])
        {
            if case .info(let completion) = generation { info = completion }
        }
        let answer = try XCTUnwrap(info)
        XCTAssertEqual(
            answer.cachedPromptTokenCount + answer.promptTokenCount,
            tokenizer.renders.last?.count)
    }

    func testTemplateThatSkipsEmptyResultsPrefillsTheSameTokens() async throws {
        let plain = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: FixedTemplateTokenizer(), messageGenerator: DefaultMessageGenerator()))
        let skipping = try await prefillRomeThenAnswer(
            Self.makeContext(
                tokenizer: FixedTemplateTokenizer { messages in
                    messages.filter {
                        $0["role"] as? String != "tool"
                            || ($0["content"] as? String)?.isEmpty == false
                    }
                }, messageGenerator: DefaultMessageGenerator()))
        XCTAssertEqual(skipping.prefilled, plain.prefilled)
        XCTAssertEqual(skipping.info.cachedPromptTokenCount, plain.info.cachedPromptTokenCount)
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
