// Copyright © 2025 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import MLXOptimizers
import MLXScriptedLM
import XCTest

@testable import MLXLMCommon

/// See also ChatSessionIntegrationTests
public class ChatSessionTests: XCTestCase {

    private actor SteeringGate {
        private var open = false
        private var waiter: CheckedContinuation<Void, Never>?

        func wait() async {
            if !open { await withCheckedContinuation { waiter = $0 } }
        }

        func release() {
            open = true
            waiter?.resume()
            waiter = nil
        }
    }

    private struct GatedSteeringProcessor: UserInputProcessor {
        let base: TestInputProcessor
        let ready: AsyncStream<Void>.Continuation
        let gate: SteeringGate
        var rejectInstruction: String? = nil

        func prepare(input: UserInput) async throws -> LMInput {
            ready.yield(())
            await gate.wait()
            try Task.checkCancellation()
            if let rejectInstruction, case .chat(let chat) = input.prompt,
                chat.last?.content == rejectInstruction
            {
                throw SteeringTestError.preparationFailed
            }
            return try base.prepare(input: input)
        }
    }

    private actor SteeringGateSequence {
        let gates: [SteeringGate]
        var step = 0

        init(_ gates: [SteeringGate]) { self.gates = gates }

        func next() -> SteeringGate {
            defer { step += 1 }
            return gates[step]
        }
    }

    private struct SteppedSteeringProcessor: UserInputProcessor {
        let base: TestInputProcessor
        let ready: AsyncStream<Void>.Continuation
        let gates: SteeringGateSequence

        func prepare(input: UserInput) async throws -> LMInput {
            let gate = await gates.next()
            ready.yield(())
            await gate.wait()
            try Task.checkCancellation()
            return try base.prepare(input: input)
        }
    }

    func testSteeringReusesPrefixAndKeepsOneTurn() async throws {
        try await checkSteering(policy: .nextSafeBoundary, speculative: false)
    }

    func testQueuedSteeringFinishesCurrentStep() async throws {
        try await checkSteering(policy: .nextStepBoundary, speculative: false)
    }

    func testSteeringFinalizesSpeculativeLookahead() async throws {
        try await checkSteering(policy: .nextSafeBoundary, speculative: true)
    }

    func testSteeringRebuildsWhenTemplateRewritesPrefix() async throws {
        try await checkSteering(policy: .nextSafeBoundary, speculative: false, rewritePrefix: true)
    }

    func testEvictPreservesSteeredConversation() async throws {
        try await checkSteering(policy: .nextSafeBoundary, speculative: false, evict: true)
    }

    private func checkSteering(
        policy: SteeringPolicy, speculative: Bool, rewritePrefix: Bool = false, evict: Bool = false
    ) async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let (lengths, lengthContinuation) = AsyncStream<Int>.makeStream()
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let gate = SteeringGate()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: lengthContinuation,
            rewritesPrefixOnContinuation: rewritePrefix)
        let configuration = ModelConfiguration(id: "steering-test")
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: configuration, tokenizer: tokenizer)
        let draft = speculative ? ModelContainer(context: model(processor: base)) : nil
        let session = ChatSession(
            context,
            speculativeDecoding: draft.map { SpeculativeDecodingConfig(draftModel: $0) },
            generateParameters: GenerateParameters(maxTokens: 8, temperature: 0),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let stream = session.streamDetails(to: "original task")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        let first = try session.steer("keep the original task", policy: policy)
        let second = try session.steer("also include tests", policy: policy)
        await gate.release()

        var infos: [GenerateCompletionInfo] = []
        var applied: [UUID] = []
        for try await event in stream {
            switch event {
            case .info(let info): infos.append(info)
            case .steering(.applied(let ids)):
                XCTAssertEqual(infos.count, 1)
                applied += ids
            default: break
            }
        }
        XCTAssertEqual(applied, [first, second])
        XCTAssertEqual(infos.count, 2)
        guard infos.count == 2 else { return }
        if case .nextSafeBoundary = policy {
            XCTAssertEqual(infos[0].stopReason, .steered)
            XCTAssertEqual(infos[0].generationTokenCount, 1)
        } else {
            XCTAssertEqual(infos[0].stopReason, .length)
            XCTAssertEqual(infos[0].generationTokenCount, 8)
        }
        XCTAssertEqual(infos[1].stopReason, .length)
        XCTAssertEqual(
            infos[1].cachedPromptTokenCount,
            rewritePrefix ? 0 : infos[0].promptTokenCount + infos[0].generationTokenCount)
        var lengthIterator = lengths.makeAsyncIterator()
        _ = await lengthIterator.next()
        let secondLength = await lengthIterator.next()
        XCTAssertEqual(infos[1].totalPromptTokenCount, secondLength)
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        let rendered = await messageIterator.next()
        XCTAssertEqual(rendered?.map(\.role), [.user, .assistant, .user])
        XCTAssertEqual(rendered?.first?.content, "original task")
        XCTAssertEqual(rendered?.last?.content, "keep the original task\n\nalso include tests")
        XCTAssertFalse(session.canSteer())
        XCTAssertThrowsError(try session.steer("too late")) {
            XCTAssertEqual($0 as? SteeringError, .noActiveResponse)
        }
        // Subsequent calls reuse the same cache after all speculative cleanup.
        let followup = try await collectGeneration(session.streamDetails(to: "next turn"))
        XCTAssertEqual(followup.info.generationTokenCount, 8)
        if !speculative { XCTAssertGreaterThan(followup.info.cachedPromptTokenCount, 0) }
        if evict {
            try await session.evict()
            let rebuilt = try await collectGeneration(session.streamDetails(to: "after eviction"))
            XCTAssertEqual(rebuilt.info.cachedPromptTokenCount, 0)
            _ = await messageIterator.next()
            let history = await messageIterator.next()
            XCTAssertEqual(
                history?.map(\.role),
                [.user, .assistant, .user, .assistant, .user, .assistant, .user])
            XCTAssertEqual(history?[2].content, "keep the original task\n\nalso include tests")
            XCTAssertEqual(history?.last?.content, "after eviction")
        }
    }

    func testSteeringDuringToolDispatchWaitsForResult() async throws {
        let output = "{\"name\":\"weather\",\"arguments\":{}}"
        let tokenizer = LiteralTokenizer(output: output + "done")
        let configuration = ModelConfiguration(
            id: "steering-tool-test", eosTokenIds: [99], toolCallFormat: .json)
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let calls = TokenSequenceState(tokens: [0, 1])
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let session = ChatSession(
            model(processor: base),
            generateParameters: GenerateParameters(maxTokens: 100, temperature: 0),
            components: GenerationComponents {
                let text = calls.current == 0 ? output : "done"
                calls.advance()
                return ForceTokenSequenceProcessor(
                    state: TokenSequenceState(tokens: tokenizer.tokens(for: text) + [99]))
            },
            tools: [["function": ["name": "weather"] as [String: any Sendable]]],
            toolDispatch: { _ in
                readyContinuation.yield(())
                await gate.wait()
                try Task.checkCancellation()
                return "sunny"
            })
        let stream = session.streamDetails(to: "weather please")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        let id = try session.steer("give temperatures in Celsius")
        await gate.release()
        var applied: [UUID] = []
        var toolCount = 0
        var infos: [GenerateCompletionInfo] = []
        for try await event in stream {
            switch event {
            case .steering(.applied(let ids)): applied += ids
            case .toolCall: toolCount += 1
            case .info(let info): infos.append(info)
            default: break
            }
        }
        XCTAssertEqual(toolCount, 0)
        XCTAssertEqual(applied, [id])
        XCTAssertEqual(infos.map(\.stopReason), [.stop, .steered, .stop])
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        let toolContinuation = await messageIterator.next()
        let rendered = await messageIterator.next()
        XCTAssertEqual(toolContinuation?.map(\.role), [.user, .assistant, .tool])
        XCTAssertEqual(rendered?.map(\.role), [.user, .assistant, .tool, .assistant, .user])
        XCTAssertEqual(rendered?[2].content, "sunny")
        XCTAssertEqual(rendered?.last?.content, "give temperatures in Celsius")
    }

    func testInterruptKeepsTheReplyAndContinuesTheCache() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let gate = SteeringGate()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: AsyncStream<Int>.makeStream().continuation)
        let configuration = ModelConfiguration(id: "interrupt-test")
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let session = ChatSession(
            Self.makeModel(
                processor: processor, configuration: configuration, tokenizer: tokenizer),
            generateParameters: GenerateParameters(maxTokens: 8, temperature: 0),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let stream = session.streamDetails(to: "original task")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        let unapplied = try session.steer("never applied", policy: .nextStepBoundary)
        try session.interrupt()
        XCTAssertFalse(session.canSteer())
        await gate.release()

        var infos: [GenerateCompletionInfo] = []
        var failures: [SteeringFailure] = []
        for try await event in stream {
            if let info = event.info { infos.append(info) }
            if case .steering(.failed(let failure)) = event { failures.append(failure) }
            if case .steering(.applied) = event {
                XCTFail("An interrupted response applies nothing")
            }
        }
        XCTAssertEqual(infos.map(\.stopReason), [.interrupted])
        XCTAssertEqual(infos.first?.generationTokenCount, 1)
        XCTAssertEqual(failures.map(\.ids), [[unapplied]])
        XCTAssertEqual(failures.first?.reason, .responseEnded)
        XCTAssertThrowsError(try session.interrupt()) {
            XCTAssertEqual($0 as? SteeringError, .noActiveResponse)
        }

        let followup = try await collectGeneration(session.streamDetails(to: "next turn"))
        XCTAssertEqual(
            followup.info.cachedPromptTokenCount,
            infos.first.map { $0.promptTokenCount + $0.generationTokenCount })
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        let rendered = await messageIterator.next()
        XCTAssertEqual(rendered?.map(\.role), [.user, .assistant, .user])
    }

    func testInterruptAnswersToolResultsBeforeTheResponseEnds() async throws {
        let output = "{\"name\":\"weather\",\"arguments\":{}}"
        let tokenizer = LiteralTokenizer(output: output + "done")
        let configuration = ModelConfiguration(
            id: "interrupt-tool-test", eosTokenIds: [99], toolCallFormat: .json)
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let calls = TokenSequenceState(tokens: [0, 1])
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let session = ChatSession(
            model(processor: base),
            generateParameters: GenerateParameters(maxTokens: 100, temperature: 0),
            components: GenerationComponents {
                let text = calls.current == 0 ? output : "done"
                calls.advance()
                return ForceTokenSequenceProcessor(
                    state: TokenSequenceState(tokens: tokenizer.tokens(for: text) + [99]))
            },
            tools: [["function": ["name": "weather"] as [String: any Sendable]]],
            toolDispatch: { _ in
                readyContinuation.yield(())
                await gate.wait()
                return "sunny"
            })
        let stream = session.streamDetails(to: "weather please")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.interrupt()
        await gate.release()
        var infos: [GenerateCompletionInfo] = []
        for try await event in stream {
            if let info = event.info { infos.append(info) }
        }
        XCTAssertEqual(infos.map(\.stopReason), [.stop, .interrupted])
        XCTAssertEqual(infos.last?.generationTokenCount, 1)

        _ = try await session.respond(to: "thanks")
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        _ = await messageIterator.next()
        let rendered = await messageIterator.next()
        XCTAssertEqual(rendered?.map(\.role), [.user, .assistant, .tool, .assistant, .user])
    }

    func testSessionWithoutTranscriptCanStillBeInterrupted() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: AsyncStream<Int>.makeStream().continuation)
        let configuration = ModelConfiguration(id: "raw-cache-interrupt-test")
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: DefaultMessageGenerator())
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: configuration, tokenizer: tokenizer)
        let session = ChatSession(
            context, cache: try context.model.newCache(parameters: nil),
            generateParameters: GenerateParameters(maxTokens: 8, temperature: 0),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let stream = session.streamDetails(to: "hello")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.interrupt()
        await gate.release()

        var infos: [GenerateCompletionInfo] = []
        for try await event in stream {
            if let info = event.info { infos.append(info) }
        }
        XCTAssertEqual(infos.map(\.stopReason), [.interrupted])
        XCTAssertEqual(infos.first?.generationTokenCount, 1)
    }

    func testFailedSteeringPreparationRetainsCompletedToolResult() async throws {
        let output = "{\"name\":\"weather\",\"arguments\":{}}"
        let tokenizer = LiteralTokenizer(output: output + "done")
        let configuration = ModelConfiguration(
            id: "steering-tool-failure-test", eosTokenIds: [99], toolCallFormat: .json)
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let base = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration,
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let prepareGate = SteeringGate()
        await prepareGate.release()
        let processor = GatedSteeringProcessor(
            base: base, ready: AsyncStream<Void>.makeStream().continuation,
            gate: prepareGate, rejectInstruction: "fail preparation")
        let context = Self.makeModel(
            processor: processor, configuration: configuration, tokenizer: tokenizer)
        let calls = TokenSequenceState(tokens: [0, 1])
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let toolGate = SteeringGate()
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 100, temperature: 0),
            components: GenerationComponents {
                let text = calls.current == 0 ? output : "done"
                calls.advance()
                return ForceTokenSequenceProcessor(
                    state: TokenSequenceState(tokens: tokenizer.tokens(for: text) + [99]))
            },
            tools: [["function": ["name": "weather"] as [String: any Sendable]]],
            toolDispatch: { _ in
                readyContinuation.yield(())
                await toolGate.wait()
                return "sunny"
            })
        let stream = session.streamDetails(to: "weather please")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.steer("fail preparation")
        await toolGate.release()
        do {
            for try await _ in stream {}
            XCTFail("Expected preparation failure")
        } catch SteeringTestError.preparationFailed {
        }
        _ = try await session.respond(to: "recover")
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        _ = await messageIterator.next()
        let recovered = await messageIterator.next()
        XCTAssertEqual(recovered?.map(\.role), [.user, .assistant, .tool, .assistant, .user])
        XCTAssertEqual(recovered?[2].content, "sunny")
        XCTAssertEqual(recovered?.last?.content, "recover")
    }

    /// Manual tool handling is a supported pattern. An instruction that needs
    /// results the session cannot produce is reported, and the caller keeps the
    /// tool call it asked for.
    func testUnappliedSteeringReportsFailureAndKeepsTheResponse() async throws {
        let session = rejectionSession(output: "{\"name\":\"weather\",\"arguments\":{}}")
        let stream = session.streamDetails(to: "weather please")
        let id = try session.steer("also explain the forecast")
        var toolCount = 0
        var failures: [SteeringFailure] = []
        for try await event in stream {
            if case .toolCall = event { toolCount += 1 }
            if case .steering(.failed(let failure)) = event { failures.append(failure) }
        }
        XCTAssertEqual(toolCount, 1)
        XCTAssertEqual(failures.count, 1)
        XCTAssertEqual(failures.first?.ids, [id])
        XCTAssertEqual(failures.first?.instructions, ["also explain the forecast"])
        XCTAssertEqual(failures.first?.reason, .toolResultsRequired)
        XCTAssertThrowsError(try session.steer("late"))
    }

    func testSessionWithoutTranscriptRejectsSteeringUpFront() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(
            context, cache: try context.model.newCache(parameters: nil),
            generateParameters: GenerateParameters(maxTokens: 3))
        let stream = session.streamDetails(to: "hello")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        XCTAssertFalse(session.canSteer())
        XCTAssertThrowsError(try session.steer("more detail")) {
            XCTAssertEqual($0 as? SteeringError, .notSteerable)
        }
        await gate.release()
        var text = ""
        for try await event in stream {
            if let chunk = event.chunk { text += chunk }
            if case .steering = event { XCTFail("No instruction was accepted") }
        }
        XCTAssertFalse(text.isEmpty)
    }

    func testChainedSteeringAddsOneStepPerInstruction() async throws {
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gates = [SteeringGate(), SteeringGate(), SteeringGate()]
        await gates[2].release()
        let base = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(), configuration: ModelConfiguration(id: "chained"),
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let processor = SteppedSteeringProcessor(
            base: base, ready: readyContinuation, gates: SteeringGateSequence(gates))
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 4))
        let stream = session.streamDetails(to: "start")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        let first = try session.steer("more 1", policy: .nextStepBoundary)
        await gates[0].release()
        _ = await readyIterator.next()
        let second = try session.steer("more 2", policy: .nextStepBoundary)
        await gates[1].release()

        var infos: [GenerateCompletionInfo] = []
        var applied: [UUID] = []
        for try await event in stream {
            if let info = event.info { infos.append(info) }
            if case .steering(.applied(let ids)) = event { applied += ids }
        }
        XCTAssertEqual(applied, [first, second])
        XCTAssertEqual(infos.count, 3)
        XCTAssertEqual(infos.map(\.generationTokenCount), [4, 4, 4])
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        _ = await messageIterator.next()
        let rendered = await messageIterator.next()
        XCTAssertEqual(rendered?.map(\.role), [.user, .assistant, .user, .assistant, .user])
        XCTAssertEqual(rendered?.last?.content, "more 2")
    }

    func testLatestResponseTargetsExactlyOneResponse() async throws {
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(
            base: base, ready: AsyncStream<Void>.makeStream().continuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        XCTAssertNil(session.latestResponse)
        let first = session.streamDetails(to: "first")
        let firstID = session.latestResponse
        let second = session.streamDetails(to: "second")
        let secondID = session.latestResponse
        XCTAssertNotNil(firstID)
        XCTAssertNotEqual(firstID, secondID)

        var appliedToSecond: [UUID] = []
        let id = try session.steer("only the second", response: secondID)
        await gate.release()
        for try await _ in first {}
        for try await event in second {
            if case .steering(.applied(let ids)) = event { appliedToSecond += ids }
        }
        XCTAssertEqual(appliedToSecond, [id])
    }

    @MainActor
    func testActorOwnedRespondAcceptsSteering() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 3),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let response = Task { @MainActor in try await session.respond(to: "original") }
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.steer("continue", policy: .nextStepBoundary)
        await gate.release()
        let text = try await response.value
        await session.synchronize()
        XCTAssertEqual(
            text, String(repeating: base.tokenizer.decode(tokenIds: [7, 7, 7]), count: 2))
    }

    func testSteeringKeepsStandardStringStream() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 3),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let stream = session.streamResponse(to: "original")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.steer("continue", policy: .nextStepBoundary)
        await gate.release()
        var response = ""
        for try await chunk in stream { response += chunk }
        XCTAssertEqual(
            response, String(repeating: base.tokenizer.decode(tokenIds: [7, 7, 7]), count: 2))
        XCTAssertThrowsError(try session.steer("late"))
    }

    func testObservedResponseReportsSteeringAndEndsEarly() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 3),
            components: GenerationComponents {
                ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: [7]))
            })
        let stream = session.observe(to: "original", using: .logProbabilities())
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        let id = try session.steer("continue")
        await gate.release()
        var applied: [UUID] = []
        var infos: [GenerateCompletionInfo] = []
        var probabilityCount = 0
        for try await event in stream {
            if event.logProbabilities != nil { probabilityCount += 1 }
            if case .steering(.applied(let ids)) = event.generation { applied += ids }
            if let info = event.generation?.info { infos.append(info) }
        }
        XCTAssertEqual(applied, [id])
        XCTAssertEqual(infos.map(\.stopReason), [.steered, .length])
        XCTAssertEqual(probabilityCount, infos.map(\.generationTokenCount).reduce(0, +))
    }

    func testUnsteeredResponseStillSupportsManualTools() async throws {
        let session = rejectionSession(output: "{\"name\":\"weather\",\"arguments\":{}}")
        var calls = 0
        for try await event in session.streamDetails(to: "weather please") {
            if case .toolCall = event { calls += 1 }
            if case .steering(.applied) = event { XCTFail("No instruction was submitted") }
        }
        XCTAssertEqual(calls, 1)
    }

    private enum SteeringTestError: Error { case preparationFailed }

    func testFailedSteeringPreparationPreservesCommittedConversation() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let (messages, messageContinuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(), configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: messageContinuation))
        let processor = GatedSteeringProcessor(
            base: base, ready: readyContinuation, gate: gate, rejectInstruction: "fail preparation")
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        let stream = session.streamDetails(to: "original")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.steer("fail preparation")
        await gate.release()
        do {
            for try await event in stream {
                if case .steering(.applied) = event { XCTFail("Failed input cannot be applied") }
            }
            XCTFail("Expected preparation failure")
        } catch SteeringTestError.preparationFailed {
        }
        _ = try await session.respond(to: "recover")
        var messageIterator = messages.makeAsyncIterator()
        _ = await messageIterator.next()
        let recovered = await messageIterator.next()
        XCTAssertEqual(recovered?.map(\.role), [.user, .assistant, .user])
        XCTAssertEqual(recovered?.first?.content, "original")
        XCTAssertEqual(recovered?.last?.content, "recover")
        XCTAssertThrowsError(try session.steer("too late"))
    }

    func testCancelAndJoinTurnBeforeRunnerStarts() async throws {
        let session = ChatSession(model(), generateParameters: GenerateParameters(maxTokens: 3))
        let stream = session.streamDetails(to: "cancel immediately")
        let consumer = Task { for try await _ in stream {} }
        consumer.cancel()
        _ = await consumer.result
        await session.synchronize()
        XCTAssertThrowsError(try session.steer("late"))
        let result = try await session.respond(to: "new task")
        XCTAssertFalse(result.isEmpty)
    }

    func testCancelSteerableTurnWhilePreparingThenReuseSession() async throws {
        let (ready, readyContinuation) = AsyncStream<Void>.makeStream()
        let gate = SteeringGate()
        let base = TestInputProcessor()
        let processor = GatedSteeringProcessor(base: base, ready: readyContinuation, gate: gate)
        let context = Self.makeModel(
            processor: processor, configuration: base.configuration, tokenizer: base.tokenizer)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        let stream = session.streamDetails(to: "cancel me")
        var readyIterator = ready.makeAsyncIterator()
        _ = await readyIterator.next()
        try session.steer("pending instruction")
        let consumer = Task { for try await _ in stream {} }
        consumer.cancel()
        _ = await consumer.result
        await gate.release()
        await session.synchronize()
        XCTAssertThrowsError(try session.steer("late"))
        let result = try await session.respond(to: "new task")
        XCTAssertFalse(result.isEmpty)
    }

    private struct RecordedMessage: Equatable, Sendable {
        var role: Chat.Message.Role
        var content: String
    }

    private struct RecordingMessageGenerator: MessageGenerator {
        let continuation: AsyncStream<[RecordedMessage]>.Continuation

        func generate(messages: [Chat.Message]) -> [Message] {
            continuation.yield(messages.map { .init(role: $0.role, content: $0.content) })

            return DefaultMessageGenerator().generate(messages: messages)
        }
    }

    /// Produces a transcript token stream where a rendered follow-up is an
    /// exact extension of the prompt and generated tokens from the prior turn.
    private struct PrefixPreservingTokenizer: Tokenizer {
        let renderedLengthContinuation: AsyncStream<Int>.Continuation
        var rewritesPrefixOnContinuation = false
        var rewritesCachedTailOnContinuation = false

        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil
        var eosTokenId: Int? { 101 }
        var unknownTokenId: Int? { 102 }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            text.unicodeScalars.map { scalar in
                if (0xE000 ..< 0xE064).contains(Int(scalar.value)) {
                    return Int(scalar.value) - 0xE000
                }
                return Int(scalar.value) % 80 + 1
            }
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            String(
                String.UnicodeScalarView(
                    tokenIds.compactMap { UnicodeScalar(0xE000 + $0) }))
        }

        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? {
            UnicodeScalar(0xE000 + id).map(String.init)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            var tokens: [Int] = []
            for message in messages {
                let role = message["role"] as? String
                let content = message["content"] as? String ?? ""
                switch role {
                case "system":
                    tokens.append(96)
                case "user":
                    tokens.append(97)
                case "tool":
                    tokens.append(98)
                case "assistant":
                    tokens.append(94)
                default:
                    tokens.append(99)
                }
                tokens.append(contentsOf: encode(text: content, addSpecialTokens: false))
                if role != "assistant" {
                    tokens.append(95)
                }
            }
            tokens.append(94)  // assistant generation marker
            if rewritesPrefixOnContinuation {
                tokens.insert(messages.count > 1 ? 93 : 92, at: 0)
            }
            if rewritesCachedTailOnContinuation, let marker = tokens.firstIndex(of: 94) {
                tokens[marker] = messages.count > 1 ? 93 : 92
            }

            renderedLengthContinuation.yield(tokens.count)
            return tokens
        }
    }

    private struct MediaAwareInputProcessor: UserInputProcessor {
        let tokenizer: Tokenizer
        let configuration = ModelConfiguration(id: "test")
        let messageGenerator = DefaultMessageGenerator()

        func prepare(input: UserInput) throws -> LMInput {
            let messages = messageGenerator.generate(from: input)
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages,
                tools: input.tools,
                additionalContext: input.additionalContext)
            let image =
                input.images.isEmpty
                ? nil : LMInput.ProcessedImage(pixels: MLXArray([Float(0)]))
            return LMInput(text: .init(tokens: MLXArray(tokens)), image: image)
        }
    }

    private struct MaskedInputProcessor: UserInputProcessor {
        let tokenizer: Tokenizer
        let configuration = ModelConfiguration(id: "test")
        let messageGenerator = DefaultMessageGenerator()

        func prepare(input: UserInput) throws -> LMInput {
            let messages = messageGenerator.generate(from: input)
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages,
                tools: input.tools,
                additionalContext: input.additionalContext)
            let mask = MLXArray(Array(repeating: 1, count: tokens.count))
                .reshaped(1, tokens.count)
            return LMInput(text: .init(tokens: MLXArray(tokens), mask: mask))
        }
    }

    private struct GatedInputProcessor: UserInputProcessor {
        let entered: AsyncStream<Void>.Continuation
        let release: AsyncStream<Void>

        func prepare(input: UserInput) async throws -> LMInput {
            entered.yield(())
            for await _ in release { break }
            return try TestInputProcessor().prepare(input: input)
        }
    }

    /// The synthetic text model does not consume attention masks itself.
    /// Strip the mask only after `ChatSession` has made its cache-reuse
    /// decision so the regression test can exercise that decision with a
    /// valid masked processor input.
    private final class MaskTolerantLanguageModel: Module, LanguageModel, ModelComponentsProviding {
        let base: any LanguageModel
        let vision: OnDemandComponent<Module>?

        init(_ base: any LanguageModel, vision: OnDemandComponent<Module>? = nil) {
            self.base = base
            self.vision = vision
            super.init()
        }

        var modelComponents: [ModelComponent: [CheckpointComponent]] { [:] }
        var onDemandComponents: [AnyOnDemandComponent] { vision.map { [$0] } ?? [] }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            if input.image != nil { _ = try vision?.load() }
            return try base.prepare(
                LMInput(tokens: input.text.tokens),
                cache: cache,
                state: state,
                prefill: prefill)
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

    /// A model that opts into append-only media cache reuse.
    ///
    /// The synthetic text model underneath cannot consume a media payload, so the
    /// split keeps the token suffix and the payload is stripped in `prepare` -- the
    /// same shape as `MaskTolerantLanguageModel`. What these tests measure is
    /// `ChatSession`'s decision, which is made before the model is called.
    private final class SplittingLanguageModel: Module, LanguageModel, PreparedInputSplitting {
        let base: any LanguageModel
        let declinesToSplit: Bool

        init(_ base: any LanguageModel, declinesToSplit: Bool = false) {
            self.base = base
            self.declinesToSplit = declinesToSplit
            super.init()
        }

        func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
            -> LMInput?
        {
            guard !declinesToSplit else { return nil }
            let ids = input.text.tokens.asArray(Int.self)
            guard prefixTokenCount > 0, prefixTokenCount < ids.count else { return nil }
            return LMInput(
                text: .init(tokens: MLXArray(Array(ids[prefixTokenCount...]))),
                image: input.image)
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            try base.prepare(
                LMInput(tokens: input.text.tokens),
                cache: cache,
                state: state,
                prefill: prefill)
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

    private struct PeerWithLostRingHistory: PipelineTransport {
        func receive(like x: MLXArray, from rank: Int) -> MLXArray { x }
        func send(_ x: MLXArray, to rank: Int) -> MLXArray { x }
        func allGather(_ x: MLXArray) -> MLXArray { x }
        func allMin(_ x: MLXArray) -> MLXArray { x }
        func allMax(_ x: MLXArray) -> MLXArray { MLXArray([Int32(1)]) }
    }

    private final class RingTestModel: Module, PipelineParallelModel {
        let preparedImages: AsyncStream<Bool>.Continuation
        let pipelineStage: PipelineStage?

        init(preparedImages: AsyncStream<Bool>.Continuation, pipelineStage: PipelineStage?) {
            self.preparedImages = preparedImages
            self.pipelineStage = pipelineStage
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            preparedImages.yield(input.image != nil)
            let length = input.text.cacheSequenceLength
            (cache.first as? RingSlidingKVCache)?.beginPrefill(promptLength: length)
            let output = self(input.text, cache: cache, state: state)
            prefill.progress?(length, length)
            try Task.checkCancellation()
            return .logits(output)
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            let tokens = input.tokens.reshaped(1, 1, -1, 1)
            _ = cache?.first?.update(keys: tokens, values: tokens)
            let logits = (MLXArray(0 ..< Int32(100)) .== 11).asType(.float32).reshaped(1, 1, 100)
            return LMOutput(logits: logits, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            [RingSlidingKVCache(windowSize: 2)]
        }
    }

    private func ringSessionContext(
        preparedImages: AsyncStream<Bool>.Continuation, pipelineStage: PipelineStage? = nil
    ) -> ModelContext {
        let (_, renderedLengths) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: renderedLengths)
        return ModelContext(
            configuration: .init(id: "test-ring"),
            model: RingTestModel(preparedImages: preparedImages, pipelineStage: pipelineStage),
            processor: MediaAwareInputProcessor(tokenizer: tokenizer), tokenizer: tokenizer)
    }

    /// A conformer that honors the protocol's shape but not its contract: it returns
    /// a suffix starting `extraDrop` tokens past the boundary it was handed. It never
    /// returns `nil`, so a nil-only check would let it through.
    private final class MisSplittingLanguageModel: Module, LanguageModel,
        PreparedInputSplitting
    {
        let base: any LanguageModel
        let extraDrop: Int

        init(_ base: any LanguageModel, extraDrop: Int) {
            self.base = base
            self.extraDrop = extraDrop
            super.init()
        }

        func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
            -> LMInput?
        {
            let ids = input.text.tokens.asArray(Int.self)
            let wrongStart = prefixTokenCount + extraDrop
            guard wrongStart > 0, wrongStart < ids.count else { return nil }
            return LMInput(
                text: .init(tokens: MLXArray(Array(ids[wrongStart...]))),
                image: input.image)
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            try base.prepare(
                LMInput(tokens: input.text.tokens),
                cache: cache,
                state: state,
                prefill: prefill)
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

    /// Counts `KVCache.copy()` calls across every cache a model creates.
    private final class CopyCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        func increment() {
            lock.withLock { count += 1 }
        }

        var value: Int {
            lock.withLock { count }
        }
    }

    private final class CacheReference: @unchecked Sendable {
        weak var value: BaseKVCache?

        init(_ cache: KVCache) {
            value = cache as? BaseKVCache
        }
    }

    private final class CopyCountingCache: KVCacheSimple {
        let copies: CopyCounter

        init(copies: CopyCounter) {
            self.copies = copies
            super.init()
        }

        override func copy() -> any KVCache {
            copies.increment()
            return super.copy()
        }
    }

    /// Serves `base` over caches that count their copies.
    private final class CopyCountingLanguageModel: Module, LanguageModel {
        let base: any LanguageModel
        let copies: CopyCounter

        init(_ base: any LanguageModel, copies: CopyCounter) {
            self.base = base
            self.copies = copies
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            try base.prepare(input, cache: cache, state: state, prefill: prefill)
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            base(input, cache: cache, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters).map { _ in
                CopyCountingCache(copies: copies)
            }
        }
    }

    private struct EmptyChatTemplateTokenizer: Tokenizer {
        var bosToken: String? = nil
        var eosToken: String? = nil
        var unknownToken: String? = nil
        var eosTokenId: Int? { 101 }
        var unknownTokenId: Int? { 102 }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            []
        }
    }

    private struct UnexpectedDraftModelLoadError: Error {}

    private struct PreparedImageInputProcessor: UserInputProcessor {
        private let base = TestInputProcessor()

        func prepare(input: UserInput) throws -> LMInput {
            let text = try base.prepare(input: input).text
            return LMInput(
                text: text,
                image: .init(pixels: MLXArray.zeros([1, 1, 1, 1])))
        }
    }

    /// Attaches media to the first prepared turn only. That turn refuses speculation and drops
    /// the draft cache; later text-only turns are what should be able to pick it back up.
    ///
    /// `@unchecked Sendable` because the counter is serialised by the lock.
    private final class FirstTurnImageInputProcessor: UserInputProcessor, @unchecked Sendable {
        private let base: TestInputProcessor
        private let lock = NSLock()
        private var prepared = 0

        init(base: TestInputProcessor) {
            self.base = base
        }

        private func consumeFirst() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            prepared += 1
            return prepared == 1
        }

        func prepare(input: UserInput) async throws -> LMInput {
            let text = try base.prepare(input: input).text
            guard consumeFirst() else { return LMInput(text: text) }
            return LMInput(
                text: text,
                image: .init(pixels: MLXArray.zeros([1, 1, 1, 1])))
        }
    }

    /// A model that hands back model state on every prefill, the way the Qwen
    /// vision families and GLM-OCR hand back an M-RoPE anchor. The state is
    /// what a session has to carry across turns and persist with its cache;
    /// this stands in for a VLM without needing image inputs.
    private final class StateProducingModel: Module, LanguageModel, KVCacheDimensionProvider {
        static let anchorKey = LMOutput.Key<MLXArray>("test.ropeDeltas")

        @ModuleInfo var inner: Gemma3TextModel
        let prefillStates: AsyncStream<Int?>.Continuation?

        var kvHeads: [Int] { (inner as? KVCacheDimensionProvider)?.kvHeads ?? [] }
        var kvCacheStart: KVCacheStart { .deferred }

        init(
            _ inner: Gemma3TextModel, prefillStates: AsyncStream<Int?>.Continuation? = nil
        ) {
            self.inner = inner
            self.prefillStates = prefillStates
        }

        private func batched(_ tokens: MLXArray) -> MLXArray {
            tokens.ndim == 1 ? tokens[.newAxis, 0...] : tokens
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            prefillStates?.yield(state?[Self.anchorKey]?.item(Int.self))
            let logits = inner(batched(input.text.tokens), cache: cache.isEmpty ? nil : cache)
            // Carry a seeded anchor forward, or start one at zero — the shape
            // of every wired model's cold prefill.
            var produced = LMOutput.State()
            produced[Self.anchorKey] = state?[Self.anchorKey] ?? MLXArray([Int32(0)])
            let total = input.text.tokens.dim(-1)
            prefill.progress?(total, total)
            return .logits(LMOutput(logits: logits, state: produced))
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            LMOutput(logits: inner(batched(input.tokens), cache: cache), state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try inner.newCache(parameters: parameters)
        }
    }

    /// Advances its state on every decode step, not just on prefill. A session
    /// must carry the state the model actually ended on.
    private final class DecodeStateAdvancingModel: Module, LanguageModel, KVCacheDimensionProvider {
        static let stepKey = LMOutput.Key<MLXArray>("test.decodeSteps")

        @ModuleInfo var inner: Gemma3TextModel

        var kvHeads: [Int] { (inner as? KVCacheDimensionProvider)?.kvHeads ?? [] }
        var kvCacheStart: KVCacheStart { .deferred }

        init(_ inner: Gemma3TextModel) {
            self.inner = inner
        }

        private func batched(_ tokens: MLXArray) -> MLXArray {
            tokens.ndim == 1 ? tokens[.newAxis, 0...] : tokens
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            let logits = inner(batched(input.text.tokens), cache: cache.isEmpty ? nil : cache)
            var produced = LMOutput.State()
            produced[Self.stepKey] = state?[Self.stepKey] ?? MLXArray([Int32(0)])
            let total = input.text.tokens.dim(-1)
            prefill.progress?(total, total)
            return .logits(LMOutput(logits: logits, state: produced))
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            var advanced = LMOutput.State()
            advanced[Self.stepKey] = (state?[Self.stepKey] ?? MLXArray([Int32(0)])) + 1
            return LMOutput(logits: inner(batched(input.tokens), cache: cache), state: advanced)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try inner.newCache(parameters: parameters)
        }
    }

    private static func makeDecodeStateAdvancingModel() -> ModelContext {
        let base = makeModel()
        guard let inner = base.model as? Gemma3TextModel else {
            fatalError("expected the test model to be a Gemma3TextModel")
        }
        return .init(
            configuration: base.configuration,
            model: DecodeStateAdvancingModel(inner),
            processor: base.processor,
            tokenizer: base.tokenizer)
    }

    /// A state-producing model that takes its anchor back to a shorter prefix,
    /// or declines to, the way a Qwen VL model declines a prefix holding media.
    private final class StateRewindingModel: Module, LanguageModel, ModelStateRewinding {
        let base: any LanguageModel
        let declinesToRewind: Bool

        init(_ base: any LanguageModel, declinesToRewind: Bool) {
            self.base = base
            self.declinesToRewind = declinesToRewind
            super.init()
        }

        func rewoundState(
            _ state: LMOutput.State, keeping prefix: [Int], dropping dropped: [Int]
        ) -> LMOutput.State? {
            guard !declinesToRewind else { return nil }
            var rewound = LMOutput.State()
            rewound[StateProducingModel.anchorKey] = MLXArray([Int32(0)])
            return rewound
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            try base.prepare(input, cache: cache, state: state, prefill: prefill)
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

    private static func makeStateProducingModel(
        processor: TestInputProcessor = TestInputProcessor()
    ) -> ModelContext {
        let base = makeModel(processor: processor)
        guard let inner = base.model as? Gemma3TextModel else {
            fatalError("expected the test model to be a Gemma3TextModel")
        }
        return .init(
            configuration: base.configuration,
            model: StateProducingModel(inner),
            processor: base.processor,
            tokenizer: base.tokenizer)
    }

    private actor DraftModelLoadCounter {
        private var count = 0

        func increment() {
            count += 1
        }

        var value: Int {
            count
        }
    }

    private static func makeModel(
        processor: any UserInputProcessor,
        configuration: ModelConfiguration,
        tokenizer: any Tokenizer
    )
        -> ModelContext
    {
        let config = Gemma3TextConfiguration.smallConfiguration(
            vocabularySize: 100)
        let model = Gemma3TextModel(config)
        quantize(model: model, groupSize: 64, bits: 4)

        // Force evaluation of all model weights before concurrent usage
        // This ensures all weight promises are realized and avoids race conditions
        eval(model)

        return .init(
            configuration: configuration,
            model: model,
            processor: processor,
            tokenizer: tokenizer)
    }

    private static func makeModel(processor: TestInputProcessor = TestInputProcessor())
        -> ModelContext
    {
        makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
    }

    private func model(processor: TestInputProcessor = TestInputProcessor()) -> ModelContext {
        Self.makeModel(processor: processor)
    }

    private func model(processor: MediaAwareInputProcessor) -> ModelContext {
        Self.makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
    }

    private func model(
        processor: MediaAwareInputProcessor, splitting: Bool, declinesToSplit: Bool = false
    ) -> ModelContext {
        var context = Self.makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
        if splitting {
            context.model = SplittingLanguageModel(
                context.model, declinesToSplit: declinesToSplit)
        }
        return context
    }

    private func model(processor: MaskedInputProcessor) -> ModelContext {
        var context = Self.makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
        context.model = MaskTolerantLanguageModel(context.model)
        return context
    }

    private func collectGeneration(
        _ stream: AsyncThrowingStream<Generation, Error>
    ) async throws -> (text: String, info: GenerateCompletionInfo) {
        var text = ""
        var completionInfo: GenerateCompletionInfo?
        for try await item in stream {
            if let chunk = item.chunk {
                text += chunk
            }
            if let info = item.info {
                completionInfo = info
            }
        }
        return (text, try XCTUnwrap(completionInfo))
    }

    /// The values a realized cache holds, read out so they can leave the session.
    private static func cachedValues(_ cache: [KVCache]?) -> [[Float]] {
        (cache ?? []).flatMap(\.state).map { $0.asType(.float32).asArray(Float.self) }
    }

    private let generationParameters = GenerateParameters(maxTokens: 50)

    private let targetLength = 1

    func testExistingSessionAPIAndExhaustiveEventSwitchesRemainCompatible() async throws {
        func classify(_ error: ChatSessionError) -> Int {
            switch error {
            case .noCacheAvailable: 0
            case .emptyPreparedInput: 1
            case .kvCacheConfigurationChanged: 2
            case .noHistoryAvailable: 3
            }
        }
        func classify(_ event: Generation) -> Int {
            switch event {
            case .chunk: 0
            case .toolCall: 1
            case .rejectedToolCall: 2
            case .info: 3
            case .reasoning: 4
            case .steering: 5
            }
        }
        func classify(_ event: TokenGeneration) -> Int {
            switch event {
            case .token: 0
            case .info: 1
            }
        }
        XCTAssertEqual(classify(ChatSessionError.noCacheAvailable), 0)
        XCTAssertEqual(classify(ChatSessionError.emptyPreparedInput), 1)
        XCTAssertEqual(classify(ChatSessionError.noHistoryAvailable), 3)
        XCTAssertEqual(
            classify(ChatSessionError.kvCacheConfigurationChanged(previous: nil, requested: nil)), 2
        )
        XCTAssertEqual(classify(Generation.chunk("text")), 0)
        XCTAssertEqual(classify(Generation.reasoning("thought")), 4)
        XCTAssertEqual(classify(TokenGeneration.token(1)), 0)

        let session = ChatSession(
            model(), generateParameters: GenerateParameters(maxTokens: 1, temperature: 0),
            components: GenerationComponents { ForceTokenProcessor(token: 1) })
        let promptDetails:
            (String, Chat.Message.Role, [UserInput.Image], [UserInput.Video], [UserInput.Audio]) ->
                AsyncThrowingStream<Generation, Error> = session.streamDetails
        let messageDetails: ([Chat.Message]) -> AsyncThrowingStream<Generation, Error> = session
            .streamDetails
        let prompt = try await collectGeneration(promptDetails("first", .user, [], [], []))
        let messages = try await collectGeneration(messageDetails([.user("second")]))
        XCTAssertEqual(prompt.info.generationTokenCount, 1)
        XCTAssertEqual(messages.info.generationTokenCount, 1)
    }

    private func collectObservedGeneration(
        _ stream: AsyncThrowingStream<LogProbabilityGeneration<Generation>, Error>
    ) async throws -> (
        text: String, info: GenerateCompletionInfo, probabilities: [GenerateTokenLogProbabilities]
    ) {
        var text = ""
        var info: GenerateCompletionInfo?
        var probabilities: [GenerateTokenLogProbabilities] = []
        for try await event in stream {
            XCTAssertNotEqual(event.generation != nil, event.logProbabilities != nil)
            if let values = event.logProbabilities { probabilities.append(values) }
            if let generation = event.generation {
                if let chunk = generation.chunk { text += chunk }
                if let completion = generation.info { info = completion }
            }
        }
        return (text, try XCTUnwrap(info), probabilities)
    }

    func testTokenObservationPreservesCachedContinuationAndIsScopedToTheCall() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        defer { continuation.finish() }
        let processor = TestInputProcessor(
            tokenizer: PrefixPreservingTokenizer(renderedLengthContinuation: continuation),
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let container = ModelContainer(context: model(processor: processor))
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let components = GenerationComponents { ForceTokenProcessor(token: 1) }
        let plain = ChatSession(container, generateParameters: parameters, components: components)
        let observed = ChatSession(
            container, generateParameters: parameters, components: components)
        for prompt in ["first", "second"] {
            let expected = try await collectGeneration(plain.streamDetails(to: prompt))
            let actual = try await collectObservedGeneration(
                observed.observe(
                    to: prompt, using: .logProbabilities(topCount: 4)))
            XCTAssertEqual(actual.text, expected.text)
            XCTAssertEqual(actual.info.generationTokenCount, expected.info.generationTokenCount)
            XCTAssertEqual(actual.info.cachedPromptTokenCount, expected.info.cachedPromptTokenCount)
            if prompt == "second" { XCTAssertGreaterThan(actual.info.cachedPromptTokenCount, 0) }
            XCTAssertEqual(actual.probabilities.count, 3)
            XCTAssertTrue(
                actual.probabilities.allSatisfy {
                    $0.chosen.token == 1 && $0.chosen.logProbability == 0
                        && $0.topLogProbabilities.count == 4
                })
            XCTAssertNil(observed.generateParameters.logProbabilities)
        }
        let ordinary = try await collectGeneration(
            observed.streamDetails(to: "without observation"))
        XCTAssertEqual(ordinary.info.generationTokenCount, 3)
    }

    func testTokenObservationOmitsStopAndLookaheadForBothEntryPoints() async throws {
        for limit in [1, 3, 4, 10] {
            let session = rejectionSession(output: "abc")
            session.generateParameters.maxTokens = limit
            let stream =
                limit.isMultiple(of: 2)
                ? session.observe(
                    to: [.user("test")],
                    using: .logProbabilities(topCount: 0))
                : session.observe(
                    to: "test", using: .logProbabilities(topCount: 0))
            let result = try await collectObservedGeneration(stream)
            XCTAssertEqual(result.text, String("abc".prefix(min(limit, 3))))
            XCTAssertEqual(result.probabilities.count, result.info.generationTokenCount)
            XCTAssertEqual(result.probabilities.count, min(limit, 3))
            XCTAssertTrue(
                result.probabilities.allSatisfy {
                    $0.topLogProbabilities.isEmpty && $0.chosen.logProbability == 0
                })
            XCTAssertFalse(result.probabilities.contains { $0.chosen.token == 99 })
        }
    }

    func testTokenObservationOverridesReportingOnlyForThisCall() async throws {
        let session = rejectionSession(output: "abc")
        session.generateParameters.logProbabilities = 3
        let result = try await collectObservedGeneration(
            session.observe(
                to: "test", using: .logProbabilities(topCount: 0)))
        XCTAssertEqual(result.text, "abc")
        XCTAssertEqual(result.probabilities.count, 3)
        XCTAssertTrue(result.probabilities.allSatisfy { $0.topLogProbabilities.isEmpty })
        XCTAssertEqual(session.generateParameters.logProbabilities, 3)
    }

    func testTextTransformerPreservesReportingForBothEntryPoints() async throws {
        let session = rejectionSession(output: "abc")
        session.generateParameters.logProbabilities = 3
        let validations = CallCounter()
        session.components.parameterValidator = { parameters in
            XCTAssertEqual(parameters.logProbabilities, 3)
            validations.increment()
        }
        for structured in [false, true] {
            let stream =
                structured
                ? session.observe(
                    to: [.user("test")], using: .text)
                : session.observe(to: "test", using: .text)
            let result = try await collectGeneration(stream)
            XCTAssertEqual(result.text, "abc")
            XCTAssertEqual(result.info.generationTokenCount, 3)
            XCTAssertEqual(session.generateParameters.logProbabilities, 3)
        }
        XCTAssertEqual(validations.value, 2)
        session.components.parameterValidator = nil
        let observed = try await collectObservedGeneration(
            session.observe(to: "test", using: .logProbabilities()))
        XCTAssertEqual(observed.probabilities.count, 3)
    }

    func testTransformersAreCapturedForEachRequest() async throws {
        let session = rejectionSession(output: "abc")
        var transformer = LogProbabilityGenerationTransformer()
        let stream = session.observe(to: "first", using: transformer)
        transformer.topCount = 2
        let first = try await collectObservedGeneration(stream)
        let second = try await collectObservedGeneration(
            session.observe(to: "second", using: transformer))
        XCTAssertEqual(first.probabilities.count, 3)
        XCTAssertEqual(second.probabilities.count, 3)
        XCTAssertTrue(first.probabilities.allSatisfy { $0.topLogProbabilities.isEmpty })
        XCTAssertTrue(second.probabilities.allSatisfy { $0.topLogProbabilities.count == 2 })
        XCTAssertNil(session.generateParameters.logProbabilities)
    }

    func testOrdinarySpeculationDoesNotRequireUnusedLogProbabilities() async throws {
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()), numDraftTokens: 2),
            generateParameters: GenerateParameters(
                maxTokens: 3, temperature: 0, logProbabilities: 2),
            components: GenerationComponents { ForceTokenProcessor(token: 1) })
        for prompt in ["first", "second"] {
            let result = try await collectGeneration(session.streamDetails(to: prompt))
            XCTAssertEqual(result.info.generationTokenCount, 3)
        }
        XCTAssertEqual(session.generateParameters.logProbabilities, 2)
    }

    func testTextTransformerAllowsActiveSpeculation() async throws {
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()), numDraftTokens: 2),
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0),
            components: GenerationComponents { ForceTokenProcessor(token: 1) })
        _ = try await collectGeneration(session.streamDetails(to: "warm"))
        let result = try await collectGeneration(
            session.observe(to: "test", using: .text))
        XCTAssertEqual(result.info.generationTokenCount, 3)
    }

    func testCustomTransformerConfiguresOnlyItsRequestAndPreservesCustomOutput() async throws {
        let session = rejectionSession(output: "abc")
        session.generateParameters.maxTokens = 10
        let factories = TransformerFactoryCount()
        for structured in [false, true] {
            let transformer = TokenCountingTransformer(factories: factories, maxTokens: 2)
            let stream =
                structured
                ? session.observe(to: [.user("test")], using: transformer)
                : session.observe(to: "test", using: transformer)
            var indices: [Int] = []
            var text = ""
            var completion: GenerateCompletionInfo?
            for try await event in stream {
                switch event {
                case .token(let index): indices.append(index)
                case .output(let generation, let count):
                    if let chunk = generation.chunk { text += chunk }
                    if let info = generation.info {
                        completion = info
                        XCTAssertEqual(count, 2)
                    }
                }
            }
            XCTAssertEqual(indices, [1, 2])
            XCTAssertEqual(text, "ab")
            XCTAssertEqual(completion?.generationTokenCount, 2)
            XCTAssertEqual(session.generateParameters.maxTokens, 10)
        }
        XCTAssertEqual(factories.value, 2)
        let ordinary = try await collectGeneration(session.streamDetails(to: "ordinary"))
        XCTAssertEqual(ordinary.text, "abc")
    }

    func testCustomTransformerWorksWithActiveSpeculation() async throws {
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()), numDraftTokens: 2),
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0),
            components: GenerationComponents { ForceTokenProcessor(token: 1) })
        let factories = TransformerFactoryCount()
        for prompt in ["first", "second"] {
            var indices: [Int] = []
            var completion: GenerateCompletionInfo?
            for try await event in session.observe(
                to: prompt, using: TokenCountingTransformer(factories: factories))
            {
                if case .token(let index) = event { indices.append(index) }
                if let info = event.generation?.info { completion = info }
            }
            XCTAssertEqual(indices, [1, 2, 3])
            XCTAssertEqual(completion?.generationTokenCount, 3)
        }
        XCTAssertEqual(factories.value, 2)
    }

    @MainActor
    func testTokenObservationStopsAfterCancellationAndReleasesTheCache() async throws {
        let session = ChatSession(
            model(), generateParameters: GenerateParameters(maxTokens: 1000, temperature: 0),
            components: GenerationComponents { ForceTokenProcessor(token: 1) })
        let (observations, continuation) = AsyncStream<Void>.makeStream()
        var count = 0
        let task = Task {
            for try await event in session.observe(
                to: "test", using: .logProbabilities(topCount: 1))
            {
                if event.logProbabilities != nil {
                    count += 1
                    continuation.yield(())
                }
            }
        }
        var iterator = observations.makeAsyncIterator()
        let first = await iterator.next()
        XCTAssertNotNil(first)
        task.cancel()
        _ = await task.result
        continuation.finish()
        session.generateParameters.maxTokens = 1
        var completion: GenerateCompletionInfo?
        for try await event in session.streamDetails(to: "again") {
            if let info = event.info { completion = info }
        }
        XCTAssertEqual(completion?.generationTokenCount, 1)
        XCTAssertGreaterThan(count, 0)
        XCTAssertLessThan(count, 1000)
    }

    func testTokenObservationReportsProcessedValuesWithAndWithoutSpeculation() async throws {
        for fallback in [false, true] {
            let session = ChatSession(
                model(),
                speculativeDecoding: SpeculativeDecodingConfig(
                    draftModel: ModelContainer(context: model()), numDraftTokens: 2,
                    memoryPolicy: fallback
                        ? SpeculativeDecodingMemoryPolicy(limitBytes: 0, action: .fallbackToDefault)
                        : nil),
                generateParameters: GenerateParameters(maxTokens: 3, temperature: 0),
                components: GenerationComponents { ForceTokenProcessor(token: 1) })
            let warm = try await collectGeneration(session.streamDetails(to: "warm"))
            XCTAssertEqual(warm.info.generationTokenCount, 3)
            let result = try await collectObservedGeneration(
                session.observe(
                    to: "test", using: .logProbabilities(topCount: 1)))
            XCTAssertEqual(
                result.info.speculativeDecodingFallbackReason,
                fallback ? .memoryBudgetExceeded : nil)
            XCTAssertEqual(result.info.speculativeDecodingTelemetry == nil, fallback)
            XCTAssertEqual(result.probabilities.count, result.info.generationTokenCount)
            XCTAssertEqual(result.probabilities.count, 3)
            for values in result.probabilities {
                XCTAssertEqual(values.chosen, .init(token: 1, logProbability: 0))
                XCTAssertEqual(values.topLogProbabilities, [values.chosen])
            }
            let resumed = try await collectGeneration(session.streamDetails(to: "resume"))
            XCTAssertEqual(resumed.info.generationTokenCount, 3)
        }
    }

    func testTokenObservationPreservesRejectionAndPreventsPartialToolDispatch() async throws {
        for automatic in [false, true] {
            let dispatched = CallCounter()
            let dispatch: @Sendable (ToolCall) async throws -> String = { _ in
                dispatched.increment()
                return "unexpected"
            }
            let session = rejectionSession(
                output: #"<tool_call>{"name":"allowed","arguments":{}}</tool_call><tool_call>{"#,
                tools: [["function": ["name": "allowed"] as [String: any Sendable]]],
                toolDispatch: automatic ? dispatch : nil)
            var rejection: RejectedToolCall?
            var completion: GenerateCompletionInfo?
            var tokenCount = 0
            do {
                for try await event in session.observe(
                    to: "test", using: .logProbabilities(topCount: 0))
                {
                    if event.logProbabilities != nil { tokenCount += 1 }
                    if let generation = event.generation {
                        if let value = generation.rejectedToolCall { rejection = value }
                        if let value = generation.info { completion = value }
                    }
                }
                XCTAssertFalse(automatic)
            } catch let error as RejectedToolCallError {
                XCTAssertTrue(automatic)
                XCTAssertEqual(error.rejection.reason, .incompleteOutput)
            }
            XCTAssertEqual(rejection?.reason, .incompleteOutput)
            XCTAssertEqual(completion?.rejectedToolCallCount, 1)
            XCTAssertEqual(tokenCount, completion?.generationTokenCount)
            XCTAssertEqual(dispatched.value, 0)
        }
    }

    func testChatSessionSync() async throws {
        let model = model()
        let session = ChatSession(model, generateParameters: generationParameters)

        let result1 = try await session.respond(to: "hello")
        XCTAssertGreaterThan(result1.count, targetLength, result1)
        let result2 = try await session.respond(to: "hello again")
        XCTAssertGreaterThan(result2.count, targetLength, result2)
    }

    func testChatSessionAsync() async throws {
        let model = model()
        let session = ChatSession(model, generateParameters: generationParameters)

        var result1 = ""
        for try await part in session.streamResponse(to: "hello") {
            result1 += part
        }
        XCTAssertGreaterThan(result1.count, targetLength, result1)

        var result2 = ""
        for try await part in session.streamResponse(to: "hello again") {
            result2 += part
        }
        XCTAssertGreaterThan(result2.count, targetLength, result2)
    }

    func testChatSessionRespondToMessages() async throws {
        let session = ChatSession(model(), generateParameters: generationParameters)

        let result = try await session.respond(to: [
            .user("hello"),
            .assistant("hi"),
            .user("hello again"),
        ])
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    func testChatSessionStreamResponseToMessages() async throws {
        let session = ChatSession(model(), generateParameters: generationParameters)

        var result = ""
        for try await part in session.streamResponse(to: [
            .user("hello"),
            .assistant("hi"),
            .user("hello again"),
        ]) {
            result += part
        }
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    func testChangingInstructionsUpdatesRetainedConversation() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(),
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let session = ChatSession(
            model(processor: processor),
            instructions: "first instruction",
            generateParameters: GenerateParameters(maxTokens: 1))

        _ = try await session.respond(to: "first question")
        session.instructions = "replacement instruction"
        _ = try await session.respond(to: "second question")
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages {
            calls.append(call)
        }

        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0].map(\.role), [.system, .user])
        XCTAssertEqual(calls[0].first?.content, "first instruction")
        XCTAssertEqual(calls[1].map(\.role), [.system, .user, .assistant, .user])
        XCTAssertEqual(calls[1].first?.content, "replacement instruction")
        XCTAssertFalse(calls[1].contains { $0.content == "first instruction" })
    }

    func testEmptyGenerationRollsBackIncompleteTurn() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(),
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 0))

        let firstResponse = try await session.respond(to: "first question")
        let secondResponse = try await session.respond(to: "second question")
        XCTAssertEqual(firstResponse, "")
        XCTAssertEqual(secondResponse, "")
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages {
            calls.append(call)
        }

        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0].map(\.role), [.user])
        XCTAssertEqual(calls[1].map(\.role), [.user])
        XCTAssertEqual(calls[1].first?.content, "second question")
    }

    /// A turn that produces only reasoning is still a turn.
    ///
    /// Reasoning is deliberately excluded from the recorded assistant content, so a model
    /// that runs out of `maxTokens` inside its thought block yields an empty `content`.
    /// Without `producedReasoning` that is indistinguishable from a cancelled or empty
    /// generation, and the rollback in `respond` would take the USER's message out of the
    /// transcript with it - the caller's prompt would simply vanish. Contrast
    /// `testEmptyGenerationRollsBackIncompleteTurn`, where rolling back IS correct.
    func testReasoningOnlyGenerationStillRecordsTheTurn() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: ReasoningOnlyTokenizer(),
            configuration: ModelConfiguration(
                id: "test", reasoningConfig: .alwaysOnThinking),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let session = ChatSession(
            Self.makeModel(
                processor: processor,
                configuration: processor.configuration,
                tokenizer: processor.tokenizer),
            generateParameters: GenerateParameters(maxTokens: 4))

        // The thought block never closes, so nothing reaches `.chunk`.
        let response = try await session.respond(to: "first question")
        XCTAssertEqual(response, "")

        _ = try await session.respond(to: "second question")
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages {
            calls.append(call)
        }

        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0].map(\.role), [.user])
        // The user turn survived and an assistant turn was recorded for it, so the
        // second request renders user/assistant/user rather than a bare user.
        XCTAssertEqual(calls[1].map(\.role), [.user, .assistant, .user])
        XCTAssertEqual(calls[1].first?.content, "first question")
        XCTAssertEqual(calls[1].last?.content, "second question")
        // The other half of the contract: the turn is recorded, but the reasoning is
        // NOT replayed as assistant content. Without this the test would also pass for
        // a "fix" that accumulated reasoning into `content`, which is the behavior this
        // change deliberately removes.
        XCTAssertEqual(calls[1][1].content, "")
    }

    func testCancelledGenerationRollsBackIncompleteTurn() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(),
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 50))

        for try await _ in session.streamResponse(to: "first question") {
            break
        }
        await session.synchronize()

        session.generateParameters = GenerateParameters(maxTokens: 1)
        _ = try await session.respond(to: "second question")
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages {
            calls.append(call)
        }

        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0].map(\.role), [.user])
        XCTAssertEqual(calls[1].map(\.role), [.user])
        XCTAssertEqual(calls[1].first?.content, "second question")
    }

    func testEmptyPreparedInputThrowsClearError() async throws {
        let tokenizer = EmptyChatTemplateTokenizer()
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 1))

        do {
            _ = try await session.respond(to: "ignored")
            XCTFail("expected ChatSessionError.emptyPreparedInput")
        } catch ChatSessionError.emptyPreparedInput {
            // expected
        }
    }

    func testStructuredContinuationRendersCompleteTranscriptAcrossToolTurns() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(),
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let history: [Chat.Message] = (0 ..< 8).flatMap { index in
            [
                .user("question \(index)"),
                .assistant("answer \(index)"),
            ]
        }
        let continuations: [[Chat.Message]] = [
            [.tool("first tool result")],
            [.tool("second tool result")],
            [.user("final answer")],
        ]
        let session = ChatSession(
            model(processor: processor),
            history: history,
            generateParameters: GenerateParameters(maxTokens: 1))

        for messages in continuations {
            _ = try await session.respond(to: messages)
        }
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages {
            calls.append(call)
        }

        XCTAssertEqual(
            calls.map(\.count), [history.count + 1, history.count + 3, history.count + 5])
        XCTAssertEqual(calls[0].map(\.role), history.map(\.role) + [.tool])
        XCTAssertEqual(
            calls[1].map(\.role),
            history.map(\.role) + [.tool, .assistant, .tool])
        XCTAssertEqual(
            calls[2].map(\.role),
            history.map(\.role) + [.tool, .assistant, .tool, .assistant, .user])
    }

    func testLegacyStringContinuationPrefillsOnlyUncachedSuffix() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "second") {
            if let info = item.info {
                completionInfo = info
            }
        }

        let info = try XCTUnwrap(completionInfo)
        let secondRenderedLength = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(secondRenderedLength)
        XCTAssertLessThan(info.promptTokenCount, fullSecondPromptLength)
        XCTAssertEqual(
            info.promptTokenCount,
            fullSecondPromptLength - firstPromptLength - 3)
    }

    func testStructuredContinuationPrefillsOnlyUncachedSuffix() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: [.user("first")])
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: [.user("second")]) {
            if let info = item.info {
                completionInfo = info
            }
        }

        let info = try XCTUnwrap(completionInfo)
        let secondRenderedLength = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(secondRenderedLength)
        XCTAssertLessThan(info.promptTokenCount, fullSecondPromptLength)
        XCTAssertEqual(
            info.promptTokenCount,
            fullSecondPromptLength - firstPromptLength - 3)
    }

    func testCompletionInfoAttributesReusedCachePrefix() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        let first = try await collectGeneration(session.streamDetails(to: "first"))
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        XCTAssertEqual(first.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(first.info.totalPromptTokenCount, firstPromptLength)
        XCTAssertEqual(first.info.cacheEfficiency, 0)

        let second = try await collectGeneration(session.streamDetails(to: "second"))
        let secondRenderedLength = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(secondRenderedLength)

        // The reused prefix is the first prompt plus the tokens it generated.
        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPromptLength + 3)
        XCTAssertEqual(second.info.totalPromptTokenCount, fullSecondPromptLength)
        XCTAssertGreaterThan(second.info.cacheEfficiency, 0)
    }

    func testExactPrefixReuseRebuildsWhenPreparedInputHasMask() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MaskedInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        _ = await lengthIterator.next()

        let second = try await collectGeneration(session.streamDetails(to: "second"))
        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)

        XCTAssertEqual(second.info.promptTokenCount, secondRenderedLength)
    }

    func testContinuationRebuildsCacheWhenTemplateRewritesPrefix() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesPrefixOnContinuation: true)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        _ = await lengthIterator.next()

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "second") {
            if let info = item.info {
                completionInfo = info
            }
        }

        let secondRenderedLength = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(secondRenderedLength)
        XCTAssertEqual(completionInfo?.promptTokenCount, fullSecondPromptLength)
    }

    func testContinuationTrimsCacheToLongestCommonPrefix() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLengthValue = await lengthIterator.next()
        let firstRenderedLength = try XCTUnwrap(firstRenderedLengthValue)

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "second") {
            if let info = item.info {
                completionInfo = info
            }
        }

        let fullSecondPromptLengthValue = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(fullSecondPromptLengthValue)
        let expectedCommonPrefixLength = firstRenderedLength - 1
        XCTAssertEqual(
            completionInfo?.promptTokenCount,
            fullSecondPromptLength - expectedCommonPrefixLength)
        XCTAssertLessThan(completionInfo?.promptTokenCount ?? .max, fullSecondPromptLength)
    }

    /// A template that re-renders the cached tail rewinds the cache before the
    /// turn is prefilled, so the prefix announced up front is what remains: the
    /// figure the turn's completion info attributes to the cache once it ends.
    func testPrefillPrefixAnnouncesTheReusedCache() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))
        let (prefixes, prefixContinuation) = AsyncStream<Int>.makeStream()
        var prefixIterator = prefixes.makeAsyncIterator()
        session.generateParameters.prefill.prefix = { prefixContinuation.yield($0) }

        let first = try await collectGeneration(session.streamDetails(to: "first"))
        let firstPrefix = await prefixIterator.next()
        let firstRenderedLength = await lengthIterator.next()

        let second = try await collectGeneration(session.streamDetails(to: "second"))
        let secondPrefix = await prefixIterator.next()

        XCTAssertEqual(firstPrefix, 0)
        XCTAssertEqual(firstPrefix, first.info.cachedPromptTokenCount)
        XCTAssertEqual(secondPrefix, try XCTUnwrap(firstRenderedLength) - 1)
        XCTAssertEqual(secondPrefix, second.info.cachedPromptTokenCount)
    }

    func testHistoricalMediaReusesSuffixButNewMediaRebuildsCache() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        let firstRenderedLengthValue = await lengthIterator.next()
        let firstRenderedLength = try XCTUnwrap(firstRenderedLengthValue)

        var textFollowUpInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "describe it") {
            if let info = item.info {
                textFollowUpInfo = info
            }
        }
        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)
        XCTAssertEqual(
            textFollowUpInfo?.promptTokenCount,
            secondRenderedLength - firstRenderedLength - 3)

        var newMediaInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(
            to: "now inspect this",
            role: .user,
            images: [.array(MLXArray([Float(1)]).materialized())],
            videos: [])
        {
            if let info = item.info {
                newMediaInfo = info
            }
        }
        let thirdRenderedLengthValue = await lengthIterator.next()
        let thirdRenderedLength = try XCTUnwrap(thirdRenderedLengthValue)
        XCTAssertEqual(newMediaInfo?.promptTokenCount, thirdRenderedLength)
        XCTAssertNil(newMediaInfo?.speculativeDecodingFallbackReason)
    }

    /// Returning *a* suffix is not enough. A conformer that returns the wrong tokens
    /// must be treated exactly like one that declines: the ledger advances to
    /// `representedTokens` on the strength of the requested boundary, so accepting
    /// any other suffix would leave the record describing a cache never built.
    func testAppendOnlyMediaRebuildsWhenModelSplitsAtTheWrongBoundary() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)

        var context = Self.makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
        context.model = MisSplittingLanguageModel(context.model, extraDrop: 2)

        let session = ChatSession(
            context, generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        _ = await lengthIterator.next()

        for try await _ in session.streamDetails(to: "describe it") {}
        _ = await lengthIterator.next()

        var newMediaInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(
            to: "now inspect this",
            role: .user,
            images: [.array(MLXArray([Float(1)]).materialized())],
            videos: [])
        {
            if let info = item.info {
                newMediaInfo = info
            }
        }
        let thirdRenderedLengthValue = await lengthIterator.next()
        let thirdRenderedLength = try XCTUnwrap(thirdRenderedLengthValue)

        XCTAssertEqual(
            newMediaInfo?.promptTokenCount, thirdRenderedLength,
            "a wrong-boundary split must downgrade to a full rebuild")
    }

    func testLongestCommonPrefixTrimmingFallsBackForHistoricalMedia() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        _ = await lengthIterator.next()

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "describe it") {
            if let info = item.info {
                completionInfo = info
            }
        }

        let fullSecondPromptLengthValue = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(fullSecondPromptLengthValue)
        XCTAssertEqual(completionInfo?.promptTokenCount, fullSecondPromptLength)
    }

    /// Processor that masks every logit except one, forcing that token to be sampled.
    private struct ForceTokenProcessor: LogitProcessor {
        let token: Int32

        func prompt(_ prompt: MLXArray) {}

        func process(logits: MLXArray) -> MLXArray {
            let indices = MLXArray(0 ..< Int32(logits.dim(-1)))
            return MLX.where(indices .== MLXArray(token), logits, MLXArray(-Float.infinity))
        }

        func didSample(token: MLXArray) {}
    }

    private struct LiteralTokenizer: Tokenizer {
        let tokenByCharacter: [Character: Int]
        let characterByToken: [Int: Character]

        init(output: String) {
            let characters = Array(Set(output)).sorted { String($0) < String($1) }
            tokenByCharacter = Dictionary(
                uniqueKeysWithValues: characters.enumerated().map { ($0.element, $0.offset + 1) })
            characterByToken = Dictionary(
                uniqueKeysWithValues: tokenByCharacter.map { ($0.value, $0.key) })
        }

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        var eosTokenId: Int? { 99 }
        var unknownTokenId: Int? { 98 }

        func tokens(for output: String) -> [Int] {
            output.compactMap { tokenByCharacter[$0] }
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [97] }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            String(tokenIds.compactMap { characterByToken[$0] })
        }

        func convertTokenToId(_ token: String) -> Int? {
            token.count == 1 ? token.first.flatMap { tokenByCharacter[$0] } : nil
        }

        func convertIdToToken(_ id: Int) -> String? {
            characterByToken[id].map(String.init)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            [97]
        }
    }

    private final class TokenSequenceState: @unchecked Sendable {
        private let lock = NSLock()
        private let tokens: [Int32]
        private var index = 0

        init(tokens: [Int]) {
            self.tokens = tokens.map(Int32.init)
        }

        var current: Int32 {
            lock.withLock { tokens[min(index, tokens.count - 1)] }
        }

        func advance() {
            lock.withLock { index = min(index + 1, tokens.count - 1) }
        }
    }

    private struct ForceTokenSequenceProcessor: LogitProcessor {
        let state: TokenSequenceState

        func prompt(_ prompt: MLXArray) {}

        func process(logits: MLXArray) -> MLXArray {
            let indices = MLXArray(0 ..< Int32(logits.dim(-1)))
            return MLX.where(
                indices .== MLXArray(state.current), logits, MLXArray(-Float.infinity))
        }

        func didSample(token: MLXArray) {
            state.advance()
        }
    }

    private func rejectionSession(
        output: String,
        messageGenerator: any MessageGenerator = DefaultMessageGenerator(),
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) -> ChatSession {
        let tokenizer = LiteralTokenizer(output: output)
        let configuration = ModelConfiguration(
            id: "rejected-tool-call-test",
            eosTokenIds: [99],
            toolCallFormat: .json)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: configuration,
            messageGenerator: messageGenerator)
        let outputTokens = tokenizer.tokens(for: output) + [99]
        let components = GenerationComponents {
            ForceTokenSequenceProcessor(state: TokenSequenceState(tokens: outputTokens))
        }
        return ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(
                maxTokens: outputTokens.count + 1, temperature: 0),
            components: components,
            tools: tools,
            toolDispatch: toolDispatch)
    }

    func testStreamDetailsEmitsRejectedToolCallAndCompletionCount() async throws {
        let session = rejectionSession(output: #"<tool_call>{"#)
        var rejection: RejectedToolCall?
        var info: GenerateCompletionInfo?
        var chunks: [String] = []

        for try await event in session.streamDetails(to: "trigger") {
            if let value = event.rejectedToolCall { rejection = value }
            if let value = event.info { info = value }
            if let value = event.chunk { chunks.append(value) }
        }

        XCTAssertEqual(rejection?.reason, .incompleteOutput)
        XCTAssertEqual(info?.rejectedToolCallCount, 1)
        XCTAssertTrue(chunks.isEmpty)
    }

    func testStreamDetailsReportsRecoveredToolCallCount() async throws {
        let tools: [ToolSpec] = [
            ["function": ["name": "weather"] as [String: any Sendable]]
        ]
        let session = rejectionSession(
            output: "<function=weather><parameter=city>Paris</parameter></function>",
            tools: tools)
        var call: ToolCall?
        var info: GenerateCompletionInfo?

        for try await event in session.streamDetails(to: "trigger") {
            if let value = event.toolCall { call = value }
            if let value = event.info { info = value }
        }

        XCTAssertEqual(call?.function.name, "weather")
        XCTAssertEqual(info?.recoveredToolCallCount, 1)
        XCTAssertEqual(info?.rejectedToolCallCount, 0)
    }

    func testTextStreamThrowsRejectedToolCallError() async throws {
        let session = rejectionSession(output: #"<tool_call>{"#)

        do {
            for try await _ in session.streamResponse(to: "trigger") {}
            XCTFail("Expected RejectedToolCallError")
        } catch let error as RejectedToolCallError {
            XCTAssertEqual(error.rejection.reason, .incompleteOutput)
        }
    }

    func testRejectedGenerationIsNotCommittedToConversation() async throws {
        let (recordedMessages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let session = rejectionSession(
            output: #"<tool_call>{"#,
            messageGenerator: RecordingMessageGenerator(continuation: continuation))

        for prompt in ["first", "second"] {
            do {
                for try await _ in session.streamResponse(to: prompt) {}
                XCTFail("Expected RejectedToolCallError")
            } catch is RejectedToolCallError {
                // Expected. The next request must start from a clean transcript.
            }
        }
        continuation.finish()

        var calls: [[RecordedMessage]] = []
        for await call in recordedMessages { calls.append(call) }
        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[0], [.init(role: .user, content: "first")])
        XCTAssertEqual(calls[1], [.init(role: .user, content: "second")])
    }

    func testRejectedGenerationPreventsPartialToolDispatch() async throws {
        let dispatchCount = CallCounter()
        let output =
            #"<tool_call>{"name":"allowed","arguments":{}}</tool_call><tool_call>{"#
        let tools: [ToolSpec] = [
            [
                "type": "function",
                "function": ["name": "allowed"] as [String: any Sendable],
            ]
        ]
        let session = rejectionSession(
            output: output,
            tools: tools,
            toolDispatch: { _ in
                dispatchCount.increment()
                return "should not execute"
            })

        do {
            for try await _ in session.streamDetails(to: "trigger") {}
            XCTFail("Expected RejectedToolCallError")
        } catch let error as RejectedToolCallError {
            XCTAssertEqual(error.rejection.reason, .incompleteOutput)
        }
        XCTAssertEqual(dispatchCount.value, 0)
    }

    func testToolDispatchWithoutSchemasFailsClosed() async throws {
        let dispatchCount = CallCounter()
        let session = rejectionSession(
            output: #"<tool_call>{"name":"undeclared","arguments":{}}</tool_call>"#,
            toolDispatch: { _ in
                dispatchCount.increment()
                return "should not execute"
            })

        do {
            for try await _ in session.streamDetails(to: "trigger") {}
            XCTFail("Expected RejectedToolCallError")
        } catch let error as RejectedToolCallError {
            XCTAssertEqual(error.rejection.reason, .undeclaredTool)
        }
        XCTAssertEqual(dispatchCount.value, 0)
    }

    /// Thread-safe counter for asserting how many times a `@Sendable` factory runs.
    private final class CallCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        func increment() {
            lock.withLock { count += 1 }
        }

        var value: Int {
            lock.withLock { count }
        }
    }

    /// A custom ``LogitProcessor`` injected via ``GenerationComponents`` must ride
    /// the real ``ChatSession`` generation path -- the reason this API exists.
    func testChatSessionUsesCustomLogitProcessor() async throws {
        let forcedToken = 7
        let inputProcessor = TestInputProcessor()
        let model = model(processor: inputProcessor)

        let parameters = GenerateParameters(maxTokens: 5, temperature: 0)
        var components = GenerationComponents()
        components.logitProcessorFactory = {
            ForceTokenProcessor(token: Int32(forcedToken))
        }

        let session = ChatSession(model, generateParameters: parameters, components: components)
        let result = try await session.respond(to: "hello")

        // with all other logits masked, every generated token must be the forced token
        let expectedWord = try XCTUnwrap(inputProcessor.tokenizer.convertIdToToken(forcedToken))
        let words = result.split(separator: " ").map(String.init)
        XCTAssertFalse(words.isEmpty, result)
        XCTAssertTrue(words.allSatisfy { $0 == expectedWord }, result)
    }

    /// A single ``ChatSession`` reuses one ``GenerationComponents`` across turns.
    /// The factory MUST be invoked fresh for each generation so a stateful
    /// processor never leaks state between turns.
    func testChatSessionInvokesLogitProcessorFactoryPerGeneration() async throws {
        let counter = CallCounter()
        let model = model()

        let parameters = GenerateParameters(maxTokens: 5, temperature: 0)
        var components = GenerationComponents()
        components.logitProcessorFactory = {
            counter.increment()
            return ForceTokenProcessor(token: 7)
        }

        let session = ChatSession(model, generateParameters: parameters, components: components)
        _ = try await session.respond(to: "hello")
        _ = try await session.respond(to: "hello again")

        // two turns -> two fresh processor instances
        XCTAssertEqual(counter.value, 2)
    }

    /// Parameter-dependent components must fail through the real session API
    /// before prompt prefill starts.
    func testChatSessionRunsGenerationComponentValidation() async throws {
        let inputProcessor = TestInputProcessor()
        let components = try GenerationComponents().applyingThinkingBudget(
            ThinkingBudgetConfiguration(
                maximumTokenCount: 100,
                transitionOverride: .immediate),
            reasoning: .alwaysOnThinking,
            tokenizer: inputProcessor.tokenizer)
        let session = ChatSession(
            model(processor: inputProcessor),
            generateParameters: GenerateParameters(maxTokens: 1),
            components: components)

        do {
            _ = try await session.respond(to: "hello")
            XCTFail("Expected generation-component validation to reject maxTokens")
        } catch let error as ThinkingBudgetError {
            guard case .insufficientGenerationTokenLimit = error else {
                XCTFail("Unexpected thinking-budget error: \(error)")
                return
            }
        }
    }

    /// Passing an empty ``GenerationComponents()`` must be non-breaking: the
    /// session still generates normally, exactly as when no components are
    /// supplied. (The exact processor-equivalence guarantee is proven
    /// deterministically by `testEmptyGenerationComponentsMatchesParametersProcessor`;
    /// full token-sequence equality is not asserted here because argmax over
    /// randomly-initialized weights is not bitwise-reproducible on GPU.)
    func testChatSessionEmptyComponentsMatchesDefault() async throws {
        let session = ChatSession(
            model(),
            generateParameters: GenerateParameters(maxTokens: 50),
            components: GenerationComponents())
        let result = try await session.respond(to: "hello")
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    /// The append-only counterpart of
    /// `testHistoricalMediaReusesSuffixButNewMediaRebuildsCache`: same transcript,
    /// same turns, but a model that can split its own prepared input. The new-image
    /// turn now prefills only the uncached suffix instead of the whole prompt.
    func testAppendOnlyMediaReusesCacheWhenModelSplitsPreparedInput() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor, splitting: true),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        _ = await lengthIterator.next()

        for try await _ in session.streamDetails(to: "describe it") {}
        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)

        var newMediaInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(
            to: "now inspect this",
            role: .user,
            images: [.array(MLXArray([Float(1)]).materialized())],
            videos: [])
        {
            if let info = item.info {
                newMediaInfo = info
            }
        }
        let thirdRenderedLengthValue = await lengthIterator.next()
        let thirdRenderedLength = try XCTUnwrap(thirdRenderedLengthValue)

        XCTAssertEqual(
            newMediaInfo?.promptTokenCount,
            thirdRenderedLength - secondRenderedLength - 3,
            "an append-only media turn should prefill only the uncached suffix")
        // The split boundary is what the turn did not prefill, so it is also what
        // the completion info must attribute to the cache: the previous prompt
        // plus the tokens it generated.
        XCTAssertEqual(
            newMediaInfo?.cachedPromptTokenCount,
            secondRenderedLength + 3,
            "the reused prefix should be attributed to the cache, not dropped")
        XCTAssertEqual(newMediaInfo?.totalPromptTokenCount, thirdRenderedLength)
    }

    /// A model that declines the split keeps the pre-existing behavior, which is
    /// also what every non-conforming model gets.
    func testAppendOnlyMediaRebuildsWhenModelDeclinesToSplit() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor, splitting: true, declinesToSplit: true),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        _ = await lengthIterator.next()

        for try await _ in session.streamDetails(to: "describe it") {}
        _ = await lengthIterator.next()

        var newMediaInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(
            to: "now inspect this",
            role: .user,
            images: [.array(MLXArray([Float(1)]).materialized())],
            videos: [])
        {
            if let info = item.info {
                newMediaInfo = info
            }
        }
        let thirdRenderedLengthValue = await lengthIterator.next()
        let thirdRenderedLength = try XCTUnwrap(thirdRenderedLengthValue)

        XCTAssertEqual(newMediaInfo?.promptTokenCount, thirdRenderedLength)
    }

    /// A rewind whose prompt carries media goes through the model's split: the
    /// common prefix is kept, and only what it does not hold is prefilled. The
    /// split's tokens are verified against the boundary, so a wrong carve still
    /// rebuilds -- the guard PR #472 added lives in the verification now.
    func testLongestCommonPrefixTrimmingSplitsTheMediaPromptWhenModelCanSplit() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor, splitting: true),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        let firstPromptLengthValue = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstPromptLengthValue)

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "describe it") {
            if let info = item.info {
                completionInfo = info
            }
        }
        let fullSecondPromptLengthValue = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(fullSecondPromptLengthValue)

        let commonPrefixLength = firstPromptLength - 1
        XCTAssertEqual(
            completionInfo?.cachedPromptTokenCount, commonPrefixLength)
        XCTAssertEqual(
            completionInfo?.promptTokenCount,
            fullSecondPromptLength - commonPrefixLength)
    }

    /// A model without a split still cannot feed media through a token slice, so
    /// the same turn rebuilds rather than prefilling a payload-less prompt.
    func testLongestCommonPrefixTrimmingStillFallsBackForMediaWithoutASplit() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor, splitting: false),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))
        _ = await lengthIterator.next()

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "describe it") {
            if let info = item.info {
                completionInfo = info
            }
        }
        let fullSecondPromptLengthValue = await lengthIterator.next()
        let fullSecondPromptLength = try XCTUnwrap(fullSecondPromptLengthValue)

        XCTAssertEqual(completionInfo?.cachedPromptTokenCount, 0)
        XCTAssertEqual(completionInfo?.promptTokenCount, fullSecondPromptLength)
    }

    func testChatSessionAsyncInterrupt() async throws {
        // interrupt the streamResponse and continue with another request
        let model = model()
        let session = ChatSession(model, generateParameters: generationParameters)

        for _ in 0 ..< 10 {
            var result1 = ""
            for try await part in session.streamResponse(to: "hello") {
                result1 += part
                break
            }

            // at this point the performStreaming/generate code may still be running.
            // the next call can corrupt the state if not thread safe

            var result2 = ""
            for try await part in session.streamResponse(to: "hello again") {
                result2 += part
                if result2.count > 100 {
                    break
                }
            }
        }

        // since we are interrupting we need to wait for everything to finish
        // (avoids shutdown issues if this is the last/only test). because the
        // streaming task is not a synchronous shutdown
        await session.synchronize()
    }

    func testChatSessionWithTools() async throws {
        let model = model()
        let tools: [ToolSpec] = [
            [
                "type": "function",
                "function": [
                    "name": "get_weather",
                    "description": "Get the current weather",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "location": [
                                "type": "string",
                                "description": "City name",
                            ] as [String: any Sendable]
                        ] as [String: any Sendable],
                        "required": ["location"],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as ToolSpec
        ]
        let session = ChatSession(
            model, generateParameters: generationParameters, tools: tools
        )

        let result = try await session.respond(to: "What is the weather in SF?")
        XCTAssertGreaterThan(result.count, targetLength, result)

        // second turn to verify tools persist through cache
        let result2 = try await session.respond(to: "How about NYC?")
        XCTAssertGreaterThan(result2.count, targetLength, result2)
    }

    func testChatSessionWithToolsStreaming() async throws {
        let model = model()
        let tools: [ToolSpec] = [
            [
                "type": "function",
                "function": [
                    "name": "get_weather",
                    "description": "Get the current weather",
                    "parameters": [
                        "type": "object",
                        "properties": [:] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ] as ToolSpec
        ]
        let session = ChatSession(
            model, generateParameters: generationParameters, tools: tools
        )

        var result = ""
        for try await part in session.streamResponse(to: "hello") {
            result += part
        }
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    func testSpeculativeDecodingMemoryPolicyFallbackUsesDefaultGeneration() async throws {
        let draft = ModelContainer(context: model())
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: draft,
                numDraftTokens: 2,
                memoryPolicy: SpeculativeDecodingMemoryPolicy(
                    limitBytes: 0,
                    action: .fallbackToDefault
                )
            ),
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "hello",
            role: .user,
            images: [] as [UserInput.Image],
            videos: [] as [UserInput.Video]
        ) {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }

        let completionInfo = try XCTUnwrap(info)
        XCTAssertNil(completionInfo.speculativeDecodingTelemetry)
        XCTAssertEqual(completionInfo.speculativeDecodingFallbackReason, .memoryBudgetExceeded)
    }

    func testSpeculativeDecodingMemoryPolicyFallbackReusesMainCacheAcrossTurns() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()),
                numDraftTokens: 2,
                memoryPolicy: SpeculativeDecodingMemoryPolicy(
                    limitBytes: 0,
                    action: .fallbackToDefault)),
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0))

        _ = try await session.respond(to: "first")
        let firstRenderedLengthValue = await lengthIterator.next()
        let firstRenderedLength = try XCTUnwrap(firstRenderedLengthValue)

        var completionInfo: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: "second") {
            if let info = item.info {
                completionInfo = info
            }
        }

        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)
        XCTAssertEqual(
            completionInfo?.promptTokenCount,
            secondRenderedLength - firstRenderedLength - 3)
        XCTAssertNil(completionInfo?.speculativeDecodingTelemetry)
        XCTAssertEqual(completionInfo?.speculativeDecodingFallbackReason, .memoryBudgetExceeded)
    }

    func testActiveSpeculativeDecodingSafelyRebuildsAcrossTurns() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesPrefixOnContinuation: true)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let container = ModelContainer(context: model(processor: processor))
        let speculativeDecoding = SpeculativeDecodingConfig(
            draftModel: container,
            numDraftTokens: 2)
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let session = ChatSession(
            container,
            speculativeDecoding: speculativeDecoding,
            generateParameters: parameters)

        let first = try await collectGeneration(session.streamDetails(to: "first"))
        _ = await lengthIterator.next()
        let firstTelemetry = try XCTUnwrap(first.info.speculativeDecodingTelemetry)
        XCTAssertGreaterThan(firstTelemetry.roundCount, 0)
        XCTAssertGreaterThan(firstTelemetry.draftTokenCount, 0)
        XCTAssertEqual(firstTelemetry.emittedTokenCount, first.info.generationTokenCount)

        let second = try await collectGeneration(session.streamDetails(to: "second"))
        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)
        let secondTelemetry = try XCTUnwrap(second.info.speculativeDecodingTelemetry)
        XCTAssertGreaterThan(secondTelemetry.roundCount, 0)
        XCTAssertGreaterThan(secondTelemetry.draftTokenCount, 0)
        XCTAssertEqual(secondTelemetry.emittedTokenCount, second.info.generationTokenCount)
        XCTAssertEqual(second.info.promptTokenCount, secondRenderedLength)

        let cleanSession = ChatSession(
            container,
            history: [.user("first"), .assistant(first.text)],
            speculativeDecoding: speculativeDecoding,
            generateParameters: parameters)
        let cleanSecond = try await collectGeneration(
            cleanSession.streamDetails(to: "second"))
        let cleanRenderedLengthValue = await lengthIterator.next()
        let cleanRenderedLength = try XCTUnwrap(cleanRenderedLengthValue)

        let cleanTelemetry = try XCTUnwrap(cleanSecond.info.speculativeDecodingTelemetry)
        XCTAssertGreaterThan(cleanTelemetry.draftTokenCount, 0)
        XCTAssertEqual(cleanTelemetry.emittedTokenCount, cleanSecond.info.generationTokenCount)
        XCTAssertEqual(cleanSecond.info.promptTokenCount, cleanRenderedLength)
        XCTAssertEqual(second.text, cleanSecond.text)
    }

    func testActiveSpeculativeDecodingReusesAlignedStorageAcrossTurns() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let session = ChatSession(
            model(processor: processor),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()),
                numDraftTokens: 2),
            generateParameters: parameters)

        _ = try await collectGeneration(session.streamDetails(to: "first"))
        let firstRenderedLengthValue = await lengthIterator.next()
        _ = try XCTUnwrap(firstRenderedLengthValue)
        let optionalFirstProgress = await session.cacheProgress()
        let firstProgress = try XCTUnwrap(optionalFirstProgress)
        XCTAssertEqual(firstProgress.main, firstProgress.draft)

        let second = try await collectGeneration(session.streamDetails(to: "second"))
        let secondRenderedLengthValue = await lengthIterator.next()
        let secondRenderedLength = try XCTUnwrap(secondRenderedLengthValue)

        XCTAssertNotNil(second.info.speculativeDecodingTelemetry)
        XCTAssertEqual(
            second.info.promptTokenCount,
            secondRenderedLength - firstProgress.main)
    }

    func testSpeculativeDecodingMemoryPolicyFailThrows() async throws {
        let draft = ModelContainer(context: model())
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: draft,
                numDraftTokens: 2,
                memoryPolicy: SpeculativeDecodingMemoryPolicy(
                    limitBytes: 0,
                    action: .fail
                )
            ),
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        do {
            for try await _ in session.streamDetails(
                to: "hello",
                role: .user,
                images: [] as [UserInput.Image],
                videos: [] as [UserInput.Video]
            ) {}
            XCTFail("expected SpeculativeDecodingMemoryError")
        } catch let error as SpeculativeDecodingMemoryError {
            XCTAssertFalse(error.evaluation.isWithinBudget)
            XCTAssertFalse(error.evaluation.shouldUseSpeculativeDecoding)
        } catch {
            XCTFail("expected SpeculativeDecodingMemoryError, got \(error)")
        }
    }

    func testDeferredSpeculativeDecodingMemoryPolicyFallbackDoesNotLoadDraftModel() async throws {
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 1,
                numDraftTokens: 2,
                memoryPolicy: SpeculativeDecodingMemoryPolicy(
                    limitBytes: 0,
                    action: .fallbackToDefault
                )
            ) {
                throw UnexpectedDraftModelLoadError()
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "hello",
            role: .user,
            images: [] as [UserInput.Image],
            videos: [] as [UserInput.Video]
        ) {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }

        let completionInfo = try XCTUnwrap(info)
        XCTAssertNil(completionInfo.speculativeDecodingTelemetry)
        XCTAssertEqual(completionInfo.speculativeDecodingFallbackReason, .memoryBudgetExceeded)
    }

    func testSpeculativeDecodingFallsBackForPreparedMedia() async throws {
        var context = model()
        context.processor = PreparedImageInputProcessor()
        let session = ChatSession(
            context,
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 0,
                numDraftTokens: 2
            ) {
                throw UnexpectedDraftModelLoadError()
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "hello",
            role: .user,
            images: [] as [UserInput.Image],
            videos: [] as [UserInput.Video]
        ) {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }

        let completionInfo = try XCTUnwrap(info)
        XCTAssertNil(completionInfo.speculativeDecodingTelemetry)
        XCTAssertEqual(completionInfo.speculativeDecodingFallbackReason, .unsupportedMedia)
    }

    func testSpeculativeDecodingFallsBackForHistoricalMedia() async throws {
        var context = model()
        context.processor = MediaAwareInputProcessor(tokenizer: context.tokenizer)
        let session = ChatSession(
            context,
            speculativeDecoding: SpeculativeDecodingConfig(draftModelBytes: 0) {
                throw UnexpectedDraftModelLoadError()
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0))

        let first = try await collectGeneration(
            session.streamDetails(
                to: "inspect this", images: [.array(MLXArray([Float(0)]).materialized())]))
        let second = try await collectGeneration(session.streamDetails(to: "describe it"))

        for info in [first.info, second.info] {
            XCTAssertNil(info.speculativeDecodingTelemetry)
            XCTAssertEqual(info.speculativeDecodingFallbackReason, .unsupportedMedia)
        }
    }

    /// Carried model state does not disqualify a turn from speculation. The
    /// anchors these models carry position from the cache offset, and a
    /// rejected proposal rewinds that offset along with the KV rows.
    func testSpeculativeDecodingRunsWithCarriedModelState() async throws {
        let context = model()
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0.0)
        let cache = try context.model.newCache(parameters: parameters)
        let stateKey = LMOutput.Key<MLXArray>("test.carriedState")
        var state = LMOutput.State()
        state[stateKey] = MLXArray([Int32(1)])
        let session = ChatSession(
            context,
            cache: cache,
            state: state,
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()),
                numDraftTokens: 2
            ),
            generateParameters: parameters
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "hello",
            role: .user,
            images: [] as [UserInput.Image],
            videos: [] as [UserInput.Video]
        ) {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }

        let completionInfo = try XCTUnwrap(info)
        XCTAssertNotNil(completionInfo.speculativeDecodingTelemetry)
    }

    /// Speculation refused on one turn must not disable it for the rest of the session.
    /// The media turn drops the draft cache; the next text turn extends the cached prefix, which
    /// sets `reusedMainCacheWithoutDraft` so both caches are rebuilt from the full input and
    /// speculation resumes. Without that, the gate stays false forever once the main cache is
    /// warm and the draft cache is nil.
    func testSpeculativeDecodingResumesAfterAMediaTurn() async throws {
        // The prefix-preserving tokenizer makes turn 2 render as an exact extension of turn 1, so
        // the session takes the suffix-reuse path and keeps a warm main cache with a valid ledger.
        // That is what sets `reusedMainCacheWithoutDraft`; with an ordinary tokenizer turn 2
        // rebuilds from cold instead and never exercises this path.
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var context = model()
        context.processor = FirstTurnImageInputProcessor(
            base: TestInputProcessor(
                tokenizer: PrefixPreservingTokenizer(renderedLengthContinuation: continuation),
                configuration: ModelConfiguration(id: "test"),
                messageGenerator: DefaultMessageGenerator()))
        _ = renderedLengths
        let session = ChatSession(
            context,
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()),
                numDraftTokens: 2
            ),
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        func infoForTurn(_ prompt: String) async throws -> GenerateCompletionInfo {
            var info: GenerateCompletionInfo?
            for try await generation in session.streamDetails(
                to: prompt,
                role: .user,
                images: [] as [UserInput.Image],
                videos: [] as [UserInput.Video]
            ) {
                if let generationInfo = generation.info {
                    info = generationInfo
                }
            }
            return try XCTUnwrap(info)
        }

        let mediaTurn = try await infoForTurn("describe this")
        XCTAssertNil(
            mediaTurn.speculativeDecodingTelemetry,
            "a media turn cannot speculate — the draft would have to prefill it")
        XCTAssertEqual(mediaTurn.speculativeDecodingFallbackReason, .unsupportedMedia)

        let textTurn = try await infoForTurn("and now in one word")
        XCTAssertNotNil(
            textTurn.speculativeDecodingTelemetry,
            "speculation must resume once a text turn can rebuild both caches from the transcript")
        XCTAssertNil(textTurn.speculativeDecodingFallbackReason)
    }

    func testSpeculativeDecodingFallsBackForPrebuiltCacheWithoutDraftCache() async throws {
        let context = model()
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0.0)
        let cache = try context.model.newCache(parameters: parameters)
        let input = try await context.processor.prepare(
            input: UserInput(chat: [.user("cached prefix")]))
        _ = try TokenIterator(
            input: input,
            model: context.model,
            cache: cache,
            parameters: parameters)
        XCTAssertTrue(cache.contains { $0.offset > 0 })

        let session = ChatSession(
            context,
            cache: cache,
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 0,
                numDraftTokens: 2
            ) {
                throw UnexpectedDraftModelLoadError()
            },
            generateParameters: parameters
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(
            to: "hello",
            role: .user,
            images: [] as [UserInput.Image],
            videos: [] as [UserInput.Video]
        ) {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }

        let completionInfo = try XCTUnwrap(info)
        XCTAssertNil(completionInfo.speculativeDecodingTelemetry)
        XCTAssertEqual(completionInfo.speculativeDecodingFallbackReason, .unavailableContinuation)
    }

    func testDeferredSpeculativeDecodingMemoryPolicyFailDoesNotLoadDraftModel() async throws {
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 1,
                numDraftTokens: 2,
                memoryPolicy: SpeculativeDecodingMemoryPolicy(
                    limitBytes: 0,
                    action: .fail
                )
            ) {
                throw UnexpectedDraftModelLoadError()
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        do {
            for try await _ in session.streamDetails(
                to: "hello",
                role: .user,
                images: [] as [UserInput.Image],
                videos: [] as [UserInput.Video]
            ) {}
            XCTFail("expected SpeculativeDecodingMemoryError")
        } catch is UnexpectedDraftModelLoadError {
            XCTFail("draft model loader should not be called")
        } catch let error as SpeculativeDecodingMemoryError {
            XCTAssertFalse(error.evaluation.isWithinBudget)
            XCTAssertFalse(error.evaluation.shouldUseSpeculativeDecoding)
        } catch {
            XCTFail("expected SpeculativeDecodingMemoryError, got \(error)")
        }
    }

    func testDeferredSpeculativeDecodingLoadsDraftModelOnceAcrossTurns() async throws {
        let loadCounter = DraftModelLoadCounter()
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 0,
                numDraftTokens: 2
            ) {
                await loadCounter.increment()
                return ModelContainer(context: Self.makeModel())
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        _ = try await session.respond(to: "hello")
        _ = try await session.respond(to: "again")

        let loadCount = await loadCounter.value
        XCTAssertEqual(loadCount, 1)
    }

    // MARK: - KV Cache

    func testCurrentCacheNilBeforeGeneration() async throws {
        let session = ChatSession(model(), generateParameters: generationParameters)
        await session.withCache { cache in
            XCTAssertNil(cache)
        }
    }

    func testCurrentCacheAfterGeneration() async throws {
        let session = ChatSession(model(), generateParameters: generationParameters)
        _ = try await session.respond(to: "hello")
        await session.withCache { cache in
            XCTAssertNotNil(cache)
        }
    }

    func testInitWithKVCache() async throws {
        // build a cache from an initial session
        let container = ModelContainer(context: model())
        let initial = ChatSession(container, generateParameters: generationParameters)
        _ = try await initial.respond(to: "hello")

        try await initial.withCache { [targetLength, generationParameters] cache in
            XCTAssertNotNil(cache)

            if let cache {
                // restore the cache into a new session and verify generation continues
                let restored = ChatSession(
                    container,
                    cache: cache.map { $0.copy() },
                    generateParameters: generationParameters)
                let result = try await restored.respond(to: "hello again")
                XCTAssertGreaterThan(result.count, targetLength, result)
            }
        }
    }

    func testSaveCacheThrowsBeforeGeneration() async throws {
        let session = ChatSession(model(), generateParameters: generationParameters)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        do {
            try await session.saveCache(to: url)
            XCTFail("expected ChatSessionError.noCacheAvailable")
        } catch ChatSessionError.noCacheAvailable {
            // expected
        }
    }

    func testSaveAndRestoreCache() async throws {
        let ctx = model()
        let initial = ChatSession(ctx, generateParameters: generationParameters)
        _ = try await initial.respond(to: "hello")

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        try await initial.saveCache(to: url)

        let promptCache = try loadPromptCacheSnapshot(url: url)
        let restored = ChatSession(
            ctx, promptCache: promptCache, generateParameters: generationParameters)
        let result = try await restored.respond(to: "hello again")
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    func testWrappedRingSessionReplaysTheImageAndTranscript() async throws {
        let (preparedImages, continuation) = AsyncStream<Bool>.makeStream()
        var images = preparedImages.makeAsyncIterator()
        let context = ringSessionContext(preparedImages: continuation)
        let parameters = GenerateParameters(maxTokens: 6, temperature: 0)
        let session = ChatSession(context, generateParameters: parameters)
        let image = UserInput.Image.array(MLXArray([Float(0)]).materialized())
        let reply = try await session.respond(to: "inspect", image: image)
        let firstPrefillHadImage = await images.next()
        XCTAssertEqual(firstPrefillHadImage, true)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try await session.saveCache(to: url)
        let snapshot = try loadPromptCacheSnapshot(url: url)
        let ring = try XCTUnwrap(snapshot.cache.first as? RingSlidingKVCache)
        XCTAssertGreaterThan(ring.offset, try XCTUnwrap(ring.maxSize))

        let raw = ChatSession(context, promptCache: snapshot, generateParameters: parameters)
        let metadata = ring.metaState
        do {
            _ = try await raw.respond(to: "describe")
            XCTFail("a raw snapshot cannot replay overwritten tokens")
        } catch ChatSessionError.noHistoryAvailable {
            XCTAssertEqual(ring.metaState, metadata)
        }

        let cold = ChatSession(
            context, history: [.user("inspect", images: [image]), .assistant(reply)],
            generateParameters: parameters)
        func followUp(_ session: ChatSession) async throws -> (String, GenerateCompletionInfo) {
            var output = ""
            var info: GenerateCompletionInfo?
            for try await event in session.streamDetails(to: "describe") {
                output += event.chunk ?? ""
                if let completion = event.info { info = completion }
            }
            return (output, try XCTUnwrap(info))
        }
        let warmResult = try await followUp(session)
        let coldResult = try await followUp(cold)
        XCTAssertEqual(warmResult.0, coldResult.0)
        XCTAssertEqual(warmResult.1.cachedPromptTokenCount, 0)
        XCTAssertEqual(warmResult.1.promptTokenCount, coldResult.1.promptTokenCount)
        let replayHadImage = await images.next()
        XCTAssertEqual(replayHadImage, true)
    }

    func testIndependentQuestionsReuseTheSameIntactImageSnapshot() async throws {
        let (preparedImages, continuation) = AsyncStream<Bool>.makeStream()
        var images = preparedImages.makeAsyncIterator()
        let context = ringSessionContext(preparedImages: continuation)
        let parameters = GenerateParameters(maxTokens: 6, temperature: 0)
        let image = UserInput.Image.array(MLXArray([Float(0)]).materialized())
        let input = try await context.processor.prepare(
            input: UserInput(chat: [.user("document", images: [image])]))
        let prefix = try context.model.newCache(parameters: parameters)
        let result = try context.model.prepare(input, cache: prefix, state: nil, prefill: .init())
        guard case .logits(let output) = result else { return XCTFail("expected image prefill") }
        eval(prefix)
        let imageWasPrefilled = await images.next()
        XCTAssertEqual(imageWasPrefilled, true)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let source = ChatSession(
            context, promptCache: PromptCacheSnapshot(cache: prefix, state: output.state),
            generateParameters: parameters)
        try await source.saveCache(to: url)
        let expectedOffset = try XCTUnwrap(prefix.first?.offset)
        for question in ["title?", "author?"] {
            let snapshot = try loadPromptCacheSnapshot(url: url)
            let restored = try XCTUnwrap(snapshot.cache.first as? RingSlidingKVCache)
            XCTAssertEqual(restored.offset, expectedOffset)
            let session = ChatSession(
                context, promptCache: snapshot, generateParameters: parameters)
            let reply = try await session.respond(to: question)
            let usedImage = await images.next()
            XCTAssertEqual(usedImage, false)
            XCTAssertFalse(reply.isEmpty)
            let prefillLength = await session.withCache {
                ($0?.first as? RingSlidingKVCache)?.prefillLength ?? -1
            }
            XCTAssertEqual(prefillLength, expectedOffset + question.count + 3)
        }
    }

    func testCancelledRawRingFollowUpRestoresImagePrefixForRetry() async throws {
        let (_, preparedImages) = AsyncStream<Bool>.makeStream()
        let context = ringSessionContext(preparedImages: preparedImages)
        let image = UserInput.Image.array(MLXArray([Float(0)]).materialized())
        let input = try await context.processor.prepare(
            input: UserInput(chat: [.user("document", images: [image])]))
        let prefix = try context.model.newCache(parameters: nil)
        _ = try context.model.prepare(input, cache: prefix, state: nil, prefill: .init())
        eval(prefix)
        let expectedMetadata = try XCTUnwrap(prefix.first?.metaState)

        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let session = ChatSession(
            context, promptCache: PromptCacheSnapshot(cache: prefix),
            generateParameters: parameters)
        session.generateParameters.prefill.progress = { _, _ in
            withUnsafeCurrentTask { $0?.cancel() }
        }
        do {
            _ = try await session.respond(to: "title?")
            XCTFail("expected prefill to throw CancellationError")
        } catch is CancellationError {
            let metadata = await session.withCache { $0?.first?.metaState ?? [] }
            XCTAssertEqual(metadata, expectedMetadata)
        }

        session.generateParameters = parameters
        let reply = try await session.respond(to: "title?")
        XCTAssertFalse(reply.isEmpty)
    }

    func testRawPipelineSnapshotRejectsRingHistoryLostOnPeer() async throws {
        let (_, preparedImages) = AsyncStream<Bool>.makeStream()
        let stage = try PipelineStage(
            rank: 0, size: 2, layerCount: 2, transport: PeerWithLostRingHistory())
        let context = ringSessionContext(preparedImages: preparedImages, pipelineStage: stage)
        let ring = RingSlidingKVCache(windowSize: 2)
        let keys = MLXArray.ones([1, 1, 1, 1])
        _ = ring.update(keys: keys, values: keys)
        eval(ring.state)
        XCTAssertFalse(ring.hasLostHistory)
        let metadata = ring.metaState

        let session = ChatSession(
            context, promptCache: PromptCacheSnapshot(cache: [ring]),
            generateParameters: .init(maxTokens: 1, temperature: 0))
        do {
            _ = try await session.respond(to: "title?")
            XCTFail("all ranks must reject a raw snapshot with overwritten history")
        } catch ChatSessionError.noHistoryAvailable {
            XCTAssertEqual(ring.metaState, metadata)
        }
    }

    func testSaveCachePreservesRestoredState() async throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let stateKey = LMOutput.Key<MLXArray>("test.chatSessionState")
        let stateValue = MLXArray([Int32(2), 4, 6])
        var state = LMOutput.State()
        state[stateKey] = stateValue
        let promptCache = PromptCacheSnapshot(cache: [cache], metadata: [:], state: state)
        let session = ChatSession(
            model(), promptCache: promptCache, generateParameters: generationParameters)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        try await session.saveCache(to: url)
        let restored = try loadPromptCacheSnapshot(url: url)
        let restoredState = try XCTUnwrap(restored.state?[stateKey])

        XCTAssertTrue(allClose(restoredState, stateValue, rtol: 0, atol: 0).item(Bool.self))
    }

    // MARK: - Carrying model state

    /// The second turn of a session whose template rewrites the cached tail, so
    /// the cache must rewind to the longest common prefix while carrying state.
    private func rewindingTurn(declinesToRewind: Bool) async throws -> (
        info: GenerateCompletionInfo, firstPrompt: Int, secondPrompt: Int
    ) {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(
            renderedLengthContinuation: continuation,
            rewritesCachedTailOnContinuation: true)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        var context = Self.makeStateProducingModel(processor: processor)
        context.model = StateRewindingModel(context.model, declinesToRewind: declinesToRewind)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstPrompt = await lengthIterator.next()
        let reply = try await collectGeneration(session.streamDetails(to: "second"))
        let secondPrompt = await lengthIterator.next()
        return (reply.info, try XCTUnwrap(firstPrompt), try XCTUnwrap(secondPrompt))
    }

    /// Carried state no longer costs a stateful model its cache: the state
    /// follows the cache back, and only what the prefix does not hold is prefilled.
    func testCarriedStateRewindsWithTheCacheToTheLongestCommonPrefix() async throws {
        let turn = try await rewindingTurn(declinesToRewind: false)

        let commonPrefixLength = turn.firstPrompt - 1
        XCTAssertEqual(turn.info.cachedPromptTokenCount, commonPrefixLength)
        XCTAssertEqual(turn.info.promptTokenCount, turn.secondPrompt - commonPrefixLength)
    }

    /// A model that cannot derive its state for the prefix gets a rebuild, never
    /// a rewound cache paired with state describing the dropped tokens.
    func testStateTheModelCannotRewindRebuildsTheCache() async throws {
        let turn = try await rewindingTurn(declinesToRewind: true)

        XCTAssertEqual(turn.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(turn.info.promptTokenCount, turn.secondPrompt)
    }

    /// Stateful continuation models cannot safely rewind arbitrary model state
    /// when speculative proposals are rejected, so the session must use normal
    /// generation without loading a draft model.
    /// A model that hands back an anchor on every prefill still speculates, and
    /// the anchor survives the speculative turn: the iterator seeds it, threads
    /// it through verification, and hands it back for the next turn to persist.
    func testSpeculativeDecodingCarriesModelStateProducedByItsTurns() async throws {
        let context = Self.makeStateProducingModel()
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0.0)
        let session = ChatSession(
            context,
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModel: ModelContainer(context: model()),
                numDraftTokens: 2
            ),
            generateParameters: parameters
        )

        var info: GenerateCompletionInfo?
        for try await generation in session.streamDetails(to: "hello") {
            if let generationInfo = generation.info {
                info = generationInfo
            }
        }
        XCTAssertNotNil(try XCTUnwrap(info).speculativeDecodingTelemetry)

        // A second turn must succeed with the anchor the speculative turn carried.
        _ = try await session.respond(to: "hello again")

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try await session.saveCache(to: url)

        let restored = try loadPromptCacheSnapshot(url: url)
        XCTAssertNotNil(
            restored.state?[StateProducingModel.anchorKey],
            "the session dropped the model state produced by its turns")
    }

    /// Preserve the final decode state for the next model step.
    func testSessionCarriesStateProducedWhileDecoding() async throws {
        let session = ChatSession(
            Self.makeDecodeStateAdvancingModel(),
            generateParameters: GenerateParameters(maxTokens: 4))

        func decodeSteps() async throws -> Int32? {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension("safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try await session.saveCache(to: url)
            return try loadPromptCacheSnapshot(url: url)
                .state?[DecodeStateAdvancingModel.stepKey]?.item(Int32.self)
        }

        _ = try await session.respond(to: "first")
        // Post-prefill state is 0; each of the four decode steps adds one. Storing
        // the post-prefill value would leave this at 0 and re-anchor the next step
        // to a position the model has already moved past.
        let carried = try await decodeSteps()
        XCTAssertEqual(carried, 4)
    }

    /// A session restored from a snapshot preserves the model state and cache.
    func testStateProducingSessionSurvivesSaveAndRestore() async throws {
        let context = Self.makeStateProducingModel()
        let session = ChatSession(context, generateParameters: generationParameters)
        _ = try await session.respond(to: "hello")

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try await session.saveCache(to: url)

        let snapshot = try loadPromptCacheSnapshot(url: url)
        XCTAssertNotNil(
            snapshot.state?[StateProducingModel.anchorKey],
            "saveCache dropped the model state")

        let restored = ChatSession(
            Self.makeStateProducingModel(), promptCache: snapshot,
            generateParameters: generationParameters)
        let result = try await restored.respond(to: "hello again")
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    /// A snapshot can be built in process, not only read from disk, so a caller
    /// holding a cache and its state has a way to keep the two together.
    func testSessionAcceptsInProcessPromptCacheSnapshot() async throws {
        let context = Self.makeStateProducingModel()
        let parameters = GenerateParameters(maxTokens: 4, temperature: 0.0)

        // Warm a cache directly, the way a caller building a prefix cache in
        // process would, and pair it with its state without going through disk.
        let cache = try context.model.newCache(parameters: parameters)
        let input = try await context.processor.prepare(
            input: UserInput(chat: [.user("cached prefix")]))
        let iterator = try TokenIterator(
            input: input, model: context.model, cache: cache, parameters: parameters)
        XCTAssertTrue(cache.contains { $0.offset > 0 })

        let snapshot = PromptCacheSnapshot(cache: cache, state: iterator.state)
        XCTAssertNotNil(snapshot.state?[StateProducingModel.anchorKey])

        let restored = ChatSession(
            context, promptCache: snapshot, generateParameters: generationParameters)
        let result = try await restored.respond(to: "hello again")
        XCTAssertGreaterThan(result.count, targetLength, result)
    }

    func testForkContinuesTheConversationOfItsSource() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        let branch = await session.fork()
        let branchReply = try await collectGeneration(branch.streamDetails(to: "second"))
        let sourceReply = try await collectGeneration(session.streamDetails(to: "third"))

        // Both continue from the first prompt and the tokens it generated.
        XCTAssertEqual(branchReply.info.cachedPromptTokenCount, firstPromptLength + 3)
        XCTAssertEqual(sourceReply.info.cachedPromptTokenCount, firstPromptLength + 3)
    }

    func testForkWithHistoryPrefillsOnlyWhatItsCacheDoesNotHold() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let instructions = "shared instructions"
        let session = ChatSession(
            model(processor: processor),
            instructions: instructions,
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)
        // The instructions with an empty user message, rendered to find where the system prompt ends.
        _ = await lengthIterator.next()
        let sourceState = await session.withCache(Self.cachedValues)

        let fork = await session.fork(history: [])
        let forkReply = try await collectGeneration(fork.streamDetails(to: "second"))
        let forkRenderedLength = await lengthIterator.next()
        let forkPromptLength = try XCTUnwrap(forkRenderedLength)

        // The system marker, the instructions, their end marker and the user marker.
        let sharedPrefixLength = instructions.unicodeScalars.count + 3
        XCTAssertEqual(forkReply.info.cachedPromptTokenCount, sharedPrefixLength)
        XCTAssertEqual(forkReply.info.promptTokenCount, forkPromptLength - sharedPrefixLength)

        // The fork rewrote rows the source holds, and the source did not see it.
        let stateAfterFork = await session.withCache(Self.cachedValues)
        XCTAssertEqual(stateAfterFork, sourceState)
        let sourceReply = try await collectGeneration(session.streamDetails(to: "third"))
        XCTAssertEqual(sourceReply.info.cachedPromptTokenCount, firstPromptLength + 3)
    }

    func testForkStartsColdWhenTheTranscriptCarriesMedia() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        let answer = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)]).materialized()))

        // The source's tokens exactly, over a different image.
        let fork = await session.fork(history: [
            .user("inspect this", images: [.array(MLXArray([Float(1)]).materialized())]),
            .assistant(answer),
        ])
        let reply = try await collectGeneration(fork.streamDetails(to: "describe it"))

        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)

        // A branch keeps the transcript its cache was built from, media included.
        let branch = await session.fork()
        let branchReply = try await collectGeneration(branch.streamDetails(to: "describe it"))
        XCTAssertGreaterThan(branchReply.info.cachedPromptTokenCount, 0)
    }

    func testForkStartingColdCopiesNoCache() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let copies = CopyCounter()
        var context = Self.makeModel(
            processor: processor,
            configuration: processor.configuration,
            tokenizer: processor.tokenizer)
        context.model = CopyCountingLanguageModel(context.model, copies: copies)
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")

        _ = await session.fork(history: [
            .user("inspect this", images: [.array(MLXArray([Float(0)]).materialized())])
        ])
        XCTAssertEqual(copies.value, 0)

        // A text transcript reuses the cache, so the same session copies every layer.
        _ = await session.fork(history: [])
        let layerCount = await session.withCache { $0?.count ?? 0 }
        XCTAssertEqual(copies.value, layerCount)
    }

    func testForkWithHistoryKeepsOnlyTheSharedPrefixOnceItResponds() async throws {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        // Plain caches on every layer, so no sliding window drops the shared prefix.
        var context = Self.makeModel(processor: processor)
        context.model = CopyCountingLanguageModel(context.model, copies: CopyCounter())
        let session = ChatSession(
            context,
            instructions: "shared instructions",
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: String(repeating: "a long document ", count: 64))
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        let fork = await session.fork(history: [])
        let reply = try await collectGeneration(fork.streamDetails(to: "hi"))
        XCTAssertEqual(reply.info.cachedPromptTokenCount, "shared instructions".count + 3)

        // The fork holds the shared prefix and room to grow, not the document.
        let capacities =
            await fork.withCache { cache in
                (cache ?? []).compactMap { ($0 as? KVCacheSimple)?.keys?.dim(2) }
            } ?? []
        XCTAssertFalse(capacities.isEmpty)
        for capacity in capacities {
            XCTAssertLessThan(capacity, firstPromptLength)
        }
    }

    func testForkSharesTheDraftModelItsSourceHasNotLoaded() async throws {
        let loadCounter = DraftModelLoadCounter()
        let session = ChatSession(
            model(),
            speculativeDecoding: SpeculativeDecodingConfig(
                draftModelBytes: 0,
                numDraftTokens: 2
            ) {
                await loadCounter.increment()
                return ModelContainer(context: Self.makeModel())
            },
            generateParameters: GenerateParameters(maxTokens: 4, temperature: 0.0)
        )

        let fork = await session.fork()
        _ = try await session.respond(to: "hello")
        _ = try await fork.respond(to: "hello")

        let loadCount = await loadCounter.value
        XCTAssertEqual(loadCount, 1)
    }

    // MARK: - Detaching and attaching the prompt cache

    /// A model whose rendered prompts extend one another, and the length of each render.
    private func prefixPreservingModel() -> (ModelContext, AsyncStream<Int>) {
        let (renderedLengths, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        return (model(processor: processor), renderedLengths)
    }

    func testDetachWithoutARealizedCacheReturnsNil() async throws {
        let session = ChatSession(
            model(), history: [.user("first")], generateParameters: generationParameters)

        let promptCache = await session.detachCache()

        XCTAssertNil(promptCache)
    }

    func testDetachedCacheResumesItsConversationWhenAttachedAgain() async throws {
        let (context, renderedLengths) = prefixPreservingModel()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        let promptCache = await session.detachCache()
        let detached = try XCTUnwrap(promptCache)
        let status = try await session.cacheStatus()
        XCTAssertEqual(detached.tokens?.count, firstPromptLength + 3)
        XCTAssertEqual(status.phase, .planned)

        try await session.attachCache(detached)
        let reply = try await collectGeneration(session.streamDetails(to: "second"))

        XCTAssertEqual(reply.info.cachedPromptTokenCount, firstPromptLength + 3)
    }

    func testDetachedSessionKeepsItsConversation() async throws {
        let (context, renderedLengths) = prefixPreservingModel()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        _ = await session.detachCache()
        let reply = try await collectGeneration(session.streamDetails(to: "second"))
        let secondRenderedLength = await lengthIterator.next()
        let secondPromptLength = try XCTUnwrap(secondRenderedLength)

        // Without a cache the whole conversation is prefilled, first exchange included.
        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(reply.info.promptTokenCount, secondPromptLength)
        XCTAssertGreaterThan(secondPromptLength, firstPromptLength + 3)
    }

    func testSavedCacheResumesItsConversationInANewSession() async throws {
        let (context, renderedLengths) = prefixPreservingModel()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        let answer = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)

        // An application writes an idle conversation's cache away from the session's owner.
        let promptCache = await session.detachCache()
        try await Task.detached {
            try savePromptCache(url: url, snapshot: try XCTUnwrap(promptCache))
        }.value

        let resumed = ChatSession(
            context, history: [.user("first"), .assistant(answer)],
            generateParameters: GenerateParameters(maxTokens: 3))
        try await resumed.attachCache(try loadPromptCacheSnapshot(url: url))
        let reply = try await collectGeneration(resumed.streamDetails(to: "second"))
        let secondRenderedLength = await lengthIterator.next()
        let secondPromptLength = try XCTUnwrap(secondRenderedLength)

        XCTAssertEqual(reply.info.cachedPromptTokenCount, firstPromptLength + 3)
        XCTAssertEqual(reply.info.promptTokenCount, secondPromptLength - firstPromptLength - 3)
    }

    func testSaveCacheKeepsTheTokensItsCacheRepresents() async throws {
        let (context, renderedLengths) = prefixPreservingModel()
        var lengthIterator = renderedLengths.makeAsyncIterator()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        _ = try await session.respond(to: "first")
        let firstRenderedLength = await lengthIterator.next()
        let firstPromptLength = try XCTUnwrap(firstRenderedLength)
        try await session.saveCache(to: url)

        let restored = try loadPromptCacheSnapshot(url: url)
        let detached = await session.detachCache()
        XCTAssertEqual(restored.tokens?.count, firstPromptLength + 3)
        XCTAssertEqual(restored.tokens, detached?.tokens)
    }

    func testAttachedCacheWithoutTokensContinuesOnlyAsAFragment() async throws {
        let (context, _) = prefixPreservingModel()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        _ = try await session.respond(to: "first")
        let promptCache = await session.detachCache()
        let detached = try XCTUnwrap(promptCache)
        let fragment = PromptCacheSnapshot(cache: detached.cache, state: detached.state)

        // The session kept its transcript, which a cache without tokens cannot be matched to.
        do {
            try await session.attachCache(fragment)
            XCTFail("expected a prompt cache without tokens to be rejected")
        } catch is KVCacheError {
            // expected
        }

        let fresh = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        try await fresh.attachCache(fragment)
        let reply = try await collectGeneration(fresh.streamDetails(to: "second"))
        let status = try await fresh.cacheStatus()

        // A fragment appends the new prompt after the cache instead of matching it.
        let tokens = try XCTUnwrap(detached.tokens)
        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(status.processedTokenCount, tokens.count + reply.info.promptTokenCount + 3)
    }

    func testAttachRejectsTokensThatDisagreeWithTheCachedPositions() async throws {
        let (context, _) = prefixPreservingModel()
        let session = ChatSession(context, generateParameters: GenerateParameters(maxTokens: 3))
        _ = try await session.respond(to: "first")
        let promptCache = await session.detachCache()
        let detached = try XCTUnwrap(promptCache)
        let tokens = try XCTUnwrap(detached.tokens)

        do {
            try await session.attachCache(
                PromptCacheSnapshot(
                    cache: detached.cache, state: detached.state,
                    tokens: Array(tokens.dropLast())))
            XCTFail("expected tokens shorter than the cache to be rejected")
        } catch is KVCacheError {
            // expected
        }
    }

    func testAttachedCacheStartsColdWhenTheTranscriptCarriesMedia() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = MediaAwareInputProcessor(tokenizer: tokenizer)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3))

        _ = try await session.respond(
            to: "inspect this",
            image: .array(MLXArray([Float(0)])))
        let promptCache = await session.detachCache()
        try await session.attachCache(try XCTUnwrap(promptCache))
        let reply = try await collectGeneration(session.streamDetails(to: "describe it"))

        // Equal tokens cannot prove the cache holds this image rather than another.
        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)
    }

    func testCurrentCacheNilForHistorySessionBeforeGeneration() async throws {
        // .history state should behave like .empty: no cache until first generation
        let history: [Chat.Message] = [.user("hello"), .assistant("hi")]
        let session = ChatSession(
            model(), history: history, generateParameters: generationParameters)
        await session.withCache { cache in
            XCTAssertNil(cache)
        }
    }

    func testCurrentCacheNonNilForHistorySessionAfterGeneration() async throws {
        // after generation from .history state, cache transitions to .kvcache
        let history: [Chat.Message] = [.user("hello"), .assistant("hi")]
        let session = ChatSession(
            model(),
            history: history,
            generateParameters: generationParameters)
        _ = try await session.respond(to: "hello again")
        await session.withCache { cache in
            XCTAssertNotNil(cache)
        }
    }

    func testCurrentCacheNilAfterClear() async throws {
        // clear() resets to .empty; currentCache() should return nil again
        let session = ChatSession(model(), generateParameters: generationParameters)
        _ = try await session.respond(to: "hello")
        await session.withCache { cache in
            XCTAssertNotNil(cache)
        }
        await session.clear()
        await session.withCache { cache in
            XCTAssertNil(cache)
        }
    }

    func testEvictedVisionStaysUnloadedForCachedMediaAndReloadsWhenHistoryRebuilds() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let processor = MediaAwareInputProcessor(
            tokenizer: PrefixPreservingTokenizer(renderedLengthContinuation: continuation))
        let vision = OnDemandComponent(.vision) { Module() }
        vision.setSource(
            .init(urls: [], namespaces: [], perLayerQuantization: nil, prepare: { $0 }))
        var context = model(processor: processor)
        context.model = MaskTolerantLanguageModel(context.model, vision: vision)
        let container = ModelContainer(context: context)
        let session = ChatSession(
            container, generateParameters: GenerateParameters(maxTokens: 3, temperature: 0))
        _ = try await session.respond(to: "inspect this", image: .array(MLXArray([Float(0)])))
        XCTAssertTrue(vision.isLoaded)

        let evicted = await container.evict([.vision])
        XCTAssertEqual(evicted, [.vision])
        let warm = try await collectGeneration(session.streamDetails(to: "describe it"))
        XCTAssertGreaterThan(warm.info.cachedPromptTokenCount, 0)
        XCTAssertFalse(vision.isLoaded)

        try await session.evict()

        struct ReloadFailure: Error {}
        vision.setSource(
            .init(
                urls: [], namespaces: [], perLayerQuantization: nil,
                prepare: { _ in throw ReloadFailure() }))
        do {
            _ = try await session.respond(to: "failed retry")
            XCTFail("expected ReloadFailure")
        } catch is ReloadFailure {}

        let plannedAfterFailure = try await session.cacheStatus()
        XCTAssertEqual(plannedAfterFailure.phase, .planned)
        XCTAssertNil(plannedAfterFailure.processedTokenCount)
        XCTAssertFalse(vision.isLoaded)

        vision.setSource(
            .init(urls: [], namespaces: [], perLayerQuantization: nil, prepare: { $0 }))
        let cold = try await collectGeneration(session.streamDetails(to: "continue"))
        XCTAssertEqual(cold.info.cachedPromptTokenCount, 0)
        XCTAssertTrue(vision.isLoaded)
    }

    func testContextCopiesShareEviction() throws {
        let vision = OnDemandComponent(.vision) { Module() }
        vision.setSource(
            .init(urls: [], namespaces: [], perLayerQuantization: nil, prepare: { $0 }))
        var context = model()
        context.model = MaskTolerantLanguageModel(context.model, vision: vision)
        let copy = context
        _ = try vision.load()

        XCTAssertEqual(copy.evict([.vision, .audio]), [.vision])
        XCTAssertFalse(vision.isLoaded)
        XCTAssertTrue(context.evict([.vision]).isEmpty)
        XCTAssertTrue(model().evict([.vision]).isEmpty)
    }

    private actor EvictingSessionOwner {
        private let session: ChatSession

        init(container: ModelContainer, parameters: GenerateParameters) {
            session = ChatSession(container, generateParameters: parameters)
        }

        func respond(to prompt: String) async throws -> String {
            var text = ""
            for try await chunk in session.streamResponse(to: prompt) { text += chunk }
            return text
        }

        func status() async throws -> KVCacheStatus {
            try await session.cacheStatus()
        }

        func evict() async throws {
            try await session.evict()
            await session.synchronize()
        }
    }

    func testActorOwnedSessionEvictsAndReportsResidencyWithoutLosingHistory() async throws {
        let container = ModelContainer(context: model())
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let owner = EvictingSessionOwner(container: container, parameters: parameters)
        let answer = try await owner.respond(to: "first")
        let before = try await owner.status()
        XCTAssertEqual(before.phase, .realized)
        XCTAssertGreaterThan(before.memoryBytes, 0)

        try await owner.evict()

        let after = try await owner.status()
        XCTAssertEqual(after.phase, .planned)
        XCTAssertEqual(after.memoryBytes, 0)
        XCTAssertNil(after.processedTokenCount)
        XCTAssertEqual(after.requestedConfiguration, before.requestedConfiguration)
        let resumed = try await owner.respond(to: "second")
        let cold = ChatSession(
            container, history: [.user("first"), .assistant(answer)],
            generateParameters: parameters)
        let expected = try await cold.respond(to: "second")
        XCTAssertEqual(resumed, expected)
        let rebuilt = try await owner.status()
        XCTAssertEqual(rebuilt.phase, .realized)
        XCTAssertGreaterThan(rebuilt.memoryBytes, 0)
    }

    func testEvictRebuildsFromHistoryWithTheSameCacheConfiguration() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let container = ModelContainer(context: model(processor: processor))

        for parameters in [
            GenerateParameters(maxTokens: 3, temperature: 0),
            GenerateParameters(maxTokens: 3, maxKVSize: 8, temperature: 0),
            GenerateParameters(maxTokens: 3, kvBits: 4, temperature: 0),
        ] {
            let session = ChatSession(
                container, instructions: "keep the context", generateParameters: parameters)
            let answer = try await session.respond(to: "first question")
            try await session.evict()
            let progress = await session.cacheProgress()
            XCTAssertNil(progress)
            XCTAssertEqual(session.instructions, "keep the context")

            let resumed = try await collectGeneration(session.streamDetails(to: "second question"))
            let cold = ChatSession(
                container, instructions: "keep the context",
                history: [.user("first question"), .assistant(answer)],
                generateParameters: parameters)
            let rebuilt = try await collectGeneration(cold.streamDetails(to: "second question"))
            XCTAssertEqual(resumed.text, rebuilt.text)
            XCTAssertEqual(resumed.info.cachedPromptTokenCount, 0)
            XCTAssertEqual(resumed.info.promptTokenCount, rebuilt.info.promptTokenCount)
            let resumedState = await session.withCache(Self.cachedValues)
            let rebuiltState = await cold.withCache(Self.cachedValues)
            XCTAssertEqual(resumedState, rebuiltState)
        }
    }

    func testEvictBeforeGenerationPreservesHistory() async throws {
        let container = ModelContainer(context: model())
        let components = await container.evict([.vision])
        XCTAssertTrue(components.isEmpty)
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let empty = ChatSession(container, generateParameters: parameters)
        try await empty.evict()
        try await empty.evict()
        let history: [Chat.Message] = [.user("first"), .assistant("answer")]
        let session = ChatSession(container, history: history, generateParameters: parameters)
        try await session.evict()

        let reply = try await session.respond(to: "second")
        let cold = ChatSession(container, history: history, generateParameters: parameters)
        let expected = try await cold.respond(to: "second")
        XCTAssertEqual(reply, expected)
    }

    func testEvictRejectsRawCachesWithoutChangingThem() async throws {
        let container = ModelContainer(context: model())
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let cache = try await container.perform { context in
            SendableBox(try context.model.newCache(parameters: parameters))
        }.consume()
        let session = ChatSession(container, cache: cache, generateParameters: parameters)
        _ = try await session.respond(to: "first")
        let before = await session.withCache(Self.cachedValues)
        let progress = await session.cacheProgress()

        do {
            try await session.evict()
            XCTFail("expected a missing-history error")
        } catch ChatSessionError.noHistoryAvailable {
        }

        let after = await session.withCache(Self.cachedValues)
        let afterProgress = await session.cacheProgress()
        XCTAssertEqual(before, after)
        XCTAssertEqual(progress?.main, afterProgress?.main)
        _ = try await session.respond(to: "second")
    }

    func testEvictLeavesForksWarm() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0))
        _ = try await session.respond(to: "first")
        let fork = await session.fork()
        let before = await fork.withCache(Self.cachedValues)

        try await session.evict()

        let after = await fork.withCache(Self.cachedValues)
        XCTAssertEqual(before, after)
        let warm = try await collectGeneration(fork.streamDetails(to: "second"))
        let cold = try await collectGeneration(session.streamDetails(to: "second"))
        XCTAssertGreaterThan(warm.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(cold.info.cachedPromptTokenCount, 0)
    }

    func testEvictReleasesHybridCachesAndRebuildsRecurrentState() async throws {
        let data = Data(
            """
            {
                "model_type": "qwen3_5", "hidden_size": 64, "num_hidden_layers": 2,
                "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 16, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "vocab_size": 128,
                "full_attention_interval": 2, "tie_word_embeddings": true
            }
            """.utf8)
        let model = Qwen35TextModel(
            try JSONDecoder().decode(Qwen35TextConfiguration.self, from: data))
        materializeModelForInference(model)
        let tokenizer = PseudoWordTokenizer(vocabularySize: 128)
        let processor = TestInputProcessor(
            tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator(), vocabularySize: 128)
        let container = ModelContainer(
            context: ModelContext(
                configuration: processor.configuration, model: model, processor: processor,
                tokenizer: processor.tokenizer))
        let parameters = GenerateParameters(maxTokens: 3, maxKVSize: 8, temperature: 0)
        let session = ChatSession(container, generateParameters: parameters)
        let question = "a longer question that fills and wraps the attention window before eviction"
        let answer = try await session.respond(to: question)
        let references: [CacheReference] =
            await session.withCache { cache in
                XCTAssertTrue(cache?.contains { $0 is MambaCache } ?? false)
                XCTAssertTrue(cache?.contains { $0 is RotatingKVCache } ?? false)
                return (cache ?? []).map(CacheReference.init)
            } ?? []
        XCTAssertEqual(references.count, 2)
        XCTAssertTrue(references.allSatisfy { $0.value != nil })

        try await session.evict()

        XCTAssertTrue(references.allSatisfy { $0.value == nil })
        let resumed = try await session.respond(to: "continue")
        let cold = ChatSession(
            container, history: [.user(question), .assistant(answer)],
            generateParameters: parameters)
        let rebuilt = try await cold.respond(to: "continue")
        XCTAssertEqual(resumed, rebuilt)
        let resumedState = await session.withCache(Self.cachedValues)
        let rebuiltState = await cold.withCache(Self.cachedValues)
        XCTAssertEqual(resumedState, rebuiltState)
    }

    func testEvictRebuildsDraftCachesWithoutReloadingTheDraftModel() async throws {
        let (_, tokenContinuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: tokenContinuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let context = model(processor: processor)
        let draft = ModelContainer(context: model())
        let loads = DraftModelLoadCounter()
        let session = ChatSession(
            ModelContainer(context: context),
            speculativeDecoding: SpeculativeDecodingConfig(draftModelBytes: 1) {
                await loads.increment()
                return draft
            },
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0))
        _ = try await session.respond(to: "first")
        _ = try await session.respond(to: "second")
        let before = await session.cacheProgress()
        XCTAssertNotNil(before?.draft)
        XCTAssertGreaterThan(before?.main ?? 0, 0)
        XCTAssertGreaterThan(before?.draft ?? 0, 0)

        try await session.evict()

        let evicted = await session.cacheProgress()
        XCTAssertNil(evicted)
        let reply = try await collectGeneration(session.streamDetails(to: "third"))
        XCTAssertNotNil(reply.info.speculativeDecodingTelemetry)
        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)
        let after = await session.cacheProgress()
        XCTAssertNotNil(after?.draft)
        XCTAssertGreaterThan(after?.main ?? 0, 0)
        XCTAssertGreaterThan(after?.draft ?? 0, 0)
        let loadCount = await loads.value
        XCTAssertEqual(loadCount, 1)
    }

    func testEvictDropsCarriedModelState() async throws {
        let (states, stateContinuation) = AsyncStream<Int?>.makeStream()
        let (_, tokenContinuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: tokenContinuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        var context = model(processor: processor)
        let inner = try XCTUnwrap(context.model as? Gemma3TextModel)
        context.model = StateProducingModel(inner, prefillStates: stateContinuation)
        let session = ChatSession(
            ModelContainer(context: context),
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0))
        _ = try await session.respond(to: "first")
        _ = try await session.respond(to: "second")

        try await session.evict()
        _ = try await session.respond(to: "third")

        stateContinuation.finish()
        var recorded: [Int?] = []
        for await state in states { recorded.append(state) }
        // A turn can prefill in two passes, paused at a checkpoint before its last token.
        XCTAssertEqual(recorded, [nil, 0, 0, nil, 0])
    }

    func testEvictWaitsForCancelledGenerationCleanup() async throws {
        let (messages, continuation) = AsyncStream<[RecordedMessage]>.makeStream()
        let processor = TestInputProcessor(
            tokenizer: PseudoWordTokenizer(), configuration: ModelConfiguration(id: "test"),
            messageGenerator: RecordingMessageGenerator(continuation: continuation))
        let session = ChatSession(
            model(processor: processor), generateParameters: GenerateParameters(maxTokens: 50))
        for try await _ in session.streamResponse(to: "interrupted") { break }

        try await session.evict()

        let progress = await session.cacheProgress()
        XCTAssertNil(progress)
        session.generateParameters = GenerateParameters(maxTokens: 1)
        _ = try await session.respond(to: "next question")
        continuation.finish()
        var calls: [[RecordedMessage]] = []
        for await call in messages { calls.append(call) }
        XCTAssertEqual(calls.count, 2)
        XCTAssertEqual(calls[1], [.init(role: .user, content: "next question")])
    }

    func testEvictWaitsForGenerationAndRetainsTheCompletedTurn() async throws {
        let (entered, enteredContinuation) = AsyncStream<Void>.makeStream()
        let (release, releaseContinuation) = AsyncStream<Void>.makeStream()
        let base = TestInputProcessor()
        let container = ModelContainer(
            context: Self.makeModel(
                processor: GatedInputProcessor(entered: enteredContinuation, release: release),
                configuration: base.configuration, tokenizer: base.tokenizer))
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let session = ChatSession(container, generateParameters: parameters)
        let stream = session.streamDetails(to: "first")
        var preparation = entered.makeAsyncIterator()
        _ = await preparation.next()
        let unblock = Task {
            releaseContinuation.yield(())
            releaseContinuation.finish()
        }

        try await session.evict()

        await unblock.value
        let progress = await session.cacheProgress()
        XCTAssertNil(progress)
        let first = try await collectGeneration(stream)
        XCTAssertEqual(first.info.generationTokenCount, 3)
        let next = try await session.respond(to: "second")
        let cold = ChatSession(
            container, history: [.user("first"), .assistant(first.text)],
            generateParameters: parameters)
        let expected = try await cold.respond(to: "second")
        XCTAssertEqual(next, expected)
        enteredContinuation.finish()
    }

    func testCacheStatusPreservesTheRealizedRequestWhenParametersChange() async throws {
        let initialConfiguration = KVCacheConfiguration(
            strategy: .turboQuant(.qualityFirst))
        let session = ChatSession(
            model(),
            cache: [KVCacheSimple()],
            generateParameters: GenerateParameters(kvCache: initialConfiguration))

        session.generateParameters.kvCache = KVCacheConfiguration(strategy: .fullPrecision)

        let status = try await session.cacheStatus()
        XCTAssertEqual(status.phase, .realized)
        XCTAssertEqual(status.requestSource, .typed)
        XCTAssertEqual(status.requestedConfiguration, initialConfiguration)
    }

    func testSessionRetainsCacheReplacementTriggeredDuringDecode() async throws {
        let (_, continuation) = AsyncStream<Int>.makeStream()
        let tokenizer = PrefixPreservingTokenizer(renderedLengthContinuation: continuation)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "test"),
            messageGenerator: DefaultMessageGenerator())
        let affine = try AffineKVCacheConfiguration(
            bits: 4, groupSize: 64, compressionStart: 8)
        let session = ChatSession(
            model(processor: processor),
            generateParameters: GenerateParameters(
                maxTokens: 3,
                kvCache: KVCacheConfiguration(
                    strategy: .affine(affine), compatibility: .allowPartial),
                temperature: 0))

        _ = try await session.respond(to: "hello")
        let observedFirstOffset = try await session.withCache { cache in
            let cache = try XCTUnwrap(cache)
            let quantized = try XCTUnwrap(
                cache.first { $0 is QuantizedKVCache } as? QuantizedKVCache)
            return quantized.offset
        }
        let firstOffset = try XCTUnwrap(observedFirstOffset)
        let firstStatus = try await session.cacheStatus()
        XCTAssertEqual(firstStatus.processedTokenCount, firstOffset)
        XCTAssertEqual(firstStatus.phase, .realized)
        XCTAssertEqual(firstStatus.requestSource, .typed)
        XCTAssertEqual(firstStatus.requestedStrategy, .affine)
        XCTAssertGreaterThan(firstStatus.compressedLayerCount, 0)
        XCTAssertTrue(
            firstStatus.layers.contains {
                $0.state == .active && $0.resolvedStrategy == .affine
            })

        _ = try await session.respond(to: "hello again")
        try await session.withCache { cache in
            let cache = try XCTUnwrap(cache)
            let quantized = try XCTUnwrap(
                cache.first { $0 is QuantizedKVCache } as? QuantizedKVCache)
            XCTAssertGreaterThan(quantized.offset, firstOffset)
        }
    }

    func testModelContainerReportsCappedSlidingAndFullAttentionCaches() async throws {
        let container = ModelContainer(context: model())
        let parameters = GenerateParameters(maxTokens: 1, maxKVSize: 64)

        let status = try await container.cacheStatus(parameters: parameters)

        XCTAssertEqual(status.requestSource, .legacy)
        XCTAssertEqual(status.requestedConfiguration?.capacity?.maxTokens, 64)
        XCTAssertEqual(status.capacityDisposition, .fullyApplied)
        XCTAssertEqual(status.layers.count, 8)
        XCTAssertTrue(status.attentionMaxSizes.allSatisfy { $0 == 64 })
    }

    func testModelContainerPreservesNativeSlidingWindowForTypedCapacity() async throws {
        let container = ModelContainer(context: model())
        let capacity = try KVCacheConfiguration.Capacity(
            maxTokens: 64, preservedPrefixTokens: 3)
        let parameters = GenerateParameters(
            maxTokens: 1,
            kvCache: KVCacheConfiguration(capacity: capacity))

        let status = try await container.cacheStatus(parameters: parameters)

        XCTAssertEqual(status.requestSource, .typed)
        XCTAssertEqual(status.requestedConfiguration?.capacity, capacity)
        XCTAssertEqual(status.capacityDisposition, .fullyApplied)
        XCTAssertEqual(status.capacityAppliedLayerCount, 1)
        XCTAssertEqual(status.layers.count, 8)
        XCTAssertEqual(
            status.attentionMaxSizes.compactMap { $0 },
            [512, 512, 512, 512, 512, 64, 512, 512])
    }

    func testSessionReportsRealizedRawCacheInsteadOfPlannedLayout() async throws {
        let rawCache: [KVCache] = Array(repeating: 0, count: 8).map { _ in KVCacheSimple() }
        let session = ChatSession(
            model(),
            cache: rawCache,
            generateParameters: GenerateParameters(maxTokens: 1, maxKVSize: 64))

        let status = try await session.cacheStatus()

        XCTAssertEqual(status.phase, .realized)
        XCTAssertEqual(status.requestSource, .legacy)
        XCTAssertEqual(status.requestedConfiguration?.capacity?.maxTokens, 64)
        XCTAssertEqual(status.capacityDisposition, .ignored)
        XCTAssertTrue(status.attentionMaxSizes.allSatisfy { $0 == nil })
    }

    func testSessionRebuildsStructuredCacheWhenMaxKVSizeChanges() async throws {
        let session = ChatSession(
            model(), generateParameters: GenerateParameters(maxTokens: 1))

        _ = try await session.respond(to: "first")
        let initial = try await session.cacheStatus()
        XCTAssertEqual(initial.capacityDisposition, .notRequested)
        XCTAssertTrue(initial.attentionMaxSizes.contains(512))
        XCTAssertTrue(initial.attentionMaxSizes.contains(nil))

        session.generateParameters = GenerateParameters(maxTokens: 1, maxKVSize: 64)
        let stale = try await session.cacheStatus()
        XCTAssertEqual(stale.phase, .realized)
        XCTAssertNil(stale.requestedConfiguration)

        _ = try await session.respond(to: "second")
        let limited = try await session.cacheStatus()
        XCTAssertEqual(limited.capacityDisposition, .fullyApplied)
        XCTAssertEqual(limited.requestSource, .legacy)
        XCTAssertTrue(limited.attentionMaxSizes.allSatisfy { $0 == 64 })
        await session.withCache { cache in
            XCTAssertEqual(cache?.count, 8)
            XCTAssertTrue(cache?.allSatisfy { $0.maxSize == 64 } == true)
        }

        session.generateParameters = GenerateParameters(maxTokens: 1)
        _ = try await session.respond(to: "third")
        let restored = try await session.cacheStatus()
        XCTAssertEqual(restored.capacityDisposition, .notRequested)
        XCTAssertTrue(restored.attentionMaxSizes.contains(512))
        XCTAssertTrue(restored.attentionMaxSizes.contains(nil))
    }

    func testSessionRebuildsWhenTypedRequestRestoresNativeWindows() async throws {
        let session = ChatSession(
            model(),
            generateParameters: GenerateParameters(maxTokens: 1, maxKVSize: 64))

        _ = try await session.respond(to: "legacy")
        let legacy = try await session.cacheStatus()
        XCTAssertEqual(legacy.capacityDisposition, .fullyApplied)
        XCTAssertEqual(legacy.requestSource, .legacy)
        XCTAssertTrue(legacy.attentionMaxSizes.allSatisfy { $0 == 64 })

        let capacity = try KVCacheConfiguration.Capacity(maxTokens: 64)
        session.generateParameters = GenerateParameters(
            maxTokens: 1,
            kvCache: KVCacheConfiguration(
                capacity: capacity,
                compatibility: .allowPartial))

        _ = try await session.respond(to: "typed")
        let typed = try await session.cacheStatus()
        XCTAssertEqual(typed.requestSource, .typed)
        XCTAssertEqual(typed.capacityDisposition, .fullyApplied)
        XCTAssertEqual(typed.capacityAppliedLayerCount, 1)
        XCTAssertEqual(
            typed.attentionMaxSizes.compactMap { $0 },
            [512, 512, 512, 512, 512, 64, 512, 512])
    }

    /// something that looks like a view model
    @MainActor class ChatModel {
        let session: ChatSession

        public var messages = [Chat.Message]()

        private var task: Task<Void, Error>?
        public var isBusy: Bool {
            task != nil
        }

        init(model: ModelContext) {
            self.session = ChatSession(model)
        }

        public func cancel() {
            task?.cancel()
        }

        public func respond(_ message: String) {
            guard task == nil else { return }

            self.messages.append(.init(role: .user, content: message))
            self.messages.append(.init(role: .assistant, content: "..."))
            let lastIndex = self.messages.count - 1

            self.task = Task {
                var first = true
                for try await item in session.streamResponse(to: message) {
                    if first {
                        self.messages[lastIndex].content = item
                        first = false
                    } else {
                        self.messages[lastIndex].content += item
                    }
                }
                self.task = nil
            }
        }
    }

    @MainActor
    func testViewModel() async throws {
        let model = ChatModel(model: model())

        // start producing a response but interrupt it
        // triggers https://github.com/ml-explore/mlx-swift/pull/323
        model.respond("message1")
        try await Task.sleep(for: .milliseconds(50))
        model.cancel()

        // wait for it to finish
        while model.isBusy {
            try await Task.sleep(for: .milliseconds(10))
        }

        // try another message, wait for full completion (but cap the length)
        model.session.generateParameters = self.generationParameters
        model.respond("message2")
        while model.isBusy {
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}
