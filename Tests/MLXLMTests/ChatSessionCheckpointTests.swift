// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXScriptedLM
import XCTest

@testable import MLXLMCommon

/// A template that drops a reply's reasoning cannot be followed by a trim once a sliding window
/// wraps or recurrent state moves on. These turns resume from the checkpoint the session took
/// before the reply.
final class ChatSessionCheckpointTests: XCTestCase {

    /// ChatML that drops past reasoning, as Mellum 2.1 and Qwen3 render history, and prefills an
    /// empty reasoning block when thinking is off.
    private struct ReasoningDroppingTemplate: ScriptedChatTemplate {
        var specialTokens: [String] {
            [ChatMLTemplate.imStart, ChatMLTemplate.imEnd, "<think>", "</think>"]
        }
        var corpus: [String] {
            ["system\n", "user\n", "assistant\n", "\n\n", "word ", "reason", "answer"]
        }
        var endOfTurnToken: String? { ChatMLTemplate.imEnd }

        func render(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [String] {
            var segments: [String] = []
            let lastUser = messages.lastIndex { $0["role"] as? String == "user" } ?? -1
            for (index, message) in messages.enumerated() {
                let role = message["role"] as? String ?? ""
                var content = message["content"] as? String ?? ""
                if role == "assistant", index < lastUser, let end = content.range(of: "</think>") {
                    content = String(content[end.upperBound...].drop(while: \.isNewline))
                }
                segments += [ChatMLTemplate.imStart, role + "\n"]
                segments += content.isEmpty ? [] : [content]
                segments += [ChatMLTemplate.imEnd, "\n"]
            }
            segments += [ChatMLTemplate.imStart, "assistant\n"]
            if additionalContext?["enable_thinking"] as? Bool == false {
                segments += ["<think>", "\n\n", "</think>", "\n\n"]
            }
            return segments
        }
    }

    /// Renders the reply `word answer` as `answerword `, as a Qwen template renders a call's
    /// arguments sorted by name: the next prompt rewrites the latest reply.
    private struct ReorderingTemplate: ScriptedChatTemplate {
        let base = ReasoningDroppingTemplate()
        var specialTokens: [String] { base.specialTokens }
        var corpus: [String] { base.corpus }
        var endOfTurnToken: String? { base.endOfTurnToken }

        func render(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [String] {
            let reordered = messages.map { message -> [String: any Sendable] in
                guard message["role"] as? String == "assistant",
                    message["content"] as? String == "word answer"
                else { return message }
                var message = message
                message["content"] = "answerword "
                return message
            }
            return try base.render(
                messages: reordered, tools: tools, additionalContext: additionalContext)
        }
    }

    /// Serves `base`'s attention caches beside recurrent state that sums every token it has
    /// seen, and records each forward with the sum it started from. Without recurrent state,
    /// the carried sum stands in for it. With `chunksPrefill`, it prefills a long prompt as
    /// `LLMModel` does and, like it, carries no state through the chunks.
    private final class RecurrentStateModel: Module, LanguageModel {
        static let carriedSum = LMOutput.Key<Int>("checkpoint.carriedSum")
        let base: any LanguageModel
        let recurrentState: Bool
        let chunksPrefill: Bool
        private(set) var forwards: [(tokens: [Int], stateBefore: Int, carriedBefore: Int)] = []
        private(set) var encodedImages = 0

        init(_ base: any LanguageModel, recurrentState: Bool = true, chunksPrefill: Bool = false) {
            self.base = base
            self.recurrentState = recurrentState
            self.chunksPrefill = chunksPrefill
            super.init()
        }

        func clearForwards() { forwards.removeAll() }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            encodedImages += input.image?.pixels.size ?? 0
            let total = input.text.tokens.size
            guard chunksPrefill, total > prefill.resolvedStepSize() else {
                return .tokens(input.text)
            }
            let processed = try withPreparedCache(cache, lengths: input.text.sequenceLengths) {
                try prefill.forEachChunk(total: total) { range in
                    eval(self(input.text[.newAxis, range], cache: cache, state: nil).logits)
                }
            }
            return .tokens(input.text[processed...])
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            let recurrent = recurrentState ? cache?.last as? MambaCache : nil
            let tokens = input.tokens.asArray(Int.self)
            let carriedBefore = state?[Self.carriedSum] ?? 0
            let before = recurrent.map { $0[0]?.item(Int.self) ?? 0 } ?? carriedBefore
            forwards.append((tokens, before, carriedBefore))
            if let recurrent {
                recurrent[0] = MLXArray(before + tokens.reduce(0, +))
                recurrent.offset += tokens.count
            }
            let output = base(
                input, cache: cache.map { recurrentState ? Array($0.dropLast()) : $0 }, state: nil)
            var carried = LMOutput.State()
            carried[Self.carriedSum] = (state?[Self.carriedSum] ?? 0) + tokens.reduce(0, +)
            return LMOutput(logits: output.logits, state: chunksPrefill ? nil : carried)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters) + (recurrentState ? [MambaCache()] : [])
        }
    }

    /// Forces each pass to emit `tokens`.
    private struct ForcedReply: LogitProcessor {
        let tokens: [Int]
        var emitted = 0

        mutating func prompt(_ prompt: MLXArray) {}

        func process(logits: MLXArray) -> MLXArray {
            var row = [Float](repeating: -1e9, count: logits.dim(-1))
            row[tokens[min(emitted, tokens.count - 1)]] = 0
            return MLXArray(row).reshaped(logits.shape).asType(logits.dtype)
        }

        mutating func didSample(token: MLXArray) { emitted += 1 }
    }

    /// Prepares one pixel per image and an `<image>` placeholder before the text of each message
    /// that has one.
    private struct ImageInputProcessor: UserInputProcessor {
        struct Placeholders: MessageGenerator {
            func generate(message: Chat.Message) -> Message {
                var dictionary = DefaultMessageGenerator().generate(message: message)
                dictionary["content"] =
                    String(repeating: "<image>", count: message.images.count) + message.content
                return dictionary
            }
        }

        let base: TestInputProcessor

        func prepare(input: UserInput) throws -> LMInput {
            let text = try base.prepare(input: input).text
            guard !input.images.isEmpty else { return LMInput(text: text) }
            return LMInput(text: text, image: .init(pixels: MLXArray.zeros([input.images.count])))
        }
    }

    /// Splits a prompt as a Qwen VL model does: the suffix keeps the images whose placeholders
    /// it holds.
    private final class ImageSplittingModel: Module, LanguageModel, PreparedInputSplitting {
        let base: RecurrentStateModel
        let placeholder: Int

        init(_ base: RecurrentStateModel, placeholder: Int) {
            self.base = base
            self.placeholder = placeholder
            super.init()
        }

        func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
            -> LMInput?
        {
            let suffix = input.text.tokens[prefixTokenCount...]
            let images = suffix.asArray(Int.self).count { $0 == placeholder }
            return LMInput(
                text: .init(tokens: suffix),
                image: images == 0 ? nil : .init(pixels: MLXArray.zeros([images])))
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

    private var tokenizer = ScriptedTokenizer(
        corpus: [], template: ReasoningDroppingTemplate())
    private let firstQuestion = String(repeating: "word ", count: 40)

    private func makeSession(
        reply: String, instructions: String? = nil, reasoning: ReasoningConfig? = nil,
        additionalContext: [String: any Sendable]? = nil,
        prefill: PrefillParameters = .init(), kvCache: KVCacheConfiguration? = nil,
        headDim: Int = 16, slidingWindowPattern: Int = 2, recurrentState: Bool = true,
        chunksPrefill: Bool = false, images: Bool = false, splitsImages: Bool = true
    ) throws -> (ChatSession, RecurrentStateModel) {
        let eos = try XCTUnwrap(tokenizer.eosTokenId)
        let configuration = ModelConfiguration(
            id: "checkpoint-test", eosTokenIds: [eos], reasoningConfig: reasoning)
        let base = Gemma3TextModel(
            Gemma3TextConfiguration(
                modelType: "text", hiddenSize: 32, hiddenLayers: 2, intermediateSize: 32,
                attentionHeads: 2, headDim: headDim, rmsNormEps: 0.00001,
                vocabularySize: tokenizer.vocabulary.size, kvHeads: 1,
                ropeTheta: 1_000_000, ropeLocalBaseFreq: 10_000, ropeTraditional: false,
                queryPreAttnScalar: 16, slidingWindow: 16,
                slidingWindowPattern: slidingWindowPattern, maxPositionEmbeddings: 4096))
        eval(base)
        let model = RecurrentStateModel(
            base, recurrentState: recurrentState, chunksPrefill: chunksPrefill)
        let replyTokens = tokenizer.encode(text: reply, addSpecialTokens: false) + [eos]
        let messages: any MessageGenerator =
            images ? ImageInputProcessor.Placeholders() : DefaultMessageGenerator()
        let text = TestInputProcessor(
            tokenizer: tokenizer, configuration: configuration, messageGenerator: messages,
            vocabularySize: tokenizer.vocabulary.size)
        let processor: any UserInputProcessor = images ? ImageInputProcessor(base: text) : text
        let served: any LanguageModel =
            images && splitsImages
            ? ImageSplittingModel(
                model, placeholder: try XCTUnwrap(tokenizer.convertTokenToId("<image>")))
            : model
        let session = ChatSession(
            ModelContext(
                configuration: configuration, model: served, processor: processor,
                tokenizer: tokenizer),
            instructions: instructions,
            generateParameters: GenerateParameters(
                maxTokens: replyTokens.count + 1, kvCache: kvCache, temperature: 0, prefill: prefill
            ),
            additionalContext: additionalContext)
        session.components = GenerationComponents(logitProcessorFactory: {
            ForcedReply(tokens: replyTokens)
        })
        return (session, model)
    }

    private func respond(
        _ session: ChatSession, to prompt: String, role: Chat.Message.Role = .user,
        images: [UserInput.Image] = []
    ) async throws -> (text: String, info: GenerateCompletionInfo) {
        var text = ""
        var info: GenerateCompletionInfo?
        for try await item in session.streamDetails(to: prompt, role: role, images: images) {
            text += item.chunk ?? ""
            info = item.info ?? info
        }
        return (text, try XCTUnwrap(info))
    }

    private func render(
        _ messages: [(role: String, content: String)],
        additionalContext: [String: any Sendable]? = nil
    ) throws -> [Int] {
        try tokenizer.applyChatTemplate(
            messages: messages.map { ["role": $0.role, "content": $0.content] }, tools: nil,
            additionalContext: additionalContext)
    }

    /// Asserts the second turn prefilled exactly the prompt past `prefix`, starting from the
    /// recurrent state of the tokens before it.
    private func assertResumes(
        _ model: RecurrentStateModel, from prefix: Int, of prompt: [Int],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let prefilled = model.forwards.flatMap { $0.tokens }.prefix(prompt.count - prefix)
        XCTAssertEqual(Array(prefilled), Array(prompt.dropFirst(prefix)), file: file, line: line)
        XCTAssertEqual(
            model.forwards.first?.stateBefore, prompt.prefix(prefix).reduce(0, +),
            file: file, line: line)
        XCTAssertEqual(
            model.forwards.first?.carriedBefore,
            model.chunksPrefill ? 0 : prompt.prefix(prefix).reduce(0, +),
            file: file, line: line)
    }

    func testCacheStatusReportsBoundedCheckpointMemorySeparately() async throws {
        let (session, _) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        let planned = try await session.cacheStatus()
        XCTAssertEqual(planned.phase, .planned)
        XCTAssertNil(planned.checkpoint)

        let first = try await respond(session, to: firstQuestion)
        let status = try await session.cacheStatus()
        // Global history adds no checkpoint storage; only the window and recurrent state do.
        let checkpointBytes = 2 * 16 * 16 * MemoryLayout<Float>.size + MemoryLayout<Int32>.size
        XCTAssertEqual(status.phase, .realized)
        XCTAssertEqual(status.checkpoint?.memory, checkpointBytes)
        let checkpoint = try XCTUnwrap(status.checkpoint)
        let prefix = try render([("user", firstQuestion)]).count - 1
        XCTAssertEqual(checkpoint.tokens, prefix)
        XCTAssertLessThan(checkpoint.tokens, try XCTUnwrap(status.processedTokenCount))
        let liveBytes = await session.withCache { KVCacheStatus(cache: $0 ?? []).memoryBytes }
        XCTAssertEqual(status.memoryBytes, liveBytes)

        _ = try await respond(session, to: firstQuestion)
        let updated = try await session.cacheStatus()
        XCTAssertEqual(updated.checkpoint?.memory, checkpointBytes)
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", firstQuestion),
        ])
        XCTAssertEqual(updated.checkpoint?.tokens, prompt.count - 1)

        await session.clear()
        let cleared = try await session.cacheStatus()
        XCTAssertEqual(cleared.phase, .planned)
        XCTAssertEqual(cleared.memoryBytes, 0)
        XCTAssertNil(cleared.checkpoint)
    }

    func testForkReportsItsRetainedCheckpointAfterTheSourceIsCleared() async throws {
        let (session, _) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        _ = try await respond(session, to: firstQuestion)
        let original = try await session.cacheStatus()
        let fork = await session.fork()
        let forked = try await fork.cacheStatus()
        let checkpoint = try XCTUnwrap(original.checkpoint)
        XCTAssertGreaterThan(checkpoint.memory, 0)
        XCTAssertEqual(forked.checkpoint, checkpoint)

        await session.clear()
        let retained = try await fork.cacheStatus()
        XCTAssertEqual(retained.checkpoint, forked.checkpoint)
        let reply = try await respond(fork, to: "word")
        XCTAssertGreaterThan(reply.info.cachedPromptTokenCount, 0)
    }

    func testAForkThatStartsAnotherConversationResumesAfterThePreamble() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let (session, model) = try makeSession(reply: "answer", instructions: instructions)
        _ = try await respond(session, to: firstQuestion)
        let status = try await session.cacheStatus()
        let checkpointBytes = 2 * 16 * 16 * MemoryLayout<Float>.size + MemoryLayout<Int32>.size
        XCTAssertEqual(status.checkpoint?.memory, 2 * checkpointBytes, "one preamble, one turn")

        let fork = await session.fork(history: [])
        model.clearForwards()
        let reply = try await respond(fork, to: "reason")

        let prompt = try render([("system", instructions), ("user", "reason")])
        let preamble = zip(try render([("system", instructions), ("user", "")]), prompt)
            .prefix { $0 == $1 }.count
        XCTAssertGreaterThan(preamble, 16, "the preamble must wrap the window")
        XCTAssertEqual(reply.info.cachedPromptTokenCount, preamble)
        assertResumes(model, from: preamble, of: prompt)
    }

    func testThePreambleCacheStartsAnotherConversation() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let (session, model) = try makeSession(reply: "answer", instructions: instructions)
        _ = try await respond(session, to: firstQuestion)
        let copied = await session.preambleCache()
        let tokens = copied?.tokens

        // A cleared fork stands for a new session with the same configuration and model.
        let next = await session.fork(history: [])
        await next.clear()
        try await next.attachCache(try XCTUnwrap(copied))
        model.clearForwards()
        let reply = try await respond(next, to: "reason")

        let prompt = try render([("system", instructions), ("user", "reason")])
        let preamble = zip(try render([("system", instructions), ("user", "")]), prompt)
            .prefix { $0 == $1 }.count
        XCTAssertEqual(tokens, Array(prompt.prefix(preamble)))
        XCTAssertEqual(reply.info.cachedPromptTokenCount, preamble)
        assertResumes(model, from: preamble, of: prompt)
    }

    func testAConversationFromThePreambleCacheResumesItsNextTurnLikeAColdOne() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let reply = "<think>\nreason\n</think>\n\nanswer"
        let (cold, _) = try makeSession(reply: reply, instructions: instructions)
        let (session, model) = try makeSession(reply: reply, instructions: instructions)
        _ = try await respond(session, to: firstQuestion)
        let next = await session.fork(history: [])
        await next.clear()
        let copied = await session.preambleCache()
        try await next.attachCache(try XCTUnwrap(copied))

        let first = try await respond(next, to: "reason")
        _ = try await respond(cold, to: "reason")
        model.clearForwards()
        let second = try await respond(next, to: "word")
        let expected = try await respond(cold, to: "word")

        let firstPrompt = try render([("system", instructions), ("user", "reason")])
        let secondPrompt = try render([
            ("system", instructions), ("user", "reason"), ("assistant", first.text),
            ("user", "word"),
        ])
        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPrompt.count - 1)
        XCTAssertEqual(second.info.cachedPromptTokenCount, expected.info.cachedPromptTokenCount)
        assertResumes(model, from: firstPrompt.count - 1, of: secondPrompt)
    }

    func testAConversationFromThePreambleCacheKeepsThePreambleForAFork() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let (session, model) = try makeSession(reply: "answer", instructions: instructions)
        _ = try await respond(session, to: firstQuestion)
        let copied = await session.preambleCache()
        let tokens = copied?.tokens
        let next = await session.fork(history: [])
        await next.clear()
        try await next.attachCache(try XCTUnwrap(copied))
        _ = try await respond(next, to: "reason")

        let again = await next.preambleCache()
        let fork = await next.fork(history: [])
        model.clearForwards()
        let reply = try await respond(fork, to: "answer")

        let prompt = try render([("system", instructions), ("user", "answer")])
        let preamble = try XCTUnwrap(tokens).count
        XCTAssertEqual(again?.tokens, tokens)
        XCTAssertEqual(reply.info.cachedPromptTokenCount, preamble)
        assertResumes(model, from: preamble, of: prompt)
    }

    func testTakingThePreambleCacheKeepsTheSessionCache() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let (untouched, untouchedModel) = try makeSession(
            reply: "answer", instructions: instructions)
        let (session, model) = try makeSession(reply: "answer", instructions: instructions)
        _ = try await respond(untouched, to: firstQuestion)
        _ = try await respond(session, to: firstQuestion)

        _ = await session.preambleCache()
        untouchedModel.clearForwards()
        model.clearForwards()
        let expected = try await respond(untouched, to: "word")
        let reply = try await respond(session, to: "word")

        XCTAssertGreaterThan(expected.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(reply.info.cachedPromptTokenCount, expected.info.cachedPromptTokenCount)
        XCTAssertEqual(
            model.forwards.first?.stateBefore, untouchedModel.forwards.first?.stateBefore)
    }

    func testACacheThatTrimsToAnyPrefixKeepsItsPreambleWithoutACopy() async throws {
        let instructions = String(repeating: "word ", count: 30)
        let (session, model) = try makeSession(
            reply: "answer", instructions: instructions, slidingWindowPattern: 1,
            recurrentState: false)
        _ = try await respond(session, to: firstQuestion)
        let status = try await session.cacheStatus()
        let copied = await session.preambleCache()

        let next = await session.fork(history: [])
        await next.clear()
        try await next.attachCache(try XCTUnwrap(copied))
        model.clearForwards()
        let reply = try await respond(next, to: "reason")

        let prompt = try render([("system", instructions), ("user", "reason")])
        let preamble = zip(try render([("system", instructions), ("user", "")]), prompt)
            .prefix { $0 == $1 }.count
        XCTAssertEqual(status.checkpoint?.memory, 0)
        XCTAssertEqual(copied?.tokens, Array(prompt.prefix(preamble)))
        XCTAssertEqual(reply.info.cachedPromptTokenCount, preamble)
        assertResumes(model, from: preamble, of: prompt)
    }

    func testThereIsNoPreambleCacheBeforeTheFirstResponse() async throws {
        let (session, _) = try makeSession(
            reply: "answer", instructions: String(repeating: "word ", count: 30))

        let preamble = await session.preambleCache()

        XCTAssertNil(preamble)
    }

    func testAForkWithOtherInstructionsDoesNotResumeAfterThePreamble() async throws {
        let (session, model) = try makeSession(
            reply: "answer", instructions: String(repeating: "word ", count: 30))
        _ = try await respond(session, to: firstQuestion)

        let fork = await session.fork(history: [])
        fork.instructions = String(repeating: "reason", count: 30)
        model.clearForwards()
        let reply = try await respond(fork, to: "reason")

        XCTAssertEqual(reply.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(model.forwards.first?.stateBefore, 0)
    }

    func testReferencePrefillSchedulesReportNoCheckpointMemory() async throws {
        for chunking in [PrefillParameters.Chunking.unchunked, .remainder] {
            let (session, _) = try makeSession(reply: "answer", prefill: .init(chunking: chunking))
            _ = try await respond(session, to: firstQuestion)
            let status = try await session.cacheStatus()
            XCTAssertGreaterThan(status.memoryBytes, 0)
            XCTAssertNil(status.checkpoint)
        }
    }

    func testAppendOnlyTurnsKeepTheCheckpointForALaterRewrite() async throws {
        let (session, model) = try makeSession(reply: "answer")
        let first = try await respond(session, to: firstQuestion)
        let original = try await session.cacheStatus()
        let prefix = try XCTUnwrap(original.checkpoint).tokens
        let replyTokens =
            tokenizer.encode(
                text: "<think>\nreason\n</think>\n\nanswer", addSpecialTokens: false
            ) + [try XCTUnwrap(tokenizer.eosTokenId)]
        session.generateParameters.maxTokens = replyTokens.count + 1
        session.components = GenerationComponents(logitProcessorFactory: {
            ForcedReply(tokens: replyTokens)
        })

        let second = try await respond(session, to: "word")
        let extended = try await session.cacheStatus()
        XCTAssertGreaterThan(second.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(extended.checkpoint, original.checkpoint)

        model.clearForwards()
        let third = try await respond(session, to: "answer")
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", "word"),
            ("assistant", second.text), ("user", "answer"),
        ])
        XCTAssertEqual(third.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
    }

    func testForkResumesAfterALongUserMessageAppendedOnTheSecondTurn() async throws {
        let (session, model) = try makeSession(reply: "answer", chunksPrefill: true)
        let first = try await respond(session, to: firstQuestion)
        let original = try await session.cacheStatus()
        let document = String(repeating: "word ", count: PrefillParameters.defaultStepSize)
        let second = try await respond(session, to: document)
        XCTAssertGreaterThan(second.info.cachedPromptTokenCount, 0)
        let shared = [("user", firstQuestion), ("assistant", first.text), ("user", document)]
        let prefix = try render(shared).count - 1
        _ = try await respond(session, to: firstQuestion)
        let extended = try await session.cacheStatus()
        XCTAssertEqual(extended.checkpoint?.memory, original.checkpoint?.memory)

        let branch = await session.fork(history: [
            .user(firstQuestion), .assistant(first.text), .user(document), .assistant(second.text),
        ])
        model.clearForwards()
        let reply = try await respond(branch, to: "answer")
        let prompt = try render(shared + [("assistant", second.text), ("user", "answer")])
        XCTAssertEqual(reply.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
    }

    func testForkThatSendsTheLongMessageAgainResumesBeforeItsLastToken() async throws {
        let (session, model) = try makeSession(reply: "answer", chunksPrefill: true)
        let first = try await respond(session, to: firstQuestion)
        let document = String(repeating: "word ", count: PrefillParameters.defaultStepSize)
        _ = try await respond(session, to: document)

        let branch = await session.fork(history: [.user(firstQuestion), .assistant(first.text)])
        model.clearForwards()
        let reply = try await respond(branch, to: document)
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", document),
        ])
        XCTAssertEqual(reply.info.cachedPromptTokenCount, prompt.count - 1)
        assertResumes(model, from: prompt.count - 1, of: prompt)
    }

    func testAPromptThatEndsAtACheckpointResumesFromAShorterOne() async throws {
        let thinkingOff: [String: any Sendable] = ["enable_thinking": false]
        let instructions = String(repeating: "word ", count: 30)
        let (session, model) = try makeSession(
            reply: "answer", instructions: instructions, reasoning: .thinkTagsWithEnableThinking,
            additionalContext: thinkingOff)
        _ = try await respond(session, to: firstQuestion)

        // With thinking on, the prompt ends where the turn checkpoint stops.
        let fork = await session.fork(history: [])
        fork.additionalContext = nil
        model.clearForwards()
        let reply = try await respond(fork, to: firstQuestion)
        let prompt = try render([("system", instructions), ("user", firstQuestion)])
        let status = try await session.cacheStatus()
        XCTAssertEqual(status.checkpoint?.tokens, prompt.count)

        let preamble = zip(try render([("system", instructions), ("user", "")]), prompt)
            .prefix { $0 == $1 }.count
        XCTAssertEqual(reply.info.cachedPromptTokenCount, preamble)
        assertResumes(model, from: preamble, of: prompt)
    }

    func testForkKeepsTheLongerPrefixUntilTheAppendsSaveAsMuchWork() async throws {
        let instructions = String(repeating: "word ", count: 300)
        let (session, model) = try makeSession(
            reply: "answer", instructions: instructions, chunksPrefill: true)
        let document = String(repeating: "word ", count: 512)
        let appendix = String(repeating: "word ", count: 300)
        let first = try await respond(session, to: document)
        let original = try await session.cacheStatus()
        let prefix = try XCTUnwrap(original.checkpoint).tokens

        let second = try await respond(session, to: appendix)
        XCTAssertGreaterThanOrEqual(second.info.promptTokenCount, PrefillParameters.defaultStepSize)
        let branch = await session.fork(history: [.user(document), .assistant(first.text)])
        model.clearForwards()
        let reply = try await respond(branch, to: "answer")
        let prompt = try render([
            ("system", instructions), ("user", document), ("assistant", first.text),
            ("user", "answer"),
        ])
        XCTAssertEqual(reply.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)

        let third = try await respond(session, to: appendix)
        let extended = try await session.cacheStatus()
        XCTAssertEqual(extended.checkpoint?.tokens, third.info.totalPromptTokenCount - 1)
        XCTAssertEqual(extended.checkpoint?.memory, original.checkpoint?.memory)
    }

    func testDroppedReasoningResumesBeforeTheLastPromptToken() async throws {
        let (session, model) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        let first = try await respond(session, to: firstQuestion)
        let firstPrompt = try render([("user", firstQuestion)])
        XCTAssertGreaterThan(firstPrompt.count, 16, "the first prompt must wrap the window")

        model.clearForwards()
        let second = try await respond(session, to: "word")
        let secondPrompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", "word"),
        ])

        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPrompt.count - 1)
        XCTAssertEqual(
            second.info.promptTokenCount, secondPrompt.count - (firstPrompt.count - 1))
        assertResumes(model, from: firstPrompt.count - 1, of: secondPrompt)

        model.clearForwards()
        let third = try await respond(session, to: "answer")
        XCTAssertEqual(third.info.cachedPromptTokenCount, secondPrompt.count - 1)
    }

    private func makeImageSession(splitsImages: Bool = true) throws -> (
        ChatSession, RecurrentStateModel
    ) {
        tokenizer = ScriptedTokenizer(
            corpus: [], template: ReasoningDroppingTemplate(), specials: ["<image>"])
        return try makeSession(
            reply: "<think>\nreason\n</think>\n\nanswer", images: true, splitsImages: splitsImages)
    }

    private let image = UserInput.Image.array(MLXArray([Float(0)]).materialized())

    func testDroppedReasoningAfterAnImageResumesWithoutEncodingItAgain() async throws {
        let (session, model) = try makeImageSession()
        let first = try await respond(session, to: firstQuestion, images: [image])
        let firstPrompt = try render([("user", "<image>" + firstQuestion)])
        XCTAssertEqual(model.encodedImages, 1)

        model.clearForwards()
        let second = try await respond(session, to: "word")
        let secondPrompt = try render([
            ("user", "<image>" + firstQuestion), ("assistant", first.text), ("user", "word"),
        ])
        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPrompt.count - 1)
        assertResumes(model, from: firstPrompt.count - 1, of: secondPrompt)
        XCTAssertEqual(model.encodedImages, 1)

        // An image after the checkpoint reaches the model through its split.
        model.clearForwards()
        _ = try await respond(session, to: "word", images: [image])
        let thirdPrompt = try render([
            ("user", "<image>" + firstQuestion), ("assistant", first.text), ("user", "word"),
            ("assistant", second.text), ("user", "<image>word"),
        ])
        assertResumes(model, from: secondPrompt.count - 1, of: thirdPrompt)
        XCTAssertEqual(model.encodedImages, 2)
    }

    func testAnImagePromptTheModelCannotSplitTakesNoCheckpoint() async throws {
        let (session, model) = try makeImageSession(splitsImages: false)
        _ = try await respond(session, to: firstQuestion, images: [image])
        let second = try await respond(session, to: "word")
        XCTAssertEqual(second.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(model.encodedImages, 2)
    }

    func testPromptLookupResumesFromTheCheckpoint() async throws {
        let (session, model) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        session.generateParameters.promptLookup = .init()
        let first = try await respond(session, to: firstQuestion)
        let firstPrompt = try render([("user", firstQuestion)])

        model.clearForwards()
        let second = try await respond(session, to: "word")
        let secondPrompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", "word"),
        ])

        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPrompt.count - 1)
        assertResumes(model, from: firstPrompt.count - 1, of: secondPrompt)
    }

    func testDroppedPrefilledBlockResumesBeforeIt() async throws {
        let thinkingOff: [String: any Sendable] = ["enable_thinking": false]
        let (session, model) = try makeSession(
            reply: "answer", reasoning: .thinkTagsWithEnableThinking,
            additionalContext: thinkingOff)
        let first = try await respond(session, to: firstQuestion)
        let firstPrompt = try render(
            [("user", firstQuestion)], additionalContext: thinkingOff)
        let block = tokenizer.encode(
            text: "<think>\n\n</think>\n\n", addSpecialTokens: false
        ).count

        model.clearForwards()
        let second = try await respond(session, to: "word")
        let secondPrompt = try render(
            [("user", firstQuestion), ("assistant", first.text), ("user", "word")],
            additionalContext: thinkingOff)

        XCTAssertEqual(second.info.cachedPromptTokenCount, firstPrompt.count - block)
        assertResumes(model, from: firstPrompt.count - block, of: secondPrompt)
    }

    func testUnchunkedSessionPrefillsTheWholePromptInOneForward() async throws {
        let (session, model) = try makeSession(
            reply: "<think>\nreason\n</think>\n\nanswer", prefill: .init(chunking: .unchunked))
        _ = try await respond(session, to: firstQuestion)
        let prompt = try render([("user", firstQuestion)])
        XCTAssertEqual(model.forwards.first?.tokens, prompt)
        model.clearForwards()
        let second = try await respond(session, to: "word")
        XCTAssertEqual(second.info.cachedPromptTokenCount, 0)
        XCTAssertEqual(model.forwards.first?.stateBefore, 0)
        XCTAssertEqual(model.forwards.first?.carriedBefore, 0)
    }

    func testForkRestoresIndependentlyAndRejectsADifferentPrefix() async throws {
        let (session, _) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        _ = try await respond(session, to: firstQuestion)
        let fork = await session.fork()
        let prefix = try render([("user", firstQuestion)]).count - 1
        let branch = try await respond(fork, to: "word")
        let original = try await respond(session, to: "answer")
        XCTAssertEqual(branch.info.cachedPromptTokenCount, prefix)
        XCTAssertEqual(original.info.cachedPromptTokenCount, prefix)

        let unrelated = await session.fork(history: [])
        let cold = try await respond(unrelated, to: "different question")
        XCTAssertEqual(cold.info.cachedPromptTokenCount, 0)
    }

    func testToolContinuationKeepsTheCheckpointBeforeTheFirstReply() async throws {
        let (session, model) = try makeSession(reply: "<think>\nreason\n</think>\n\nanswer")
        let first = try await respond(session, to: firstQuestion)
        let tool = try await respond(session, to: "result", role: .tool)
        let prefix = try render([("user", firstQuestion)]).count - 1
        XCTAssertGreaterThan(tool.info.cachedPromptTokenCount, 0)

        model.clearForwards()
        let next = try await respond(session, to: "word")
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("tool", "result"),
            ("assistant", tool.text), ("user", "word"),
        ])
        XCTAssertEqual(next.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
    }

    func testToolStepResumesBeforeTheReplyItsTemplateRewrites() async throws {
        tokenizer = ScriptedTokenizer(corpus: [], template: ReorderingTemplate())
        let (session, model) = try makeSession(reply: "word answer")
        _ = try await respond(session, to: firstQuestion)
        let firstStep = try await respond(session, to: "result", role: .tool)
        XCTAssertEqual(
            firstStep.info.cachedPromptTokenCount, try render([("user", firstQuestion)]).count - 1)

        model.clearForwards()
        let secondStep = try await respond(session, to: "result", role: .tool)
        let prefix =
            try render([
                ("user", firstQuestion), ("assistant", "word answer"), ("tool", "result"),
            ]).count - 1
        let prompt = try render([
            ("user", firstQuestion), ("assistant", "word answer"), ("tool", "result"),
            ("assistant", "word answer"), ("tool", "result"),
        ])
        XCTAssertEqual(secondStep.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
        let status = try await session.cacheStatus()
        XCTAssertEqual(status.checkpoint?.tokens, prompt.count - 1)
    }

    func testTileCompressionIsRealizedBeforeSavingTheFirstCheckpoint() async throws {
        let configuration = KVCacheConfiguration(
            strategy: .varianceNormalized(try .init(tileSize: 32, sinkhornIterations: 2)),
            compatibility: .allowPartial)
        let (session, model) = try makeSession(
            reply: "<think>\nreason\n</think>\n\nanswer", kvCache: configuration, headDim: 32)
        let first = try await respond(session, to: firstQuestion)
        let prefix = try render([("user", firstQuestion)]).count - 1
        let status = try await session.cacheStatus()
        let slidingBytes = 2 * 16 * 32 * MemoryLayout<Float>.size
        let tailBytes = 2 * (prefix % 32) * 32 * MemoryLayout<Float>.size
        XCTAssertEqual(status.checkpoint?.tokens, prefix)
        XCTAssertEqual(
            status.checkpoint?.memory, slidingBytes + tailBytes + MemoryLayout<Int32>.size)
        model.clearForwards()
        let second = try await respond(session, to: "word")
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", "word"),
        ])
        XCTAssertEqual(second.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
    }

    func testRequestedCapacityAddsNoCheckpointStorageWhileItEvictsNothing() async throws {
        let (session, model) = try makeSession(
            reply: "<think>\nreason\n</think>\n\nanswer",
            kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: 256)))
        let first = try await respond(session, to: firstQuestion)
        let prefix = try render([("user", firstQuestion)]).count - 1
        let status = try await session.cacheStatus()
        let checkpointBytes = 2 * 16 * 16 * MemoryLayout<Float>.size + MemoryLayout<Int32>.size
        XCTAssertEqual(status.checkpoint?.tokens, prefix)
        XCTAssertEqual(status.checkpoint?.memory, checkpointBytes)

        model.clearForwards()
        let second = try await respond(session, to: "word")
        let prompt = try render([
            ("user", firstQuestion), ("assistant", first.text), ("user", "word"),
        ])
        XCTAssertEqual(second.info.cachedPromptTokenCount, prefix)
        assertResumes(model, from: prefix, of: prompt)
    }

    func testForkEvictionDoesNotMaterializeTheSourceCheckpoint() async throws {
        let (session, _) = try makeSession(
            reply: "<think>reason</think>\n\nanswer",
            kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: 128)),
            slidingWindowPattern: 1, recurrentState: false)
        _ = try await respond(session, to: firstQuestion)
        let before = try await session.cacheStatus()
        XCTAssertEqual(before.checkpoint?.memory, 0)

        let fork = await session.fork()
        let longQuestion = String(repeating: "word ", count: 120)
        let response = try await respond(fork, to: longQuestion)
        XCTAssertEqual(response.info.cachedPromptTokenCount, before.checkpoint?.tokens)

        let after = try await session.cacheStatus()
        XCTAssertEqual(after.checkpoint, before.checkpoint)
    }

    func testRequestedCapacityResumesFromTheCheckpointAfterTheReplyEvicts() async throws {
        // Every layer is a requested capacity. Each reply evicts from it; at 64 the first
        // prompt is longer than the capacity too.
        let reply = "<think>" + String(repeating: "reason", count: 40) + "</think>\n\nanswer"
        for capacity in [128, 64] {
            let (session, model) = try makeSession(
                reply: reply,
                kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: capacity)),
                slidingWindowPattern: 1, recurrentState: false)
            var history = [(role: "user", content: firstQuestion)]
            var answer = try await respond(session, to: firstQuestion)
            for turn in 1 ... 2 {
                let prefix = try render(history).count - 1
                let status = try await session.cacheStatus()
                XCTAssertEqual(status.checkpoint?.tokens, prefix, "\(capacity) turn \(turn)")
                // The reply evicted, so both layers copied the keys and values they retain.
                let rows = min(prefix, capacity)
                XCTAssertEqual(
                    status.checkpoint?.memory, 2 * 2 * rows * 16 * MemoryLayout<Float>.size,
                    "\(capacity) turn \(turn)")

                history += [("assistant", answer.text), ("user", "word")]
                model.clearForwards()
                answer = try await respond(session, to: "word")
                XCTAssertEqual(
                    answer.info.cachedPromptTokenCount, prefix, "\(capacity) turn \(turn)")
                assertResumes(model, from: prefix, of: try render(history))
            }
        }
    }
}
