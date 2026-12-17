// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import MLXScriptedLM
import Testing

@testable import MLXLMCommon

/// A Mamba2 cache counts no positions, so these check its SSM state against a cold prefill.
@Suite("Cancelled prefill on a recurrent cache")
struct CancelledPrefillTests {

    @Test("A cancelled tool-result prefill keeps the pieces it finished, once")
    func cancelledToolResultPrefill() async throws {
        let model = SSMStateRecordingModel(try mamba2())
        let prompt = try await answerAfterRomePrefill(model, cancelsAfterFirstPiece: true)
        try expectWarmMatchesCold(model, prompt: prompt)
    }

    @Test("A completed tool-result prefill matches a cold prefill")
    func completedToolResultPrefill() async throws {
        let model = SSMStateRecordingModel(try mamba2())
        let prompt = try await answerAfterRomePrefill(model, cancelsAfterFirstPiece: false)
        try expectWarmMatchesCold(model, prompt: prompt)
    }

    @Test("A response after two cancelled in their prefill reads the whole prompt once")
    func responseAfterTwoCancelledResponses() async throws {
        let model = SSMStateRecordingModel(try mamba2())
        let tokenizer = ScriptedTokenizer()
        let session = makeSession(model, tokenizer: tokenizer)
        for try await _ in session.streamDetails(to: "Weather in Rome?", images: [], videos: []) {}

        // The first invalidates the cache, so the second rebuilds it and stops at position zero.
        model.cancelsPrefill = true
        for question in ["And in Paris?", "And in Berlin?"] {
            await #expect(throws: CancellationError.self) {
                for try await _ in session.streamDetails(to: question, images: [], videos: []) {}
            }
        }
        model.cancelsPrefill = false

        model.calls = []
        for try await _ in session.streamDetails(to: "And in Lisbon?", images: [], videos: []) {}
        try expectWarmMatchesCold(model, prompt: try #require(tokenizer.renders.last))
    }

    @Test("A raw recurrent cache stopped in its prefill returns to where it was")
    func rawRecurrentCacheAfterCancelledResponse() async throws {
        func lastTurnStates(cancelling: Bool) async throws -> [MLXArray] {
            let model = SSMStateRecordingModel(try mamba2())
            let session = makeSession(
                model, tokenizer: ScriptedTokenizer(),
                rawCache: model.base.newCache(parameters: nil))
            for try await _ in session.streamDetails(to: "Weather?", images: [], videos: []) {}
            if cancelling {
                model.cancelsPrefill = true
                await #expect(throws: CancellationError.self) {
                    for try await _ in session.streamDetails(
                        to: "And in Paris and Berlin?", images: [], videos: [])
                    {}
                }
                model.cancelsPrefill = false
            }
            model.calls = []
            for try await _ in session.streamDetails(to: "And Rome?", images: [], videos: []) {}
            return try #require(model.calls.first).ssmStates
        }

        let cancelled = try await lastTurnStates(cancelling: true)
        let reference = try await lastTurnStates(cancelling: false)
        #expect(cancelled.count == reference.count)
        for (cancelled, reference) in zip(cancelled, reference) {
            // A thread that first ran silu on the CPU keeps running it there, a few ULPs off.
            #expect(allClose(cancelled, reference, rtol: 1e-5, atol: 1e-5).item(Bool.self))
        }
    }
}

/// An attention-only cache restores for free, so a cancelled response leaves no trace: the next
/// response matches one from a session that never saw it, and speculative decoding carries on.
@Suite("Cancelled prefill on an attention cache")
struct CancelledAttentionPrefillTests {

    @Test(
        "A transcript session reuses its cache after a cancelled response",
        arguments: [false, true])
    func transcriptSession(speculative: Bool) async throws {
        try await expectNoTrace(raw: false, speculative: speculative, cancelling: .main)
    }

    @Test(
        "A raw session returns to where it was, cancelled in either prefill",
        arguments: [CancelledPrefill.main, .draft])
    func rawSession(cancelling: CancelledPrefill) async throws {
        try await expectNoTrace(raw: true, speculative: true, cancelling: cancelling)
    }

    @Test("A raw session without a draft returns to where it was")
    func rawSessionWithoutDraft() async throws {
        try await expectNoTrace(raw: true, speculative: false, cancelling: .main)
    }

    /// Runs two responses, with a cancelled one between them or not, and compares the last.
    private func expectNoTrace(
        raw: Bool, speculative: Bool, cancelling: CancelledPrefill
    ) async throws {
        func lastResponse(cancelled: Bool) async throws -> (
            text: String, info: GenerateCompletionInfo, main: Int?, draft: Int?
        ) {
            let main = CancellingModel(llama(seed: 1))
            let draft = CancellingModel(llama(seed: 2))
            let session = try llamaSession(main: main, draft: speculative ? draft : nil, raw: raw)
            _ = try await respond(session, "Tell me about Rome")
            if cancelled {
                let before = await session.cacheProgress()
                let model = cancelling == .main ? main : draft
                model.cancelsPrefill = true
                await #expect(throws: CancellationError.self) {
                    _ = try await respond(session, "And about Paris, Berlin and Madrid?")
                }
                model.cancelsPrefill = false
                let after = await session.cacheProgress()
                #expect(after?.main == before?.main)
                #expect(after?.draft == before?.draft)
            }
            let (text, info) = try await respond(session, "And Lisbon?")
            let progress = await session.cacheProgress()
            return (text, info, progress?.main, progress?.draft)
        }

        let cancelled = try await lastResponse(cancelled: true)
        let reference = try await lastResponse(cancelled: false)
        #expect(cancelled.text == reference.text)
        #expect(cancelled.info.cachedPromptTokenCount == reference.info.cachedPromptTokenCount)
        #expect(cancelled.info.promptTokenCount == reference.info.promptTokenCount)
        #expect(cancelled.main == reference.main)
        #expect(cancelled.draft == reference.draft)
        if !raw {
            #expect(cancelled.info.cachedPromptTokenCount > 0)
        }
        if speculative {
            #expect(cancelled.info.speculativeDecodingFallbackReason == nil)
        }
    }
}

// MARK: - Helpers

/// Which model's prefill a test cancels.
enum CancelledPrefill: Sendable {
    case main, draft
}

/// A tiny Llama. Its cache holds only attention layers, so a checkpoint of it copies nothing.
private func llama(seed: UInt64) -> LlamaModel {
    let configuration = LlamaConfiguration(
        hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 8,
        rmsNormEps: 1e-5, vocabularySize: 100, kvHeads: 4)
    let model = withRandomState(MLXRandom.RandomState(seed: seed)) { LlamaModel(configuration) }
    eval(model)
    return model
}

/// Prefills two positions at a time. While `cancelsPrefill` is set, it cancels its task once
/// the first chunk is in the cache, as the main model or as a draft.
private final class CancellingModel: Module, LanguageModel {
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

/// A greedy session over `main`, speculating with `draft` when there is one. A `raw` session
/// starts from an empty cache with no transcript.
private func llamaSession(
    main: CancellingModel, draft: CancellingModel?, raw: Bool
) throws -> ChatSession {
    let tokenizer = PseudoWordTokenizer(vocabularySize: 100)
    let processor = TestInputProcessor(
        tokenizer: tokenizer, configuration: ModelConfiguration(id: "test"),
        messageGenerator: DefaultMessageGenerator())
    func context(_ model: CancellingModel) -> ModelContext {
        ModelContext(
            configuration: processor.configuration, model: model, processor: processor,
            tokenizer: tokenizer)
    }
    let parameters = GenerateParameters(maxTokens: 6, temperature: 0)
    let speculativeDecoding = draft.map {
        SpeculativeDecodingConfig(draftModel: ModelContainer(context: context($0)))
    }
    if raw {
        return ChatSession(
            context(main), cache: try main.newCache(parameters: parameters),
            speculativeDecoding: speculativeDecoding, generateParameters: parameters)
    }
    return ChatSession(
        context(main), speculativeDecoding: speculativeDecoding, generateParameters: parameters)
}

private func respond(
    _ session: ChatSession, _ prompt: String
) async throws -> (text: String, info: GenerateCompletionInfo) {
    var text = ""
    var info: GenerateCompletionInfo?
    for try await generation in session.streamDetails(to: prompt, images: [], videos: []) {
        switch generation {
        case .chunk(let chunk): text += chunk
        case .info(let completion): info = completion
        default: break
        }
    }
    return (text, try #require(info))
}

/// A tiny Mamba2 whose SSM state barely decays, so every earlier token stays in it.
private func mamba2() throws -> Mamba2Model {
    let json = """
        {
            "model_type": "mamba2", "num_heads": 4, "head_dim": 4, "vocab_size": 100,
            "hidden_size": 16, "state_size": 32, "num_hidden_layers": 2,
            "layer_norm_epsilon": 1e-5, "conv_kernel": 4, "n_groups": 1, "use_bias": false,
            "use_conv_bias": true, "tie_word_embeddings": false, "time_step_limit": [0.0, 100.0]
        }
        """
    let config = try JSONDecoder().decode(Mamba2Configuration.self, from: Data(json.utf8))
    let model = withRandomState(MLXRandom.RandomState(seed: 0)) { Mamba2Model(config) }
    let slowDecay = model.parameters().flattened().filter { $0.0.hasSuffix("A_log") }
        .map { ($0.0, MLXArray.full($0.1.shape, values: MLXArray(Float(-10)))) }
    model.update(parameters: ModuleParameters.unflattened(slowDecay))
    eval(model)
    return model
}

/// Prefills two positions at a time and records the SSM state each of its own forwards starts
/// from. While `cancelsPrefill` is set, it cancels its task after each chunk and each forward.
private final class SSMStateRecordingModel: Module, LanguageModel {
    let base: Mamba2Model
    var cancelsPrefill = false
    var calls: [(tokens: [Int], ssmStates: [MLXArray])] = []

    init(_ base: Mamba2Model) {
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
        if cancelsPrefill { withUnsafeCurrentTask { $0?.cancel() } }
        let states = (cache ?? []).compactMap { ($0 as? MambaCache)?[1] }
        eval(states)
        calls.append((input.tokens.asArray(Int.self), states))
        return base(input, cache: cache, state: state)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        base.newCache(parameters: parameters)
    }
}

/// Renders each message as role, content and a terminator; decodes a scripted reply that
/// calls the tool twice until the conversation holds a tool result.
private final class ScriptedTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let lock = NSLock()
    private var answersTools = false
    private var rendered: [[Int]] = []
    private let calls =
        #"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#
        + #"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#

    var renders: [[Int]] { lock.withLock { rendered } }
    var bosToken: String? = nil
    var eosToken: String? = nil
    var unknownToken: String? = nil

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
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
        let script = lock.withLock { answersTools } ? "Both are sunny." : calls
        return String(script.prefix(min(tokenIds.count * 4, script.count)))
    }

    func convertTokenToId(_ token: String) -> Int? { 1 }
    func convertIdToToken(_ id: Int) -> String? { "x" }
}

private func makeSession(
    _ model: SSMStateRecordingModel, tokenizer: ScriptedTokenizer, rawCache: [KVCache]? = nil
) -> ChatSession {
    let processor = TestInputProcessor(
        tokenizer: tokenizer,
        configuration: ModelConfiguration(id: "test", toolCallFormat: .json),
        messageGenerator: DefaultMessageGenerator())
    let weatherTool: ToolSpec = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": [
                "type": "object",
                "properties": ["city": ["type": "string"] as [String: any Sendable]]
                    as [String: any Sendable],
                "required": ["city"],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]
    // Tool-result prefills stop between pieces of this size.
    var parameters = GenerateParameters(maxTokens: 48, temperature: 0)
    parameters.prefill.stepSize = 2
    let context = ModelContext(
        configuration: processor.configuration, model: model, processor: processor,
        tokenizer: tokenizer)
    if let rawCache {
        return ChatSession(
            context, cache: rawCache, generateParameters: parameters, tools: [weatherTool])
    }
    return ChatSession(context, generateParameters: parameters, tools: [weatherTool])
}

/// Asks for two tool calls, prefills Rome's result early, then answers both.
///
/// - Returns: the final prompt.
private func answerAfterRomePrefill(
    _ model: SSMStateRecordingModel, cancelsAfterFirstPiece: Bool
) async throws -> [Int] {
    let tokenizer = ScriptedTokenizer()
    // The test awaits each use before the next.
    nonisolated(unsafe) let session = makeSession(model, tokenizer: tokenizer)

    var calls: [ToolCall] = []
    for try await generation in session.streamDetails(
        to: "Weather in Rome and Paris?", images: [], videos: [])
    {
        if case .toolCall(let call) = generation { calls.append(call) }
    }
    let romeCall = try #require(calls.first)
    let parisCall = try #require(calls.last)
    let rome = Chat.Message.tool("Rome is sunny", id: romeCall.id, name: "get_weather")

    model.cancelsPrefill = cancelsAfterFirstPiece
    let prefill = Task { try await session.prefill(toolResults: [rome]) }
    if cancelsAfterFirstPiece {
        await #expect(throws: CancellationError.self) { try await prefill.value }
    } else {
        #expect(try await prefill.value > 0)
    }
    model.cancelsPrefill = false

    model.calls = []
    for try await _ in session.streamDetails(to: [
        rome, .tool("Paris is sunny", id: parisCall.id, name: "get_weather"),
    ]) {}
    return try #require(tokenizer.renders.last)
}

/// Compares the SSM state the forward that ends the prompt starts from with a cold prefill.
///
/// The response's forwards feed the prompt from its cached prefix on, so the forward that ends
/// the prompt is the first whose tokens, with those before it, are a suffix of the prompt.
private func expectWarmMatchesCold(_ model: SSMStateRecordingModel, prompt: [Int]) throws {
    var fed: [Int] = []
    let last = try #require(
        model.calls.first { call in
            fed += call.tokens
            return prompt.suffix(fed.count).elementsEqual(fed)
        })
    let cache = model.base.newCache(parameters: nil)
    eval(model.base(MLXArray(Array(prompt.dropLast(last.tokens.count)))[.newAxis], cache: cache))
    let cold = cache.compactMap { ($0 as? MambaCache)?[1] }

    let error = zip(last.ssmStates, cold).map { warm, cold in
        abs(warm - cold).max().item(Float.self) / abs(cold).max().item(Float.self)
    }.max()
    #expect(try #require(error) < 1e-3)
}
