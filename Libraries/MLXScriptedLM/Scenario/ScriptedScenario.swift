// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

/// Renders chat input with a tokenizer's chat template.
public struct ScriptedInputProcessor: UserInputProcessor {
    public let tokenizer: any Tokenizer
    public let messageGenerator: any MessageGenerator

    public init(
        tokenizer: any Tokenizer, messageGenerator: any MessageGenerator = DefaultMessageGenerator()
    ) {
        self.tokenizer = tokenizer
        self.messageGenerator = messageGenerator
    }

    public func prepare(input: UserInput) throws -> LMInput {
        let messages = messageGenerator.generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        return LMInput(tokens: MLXArray(tokens))
    }
}

/// A transcript, a tokenizer built from it, and a model that follows it.
///
/// ```swift
/// // @_spi(Testing) import MLXLLM
/// let scenario = try ScriptedScenario(
///     transcript: Transcript([.user("hello"), .assistant("hi there")])
/// ) { vocabularySize in
///     Gemma3TextModel(.smallConfiguration(vocabularySize: vocabularySize))
/// }
/// let session = ChatSession(scenario.context)
/// let reply = try await session.respond(to: "hello")  // "hi there"
/// ```
///
/// A transcript with tool calls needs a template with a tool call format. The scenario
/// supplies the tool specs and a dispatcher that answers from the transcript:
///
/// ```swift
/// let scenario = try ScriptedScenario(
///     transcript: Transcript([
///         .user("What time is it?"),
///         .assistant(toolCalls: [Transcript.call("time", ["when": "now"])]),
///         .tool("11:35am 11/1/2026"),
///         .assistant("It is 11:35am."),
///     ]),
///     template: MinimalChatTemplate(toolCallFormat: .xmlFunction)
/// ) { Gemma3TextModel(.smallConfiguration(vocabularySize: $0)) }
/// let session = scenario.chatSession()
/// let reply = try await session.respond(to: "What time is it?")  // "It is 11:35am."
/// #expect(scenario.toolDispatcher.isComplete)
/// ```
public struct ScriptedScenario {
    public let transcript: Transcript
    public let tokenizer: ScriptedTokenizer
    public let model: ScriptedLogitsModel
    public let context: ModelContext
    /// The tool specs to pass to `ChatSession`, or `nil` when there are none.
    public let tools: [ToolSpec]?
    /// Answers tool calls from the transcript and records them.
    public let toolDispatcher: ScriptedToolDispatcher

    /// - Parameters:
    ///   - transcript: the conversation to script.
    ///   - template: the chat template; the generation prompt marks each assistant turn.
    ///     Its tool call format renders the transcript's tool calls.
    ///   - margin: how strongly the model favors the scripted token.
    ///   - configuration: the context's model configuration. Its `eosTokenIds` and
    ///     `extraEOSTokens` are blocked after a script, like the tokenizer's EOS. A `nil`
    ///     `toolCallFormat` is set from the template.
    ///   - tools: tool specs, by default ``Transcript/inferredTools`` when the transcript
    ///     calls tools.
    ///   - specials: extra atomic special tokens, such as `<think>` and `</think>`. Like the
    ///     tool call tags, they are blocked after a script.
    ///   - messageGenerator: the input processor's message generator. The scripts use it too,
    ///     so they match the history `ChatSession` renders.
    ///   - innerModel: makes the wrapped model, given the vocabulary size it must support.
    ///     Usually a small model with random weights.
    public init(
        transcript: Transcript,
        template: any ScriptedChatTemplate = MinimalChatTemplate(),
        margin: ScriptedLogitsModel.Margin = .dominant,
        configuration: ModelConfiguration = ModelConfiguration(id: "scripted"),
        tools: [ToolSpec]? = nil,
        specials: [String] = [],
        messageGenerator: any MessageGenerator = DefaultMessageGenerator(),
        innerModel: (_ vocabularySize: Int) throws -> any LanguageModel
    ) throws {
        if !transcript.toolCalls.isEmpty, template.toolCallFormat == nil {
            throw TranscriptError.noToolCallFormat
        }
        let tools = try tools ?? (transcript.toolCalls.isEmpty ? nil : transcript.inferredTools)
        var configuration = configuration
        if configuration.toolCallFormat == nil {
            configuration.toolCallFormat = template.toolCallFormat
        }

        let tokenizer = ScriptedTokenizer(
            transcript: transcript, template: template, tools: tools, specials: specials)
        let tags = [template.toolCallFormat, configuration.toolCallFormat]
            .compactMap { $0.flatMap(ScriptedToolCallRenderer.init(format:)) }
            .flatMap(\.specialTokens)
        let model = ScriptedLogitsModel(
            wrapping: try innerModel(tokenizer.vocabulary.size),
            scripts: try TurnScripts(
                transcript: transcript, tokenizer: tokenizer, messageGenerator: messageGenerator,
                stopTokens: configuration.eosTokenIds.union(
                    configuration.extraEOSTokens.compactMap(tokenizer.convertTokenToId)),
                blockedTokens: Set((tags + specials).compactMap(tokenizer.vocabulary.specialID))),
            margin: margin)

        self.transcript = transcript
        self.tokenizer = tokenizer
        self.model = model
        self.tools = tools
        self.toolDispatcher = try ScriptedToolDispatcher(transcript: transcript)
        self.context = ModelContext(
            configuration: configuration, model: model,
            processor: ScriptedInputProcessor(
                tokenizer: tokenizer, messageGenerator: messageGenerator),
            tokenizer: tokenizer)
    }

    /// `ChatSession`'s `toolDispatch`: answers from the transcript.
    public var toolDispatch: @Sendable (ToolCall) async throws -> String {
        toolDispatcher.toolDispatch
    }

    /// A `ChatSession` over ``context`` with the scenario's tools and dispatcher.
    public func chatSession(
        instructions: String? = nil, generateParameters: GenerateParameters = .init()
    ) -> ChatSession {
        ChatSession(
            context, instructions: instructions, generateParameters: generateParameters,
            tools: tools, toolDispatch: toolDispatch)
    }
}
