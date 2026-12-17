// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

/// Renders chat input with a tokenizer's chat template, and passes audio through.
///
/// Images and videos are dropped: a real processor is needed to turn them into model input.
/// Audio is decoded with `input.processing.audio` and passed as `LMInput.audio` samples,
/// several clips joined end to end, so a test can see what reaches the model.
public struct ScriptedInputProcessor: UserInputProcessor {
    public let tokenizer: any Tokenizer
    public let messageGenerator: any MessageGenerator

    public init(
        tokenizer: any Tokenizer, messageGenerator: any MessageGenerator = DefaultMessageGenerator()
    ) {
        self.tokenizer = tokenizer
        self.messageGenerator = messageGenerator
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = messageGenerator.generate(from: input)
        let tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        guard !input.audios.isEmpty else {
            return LMInput(tokens: MLXArray(tokens))
        }
        var clips: [MLXArray] = []
        for audio in input.audios {
            clips.append(try await audio.asMLXArray(processing: input.processing.audio))
        }
        return LMInput(
            text: .init(tokens: MLXArray(tokens)),
            audio: LMInput.ProcessedAudio(samples: concatenated(clips)))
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
public struct ScriptedScenario<Model: LanguageModel> {
    public let transcript: Transcript
    public let tokenizer: ScriptedTokenizer
    public let model: ScriptedLogitsModel<Model>
    public let context: ModelContext
    /// The tool specs to pass to `ChatSession`, or `nil` when there are none.
    public let tools: [ToolSpec]?
    /// Answers tool calls from the transcript and records them.
    public let toolDispatcher: ScriptedToolDispatcher
    /// The media processing ``chatSession(instructions:generateParameters:)`` passes. Prompt
    /// endings were computed with it, so a session must use the same.
    public let processing: UserInput.Processing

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
    ///     template's special tokens, they are blocked after a script.
    ///   - messageGenerator: the input processor's message generator. The scripts use it too,
    ///     so they match the history `ChatSession` renders.
    ///   - processing: the media processing for ``chatSession(instructions:generateParameters:)``,
    ///     such as the audio sample rate.
    ///   - innerModel: makes the wrapped model, given the vocabulary size it must support.
    ///     Usually a small model with random weights. Return its concrete type: the scripted
    ///     model has the same optional capabilities, such as `PreparedInputSplitting`.
    public init(
        transcript: Transcript,
        template: any ScriptedChatTemplate = MinimalChatTemplate(),
        margin: ScriptedMargin = .dominant,
        configuration: ModelConfiguration = ModelConfiguration(id: "scripted"),
        tools: [ToolSpec]? = nil,
        specials: [String] = [],
        messageGenerator: any MessageGenerator = DefaultMessageGenerator(),
        processing: UserInput.Processing = UserInput.Processing(),
        innerModel: (_ vocabularySize: Int) throws -> Model
    ) throws {
        let setup = try Setup(
            transcript: transcript, template: template, configuration: configuration,
            tools: tools, specials: specials)
        let scripts = try TurnScripts(
            transcript: transcript, tokenizer: setup.tokenizer,
            messageGenerator: messageGenerator, stopTokens: setup.stopTokens,
            blockedTokens: setup.blockedTokens)
        try self.init(
            transcript: transcript, setup: setup,
            model: ScriptedLogitsModel(
                wrapping: try innerModel(setup.tokenizer.vocabulary.size), scripts: scripts,
                margin: margin),
            processor: ScriptedInputProcessor(
                tokenizer: setup.tokenizer, messageGenerator: messageGenerator),
            processing: processing)
    }

    /// A scenario with a real input processor, such as a VLM's.
    ///
    /// The processor renders prompts with the scripted tokenizer and template, so the
    /// template must write the media placeholders it expects (see ``MediaPlaceholders``).
    /// Prompt endings come from running the processor on each ending message, with
    /// `processing`.
    ///
    /// See ``init(transcript:template:margin:configuration:tools:specials:messageGenerator:processing:innerModel:)``
    /// for the other parameters.
    ///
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
    ///     template's special tokens, they are blocked after a script.
    ///   - processing: the media processing for ``chatSession(instructions:generateParameters:)``
    ///     and prompt endings. `ChatSession` resizes images to 512x512 unless told otherwise,
    ///     which changes how many tokens an image takes.
    ///   - messageGenerator: the generator `processor` uses, for the scripts.
    ///   - processor: makes the input processor, given the tokenizer.
    ///   - innerModel: makes the wrapped model, given the tokenizer, for example to read the
    ///     media token ids. Its vocabulary must hold `tokenizer.vocabulary.size` tokens.
    public init(
        transcript: Transcript,
        template: any ScriptedChatTemplate,
        margin: ScriptedMargin = .dominant,
        configuration: ModelConfiguration = ModelConfiguration(id: "scripted"),
        tools: [ToolSpec]? = nil,
        specials: [String] = [],
        processing: UserInput.Processing = UserInput.Processing(),
        messageGenerator: any MessageGenerator,
        processor: (_ tokenizer: ScriptedTokenizer) throws -> any UserInputProcessor,
        innerModel: (_ tokenizer: ScriptedTokenizer) throws -> Model
    ) async throws {
        let setup = try Setup(
            transcript: transcript, template: template, configuration: configuration,
            tools: tools, specials: specials)
        let inputProcessor = try processor(setup.tokenizer)
        let scripts = try await TurnScripts(
            transcript: transcript, tokenizer: setup.tokenizer, processor: inputProcessor,
            messageGenerator: messageGenerator, processing: processing,
            stopTokens: setup.stopTokens, blockedTokens: setup.blockedTokens)
        try self.init(
            transcript: transcript, setup: setup,
            model: ScriptedLogitsModel(
                wrapping: try innerModel(setup.tokenizer), scripts: scripts, margin: margin),
            processor: inputProcessor, processing: processing)
    }

    private init(
        transcript: Transcript, setup: Setup, model: ScriptedLogitsModel<Model>,
        processor: any UserInputProcessor, processing: UserInput.Processing
    ) throws {
        self.transcript = transcript
        self.tokenizer = setup.tokenizer
        self.model = model
        self.tools = setup.tools
        self.toolDispatcher = try ScriptedToolDispatcher(transcript: transcript)
        self.processing = processing
        self.context = ModelContext(
            configuration: setup.configuration, model: model, processor: processor,
            tokenizer: setup.tokenizer)
    }

    /// The tokenizer and settings both initializers share.
    private struct Setup {
        let tokenizer: ScriptedTokenizer
        let configuration: ModelConfiguration
        let tools: [ToolSpec]?
        let stopTokens: Set<Int>
        let blockedTokens: Set<Int>

        init(
            transcript: Transcript, template: any ScriptedChatTemplate,
            configuration: ModelConfiguration, tools: [ToolSpec]?, specials: [String]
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

            self.tokenizer = tokenizer
            self.configuration = configuration
            self.tools = tools
            self.stopTokens = configuration.eosTokenIds.union(
                configuration.extraEOSTokens.compactMap(tokenizer.convertTokenToId))
            // The template's specials include role markers and media placeholders: a stray
            // `<|image_pad|>` would come back in the next prompt as an image token.
            self.blockedTokens = Set(
                (template.specialTokens + tags + specials).compactMap(
                    tokenizer.vocabulary.specialID))
        }
    }

    /// `ChatSession`'s `toolDispatch`: answers from the transcript.
    public var toolDispatch: @Sendable (ToolCall) async throws -> String {
        toolDispatcher.toolDispatch
    }

    /// A `ChatSession` over ``context`` with the scenario's tools, dispatcher, and
    /// ``processing``.
    public func chatSession(
        instructions: String? = nil, generateParameters: GenerateParameters = .init()
    ) -> ChatSession {
        ChatSession(
            context, instructions: instructions, generateParameters: generateParameters,
            processing: processing, tools: tools, toolDispatch: toolDispatch)
    }
}

extension ChatSession {
    /// Responds to a transcript user turn, with its media.
    nonisolated(nonsending) public func respond(toUserTurn user: Transcript.User) async throws
        -> String
    {
        let message = try user.chatMessage()
        return try await respond(
            to: message.content, images: message.images, videos: message.videos,
            audios: message.audios)
    }
}
