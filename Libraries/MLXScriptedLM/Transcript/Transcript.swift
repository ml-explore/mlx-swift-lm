// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// A conversation to script: what the user says, what the model replies, and what tools
/// return.
///
/// Write it as an array in code, or load it from JSON:
///
/// ```json
/// {
///   "turns": [
///     { "system": "Be brief." },
///     { "user": "hello" },
///     { "assistant": "hi there" },
///     { "user": "What time is it?" },
///     { "assistant": { "tool_calls": [ { "name": "time", "arguments": { "when": "now" } } ] } },
///     { "tool": "11:35am 11/1/2026" },
///     { "assistant": "It is 11:35am." },
///     { "user": "count" },
///     { "assistant": { "text": "one two three", "terminator": "none" } }
///   ]
/// }
/// ```
///
/// Tool calls are structured. The template's ``ScriptedChatTemplate/toolCallFormat``
/// decides their wire text, so one transcript runs against every format. Each `tool` turn
/// is the result for the next unanswered call, in order.
///
/// To test recovery from output real models produce, an assistant turn can write its
/// calls in another ``Assistant/dialect`` and apply ``Edit``s to its text, such as an
/// unclosed `<think>` before the call or a missing close tag. Its `toolCalls` stay the
/// calls the test expects.
public struct Transcript: Sendable, Equatable, Codable {

    public enum Turn: Sendable, Equatable {
        case system(String)
        case user(User)
        case assistant(Assistant)
        case tool(ToolResult)

        /// A user turn with images, and optionally videos and audio.
        public static func user(
            _ text: String, images: [ScriptedImage], videos: [ScriptedVideo] = [],
            audios: [ScriptedAudio] = []
        ) -> Turn {
            .user(User(text, images: images, videos: videos, audios: audios))
        }

        /// A user turn with videos, and optionally audio.
        public static func user(
            _ text: String, videos: [ScriptedVideo], audios: [ScriptedAudio] = []
        ) -> Turn {
            .user(User(text, videos: videos, audios: audios))
        }

        /// A user turn with audio.
        public static func user(_ text: String, audios: [ScriptedAudio]) -> Turn {
            .user(User(text, audios: audios))
        }

        /// An assistant turn that calls tools, with optional text before the calls.
        public static func assistant(
            _ text: String = "", toolCalls: [ToolCall], dialect: ToolCallFormat? = nil,
            edits: [Edit] = [], terminator: Terminator = .endOfSequence
        ) -> Turn {
            .assistant(
                Assistant(
                    text, toolCalls: toolCalls, dialect: dialect, edits: edits,
                    terminator: terminator))
        }

        /// The result of the next unanswered tool call.
        public static func tool(_ content: String, name: String? = nil) -> Turn {
            .tool(ToolResult(content, name: name))
        }
    }

    /// What ends an assistant turn's script.
    public enum Terminator: String, Sendable, Equatable, Codable {
        /// The tokenizer's EOS token, so generation stops on its own.
        case endOfSequence = "eos"
        /// Nothing: generation runs until `maxTokens`, emitting unscripted tokens after the
        /// script. Those are never a stop token or the turn marker, so the turn cannot end
        /// early. Stop strings can still match the decoded text.
        case none
    }

    /// What the user says, with synthetic media.
    ///
    /// Media is described, not stored: each spec makes the same `UserInput` media every
    /// time, so the scenario and the test send identical input.
    public struct User: Sendable, Equatable, ExpressibleByStringLiteral {
        public var text: String
        public var images: [ScriptedImage]
        public var videos: [ScriptedVideo]
        public var audios: [ScriptedAudio]

        public init(
            _ text: String, images: [ScriptedImage] = [], videos: [ScriptedVideo] = [],
            audios: [ScriptedAudio] = []
        ) {
            self.text = text
            self.images = images
            self.videos = videos
            self.audios = audios
        }

        public init(stringLiteral value: String) {
            self.init(value)
        }

        public var hasMedia: Bool { !images.isEmpty || !videos.isEmpty || !audios.isEmpty }

        /// The user message, with the media made.
        public func chatMessage() throws -> Chat.Message {
            .user(
                text, images: try images.map { try $0.userInputImage() },
                videos: try videos.map { try $0.userInputVideo() },
                audios: try audios.map { try $0.userInputAudio() })
        }
    }

    public struct Assistant: Sendable, Equatable, ExpressibleByStringLiteral {
        public var text: String
        /// Rendered after `text` in the template's tool call format. These are also the
        /// calls the test expects: they pair with `tool` turns and build the tool specs,
        /// even when ``dialect`` or ``edits`` change what the model writes.
        public var toolCalls: [ToolCall]
        /// Writes the calls in this format instead of the template's, as a model that
        /// drifts to another dialect does. `nil` uses the template. In JSON it is the
        /// format's raw value, such as `"gemma4"`, `"xml_function"`, or `"qwen3_5"`.
        public var dialect: ToolCallFormat?
        /// Changes to the turn's text before it is tokenized, applied in order.
        public var edits: [Edit]
        public var terminator: Terminator

        public init(
            _ text: String = "", toolCalls: [ToolCall] = [], dialect: ToolCallFormat? = nil,
            edits: [Edit] = [], terminator: Terminator = .endOfSequence
        ) {
            self.text = text
            self.toolCalls = toolCalls
            self.dialect = dialect
            self.edits = edits
            self.terminator = terminator
        }

        /// Whether the model writes something other than the template's rendering.
        public var isAltered: Bool { dialect != nil || !edits.isEmpty }

        public init(stringLiteral value: String) {
            self.init(value)
        }
    }

    /// A change to an assistant turn's text, for writing output the way real models get it
    /// wrong. The text is the turn without its EOS: `text` followed by the rendered calls.
    public enum Edit: Sendable, Equatable {
        /// Adds text at the start, such as `<think>\n` that is never closed.
        case prefix(String)
        /// Adds text at the end, before EOS.
        case suffix(String)
        /// Replaces every occurrence.
        case replace(String, with: String)
        /// Removes every occurrence, such as a close tag.
        case remove(String)
        /// Keeps the text through the first occurrence and drops the rest.
        case truncateAfter(String)
        /// Keeps the text before the first occurrence and drops the rest.
        case truncateBefore(String)
        /// Drops the last characters.
        case dropLast(Int)
        /// Replaces the whole text.
        case rewrite(String)

        public func apply(to text: String) -> String {
            switch self {
            case .prefix(let prefix): prefix + text
            case .suffix(let suffix): text + suffix
            case .replace(let target, let replacement):
                text.replacingOccurrences(of: target, with: replacement)
            case .remove(let target): text.replacingOccurrences(of: target, with: "")
            case .truncateAfter(let marker):
                text.range(of: marker).map { String(text[..<$0.upperBound]) } ?? text
            case .truncateBefore(let marker):
                text.range(of: marker).map { String(text[..<$0.lowerBound]) } ?? text
            case .dropLast(let count): String(text.dropLast(count))
            case .rewrite(let replacement): replacement
            }
        }

        /// Text the edit adds, for the vocabulary.
        var addedText: String? {
            switch self {
            case .prefix(let text), .suffix(let text), .replace(_, with: let text),
                .rewrite(let text):
                text
            case .remove, .truncateAfter, .truncateBefore, .dropLast: nil
            }
        }
    }

    public struct ToolResult: Sendable, Equatable {
        public var content: String
        /// The tool's name. When set, it must match the call it answers.
        public var name: String?

        public init(_ content: String, name: String? = nil) {
            self.content = content
            self.name = name
        }
    }

    /// A tool call and the result the transcript returns for it.
    public struct ToolExchange: Sendable, Equatable {
        public let call: ToolCall
        public let result: String

        public init(call: ToolCall, result: String) {
            self.call = call
            self.result = result
        }
    }

    public var turns: [Turn]

    public init(_ turns: [Turn]) {
        self.turns = turns
    }

    public init(contentsOf url: URL) throws {
        self = try JSONDecoder().decode(Transcript.self, from: Data(contentsOf: url))
    }

    /// A tool call for an assistant turn.
    public static func call(
        _ name: String, _ arguments: [String: any Sendable] = [:], id: String? = nil
    ) -> ToolCall {
        ToolCall(function: .init(name: name, arguments: arguments), id: id)
    }

    public var assistantTurns: [Assistant] {
        turns.compactMap {
            if case .assistant(let assistant) = $0 { assistant } else { nil }
        }
    }

    public var userTurns: [User] {
        turns.compactMap {
            if case .user(let user) = $0 { user } else { nil }
        }
    }

    /// The text of each user turn.
    public var userMessages: [String] {
        userTurns.map(\.text)
    }

    public var toolCalls: [ToolCall] {
        assistantTurns.flatMap(\.toolCalls)
    }

    /// All the text in the transcript, for building a tokenizer's vocabulary. Tool call
    /// text depends on the format, so ``ScriptedTokenizer/init(transcript:template:tools:specials:textMarkers:configuration:)``
    /// adds it.
    public var corpus: [String] {
        turns.flatMap {
            switch $0 {
            case .system(let text): [text]
            case .user(let user): [user.text]
            case .assistant(let assistant):
                [assistant.text] + assistant.edits.compactMap(\.addedText)
            case .tool(let result): [result.content]
            }
        }
    }

    /// Pairs each `tool` turn with the call it answers: the oldest unanswered call.
    ///
    /// Throws when a `tool` turn has no call to answer, or names a different tool.
    public func toolExchanges() throws -> [ToolExchange] {
        var pending: [ToolCall] = []
        var exchanges: [ToolExchange] = []
        for turn in turns {
            switch turn {
            case .assistant(let assistant):
                pending.append(contentsOf: assistant.toolCalls)
            case .tool(let result):
                guard !pending.isEmpty else {
                    throw TranscriptError.toolResultWithoutCall(result.content)
                }
                let call = pending.removeFirst()
                if let name = result.name, name != call.function.name {
                    throw TranscriptError.toolResultNameMismatch(
                        call: call.function.name, result: name)
                }
                exchanges.append(ToolExchange(call: call, result: result.content))
            case .system, .user:
                break
            }
        }
        return exchanges
    }

    /// Tool specs for every tool the transcript calls. Parameter types come from the
    /// argument values; a parameter is required when every call passes it.
    ///
    /// A `null` value adds `"null"` to the parameter's type, so formats that write values
    /// as text, such as `xmlFunction`, read it back as `null`. They still read it as the
    /// string `"null"` when the same parameter is a string in another call.
    ///
    /// `integer` and `number` together become `number`. Any other mix, such as `"42"` and
    /// `42`, throws ``TranscriptError/mixedArgumentTypes(tool:parameter:types:)``: formats
    /// that write values as text cannot read both back.
    public var inferredTools: [ToolSpec] {
        get throws { try inferTools() }
    }

    private func inferTools() throws -> [ToolSpec] {
        var names: [String] = []
        var calls: [String: [ToolCall]] = [:]
        for call in toolCalls {
            if calls[call.function.name] == nil { names.append(call.function.name) }
            calls[call.function.name, default: []].append(call)
        }

        return try names.map { name in
            let calls = calls[name]!
            var types: [String: Set<String>] = [:]
            for call in calls {
                for (key, value) in call.function.arguments {
                    types[key, default: []].insert(Self.schemaType(value))
                }
            }
            let required = types.keys.filter { key in
                calls.allSatisfy { $0.function.arguments[key] != nil }
            }.sorted()
            var properties: [String: any Sendable] = [:]
            for (key, var observed) in types {
                if observed.contains("number") { observed.remove("integer") }
                let nonNull = observed.subtracting(["null"]).sorted()
                if nonNull.count > 1 {
                    throw TranscriptError.mixedArgumentTypes(
                        tool: name, parameter: key, types: nonNull)
                }
                let type: any Sendable =
                    switch (nonNull.first, observed.contains("null")) {
                    case (let type?, false): type
                    case (let type?, true): [type, "null"]
                    case (nil, _): "null"
                    }
                properties[key] = ["type": type] as [String: any Sendable]
            }
            let parameters: [String: any Sendable] = [
                "type": "object", "properties": properties, "required": required,
            ]
            let function: [String: any Sendable] = [
                "name": name, "description": "Scripted tool \(name)", "parameters": parameters,
            ]
            return ["type": "function", "function": function]
        }
    }

    private static func schemaType(_ value: JSONValue) -> String {
        switch value {
        case .null: "null"
        case .bool: "boolean"
        case .int: "integer"
        case .double: "number"
        case .string: "string"
        case .array: "array"
        case .object: "object"
        }
    }

    /// The tokens each assistant turn emits: the template's rendering of its text and tool
    /// calls, then EOS if it has one.
    ///
    /// The template renders the turn, so the script matches the history `ChatSession`
    /// renders on the next turn. This assumes an assistant message renders as the
    /// generation prompt, its content, then the template's end-of-turn token.
    ///
    /// An altered turn (a ``Assistant/dialect`` or ``Assistant/edits``) is built as text,
    /// edited, and encoded whole. `ChatSession` records what it parsed, so the history it
    /// renders differs from what was emitted, as it does with real models.
    ///
    /// - Parameter tokenizer: tokenizer to use
    /// - Parameter generator: must be the input processor's, so the script matches
    ///   the history it renders. Each turn goes through `generate(from:)`, as the processor's
    ///   input does.
    public func scripts(
        tokenizer: ScriptedTokenizer,
        messageGenerator generator: any MessageGenerator = DefaultMessageGenerator()
    ) throws -> [[Int]] {
        let marker = try tokenizer.applyChatTemplate(
            messages: [], tools: nil, additionalContext: nil)
        let endOfTurn = tokenizer.template.endOfTurnToken.flatMap(tokenizer.convertTokenToId)

        return try assistantTurns.map { assistant in
            let messages = generator.generate(
                from: UserInput(chat: [
                    .assistant(
                        assistant.text,
                        toolCalls: assistant.toolCalls.isEmpty ? nil : assistant.toolCalls)
                ]))
            var tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: nil,
                additionalContext: ["add_generation_prompt": false])
            guard tokens.starts(with: marker) else {
                throw TranscriptError.assistantMessageMissingGenerationPrompt
            }
            tokens.removeFirst(marker.count)
            if let endOfTurn, let end = tokens.lastIndex(of: endOfTurn) {
                tokens.removeSubrange(end...)
            }
            if assistant.isAltered {
                var text: String
                if let dialect = assistant.dialect {
                    guard let renderer = ScriptedToolCallRenderer(format: dialect) else {
                        throw TranscriptError.unsupportedDialect(dialect)
                    }
                    text =
                        assistant.text + (try assistant.toolCalls.map(renderer.render).joined())
                } else {
                    text = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
                }
                text = assistant.edits.reduce(text) { $1.apply(to: $0) }
                tokens = tokenizer.encode(text: text, addSpecialTokens: false)
            }
            if assistant.terminator == .endOfSequence {
                guard let eos = tokenizer.eosTokenId else {
                    throw TranscriptError.missingEndOfSequence
                }
                tokens.append(eos)
            }
            return tokens
        }
    }
}

public enum TranscriptError: Error, Equatable {
    /// A turn ends with EOS but the tokenizer has none.
    case missingEndOfSequence
    /// The template does not render an assistant message as the generation prompt plus
    /// content, so the script cannot be cut from it.
    case assistantMessageMissingGenerationPrompt
    /// A `tool` turn comes before any unanswered tool call.
    case toolResultWithoutCall(String)
    /// A `tool` turn names a different tool than the call it answers.
    case toolResultNameMismatch(call: String, result: String)
    /// The transcript calls tools but the template has no tool call format.
    case noToolCallFormat
    /// An assistant turn's dialect has no ``ScriptedToolCallRenderer``.
    case unsupportedDialect(ToolCallFormat)
    /// A tool parameter is passed with incompatible types, so ``Transcript/inferredTools``
    /// cannot type it. Pass explicit tool specs or use one type.
    case mixedArgumentTypes(tool: String, parameter: String, types: [String])
}

// MARK: - Tokenizer and scripts

extension ScriptedTokenizer {
    /// Builds a tokenizer whose vocabulary covers the transcript's text, its tool calls in
    /// the template's format, and the tool specs.
    public init(
        transcript: Transcript,
        template: any ScriptedChatTemplate = MinimalChatTemplate(),
        tools: [ToolSpec]? = nil,
        specials: [String] = [],
        textMarkers: [String] = [],
        configuration: VocabularyBuilder.Configuration = .init()
    ) {
        var corpus = transcript.corpus
        if let renderer = template.toolCallFormat.flatMap(ScriptedToolCallRenderer.init(format:)) {
            corpus += transcript.toolCalls.compactMap { try? renderer.render($0) }
        }
        for assistant in transcript.assistantTurns {
            guard let renderer = assistant.dialect.flatMap(ScriptedToolCallRenderer.init(format:))
            else { continue }
            corpus += assistant.toolCalls.compactMap { try? renderer.render($0) }
        }
        if let tools, let json = try? ScriptedTemplateMessage.canonicalJSON(tools) {
            corpus.append(json)
        }
        self.init(
            corpus: corpus, template: template, specials: specials,
            textMarkers: textMarkers, configuration: configuration)
    }
}

extension TurnScripts {

    /// Initialize the TurnScripts.
    ///
    /// The transcript's assistant scripts, with the template's
    /// generation prompt as the turn marker.
    ///
    /// An assistant turn that follows a user or tool turn ends its
    /// prompt with that message, rendered alone. This assumes the
    /// template renders a lone message without a default system
    /// prompt.
    ///
    /// - Parameters:
    ///   - transcript: the transcript
    ///   - tokenizer: the tokenizer
    ///   - messageGenerator: must be the input processor's, so scripts
    ///     and prompt endings match the prompts it renders
    ///   - stopTokens: token ids that stop generation besides the
    ///     tokenizer's EOS
    ///   - blockedTokens: other token ids the model must not emit after a
    ///     script, see ``TurnScripts/blockedTokens``
    public init(
        transcript: Transcript, tokenizer: ScriptedTokenizer,
        messageGenerator: any MessageGenerator = DefaultMessageGenerator(),
        stopTokens: Set<Int> = [], blockedTokens: Set<Int> = []
    ) throws {
        let marker = try tokenizer.applyChatTemplate(
            messages: [], tools: nil, additionalContext: nil)

        let endings = try transcript.promptEndingMessages().map {
            try $0.map {
                try tokenizer.applyChatTemplate(
                    messages: messageGenerator.generate(from: UserInput(chat: [$0])),
                    tools: nil, additionalContext: nil)
            }
        }

        self.init(
            scripts: try transcript.scripts(
                tokenizer: tokenizer, messageGenerator: messageGenerator),
            turnMarker: marker, promptEndings: endings,
            endOfSequence: tokenizer.eosTokenId, stopTokens: stopTokens,
            blockedTokens: blockedTokens)
    }

    /// Initialize the TurnScripts with prompt endings from a real input processor.
    ///
    /// A processor can expand a message, such as an image placeholder into one token per
    /// patch, so the template alone cannot predict the ending. This runs `processor` on each
    /// ending message alone, with its media.
    ///
    /// - Parameters:
    ///   - transcript: the transcript
    ///   - tokenizer: the tokenizer
    ///   - processor: the context's input processor.
    ///   - messageGenerator: the generator `processor` uses, for the scripts.
    ///   - processing: the media processing `ChatSession` passes, such as a resize.
    ///   - stopTokens: token ids that stop generation besides the
    ///     tokenizer's EOS
    ///   - blockedTokens: other token ids the model must not emit after a
    ///     script, see ``TurnScripts/blockedTokens``
    public init(
        transcript: Transcript, tokenizer: ScriptedTokenizer, processor: any UserInputProcessor,
        messageGenerator: any MessageGenerator, processing: UserInput.Processing,
        stopTokens: Set<Int> = [], blockedTokens: Set<Int> = []
    ) async throws {
        let marker = try tokenizer.applyChatTemplate(
            messages: [], tools: nil, additionalContext: nil)

        var endings: [[Int]?] = []
        for message in try transcript.promptEndingMessages() {
            guard let message else {
                endings.append(nil)
                continue
            }
            let input = try await processor.prepare(
                input: UserInput(chat: [message], processing: processing))
            endings.append(input.text.tokens.asArray(Int.self))
        }

        self.init(
            scripts: try transcript.scripts(
                tokenizer: tokenizer, messageGenerator: messageGenerator),
            turnMarker: marker, promptEndings: endings,
            endOfSequence: tokenizer.eosTokenId, stopTokens: stopTokens,
            blockedTokens: blockedTokens)
    }
}

extension Transcript {
    /// For each assistant turn, the user or tool message that ends its prompt, or `nil`.
    /// User messages carry their media. Tool results are named after the call they answer,
    /// as `ChatSession` names them.
    func promptEndingMessages() throws -> [Chat.Message?] {
        var exchanges = try toolExchanges()[...]
        var endings: [Chat.Message?] = []
        var previous: Chat.Message?
        for turn in turns {
            switch turn {
            case .assistant:
                endings.append(previous)
                previous = nil
            case .user(let user):
                previous = try user.chatMessage()
            case .tool(let result):
                let name = exchanges.popFirst()?.call.function.name
                previous = .tool(result.content, name: name)
            case .system:
                previous = nil
            }
        }
        return endings
    }
}

// MARK: - Codable

extension Transcript.Turn: Codable {
    private enum CodingKeys: String, CodingKey {
        case system, user, assistant, tool
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        guard container.allKeys.count == 1, let key = container.allKeys.first else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription:
                        "A turn needs exactly one of system, user, assistant, or tool"))
        }
        switch key {
        case .system: self = .system(try container.decode(String.self, forKey: key))
        case .user: self = .user(try container.decode(Transcript.User.self, forKey: key))
        case .assistant:
            self = .assistant(try container.decode(Transcript.Assistant.self, forKey: key))
        case .tool:
            self = .tool(try container.decode(Transcript.ToolResult.self, forKey: key))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .system(let text): try container.encode(text, forKey: .system)
        case .user(let user): try container.encode(user, forKey: .user)
        case .assistant(let assistant): try container.encode(assistant, forKey: .assistant)
        case .tool(let result): try container.encode(result, forKey: .tool)
        }
    }
}

extension Transcript.User: Codable {
    private enum CodingKeys: String, CodingKey {
        case text, images, videos, audios
    }

    /// Decodes a plain string, or an object with `text` and optional `images`, `videos`,
    /// and `audios`.
    public init(from decoder: any Decoder) throws {
        if let text = try? decoder.singleValueContainer().decode(String.self) {
            self.init(text)
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            try container.decode(String.self, forKey: .text),
            images: try container.decodeIfPresent([ScriptedImage].self, forKey: .images) ?? [],
            videos: try container.decodeIfPresent([ScriptedVideo].self, forKey: .videos) ?? [],
            audios: try container.decodeIfPresent([ScriptedAudio].self, forKey: .audios) ?? [])
    }

    /// Encodes a plain string when the turn has no media.
    public func encode(to encoder: any Encoder) throws {
        guard hasMedia else {
            var container = encoder.singleValueContainer()
            try container.encode(text)
            return
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(text, forKey: .text)
        if !images.isEmpty { try container.encode(images, forKey: .images) }
        if !videos.isEmpty { try container.encode(videos, forKey: .videos) }
        if !audios.isEmpty { try container.encode(audios, forKey: .audios) }
    }
}

extension Transcript.Assistant: Codable {
    private enum CodingKeys: String, CodingKey {
        case text
        case toolCalls = "tool_calls"
        case dialect, edits, terminator
    }

    /// A tool call as `{ "name": ..., "arguments": { ... }, "id": ... }`.
    private struct CodedToolCall: Codable {
        var name: String
        var arguments: [String: JSONValue]?
        var id: String?
    }

    /// Decodes a plain string, or an object with optional `text`, `tool_calls`, `dialect`,
    /// `edits`, and `terminator`. `dialect` is a `ToolCallFormat` raw value, such as
    /// `"xml_function"`, not the Swift case name.
    public init(from decoder: any Decoder) throws {
        if let text = try? decoder.singleValueContainer().decode(String.self) {
            self.init(text)
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let calls = try container.decodeIfPresent([CodedToolCall].self, forKey: .toolCalls) ?? []
        self.init(
            try container.decodeIfPresent(String.self, forKey: .text) ?? "",
            toolCalls: calls.map {
                ToolCall(function: .init(name: $0.name, arguments: $0.arguments ?? [:]), id: $0.id)
            },
            dialect: try container.decodeIfPresent(ToolCallFormat.self, forKey: .dialect),
            edits: try container.decodeIfPresent([Transcript.Edit].self, forKey: .edits) ?? [],
            terminator: try container.decodeIfPresent(
                Transcript.Terminator.self, forKey: .terminator) ?? .endOfSequence)
    }

    /// Encodes a plain string when the turn is only text with the default terminator.
    public func encode(to encoder: any Encoder) throws {
        if terminator == .endOfSequence, toolCalls.isEmpty, !isAltered {
            var container = encoder.singleValueContainer()
            try container.encode(text)
            return
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        if !text.isEmpty || toolCalls.isEmpty {
            try container.encode(text, forKey: .text)
        }
        if !toolCalls.isEmpty {
            try container.encode(
                toolCalls.map {
                    CodedToolCall(
                        name: $0.function.name, arguments: $0.function.arguments, id: $0.id)
                }, forKey: .toolCalls)
        }
        try container.encodeIfPresent(dialect, forKey: .dialect)
        if !edits.isEmpty {
            try container.encode(edits, forKey: .edits)
        }
        if terminator != .endOfSequence {
            try container.encode(terminator, forKey: .terminator)
        }
    }
}

extension Transcript.Edit: Codable {
    private enum CodingKeys: String, CodingKey {
        case prefix, suffix, replace, with, remove
        case truncateAfter = "truncate_after"
        case truncateBefore = "truncate_before"
        case dropLast = "drop_last"
        case rewrite
    }

    /// Decodes an object with one key naming the edit, such as `{ "remove": "</tool_call>" }`
    /// or `{ "replace": "a", "with": "b" }`.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        func string(_ key: CodingKeys) throws -> String? {
            try container.decodeIfPresent(String.self, forKey: key)
        }
        if let text = try string(.prefix) {
            self = .prefix(text)
        } else if let text = try string(.suffix) {
            self = .suffix(text)
        } else if let target = try string(.replace) {
            self = .replace(target, with: try container.decode(String.self, forKey: .with))
        } else if let target = try string(.remove) {
            self = .remove(target)
        } else if let marker = try string(.truncateAfter) {
            self = .truncateAfter(marker)
        } else if let marker = try string(.truncateBefore) {
            self = .truncateBefore(marker)
        } else if let count = try container.decodeIfPresent(Int.self, forKey: .dropLast) {
            self = .dropLast(count)
        } else if let text = try string(.rewrite) {
            self = .rewrite(text)
        } else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: container.codingPath, debugDescription: "Unknown edit"))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .prefix(let text): try container.encode(text, forKey: .prefix)
        case .suffix(let text): try container.encode(text, forKey: .suffix)
        case .replace(let target, let replacement):
            try container.encode(target, forKey: .replace)
            try container.encode(replacement, forKey: .with)
        case .remove(let target): try container.encode(target, forKey: .remove)
        case .truncateAfter(let marker): try container.encode(marker, forKey: .truncateAfter)
        case .truncateBefore(let marker): try container.encode(marker, forKey: .truncateBefore)
        case .dropLast(let count): try container.encode(count, forKey: .dropLast)
        case .rewrite(let text): try container.encode(text, forKey: .rewrite)
        }
    }
}

extension Transcript.ToolResult: Codable {
    private enum CodingKeys: String, CodingKey {
        case content, name
    }

    /// Decodes a plain string, or an object with `content` and an optional `name`.
    public init(from decoder: any Decoder) throws {
        if let content = try? decoder.singleValueContainer().decode(String.self) {
            self.init(content)
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            try container.decode(String.self, forKey: .content),
            name: try container.decodeIfPresent(String.self, forKey: .name))
    }

    public func encode(to encoder: any Encoder) throws {
        guard let name else {
            var container = encoder.singleValueContainer()
            try container.encode(content)
            return
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(content, forKey: .content)
        try container.encode(name, forKey: .name)
    }
}
