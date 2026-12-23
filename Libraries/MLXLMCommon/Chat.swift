// Copyright © 2025 Apple Inc.

import MLX

private let messageContentLogger = MLXLogger(label: "MessageContent")

package enum MessageContentLayout: Sendable {
    case imagesThenVideosThenText
    case imagesThenText
    case textThenImages
}

public enum Chat: Sendable {
    public struct Message: Sendable {
        /// The role of the message sender.
        public var role: Role

        /// The content of the message.
        public var content: String

        // Records an opening reasoning delimiter supplied by the generation prompt.
        package var prefilledReasoningStartDelimiter: String? = nil

        // Finished reasoning that was streamed apart from `content`, kept for
        // templates that replay it.
        package var reasoning: String? = nil

        /// Array of image data associated with the message.
        public var images: [UserInput.Image]

        /// Array of video data associated with the message.
        public var videos: [UserInput.Video]

        /// Array of audio data associated with the message.
        public var audios: [UserInput.Audio]

        /// Tool-call metadata associated with this message.
        public var tool: Tool?

        public struct Tool: Sendable {
            fileprivate enum Storage: Sendable {
                case calls([ToolCall])
                case result(id: String?, name: String?)
            }

            fileprivate let storage: Storage

            fileprivate init(storage: Storage) {
                self.storage = storage
            }

            /// Tool calls emitted by an assistant message.
            public static func calls(_ calls: [ToolCall]) -> Self {
                Self(storage: .calls(calls))
            }

            /// Identifies the assistant tool call answered by a tool message.
            ///
            /// Some chat templates correlate results by `tool_call_id`, while
            /// others (including Onyx) render the function `name` directly.
            public static func result(id: String, name: String? = nil) -> Self {
                Self(storage: .result(id: id, name: name))
            }

            package var calls: [ToolCall]? {
                guard case .calls(let calls) = storage else { return nil }
                return calls
            }
        }

        public init(
            role: Role, content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            audios: [UserInput.Audio] = [],
            tool: Tool? = nil
        ) {
            self.role = role
            self.content = content
            self.images = images
            self.videos = videos
            self.audios = audios
            self.tool = tool
        }

        public static func system(
            _ content: String, images: [UserInput.Image] = [], videos: [UserInput.Video] = []
        ) -> Self {
            Self(role: .system, content: content, images: images, videos: videos)
        }

        /// An assistant turn.
        ///
        /// `reasoning` is what the model thought before `content`, for a caller that received the
        /// two apart. It reaches the chat template as `reasoning_content` when the model's message
        /// generator passes it on. An empty string is the same as `nil`.
        public static func assistant(
            _ content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            toolCalls: [ToolCall]? = nil,
            reasoning: String? = nil
        ) -> Self {
            var message = Self(
                role: .assistant, content: content, images: images, videos: videos,
                tool: toolCalls.map { .calls($0) })
            message.reasoning = reasoning?.isEmpty == false ? reasoning : nil
            return message
        }

        public static func user(
            _ content: String,
            images: [UserInput.Image] = [],
            videos: [UserInput.Video] = [],
            audios: [UserInput.Audio] = []
        ) -> Self {
            Self(role: .user, content: content, images: images, videos: videos, audios: audios)
        }

        public static func tool(
            _ content: String, id: String? = nil, name: String? = nil
        ) -> Self {
            let metadata: Tool? =
                if id != nil || name != nil {
                    Tool(storage: .result(id: id, name: name))
                } else {
                    nil
                }
            return Self(role: .tool, content: content, tool: metadata)
        }

        public enum Role: String, Sendable {
            case user
            case assistant
            case system
            case tool
        }
    }
}

/// Protocol for something that can convert structured
/// ``Chat/Message`` into model specific ``Message``
/// (raw dictionary) format.
///
/// Typically this is owned and used by a ``UserInputProcessor``:
///
/// ```swift
/// public func prepare(input: UserInput) async throws -> LMInput {
///     let messages = Qwen2VLMessageGenerator().generate(from: input)
///     ...
/// ```
public protocol MessageGenerator: Sendable {

    /// Generates messages from the input.
    func generate(from input: UserInput) -> [Message]

    /// Returns array of `[String: any Sendable]` aka ``Message``
    func generate(messages: [Chat.Message]) -> [Message]

    /// Returns `[String: any Sendable]`, aka ``Message``.
    func generate(message: Chat.Message) -> Message
}

extension MessageGenerator {

    public func generate(message: Chat.Message) -> Message {
        var dictionary: Message = [
            "role": message.role.rawValue,
            "content": message.content,
        ]

        addReasoning(to: &dictionary, for: message)
        addToolMetadata(to: &dictionary, for: message)

        return dictionary
    }

    /// Adds reasoning kept apart from the content, as `reasoning_content`.
    /// Qwen and Gemma 4 templates replay it; templates that do not read the key ignore it.
    package func addReasoning(to dictionary: inout Message, for message: Chat.Message) {
        if let reasoning = message.reasoning {
            dictionary["reasoning_content"] = reasoning
        }
    }

    /// Adds tool-call metadata from a structured message to a raw message dictionary.
    public func addToolMetadata(to dictionary: inout Message, for message: Chat.Message) {
        switch message.tool?.storage {
        case .calls(let calls):
            dictionary["tool_calls"] = calls.map { toolCall -> [String: any Sendable] in
                var entry: [String: any Sendable] = [
                    "type": "function",
                    "function": [
                        "name": toolCall.function.name,
                        "arguments": toolCall.function.argumentsObject,
                    ] as [String: any Sendable],
                ]
                if let id = toolCall.id {
                    entry["id"] = id
                }
                return entry
            }
        case .result(let id, let name):
            if let id { dictionary["tool_call_id"] = id }
            if let name { dictionary["name"] = name }
        case nil:
            break
        }
    }

    /// Avoid truthy empty text parts on assistant tool calls.
    /// Keep empty text parts elsewhere for templates that require nonempty lists.
    package func contentParts(
        for message: Chat.Message, layout: MessageContentLayout
    ) -> [[String: String]] {
        var parts: [[String: String]] = []

        func appendText(_ text: String) {
            if text.isEmpty, message.role == .assistant, let calls = message.tool?.calls,
                !calls.isEmpty
            {
                return
            }
            parts.append(["type": "text", "text": text])
        }

        func appendImages() {
            for image in message.images {
                if let marker = image.labelMarkerCharacter {
                    messageContentLogger.warning(
                        "Leaving an image name out of the prompt: it holds `\(marker)`, which vision models build their image placeholders from"
                    )
                } else if let label = image.label {
                    appendText(UserInput.Image.promptText(forLabel: label))
                }
                parts.append(["type": "image"])
            }
        }

        switch layout {
        case .imagesThenVideosThenText:
            appendImages()
            parts.append(contentsOf: message.videos.map { _ in ["type": "video"] })
            appendText(message.content)
        case .imagesThenText:
            appendImages()
            appendText(message.content)
        case .textThenImages:
            appendText(message.content)
            appendImages()
        }

        return parts
    }

    public func generate(messages: [Chat.Message]) -> [Message] {
        var rawMessages: [Message] = []

        for message in messages {
            let raw = generate(message: message)
            rawMessages.append(raw)
        }

        return rawMessages
    }

    public func generate(from input: UserInput) -> [Message] {
        switch input.prompt {
        case .text(let text):
            generate(messages: [.user(text)])
        case .messages(let messages):
            messages
        case .chat(let messages):
            generate(messages: messages)
        }
    }
}

/// Default implementation of ``MessageGenerator`` that produces `role` and
/// `content`, plus `name`, `tool_call_id`, `tool_calls`, and `reasoning_content`
/// when present.
///
/// ```swift
/// [
///     "role": message.role.rawValue,
///     "content": message.content,
/// ]
/// ```
public struct DefaultMessageGenerator: MessageGenerator {
    public init() {}
}

/// Implementation of ``MessageGenerator`` that produces a
/// `role` and `content` but omits `system` roles.
///
/// ```swift
/// [
///     "role": message.role.rawValue,
///     "content": message.content,
/// ]
/// ```
public struct NoSystemMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(messages: [Chat.Message]) -> [Message] {
        messages
            .filter { $0.role != .system }
            .map { generate(message: $0) }
    }
}

extension UserInput {

    /// Returns the input unchanged if its prompt is not `.chat`. Call this method before a
    /// message generator turns the prompt into `.messages`.
    package func removingSpecialTokenLabels(using tokenizer: any Tokenizer) -> UserInput {
        guard case .chat(let messages) = prompt else { return self }
        var screened = self
        screened.prompt = .chat(
            messages.map { message in
                var message = message
                message.images = message.images.map { image in
                    guard let label = image.label,
                        let names = tokenizer.specialTokenNames(inImageLabel: label)
                    else { return image }
                    let named = names.isEmpty ? "a special token" : names.joined(separator: ", ")
                    messageContentLogger.warning(
                        "Leaving an image name out of the prompt, because this model's tokenizer reads it as \(named)"
                    )
                    var image = image
                    image.label = nil
                    return image
                }
                return message
            })
        return screened
    }
}
