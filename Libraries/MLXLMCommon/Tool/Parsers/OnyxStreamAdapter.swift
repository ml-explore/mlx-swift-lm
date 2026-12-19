// Copyright © 2026 Apple Inc.

/// The recipient named by an Onyx frame header's `to=` field.
enum OnyxRecipient: Equatable {
    case reasoning
    /// Text for the user: the answer (`user`), or an update before or between tool calls
    /// (`commentary`, Muse Glimmer 1.5).
    case user
    case tool(String)
    case unknown

    init(_ name: some StringProtocol) {
        switch name {
        case "self": self = .reasoning
        case "user", "commentary": self = .user
        case "": self = .unknown
        default: self = .tool(String(name))
        }
    }
}

private struct OnyxHeader: Equatable {
    var recipient: OnyxRecipient
}

private enum OnyxParseStep {
    case consumed
    case opened(OnyxHeader)
    case payload(OnyxHeader, Int)
    case closed(OnyxHeader, [Int])
    case rejected(String)
}

/// Token-aware frame parser for the official Onyx control vocabulary.
///
/// Structural markers are compared as integer IDs. Literal marker-shaped text
/// in a payload can therefore never be mistaken for a frame boundary, and the
/// hot path avoids repeated whole-buffer string searches.
private struct OnyxFrameParser {
    private struct Controls {
        var start: Int
        var message: Int
        var eom: Int
        var eot: Int
    }

    private enum State {
        /// The initial `<|start|>assistant` lives in the generation prompt, so
        /// the first generated frame begins midway through its header.
        case header(tokens: [Int], primed: Bool)
        case payload(header: OnyxHeader, tokens: [Int])
        case betweenFrames(reportedUnexpectedToken: Bool)
    }

    private let tokenizer: any Tokenizer
    private let controls: Controls
    private var state: State = .header(tokens: [], primed: true)
    private let maximumHeaderTokens = 64

    init?(tokenizer: any Tokenizer) {
        guard let start = tokenizer.convertTokenToId("<|start|>"),
            let message = tokenizer.convertTokenToId("<|message|>"),
            let eom = tokenizer.convertTokenToId("<|eom|>"),
            let eot = tokenizer.convertTokenToId("<|eot|>"),
            Set([start, message, eom, eot]).count == 4
        else { return nil }
        self.tokenizer = tokenizer
        self.controls = Controls(start: start, message: message, eom: eom, eot: eot)
    }

    mutating func push(_ token: Int) -> OnyxParseStep {
        if token == controls.start {
            let interruptedFrame: String? =
                switch state {
                case .header(let tokens, _) where !tokens.isEmpty:
                    "Onyx frame header was interrupted by <|start|>: "
                        + tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
                case .payload(let header, _):
                    "Onyx \(description(of: header.recipient)) frame was interrupted by <|start|>"
                case .header, .betweenFrames:
                    nil
                }
            state = .header(tokens: [], primed: false)
            return interruptedFrame.map(OnyxParseStep.rejected) ?? .consumed
        }

        switch state {
        case .header(var tokens, let primed):
            if token == controls.message {
                guard let header = parseHeader(tokens, primed: primed) else {
                    state = .betweenFrames(reportedUnexpectedToken: false)
                    return .rejected(
                        "Invalid Onyx frame header: "
                            + tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
                }
                state = .payload(header: header, tokens: [])
                return .opened(header)
            }
            if token == controls.eom || token == controls.eot {
                state = .betweenFrames(reportedUnexpectedToken: false)
                return .rejected("Onyx frame header ended before <|message|>")
            }
            guard tokens.count < maximumHeaderTokens else {
                state = .betweenFrames(reportedUnexpectedToken: false)
                return .rejected("Onyx frame header exceeded \(maximumHeaderTokens) tokens")
            }
            tokens.append(token)
            state = .header(tokens: tokens, primed: primed)
            return .consumed

        case .payload(let header, var tokens):
            if token == controls.eom || token == controls.eot {
                state = .betweenFrames(reportedUnexpectedToken: false)
                return .closed(header, tokens)
            }
            if case .tool = header.recipient {
                tokens.append(token)
            }
            state = .payload(header: header, tokens: tokens)
            return .payload(header, token)

        case .betweenFrames(let reportedUnexpectedToken):
            if !reportedUnexpectedToken {
                state = .betweenFrames(reportedUnexpectedToken: true)
                let text = tokenizer.decode(tokenIds: [token], skipSpecialTokens: false)
                return .rejected("Unexpected token between Onyx frames: \(text)")
            }
            return .consumed
        }
    }

    mutating func finish() -> OnyxParseStep? {
        defer { state = .betweenFrames(reportedUnexpectedToken: false) }
        switch state {
        case .payload(let header, _):
            return .rejected(
                "Incomplete Onyx \(description(of: header.recipient)) frame at generation end")
        case .header(let tokens, _) where !tokens.isEmpty:
            return .rejected(
                "Incomplete Onyx frame header at generation end: "
                    + tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
        case .header, .betweenFrames:
            return nil
        }
    }

    private func description(of recipient: OnyxRecipient) -> String {
        switch recipient {
        case .reasoning: "reasoning"
        case .user: "user"
        case .tool(let name): "tool \(name)"
        case .unknown: "unknown-recipient"
        }
    }

    private func parseHeader(_ tokens: [Int], primed: Bool) -> OnyxHeader? {
        let decoded = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
        let complete = (primed ? "assistant" : "") + decoded
        let fields = complete.split(whereSeparator: \.isWhitespace)
        guard fields.first == "assistant" else { return nil }
        guard let recipientField = fields.dropFirst().first(where: { $0.hasPrefix("to=") }) else {
            return OnyxHeader(recipient: .user)
        }
        return OnyxHeader(recipient: OnyxRecipient(recipientField.dropFirst(3)))
    }
}

/// Private protocol engine for the Onyx adapter. Generic consumers only see
/// `TokenStreamDecoder` and its protocol-neutral semantic events.
private struct OnyxProtocolDecoder {
    private var parser: OnyxFrameParser
    private let tokenizer: any Tokenizer
    private let toolParser = ATEMToolCallParser()
    private let tools: [[String: any Sendable]]?
    private let validationPolicy: ToolCallValidationPolicy
    private var reasoningDetokenizer: any StreamingDetokenizer
    private var responseDetokenizer: any StreamingDetokenizer
    private(set) var isInsideReasoning = false

    /// Whether the latest token streamed private or visible text that ends in a
    /// visible character. Headers, tool frames, and closing markers never do.
    private(set) var endsInVisibleText = false

    init?(
        tokenizer: any Tokenizer, tools: [[String: any Sendable]]?,
        toolCallPolicy: ToolCallPolicy = .init()
    ) {
        guard let parser = OnyxFrameParser(tokenizer: tokenizer) else { return nil }
        self.parser = parser
        self.tokenizer = tokenizer
        self.tools = tools
        self.validationPolicy = toolCallPolicy.validation
        self.reasoningDetokenizer = tokenizer.makeStreamingDetokenizer()
        self.responseDetokenizer = tokenizer.makeStreamingDetokenizer()
    }

    mutating func push(_ token: Int) -> TokenStreamEvent? {
        route(parser.push(token))
    }

    mutating func finish() -> TokenStreamEvent? {
        parser.finish().flatMap { route($0) }
    }

    private mutating func route(_ step: OnyxParseStep) -> TokenStreamEvent? {
        endsInVisibleText = false
        switch step {
        case .consumed:
            isInsideReasoning = false
        case .opened(let header):
            reasoningDetokenizer = tokenizer.makeStreamingDetokenizer()
            responseDetokenizer = tokenizer.makeStreamingDetokenizer()
            isInsideReasoning = header.recipient == .reasoning
        case .payload(let header, let token):
            switch header.recipient {
            case .reasoning:
                isInsideReasoning = true
                reasoningDetokenizer.append(token: token)
                if let text = reasoningDetokenizer.next(), !text.isEmpty {
                    endsInVisibleText = text.last?.isWhitespace == false
                    return .reasoning(text)
                }
            case .user:
                isInsideReasoning = false
                responseDetokenizer.append(token: token)
                if let text = responseDetokenizer.next(), !text.isEmpty {
                    endsInVisibleText = text.last?.isWhitespace == false
                    return .response(text)
                }
            case .tool, .unknown:
                isInsideReasoning = false
            }

        case .closed(let header, let payload):
            isInsideReasoning = false
            switch header.recipient {
            case .reasoning:
                let text = reasoningDetokenizer.finish()
                reasoningDetokenizer = tokenizer.makeStreamingDetokenizer()
                return text.map(TokenStreamEvent.reasoning)
            case .user:
                let text = responseDetokenizer.finish()
                responseDetokenizer = tokenizer.makeStreamingDetokenizer()
                return text.map(TokenStreamEvent.response)
            case .tool(let recipient):
                let text = tokenizer.decode(tokenIds: payload, skipSpecialTokens: false)
                guard offers(recipient) else {
                    return .rejectedToolCall(rejection(.undeclaredTool, recipient, text))
                }
                guard var call = toolParser.parse(content: text, tools: tools),
                    call.function.name == recipient
                else {
                    return .rejectedToolCall(rejection(.malformedSyntax, recipient, text))
                }
                // The ATEM parser already enforces required parameters and
                // typed values; check the full schema before the call leaves.
                call = ToolArgumentNormalization.normalize(call, tools: tools)
                if validationPolicy == .strict,
                    case .invalid(let violations) = ToolSchemaValidator.validate(
                        arguments: call.function.arguments,
                        forToolNamed: call.function.name,
                        in: tools)
                {
                    return .rejectedToolCall(
                        rejection(
                            .invalidArguments, recipient, text,
                            detail: ToolSchemaValidator.describe(violations)))
                }
                return .toolCall(
                    ToolCall(
                        function: call.function,
                        id: ToolCallFormat.atem.generateToolCallID()))
            case .unknown:
                return .protocolError("Rejected Onyx frame with an empty recipient")
            }
        case .rejected(let message):
            isInsideReasoning = false
            reasoningDetokenizer = tokenizer.makeStreamingDetokenizer()
            responseDetokenizer = tokenizer.makeStreamingDetokenizer()
            return .protocolError(message)
        }
        return nil
    }

    /// Whether the caller supplied a function with this name. Accepts the same
    /// wrapped and bare schema shapes as the ATEM parser.
    private func offers(_ name: String) -> Bool {
        tools?.contains { tool in
            let function = (tool["function"] as? [String: any Sendable]) ?? tool
            return function["name"] as? String == name
        } ?? false
    }

    private func rejection(
        _ reason: RejectedToolCall.Reason, _ recipient: String, _ text: String,
        detail: String? = nil
    ) -> RejectedToolCall {
        RejectedToolCall(
            reason: reason, format: .atem, toolName: recipient, rawText: text,
            detail: detail ?? reason.diagnosticDetail)
    }
}

/// Token-stream decoder for Muse Glimmer's Onyx framing and ATEM tool calls.
struct OnyxStreamAdapter: TokenStreamDecoder {
    private var protocolDecoder: OnyxProtocolDecoder
    private var stopStringFilter: StopStringFilter
    private(set) var rejectedToolCallCount = 0
    let additionalStopTokenIDs: Set<Int>
    let receivesStopTokens = true

    var isInsideReasoning: Bool { protocolDecoder.isInsideReasoning }

    /// A step can end inside a private or visible frame, after text that ends in a
    /// visible character, with no stop-string prefix held back.
    var canEndForSteering: Bool {
        protocolDecoder.endsInVisibleText && stopStringFilter.buffer.isEmpty
    }

    init?(
        tokenizer: any Tokenizer,
        tools: [[String: any Sendable]]?,
        stopStrings: Set<String>,
        toolCallPolicy: ToolCallPolicy = .init()
    ) {
        guard
            let decoder = OnyxProtocolDecoder(
                tokenizer: tokenizer, tools: tools, toolCallPolicy: toolCallPolicy)
        else {
            return nil
        }
        self.protocolDecoder = decoder
        self.stopStringFilter = StopStringFilter(stopStrings: stopStrings)
        self.additionalStopTokenIDs = Set(
            ["<|eot|>", "<|end_of_text|>"].compactMap(tokenizer.convertTokenToId))
    }

    mutating func push(_ token: Int, emit: (TokenStreamEvent) -> Bool) -> Bool {
        guard let event = protocolDecoder.push(token) else { return true }
        return emitEvent(event, emit: emit)
    }

    mutating func finish(emit: (TokenStreamEvent) -> Bool) -> Bool {
        if let event = protocolDecoder.finish(), !emitEvent(event, emit: emit) { return false }
        if let text = stopStringFilter.finish() { return emit(.response(text)) }
        return true
    }

    private mutating func emitEvent(
        _ event: TokenStreamEvent,
        emit: (TokenStreamEvent) -> Bool
    ) -> Bool {
        switch event {
        case .reasoning(let text):
            return emit(.reasoning(text))
        case .response(let text):
            let result = stopStringFilter.process(text)
            if let response = result.text, !emit(.response(response)) { return false }
            if result.stopped {
                _ = emit(.stop)
                return false
            }
            return true
        case .toolCall(let call):
            if let response = stopStringFilter.finish(), !emit(.response(response)) {
                return false
            }
            return emit(.toolCall(call))
        case .rejectedToolCall(let rejection):
            rejectedToolCallCount += 1
            if let response = stopStringFilter.finish(), !emit(.response(response)) {
                return false
            }
            return emit(.rejectedToolCall(rejection))
        case .protocolError(let message):
            return emit(.protocolError(message))
        case .stop:
            return emit(.stop)
        }
    }
}
