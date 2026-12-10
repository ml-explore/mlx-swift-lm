// Copyright © 2026 Apple Inc.

import Foundation

/// A bounded, streaming recovery pass for common textual tool-call dialects.
///
/// The selected `ToolCallParser` remains authoritative. This scanner only owns
/// dialect markers that the selected parser cannot consume, plus exact
/// `declaredTool[ARGS]{...}` rehearsals under the permissive policy. It
/// deliberately uses fixed-string
/// searches and structural JSON scanning instead of regular expressions or
/// speculative JSON decoding on ordinary response text.
///
/// Recovery is a *context lexer*, not just a collection of parsers. Text is
/// classified before any candidate is considered, and only committed response
/// text is eligible for promotion:
///
/// - **reasoning** (`<think>`, `<thinking>`, `[THINK]` spans): models rehearse
///   and reject candidate calls while reasoning; a call mentioned there is not
///   a committed action and is never promoted.
/// - **code** (Markdown fenced blocks and inline code spans): examples and
///   documentation of tool syntax are data, not actions.
/// - **JSON data** (objects, arrays and strings): ordinary structured output
///   remains response data; protocol-shaped string contents stay inert.
/// - **native frames** (the selected format's own protocol): opaque to
///   recovery, and a JSON or Qwen-XML payload frame only closes after a
///   structurally balanced payload, so a literal close marker inside a string
///   argument cannot expose fabricated suffixes to recovery.
/// - **native markerless calls** (`name\n{json}` for parsers that declare
///   the dialect): a declared tool name that begins a line is held until its
///   arguments object closes, then released whole to the native parser. The
///   schema is the anchor; an undeclared `word\n{...}` stays response data.
///
/// Explicit protocol attempts (`<tool_call>`, `<|tool_call>`, `<function=`,
/// `[TOOL_CALLS]`) that are malformed, incomplete at end of stream, or name an
/// undeclared tool are reported as rejected rather than leaked as response
/// text. Ambiguous markerless candidates that fail validation remain text.
struct TextToolCallRecoveryScanner: Sendable {
    enum Output: Sendable {
        case text(String)
        /// Response data that has already been classified as non-executable.
        /// The downstream processor must emit it directly and must never feed
        /// it through the selected format's native tool parser.
        case protectedText(String)
        case toolCall(ToolCall, rawText: String)
        /// An explicit protocol attempt that could not become a call.
        case rejected(rawText: String, reason: RejectedToolCall.Reason, toolName: String?)
    }

    /// Explicit alternate-dialect protocol markers owned by recovery.
    private enum ExplicitKind: Sendable {
        case toolCallFrame
        case gemma4
        case qwenFunction
        case mistral
        /// A DeepSeek-V4 `<｜DSML｜invoke` whose `<｜DSML｜tool_calls>` opener
        /// the model left out (vllm-project/vllm#48931). Registered only when
        /// DeepSeek-V4 is the selected format.
        case dsmlInvoke
    }

    private enum Kind: Sendable, Equatable {
        case nativeFrame(endMarker: String)
        case nativeUntilEOS
        case nativeInlineJSON
        case opaqueJSONValue
        case reasoning(close: String)
        case explicit(ExplicitKind)
        case declaredArgs(name: String)
        /// The selected parser's markerless `name\n{json}` dialect.
        case nativeNamedJSON
        /// A backtick run: an inline code span, or a fenced block at line start.
        case codeBacktick
        /// A tilde run: a fenced block at line start, otherwise ordinary text.
        case codeTilde
    }

    private enum Context: Sendable, Equatable {
        case response
        case reasoning(close: String)
        case codeFence(character: Character, count: Int)
        case codeSpan(count: Int)
        case jsonValue
        case nativeFrame(endMarker: String)
        case nativeUntilEOS
        /// Once a structured data value exceeds the inspection budget, remain
        /// fail-closed until EOS. This keeps memory and work bounded without
        /// ever re-entering executable response context from the middle of a
        /// JSON string or container.
        case opaqueUntilEOS
    }

    private struct Signal: Sendable {
        let text: String
        let kind: Kind
    }

    /// Avoid rescanning an incomplete candidate for every token. A candidate
    /// is structurally reconsidered only when the new chunk can contain a
    /// closing boundary (or when the byte limit/EOS forces a decision).
    private enum PendingCandidate: Sendable {
        case explicit(ExplicitKind)
        case declaredArgs(name: String)
        case nativeNamedJSON
        /// A closed orphan DSML invoke waiting to see what follows it: the
        /// block close the model may still write, another invoke, or text.
        case dsmlInvokeTail

        func shouldInspect(_ chunk: String) -> Bool {
            switch self {
            case .explicit(.mistral), .declaredArgs, .nativeNamedJSON:
                chunk.contains("}")
            case .explicit(.toolCallFrame), .explicit(.gemma4), .explicit(.qwenFunction),
                .explicit(.dsmlInvoke):
                chunk.contains(">")
            case .dsmlInvokeTail:
                // Any non-whitespace decides it; prose after the call must not wait for EOS.
                !chunk.allSatisfy(\.isWhitespace)
            }
        }
    }

    private let supportsBareJSON: Bool
    private var jsonPrefixScanner = JSONPrefixScanner()
    private let primaryFormat: ToolCallFormat
    private let policy: ToolCallRecoveryPolicy
    private let tools: [[String: any Sendable]]
    private let allowedToolNames: Set<String>
    private let allowedToolNamesByLength: [String]
    private let signals: [Signal]
    /// Markers that open a tool-call attempt (the selected format's own and,
    /// when recovery is enabled, the explicit alternate dialects).
    private let callOpeningMarkers: [String]
    private let potentialSignalPrefixes: Set<String>
    private let maximumPotentialSignalPrefixLength: Int
    private let potentialPrefixEndCharacters: Set<Character>
    private let maximumBufferedByteCount: Int
    private let jsonScanner = JSONLeadingObjectScanner(startCharacter: "{")
    private let namedJSONScanner: NamedJSONCallScanner?
    private let gemmaScanner = StructuredTextScanner(
        quotes: ["\""], escapeMarker: "<|\"|>")
    private let framedParser = Qwen35ToolCallParser(
        startTag: "<tool_call>", endTag: "</tool_call>")
    private let gemmaParser = GemmaFunctionParser(
        startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: "<|\"|>")
    private let dsmlParser = DeepSeekV4ToolCallParser()

    /// Provenance for every call promoted by recovery, in source order.
    private(set) var events: [ToolCallRecoveryEvent] = []

    private var buffer = ""
    private var context: Context = .response
    /// Whether the current reasoning span has carried only whitespace so far.
    private var reasoningSpanIsBlank = false
    /// A reasoning span opened directly on a tool-call marker and hasn't closed.
    /// Qwen3 sometimes opens `<think>` and goes straight to `<tool_call>`, never
    /// closing the span. The span is held: a close later in the stream makes it
    /// ordinary reasoning (inert, as any call inside a closed span is); reaching
    /// EOS still open means there was no reasoning, only the call, and the
    /// buffered text is released as response text to the native parser.
    private var blankReasoningCallPending = false
    private var previousSourceCharacter: Character?
    private var pendingCandidate: PendingCandidate?

    /// Bytes that can begin a signal or context and therefore disqualify a
    /// chunk from the pass-through fast path.
    private static let interestingBytes: Set<UInt8> = [
        0x3C,  // <
        0x5B,  // [
        0x7B,  // {
        0x22,  // "
        0x60,  // `
        0x7E,  // ~
    ]

    init?(
        primaryFormat: ToolCallFormat,
        policy: ToolCallRecoveryPolicy,
        tools: [[String: any Sendable]]?,
        allowedToolNames: Set<String>?,
        maximumBufferedByteCount: Int = 65_536
    ) {
        guard let tools, let allowedToolNames, !allowedToolNames.isEmpty else { return nil }

        self.primaryFormat = primaryFormat
        self.policy = policy
        self.tools = tools
        self.allowedToolNames = allowedToolNames
        self.allowedToolNamesByLength = allowedToolNames.sorted { $0.count > $1.count }
        self.maximumBufferedByteCount = maximumBufferedByteCount

        let primaryParser = primaryFormat.createParser()
        self.supportsBareJSON = primaryParser.supportsBareJSON
        self.namedJSONScanner =
            primaryParser.supportsMarkerlessNamedJSON
            ? NamedJSONCallScanner(toolNames: allowedToolNames) : nil
        var signals: [Signal] = []
        // Native markers win ties. Alternate dialects may never steal a
        // frame which the selected parser already owns (for example GLM4).
        if let start = primaryParser.startTag {
            let kind: Kind =
                primaryParser.endTag.map { .nativeFrame(endMarker: $0) }
                ?? .nativeUntilEOS
            signals.append(Signal(text: start, kind: kind))
        }
        if primaryFormat == .llama3 {
            signals.append(Signal(text: "<|python_tag|>", kind: .nativeInlineJSON))
        }
        if policy != .disabled {
            for (marker, kind): (String, ExplicitKind) in [
                ("<tool_call>", .toolCallFrame), ("<|tool_call>", .gemma4),
                ("<function=", .qwenFunction), ("[TOOL_CALLS]", .mistral),
            ] where !signals.contains(where: { $0.text == marker }) {
                signals.append(Signal(text: marker, kind: .explicit(kind)))
            }
            // An orphan invoke is DeepSeek-V4's own syntax missing its opener,
            // so it is recovered only for that format. Inside a native block the
            // frame context hides it from this signal.
            if primaryFormat == .deepseekV4 {
                signals.append(
                    Signal(text: DeepSeekV4ToolCallParser.invokeOpen, kind: .explicit(.dsmlInvoke)))
            }
        }
        signals.append(Signal(text: "<thinking>", kind: .reasoning(close: "</thinking>")))
        signals.append(Signal(text: "<think>", kind: .reasoning(close: "</think>")))
        signals.append(Signal(text: "[THINK]", kind: .reasoning(close: "[/THINK]")))

        // Ordinary JSON values and Markdown code are data: protocol-shaped
        // text inside them must never be promoted. Single-character signals
        // are validated structurally when matched, so prose punctuation that
        // cannot begin a JSON value or code span falls through as text.
        signals.append(Signal(text: "{", kind: .opaqueJSONValue))
        signals.append(Signal(text: "[", kind: .opaqueJSONValue))
        signals.append(Signal(text: "\"", kind: .opaqueJSONValue))
        signals.append(Signal(text: "`", kind: .codeBacktick))
        signals.append(Signal(text: "~", kind: .codeTilde))

        self.signals = signals
        self.callOpeningMarkers = signals.compactMap { signal in
            switch signal.kind {
            case .nativeFrame, .nativeUntilEOS, .nativeInlineJSON, .explicit: signal.text
            default: nil
            }
        }

        // Prefix lookup replaces an O(tool count) suffix search on every text
        // fragment. Declared names are consulted only after `[ARGS]` is present.
        var prefixes: Set<String> = []
        for signal in signals {
            for length in 1 ..< signal.text.count {
                prefixes.insert(String(signal.text.prefix(length)))
            }
        }
        if policy == .permissive {
            for name in allowedToolNames {
                let marker = name + "[ARGS]"
                for length in 1 ..< marker.count {
                    prefixes.insert(String(marker.prefix(length)))
                }
            }
        }
        self.potentialSignalPrefixes = prefixes
        self.maximumPotentialSignalPrefixLength = prefixes.map(\.count).max() ?? 0
        self.potentialPrefixEndCharacters = Set(prefixes.compactMap(\.last))
    }

    var canEndForSteering: Bool {
        buffer.isEmpty && context == .response
    }

    /// Removes and returns the provenance recorded since the last drain.
    mutating func drainEvents() -> [ToolCallRecoveryEvent] {
        let drained = events
        events.removeAll(keepingCapacity: true)
        return drained
    }

    /// Consume a streaming fragment and release all text that cannot still be
    /// the prefix of a recoverable call.
    mutating func consumeIfPassThrough(_ chunk: String) -> Bool {
        guard buffer.isEmpty, context == .response,
            !chunk.utf8.contains(where: { Self.interestingBytes.contains($0) })
        else { return false }
        guard longestRetainedSuffix(in: chunk) == 0 else { return false }
        if let last = chunk.last { previousSourceCharacter = last }
        return true
    }

    mutating func process(_ chunk: String) -> [Output] {
        let appendedByteCount = chunk.utf8.count
        var enteredNativeFrameThisCall = false
        if let pendingCandidate {
            buffer += chunk
            if buffer.utf8.count <= maximumBufferedByteCount,
                !pendingCandidate.shouldInspect(chunk)
            {
                return []
            }
            self.pendingCandidate = nil
        } else {
            if buffer.isEmpty, context == .response,
                !chunk.utf8.contains(where: { Self.interestingBytes.contains($0) })
            {
                let retained = longestRetainedSuffix(in: chunk)
                guard retained > 0 else {
                    if let last = chunk.last { previousSourceCharacter = last }
                    return chunk.isEmpty ? [] : [.text(chunk)]
                }

                let split = chunk.index(chunk.endIndex, offsetBy: -retained)
                buffer = String(chunk[split...])
                let released = String(chunk[..<split])
                if let last = released.last { previousSourceCharacter = last }
                return released.isEmpty ? [] : [.text(released)]
            }

            buffer += chunk
        }
        var output: [Output] = []

        scanLoop: while !buffer.isEmpty {
            switch context {
            case .reasoning(let close):
                if reasoningSpanIsBlank {
                    // See `blankReasoningCallPending`. Any other first content
                    // keeps the span protected exactly as before.
                    let content = buffer.drop { $0.isWhitespace }
                    if content.isEmpty {
                        appendProtectedText(buffer, to: &output)
                        buffer.removeAll(keepingCapacity: true)
                        break scanLoop
                    }
                    if callOpeningMarkers.contains(where: { content.hasPrefix($0) }) {
                        appendProtectedText(String(buffer[..<content.startIndex]), to: &output)
                        buffer = String(content)
                        reasoningSpanIsBlank = false
                        blankReasoningCallPending = true
                    } else if callOpeningMarkers.contains(where: { $0.hasPrefix(content) }) {
                        break scanLoop  // could still become a marker: wait for more
                    } else {
                        reasoningSpanIsBlank = false
                    }
                }
                if blankReasoningCallPending {
                    if buffer.range(of: close) == nil, buffer.utf8.count <= maximumBufferedByteCount
                    {
                        break scanLoop  // hold until the span closes or the stream ends
                    }
                    // Closed (or past the byte budget): ordinary reasoning after all.
                    blankReasoningCallPending = false
                }
                if let range = buffer.range(of: close) {
                    appendProtectedText(String(buffer[..<range.upperBound]), to: &output)
                    buffer = String(buffer[range.upperBound...])
                    context = .response
                    continue
                }
                releaseProtectedAllButSuffix(
                    longestSuffix(in: buffer, matchingPrefixOf: close), &output)
                break scanLoop

            case .codeFence(let character, let count):
                if let close = closingFenceEnd(
                    in: buffer, character: character, minimumCount: count)
                {
                    appendProtectedText(String(buffer[..<close]), to: &output)
                    buffer = String(buffer[close...])
                    context = .response
                    continue
                }
                releaseProtectedAllButSuffix(
                    closingFenceRetention(in: buffer, character: character), &output)
                break scanLoop

            case .codeSpan(let count):
                if let close = spanCloseEnd(in: buffer, count: count) {
                    appendProtectedText(String(buffer[..<close]), to: &output)
                    buffer = String(buffer[close...])
                    context = .response
                    continue
                }
                releaseProtectedAllButSuffix(
                    trailingRunLength(in: buffer, character: "`"), &output)
                break scanLoop

            case .jsonValue:
                switch jsonPrefixScanner.scan(buffer) {
                case .complete(let byteCount):
                    let end = buffer.utf8.index(buffer.utf8.startIndex, offsetBy: byteCount)
                    let value = String(buffer[..<end])
                    if value.utf8.count > maximumBufferedByteCount {
                        appendProtectedText(value, to: &output)
                    } else {
                        appendJSONData(value, to: &output)
                    }
                    buffer = String(buffer[end...])
                    context = .response
                    continue
                case .invalid:
                    // Not a JSON value after all; release the opener as text.
                    appendText(String(buffer[buffer.startIndex ... buffer.startIndex]), to: &output)
                    buffer.removeFirst()
                    context = .response
                    continue
                case .depthLimit:
                    appendProtectedText(buffer, to: &output)
                    buffer.removeAll(keepingCapacity: true)
                    context = .opaqueUntilEOS
                    break scanLoop
                case .incomplete:
                    if buffer.utf8.count > maximumBufferedByteCount {
                        appendProtectedText(buffer, to: &output)
                        buffer.removeAll(keepingCapacity: true)
                        context = .opaqueUntilEOS
                    }
                    break scanLoop
                }

            case .opaqueUntilEOS:
                appendProtectedText(buffer, to: &output)
                buffer.removeAll(keepingCapacity: true)
                break scanLoop

            case .nativeFrame(let endMarker):
                // Only the bytes this call appended can complete the end
                // marker; scanning the whole frame on every chunk is
                // quadratic in its length. The call that opened the frame
                // scans it whole.
                let markerMayHaveArrived =
                    enteredNativeFrameThisCall
                    || ToolCallFrameScanner.marker(
                        endMarker, mayHaveArrivedIn: buffer, appendedByteCount: appendedByteCount)
                let frameEnd: String.Index? =
                    !markerMayHaveArrived
                    ? nil
                    : endMarker == ToolCallFrameScanner.endTag
                        ? ToolCallFrameScanner.frameEnd(in: buffer)
                        : buffer.range(of: endMarker).map(\.upperBound)
                if let frameEnd {
                    let raw = String(buffer[..<frameEnd])
                    buffer = String(buffer[frameEnd...])
                    context = .response
                    if raw.utf8.count > maximumBufferedByteCount {
                        previousSourceCharacter = raw.last
                        output.append(
                            .rejected(
                                rawText: raw, reason: .resourceLimitExceeded,
                                toolName: nil))
                    } else {
                        appendText(raw, to: &output)
                    }
                    continue
                }
                if buffer.utf8.count > maximumBufferedByteCount {
                    let raw = buffer
                    buffer.removeAll(keepingCapacity: true)
                    previousSourceCharacter = raw.last
                    output.append(
                        .rejected(
                            rawText: raw, reason: .resourceLimitExceeded,
                            toolName: nil))
                    context = .opaqueUntilEOS
                }
                break scanLoop

            case .nativeUntilEOS:
                if buffer.utf8.count > maximumBufferedByteCount {
                    let raw = buffer
                    buffer.removeAll(keepingCapacity: true)
                    previousSourceCharacter = raw.last
                    output.append(
                        .rejected(
                            rawText: raw, reason: .resourceLimitExceeded,
                            toolName: nil))
                    context = .opaqueUntilEOS
                }
                break scanLoop

            case .response:
                // A generic one-character construct (`[`, `{`, `"`, or a code
                // delimiter) must not win while that suffix may still grow
                // into a longer protocol marker split across token chunks.
                let retained = longestRetainedSuffix(in: buffer)
                if retained > 0 {
                    let retainedStart = buffer.index(buffer.endIndex, offsetBy: -retained)
                    if let match = earliestConstruct(in: buffer),
                        match.range.lowerBound >= retainedStart
                    {
                        if retainedStart != buffer.startIndex {
                            appendText(String(buffer[..<retainedStart]), to: &output)
                            buffer = String(buffer[retainedStart...])
                        }
                        break scanLoop
                    }
                }

                guard let match = earliestConstruct(in: buffer) else {
                    releaseAllButSuffix(longestRetainedSuffix(in: buffer), &output)
                    break scanLoop
                }

                if match.range.lowerBound != buffer.startIndex {
                    appendText(String(buffer[..<match.range.lowerBound]), to: &output)
                    buffer = String(buffer[match.range.lowerBound...])
                    continue
                }

                switch match.signal.kind {
                case .reasoning(let close):
                    appendProtectedText(match.signal.text, to: &output)
                    buffer.removeFirst(match.signal.text.count)
                    context = .reasoning(close: close)
                    reasoningSpanIsBlank = true

                case .nativeFrame(let endMarker):
                    // Keep the whole frame buffered; it is emitted verbatim
                    // once its structural close arrives.
                    context = .nativeFrame(endMarker: endMarker)
                    enteredNativeFrameThisCall = true

                case .nativeUntilEOS:
                    context = .nativeUntilEOS

                case .nativeInlineJSON:
                    guard let end = nativeInlineJSONEnd(in: buffer) else {
                        if buffer.utf8.count > maximumBufferedByteCount {
                            let raw = buffer
                            buffer.removeAll(keepingCapacity: true)
                            previousSourceCharacter = raw.last
                            output.append(
                                .rejected(
                                    rawText: raw, reason: .resourceLimitExceeded,
                                    toolName: nil))
                            context = .opaqueUntilEOS
                        }
                        break scanLoop
                    }
                    let raw = String(buffer[..<end])
                    buffer = String(buffer[end...])
                    if raw.utf8.count > maximumBufferedByteCount {
                        previousSourceCharacter = raw.last
                        output.append(
                            .rejected(
                                rawText: raw, reason: .resourceLimitExceeded,
                                toolName: nil))
                    } else {
                        appendText(raw, to: &output)
                    }

                case .opaqueJSONValue:
                    // A quote after a word or measurement is punctuation,
                    // including inch marks and German-style closing quotes.
                    if buffer.first == "\"", let previousSourceCharacter,
                        previousSourceCharacter.isLetter || previousSourceCharacter.isNumber
                    {
                        appendText(String(buffer.removeFirst()), to: &output)
                    } else {
                        jsonPrefixScanner = JSONPrefixScanner()
                        context = .jsonValue
                    }

                case .codeBacktick:
                    let run = backtickRun(in: buffer)
                    guard run.terminated else { break scanLoop }
                    let isFence = run.count >= 3 && isLineStart(buffer.startIndex, in: buffer)
                    appendProtectedText(String(buffer[..<run.end]), to: &output)
                    buffer = String(buffer[run.end...])
                    context =
                        isFence
                        ? .codeFence(character: "`", count: run.count)
                        : .codeSpan(count: run.count)

                case .codeTilde:
                    let run = tildeRun(in: buffer)
                    guard run.terminated else { break scanLoop }
                    if run.count >= 3, isLineStart(buffer.startIndex, in: buffer) {
                        appendProtectedText(String(buffer[..<run.end]), to: &output)
                        buffer = String(buffer[run.end...])
                        context = .codeFence(character: "~", count: run.count)
                    } else {
                        appendText(String(buffer[..<run.end]), to: &output)
                        buffer = String(buffer[run.end...])
                    }

                case .explicit(let explicitKind):
                    switch candidateExtent(for: explicitKind, in: buffer) {
                    case .complete(let end):
                        let raw = String(buffer[..<end])
                        buffer = String(buffer[end...])
                        previousSourceCharacter = raw.last
                        if raw.utf8.count > maximumBufferedByteCount {
                            output.append(
                                .rejected(
                                    rawText: raw, reason: .resourceLimitExceeded,
                                    toolName: extractToolName(from: raw, kind: explicitKind)))
                        } else if let call = recoverExplicit(
                            raw, as: explicitKind, allowMissingOuterEnd: false)
                        {
                            recordEvent(
                                for: call, kind: match.signal.kind,
                                repair: explicitKind == .dsmlInvoke
                                    ? .missingOuterOpen : .alternateDialect,
                                wasIncompleteAtEOS: false)
                            output.append(.toolCall(call, rawText: raw))
                        } else {
                            output.append(rejection(for: raw, kind: explicitKind, atEOS: false))
                        }
                    case .needMore:
                        if buffer.utf8.count > maximumBufferedByteCount {
                            let raw = buffer
                            buffer.removeAll(keepingCapacity: true)
                            previousSourceCharacter = raw.last
                            output.append(
                                .rejected(
                                    rawText: raw, reason: .resourceLimitExceeded,
                                    toolName: extractToolName(from: raw, kind: explicitKind)))
                            context = .opaqueUntilEOS
                        } else {
                            pendingCandidate =
                                explicitKind == .dsmlInvoke
                                    && buffer.contains(DeepSeekV4ToolCallParser.invokeClose)
                                ? .dsmlInvokeTail : .explicit(explicitKind)
                            break scanLoop
                        }
                    case .malformed(let consumed):
                        let raw = String(buffer[..<consumed])
                        buffer = String(buffer[consumed...])
                        previousSourceCharacter = raw.last
                        output.append(rejection(for: raw, kind: explicitKind, atEOS: false))
                    }

                case .declaredArgs(let name):
                    switch markerlessCandidateExtent(in: buffer) {
                    case .complete(let end):
                        let raw = String(buffer[..<end])
                        buffer = String(buffer[end...])
                        previousSourceCharacter = raw.last
                        if raw.utf8.count > maximumBufferedByteCount {
                            appendProtectedText(raw, to: &output)
                        } else if let call = recoverDeclaredArgs(raw, name: name) {
                            recordEvent(
                                for: call, kind: match.signal.kind,
                                repair: .alternateDialect, wasIncompleteAtEOS: false)
                            output.append(.toolCall(call, rawText: raw))
                        } else {
                            // Ambiguous markerless rehearsal: remain response text.
                            appendText(raw, to: &output)
                        }
                    case .needMore:
                        if buffer.utf8.count > maximumBufferedByteCount {
                            appendProtectedText(buffer, to: &output)
                            buffer.removeAll(keepingCapacity: true)
                            context = .opaqueUntilEOS
                        } else {
                            pendingCandidate = .declaredArgs(name: name)
                        }
                        break scanLoop
                    }

                case .nativeNamedJSON:
                    switch namedJSONScanner?.scan(buffer[...]) {
                    case .complete(_, let arguments):
                        // Released whole so the native parser sees the entire call.
                        let raw = String(buffer[..<arguments.endIndex])
                        buffer = String(buffer[arguments.endIndex...])
                        if raw.utf8.count > maximumBufferedByteCount {
                            appendProtectedText(raw, to: &output)
                        } else {
                            appendText(raw, to: &output)
                        }
                    case .openArguments:
                        if buffer.utf8.count > maximumBufferedByteCount {
                            appendProtectedText(buffer, to: &output)
                            buffer.removeAll(keepingCapacity: true)
                            context = .opaqueUntilEOS
                        } else {
                            pendingCandidate = .nativeNamedJSON
                        }
                        break scanLoop
                    case .prefix, .mismatch, nil:
                        // Not a call after all; the name is text and what
                        // follows is lexed on its own.
                        appendText(String(buffer[match.range]), to: &output)
                        buffer = String(buffer[match.range.upperBound...])
                    }
                }
            }
        }

        return output
    }

    /// Finish the recovery stream.
    ///
    /// A missing outer end marker may be repaired at EOS under the permissive
    /// policy when its inner payload is structurally complete. Under the
    /// conservative policy an explicit but incomplete attempt is rejected.
    /// Unterminated reasoning, code, and JSON-data spans flush as protected
    /// response text. Native frames alone remain the native parser's own
    /// end-of-stream responsibility.
    mutating func finish() -> [Output] {
        if blankReasoningCallPending, case .reasoning = context {
            blankReasoningCallPending = false
            context = .response
        }
        var output = process("")
        guard !buffer.isEmpty else {
            // `ToolCallProcessor` supports reuse after EOS. A native opening
            // marker delivered immediately before EOS must not leave recovery
            // shielding every subsequent generation.
            context = .response
            reasoningSpanIsBlank = false
            blankReasoningCallPending = false
            previousSourceCharacter = nil
            return output
        }

        defer {
            buffer.removeAll(keepingCapacity: true)
            context = .response
            reasoningSpanIsBlank = false
            blankReasoningCallPending = false
            previousSourceCharacter = nil
            pendingCandidate = nil
        }

        guard context == .response,
            let match = earliestConstruct(in: buffer),
            match.range.lowerBound == buffer.startIndex
        else {
            switch context {
            case .reasoning, .codeFence, .codeSpan, .jsonValue, .opaqueUntilEOS:
                appendProtectedText(buffer, to: &output)
            case .response, .nativeFrame, .nativeUntilEOS:
                appendText(buffer, to: &output)
            }
            return output
        }

        switch match.signal.kind {
        case .explicit(let explicitKind):
            let allowMissingOuterEnd = policy == .permissive
            if let call = recoverExplicit(
                buffer, as: explicitKind, allowMissingOuterEnd: allowMissingOuterEnd)
            {
                let repair: ToolCallRecoveryEvent.Repair =
                    explicitKind == .dsmlInvoke
                    ? .missingOuterOpen
                    : allowMissingOuterEnd ? .missingOuterClose : .alternateDialect
                recordEvent(
                    for: call, kind: match.signal.kind, repair: repair, wasIncompleteAtEOS: true)
                output.append(.toolCall(call, rawText: buffer))
                previousSourceCharacter = buffer.last
            } else {
                previousSourceCharacter = buffer.last
                output.append(rejection(for: buffer, kind: explicitKind, atEOS: true))
            }
        case .declaredArgs(let name):
            if let call = recoverDeclaredArgs(buffer, name: name) {
                recordEvent(
                    for: call, kind: match.signal.kind,
                    repair: .alternateDialect, wasIncompleteAtEOS: true)
                output.append(.toolCall(call, rawText: buffer))
                previousSourceCharacter = buffer.last
            } else {
                appendText(buffer, to: &output)
            }
        default:
            appendText(buffer, to: &output)
        }
        return output
    }

    /// Retry a complete payload rejected by the selected native parser.
    mutating func recoverCompletePayload(_ raw: String) -> ToolCall? {
        recoverCompletePayload(raw, atEOS: false)
    }

    /// Retry each EOS-delimited native segment independently. This primarily
    /// heals Mistral's observed `[TOOL_CALLS]name{json}` variant.
    mutating func recoverEOSPayloads(_ raw: String) -> [ToolCall] {
        guard policy != .disabled else { return [] }
        if let firstMarker = raw.range(of: "[TOOL_CALLS]") {
            // Only text that actually followed a `[TOOL_CALLS]` marker may be
            // re-framed as a Mistral call. Re-prefixing the prose before the
            // first marker would fabricate a frame the model never emitted
            // and could promote plain response text shaped like `name{json}`.
            let framed = raw[firstMarker.lowerBound...]
            return framed.components(separatedBy: "[TOOL_CALLS]").compactMap { segment in
                guard !segment.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    return nil
                }
                let recovered = recoverExplicit(
                    "[TOOL_CALLS]" + segment, as: .mistral,
                    allowMissingOuterEnd: policy == .permissive)
                if let recovered {
                    recordEvent(
                        for: recovered, kind: .explicit(.mistral),
                        repair: .alternateDialect, wasIncompleteAtEOS: true)
                }
                return recovered
            }
        }
        return recoverCompletePayload(raw, atEOS: true).map { [$0] } ?? []
    }

    private mutating func recoverCompletePayload(_ raw: String, atEOS: Bool) -> ToolCall? {
        guard policy != .disabled else { return nil }
        let allowMissingOuterEnd = policy == .permissive
        let candidates: [(String, ExplicitKind)] = [
            ("<tool_call>", .toolCallFrame),
            ("<|tool_call>", .gemma4),
            ("<function=", .qwenFunction),
            ("[TOOL_CALLS]", .mistral),
        ]
        for (marker, kind) in candidates where raw.contains(marker) {
            guard
                let call = recoverExplicit(
                    raw, as: kind, allowMissingOuterEnd: allowMissingOuterEnd)
            else { continue }
            recordEvent(
                for: call, kind: .explicit(kind),
                repair: .alternateDialect, wasIncompleteAtEOS: atEOS)
            return call
        }
        return nil
    }

    // MARK: - Construct scanning

    private func earliestConstruct(in text: String) -> (signal: Signal, range: Range<String.Index>)?
    {
        var earliest: (signal: Signal, range: Range<String.Index>)?
        for signal in signals {
            guard let range = text.range(of: signal.text) else { continue }
            if earliest == nil || range.lowerBound < earliest!.range.lowerBound {
                earliest = (signal, range)
            }
        }

        // A native `name\n{` opener is anchored on a declared name at a line
        // start. An earlier or equal signal keeps precedence: a frame or a
        // reasoning span that starts on the same line owns what follows.
        if let namedJSONScanner {
            var start = firstLineStart(in: text)
            while let lineStart = start, earliest.map({ lineStart < $0.range.lowerBound }) ?? true {
                switch namedJSONScanner.scan(text[lineStart...]) {
                case .complete(let name, _), .openArguments(let name):
                    let signal = Signal(text: String(name), kind: .nativeNamedJSON)
                    earliest = (signal, lineStart ..< name.endIndex)
                    start = nil
                case .prefix, .mismatch:
                    start = nextLineStart(after: lineStart, in: text)
                }
            }
        }

        // Markerless `name[ARGS]{...}` rehearsals carry no protocol marker,
        // so prose that merely mentions a declared call is indistinguishable
        // from an intended call. Promotion of this dialect is opt-in via the
        // permissive policy; the conservative default leaves it as text.
        guard policy == .permissive else { return earliest }

        var argsSearchStart = text.startIndex
        while argsSearchStart < text.endIndex,
            let args = text.range(of: "[ARGS]", range: argsSearchStart ..< text.endIndex)
        {
            let prefix = text[..<args.lowerBound]
            if let name = allowedToolNamesByLength.first(where: { prefix.hasSuffix($0) }) {
                let start = text.index(args.lowerBound, offsetBy: -name.count)
                if text[..<start].hasSuffix("[TOOL_CALLS]") {
                    argsSearchStart = args.upperBound
                    continue
                }
                let predecessor =
                    start == text.startIndex
                    ? previousSourceCharacter
                    : text[text.index(before: start)]
                if predecessor.map(isToolNameContinuation) == true {
                    argsSearchStart = args.upperBound
                    continue
                }
                let range = start ..< args.upperBound
                if earliest == nil || range.lowerBound < earliest!.range.lowerBound {
                    earliest = (
                        Signal(text: name + "[ARGS]", kind: .declaredArgs(name: name)), range
                    )
                }
                break
            }
            argsSearchStart = args.upperBound
        }
        return earliest
    }

    private func isToolNameContinuation(_ character: Character) -> Bool {
        character.isLetter || character.isNumber
            || character == "_" || character == "." || character == "-"
    }

    private mutating func appendText(_ text: String, to output: inout [Output]) {
        guard !text.isEmpty else { return }
        output.append(.text(text))
        previousSourceCharacter = text.last
    }

    private mutating func appendProtectedText(_ text: String, to output: inout [Output]) {
        guard !text.isEmpty else { return }
        output.append(.protectedText(text))
        previousSourceCharacter = text.last
    }

    /// Bare top-level JSON is eligible only when the selected parser declares
    /// it as native call syntax. For other dialects it is response data and
    /// must bypass native parsing, including protocol-shaped strings inside it.
    private mutating func appendJSONData(_ text: String, to output: inout [Output]) {
        if supportsBareJSON, text.first == "{" {
            appendText(text, to: &output)
        } else {
            appendProtectedText(text, to: &output)
        }
    }

    /// Release everything except a suffix that may still complete a signal or
    /// context boundary when the next token arrives.
    private mutating func releaseAllButSuffix(_ retained: Int, _ output: inout [Output]) {
        let releaseCount = buffer.count - retained
        guard releaseCount > 0 else { return }
        let split = buffer.index(buffer.startIndex, offsetBy: releaseCount)
        appendText(String(buffer[..<split]), to: &output)
        buffer = String(buffer[split...])
    }

    private mutating func releaseProtectedAllButSuffix(
        _ retained: Int, _ output: inout [Output]
    ) {
        let releaseCount = buffer.count - retained
        guard releaseCount > 0 else { return }
        let split = buffer.index(buffer.startIndex, offsetBy: releaseCount)
        appendProtectedText(String(buffer[..<split]), to: &output)
        buffer = String(buffer[split...])
    }

    private func longestRetainedSuffix(in text: String) -> Int {
        max(
            longestPotentialSignalSuffix(in: text),
            longestNamedJSONPrefix(in: text),
            trailingRunLength(in: text, character: "`"),
            trailingRunLength(in: text, character: "~"))
    }

    /// Keep a line-leading declared name, or a prefix of one, that may still
    /// receive its arguments object when the next token arrives.
    private func longestNamedJSONPrefix(in text: String) -> Int {
        guard let namedJSONScanner else { return 0 }
        let bytes = text.utf8
        let window =
            bytes.index(
                bytes.endIndex, offsetBy: -namedJSONScanner.maximumPrefixLength,
                limitedBy: bytes.startIndex) ?? bytes.startIndex
        var start = beginsLine(window, in: text) ? window : nextLineStart(after: window, in: text)
        while let lineStart = start {
            if case .prefix = namedJSONScanner.scan(text[lineStart...]) {
                return text.distance(from: lineStart, to: text.endIndex)
            }
            start = nextLineStart(after: lineStart, in: text)
        }
        return 0
    }

    // MARK: - Line starts

    /// Whether `index` immediately follows a newline, or opens the stream.
    /// Unlike Markdown line starts, no indentation is tolerated.
    private func beginsLine(_ index: String.Index, in text: String) -> Bool {
        let bytes = text.utf8
        if index > bytes.startIndex { return bytes[bytes.index(before: index)] == 10 }
        guard let previous = previousSourceCharacter else { return true }
        return previous.utf8.last == 10
    }

    private func firstLineStart(in text: String) -> String.Index? {
        beginsLine(text.startIndex, in: text)
            ? text.startIndex : nextLineStart(after: text.startIndex, in: text)
    }

    private func nextLineStart(after index: String.Index, in text: String) -> String.Index? {
        let bytes = text.utf8
        return bytes[index...].firstIndex(of: 10).map { bytes.index(after: $0) }
    }

    /// Keep only a suffix that might become a signal when the next token arrives.
    private func longestPotentialSignalSuffix(in text: String) -> Int {
        guard let last = text.last, potentialPrefixEndCharacters.contains(last) else { return 0 }
        let upperBound = min(text.count, maximumPotentialSignalPrefixLength)
        guard upperBound > 0 else { return 0 }
        for length in stride(from: upperBound, through: 1, by: -1) {
            if potentialSignalPrefixes.contains(String(text.suffix(length))) {
                return length
            }
        }
        return 0
    }

    private func longestSuffix(in text: String, matchingPrefixOf marker: String) -> Int {
        let upperBound = min(text.count, marker.count - 1)
        guard upperBound > 0 else { return 0 }
        for length in stride(from: upperBound, through: 1, by: -1) {
            if text.suffix(length) == marker.prefix(length) { return length }
        }
        return 0
    }

    private func trailingRunLength(in text: String, character: Character) -> Int {
        var count = 0
        var index = text.endIndex
        while index > text.startIndex {
            let previous = text.index(before: index)
            guard text[previous] == character else { break }
            count += 1
            index = previous
        }
        return count
    }

    // MARK: - Code contexts

    private func backtickRun(in text: String) -> (count: Int, end: String.Index, terminated: Bool) {
        runLength(of: "`", in: text)
    }

    private func tildeRun(in text: String) -> (count: Int, end: String.Index, terminated: Bool) {
        runLength(of: "~", in: text)
    }

    /// Length of the marker run at the start of `text`. A run that reaches the
    /// end of the buffer is not terminated: the next chunk may extend it, and
    /// CommonMark open/close semantics depend on the exact run length.
    private func runLength(
        of character: Character, in text: String
    ) -> (count: Int, end: String.Index, terminated: Bool) {
        var index = text.startIndex
        while index < text.endIndex, text[index] == character {
            index = text.index(after: index)
        }
        return (text.distance(from: text.startIndex, to: index), index, index < text.endIndex)
    }

    /// Whether `index` begins a Markdown line: at most three spaces since the
    /// last newline (or since the start of the stream across chunks).
    private func isLineStart(_ index: String.Index, in text: String) -> Bool {
        var spaces = 0
        var current = index
        while current > text.startIndex {
            let previous = text.index(before: current)
            let character = text[previous]
            if character == "\n" { return spaces <= 3 }
            guard character == " " else { return false }
            spaces += 1
            current = previous
        }
        guard spaces <= 3 else { return false }
        guard let previous = previousSourceCharacter else { return true }
        // A preceding newline starts a line; preceding spaces may continue the
        // indentation of one (over-gating into code is the safe direction).
        return previous == "\n" || previous == " "
    }

    /// The end of a closing fence: a line starting with a run of `character`
    /// at least as long as the opening run.
    private func closingFenceEnd(
        in text: String, character: Character, minimumCount: Int
    ) -> String.Index? {
        var lineStart = text.startIndex
        while lineStart < text.endIndex {
            if isLineStart(lineStart, in: text) {
                var index = lineStart
                var spaces = 0
                while index < text.endIndex, text[index] == " " {
                    spaces += 1
                    index = text.index(after: index)
                }
                if spaces <= 3, index < text.endIndex, text[index] == character {
                    var runEnd = index
                    while runEnd < text.endIndex, text[runEnd] == character {
                        runEnd = text.index(after: runEnd)
                    }
                    let count = text.distance(from: index, to: runEnd)
                    if count >= minimumCount {
                        // A run touching the buffer end may still grow; wait.
                        guard runEnd < text.endIndex else { return nil }
                        return runEnd
                    }
                }
            }
            guard let newline = text.range(of: "\n", range: lineStart ..< text.endIndex)
            else { return nil }
            lineStart = newline.upperBound
        }
        return nil
    }

    /// Retention for a suffix that may become a closing fence line: optional
    /// indentation followed by a (possibly still growing) run of the fence
    /// character at a line start.
    private func closingFenceRetention(in text: String, character: Character) -> Int {
        let lineStart: String.Index
        if let newline = text.range(of: "\n", options: .backwards) {
            lineStart = newline.upperBound
        } else {
            guard isLineStart(text.startIndex, in: text) else { return 0 }
            lineStart = text.startIndex
        }
        var index = lineStart
        var spaces = 0
        while index < text.endIndex, text[index] == " " {
            spaces += 1
            index = text.index(after: index)
        }
        guard spaces <= 3 else { return 0 }
        while index < text.endIndex, text[index] == character {
            index = text.index(after: index)
        }
        guard index == text.endIndex else { return 0 }
        return text.distance(from: lineStart, to: text.endIndex)
    }

    /// The end of the backtick run that closes an inline code span. CommonMark
    /// requires the closing run to have exactly the opening run's length.
    private func spanCloseEnd(in text: String, count: Int) -> String.Index? {
        var index = text.startIndex
        while index < text.endIndex {
            guard text[index] == "`" else {
                index = text.index(after: index)
                continue
            }
            var runEnd = index
            while runEnd < text.endIndex, text[runEnd] == "`" {
                runEnd = text.index(after: runEnd)
            }
            // A run touching the buffer end may still grow; wait.
            guard runEnd < text.endIndex else { return nil }
            let length = text.distance(from: index, to: runEnd)
            if length == count { return runEnd }
            index = runEnd
        }
        return nil
    }

    // MARK: - Candidate extents

    private enum CandidateExtent {
        case complete(end: String.Index)
        case needMore
        /// The attempt is structurally impossible; `consumed` is the examined
        /// extent retained for a rejection diagnostic.
        case malformed(consumed: String.Index)
    }

    private func candidateExtent(for kind: ExplicitKind, in text: String) -> CandidateExtent {
        switch kind {
        case .qwenFunction:
            switch QwenXMLPayloadScanner.scan(text[...]) {
            case .complete(let payload):
                return .complete(end: payload.end)
            case .needMore:
                return .needMore
            case .malformed(let consumed):
                return .malformed(consumed: consumed)
            }

        case .toolCallFrame:
            var payloadStart = text.index(text.startIndex, offsetBy: "<tool_call>".count)
            while payloadStart < text.endIndex, text[payloadStart].isWhitespace {
                payloadStart = text.index(after: payloadStart)
            }
            guard payloadStart < text.endIndex else { return .needMore }

            if text[payloadStart] == "{" {
                // The frame closes only after a structurally balanced top-level
                // JSON payload: a literal `</tool_call>` inside a string
                // argument cannot end the candidate.
                let payloadAndSuffix = String(text[payloadStart...])
                guard let split = jsonScanner.splitLeadingObject(from: payloadAndSuffix) else {
                    return .needMore
                }
                var afterPayload = text.index(payloadStart, offsetBy: split.object.count)
                while afterPayload < text.endIndex, text[afterPayload].isWhitespace {
                    afterPayload = text.index(after: afterPayload)
                }
                guard afterPayload < text.endIndex else { return .needMore }
                if text[afterPayload...].hasPrefix("</tool_call>") {
                    return .complete(
                        end: text.index(afterPayload, offsetBy: "</tool_call>".count))
                }
                if let stray = text.range(
                    of: "</tool_call>", range: afterPayload ..< text.endIndex)
                {
                    return .malformed(consumed: stray.upperBound)
                }
                return .needMore
            }

            if text[payloadStart...].hasPrefix(QwenXMLPayloadScanner.functionOpen) {
                switch QwenXMLPayloadScanner.scan(text[payloadStart...]) {
                case .complete(let payload):
                    var afterPayload = payload.end
                    while afterPayload < text.endIndex, text[afterPayload].isWhitespace {
                        afterPayload = text.index(after: afterPayload)
                    }
                    guard afterPayload < text.endIndex else { return .needMore }
                    if text[afterPayload...].hasPrefix("</tool_call>") {
                        return .complete(
                            end: text.index(afterPayload, offsetBy: "</tool_call>".count))
                    }
                    if let stray = text.range(
                        of: "</tool_call>", range: afterPayload ..< text.endIndex)
                    {
                        return .malformed(consumed: stray.upperBound)
                    }
                    return .needMore
                case .needMore:
                    return .needMore
                case .malformed(let consumed):
                    return .malformed(consumed: consumed)
                }
            }

            // The payload may still be a split `<function=` prefix.
            if QwenXMLPayloadScanner.functionOpen.hasPrefix(String(text[payloadStart...])) {
                return .needMore
            }
            if let close = text.range(
                of: "</tool_call>", range: payloadStart ..< text.endIndex)
            {
                return .malformed(consumed: close.upperBound)
            }
            return .needMore

        case .gemma4:
            guard let brace = gemmaScanner.firstTopLevelIndex(of: "{", in: text[...]) else {
                if let close = text.range(of: "<tool_call|>") {
                    return .malformed(consumed: close.upperBound)
                }
                return .needMore
            }
            guard let braceEnd = gemmaScanner.endOfGroup(in: text[...], openedAt: brace)
            else {
                if let close = text.range(of: "<tool_call|>") {
                    return .malformed(consumed: close.upperBound)
                }
                return .needMore
            }
            guard
                let close = text.range(
                    of: "<tool_call|>", range: braceEnd ..< text.endIndex)
            else { return .needMore }
            return .complete(end: close.upperBound)

        case .mistral:
            guard let brace = text.firstIndex(of: "{") else { return .needMore }
            let tail = String(text[brace...])
            guard let split = jsonScanner.splitLeadingObject(from: tail) else { return .needMore }
            return .complete(end: text.index(brace, offsetBy: split.object.count))

        case .dsmlInvoke:
            let blockClose = dsmlParser.endTag ?? ""
            guard let close = text.range(of: DeepSeekV4ToolCallParser.invokeClose) else {
                if let stray = text.range(of: blockClose) {
                    return .malformed(consumed: stray.upperBound)
                }
                return .needMore
            }
            // One invoke is one candidate. The block close the model may still
            // write after it belongs to the call; another invoke starts the next.
            var afterClose = close.upperBound
            while afterClose < text.endIndex, text[afterClose].isWhitespace {
                afterClose = text.index(after: afterClose)
            }
            let rest = text[afterClose...]
            if rest.isEmpty || (blockClose.hasPrefix(rest) && rest.count < blockClose.count) {
                return .needMore
            }
            if rest.hasPrefix(blockClose) {
                return .complete(end: text.index(afterClose, offsetBy: blockClose.count))
            }
            return .complete(end: close.upperBound)
        }
    }

    /// Markerless `name[ARGS]{...}` rehearsals only ever produce text or a
    /// call — never a rejection — so their extent has no malformed case.
    private enum MarkerlessExtent {
        case complete(end: String.Index)
        case needMore
    }

    private func markerlessCandidateExtent(in text: String) -> MarkerlessExtent {
        guard let brace = text.firstIndex(of: "{") else { return .needMore }
        let tail = String(text[brace...])
        guard let split = jsonScanner.splitLeadingObject(from: tail) else { return .needMore }
        return .complete(end: text.index(brace, offsetBy: split.object.count))
    }

    private func nativeInlineJSONEnd(in text: String) -> String.Index? {
        guard let brace = text.firstIndex(of: "{") else { return nil }
        let json = String(text[brace...])
        guard let split = jsonScanner.splitLeadingObject(from: json) else { return nil }
        return text.index(brace, offsetBy: split.object.count)
    }

    // MARK: - Parsing

    private mutating func recordEvent(
        for call: ToolCall,
        kind: Kind,
        repair: ToolCallRecoveryEvent.Repair,
        wasIncompleteAtEOS: Bool
    ) {
        let dialect: ToolCallRecoveryEvent.Dialect
        switch kind {
        case .explicit(.toolCallFrame): dialect = .toolCallFrame
        case .explicit(.gemma4): dialect = .gemma4
        case .explicit(.qwenFunction): dialect = .qwenFunction
        case .explicit(.mistral): dialect = .mistral
        case .explicit(.dsmlInvoke): dialect = .dsmlInvoke
        case .declaredArgs: dialect = .declaredArgs
        case .nativeFrame, .nativeUntilEOS, .nativeInlineJSON, .nativeNamedJSON, .opaqueJSONValue,
            .reasoning, .codeBacktick, .codeTilde:
            return
        }
        events.append(
            ToolCallRecoveryEvent(
                toolName: call.function.name,
                callID: call.id,
                selectedFormat: primaryFormat,
                dialect: dialect,
                repair: repair,
                wasIncompleteAtEOS: wasIncompleteAtEOS))
    }

    private func recoverExplicit(
        _ raw: String,
        as kind: ExplicitKind,
        allowMissingOuterEnd: Bool
    ) -> ToolCall? {
        let call: ToolCall?
        switch kind {
        case .toolCallFrame:
            guard allowMissingOuterEnd || raw.contains("</tool_call>") else { return nil }
            call = framedParser.parse(content: raw, tools: tools)
        case .gemma4:
            guard allowMissingOuterEnd || raw.contains("<tool_call|>") else { return nil }
            call = gemmaParser.parse(content: raw, tools: tools)
        case .qwenFunction:
            call = parseStrictQwenFunction(raw, allowMissingFunctionClose: allowMissingOuterEnd)
        case .mistral:
            call = parseMistralStyle(raw)
        case .dsmlInvoke:
            // Exactly one invoke, as the candidate extent cuts it.
            let calls = dsmlParser.parseFrame(content: raw, tools: tools)
            call = calls.count == 1 ? calls[0] : nil
        }

        guard let call, allowedToolNames.contains(call.function.name) else { return nil }
        return call
    }

    private func recoverDeclaredArgs(_ raw: String, name: String) -> ToolCall? {
        guard raw.hasPrefix(name + "[ARGS]"),
            let call = parseMistralStyle(raw, expectedName: name)
        else { return nil }
        return call
    }

    /// Parse a bare `<function=...>` candidate with the shared structural
    /// scanner. The candidate must be canonical and fully consumed: every
    /// opened parameter must close, the function close is the structural close
    /// rather than the first textual one, and no arguments are fabricated for
    /// incomplete payloads.
    private func parseStrictQwenFunction(
        _ raw: String,
        allowMissingFunctionClose: Bool
    ) -> ToolCall? {
        QwenXMLPayloadScanner.parseCanonical(
            raw[...],
            tools: tools,
            allowMissingFunctionClose: allowMissingFunctionClose)
    }

    private func rejection(
        for raw: String,
        kind: ExplicitKind,
        atEOS: Bool
    ) -> Output {
        let name = extractToolName(from: raw, kind: kind)
        let reason: RejectedToolCall.Reason
        if atEOS {
            reason = .incompleteOutput
        } else if let name, !allowedToolNames.contains(name) {
            reason = .undeclaredTool
        } else {
            reason = .malformedSyntax
        }
        return .rejected(rawText: raw, reason: reason, toolName: name)
    }

    /// Best-effort function-name extraction for rejection diagnostics.
    private func extractToolName(from raw: String, kind: ExplicitKind) -> String? {
        switch kind {
        case .qwenFunction:
            return extractXMLFunctionName(from: raw)
        case .toolCallFrame:
            let payload = raw.dropFirst("<tool_call>".count)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if payload.hasPrefix("{"),
                let object = jsonScanner.splitLeadingObject(from: payload)?.object,
                let dictionary = tryParseJSON(object) as? [String: any Sendable]
            {
                return dictionary["name"] as? String
            }
            if payload.hasPrefix(QwenXMLPayloadScanner.functionOpen) {
                return extractXMLFunctionName(from: payload)
            }
            return nil
        case .gemma4:
            guard let callRange = raw.range(of: "call:") else { return nil }
            let remainder = raw[callRange.upperBound...]
            guard let brace = remainder.firstIndex(of: "{") else { return nil }
            let name = remainder[..<brace].trimmingCharacters(in: .whitespacesAndNewlines)
            return name.isEmpty ? nil : name
        case .mistral:
            var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.hasPrefix("[TOOL_CALLS]") {
                text.removeFirst("[TOOL_CALLS]".count)
                text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            guard
                let delimiter = text.range(of: "[ARGS]") ?? text.range(of: "{")
                    ?? text.range(of: "[CALL_ID]")
            else {
                return text.isEmpty ? nil : text
            }
            let name = text[..<delimiter.lowerBound]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return name.isEmpty ? nil : name
        case .dsmlInvoke:
            guard let open = raw.range(of: DeepSeekV4ToolCallParser.invokeOpen),
                let nameStart = raw.range(
                    of: "name=\"", range: open.upperBound ..< raw.endIndex)?.upperBound,
                let nameEnd = raw[nameStart...].firstIndex(of: "\"")
            else { return nil }
            let name = raw[nameStart ..< nameEnd]
            return name.isEmpty ? nil : String(name)
        }
    }

    private func extractXMLFunctionName(from text: String) -> String? {
        guard let openEnd = text.range(of: QwenXMLPayloadScanner.functionOpen)?.upperBound,
            let nameEnd = text[openEnd...].firstIndex(of: ">")
        else { return nil }
        let name = text[openEnd ..< nameEnd]
        return name.isEmpty || name.contains(where: \.isWhitespace) ? nil : String(name)
    }

    private func parseMistralStyle(_ raw: String, expectedName: String? = nil) -> ToolCall? {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("[TOOL_CALLS]") {
            text.removeFirst("[TOOL_CALLS]".count)
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        guard let brace = text.firstIndex(of: "{") else { return nil }
        var header = String(text[..<brace]).trimmingCharacters(in: .whitespacesAndNewlines)
        let argumentsText = String(text[brace...])
        var callID: String?

        if header.hasSuffix("[ARGS]") {
            header.removeLast("[ARGS]".count)
            header = header.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let idMarker = header.range(of: "[CALL_ID]") {
            let parsedID = header[idMarker.upperBound...]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            callID = parsedID.isEmpty ? nil : String(parsedID)
            header = String(header[..<idMarker.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        guard !header.isEmpty, expectedName.map({ $0 == header }) ?? true,
            allowedToolNames.contains(header),
            let arguments = tryParseJSON(argumentsText) as? [String: any Sendable]
        else { return nil }

        return ToolCall(
            function: .init(name: header, arguments: arguments),
            id: callID)
    }

}
