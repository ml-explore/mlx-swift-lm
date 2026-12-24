// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for Kimi K2 format: functions.name:0<|tool_call_argument_begin|>{JSON}
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/kimi_k2.py
public struct KimiK2ToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = "<|tool_calls_section_begin|>"
    public let endTag: String? = "<|tool_calls_section_end|>"

    public init() {}

    private static let callBegin = "<|tool_call_begin|>"
    private static let callEnd = "<|tool_call_end|>"

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        parseCalls(content: content, tools: tools).first
    }

    public func parseCalls(content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        // Strip outer tags if present
        var text = content
        if let start = startTag {
            text = text.replacingOccurrences(of: start, with: "")
        }
        if let end = endTag {
            text = text.replacingOccurrences(of: end, with: "")
        }

        // The section lists each call between its own begin and end markers.
        var calls: [ToolCall] = []
        var foundCall = false
        var searchRange = text.startIndex ..< text.endIndex
        while let begin = text.range(of: Self.callBegin, range: searchRange),
            let end = text.range(of: Self.callEnd, range: begin.upperBound ..< text.endIndex)
        {
            foundCall = true
            // One call that cannot be read rejects the section, as in the reference,
            // instead of running the others without it.
            guard let call = parseSingle(String(text[begin.upperBound ..< end.lowerBound])) else {
                return []
            }
            calls.append(call)
            searchRange = end.upperBound ..< text.endIndex
        }
        if foundCall {
            // A later call without its end marker was cut off, so the section is unreadable too.
            return text.range(of: Self.callBegin, range: searchRange) == nil ? calls : []
        }

        // A call without its own markers is the whole text.
        text = text.replacingOccurrences(of: Self.callBegin, with: "")
        text = text.replacingOccurrences(of: Self.callEnd, with: "")
        return parseSingle(text).map { [$0] } ?? []
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        guard let startTag else { return parseCalls(content: toolCallBuffer, tools: tools) }
        return
            toolCallBuffer
            .components(separatedBy: startTag)
            .filter { !$0.isEmpty }
            .flatMap { parseCalls(content: $0, tools: tools) }
    }

    /// Parses one call: `functions.name:0<|tool_call_argument_begin|>{JSON}`.
    private func parseSingle(_ call: String) -> ToolCall? {
        let text = call.trimmingCharacters(in: .whitespacesAndNewlines)

        // Pattern: (.+):\d+\s*<|tool_call_argument_begin|>
        // Find the function name (before :N<|tool_call_argument_begin|>)
        guard let argBeginRange = text.range(of: "<|tool_call_argument_begin|>") else { return nil }

        let beforeArgBegin = String(text[..<argBeginRange.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Find the last colon followed by a number
        guard let lastColonIdx = beforeArgBegin.lastIndex(of: ":") else { return nil }

        var funcName = String(beforeArgBegin[..<lastColonIdx])
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Strip "functions." prefix if present
        if funcName.hasPrefix("functions.") {
            funcName = String(funcName.dropFirst("functions.".count))
        } else if let dotIdx = funcName.firstIndex(of: ".") {
            // Also handle other prefixes like "tools."
            funcName = String(funcName[funcName.index(after: dotIdx)...])
        }

        guard !funcName.isEmpty else { return nil }

        // Extract arguments JSON (everything after <|tool_call_argument_begin|>)
        let argsStr = String(text[argBeginRange.upperBound...])
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Deserialize the JSON arguments
        guard let arguments = tryParseJSON(argsStr) as? [String: any Sendable] else {
            return nil
        }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }
}
