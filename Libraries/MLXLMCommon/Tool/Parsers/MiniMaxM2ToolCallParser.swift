// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for MiniMax M2 format: <invoke name="f"><parameter name="k">v</parameter></invoke>
/// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tool_parsers/minimax_m2.py
public struct MiniMaxM2ToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = "<minimax:tool_call>"
    public let endTag: String? = "</minimax:tool_call>"

    public init() {}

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
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)

        return invokeContents(in: text).compactMap { parseInvoke($0, tools: tools) }
    }

    /// The text between `<invoke name=` and `</invoke>` of every call in a block.
    ///
    /// A value can quote the protocol, as when a file about tool calls is written, so tags inside
    /// a parameter are skipped. When a quoted `</parameter>` ends a value early, a closing tag is
    /// left over outside the calls. Such a block, and one cut off inside a call, yields nothing.
    private func invokeContents(in text: String) -> [String] {
        func hasClosingTag(_ text: Substring) -> Bool {
            text.contains("</invoke>") || text.contains("</parameter>")
        }

        var contents: [String] = []
        var rest = text[...]
        while let start = rest.range(of: "<invoke name=") {
            guard !hasClosingTag(rest[..<start.lowerBound]) else { return [] }
            var position = start.upperBound
            while true {
                guard let end = rest.range(of: "</invoke>", range: position ..< rest.endIndex)
                else { return [] }
                if let parameter = rest.range(
                    of: "<parameter name=", range: position ..< end.lowerBound),
                    let parameterEnd = rest.range(
                        of: "</parameter>", range: parameter.upperBound ..< rest.endIndex)
                {
                    position = parameterEnd.upperBound
                } else {
                    contents.append(String(rest[start.upperBound ..< end.lowerBound]))
                    rest = rest[end.upperBound...]
                    break
                }
            }
        }
        return hasClosingTag(rest) ? [] : contents
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        guard let startTag else { return parseCalls(content: toolCallBuffer, tools: tools) }
        return
            toolCallBuffer
            .components(separatedBy: startTag)
            .filter { !$0.isEmpty }
            .flatMap { parseCalls(content: $0, tools: tools) }
    }

    /// Parses the text between `<invoke name=` and `</invoke>`.
    private func parseInvoke(_ invokeContent: String, tools: [[String: any Sendable]]?)
        -> ToolCall?
    {
        // Extract function name (between name= and first >)
        guard let nameEnd = invokeContent.firstIndex(of: ">") else { return nil }
        let funcName = extractName(String(invokeContent[..<nameEnd]))

        guard !funcName.isEmpty else { return nil }

        // Get parameter config from tools schema
        let paramConfig = getParameterConfig(funcName: funcName, tools: tools)

        var arguments: [String: any Sendable] = [:]
        let paramSection = String(invokeContent[invokeContent.index(after: nameEnd)...])

        // Find all <parameter name=...>...</parameter> tags
        var searchRange = paramSection.startIndex ..< paramSection.endIndex
        while let paramStart = paramSection.range(of: "<parameter name=", range: searchRange) {
            // Find the parameter name
            guard
                let nameEnd = paramSection.range(
                    of: ">", range: paramStart.upperBound ..< paramSection.endIndex)
            else { break }

            let paramName = extractName(
                String(paramSection[paramStart.upperBound ..< nameEnd.lowerBound]))

            // Find </parameter>
            guard
                let paramEnd = paramSection.range(
                    of: "</parameter>", range: nameEnd.upperBound ..< paramSection.endIndex)
            else { break }

            var paramValue = String(paramSection[nameEnd.upperBound ..< paramEnd.lowerBound])

            // Trim leading/trailing whitespace and newlines (matching Python behavior)
            paramValue = paramValue.trimmingCharacters(in: .whitespaces)
            if paramValue.hasPrefix("\n") {
                paramValue = String(paramValue.dropFirst())
            }
            if paramValue.hasSuffix("\n") {
                paramValue = String(paramValue.dropLast())
            }

            // Get types from schema for this parameter
            let paramSchema = paramConfig[paramName] as? [String: any Sendable]
            arguments[paramName] =
                ToolArgumentNormalization.normalize(
                    .string(paramValue), schema: paramSchema
                ).sendableValue

            searchRange = paramEnd.upperBound ..< paramSection.endIndex
        }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }
}
