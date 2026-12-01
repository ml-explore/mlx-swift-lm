// Copyright © 2026 Apple Inc.

import Foundation

/// Parser for DeepSeek-V4's DSML tool-call format.
///
/// ```
/// <｜DSML｜tool_calls>
/// <｜DSML｜invoke name="get_weather">
/// <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
/// <｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
/// </｜DSML｜invoke>
/// </｜DSML｜tool_calls>
/// ```
///
/// The markers are DeepSeek's own, from `encoding/encoding_dsv4.py` in
/// deepseek-ai/DeepSeek-V4-Flash (revision 60d8d70770c6776ff598c94bb586a859a38244f1):
/// `dsml_token = "｜DSML｜"` (U+FF5C on both sides, token 128825 in that
/// checkpoint's `tokenizer.json`), the `tool_calls` block, and the `invoke` and
/// `parameter` elements. A `string="true"` value is the raw string; any other
/// value is JSON, as `decode_dsml_to_arguments` there reads it.
///
/// One block can hold several calls, so ``parseFrame(content:tools:)`` returns
/// them all. Like the ATEM parser this scans only the structural tags: a
/// parameter value may contain unescaped, multi-line text.
public struct DeepSeekV4ToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = "<｜DSML｜tool_calls>"
    public let endTag: String? = "</｜DSML｜tool_calls>"

    static let invokeOpen = "<｜DSML｜invoke"
    static let invokeClose = "</｜DSML｜invoke>"
    static let parameterOpen = "<｜DSML｜parameter"
    static let parameterClose = "</｜DSML｜parameter>"

    public init() {}

    /// The first call of the block. Use ``parseFrame(content:tools:)`` for all of them.
    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        parseFrame(content: content, tools: tools).first
    }

    /// Every call in one block, or none when any part of it is malformed.
    ///
    /// The block markers are optional, so a run of `invoke` elements whose
    /// opening block marker the model left out parses too. Text other than
    /// whitespace between elements makes the block malformed: executing some
    /// calls of a block that is not well formed would act on half an intent.
    ///
    /// As in DeepSeek's `parse_tool_calls`, an `invoke` closes only where its next
    /// parameter would start, so a string value may contain the closing tag. A
    /// truncated `invoke`, one that ends before its closing tag, rejects the whole
    /// block, as the reference raises on it.
    public func parseFrame(content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        var body = content[...]
        if let startTag, let start = body.range(of: startTag) {
            guard body[..<start.lowerBound].allSatisfy(\.isWhitespace) else { return [] }
            body = body[start.upperBound...]
        }
        if let endTag, let end = body.range(of: endTag) {
            guard body[end.upperBound...].allSatisfy(\.isWhitespace) else { return [] }
            body = body[..<end.lowerBound]
        }

        var calls: [ToolCall] = []
        while let start = structuralTag(Self.invokeOpen, in: body) {
            guard body[..<start.lowerBound].allSatisfy(\.isWhitespace),
                let tagEnd = body[start.lowerBound...].firstIndex(of: ">"),
                let name = quotedAttribute("name", in: body[start.lowerBound ... tagEnd]),
                !name.isEmpty,
                let invoke = parseParameters(
                    body[body.index(after: tagEnd)...], functionName: name, tools: tools)
            else { return [] }
            calls.append(ToolCall(function: .init(name: name, arguments: invoke.arguments)))
            body = invoke.rest
        }
        guard body.allSatisfy(\.isWhitespace) else { return [] }
        return calls
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        guard let startTag else { return [] }
        return toolCallBuffer.components(separatedBy: startTag)
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .flatMap { parseFrame(content: startTag + $0, tools: tools) }
    }

    // MARK: - Parameters

    /// The parameters of one `invoke` and the text after its closing tag, or `nil`
    /// when the `invoke` is malformed or ends before its closing tag.
    private func parseParameters(
        _ section: Substring, functionName: String, tools: [[String: any Sendable]]?
    ) -> (arguments: [String: any Sendable], rest: Substring)? {
        let schema = getParameterConfig(funcName: functionName, tools: tools)
        var arguments: [String: any Sendable] = [:]
        var remaining = section
        while true {
            remaining = remaining.drop(while: \.isWhitespace)
            if remaining.hasPrefix(Self.invokeClose) {
                return (arguments, remaining.dropFirst(Self.invokeClose.count))
            }
            guard let start = structuralTag(Self.parameterOpen, in: remaining),
                start.lowerBound == remaining.startIndex,
                let tagEnd = remaining[start.lowerBound...].firstIndex(of: ">"),
                let close = remaining.range(
                    of: Self.parameterClose,
                    range: remaining.index(after: tagEnd) ..< remaining.endIndex)
            else { return nil }

            let openTag = remaining[start.lowerBound ... tagEnd]
            // DeepSeek's encoder rejects a repeated parameter name.
            guard let name = quotedAttribute("name", in: openTag), !name.isEmpty,
                arguments[name] == nil
            else { return nil }

            let raw = String(remaining[remaining.index(after: tagEnd) ..< close.lowerBound])
            arguments[name] = value(
                raw, isString: quotedAttribute("string", in: openTag),
                schema: schema[name] as? [String: any Sendable])
            remaining = remaining[close.upperBound...]
        }
    }

    private func value(
        _ raw: String, isString: String?, schema: [String: any Sendable]?
    ) -> any Sendable {
        switch isString {
        case "true"?:
            return raw
        case "false"?:
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = trimmed.data(using: .utf8),
                let object = try? JSONSerialization.jsonObject(
                    with: data, options: [.fragmentsAllowed])
            {
                return asSendable(object)
            }
            // Not JSON after all: read it by the declared type, as other dialects do.
            return ToolArgumentNormalization.normalize(.string(trimmed), schema: schema)
                .sendableValue
        default:
            // The attribute is missing or unknown; the schema decides.
            return ToolArgumentNormalization.normalize(.string(raw), schema: schema)
                .sendableValue
        }
    }

    // MARK: - Structural scanning

    /// `prefix` where it begins a tag, so `<｜DSML｜invokes` does not match `<｜DSML｜invoke`.
    private func structuralTag(_ prefix: String, in text: Substring) -> Range<String.Index>? {
        var searchStart = text.startIndex
        while let candidate = text.range(of: prefix, range: searchStart ..< text.endIndex) {
            let boundary = candidate.upperBound
            if boundary == text.endIndex || text[boundary].isWhitespace || text[boundary] == ">" {
                return candidate
            }
            searchStart = candidate.upperBound
        }
        return nil
    }

    private func quotedAttribute(_ name: String, in tag: Substring) -> String? {
        let needle = name + "="
        var searchStart = tag.startIndex
        while let attribute = tag.range(of: needle, range: searchStart ..< tag.endIndex) {
            let hasBoundary =
                attribute.lowerBound == tag.startIndex
                || tag[tag.index(before: attribute.lowerBound)].isWhitespace
            guard hasBoundary else {
                searchStart = attribute.upperBound
                continue
            }
            let valueStart = attribute.upperBound
            guard valueStart < tag.endIndex else { return nil }
            let quote = tag[valueStart]
            guard quote == "\"" || quote == "'" else { return nil }
            let contentStart = tag.index(after: valueStart)
            guard let contentEnd = tag[contentStart...].firstIndex(of: quote) else { return nil }
            return String(tag[contentStart ..< contentEnd])
        }
        return nil
    }
}
