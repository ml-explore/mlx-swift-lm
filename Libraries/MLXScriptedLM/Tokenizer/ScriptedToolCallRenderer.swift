// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// Renders a tool call as the text a model family emits, so the library's parser for that
/// ``ToolCallFormat`` reads it back.
///
/// Keys are sorted and values are canonical JSON, so the same call always renders the same
/// text. Templates use this for `tool_calls` in history, and transcripts use it for the
/// scripted call, so the history `ChatSession` renders matches the tokens the model emitted.
///
/// Supported: ``ToolCallFormat/json``, ``ToolCallFormat/xmlFunction``,
/// ``ToolCallFormat/qwen35`` (rendered as `xmlFunction`), ``ToolCallFormat/gemma4``, and
/// ``ToolCallFormat/mistral``.
/// Protocol formats such as Harmony need their own template, not a renderer.
public struct ScriptedToolCallRenderer: Sendable, Equatable {
    public let format: ToolCallFormat

    public static let supportedFormats: [ToolCallFormat] = [
        .json, .xmlFunction, .qwen35, .gemma4, .mistral,
    ]

    /// The tags the format's parser reads, taken from `ToolCallFormat.createParser()`.
    let startTag: String
    let endTag: String?
    /// Gemma 4's string delimiter, `<|"|>`.
    let escapeMarker: String?

    /// Mistral's separator between the name and the arguments. Its parser does not expose it.
    static let mistralArguments = "[ARGS]"

    /// Returns `nil` for a format without a renderer.
    public init?(format: ToolCallFormat) {
        let parser = format.createParser()
        guard Self.supportedFormats.contains(format), let startTag = parser.startTag else {
            return nil
        }
        self.format = format
        self.startTag = startTag
        self.endTag = parser.endTag
        self.escapeMarker = (parser as? GemmaFunctionParser)?.escapeMarker
    }

    /// The tags the format's parser looks for. Real tokenizers make these single tokens.
    public var specialTokens: [String] {
        [startTag, endTag, escapeMarker].compactMap { $0 }
            + (format == .mistral ? [Self.mistralArguments] : [])
    }

    public func render(_ call: ToolCall) throws -> String {
        try render(
            name: call.function.name, arguments: call.function.arguments.mapValues(\.anyValue))
    }

    /// Renders from the `function` entry of a template's `tool_calls` message field.
    public func render(function: [String: any Sendable]) throws -> String {
        guard let name = function["name"] as? String else {
            throw ScriptedTemplateError.invalidJSON(String(describing: function))
        }
        let arguments = function["arguments"] as? [String: any Sendable] ?? [:]
        return try render(name: name, arguments: arguments.mapValues { $0 as Any })
    }

    public func render(name: String, arguments: [String: Any]) throws -> String {
        let keys = arguments.keys.sorted()
        switch format {
        case .gemma4:
            let fields = try keys.map { key in
                "\(key):\(try gemma4(arguments[key]!))"
            }
            return "\(startTag)call:\(name){\(fields.joined(separator: ","))}\(endTag ?? "")"

        case .mistral:
            return "\(startTag)\(name)\(Self.mistralArguments)\(try Self.json(arguments))"

        case .xmlFunction, .qwen35:
            var text = "\(startTag)\n<function=\(name)>\n"
            for key in keys {
                let value = arguments[key]!
                let valueText = try value as? String ?? Self.json(value)
                text += "<parameter=\(key)>\n\(valueText)\n</parameter>\n"
            }
            return text + "</function>\n\(endTag ?? "")"

        default:
            let payload =
                "{\"name\":\(try Self.json(name)),\"arguments\":\(try Self.json(arguments))}"
            return "\(startTag)\n\(payload)\n\(endTag ?? "")"
        }
    }

    /// A Gemma 4 value: strings between `<|"|>` and unquoted keys, at every level.
    func gemma4(_ value: Any) throws -> String {
        switch value {
        case let string as String:
            let escape = escapeMarker ?? ""
            return escape + string + escape
        case let object as [String: Any]:
            let fields = try object.keys.sorted().map { "\($0):\(try gemma4(object[$0]!))" }
            return "{\(fields.joined(separator: ","))}"
        case let array as [Any]:
            return "[\(try array.map(gemma4).joined(separator: ","))]"
        default:
            return try Self.json(value)
        }
    }

    /// Canonical JSON for an argument value or object: sorted keys, scalars allowed.
    static func json(_ value: Any) throws -> String {
        let data = try JSONSerialization.data(
            withJSONObject: value,
            options: [.sortedKeys, .withoutEscapingSlashes, .fragmentsAllowed])
        return String(decoding: data, as: UTF8.self)
    }
}
