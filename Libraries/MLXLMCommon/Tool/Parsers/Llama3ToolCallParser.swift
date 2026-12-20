// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for Llama 3 tool calls.
/// Llama 3 often outputs inline JSON without standard start/end tags, or preceded by `<|python_tag|>`.
/// It may also output native python function calls like `get_weather(location="San Francisco")`.
public struct Llama3ToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = nil
    public let endTag: String? = nil
    public let supportsBareJSON = true

    public init() {}

    private struct LlamaFunction: Codable {
        let id: String?
        let name: String
        let parameters: [String: JSONValue]?
        let arguments: [String: JSONValue]?

        var callArguments: [String: JSONValue]? { parameters ?? arguments }
    }

    /// The arguments of `function`. An object with neither key is plain data unless it names a
    /// declared tool.
    private func arguments(
        of function: LlamaFunction, tools: [[String: any Sendable]]?
    ) -> [String: JSONValue]? {
        if let arguments = function.callArguments { return arguments }
        let declared = tools?.contains {
            (($0["function"] as? [String: any Sendable])?["name"] as? String) == function.name
        }
        return declared == true ? [:] : nil
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        var text = content

        // If it outputs python tag, strip it
        if let range = text.range(of: "<|python_tag|>") {
            text = String(text[range.upperBound...])
        }

        let jsonStr = text.trimmingCharacters(in: .whitespacesAndNewlines)

        // Try JSON format first
        if let data = jsonStr.data(using: .utf8),
            let llamaFunc = try? JSONDecoder().decode(LlamaFunction.self, from: data),
            let args = arguments(of: llamaFunc, tools: tools)
        {
            let function = ToolCall.Function(
                name: llamaFunc.name,
                arguments: args
            )
            return ToolCall(function: function, id: llamaFunc.id)
        }

        // Fallback to Pythonic format
        let pythonicParser = PythonicToolCallParser()
        return pythonicParser.parse(content: jsonStr, tools: tools)
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        var text = toolCallBuffer

        // If it outputs python tag, strip it
        if let range = text.range(of: "<|python_tag|>") {
            text = String(text[range.upperBound...])
        }

        let jsonStr = text.trimmingCharacters(in: .whitespacesAndNewlines)

        guard let data = jsonStr.data(using: .utf8) else {
            return []
        }

        // Try JSON list format
        if let list = try? JSONDecoder().decode([LlamaFunction].self, from: data),
            list.allSatisfy({ arguments(of: $0, tools: tools) != nil })
        {
            return list.map { llamaFunc in
                let function = ToolCall.Function(
                    name: llamaFunc.name,
                    arguments: arguments(of: llamaFunc, tools: tools) ?? [:]
                )
                return ToolCall(function: function, id: llamaFunc.id)
            }
        }

        // Try single JSON format
        if let llamaFunc = try? JSONDecoder().decode(LlamaFunction.self, from: data),
            let args = arguments(of: llamaFunc, tools: tools)
        {
            let function = ToolCall.Function(
                name: llamaFunc.name,
                arguments: args
            )
            return [ToolCall(function: function, id: llamaFunc.id)]
        }

        // Try Pythonic list like [func1(args), func2(args)] or single func1(args)
        let pythonicParser = PythonicToolCallParser()
        return pythonicParser.parseEOS(jsonStr, tools: tools)
    }
}
