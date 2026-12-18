// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// A minimal one-marker-per-role template for mechanics tests. Not a real model family:
/// prompts stay short and segment assertions stay readable.
///
/// ```
/// <|tools|>[...]<|end|>          only when tools are present
/// <|system|>...<|end|>
/// <|user|>...<|end|>
/// <|assistant|>...<|tool_call|>{...}<|end|>
/// <|tool|>...<|end|>
/// <|assistant|>                  generation prompt
/// ```
///
/// An assistant turn ends with `<|end|>`, which is also the default EOS. So the prompt
/// for one turn plus the generated tokens (including EOS) is a prefix of the next
/// turn's rendering.
///
/// Tool calls render as canonical JSON (sorted keys) after `<|tool_call|>`, which no
/// library parser reads. Set `toolCallFormat` to render them as that format's wire text
/// instead, which the library parses.
public struct MinimalChatTemplate: ScriptedChatTemplate {

    public struct Markers: Sendable, Equatable {
        public var system = "<|system|>"
        public var user = "<|user|>"
        public var assistant = "<|assistant|>"
        public var tool = "<|tool|>"
        public var tools = "<|tools|>"
        public var toolCall = "<|tool_call|>"
        public var end = "<|end|>"

        public init() {}

        public var all: [String] { [system, user, assistant, tool, tools, toolCall, end] }
    }

    public var markers: Markers
    /// Markers registered as multi-token text instead of atomic specials.
    public var nonAtomicMarkers: Set<String>
    /// Renders `tool_calls`, or `nil` for the `<|tool_call|>` JSON form.
    public let toolCallRenderer: ScriptedToolCallRenderer?
    /// Renders media content parts, or `nil` to reject them.
    public let media: MediaPlaceholders?

    /// - Parameter toolCallFormat: one of ``ScriptedToolCallRenderer/supportedFormats``.
    ///   Its tags join the markers, so `nonAtomicMarkers` can name them too.
    /// - Parameter markers: atomic marker tokens
    /// - Parameter nonAtomicMarkers: multi-token markers
    /// - Parameter media: placeholders for media content parts, such as
    ///   ``MediaPlaceholders/qwenVL`` for a Qwen-VL processor. Their markers join the markers.
    public init(
        markers: Markers = .init(), nonAtomicMarkers: Set<String> = [],
        toolCallFormat: ToolCallFormat? = nil, media: MediaPlaceholders? = nil
    ) {
        self.markers = markers
        self.nonAtomicMarkers = nonAtomicMarkers
        self.media = media
        self.toolCallRenderer = toolCallFormat.map { format in
            guard let renderer = ScriptedToolCallRenderer(format: format) else {
                preconditionFailure("no scripted renderer for tool call format \(format)")
            }
            return renderer
        }
    }

    public var toolCallFormat: ToolCallFormat? { toolCallRenderer?.format }

    private var allMarkers: [String] {
        markers.all + (toolCallRenderer?.specialTokens ?? []) + (media?.specialTokens ?? [])
    }

    public var specialTokens: [String] {
        allMarkers.filter { !nonAtomicMarkers.contains($0) }
    }

    public var textMarkers: [String] {
        allMarkers.filter { nonAtomicMarkers.contains($0) }
    }

    public var endOfTurnToken: String? {
        nonAtomicMarkers.contains(markers.end) ? nil : markers.end
    }

    public func render(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [String] {
        var segments: [String] = []

        if let tools, !tools.isEmpty {
            segments.append(markers.tools)
            segments.append(try ScriptedTemplateMessage.canonicalJSON(tools))
            segments.append(markers.end)
        }

        for message in messages {
            let role = message["role"] as? String ?? ""
            segments.append(try roleMarker(role))

            let content = try ScriptedTemplateMessage.content(of: message, media: media)
            if !content.isEmpty {
                segments.append(content)
            }

            if let calls = message["tool_calls"] as? [[String: any Sendable]] {
                for call in calls {
                    let function = call["function"] as? [String: any Sendable] ?? call
                    if let toolCallRenderer {
                        segments.append(try toolCallRenderer.render(function: function))
                    } else {
                        segments.append(markers.toolCall)
                        segments.append(try ScriptedTemplateMessage.canonicalJSON(function))
                    }
                }
            }
            segments.append(markers.end)
        }

        let addGenerationPrompt = additionalContext?["add_generation_prompt"] as? Bool ?? true
        if addGenerationPrompt {
            segments.append(markers.assistant)
        }
        return segments
    }

    private func roleMarker(_ role: String) throws -> String {
        switch role {
        case "system": markers.system
        case "user": markers.user
        case "assistant": markers.assistant
        case "tool": markers.tool
        default: throw ScriptedTemplateError.unknownRole(role)
        }
    }
}
