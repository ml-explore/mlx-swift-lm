// Copyright © 2025 Apple Inc.

import Foundation

// MARK: - ChatConventionsProviding

/// A model's chat conventions: how it encodes tool calls and how it reasons.
///
/// This knowledge lives with the model definition rather than in a centralized
/// `model_type` table. ``LanguageModel`` conforms with `nil` defaults, so the model
/// factories read `model.toolCallFormat` / `model.reasoningConfig` directly. A model
/// opts in by overriding either property in an extension.
///
/// For conventions that are not model-intrinsic (anything keyed on the repo id, such
/// as DeepSeek-R1-Distill), register a ``ChatConventionsResolving`` with
/// ``ChatConventionsRegistry`` instead. Resolvers take precedence over a model's own
/// declaration; see ``ChatConventionsRegistry`` for the full resolution order.
public protocol ChatConventionsProviding {
    /// The tool-call format this model emits, or `nil` for the JSON default.
    var toolCallFormat: ToolCallFormat? { get }

    /// The model's reasoning protocol, or `nil` for non-reasoning models.
    var reasoningConfig: ReasoningConfig? { get }

    /// A Jinja chat template for a checkpoint that ships none, or ships one that
    /// does not prompt ``toolCallFormat``; `nil` to always use the checkpoint's.
    ///
    /// A checkpoint template that prompts the model's tool-call format is kept
    /// (see ``chatTemplate(replacingTemplateIn:)``), and
    /// ``ModelConfiguration/chatTemplate`` overrides both.
    var chatTemplate: String? { get }
}

extension ChatConventionsProviding {
    public var toolCallFormat: ToolCallFormat? { nil }
    public var reasoningConfig: ReasoningConfig? { nil }
    public var chatTemplate: String? { nil }

    /// ``chatTemplate`` when it should replace the template of the checkpoint
    /// whose tokenizer files are in `tokenizerDirectory`, otherwise `nil`.
    ///
    /// It replaces a missing template, and one from which
    /// ``ToolCallFormat/inferred(fromChatTemplate:)`` does not infer
    /// ``toolCallFormat``, such as a conversion that renders no tools. A
    /// checkpoint that already prompts the model's format keeps its own.
    package func chatTemplate(replacingTemplateIn tokenizerDirectory: URL) -> String? {
        guard let modelTemplate = self.chatTemplate else { return nil }
        guard
            let checkpointTemplate = TokenizerToolCallConfiguration(directory: tokenizerDirectory)
                .chatTemplate
        else { return modelTemplate }
        let checkpointFormat = ToolCallFormat.inferred(fromChatTemplate: checkpointTemplate)
        return checkpointFormat == self.toolCallFormat ? nil : modelTemplate
    }
}
