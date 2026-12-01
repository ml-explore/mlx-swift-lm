// Copyright © 2025 Apple Inc.

import Foundation

// MARK: - ReasoningError

/// Errors raised while resolving or applying a model's reasoning configuration.
public enum ReasoningError: Error, Equatable {
    /// The caller asked to disable reasoning on a model whose reasoning cannot
    /// be turned off (e.g. DeepSeek-R1).
    ///
    /// This is a package-internal error. The `MLXFoundationModels` layer
    /// translates it into the framework's `LanguageModelError.unsupportedCapability`
    /// so app developers see a first-party error type.
    case cannotDisableReasoning
}

// MARK: - ReasoningPromptStrategy

/// How a model's "thinking on / off" preference is expressed to its chat template.
///
/// `MLXLMCommon` deliberately does not depend on `FoundationModels`, so this
/// takes a plain `Bool?` (think on / off / unspecified) rather than a
/// `FoundationModels` reasoning level. The level → `Bool?` mapping lives in the
/// `MLXFoundationModels` layer, mirroring how ``ToolCallFormat`` carries no
/// `FoundationModels`-typed mirror.
public enum ReasoningPromptStrategy: Sendable, Equatable {
    /// Toggleable via a chat-template keyword argument (e.g. Qwen3's
    /// `enable_thinking`). The `key` is the kwarg name; `defaultOn` is the
    /// value used when the caller expresses no preference, matching the
    /// model's own template default.
    case templateFlag(key: String, defaultOn: Bool)

    /// Toggleable via a string-valued chat-template keyword argument, such as
    /// DeepSeek-V4's `thinking_mode` (`"thinking"` / `"chat"`). The template
    /// receives `onValue` or `offValue`; `defaultOn` picks between them when the
    /// caller expresses no preference, matching the template's own default.
    case templateValue(key: String, onValue: String, offValue: String, defaultOn: Bool)

    /// The model always reasons and cannot be turned off (e.g. DeepSeek-R1).
    case alwaysOn

    /// The model has no prompt-level thinking control.
    case none

    /// Maps a "thinking enabled" preference to the chat-template
    /// `additionalContext` it implies.
    ///
    /// - Parameter thinkingEnabled: `true` / `false` to force thinking on / off,
    ///   `nil` when the caller expressed no preference.
    /// - Returns: the `additionalContext` to merge into the rendered prompt, or
    ///   `nil` when no context needs to be injected.
    /// - Throws: ``ReasoningError/cannotDisableReasoning`` when `false` is
    ///   requested on a non-suppressible strategy (``alwaysOn`` or ``none``).
    public func additionalContext(
        forThinkingEnabled thinkingEnabled: Bool?
    ) throws -> [String: any Sendable]? {
        switch self {
        case .templateFlag(let key, let defaultOn):
            return [key: thinkingEnabled ?? defaultOn]
        case .templateValue(let key, let onValue, let offValue, let defaultOn):
            return [key: (thinkingEnabled ?? defaultOn) ? onValue : offValue]
        case .alwaysOn:
            if thinkingEnabled == false {
                throw ReasoningError.cannotDisableReasoning
            }
            return nil
        case .none:
            // .none is non-suppressible: there is no prompt-level knob to
            // turn thinking off. Asking to disable it is identical in
            // outcome to asking .alwaysOn to disable, so it raises the
            // same typed error. The capability gate at MLXLanguageModel
            // routes this to LanguageModelError.unsupportedCapability.
            if thinkingEnabled == false {
                throw ReasoningError.cannotDisableReasoning
            }
            return nil
        }
    }

    /// The template's own thinking default for a strategy the caller can toggle
    /// (``templateFlag(key:defaultOn:)`` and
    /// ``templateValue(key:onValue:offValue:defaultOn:)``), or `nil` for
    /// ``alwaysOn`` and ``none``.
    public var toggleDefault: Bool? {
        switch self {
        case .templateFlag(_, let defaultOn), .templateValue(_, _, _, let defaultOn):
            return defaultOn
        case .alwaysOn, .none:
            return nil
        }
    }
}

// MARK: - ReasoningChannel

/// The labeled-channel shape of a reasoning protocol: the start delimiter opens a
/// *channel* whose role is named by a short label that follows it, and one shared
/// end delimiter closes every channel whatever its role.
///
/// Gemma 4 is the family that needs this. Its delimiters are real special tokens
/// (`soc_token` id 100 `<|channel>`, `eoc_token` id 101 `<channel|>`) and the
/// reasoning span is named by the label:
///
/// ```
/// <|channel>thought\n ... <channel|>the answer
/// ```
///
/// A plain ``ReasoningConfig`` (start/end delimiter pair) cannot express that.
/// A pair anchored on `<|channel>` emits `thought` as the first word of the
/// thinking; a pair anchored on `<|channel>thought\n` stops matching the moment
/// the label is anything else, leaking the raw opener into the answer.
public struct ReasoningChannel: Sendable, Equatable {

    /// Ends the role label that follows the start delimiter (Gemma 4: a newline).
    public var labelTerminator: String

    /// Labels whose channel carries the answer rather than reasoning.
    ///
    /// Every other label routes to reasoning, which is the safe direction: the text
    /// is still delivered, and no scratchpad or raw marker can reach the answer.
    public var responseLabels: Set<String>

    /// How far past the start delimiter a label may run before the opener counts as
    /// malformed and its text is shown as reasoning instead of consumed as metadata.
    ///
    /// Without a bound, a label that never terminates either buffers the whole
    /// generation or swallows everything up to a distant end delimiter.
    public var maxLabelLength: Int

    public init(
        labelTerminator: String = "\n",
        responseLabels: Set<String>,
        maxLabelLength: Int = 32
    ) {
        self.labelTerminator = labelTerminator
        self.responseLabels = responseLabels
        self.maxLabelLength = maxLabelLength
    }

    /// Gemma 4: `<|channel>thought\n ... <channel|>` carries reasoning.
    ///
    /// No shipped template wraps the answer in a channel, so `content` is listed
    /// defensively: it costs nothing and keeps such an answer out of the thought
    /// stream if one ever appears.
    public static let gemma4 = ReasoningChannel(responseLabels: ["content"])
}

// MARK: - ReasoningConfig

/// Describes a model's reasoning (chain-of-thought) protocol: the delimiters
/// that bracket its thinking in the decoded generation stream, and how thinking
/// is toggled at prompt time.
///
/// Rides on ``ModelConfiguration`` (and therefore ``ResolvedModelConfiguration``)
/// so it reaches generation-time code via `ModelContext.configuration`, exactly
/// like ``ToolCallFormat``.
public struct ReasoningConfig: Sendable, Equatable {

    /// The marker that opens a reasoning span (e.g. `<think>`).
    public var startDelimiter: String

    /// The marker that closes a reasoning span (e.g. `</think>`).
    public var endDelimiter: String

    /// How a thinking on / off preference is expressed to the chat template.
    public var promptStrategy: ReasoningPromptStrategy

    /// Markers that implicitly leave reasoning without emitting ``endDelimiter``.
    ///
    /// These markers remain part of the generated stream. They are boundaries,
    /// not replacements for the canonical closing delimiter. For example,
    /// Qwen3.5 may begin `<tool_call>` directly from its thinking block.
    public var implicitEndDelimiters: [String]

    /// How this model safely transitions to its answer when a reasoning budget
    /// is exhausted, or `nil` when hard budget enforcement is unsupported.
    public var budgetTransition: ReasoningBudgetTransition?

    /// Diagnostic only: whether ``startDelimiter`` is a registered special token
    /// for this model's tokenizer. Budget enforcement compiles every boundary
    /// with the active tokenizer and does not rely on this hint.
    public var isSpecialToken: Bool

    /// When non-nil, ``startDelimiter`` opens a *labeled channel* rather than a
    /// reasoning span directly: a role label follows it and decides whether the
    /// span is reasoning or the answer. `nil` (the default) is the plain
    /// delimiter-pair protocol, e.g. `<think>` ... `</think>`.
    public var channel: ReasoningChannel?

    public init(
        startDelimiter: String,
        endDelimiter: String,
        promptStrategy: ReasoningPromptStrategy,
        isSpecialToken: Bool = false,
        implicitEndDelimiters: [String] = [],
        budgetTransition: ReasoningBudgetTransition? = nil,
        channel: ReasoningChannel? = nil
    ) {
        self.startDelimiter = startDelimiter
        self.endDelimiter = endDelimiter
        self.promptStrategy = promptStrategy
        self.isSpecialToken = isSpecialToken
        self.implicitEndDelimiters = implicitEndDelimiters
        self.budgetTransition = budgetTransition
        self.channel = channel
    }

    /// A copy of this protocol that declares `transition` as validated for a
    /// hard reasoning budget.
    ///
    /// Families share wire syntax far more often than they share training, so
    /// a validated transition is expressed as a delta on the protocol instead
    /// of a second copy of it: the delimiters keep one definition, and the
    /// only thing a family adapter restates is what it measured.
    public func declaringBudgetTransition(
        _ transition: ReasoningBudgetTransition
    ) -> ReasoningConfig {
        var copy = self
        copy.budgetTransition = transition
        return copy
    }

    // MARK: - Presets

    /// Generic `<think>`/`</think>` protocol toggled by the `enable_thinking`
    /// chat-template flag (default on).
    ///
    /// This deliberately declares no budget transition. Sharing delimiters and
    /// a template flag does not imply that two model families were trained to
    /// respond to the same forced early-stop sequence.
    public static let thinkTagsWithEnableThinking = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: true),
        isSpecialToken: true)

    /// Always-on `<think>`/`</think>` with no prompt-level off switch
    /// (DeepSeek-R1 and its distills). The protocol does not claim a known-safe
    /// hard-budget transition; applications may opt into one explicitly after
    /// validating it for their exact model and tokenizer.
    public static let alwaysOnThinking = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .alwaysOn)

    /// Gemma 4's protocol: labeled channels (see ``ReasoningChannel/gemma4``), toggled
    /// via `enable_thinking`, whose template default is thinking off.
    ///
    /// Shared here rather than spelled per model because four types (text, unified,
    /// and the LLM and VLM entry points) declare the same protocol.
    ///
    /// Gemma 4's templates differ in how much they prefill, and the 31B template
    /// suppresses the generation prompt entirely after a tool call or tool response.
    /// The model then opens the channel itself, so without this config its delimiters
    /// reach the caller as literal text.
    ///
    /// A tool call opened inside a thought channel ends it, since the model does not
    /// always close the channel first.
    public static let gemma4 = ReasoningConfig(
        startDelimiter: "<|channel>", endDelimiter: "<channel|>",
        promptStrategy: .templateFlag(key: "enable_thinking", defaultOn: false),
        isSpecialToken: true,
        implicitEndDelimiters: ["<|tool_call>"],
        channel: .gemma4)

    /// DeepSeek-V4: `<think>` / `</think>` (tokens 128821 and 128822 of
    /// deepseek-ai/DeepSeek-V4-Flash, added but not special), toggled by the
    /// string `thinking_mode` that DeepSeek's `encoding_dsv4.py` takes
    /// (`"thinking"` / `"chat"`, default `"chat"`).
    ///
    /// The template ends the prompt with `<think>` in thinking mode and `</think>`
    /// in chat mode. The model can open a DSML block without closing its
    /// reasoning first (as reported in vllm-project/vllm#48931), so that marker
    /// also ends it.
    ///
    /// A hard budget closes the span with `</think>` alone
    /// (``ReasoningBudgetTransition/immediate``), as Qwen3.5's does. DeepSeek
    /// publishes no early-stopping text, and its encoder writes every reply, with
    /// or without reasoning, straight after `</think>` (token 128822), so an answer
    /// after a bare closing tag is the format the model was trained on. This rests
    /// on that encoding, not on measured forced cuts.
    public static let deepseekV4 = ReasoningConfig(
        startDelimiter: "<think>", endDelimiter: "</think>",
        promptStrategy: .templateValue(
            key: "thinking_mode", onValue: "thinking", offValue: "chat", defaultOn: false),
        implicitEndDelimiters: ["<｜DSML｜tool_calls>"],
        budgetTransition: .immediate)
}

/// A reasoning block a chat template prefilled at the end of a prompt.
struct PrefilledReasoningBlock: Equatable {
    /// Tokens the block spans at the end of the prompt.
    let tokenCount: Int
    /// Whether the block is still open, so the reply continues inside it. A closed, empty
    /// block turns reasoning off.
    let isOpen: Bool
}

extension ReasoningConfig {
    /// The shortest token tail covering an empty or open reasoning block at the prompt's end.
    func prefilledBlock(endingPrompt promptTokens: [Int], tokenizer: any Tokenizer)
        -> PrefilledReasoningBlock?
    {
        guard !startDelimiter.isEmpty, !promptTokens.isEmpty else { return nil }
        func decode(_ count: Int) -> String {
            tokenizer.decode(
                tokenIds: Array(promptTokens.suffix(count)), skipSpecialTokens: false
            ).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let longestBlock = startDelimiter.count + endDelimiter.count
        var count = 1
        var lower = 1
        while true {
            let tail = decode(count)
            if let start = tail.range(of: startDelimiter, options: .backwards) {
                let body = tail[start.upperBound...]
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard body.isEmpty || body == endDelimiter else { return nil }
                var upper = count
                while lower < upper {
                    let middle = lower + (upper - lower) / 2
                    if decode(middle).contains(startDelimiter) {
                        upper = middle
                    } else {
                        lower = middle + 1
                    }
                }
                return PrefilledReasoningBlock(tokenCount: lower, isOpen: body.isEmpty)
            }
            if count == promptTokens.count || tail.count(where: { !$0.isWhitespace }) > longestBlock
            {
                return nil
            }
            lower = count + 1
            count += min(count, promptTokens.count - count)
        }
    }
}
