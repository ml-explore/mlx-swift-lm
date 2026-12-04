// Copyright © 2026 Apple Inc.

import MLXLMCommon

// MARK: - Chat conventions

extension DeepseekV4Model {
    /// DeepSeek-V4 writes tool calls in DSML (`<｜DSML｜tool_calls>` blocks).
    public var toolCallFormat: ToolCallFormat? { .deepseekV4 }

    /// `<think>` / `</think>`, toggled by the string `thinking_mode` template argument.
    public var reasoningConfig: ReasoningConfig? { .deepseekV4 }

    /// The official checkpoint ships no chat template and conversions ship one
    /// without tools; see ``DeepseekV4ChatTemplate``. A checkpoint whose own
    /// template prompts DSML tool calls keeps it.
    public var chatTemplate: String? { DeepseekV4ChatTemplate.jinja }
}
