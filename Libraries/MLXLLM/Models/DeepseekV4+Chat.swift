// Copyright © 2026 Apple Inc.

import MLXLMCommon

// MARK: - Chat conventions

extension DeepseekV4Model {
    /// DeepSeek-V4 writes tool calls in DSML (`<｜DSML｜tool_calls>` blocks).
    public var toolCallFormat: ToolCallFormat? { .deepseekV4 }

    /// `<think>` / `</think>`, toggled by the string `thinking_mode` template argument.
    public var reasoningConfig: ReasoningConfig? { .deepseekV4 }
}
