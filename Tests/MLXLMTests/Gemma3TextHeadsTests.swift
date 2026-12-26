// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct Gemma3TextHeadsTests {

    private static func heads(_ json: String) throws -> [Int] {
        let configuration = try JSONDecoder().decode(
            Gemma3TextConfiguration.self, from: Data(json.utf8))
        return [configuration.attentionHeads, configuration.kvHeads]
    }

    /// The published 4B configuration has no head counts.
    @Test func `the text part of a vision model has 8 and 4 heads by default`() throws {
        #expect(
            try Self.heads(
                """
                {
                    "model_type": "gemma3",
                    "text_config": {
                        "model_type": "gemma3_text", "hidden_size": 2560,
                        "intermediate_size": 10240, "num_hidden_layers": 34,
                        "sliding_window": 1024
                    }
                }
                """) == [8, 4])
        #expect(
            try Self.heads(
                """
                {
                    "model_type": "gemma3",
                    "text_config": {
                        "model_type": "gemma3_text", "num_attention_heads": 16,
                        "num_key_value_heads": 16
                    }
                }
                """) == [16, 16])
    }

    @Test func `a text model has 4 heads and 1 by default`() throws {
        #expect(try Self.heads(#"{"model_type": "gemma3_text"}"#) == [4, 1])
    }
}
