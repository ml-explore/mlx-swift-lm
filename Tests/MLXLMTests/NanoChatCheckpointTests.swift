// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

struct NanoChatCheckpointTests {

    /// A checkpoint holds the embedding, the head and six matrices per layer.
    @Test func `the parameters are those of a checkpoint`() throws {
        let json = """
            {
                "model_type": "nanochat", "vocab_size": 32, "hidden_size": 16,
                "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
                "num_key_value_heads": 2, "max_position_embeddings": 64, "rope_theta": 10000.0
            }
            """
        let model = NanoChatModel(
            try JSONDecoder().decode(NanoChatConfiguration.self, from: Data(json.utf8)))
        #expect(
            Set(model.parameters().flattened().map(\.0)) == [
                "transformer.wte.weight", "lm_head.weight",
                "transformer.h.0.attn.c_q.weight", "transformer.h.0.attn.c_k.weight",
                "transformer.h.0.attn.c_v.weight", "transformer.h.0.attn.c_proj.weight",
                "transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_proj.weight",
            ])
    }
}
