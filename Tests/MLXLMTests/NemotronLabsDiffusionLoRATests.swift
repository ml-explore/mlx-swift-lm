// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

struct NemotronLabsDiffusionLoRATests {

    @Test(arguments: [true, false])
    func `linear speculative generation leaves the adapter as it was`(enabled: Bool) throws {
        let json = """
            {
                "model_type": "nemotron_labs_diffusion", "hidden_size": 32,
                "num_hidden_layers": 1, "intermediate_size": 64, "num_attention_heads": 2,
                "num_key_value_heads": 1, "rms_norm_eps": 1e-6, "vocab_size": 128,
                "mask_token_id": 100, "block_size": 4
            }
            """
        let model = NemotronLabsDiffusionModel(
            try JSONDecoder().decode(
                NemotronLabsDiffusionConfiguration.self, from: Data(json.utf8)))
        _ = try LoRAContainer.from(model: model, configuration: .init(numLayers: 1))
        let layers = model.namedModules().compactMap { $0.1 as? LoRALayer }
        #expect(!layers.isEmpty)
        for layer in layers { layer.loraEnabled = enabled }

        _ = model.linearSpecGenerate(promptIds: [1, 2, 3], maxNewTokens: 8, blockLength: 4)

        #expect(layers.allSatisfy { $0.loraEnabled == enabled })
    }
}
