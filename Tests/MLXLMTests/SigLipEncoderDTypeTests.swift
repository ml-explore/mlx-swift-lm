// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

@Suite struct SigLipEncoderDTypeTests {
    private final class InputProbe: LayerNorm {
        var observed: DType?

        override func callAsFunction(_ x: MLXArray) -> MLXArray {
            observed = x.dtype
            return super.callAsFunction(x)
        }
    }

    @Test(arguments: ["paligemma", "gemma3"], [DType.float16, .bfloat16])
    func encoderUsesVisionDType(_ modelType: String, _ visionDType: DType) async throws {
        let isGemma3 = modelType == "gemma3"
        let imageToken = isGemma3 ? Gemma3.imageTokenId : 255
        let vocabularySize = isGemma3 ? 262208 : 256
        let json = """
            {"model_type":"\(modelType)","vocab_size":\(vocabularySize),"ignore_index":-100,
             "image_token_index":\(imageToken),"hidden_size":32,"pad_token_id":0,"mm_tokens_per_image":4,
             "text_config":{"model_type":"\(isGemma3 ? "gemma3_text" : "gemma")","hidden_size":32,
              "num_hidden_layers":6,"intermediate_size":64,"sliding_window":8,
              "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,
              "query_pre_attn_scalar":16,"vocab_size":\(vocabularySize)},
             "vision_config":{"model_type":"siglip_vision_model","hidden_size":32,
              "num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":2,
              "patch_size":4,"projection_dim":32,"image_size":8}}
            """
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: modelType)

        // Observe the encoder input before image features are converted back to the text dtype.
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        let tower = try #require(modules["vision_tower"])
        let layer = try #require(modules["vision_tower.vision_model.encoder.layers.0"])
        let probe = InputProbe(dimensions: 32, eps: 1e-6)
        layer.update(modules: .unflattened(["layer_norm1": probe]))
        tower.apply { $0.dtype.isFloatingPoint ? $0.asType(visionDType) : $0 }

        let ids = MLXArray(Array(repeating: imageToken, count: 4) + [1])[.newAxis]
        let input = LMInput(
            text: .init(tokens: ids, mask: MLXArray.ones(like: ids)),
            image: .init(pixels: MLXArray.ones([1, 3, 8, 8])))
        let result = try model.prepare(
            input, cache: model.newCache(parameters: nil), state: nil, prefill: .init())
        if case .logits(let output) = result { eval(output.logits) }
        #expect(probe.observed == visionDType)
    }
}
