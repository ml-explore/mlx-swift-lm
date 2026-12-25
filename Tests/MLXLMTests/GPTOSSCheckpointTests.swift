// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

/// The names and shapes of `openai/gpt-oss-20b`, with the sizes of a tiny model.
@Suite("GPT-OSS checkpoints")
struct GPTOSSCheckpointTests {

    private static func model() throws -> GPTOSSModel {
        let model = GPTOSSModel(
            try JSONDecoder().decode(
                GPTOSSConfiguration.self,
                from: Data(
                    """
                    {
                        "model_type": "gpt_oss", "num_hidden_layers": 2, "num_local_experts": 4,
                        "num_experts_per_tok": 2, "vocab_size": 64, "rms_norm_eps": 1e-5,
                        "hidden_size": 64, "intermediate_size": 96, "head_dim": 16,
                        "num_attention_heads": 4, "num_key_value_heads": 2,
                        "sliding_window": 8, "rope_theta": 10000.0,
                        "layer_types": ["sliding_attention", "full_attention"]
                    }
                    """.utf8)))
        model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
        return model
    }

    /// Random blocks of 32 values in 16 bytes, the first value in the low bits, with an exponent
    /// for each block, and the values they stand for.
    private static func packed(_ shape: [Int]) -> (
        blocks: MLXArray, scales: MLXArray, values: MLXArray
    ) {
        let blocks = shape.dropLast() + [shape[2] / 32]
        let codes = MLXRandom.randInt(low: 0, high: 16, blocks + [16, 2])
        let exponents = MLXRandom.randInt(low: 0, high: 4, blocks)
        let magnitudes: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        let table = MLXArray(magnitudes + magnitudes.map { -$0 })
        let powers = MLXArray([Float(0.125), 0.25, 0.5, 1])
        return (
            (codes[.ellipsis, 0] + 16 * codes[.ellipsis, 1]).asType(.uint8),
            (exponents + 124).asType(.uint8),
            (table[codes] * powers[exponents].reshaped(blocks + [1, 1])).reshaped(shape)
                .asType(.bfloat16)
        )
    }

    @Test("Packed experts load as MXFP4 layers")
    func packedExperts() async throws {
        let reference = try Self.model()
        var parameters = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        var weights = parameters
        for layer in 0 ..< 2 {
            let experts = "model.layers.\(layer).mlp.experts"
            let projections = ["gate_proj", "up_proj", "down_proj"]
            let biases = projections.map { parameters["\(experts).\($0).bias"]! }
            for projection in projections {
                weights["\(experts).\(projection).weight"] = nil
                weights["\(experts).\(projection).bias"] = nil
            }

            let gateUp = Self.packed([4, 2 * 96, 64])
            weights["\(experts).gate_up_proj_blocks"] = gateUp.blocks
            weights["\(experts).gate_up_proj_scales"] = gateUp.scales
            weights["\(experts).gate_up_proj_bias"] =
                stacked([biases[0], biases[1]], axis: -1).flattened(start: -2)
            let down = Self.packed([4, 64, 96])
            weights["\(experts).down_proj_blocks"] = down.blocks
            weights["\(experts).down_proj_scales"] = down.scales
            weights["\(experts).down_proj_bias"] = biases[2]

            parameters["\(experts).gate_proj.weight"] =
                gateUp.values[0..., .stride(by: 2), 0...]
            parameters["\(experts).up_proj.weight"] =
                gateUp.values[0..., .stride(from: 1, by: 2), 0...]
            parameters["\(experts).down_proj.weight"] = down.values
        }
        reference.update(parameters: ModuleParameters.unflattened(parameters))

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        let model = try Self.model()
        try await loadWeights(modelDirectory: directory, model: model)

        var expertLayers = 0
        for (path, layer) in model.leafModules().flattened() {
            var layerParameters = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
            if path.contains(".experts.") {
                expertLayers += 1
                let quantized = try #require(layer as? QuantizedSwitchLinear, "\(path)")
                #expect(quantized.mode == .mxfp4)
                layerParameters["weight"] = dequantized(
                    layerParameters["weight"]!, scales: layerParameters["scales"]!, biases: nil,
                    groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode,
                    dtype: .bfloat16)
                layerParameters["scales"] = nil
            }
            for (key, value) in layerParameters {
                let expected = try #require(parameters["\(path).\(key)"])
                #expect(arrayEqual(value, expected).item(Bool.self), "\(path).\(key)")
            }
        }
        #expect(expertLayers == 6)

        let tokens = MLXArray(Int32(1) ..< 9).reshaped(1, 8)
        let logits = model(tokens, cache: nil).asType(.float32)
        let expected = reference(tokens, cache: nil).asType(.float32)
        #expect(allClose(logits, expected, rtol: 0.02, atol: 0.02).item(Bool.self))
    }
}
