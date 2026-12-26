// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

/// Checkpoints with FP8 weights and `weight_scale_inv`, as Mistral and Xiaomi publish them.
@Suite("FP8 checkpoints")
struct FP8CheckpointTests {

    private func load(
        _ weights: [String: MLXArray], into model: any BaseLanguageModel
    ) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        try await loadWeights(modelDirectory: directory, model: model)
    }

    /// Compares the parameters of `model` with `expected`.
    private func expect(_ expected: [String: MLXArray], in model: any BaseLanguageModel) throws {
        let loaded = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(Set(loaded.keys) == Set(expected.keys))
        for (key, value) in expected {
            let parameter = try #require(loaded[key], "\(key)")
            #expect(parameter.dtype == value.dtype, "\(key)")
            #expect(arrayEqual(parameter, value).item(Bool.self), "\(key)")
        }
    }

    private static let mistralText = """
        "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 48,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "rms_norm_eps": 1e-5,
        "vocab_size": 64, "max_position_embeddings": 512, "tie_word_embeddings": false,
        "rope_parameters": {
            "rope_theta": 10000.0, "rope_type": "default", "llama_4_scaling_beta": 0.5,
            "original_max_position_embeddings": 512
        }
        """

    /// One scale for each layer, and activation scales that the models do not use. MLX packs
    /// rows of a multiple of 32, so the `down_proj` layers from 48 dimensions are decoded.
    @Test("Mistral 3 computes with packed FP8 weights", arguments: [false, true])
    func mistral3(vision: Bool) async throws {
        let configuration = Data(
            """
            {
                "model_type": "mistral3", "image_token_index": 63, "spatial_merge_size": 1,
                "vision_feature_layer": -1, "tie_word_embeddings": false,
                "text_config": {"model_type": "ministral3", \(Self.mistralText)},
                "vision_config": {
                    "model_type": "pixtral", "hidden_size": 32, "num_hidden_layers": 1,
                    "num_attention_heads": 2, "intermediate_size": 64, "patch_size": 8,
                    "image_size": 32
                }
            }
            """.utf8)
        func model() throws -> any BaseLanguageModel {
            let model: any BaseLanguageModel =
                if vision {
                    Mistral3VLM(
                        try JSONDecoder().decode(
                            Mistral3VLMConfiguration.self, from: configuration))
                } else {
                    Mistral3TextModel(
                        try JSONDecoder().decode(
                            Mistral3TextConfiguration.self, from: configuration))
                }
            model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
            return model
        }

        var expected = Dictionary(uniqueKeysWithValues: try model().parameters().flattened())
        var weights = [String: MLXArray]()
        var packed = [String: MLXArray]()
        var scale: Float = 0.25
        for (key, value) in expected {
            let name = vision ? key : "language_model.\(key)"
            guard name.hasPrefix("language_model.model.layers."), key.hasSuffix("_proj.weight")
            else {
                weights[name] = value
                continue
            }
            let codes = toFP8(value)
            let scaleInv = MLXArray(scale).asType(.bfloat16)
            weights[name] = codes
            weights["\(name)_scale_inv"] = scaleInv
            weights[name.replacingOccurrences(of: ".weight", with: ".activation_scale")] = scaleInv
            expected[key] = fromFP8(codes, dtype: .bfloat16) * scaleInv
            if codes.dim(1) % 32 == 0 { packed[String(key.dropLast(".weight".count))] = codes }
            scale += 0.25
        }
        #expect(weights.count == expected.count + 2 * 14)
        #expect(packed.count == 12)

        let loaded = try model()
        try await load(weights, into: loaded)
        let layers = Dictionary(uniqueKeysWithValues: loaded.leafModules().flattened())
        for (path, codes) in packed {
            let layer = try #require(layers[path] as? QuantizedLinear, "\(path)")
            #expect(layer.mode == .mxfp8 && layer.bits == 8 && layer.groupSize == 32)
            #expect(arrayEqual(layer.weight.view(dtype: .uint8), codes).item(Bool.self), "\(path)")
        }

        // The same model with all weights decoded.
        let decoded = try model()
        try decoded.update(parameters: .unflattened(expected), verify: .all)
        let tokens = MLXArray([3, 7, 1, 12, 9]).reshaped(1, 5)
        func logits(_ model: any BaseLanguageModel) throws -> MLXArray {
            let model = try #require(model as? any LanguageModel)
            let logits = try model(tokens, cache: model.newCache(parameters: nil))
            #expect(logits.dtype == .bfloat16)
            return logits.asType(.float32)
        }
        let reference = try logits(decoded)
        let range = (reference.max() - reference.min()).item(Float.self)
        #expect(abs(try logits(loaded) - reference).max().item(Float.self) < 0.03 * range)

        // A folder saved from this model has the parameters of the packed layers: the codes
        // as uint32, the group scales and one output scale.
        let saved = Dictionary(
            uniqueKeysWithValues: loaded.parameters().flattened().map {
                (vision ? $0 : "language_model.\($0)", $1)
            })
        #expect(saved.keys.filter { $0.hasSuffix(".output_scale") }.count == packed.count)
        let again = try model()
        try await load(saved, into: again)
        #expect(abs(try logits(again) - logits(loaded)).max().item(Float.self) < 1e-6)
    }

    /// One scale for each block of 128 by 128, and a tensor for each expert.
    @Test("MiMo V2 Flash decodes FP8 weights")
    func miMoV2Flash() async throws {
        let configuration = Data(
            """
            {
                "model_type": "mimo_v2_flash", "num_experts_per_tok": 1,
                "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1],
                "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false,
                "sliding_window_size": 8,
                "vocab_size": 64, "hidden_size": 160, "intermediate_size": 192,
                "moe_intermediate_size": 144, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "n_shared_experts": null,
                "n_routed_experts": 4, "routed_scaling_factor": null, "topk_method": "noaux_tc",
                "scoring_func": "sigmoid", "norm_topk_prob": true, "n_group": 1, "topk_group": 1,
                "max_position_embeddings": 256, "layernorm_epsilon": 1e-5,
                "rope_theta": 10000.0, "swa_rope_theta": 10000.0,
                "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
                "head_dim": 40, "v_head_dim": 40, "swa_head_dim": 40, "swa_v_head_dim": 40,
                "partial_rotary_factor": 1.0
            }
            """.utf8)
        func model() throws -> MiMoV2FlashModel {
            let model = MiMoV2FlashModel(
                try JSONDecoder().decode(MiMoV2FlashConfiguration.self, from: configuration))
            model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
            return model
        }

        var weights = [String: MLXArray]()

        /// Stores `value` in FP8, and returns what it has to load as.
        func store(_ name: String, _ value: MLXArray) -> MLXArray {
            let (rows, columns) = (value.dim(0), value.dim(1))
            let codes = toFP8(value)
            let scaleInv = MLXRandom.uniform(
                low: 0.25, high: 2, [(rows + 127) / 128, (columns + 127) / 128])
            weights[name] = codes
            weights["\(name)_scale_inv"] = scaleInv
            let scales = repeated(repeated(scaleInv, count: 128, axis: 0), count: 128, axis: 1)
            return (fromFP8(codes, dtype: .bfloat16) * scales[..<rows, ..<columns])
                .asType(.bfloat16)
        }

        var expected = Dictionary(uniqueKeysWithValues: try model().parameters().flattened())
        for (key, value) in expected {
            if key.contains(".switch_mlp.") {
                expected[key] = stacked(
                    (0 ..< value.dim(0)).map {
                        store(
                            key.replacingOccurrences(of: "switch_mlp", with: "experts.\($0)"),
                            value[$0])
                    })
            } else if key.hasSuffix("_proj.weight"), !key.contains(".o_proj.") {
                expected[key] = store(key, value)
            } else {
                weights[key] = value
            }
        }
        #expect(weights.keys.count { $0.hasSuffix("_scale_inv") } == 21)
        let loaded = try model()
        try await load(weights, into: loaded)
        try expect(expected, in: loaded)
    }
}
