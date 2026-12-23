// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen4MoETests: XCTestCase {

    // MARK: - Helpers

    private var configurationData: Data { Data(Qwen4MoEReferenceValues.configuration.utf8) }

    private func configuration() throws -> Qwen4MoEConfiguration {
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: configurationData)
        try configuration.validateModelConfiguration()
        return configuration
    }

    func testDrafterInitValidatesItsConfiguration() throws {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(Qwen4ExpReferenceValues.configuration.utf8))
                as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["indexer_compress_ratio"] = 0
        root["text_config"] = text
        let data = try JSONSerialization.data(withJSONObject: root)
        XCTAssertThrowsError(try Qwen4ExpMTPDraftModel(modelType: "qwen4_exp", configuration: data))
        XCTAssertThrowsError(try Qwen4MoEMTPDraftModel(modelType: "qwen4_moe", configuration: data))
    }

    /// The Python model's checkpoint, weights in sorted name order as in
    /// tools/qwen4-moe-reference.py.
    private func referenceCheckpoint() -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (i, (name, shape)) in Qwen4MoEReferenceValues.parameters.enumerated() {
            let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if shape.count == 1 && name.hasSuffix(".weight") {
                values = values + 1
            }
            weights[name] = values.reshaped(shape)
        }
        return weights
    }

    private func load(_ model: Module, _ weights: [String: MLXArray]) throws {
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
    }

    private func referenceModel() throws -> Qwen4MoE {
        let model = Qwen4MoE(try configuration())
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        return model
    }

    private var tokens: MLXArray {
        MLXArray(Qwen4MoEReferenceValues.tokens).reshaped(1, -1)
    }

    /// The reference image as the processor's patch rows, and its grid.
    private var image: LMInput.ProcessedImage {
        let shape = Qwen4MoEReferenceValues.imageShape
        let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
        let pixels = (((indices * 13) % 101 - 50).asType(.float32) / 64).reshaped(shape)
        let (c, p, m, t) = (shape[0], 16, 2, 2)
        let (gh, gw) = (shape[1] / p, shape[2] / p)
        var x = pixels.reshaped(c, gh / m, m, p, gw / m, m, p).transposed(1, 4, 2, 5, 0, 3, 6)
        x = broadcast(expandedDimensions(x, axis: 5), to: [gh / m, gw / m, m, m, c, t, p, p])
        return .init(pixels: x.reshaped(gh * gw, -1), frames: [THW(1, gh, gw)])
    }

    /// The last logits `[1, V]` of a prefill of the first `length` tokens, with the image
    /// once its tokens are all in.
    private func prefill(
        _ model: Qwen4MoE, length: Int, cache: [KVCache], stepSize: Int = 4
    ) throws -> MLXArray {
        let input = LMInput(
            text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
        switch try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: stepSize))
        {
        case .logits(let output):
            return output.logits[0..., -1]
        case .tokens(let rest):
            return model(rest, cache: cache, state: nil).logits[0..., -1]
        }
    }

    private func decode(_ model: Qwen4MoE, token: Int32, cache: [KVCache]) -> MLXArray {
        model(LMInput.Text(tokens: MLXArray([token]).reshaped(1, 1)), cache: cache, state: nil)
            .logits[0..., -1]
    }

    private func assertMatchesReference(
        _ logits: MLXArray, _ label: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let actual = [
            "logits": logits[.ellipsis, ..<Qwen4MoEReferenceValues.vocabularySlice],
            "logsumexp": logits.logSumExp(axis: -1),
        ]
        for (key, array) in actual {
            let values = try XCTUnwrap(Qwen4MoEReferenceValues.outputs[key], key)
            XCTAssertEqual(array.size, values.count, key, file: file, line: line)
            let difference = abs(array - MLXArray(values, array.shape)).max().item(Float.self)
            XCTAssertLessThan(difference, 1e-4, "\(label) \(key)", file: file, line: line)
        }
    }

    // MARK: - Configuration and registries

    func testRegistriesCreateBothModels() async throws {
        let vlm = try await VLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(vlm is Qwen4MoE)
        XCTAssertEqual(vlm.toolCallFormat, .xmlFunction)
        XCTAssertEqual(vlm.reasoningConfig, QwenReasoningProtocol.tagged)

        let llm = try await LLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(llm is Qwen4ExpModel)

        // transformers saves the text-only model without `text_config`.
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["model_type"] = "qwen4_moe_text"
        let textOnly = try await LLMTypeRegistry.shared.createModel(
            configuration: try JSONSerialization.data(withJSONObject: text),
            modelType: "qwen4_moe_text")
        XCTAssertTrue(textOnly is Qwen4ExpModel)
    }

    func testProcessorResolvesToQwen3VL() throws {
        let processorType = try VLMProcessorLoadingRegistry.shared.processorType(
            for: VLMProcessorLoadingContext(
                modelId: "mlx-community/Qwen4-35B-A3B-4bit", modelType: "qwen4_moe",
                configurationData: configurationData),
            declaredProcessorType: nil)
        XCTAssertEqual(processorType, "Qwen3VLProcessor")
    }

    /// Qwen3.8-Flash-Next (`qwen4_exp`) has the Qwen4 MoE vision tower.
    func testFlashNextLoadsAsAVisionModel() async throws {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        root["model_type"] = "qwen4_exp"
        let configuration = try JSONSerialization.data(withJSONObject: root)

        let vlm = try await VLMTypeRegistry.shared.createModel(
            configuration: configuration, modelType: "qwen4_exp")
        XCTAssertTrue(vlm is Qwen4MoE)
        let processorType = try VLMProcessorLoadingRegistry.shared.processorType(
            for: VLMProcessorLoadingContext(
                modelId: "mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit", modelType: "qwen4_exp",
                configurationData: configuration),
            declaredProcessorType: nil)
        XCTAssertEqual(processorType, "Qwen3VLProcessor")
        let drafter = try await MTPDrafterTypeRegistry.visionLanguage.createModel(
            configuration: configuration, modelType: "qwen4_exp")
        XCTAssertTrue(drafter is Qwen4MoEMTPDraftModel)
    }

    func testReleasedConfigurationDecodes() throws {
        // Qwen/Qwen4-35B-A3B config.json; `layer_types` repeats 3 linear + 1 full.
        let layerTypes = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ], count: 10
            ).joined())
        let layerTypesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ",")
        let json = """
            {
              "architectures": ["Qwen4MoeForConditionalGeneration"],
              "image_token_id": 248056, "language_model_only": false, "model_type": "qwen4_moe",
              "tie_word_embeddings": false, "video_token_id": 248057,
              "vision_end_token_id": 248054, "vision_start_token_id": 248053,
              "text_config": {
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 248044,
                "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4,
                "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8,
                "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "initializer_range": 0.02,
                "layer_types": [\(layerTypesJSON)],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
                "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
                "mtp": {
                  "hybrid": true, "layer_types": ["full_attention"],
                  "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
                  "rope_theta": 10000000
                },
                "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16,
                "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
                "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                "output_router_logits": false, "pad_token_id": null,
                "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
                "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                "rope_parameters": {
                  "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128, "tie_word_embeddings": false, "use_cache": true,
                "vocab_size": 248320
              },
              "vision_config": {
                "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02,
                "intermediate_size": 4304, "model_type": "qwen4_moe_vision", "num_heads": 16,
                "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2
              }
            }
            """
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(json.utf8))
        try configuration.validateModelConfiguration()
        let text = configuration.text.text
        XCTAssertEqual(text.layerTypes, layerTypes)
        XCTAssertEqual(text.eosTokenId, 248044)
        XCTAssertEqual(text.mropeSection, [11, 11, 10])
        XCTAssertEqual(text.partialRotaryFactor, 0.25)
        XCTAssertEqual(text.numExperts, 256)
        XCTAssertEqual(configuration.vision.depth, 27)
        XCTAssertEqual(configuration.imageTokenId, 248056)
        XCTAssertEqual(configuration.visionStartTokenId, 248053)

        // transformers saves the attention layers as `indexed_attention`.
        let saved = json.replacingOccurrences(
            of: "\"full_attention\"", with: "\"indexed_attention\"")
        let resaved = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(saved.utf8))
        try resaved.validateModelConfiguration()
        XCTAssertEqual(resaved.text.text.layerTypes, layerTypes)
    }

    // MARK: - Python reference

    func testImagePromptMatchesPythonReference() throws {
        // CPU pins IEEE FP32, as the reference does.
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill

            // Each position before the decoded tokens is the end of its own prefill.
            var rows = try Qwen4MoEReferenceValues.positions.filter { $0 < prefill - 1 }.map {
                try self.prefill(model, length: $0 + 1, cache: try model.newCache(parameters: nil))
            }
            let cache = try model.newCache(parameters: nil)
            rows.append(try self.prefill(model, length: prefill, cache: cache))
            for i in prefill ..< ids.count {
                rows.append(decode(model, token: ids[i], cache: cache))
            }
            try assertMatchesReference(stacked(rows, axis: 1), "prefill and decode")
        }
    }

    func testVisionTowerMatchesPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let model = Qwen4MoE(configuration)
            let weights = try model.sanitize(weights: referenceCheckpoint())
            let tower = Qwen3VLVision.VisionModel(configuration.vision)
            try load(
                tower,
                weights.filter { $0.key.hasPrefix("vision_tower.") }
                    .reduce(into: [:]) {
                        $0[String($1.key.dropFirst("vision_tower.".count))] = $1.value
                    })
            let (features, _) = tower(image.pixels, gridTHW: try XCTUnwrap(image.frames))
            let expected = try XCTUnwrap(Qwen4MoEReferenceValues.outputs["vision"])
            XCTAssertEqual(features.size, expected.count)
            let difference = abs(features - MLXArray(expected, features.shape)).max()
            XCTAssertLessThan(difference.item(Float.self), 1e-4)
        }
    }

    /// A text prefix prefilled first, then the image and the rest, matches one prefill:
    /// the image positions continue from the cache.
    func testWarmImagePromptMatchesCold() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let length = Qwen4MoEReferenceValues.prefill
            let cold = try prefill(
                model, length: length, cache: try model.newCache(parameters: nil))

            let cache = try model.newCache(parameters: nil)
            eval(model(tokens[0..., ..<2], cache: cache))
            let input = LMInput(text: .init(tokens: tokens[0..., 2 ..< length]), image: image)
            guard
                case .logits(let output) = try model.prepare(
                    input, cache: cache, state: nil, prefill: .init(stepSize: 4))
            else {
                return XCTFail("An image prompt returns logits")
            }
            assertClose(
                output.logits[0..., -1], cold, atol: 1e-4, reducedAtol: 1e-4, "warm image prompt")
        }
    }

    func testMediaTokensWithoutMediaAreRejected() throws {
        let model = Qwen4MoE(try configuration())
        XCTAssertThrowsError(
            try model.prepare(
                LMInput(tokens: tokens[0..., ..<5]), cache: try model.newCache(parameters: nil),
                state: nil, prefill: .init()))
    }

    /// The token iterator takes the processor's `[1, L]` prompts, with and without an
    /// image, and decodes as the model does step by step.
    func testTokenIteratorDecodesProcessorPrompts() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let parameters = GenerateParameters(maxTokens: 4, temperature: 0)
            for length in [3, Qwen4MoEReferenceValues.prefill] {
                let input = LMInput(
                    text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
                var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
                var generated: [Int] = []
                while let token = iterator.next() {
                    generated.append(token)
                }

                let cache = try model.newCache(parameters: nil)
                var logits = try prefill(model, length: length, cache: cache)
                var expected: [Int] = []
                for _ in 0 ..< 4 {
                    let token = argMax(logits, axis: -1).item(Int32.self)
                    expected.append(Int(token))
                    logits = decode(model, token: token, cache: cache)
                }
                XCTAssertEqual(generated, expected, "\(length) tokens")
            }
        }
    }

    /// The indexer caches keep the image positions in a saved prompt cache, and text
    /// continues from them after a reload.
    func testPromptCacheKeepsImagePositions() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill
            let cache = try model.newCache(parameters: nil)
            _ = try self.prefill(model, length: prefill, cache: cache)

            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-moe-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("image.safetensors")
            try savePromptCache(url: url, cache: cache)
            let (restored, _) = try loadPromptCache(url: url)
            XCTAssertEqual((restored[3] as? CacheList)?[1].state.count, 2)

            var expected: [MLXArray] = []
            var actual: [MLXArray] = []
            for i in prefill ..< ids.count {
                expected.append(decode(model, token: ids[i], cache: cache))
                actual.append(decode(model, token: ids[i], cache: restored))
            }
            assertClose(
                stacked(actual), stacked(expected), atol: 1e-5, reducedAtol: 1e-5,
                "restored cache")
        }
    }

    // MARK: - Checkpoints

    /// transformers' `model.visual` with a Conv3d patch embedding and mlx-vlm's
    /// `vision_tower` with its MLX layout load as mlx-lm's Linear does.
    func testVisionCheckpointLayouts() throws {
        let model = Qwen4MoE(try configuration())
        let checkpoint = referenceCheckpoint()
        let expected = try model.sanitize(weights: checkpoint)
        let patch = "model.vision_tower.patch_embed.proj.weight"
        let linear = try XCTUnwrap(checkpoint[patch])
        let conv = linear.reshaped(linear.dim(0), 3, 2, 16, 16)

        func layout(prefix: String, patch value: MLXArray) -> [String: MLXArray] {
            var weights = checkpoint.filter { !$0.key.hasPrefix("model.vision_tower.") }
            for (key, value) in checkpoint where key.hasPrefix("model.vision_tower.") {
                weights[prefix + key.dropFirst("model.vision_tower.".count)] = value
            }
            weights[prefix + "patch_embed.proj.weight"] = value
            return weights
        }
        for (label, weights) in [
            ("transformers", layout(prefix: "model.visual.", patch: conv)),
            ("mlx-vlm", layout(prefix: "vision_tower.", patch: conv.transposed(0, 2, 3, 4, 1))),
        ] {
            let actual = try model.sanitize(weights: weights)
            XCTAssertEqual(Set(actual.keys), Set(expected.keys), label)
            for (key, value) in expected {
                XCTAssertTrue(
                    arrayEqual(try XCTUnwrap(actual[key]), value).item(Bool.self), "\(label) \(key)"
                )
            }
        }
    }

    /// A checkpoint load leaves the vision tower out of the model and reads it on the first
    /// image, in the mlx-lm and transformers layouts. Excluded, it never loads.
    func testVisionTowerLoadsOnTheFirstImage() throws {
        try Device.withDefaultDevice(.cpu) {
            let expected = try referenceModel()
            let input = LMInput(text: .init(tokens: tokens), image: image)
            let expectedLogits = try prefill(
                expected, length: tokens.dim(1), cache: try expected.newCache(parameters: nil))

            let checkpoint = referenceCheckpoint()
            var transformers = checkpoint.filter { !$0.key.hasPrefix("model.vision_tower.") }
            for (key, value) in checkpoint where key.hasPrefix("model.vision_tower.") {
                transformers["model.visual." + key.dropFirst("model.vision_tower.".count)] = value
            }
            let patch = try XCTUnwrap(checkpoint["model.vision_tower.patch_embed.proj.weight"])
            transformers["model.visual.patch_embed.proj.weight"] = patch.reshaped(
                patch.dim(0), 3, 2, 16, 16)

            for (label, weights) in [("mlx-lm", checkpoint), ("transformers", transformers)] {
                let directory = FileManager.default.temporaryDirectory
                    .appendingPathComponent("qwen4-moe-\(UUID().uuidString)")
                try FileManager.default.createDirectory(
                    at: directory, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: directory) }
                try save(
                    arrays: weights, url: directory.appendingPathComponent("model.safetensors"))

                let model = Qwen4MoE(try configuration())
                try loadWeights(modelDirectory: directory, model: model)
                let holder = try XCTUnwrap(model.onDemandComponents.first)
                XCTAssertEqual(holder.component, .vision, label)
                XCTAssertFalse(holder.isLoaded, label)
                func hasVision() -> Bool {
                    model.parameters().flattened().contains { $0.0.hasPrefix("vision_tower") }
                }
                XCTAssertFalse(hasVision(), label)

                let logits = try prefill(
                    model, length: tokens.dim(1), cache: try model.newCache(parameters: nil))
                XCTAssertTrue(holder.isLoaded, label)
                XCTAssertFalse(hasVision(), label)
                XCTAssertTrue(arrayEqual(logits, expectedLogits).item(Bool.self), label)

                let excluded = Qwen4MoE(try configuration())
                try loadWeights(
                    modelDirectory: directory, model: excluded, excludedComponents: [.vision])
                XCTAssertThrowsError(
                    try excluded.prepare(
                        input, cache: try excluded.newCache(parameters: nil), state: nil,
                        prefill: .init()), label)
            }
        }
    }

    /// The text model reads the same checkpoint and drops the vision tower.
    func testTextModelLoadsTheImageCheckpoint() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let text = Qwen4ExpModel(configuration.text)
            let weights = try text.sanitize(weights: referenceCheckpoint())
            XCTAssertFalse(weights.keys.contains { $0.contains("vision") })
            try load(text, weights)

            let model = try referenceModel()
            let prompt = tokens[0..., ..<3]
            assertClose(
                text(prompt, cache: nil),
                model(prompt, cache: try model.newCache(parameters: nil)), atol: 1e-5,
                reducedAtol: 1e-5, "text prompt")
        }
    }

    // MARK: - Decoding speed paths

    /// The reference model with its projections quantized, as published checkpoints are.
    private func quantizedModel() throws -> Qwen4MoE {
        let model = try referenceModel()
        quantizeProjections(model)
        return model
    }

    /// The quantized model in bfloat16, as published checkpoints are.
    private func quantizedBFloat16Model() throws -> Qwen4MoE {
        let model = try quantizedModel()
        model.update(
            parameters: model.mapParameters { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 })
        eval(model)
        return model
    }

    private func quantizeProjections(_ model: Module) {
        quantize(model: model, groupSize: 32, bits: 4) { path, module in
            guard module is Quantizable, !path.hasPrefix("vision_tower"),
                let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
            else { return false }
            return weight.1.dim(-1) % 32 == 0
        }
        eval(model)
    }

    /// In bfloat16, as published checkpoints are, the prepared model matches the plain one
    /// bit for bit: the float32 router copy and the fused projections, in prefill and decode.
    func testPreparedBFloat16ModelMatchesThePlainOne() throws {
        let plain = try quantizedBFloat16Model()
        let prepared = try quantizedBFloat16Model()
        try prepared.prepare()
        assertBitIdentical(
            try prefillThenDecode(prepared, prefill: 4), try prefillThenDecode(plain, prefill: 4),
            "bfloat16")
    }

    /// A float32 copy of a bfloat16 router gives the logits of the promoted router, at the
    /// released router size, for decode and prefill rows.
    func testFloat32RouterCopyMatchesThePromotedRouter() {
        MLXRandom.seed(11)
        let router = Linear(weight: (MLXRandom.normal([256, 2048]) * 0.02).asType(.bfloat16))
        let copy = Linear(weight: router.weight.asType(.float32))
        for rows in [1, 7, 300] {
            let x = MLXRandom.normal([1, rows, 2048]).asType(.bfloat16).asType(.float32)
            XCTAssertTrue(arrayEqual(copy(x), router(x)).item(Bool.self), "\(rows) rows")
        }
    }

    /// The last prefill chunk projects only the rows the last logits need, in the text
    /// model and in the vision model.
    func testNextTokenLogitsKeepTheLastRowAndTheCache() throws {
        let vlm = try quantizedModel()
        try vlm.prepare()
        let llm = Qwen4ExpModel(
            try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: configurationData))
        try load(llm, try llm.sanitize(weights: referenceCheckpoint()))
        quantizeProjections(llm)
        try llm.prepare()

        let models: [(String, any LanguageModel)] = [("vlm", vlm), ("llm", llm)]
        for (label, model) in models {
            for count in [1, 97, 300, 512, 513] {
                let text = LMInput.Text(
                    tokens: MLXArray((0 ..< count).map { Int32(200 + ($0 * 13 + 7) % 480) })
                        .reshaped(1, count))
                let a = try model.newCache(parameters: nil)
                let b = try model.newCache(parameters: nil)
                let expected = model(text, cache: a, state: nil).logits
                let actual = model.nextTokenLogits(text, cache: b, state: nil).logits
                if (97 ... 512).contains(count) {
                    XCTAssertLessThanOrEqual(actual.dim(1), 96, "\(label) \(count)")
                }
                XCTAssertTrue(
                    arrayEqual(actual[0..., -1, 0...], expected[0..., -1, 0...]).item(Bool.self),
                    "\(label) \(count)")
                let (left, right) = (
                    KVCacheTree.leaves(in: a, includingAuxiliary: true),
                    KVCacheTree.leaves(in: b, includingAuxiliary: true)
                )
                XCTAssertEqual(left.count, right.count)
                for (x, y) in zip(left, right) {
                    XCTAssertEqual(x.cache.state.map(\.dtype), y.cache.state.map(\.dtype))
                    for (u, v) in zip(x.cache.state, y.cache.state) {
                        XCTAssertTrue(
                            arrayEqual(u, v).item(Bool.self), "\(label) \(count) \(x.path)")
                    }
                }
            }
        }
    }

    /// Decoding sampled tokens keeps every cache array in the dtype the prompt gave it.
    func testDecodeKeepsTheCacheDtypes() throws {
        let model = try referenceModel()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) })
        let prefilled = try model.newCache(parameters: nil)
        eval(model(prompt.reshaped(1, -1), cache: prefilled))

        var iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model,
            parameters: .init(maxTokens: 4, temperature: 0))
        while iterator.next() != nil {}
        func dtypes(_ cache: [KVCache]) -> [[DType]] {
            KVCacheTree.leaves(in: cache, includingAuxiliary: true).map {
                $0.cache.state.map(\.dtype)
            }
        }
        XCTAssertEqual(dtypes(iterator.cache), dtypes(prefilled))
    }

    /// The hyper-connection kernels against the mlx operations they replace, bit for bit, each
    /// token as the operations compute it alone.
    func testHyperConnectionKernelsMatchTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The hyper-connection kernels need a Metal GPU")
        }
        let (streams, d, lowrank) = (4, 256, 64)
        for dtype in [DType.bfloat16, .float16] {
            for groupSize in [32, 64] {
                MLXRandom.seed(UInt64(groupSize))
                let down = Linear(streams * d, lowrank + streams, bias: false)
                let up = Linear(lowrank, streams * d, bias: false)
                for linear in [down, up] {
                    linear.update(parameters: linear.mapParameters { $0.asType(dtype) })
                }
                let quantizedDown = QuantizedLinear(down, groupSize: groupSize, bits: 4)
                let quantizedUp = QuantizedLinear(up, groupSize: groupSize, bits: 4)
                let normWeight = (MLXRandom.uniform(low: 0.5, high: 1.5, [streams * d])).asType(
                    dtype)
                for (rows, scale): (Int, Float) in [(1, 0.05), (1, 1), (1, 40), (3, 1), (8, 2)] {
                    let hyper = (MLXRandom.normal([1, rows, streams * d]) * scale).asType(dtype)
                    XCTAssertTrue(
                        qwen4ExpSupportsHyperConnection(
                            hyper, normWeight: normWeight, down: quantizedDown, up: quantizedUp,
                            streams: streams, lowrank: lowrank))
                    let (mixed, projected) = qwen4ExpHyperConnection(
                        hyper, normWeight: normWeight, eps: 1e-6, down: quantizedDown,
                        up: quantizedUp, streams: streams, lowrank: lowrank)

                    // Each token as the operations compute it alone.
                    let expected = (0 ..< rows).map { row -> (MLXArray, MLXArray) in
                        let normed =
                            MLXFast.rmsNorm(
                                hyper[0..., row ..< (row + 1)].reshaped(1, 1, streams, d),
                                weight: .mlxNone, eps: 1e-6
                            ).reshaped(1, 1, streams * d) * normWeight
                        let down = quantizedDown(normed)
                        let gate = silu(down[.ellipsis, ..<lowrank] / Float(streams))
                        let mixed =
                            (sigmoid(quantizedUp(gate)).reshaped(1, 1, streams, d)
                            * normed.reshaped(1, 1, streams, d)).mean(axis: -2)
                        return (down, mixed)
                    }
                    let expectedDown = concatenated(expected.map(\.0), axis: 1)
                    let expectedMixed = concatenated(expected.map(\.1), axis: 1)
                    let label = "\(dtype) group \(groupSize) rows \(rows) scale \(scale)"
                    XCTAssertTrue(
                        arrayEqual(projected.reshaped(-1), expectedDown.reshaped(-1)).item(
                            Bool.self), label)
                    XCTAssertTrue(
                        arrayEqual(mixed.reshaped(-1), expectedMixed.reshaped(-1)).item(Bool.self),
                        label)
                }
            }
        }
    }

    /// The Gated DeltaNet kernel against the mlx operations it replaces, for one token and for
    /// a verify step with its checkpoint: the conv states bit for bit, the output and the
    /// recurrent states within a few rounding steps of the input type. Metal's fast math may
    /// contract the multiply-adds of the two kernels differently on another GPU family.
    /// Measured on an M5 Max: with contraction off they move at most 0.2 steps; a decay 0.001
    /// too high fails the float16 cases, and 0.01 too high fails all of them.
    func testGatedDeltaNetKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The Gated DeltaNet kernel needs a Metal GPU")
        }
        let (keyHeads, valueHeads, dim, kernelSize) = (16, 32, 128, 4)
        let channels = 2 * keyHeads * dim + valueHeads * dim
        for dtype in [DType.bfloat16, .float16] {
            let step = try XCTUnwrap(dtype.finfo).eps
            func close(_ actual: MLXArray, _ expected: MLXArray, steps: Double) -> Bool {
                let (actual, expected) = (
                    actual.asType(.float32).reshaped(-1), expected.asType(.float32).reshaped(-1)
                )
                let bound = steps * step * Double(abs(expected).max().item(Float.self))
                return allClose(actual, expected, rtol: 0, atol: bound).item(Bool.self)
            }
            for (tokens, split, scale): (Int, Int?, Float) in [
                (1, nil, 0.3), (1, nil, 3), (2, 1, 1), (5, 3, 2), (8, nil, 1),
            ] {
                MLXRandom.seed(7)
                func random(_ shape: [Int], _ s: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape) * s).asType(dtype)
                }
                let qkv = random([1, tokens, channels], scale)
                let z = random([1, tokens, valueHeads * dim], scale)
                let b = random([1, tokens, valueHeads], scale)
                let a = random([1, tokens, valueHeads], scale)
                let convState = random([1, kernelSize - 1, channels], scale)
                let convWeight = random([channels, kernelSize, 1], 0.5)
                let aLog = random([valueHeads], 0.5)
                let dtBias = random([valueHeads], 0.5)
                let normWeight = random([dim], 0.2) + 1
                let state = MLXRandom.normal([1, valueHeads, dim, dim]) * 0.1
                XCTAssertTrue(
                    qwen4ExpSupportsGatedDeltaNet(
                        qkv: qkv, convState: convState, state: state, convWeight: convWeight,
                        parameters: [z, b, a, aLog, dtBias, normWeight], keyHeads: keyHeads,
                        valueHeads: valueHeads, keyHeadDim: dim, valueHeadDim: dim,
                        sigmoidGate: true))
                let fused = qwen4ExpGatedDeltaNet(
                    qkv: qkv, z: z, b: b, a: a, convState: convState, convWeight: convWeight,
                    aLog: aLog, dtBias: dtBias, state: state, normWeight: normWeight,
                    keyHeads: keyHeads, valueHeads: valueHeads, keyHeadDim: dim,
                    valueHeadDim: dim, normEps: 1e-6, checkpointAfter: split)

                let convInput = concatenated([convState, qkv], axis: 1)
                let convOut = silu(conv1d(convInput, convWeight, groups: channels))
                let parts = MLX.split(
                    convOut, indices: [keyHeads * dim, 2 * keyHeads * dim], axis: -1)
                let invScale = pow(Float(dim), -0.5)
                let eps = 1e-6 * invScale * invScale
                let q =
                    MLXArray(invScale * invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[0].reshaped(1, tokens, keyHeads, dim), weight: .mlxNone, eps: eps)
                let k =
                    MLXArray(invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[1].reshaped(1, tokens, keyHeads, dim), weight: .mlxNone, eps: eps)
                let v = parts[2].reshaped(1, tokens, valueHeads, dim)
                let (out, expectedState) = gatedDeltaUpdate(
                    q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state)
                let normed = MLXFast.rmsNorm(out, weight: normWeight, eps: 1e-6)
                let expected =
                    (normed * sigmoid(z.reshaped(1, tokens, valueHeads, dim).asType(.float32)))
                    .asType(dtype)

                let label = "\(dtype) \(tokens) tokens scale \(scale)"
                XCTAssertGreaterThan(abs(fused.y).max().item(Float.self), 0, label)
                XCTAssertTrue(close(fused.y, expected, steps: 2), label)
                XCTAssertTrue(
                    arrayEqual(fused.convState, convInput[0..., tokens...]).item(Bool.self), label)
                XCTAssertTrue(close(fused.state, expectedState, steps: 1), label)
                if let split {
                    let (_, checkpointState) = gatedDeltaUpdate(
                        q: q[0..., ..<split], k: k[0..., ..<split], v: v[0..., ..<split],
                        a: a[0..., ..<split], b: b[0..., ..<split], aLog: aLog, dtBias: dtBias,
                        state: state)
                    let checkpoint = try XCTUnwrap(fused.checkpoint, label)
                    XCTAssertTrue(
                        arrayEqual(
                            checkpoint.0, convInput[0..., split ..< (split + kernelSize - 1)]
                        )
                        .item(Bool.self), label)
                    XCTAssertTrue(close(checkpoint.1, checkpointState, steps: 1), label)
                } else {
                    XCTAssertNil(fused.checkpoint, label)
                }
            }
        }
    }

    /// The MoE combine kernel against the softmax, unsort, weighted sum and shared gate it
    /// replaces, eager and compiled as the model runs them, bit for bit.
    func testMoECombineKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The MoE combine kernel needs a Metal GPU")
        }
        let combine = compile(shapeless: true) {
            (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
            (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
        }
        // The model's compiled hyper-connection inject, for 4 streams.
        let injectStreams = compile(shapeless: true) {
            (hyper: MLXArray, x: MLXArray, inject: MLXArray) in
            hyper + x * (2 * sigmoid(inject / Float(4)))
        }
        let hidden = 512
        for (dtype, tokens, k, sorts) in [
            (DType.bfloat16, 300, 8, true), (.float16, 300, 8, true), (.bfloat16, 1, 8, false),
            (.bfloat16, 7, 4, true),
        ] {
            MLXRandom.seed(5)
            let sorted = (MLXRandom.normal([tokens * k, 1, hidden]) * 4).asType(dtype)
            let inverse =
                sorts
                ? MLXRandom.permutation(tokens * k).asType(.uint32)
                : MLXArray.arange(0, tokens * k, dtype: .uint32)
            let logits = MLXRandom.normal([1, tokens, k]) * 3
            let sharedGate = MLXRandom.normal([1, tokens, 1]).asType(dtype)
            let shared = MLXRandom.normal([1, tokens, hidden]).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombine(
                    sorted: sorted, inverseOrder: inverse, logits: logits,
                    sharedGate: sharedGate, shared: shared))
            let fused = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared)

            let routed = scatterUnsort(x: sorted, invOrder: inverse, shape: [1, tokens, k])
                .squeezed(axis: -2)
            let w = expandedDimensions(softmax(logits, axis: -1), axis: -1)
            let eager =
                (routed * w).sum(axis: -2).asType(dtype) + sigmoid(sharedGate) * shared
            let label = "\(dtype) \(tokens)x\(k)"
            XCTAssertTrue(arrayEqual(fused, eager).item(Bool.self), "\(label) eager")
            XCTAssertTrue(
                arrayEqual(fused, combine(routed, w, sharedGate, shared)).item(Bool.self),
                "\(label) compiled")

            // Injected into 4 hyper-connection streams.
            let streams = 4
            let hyper = MLXRandom.normal([1, tokens, streams * hidden]).asType(dtype)
            let inject = (MLXRandom.normal([1, tokens, streams]) * 3).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombineInject(
                    shared: shared, hyper: hyper, inject: inject, streams: streams))
            let injected = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared, residual: (hyper, inject, streams))
            let expected = injectStreams(
                hyper.reshaped(1, tokens, streams, hidden), expandedDimensions(eager, axis: -2),
                expandedDimensions(inject, axis: -1)
            ).reshaped(1, tokens, streams * hidden)
            XCTAssertTrue(arrayEqual(injected, expected).item(Bool.self), "\(label) injected")
        }
    }

    /// The hyper-connection step against the compiled inject, then the mixer operations, bit
    /// for bit, each token as the operations compute it alone: the new streams, the down
    /// projection and the mixed streams.
    func testHyperConnectionStepMatchesInjectThenMixer() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The hyper-connection kernels need a Metal GPU")
        }
        let streams = 4
        let injectStreams = compile(shapeless: true) {
            (hyper: MLXArray, x: MLXArray, inject: MLXArray) in
            hyper + x * (2 * sigmoid(inject / Float(4)))
        }
        for (d, lowrank, groupSize, dtype) in [
            (256, 64, 32, DType.bfloat16), (256, 64, 64, .float16), (2048, 256, 64, .bfloat16),
        ] {
            MLXRandom.seed(UInt64(d + groupSize))
            let down = Linear(streams * d, lowrank + streams, bias: false)
            let up = Linear(lowrank, streams * d, bias: false)
            for linear in [down, up] {
                linear.update(parameters: linear.mapParameters { $0.asType(dtype) })
            }
            let quantizedDown = QuantizedLinear(down, groupSize: groupSize, bits: 4)
            let quantizedUp = QuantizedLinear(up, groupSize: groupSize, bits: 4)
            let normWeight = MLXRandom.uniform(low: 0.5, high: 1.5, [streams * d]).asType(dtype)
            for (tokens, scale): (Int, Float) in [(1, 0.05), (1, 1), (1, 40), (3, 1)] {
                let hyper = (MLXRandom.normal([1, tokens, streams * d]) * scale).asType(dtype)
                let y = MLXRandom.normal([1, tokens, d]).asType(dtype)
                let inject = (MLXRandom.normal([1, tokens, streams]) * 3).asType(dtype)
                XCTAssertTrue(
                    qwen4ExpSupportsHyperConnectionStep(
                        hyper, injecting: y, inject: inject, normWeight: normWeight,
                        down: quantizedDown, up: quantizedUp, streams: streams, lowrank: lowrank))
                let step = qwen4ExpHyperConnectionStep(
                    hyper, injecting: y, inject: inject, normWeight: normWeight, eps: 1e-6,
                    down: quantizedDown, up: quantizedUp, streams: streams, lowrank: lowrank)

                let updated = injectStreams(
                    hyper.reshaped(1, tokens, streams, d), expandedDimensions(y, axis: -2),
                    expandedDimensions(inject, axis: -1)
                ).reshaped(1, tokens, streams * d)
                // Each token as the operations compute it alone.
                let expected = (0 ..< tokens).map { token -> (MLXArray, MLXArray) in
                    let normed =
                        MLXFast.rmsNorm(
                            updated[0..., token ..< (token + 1)].reshaped(1, 1, streams, d),
                            weight: .mlxNone, eps: 1e-6
                        ).reshaped(1, 1, streams * d) * normWeight
                    let down = quantizedDown(normed)
                    let gate = silu(down[.ellipsis, ..<lowrank] / Float(streams))
                    let mixed =
                        (sigmoid(quantizedUp(gate)).reshaped(1, 1, streams, d)
                        * normed.reshaped(1, 1, streams, d)).mean(axis: -2)
                    return (down, mixed)
                }
                let expectedDown = concatenated(expected.map(\.0), axis: 1)
                let expectedMixed = concatenated(expected.map(\.1), axis: 1)
                let label = "\(dtype) d \(d) group \(groupSize) \(tokens)x scale \(scale)"
                XCTAssertTrue(arrayEqual(step.hyper, updated).item(Bool.self), label)
                XCTAssertTrue(
                    arrayEqual(step.down.reshaped(-1), expectedDown.reshaped(-1)).item(Bool.self),
                    label)
                XCTAssertTrue(
                    arrayEqual(step.mixed.reshaped(-1), expectedMixed.reshaped(-1)).item(Bool.self),
                    label)
            }
        }
    }

    /// The router kernel against the float32 router it replaces, bit for bit, each token as the
    /// router computes it alone.
    func testRouterKernelMatchesTheFloat32Router() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The router kernel needs a Metal GPU")
        }
        for (dtype, experts, hidden) in [
            (DType.bfloat16, 256, 2048), (.float16, 64, 512), (.bfloat16, 30, 128),
        ] {
            MLXRandom.seed(UInt64(experts))
            let weight = (MLXRandom.normal([experts, hidden]) * 0.05).asType(dtype)
            let router = Linear(weight: weight.asType(.float32))
            for (tokens, scale): (Int, Float) in [(1, 0.1), (1, 1), (1, 30), (3, 1)] {
                let x = (MLXRandom.normal([1, tokens, hidden]) * scale).asType(dtype)
                XCTAssertTrue(qwen4ExpSupportsRouterLogits(x, weight: weight))
                // Each token as the router computes it alone.
                let expected = concatenated(
                    (0 ..< tokens).map { router(x[0..., $0 ..< ($0 + 1)].asType(.float32)) },
                    axis: 1)
                XCTAssertTrue(
                    arrayEqual(qwen4ExpRouterLogits(x, weight: weight), expected).item(Bool.self),
                    "\(dtype) \(experts)x\(hidden) \(tokens)x scale \(scale)")
            }
        }
    }

    /// The MoE decode kernels against the expert gathers, the shared expert and the combine
    /// kernel with its inject, bit for bit, each token as one-token decoding computes it.
    func testMoEDecodeKernelsMatchTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The MoE decode kernels need a Metal GPU")
        }
        let (hidden, intermediate, experts, streams) = (512, 512, 16, 4)
        for (dtype, k, tokens) in [
            (DType.bfloat16, 8, 1), (.float16, 8, 1), (.bfloat16, 4, 1), (.bfloat16, 8, 3),
        ] {
            MLXRandom.seed(UInt64(k + 11))
            let switchGLU = SwitchGLU(
                inputDims: hidden, hiddenDims: intermediate, numExperts: experts)
            let sharedGate = Linear(hidden, intermediate, bias: false)
            let sharedUp = Linear(hidden, intermediate, bias: false)
            let sharedDown = Linear(intermediate, hidden, bias: false)
            let sharedExpertGate = Linear(hidden, 1, bias: false)
            for module in [switchGLU, sharedGate, sharedUp, sharedDown, sharedExpertGate]
                as [Module]
            {
                module.update(parameters: module.mapParameters { $0.asType(dtype) * 0.5 })
            }
            quantize(model: switchGLU, groupSize: 64, bits: 4)
            let shared = [sharedGate, sharedUp, sharedDown, sharedExpertGate].map {
                QuantizedLinear($0, groupSize: 64, bits: 4)
            }
            let weights = try XCTUnwrap(
                Qwen4ExpMoEDecodeWeights(
                    gate: switchGLU.gateProj, up: switchGLU.upProj, down: switchGLU.downProj,
                    sharedGate: shared[0], sharedUp: shared[1], sharedDown: shared[2],
                    sharedExpertGate: shared[3], dtype: dtype))

            let x = MLXRandom.normal([1, tokens, hidden]).asType(dtype)
            let indices = concatenated(
                (0 ..< tokens).map { _ in
                    MLXRandom.permutation(experts)[..<k].asType(.uint32).reshaped(1, 1, k)
                }, axis: 1)
            let logits = MLXRandom.normal([1, tokens, k]) * 3
            let hyper = MLXRandom.normal([1, tokens, streams * hidden]).asType(dtype)
            let inject = (MLXRandom.normal([1, tokens, streams]) * 3).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoEDecode(
                    x, indices: indices, logits: logits, hyper: hyper, inject: inject,
                    streams: streams))
            let actual = qwen4ExpMoEDecode(
                x, indices: indices, logits: logits, weights: weights, hyper: hyper,
                inject: inject, streams: streams)

            // Each token as one-token decoding computes it.
            let expected = concatenated(
                (0 ..< tokens).map { t -> MLXArray in
                    let x = x[0..., t ..< (t + 1)]
                    let routed = switchGLU(x, indices[0..., t ..< (t + 1)])
                    let sharedOut = shared[2](swiGLU(shared[0](x), shared[1](x)))
                    return qwen4ExpMoECombine(
                        sorted: routed.reshaped(k, 1, hidden),
                        inverseOrder: MLXArray.arange(0, k, dtype: .uint32),
                        logits: logits[0..., t ..< (t + 1)], sharedGate: shared[3](x),
                        shared: sharedOut,
                        residual: (
                            hyper[0..., t ..< (t + 1)], inject[0..., t ..< (t + 1)], streams
                        ))
                }, axis: 1)
            XCTAssertTrue(
                arrayEqual(actual, expected).item(Bool.self), "\(dtype) top \(k) \(tokens)x")
        }
    }

    func testNGramTablesAreEveryPLETable() throws {
        let configuration = try configuration()
        let model = Qwen4MoE(configuration)
        let text = configuration.text.text
        let tables = model.model.ngramTables.map(ObjectIdentifier.init)
        let expected = model.namedModules()
            .filter { $0.0.contains(".ple.ple_embedding.ngram_embedding.") }
            .map { ObjectIdentifier($0.1) }
        XCTAssertEqual(
            tables.count, text.pleLayerIds.count * (text.ngramSize - 1) * text.headsPerNgram)
        XCTAssertEqual(Set(tables), Set(expected))
        XCTAssertEqual(tables.count, expected.count)
    }

    func testInputOnlyTablesAreTheNGramAndUntiedTokenTables() throws {
        for tied in [false, true] {
            let json = Qwen4MoEReferenceValues.configuration.replacingOccurrences(
                of: "\"ngram_size\": 3,",
                with: "\"ngram_size\": 3, \"tie_word_embeddings\": \(tied),")
            let configuration = try JSONDecoder.json5().decode(
                Qwen4MoEConfiguration.self, from: Data(json.utf8))
            let text = configuration.text.text
            XCTAssertEqual(text.tieWordEmbeddings, tied)
            let models: [any InputOnlyEmbeddingsProviding] = [
                Qwen4MoE(configuration), Qwen4ExpModel(configuration.text),
            ]
            for model in models {
                let names = model.inputOnlyEmbeddings.compactMap { table in
                    model.namedModules().first { $0.1 === table }?.0
                }
                XCTAssertEqual(names.count, model.inputOnlyEmbeddings.count)
                let ngram = names.filter { $0.contains(".ple.ple_embedding.ngram_embedding.") }
                XCTAssertEqual(
                    ngram.count, text.pleLayerIds.count * (text.ngramSize - 1) * text.headsPerNgram)
                XCTAssertEqual(
                    Set(names).subtracting(ngram), tied ? [] : ["model.embed_tokens"], "\(model)")
            }
        }
    }

    /// File-backed tables skip the n-gram kernel, and still give the logits of resident ones
    /// bit for bit.
    func testFileBackedTablesMatchResidentOnes() throws {
        let resident = try quantizedBFloat16Model()
        let backed = try quantizedBFloat16Model()
        let headsPerNgram = try configuration().text.text.headsPerNgram
        XCTAssertTrue(
            qwen4ExpSupportsNGramEmbedding(resident.model.ngramTables, headsPerNgram: headsPerNgram)
        )
        XCTAssertEqual(
            try prepareEmbeddingStorage(
                in: backed, directory: FileManager.default.temporaryDirectory),
            backed.inputOnlyEmbeddings.count)
        XCTAssertTrue(backed.inputOnlyEmbeddings.allSatisfy { $0 is FileBackedQuantizedEmbedding })
        XCTAssertFalse(
            qwen4ExpSupportsNGramEmbedding(backed.model.ngramTables, headsPerNgram: headsPerNgram))
        try resident.prepare()
        try backed.prepare()
        assertBitIdentical(
            try prefillThenDecode(backed, prefill: 4), try prefillThenDecode(resident, prefill: 4),
            "file-backed")
    }

    /// The n-gram embedding kernel against the int64 hash and the table lookups it replaces,
    /// bit for bit, with EOS tokens that cut the n-grams.
    func testNGramEmbeddingKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The n-gram embedding kernel needs a Metal GPU")
        }
        let (ngramSize, headsPerNgram, eos, dims) = (3, 2, 7, 64)
        let sizes = [1009, 1013, 1019, 1021]
        let multipliers: [Int64] = [1_000_003, 998_244_353, 3_000_017]
        for dtype in [DType.bfloat16, .float16] {
            MLXRandom.seed(9)
            let tables = sizes.map { rows -> Embedding in
                let table = Embedding(embeddingCount: rows, dimensions: dims)
                table.update(parameters: table.mapParameters { $0.asType(dtype) })
                return QuantizedEmbedding(table, groupSize: 32, bits: 4)
            }
            XCTAssertTrue(qwen4ExpSupportsNGramEmbedding(tables, headsPerNgram: headsPerNgram))
            for (batch, length) in [(1, 1), (1, 9), (2, 33)] {
                var history = MLXRandom.randInt(
                    low: 0, high: 5000, [batch, ngramSize - 1 + length], type: Int32.self)
                history = MLX.where(
                    MLXRandom.uniform(0 ..< 1, history.shape) .< 0.2, MLXArray(Int32(eos)),
                    history)
                let actual = qwen4ExpNGramEmbedding(
                    history: history, tables: tables, multipliers: multipliers, sizes: sizes,
                    ngramSize: ngramSize, headsPerNgram: headsPerNgram, eos: eos)

                // x[t], x[t-1], x[t-2]; past an EOS, older tokens read as EOS.
                let h = history.asType(.int64)
                let t0 = h[0..., 2...]
                let t1 = h[0..., 1 ..< (1 + length)]
                let t2 = MLX.where(t1 .== eos, MLXArray(Int64(eos)), h[0..., 0 ..< length])
                let bigram = (t0 * multipliers[0]) ^ (t1 * multipliers[1])
                let trigram = bigram ^ (t2 * multipliers[2])
                let rows = [bigram, bigram, trigram, trigram].enumerated().map { i, hash in
                    hash % Int64(sizes[i])
                }
                let expected = concatenated(
                    zip(tables, rows).map { table, row in table(row) }, axis: -1)
                XCTAssertTrue(
                    arrayEqual(actual, expected).item(Bool.self), "\(dtype) \(batch)x\(length)")
            }
        }
    }

    /// The QSA decode kernels against the block scores and softmax attention over the
    /// gathered rows they replace, for one and for a few query rows.
    func testQSADecodeKernelsMatchGatheredAttention() throws {
        let (heads, kvHeads, dims, indexerHeads, indexerDims) = (16, 2, 256, 4, 128)
        guard
            qwen4ExpSupportsQSADecode(
                heads: heads, kvHeads: kvHeads, dims: dims, indexerDims: indexerDims,
                dtype: .bfloat16)
        else {
            throw XCTSkip("The QSA decode kernels need a Metal GPU")
        }
        let (ratio, capacity, picks) = (4, 768, 40)
        for (rows, first) in [(1, 529), (3, 526)] {
            MLXRandom.seed(UInt64(rows))
            let blockCount = (first + rows) / ratio

            // Scores: row s sees the blocks complete before position first + s.
            let indexerQueries = MLXRandom.normal([indexerHeads, rows, indexerDims]).asType(
                .bfloat16)
            let pooled = MLXRandom.normal([blockCount, indexerDims]).asType(.bfloat16)
            let scores = qwen4ExpQSABlockScores(
                queries: indexerQueries, keys: pooled, first: first, ratio: ratio)
            for row in 0 ..< rows {
                let visible = (first + row + 1) / ratio
                let expected =
                    maximum(
                        matmul(
                            indexerQueries[0..., row].asType(.float32),
                            pooled[..<visible].asType(.float32).T), 0
                    ).sum(axis: 0) / Float(indexerDims).squareRoot()
                XCTAssertTrue(
                    allClose(scores[row, ..<visible], expected, rtol: 1e-5, atol: 1e-5).item(
                        Bool.self), "scores row \(row)")
                if visible < blockCount {
                    XCTAssertEqual(scores[row, visible...].max().item(Float.self), -.infinity)
                }
            }

            let queries = MLXRandom.normal([1, heads, rows, dims]).asType(.bfloat16)
            let keys = MLXRandom.normal([1, kvHeads, capacity, dims]).asType(.bfloat16)
            let values = MLXRandom.normal([1, kvHeads, capacity, dims]).asType(.bfloat16)
            // Each row picks among all blocks; a pick it cannot see yet is skipped.
            let top = concatenated(
                (0 ..< rows).map { _ in
                    MLXRandom.permutation(blockCount)[..<picks].asType(.uint32).reshaped(1, picks)
                }, axis: 0)
            let scale = 1 / Float(dims).squareRoot()
            let actual = qwen4ExpQSADecodeAttention(
                queries: queries, keys: keys, values: values, top: top, first: first,
                ratio: ratio, scale: scale)

            let group = heads / kvHeads
            for row in 0 ..< rows {
                let length = first + row + 1
                let own = length / ratio
                // The rows of the picked blocks it can see, then its own block up to it.
                let blocks = concatenated([top[row].asType(.int32), MLXArray([Int32(own)])])
                let tokens =
                    (expandedDimensions(blocks, axis: -1) * Int32(ratio)
                    + MLXArray.arange(0, ratio, dtype: .int32)).reshaped(-1)
                let valid =
                    tokens .< Int32(length)
                    .&& repeated(blocks .<= Int32(own), count: ratio)
                let rowsRead = MLX.where(valid, tokens, 0)
                let expected = concatenated(
                    (0 ..< kvHeads).map { g -> MLXArray in
                        let k = take(keys[0, g], rowsRead, axis: 0).asType(.float32)
                        let v = take(values[0, g], rowsRead, axis: 0).asType(.float32)
                        let q = queries[0, (g * group) ..< ((g + 1) * group), row].asType(
                            .float32)
                        let s = MLX.where(valid, matmul(q, k.T) * scale, MLXArray(-Float.infinity))
                        return matmul(softmax(s, axis: -1), v)
                    }, axis: 0)
                let difference = abs(actual[0, 0..., row].asType(.float32) - expected).max().item(
                    Float.self)
                XCTAssertLessThan(difference, 2e-2, "\(rows) rows, row \(row)")
            }
        }
    }

    // MARK: - MTP

    private func textModel() throws -> Qwen4ExpModel {
        let model = Qwen4ExpModel(try configuration().text)
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        return model
    }

    /// A verify step keeps the caches of its first token: rewound by its second token, they
    /// match a step of the first token alone.
    func testVerifyCheckpointRewindsToTheFirstToken() throws {
        let model = try referenceModel()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) }).reshaped(1, -1)
        let verified = try model.newCache(parameters: nil)
        eval(model(prompt, cache: verified))
        let single = verified.map { $0.copy() }

        let step = MLXArray([Int32(321), Int32(654)]).reshaped(1, 2)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpCacheCheckpointIndexKey] = 1
        let output = model(LMInput.Text(tokens: step), cache: verified, state: state)
        XCTAssertEqual(output.state?[mtpLastHiddenStatesKey]?.shape, [1, 2, 4 * 64])
        eval(output.logits)
        XCTAssertEqual(rewindSpeculativePromptCache(verified, numTokens: 1), 1)
        eval(model(step[0..., ..<1], cache: single))

        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        let left = KVCacheTree.leaves(in: verified, includingAuxiliary: true)
        let right = KVCacheTree.leaves(in: single, includingAuxiliary: true)
        XCTAssertEqual(left.count, right.count)
        for (x, y) in zip(left, right) {
            XCTAssertEqual(x.cache.offset, y.cache.offset, "\(x.path)")
            XCTAssertEqual(x.cache.state.map(\.shape), y.cache.state.map(\.shape), "\(x.path)")
            for (u, v) in zip(x.cache.state, y.cache.state) {
                XCTAssertTrue(
                    allClose(u, v, rtol: tolerance, atol: tolerance).item(Bool.self), "\(x.path)")
            }
        }
    }

    /// Greedy decoding with MTP writes the tokens plain decoding writes, the drafts rejected
    /// and rewound round after round, for the text and the vision target, and for a prompt
    /// longer than one prefill chunk of the head.
    func testMTPDecodingWritesTheGreedyTokens() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let parameters = GenerateParameters(maxTokens: 16, temperature: 0)
        for length in [9, 600] {
            let prompt = MLXArray((0 ..< length).map { Int32(200 + $0 * 31 % 9000) })
            for (target, model) in targets {
                let label = "\(target), \(length) tokens"
                MLXRandom.seed(9)
                let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
                eval(drafter)

                var plain = try TokenIterator(
                    input: LMInput(tokens: prompt), model: model, parameters: parameters)
                var expected = [Int]()
                while let token = plain.next() { expected.append(token) }

                var speculative = try MTPSpeculativeTokenIterator(
                    input: LMInput(tokens: prompt), mainModel: model, drafter: drafter,
                    parameters: parameters, blockSize: 2)
                var tokens = [Int]()
                while let token = speculative.next() { tokens.append(token) }

                XCTAssertEqual(tokens, expected, label)
                XCTAssertGreaterThan(speculative.proposedDraftTokens, 0, label)
                XCTAssertNil(speculative.passthroughReason, label)
            }
        }
    }

    /// A drafter's prompt prefill in chunks gives the streams of every row and the logits of
    /// the last row of one forward, for the text and the vision target.
    func testDrafterPrefillCollectsTheStreamsOfEveryChunk() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let prompt = MLXArray((0 ..< 11).map { Int32(200 + $0 * 31) })
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        for (label, model) in targets {
            func prefill(_ parameters: PrefillParameters) throws -> LMOutput? {
                let cache = try model.newCache(parameters: nil)
                let result = try model.prepare(
                    LMInput(tokens: prompt), cache: cache, state: state, prefill: parameters)
                guard case .logits(let output) = result else { return nil }
                return output
            }
            let whole = try XCTUnwrap(prefill(PrefillParameters(chunking: .unchunked)), label)
            let chunked = try XCTUnwrap(prefill(PrefillParameters(stepSize: 4)), label)
            XCTAssertEqual(whole.logits.shape, [1, 1, 10000], label)
            XCTAssertEqual(chunked.logits.shape, whole.logits.shape, label)
            let streams = [whole, chunked].compactMap { $0.state?[mtpLastHiddenStatesKey] }
            XCTAssertEqual(streams.map(\.shape), [[1, 11, 4 * 64], [1, 11, 4 * 64]], label)
            XCTAssertTrue(
                allClose(chunked.logits, whole.logits, rtol: tolerance, atol: tolerance)
                    .item(Bool.self), label)
            XCTAssertTrue(
                allClose(streams[1], streams[0], rtol: tolerance, atol: tolerance)
                    .item(Bool.self), label)
        }
    }

    /// MTP decoding keeps the caller's prefill chunks and writes the greedy tokens.
    func testMTPDecodingKeepsThePrefillChunks() throws {
        final class ProgressLog: @unchecked Sendable {
            var processed = [Int]()
        }
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let prompt = LMInput(tokens: MLXArray((0 ..< 10).map { Int32(200 + $0 * 31) }))
        for (label, model) in targets {
            XCTAssertEqual(
                (model as? any MTPChunkedPromptPrefillModel)?.supportsChunkedPromptPrefill, true,
                label)
            MLXRandom.seed(9)
            let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
            eval(drafter)
            let log = ProgressLog()
            var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
            parameters.prefill = PrefillParameters(
                stepSize: 4, progress: { processed, _ in log.processed.append(processed) })

            var plain = try TokenIterator(input: prompt, model: model, parameters: parameters)
            let expected = Array(AnyIterator { plain.next() })

            log.processed.removeAll()
            var speculative = try MTPSpeculativeTokenIterator(
                input: prompt, mainModel: model, drafter: drafter, parameters: parameters,
                blockSize: 2)
            let tokens = Array(AnyIterator { speculative.next() })

            XCTAssertEqual(log.processed, [3, 6, 9, 10], label)
            XCTAssertEqual(tokens, expected, label)
            XCTAssertNil(speculative.passthroughReason, label)
            XCTAssertGreaterThan(speculative.proposedDraftTokens, 0, label)
        }
    }

    /// A chunked MTP prefill pauses at each checkpoint, and each checkpoint keeps the streams of
    /// the last row it holds, as one forward over the prompt has them. Progress counts the whole
    /// prompt across the pieces.
    func testChunkedMTPPrefillRecordsCheckpointsWithTheirStreams() throws {
        final class ProgressLog: @unchecked Sendable {
            var processed = [Int]()
        }
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let prompt = MLXArray((0 ..< 11).map { Int32(200 + $0 * 31) })
        var emitting = LMOutput.State()
        emitting[mtpEmitFlagKey] = true
        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        for (label, model) in targets {
            let streams = try XCTUnwrap(
                model(LMInput.Text(tokens: prompt[.newAxis]), cache: nil, state: emitting)
                    .state?[mtpLastHiddenStatesKey], label)
            let text = try configuration().text
            let drafter = withRandomState(MLXRandom.RandomState(seed: 9)) {
                Qwen4ExpMTPDraftModel(text)
            }
            eval(drafter)
            let log = ProgressLog()
            var parameters = GenerateParameters(maxTokens: 8, temperature: 0)
            parameters.prefill = PrefillParameters(
                stepSize: 4, progress: { processed, _ in log.processed.append(processed) })

            var plain = try TokenIterator(
                input: LMInput(tokens: prompt), model: model, parameters: parameters)
            let expected = Array(AnyIterator { plain.next() })

            log.processed.removeAll()
            var speculative = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: prompt), mainModel: model, drafter: drafter,
                mainCacheStorage: KVCacheStorage(
                    try model.newCache(parameters: parameters),
                    plan: try parameters.kvCachePlan()),
                parameters: parameters, blockSize: 2, checkpointsAt: [3, 9])
            XCTAssertEqual(
                speculative.prefillCheckpoints.map(\.cache.processedTokenCount), [3, 9], label)
            XCTAssertEqual(log.processed, [2, 3, 6, 8, 9, 10, 11], label)
            for (checkpoint, position) in zip(speculative.prefillCheckpoints, [3, 9]) {
                let boundary = try XCTUnwrap(checkpoint.boundaryHidden, label)
                XCTAssertTrue(
                    allClose(
                        boundary, streams[0..., (position - 1) ..< position, 0...],
                        rtol: tolerance, atol: tolerance
                    ).item(Bool.self), "\(label), checkpoint at \(position)")
            }
            let tokens = Array(AnyIterator { speculative.next() })
            XCTAssertEqual(tokens, expected, label)
            XCTAssertNil(speculative.passthroughReason, label)
            XCTAssertGreaterThan(speculative.proposedDraftTokens, 0, label)
        }
    }

    /// A head that returns to an earlier boundary holds the caches of one that stopped there, so
    /// it drafts the same after the same suffix.
    func testDrafterRewindsToAnEarlierBoundary() throws {
        let configuration = try configuration()
        let seed = MLXRandom.RandomState(seed: 9)
        let drafters: [(String, any LanguageModel, any ResumableMTPDrafterModel)] = [
            (
                "vlm", try referenceModel(),
                withRandomState(seed) { Qwen4MoEMTPDraftModel(configuration.text) }
            ),
            (
                "llm", try textModel(),
                withRandomState(seed) { Qwen4ExpMTPDraftModel(configuration.text) }
            ),
        ]
        let sampler = GenerateParameters(temperature: 0).sampler()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) }).reshaped(1, -1)
        var emitting = LMOutput.State()
        emitting[mtpEmitFlagKey] = true
        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        for (label, target, drafter) in drafters {
            eval(drafter as! Module)
            let streams = try XCTUnwrap(
                target(LMInput.Text(tokens: prompt), cache: nil, state: emitting)
                    .state?[mtpLastHiddenStatesKey], label)
            func canonical(through length: Int, bonus: Int32) -> MTPDrafterState {
                var state = drafter.makeState(parameters: nil)
                drafter.prepareDrafterState(
                    target: target, promptTokens: prompt[0..., ..<length],
                    targetHidden: streams[0..., ..<length, 0...], firstBonus: MLXArray([bonus]),
                    positionDeltas: nil, state: &state, sampler: sampler)
                XCTAssertTrue(
                    drafter.finalizeDrafterState(
                        target: target,
                        targetBoundaryHidden: streams[0..., (length - 1) ..< length, 0...],
                        targetProcessedTokenCount: length, discardedTargetTokens: 0,
                        positionDeltas: nil, state: &state), label)
                return state
            }

            var stopped = canonical(through: 4, bonus: 7)
            var rewound = canonical(through: 9, bonus: 7)
            XCTAssertTrue(drafter.rewindDrafterState(by: 5, state: &rewound), label)
            XCTAssertEqual(rewound.nextPosition, 3, label)

            func resume(_ state: inout MTPDrafterState) -> MLXArray? {
                guard
                    drafter.resumeDrafterState(
                        target: target, suffixTokens: prompt[0..., 4...],
                        suffixTargetHidden: streams[0..., 4..., 0...],
                        targetBoundaryHidden: streams[0..., 3 ..< 4, 0...],
                        firstBonus: MLXArray([Int32(7)]), positionDeltas: nil, state: &state,
                        sampler: sampler)
                else { return nil }
                return state.seedToken
            }
            let fromStopped = try XCTUnwrap(resume(&stopped), label)
            let fromRewound = try XCTUnwrap(resume(&rewound), label)
            XCTAssertEqual(fromRewound.item(Int.self), fromStopped.item(Int.self), label)
            XCTAssertEqual(rewound.nextPosition, 9, label)
            let left = KVCacheTree.leaves(in: rewound.cache, includingAuxiliary: true)
            let right = KVCacheTree.leaves(in: stopped.cache, includingAuxiliary: true)
            XCTAssertEqual(left.count, right.count, label)
            for (x, y) in zip(left, right) {
                XCTAssertEqual(x.cache.offset, 9, "\(label) \(x.path)")
                XCTAssertEqual(x.cache.offset, y.cache.offset, "\(label) \(x.path)")
                for (u, v) in zip(x.cache.state, y.cache.state) {
                    XCTAssertTrue(
                        allClose(u, v, rtol: tolerance, atol: tolerance).item(Bool.self),
                        "\(label) \(x.path)")
                }
            }

            var short = canonical(through: 4, bonus: 7)
            XCTAssertFalse(drafter.rewindDrafterState(by: 4, state: &short), label)
        }
    }

    /// A Qwen4 target cannot trim back, so a turn whose template rewrites the reply before it,
    /// and a conversation forked under the same instructions, resume at a checkpoint. The MTP
    /// head must not turn that off, with the prefill in chunks.
    func testChatSessionResumesAtCheckpointsWhileSpeculating() async throws {
        let configuration = try configuration()
        let seed = MLXRandom.RandomState(seed: 9)
        let targets: [(String, any LanguageModel, any MTPDrafterModel)] = [
            (
                "vlm", try referenceModel(),
                withRandomState(seed) { Qwen4MoEMTPDraftModel(configuration.text) }
            ),
            (
                "llm", try textModel(),
                withRandomState(seed) { Qwen4ExpMTPDraftModel(configuration.text) }
            ),
        ]
        let tokenizer = ReversibleQwenMTPTokenizer(dropsReplies: true)
        let processor = ReversibleQwenMTPInputProcessor(tokenizer: tokenizer)
        let instructions = [3, 5, 7, 9, 11, 13].map(tokenizer.text(for:)).joined()
        var parameters = GenerateParameters(maxTokens: 4, temperature: 0)
        parameters.prefill = PrefillParameters(stepSize: 4)

        func collect(_ stream: AsyncThrowingStream<Generation, Error>) async throws -> (
            text: String, info: GenerateCompletionInfo
        ) {
            var text = ""
            var info: GenerateCompletionInfo?
            for try await event in stream {
                text += event.chunk ?? ""
                if let completion = event.info { info = completion }
            }
            return (text, try XCTUnwrap(info))
        }

        for (label, target, drafterModel) in targets {
            eval(drafterModel as! Module)
            let context = ModelContext(
                configuration: processor.configuration, model: target, processor: processor,
                tokenizer: tokenizer)
            let drafter = MTPDrafterContainer(
                context: MTPDrafterContext(
                    configuration: processor.configuration, model: drafterModel))
            func turns(speculating: Bool) async throws -> [(
                text: String, info: GenerateCompletionInfo
            )] {
                let session = ChatSession(
                    context, instructions: instructions,
                    speculativeDecoding: speculating
                        ? try SpeculativeDecodingConfig(mtpDrafter: drafter, blockSize: 2) : nil,
                    generateParameters: parameters)
                let question = tokenizer.text(for: 2) + tokenizer.text(for: 3)
                let first = try await collect(session.streamDetails(to: question))
                // An app that forks every turn with the whole transcript.
                let forkedFollowUp = try await collect(
                    await session.fork(history: [.user(question), .assistant(first.text)])
                        .streamDetails(to: tokenizer.text(for: 4)))
                let followUp = try await collect(session.streamDetails(to: tokenizer.text(for: 4)))
                let other = try await collect(
                    await session.fork(history: []).streamDetails(to: tokenizer.text(for: 6)))
                return [first, followUp, other, forkedFollowUp]
            }

            let speculative = try await turns(speculating: true)
            let targetOnly = try await turns(speculating: false)

            XCTAssertGreaterThan(targetOnly[1].info.cachedPromptTokenCount, 0, label)
            XCTAssertEqual(targetOnly[2].info.cachedPromptTokenCount, 6, label)
            XCTAssertEqual(
                targetOnly[3].info.cachedPromptTokenCount,
                targetOnly[1].info.cachedPromptTokenCount, label)
            for (turn, (speculated, expected)) in zip(speculative, targetOnly).enumerated() {
                let label = "\(label), turn \(turn)"
                XCTAssertEqual(speculated.text, expected.text, label)
                XCTAssertEqual(
                    speculated.info.cachedPromptTokenCount, expected.info.cachedPromptTokenCount,
                    label)
                XCTAssertGreaterThan(speculated.info.proposedDraftTokens ?? 0, 0, label)
                XCTAssertNil(speculated.info.passthroughReason, label)
            }
        }
    }

    /// A masked prompt, which the streams path does not take, prefills in one forward for an
    /// MTP drafter, so the drafter still reads the streams of every row.
    func testMaskedMTPPromptPrefillsInOneForward() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let tokens = MLXArray((0 ..< 11).map { Int32(200 + $0 * 31) })
        let mask = MLXArray([0] + Array(repeating: Int32(1), count: 10))
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        for (label, model) in targets {
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens, mask: mask)),
                cache: try model.newCache(parameters: nil), state: state,
                prefill: PrefillParameters(stepSize: 4))
            guard case .tokens(let remaining) = result else {
                return XCTFail("\(label): expected the prompt back")
            }
            XCTAssertEqual(remaining.tokens.size, 11, label)
        }
    }

    /// Each registry creates its drafter for a Qwen4 MoE checkpoint.
    func testDraftersRegisterForQwen4Checkpoints() async throws {
        let shared = try await MTPDrafterTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(shared is Qwen4ExpMTPDraftModel)
        let vision = try await MTPDrafterTypeRegistry.visionLanguage.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(vision is Qwen4MoEMTPDraftModel)
    }

    /// Drafters validate their configuration, as the model factories do for a target.
    func testDraftersRejectAnInvalidConfiguration() async throws {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["indexer_compress_ratio"] = 0
        root["text_config"] = text
        let data = try JSONSerialization.data(withJSONObject: root)
        for registry in [MTPDrafterTypeRegistry.shared, MTPDrafterTypeRegistry.visionLanguage] {
            do {
                _ = try await registry.createModel(configuration: data, modelType: "qwen4_moe")
                XCTFail("the drafter accepted indexer_compress_ratio 0")
            } catch ModelFactoryError.invalidConfiguration {}
        }
    }

    /// A head checkpoint keeps the head's tensors, its zero-centred norms as `1 + w` unless
    /// converted, and splits the transformers expert layout.
    func testMTPCheckpointKeepsTheHeadWithItsNorms() throws {
        let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
        let weights = [
            "language_model.mtp.pre_fc_norm_hidden.weight": MLXArray.zeros([4]),
            "mtp.layers.0.self_attn.q_norm.weight": MLXArray.zeros([4]),
            "mtp.fc_hidden.weight": MLXArray.ones([4]),
            "language_model.model.layers.0.mlp.gate.weight": MLXArray.ones([4]),
            "lm_head.weight": MLXArray.ones([4]),
        ]
        let raw = try drafter.prepareCheckpoint(.init(weights: weights)).weights
        XCTAssertEqual(
            Set(raw.keys),
            [
                "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.self_attn.q_norm.weight",
                "mtp.fc_hidden.weight",
            ])
        XCTAssertEqual(raw["mtp.pre_fc_norm_hidden.weight"]?.asArray(Float.self), [1, 1, 1, 1])
        XCTAssertEqual(raw["mtp.fc_hidden.weight"]?.asArray(Float.self), [1, 1, 1, 1])

        let converted = try drafter.prepareCheckpoint(
            .init(weights: weights, metadata: drafter.modelConversionMetadata)
        ).weights
        XCTAssertEqual(
            converted["mtp.layers.0.self_attn.q_norm.weight"]?.asArray(Float.self), [0, 0, 0, 0])

        // The transformers expert layout: gate, then up, in one tensor.
        let experts = try drafter.prepareCheckpoint(
            .init(weights: [
                "mtp.layers.0.mlp.experts.gate_up_proj": MLXArray(0 ..< 12, [1, 4, 3]),
                "mtp.layers.0.mlp.experts.down_proj": MLXArray.ones([1, 3, 2]),
            ])
        ).weights
        XCTAssertEqual(
            experts["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"]?.asArray(Int32.self),
            Array(0 ..< 6))
        XCTAssertEqual(
            experts["mtp.layers.0.mlp.switch_mlp.up_proj.weight"]?.asArray(Int32.self),
            Array(6 ..< 12))
        XCTAssertNotNil(experts["mtp.layers.0.mlp.switch_mlp.down_proj.weight"])
    }

    /// The head's experts are checked against `num_experts` too: one stored per expert with the
    /// last one left out is an error.
    func testMTPCheckpointRejectsAMissingFinalExpert() throws {
        let configuration = try configuration().text
        let drafter = Qwen4ExpMTPDraftModel(configuration)
        func checkpoint(experts: Range<Int>) -> ModelCheckpoint {
            var weights = [String: MLXArray]()
            for e in experts {
                weights["mtp.layers.0.mlp.experts.\(e).gate_proj.weight"] = MLXArray.ones([2, 3])
            }
            return .init(weights: weights)
        }
        let count = configuration.text.numExperts
        XCTAssertThrowsError(try drafter.prepareCheckpoint(checkpoint(experts: 0 ..< count - 1))) {
            XCTAssertTrue("\($0)".contains("missing [\(count - 1)]"), "unexpected error: \($0)")
        }
        XCTAssertNoThrow(try drafter.prepareCheckpoint(checkpoint(experts: 0 ..< count)))
    }

    /// Logits of a prefill, then of decoding the rest of `tokens` one at a time.
    private func prefillThenDecode(_ model: Qwen4MoE, prefill: Int) throws -> [MLXArray] {
        let cache = try model.newCache(parameters: nil)
        var logits = [model(tokens[0..., ..<prefill], cache: cache)]
        for i in prefill ..< tokens.dim(1) {
            logits.append(model(tokens[0..., i ..< (i + 1)], cache: cache))
        }
        return logits
    }

    private func assertBitIdentical(
        _ actual: [MLXArray], _ expected: [MLXArray], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        for (step, (a, e)) in zip(actual, expected).enumerated() {
            XCTAssertTrue(
                arrayEqual(a, e).item(Bool.self), "\(label), step \(step)", file: file,
                line: line)
        }
    }

    /// Decoding reads the projections of one input as one matmul, and compiled traces merge
    /// the elementwise steps. Both match the plain model bit for bit, past the indexer budget.
    func testFusedProjectionsDecodeBitIdentically() throws {
        let plain = try quantizedModel()
        let fused = try quantizedModel()
        try fused.prepare()
        // GDN and attention input projections, shared expert in every layer.
        XCTAssertEqual(fused.model.fusedProjectionCount, 3 + 1 + 4)
        let expected = try prefillThenDecode(plain, prefill: 4)
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), expected, "fused")

        // Updating a fused weight turns its fusion off; preparing again restores it.
        let scales = "model.layers.0.linear_attn.in_proj_z.scales"
        let parameters = Dictionary(uniqueKeysWithValues: plain.parameters().flattened())
        let update = ModuleParameters.unflattened([scales: parameters[scales]! * 2])
        try plain.update(parameters: update, verify: [])
        try fused.update(parameters: update, verify: [])
        XCTAssertEqual(fused.model.fusedProjectionCount, 7)
        let updated = try prefillThenDecode(plain, prefill: 4)
        XCTAssertFalse(arrayEqual(updated[1], expected[1]).item(Bool.self))
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), updated, "updated")
        try fused.prepare()
        XCTAssertEqual(fused.model.fusedProjectionCount, 8)
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), updated, "prepared again")
    }

    /// Threads that decode with one model validate its traces against one fusion state, which
    /// invalidates each trace once.
    func testConcurrentDecodersInvalidateEachTraceOnce() {
        final class Trace: CompiledTraceInvalidating, @unchecked Sendable {
            // Invalidations run under the fusion lock, so the count needs no lock of its own.
            var invalidationCount = 0
            func invalidate() { invalidationCount += 1 }
        }
        let fusion = Qwen4ExpTracedFusion()
        let traces = [Trace(), Trace()]
        DispatchQueue.concurrentPerform(iterations: 4096) { _ in
            fusion.validate(traces, for: [true, false])
        }
        XCTAssertEqual(traces.map(\.invalidationCount), [1, 1])

        fusion.validate(traces, for: [true, true])
        XCTAssertEqual(traces.map(\.invalidationCount), [2, 2])
    }

    /// The fused sparse attention kernel against softmax attention over the same rows.
    func testSparseAttentionKernelMatchesGatheredAttention() throws {
        let (heads, kvHeads, length, rows, dimensions, picks) = (16, 2, 5, 300, 256, 70)
        guard
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: dimensions, dtype: .bfloat16)
        else {
            throw XCTSkip("The sparse attention kernel needs a Metal GPU")
        }
        MLXRandom.seed(3)
        let queries = MLXRandom.normal([heads, length, dimensions]).asType(.bfloat16)
        let keys = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        let values = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        var indices = MLXRandom.randInt(0 ..< rows, [length, picks]).asType(.int32)
        // Skipped entries: negative, or past the rows.
        indices = MLX.where(
            MLXArray.arange(0, picks, dtype: .int32) % 7 .== 3, MLXArray(Int32(-1)), indices)
        indices[0..., 5] = MLXArray(Int32(rows + 4))
        let scale = 1 / Float(dimensions).squareRoot()

        let actual = Qwen4ExpSparseAttention.attention(
            queries: queries, keys: keys, values: values, indices: indices, scale: scale)

        let valid = (indices .>= 0) .&& (indices .< rows)
        let rowsRead = expandedDimensions(MLX.where(valid, indices, 0), axis: -1)
        let group = heads / kvHeads
        let expected = concatenated(
            (0 ..< kvHeads).map { g -> MLXArray in
                let k = takeAlong(expandedDimensions(keys[g], axis: 0), rowsRead, axis: 1)
                let v = takeAlong(expandedDimensions(values[g], axis: 0), rowsRead, axis: 1)
                let q = queries[(g * group) ..< ((g + 1) * group)].asType(.float32)
                var scores =
                    (expandedDimensions(q, axis: 2)
                    * expandedDimensions(k.asType(.float32), axis: 0)).sum(axis: -1)
                    * scale
                scores = MLX.where(valid, scores, MLXArray(-Float.infinity))
                let p = softmax(scores, axis: -1)
                return
                    (expandedDimensions(p, axis: -1)
                    * expandedDimensions(v.asType(.float32), axis: 0)).sum(axis: -2)
            }, axis: 0)
        let difference = abs(actual.asType(.float32) - expected).max().item(Float.self)
        XCTAssertLessThan(difference, 2e-2)
    }
}
