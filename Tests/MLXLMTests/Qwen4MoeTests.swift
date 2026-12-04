import CoreImage
import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen4MoeTests: XCTestCase {

    // MARK: - Helpers

    private static func deterministicTensor(
        index: Int, shape: [Int], addOne: Bool = false
    ) -> MLXArray {
        let count = shape.reduce(1, *)
        let indices = MLXArray(Int32(0) ..< Int32(count))
        var values = ((indices * 7 + Int32(index * 13)) % 97 - 48).asType(.float32) / 256
        if addOne {
            values = values + 1
        }
        return values.reshaped(shape)
    }

    private func referenceTextConfiguration(
        _ editRoot: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Data {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(Qwen4MoeReferenceValues.textConfiguration.utf8)) as? [String: Any])
        editRoot(&root)
        return try JSONSerialization.data(withJSONObject: root)
    }

    private func referenceTextModel() throws -> Qwen4ExpModel {
        let config = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: referenceTextConfiguration())
        try config.validateModelConfiguration()
        let model = Qwen4ExpModel(config)
        var weights = [String: MLXArray]()
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        for (i, (name, parameter)) in parameters.enumerated() {
            let addOne = parameter.ndim == 1 && name.hasSuffix(".weight")
            weights[name] = Self.deterministicTensor(
                index: i, shape: parameter.shape, addOne: addOne)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
        return model
    }

    private func referenceVLMModel() throws -> Qwen4VL {
        let data = Data(Qwen4MoeReferenceValues.vlmConfiguration.utf8)
        let config = try JSONDecoder.json5().decode(Qwen4VLConfiguration.self, from: data)
        try config.validateModelConfiguration()
        let vlm = Qwen4VL(config)
        var pythonWeights = [String: MLXArray]()
        for (i, (name, shape)) in Qwen4MoeReferenceValues.vlmPythonParameters.enumerated() {
            let addOne = shape.count == 1 && name.hasSuffix(".weight")
            pythonWeights[name] = Self.deterministicTensor(index: i, shape: shape, addOne: addOne)
        }
        let sanitized = try vlm.sanitize(weights: pythonWeights)
        try vlm.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(vlm)
        return vlm
    }

    private func assertMaxDiff(
        _ actual: MLXArray, _ expected: [Float], tolerance: Float = 1e-4, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.size, expected.count, label, file: file, line: line)
        let diff = abs(actual.asType(.float32) - MLXArray(expected, actual.shape))
            .max().item(Float.self)
        XCTAssertLessThan(diff, tolerance, "\(label) max diff = \(diff)", file: file, line: line)
    }

    // MARK: - Registries and Configuration

    func testRegistriesAndConventions() async throws {
        let llmData = try referenceTextConfiguration()
        for modelType in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"] {
            let model = try await LLMTypeRegistry.shared.createModel(
                configuration: llmData, modelType: modelType)
            XCTAssertTrue(model is Qwen4ExpModel, modelType)
            XCTAssertEqual(model.toolCallFormat, .xmlFunction, modelType)
            XCTAssertEqual(model.reasoningConfig, QwenReasoningProtocol.tagged, modelType)
        }

        let denseJSON = Data(
            """
            {
              "model_type": "qwen4_text",
              "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
              "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
              "vocab_size": 64, "rms_norm_eps": 1e-6, "hc_count": 2, "hc_lowrank": 8,
              "linear_num_key_heads": 1, "linear_num_value_heads": 2,
              "linear_key_head_dim": 16, "linear_value_head_dim": 16,
              "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 16,
              "indexer_budget": 8, "indexer_compress_ratio": 4,
              "layer_types": ["linear_attention", "indexed_attention"],
              "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25}
            }
            """.utf8)
        for modelType in ["qwen4", "qwen4_text"] {
            let model = try await LLMTypeRegistry.shared.createModel(
                configuration: denseJSON, modelType: modelType)
            XCTAssertTrue(model is Qwen4ExpModel, modelType)
        }

        let vlmData = Data(Qwen4MoeReferenceValues.vlmConfiguration.utf8)
        for modelType in ["qwen4_moe", "qwen4", "qwen4_exp"] {
            let vlm = try await VLMTypeRegistry.shared.createModel(
                configuration: vlmData, modelType: modelType)
            XCTAssertTrue(vlm is Qwen4VL, modelType)
            XCTAssertEqual(vlm.toolCallFormat, .xmlFunction, modelType)
            XCTAssertEqual(vlm.reasoningConfig, QwenReasoningProtocol.tagged, modelType)
        }

        XCTAssertEqual(
            LLMRegistry.qwen4_35b_a3b_4bit_text.name, "mlx-community/Qwen4-35B-A3B-4bit-text")
        XCTAssertEqual(VLMRegistry.qwen4_35B_A3B_4bit.name, "mlx-community/Qwen4-35B-A3B-4bit")

        let resolver = Qwen4ProcessorLoadingResolver()
        let context = VLMProcessorLoadingContext(
            modelId: "mlx-community/Qwen4-35B-A3B-4bit",
            modelType: "qwen4_moe",
            configurationData: vlmData)
        XCTAssertEqual(
            try resolver.processorType(for: context, declaredProcessorType: nil),
            "Qwen4VLProcessor")
        let fallback = try XCTUnwrap(resolver.fallbackProcessorConfiguration(for: context))
        XCTAssertEqual(fallback.processorType, "Qwen4VLProcessor")
        let decodedProc = try JSONDecoder().decode(
            Qwen4VLProcessorConfiguration.self, from: fallback.data)
        XCTAssertEqual(decodedProc.patchSize, 16)
        XCTAssertEqual(decodedProc.mergeSize, 2)
        XCTAssertEqual(decodedProc.temporalPatchSize, 2)
    }

    func testRealQwen435BA3BConfigurationsDecodeAndValidate() throws {
        let layerTypes = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ],
                count: 10
            ).joined())
        let layerTypesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ",")

        // Real Qwen/Qwen4-35B-A3B multimodal config.json.
        let hfMultimodalJSON = """
            {
              "architectures": ["Qwen4MoeForConditionalGeneration"],
              "image_token_id": 248056, "language_model_only": false,
              "model_type": "qwen4_moe", "tie_word_embeddings": false,
              "video_token_id": 248057, "vision_end_token_id": 248054,
              "vision_start_token_id": 248053,
              "vision_config": {
                "deepstack_visual_indexes": [], "depth": 27,
                "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
                "in_channels": 3, "intermediate_size": 4304,
                "model_type": "qwen4_moe_vision", "num_heads": 16,
                "num_position_embeddings": 2304, "out_hidden_size": 2048,
                "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
              },
              "text_config": {
                "attention_bias": false, "bos_token_id": 248044, "dtype": "bfloat16",
                "eos_token_id": 248044, "full_attention_interval": 4,
                "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8,
                "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "layer_types": [\(layerTypesJSON)],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
                "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512, "ngram_size": 3,
                "ngram_vocab_size_base": 10000000, "num_attention_heads": 16,
                "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
                "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                "rope_parameters": {
                  "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512, "split_ngram_parts": 128,
                "tie_word_embeddings": false, "vocab_size": 248320
              }
            }
            """
        let vlmCfg = try JSONDecoder.json5().decode(
            Qwen4VLConfiguration.self, from: Data(hfMultimodalJSON.utf8))
        try vlmCfg.validateModelConfiguration()
        let text = vlmCfg.textConfiguration.text
        XCTAssertEqual(text.hiddenLayers, 40)
        XCTAssertEqual(text.kvHeads, 2)
        XCTAssertEqual(text.pleLayerIds, [2])
        XCTAssertEqual(text.mropeSection, [11, 11, 10])
        XCTAssertEqual(vlmCfg.visionConfiguration?.depth, 27)
        XCTAssertEqual(vlmCfg.imageTokenId, 248_056)
        XCTAssertEqual(vlmCfg.videoTokenId, 248_057)

        // Verify PLE prime sizes and hash multipliers for real Qwen4-35B-A3B layer 1.
        let sizes35B = Qwen4ExpNGramHash.primes(
            from: text.ngramVocabSizeBase, skipping: 0, count: 16
        ).map(Int64.init)
        let offsets35B = sizes35B.indices.map { sizes35B[..<$0].reduce(0, +) }
        let mults35B = Qwen4ExpNGramHash.multipliers(
            vocabularySize: text.vocabularySize, ngramSize: text.ngramSize, seed: text.seed)
        XCTAssertEqual(sizes35B, Qwen4MoeReferenceValues.ple35BSizes)
        XCTAssertEqual(offsets35B, Qwen4MoeReferenceValues.ple35BOffsets)
        XCTAssertEqual(mults35B, Qwen4MoeReferenceValues.ple35BMultipliers)

        // Real mlx-community/Qwen4-35B-A3B-4bit-text config (array eos_token_id, no vision_config).
        var textOnlyObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(hfMultimodalJSON.utf8)) as? [String: Any])
        textOnlyObj.removeValue(forKey: "vision_config")
        textOnlyObj["eos_token_id"] = [248_046, 248_044]
        textOnlyObj["quantization"] = ["group_size": 64, "bits": 4, "mode": "affine"]
        let textOnlyData = try JSONSerialization.data(withJSONObject: textOnlyObj)
        let llmCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: textOnlyData)
        try llmCfg.validateModelConfiguration()
        XCTAssertEqual(llmCfg.text.eosTokenId, 248_044)
        let baseCfg = try JSONDecoder.json5().decode(BaseConfiguration.self, from: textOnlyData)
        XCTAssertEqual(baseCfg.effectiveEOSTokenIds, Set([248_046, 248_044]))
    }

    // MARK: - Python Reference Parity (Text, PLE, QSA)

    func testTextPLEAndQSAMatchPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceTextModel()
            let rows = Qwen4MoeReferenceValues.textTokens
            let tokens = MLXArray(rows.flatMap { $0 }).reshaped(rows.count, -1)
            let pos = MLXArray(Qwen4MoeReferenceValues.textPositions)

            // 1. Full forward parity.
            let fullLogits = model(tokens, cache: nil)
            let fullSlice = take(fullLogits, pos, axis: 1)[
                .ellipsis, ..<Qwen4MoeReferenceValues.vocabSlice]
            assertMaxDiff(fullSlice, Qwen4MoeReferenceValues.textLogitsSlice, "text full logits")
            assertMaxDiff(
                fullLogits.logSumExp(axis: -1), Qwen4MoeReferenceValues.textLogSumExp,
                "text full logsumexp")
            let argmax = argMax(fullLogits, axis: -1).asArray(Int32.self)
            XCTAssertEqual(argmax, Qwen4MoeReferenceValues.textArgmax.flatMap { $0 })

            // 2. Cached prefill + single-token decode parity.
            let prefill = Qwen4MoeReferenceValues.prefill
            let cache = try model.newCache(parameters: nil)
            var steps = [model(tokens[0..., ..<prefill], cache: cache)]
            for i in prefill ..< tokens.dim(1) {
                steps.append(model(tokens[0..., i ..< (i + 1)], cache: cache))
            }
            let cachedLogits = concatenated(steps, axis: 1)
            let cachedSlice = take(cachedLogits, pos, axis: 1)[
                .ellipsis, ..<Qwen4MoeReferenceValues.vocabSlice]
            assertMaxDiff(
                cachedSlice, Qwen4MoeReferenceValues.textLogitsSlice, "text cached logits")

            // 3. Isolated PLE constants, n-gram embedding, and PLELayer output parity.
            let ple = try XCTUnwrap(model.model.layers[1].ple)
            let table = ple.pleEmbedding
            XCTAssertEqual(
                try XCTUnwrap(table.rebuiltConstant("layer_multipliers")).asArray(Int64.self),
                Qwen4MoeReferenceValues.pleSmallMultipliers)
            XCTAssertEqual(
                try XCTUnwrap(table.rebuiltConstant("ngram_heads_vocab_sizes")).asArray(Int64.self),
                Qwen4MoeReferenceValues.pleSmallSizes)
            XCTAssertEqual(
                try XCTUnwrap(table.rebuiltConstant("ngram_heads_offsets")).asArray(Int64.self),
                Qwen4MoeReferenceValues.pleSmallOffsets)

            let rawEmb = table(tokens, cache: nil)
            assertMaxDiff(
                take(rawEmb, pos, axis: 1)[.ellipsis, ..<32],
                Qwen4MoeReferenceValues.pleEmbeddingSlice,
                tolerance: 1e-5,
                "PLE raw embedding")

            let pleHidden = Self.deterministicTensor(index: 777, shape: [2, 22, 256])
            let pleOut = ple(pleHidden, ids: tokens, cache: nil, mask: nil)
            assertMaxDiff(
                take(pleOut, pos, axis: 1)[.ellipsis, ..<32],
                Qwen4MoeReferenceValues.pleLayerOutSlice,
                tolerance: 1e-5,
                "PLE layer output")
            assertMaxDiff(
                sqrt((pleOut * pleOut).mean(axis: -1)),
                Qwen4MoeReferenceValues.pleLayerOutNorm,
                tolerance: 1e-5,
                "PLE layer RMS")

            // 4. Isolated QSA indexer mask and attention output parity.
            let attn = try XCTUnwrap(model.model.layers[3].selfAttn)
            let qsaIn = Self.deterministicTensor(index: 888, shape: [2, 22, 64])
            let mask = try XCTUnwrap(attn.indexer(qsaIn, cache: nil, positions: nil))
            XCTAssertEqual(
                mask[0, 0].asArray(Bool.self), Qwen4MoeReferenceValues.qsaDenseKeyMaskRow0)
            let attnOut = attn(qsaIn, mask: .causal, cache: nil, positions: nil)
            assertMaxDiff(
                take(attnOut, pos, axis: 1)[.ellipsis, ..<32],
                Qwen4MoeReferenceValues.qsaAttnOutSlice,
                tolerance: 1e-5,
                "QSA attention output")
        }
    }

    // MARK: - Python Reference Parity (Vision, Video, MRoPE, Multimodal VLM)

    func testVisionMergerVideoMRoPEAndMultimodalVLMMatchPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            // 1. Interleaved MRoPE parity.
            let mrope = Qwen4ExpMRoPE(dimensions: 8, base: 10_000_000, sections: [2, 1, 1])
            XCTAssertEqual(mrope._axis.asArray(Int32.self), [0, 1, 2, 0])
            let mropeIn = Self.deterministicTensor(index: 444, shape: [1, 4, 6, 32])
            let mropePos = MLXArray(
                Qwen4MoeReferenceValues.mropePositions.flatMap { $0.flatMap { $0 } }
            ).reshaped(1, 6, 3)
            let mropeOut = mrope(mropeIn, positions: mropePos)
            assertMaxDiff(
                mropeOut[0, 0, 0..., ..<12],
                Qwen4MoeReferenceValues.mropeOutHead0Slice12,
                tolerance: 1e-5,
                "MRoPE output")

            let vlm = try referenceVLMModel()
            let tower = try vlm.testingVisionTower()

            // 2. PatchMerger parity ([24, 32] -> [6, 64]).
            let mergerIn = Self.deterministicTensor(index: 555, shape: [24, 32])
            assertMaxDiff(
                tower.merger(mergerIn),
                Qwen4MoeReferenceValues.patchMergerOut,
                tolerance: 1e-5,
                "Vision PatchMerger")

            // 3. Vision tower image parity ([3, 64, 96] -> [6, 64]).
            let rawImage = Self.deterministicTensor(index: 666, shape: [3, 64, 96])
            let (imagePatches, imageGrid) = try QwenVL.patchify(
                images: [rawImage.expandedDimensions(axis: 0)],
                mergeSize: 2, patchSize: 16, temporalPatchSize: 2)
            XCTAssertEqual(imageGrid.values.0, 1)
            XCTAssertEqual(imageGrid.values.1, 4)
            XCTAssertEqual(imageGrid.values.2, 6)
            let (imageFeatures, _) = tower(imagePatches, gridTHW: [imageGrid])
            assertMaxDiff(
                imageFeatures[0..., ..<16],
                Qwen4MoeReferenceValues.visionImageOutSlice16,
                tolerance: 1e-4,
                "Vision tower image slice")
            assertMaxDiff(
                sqrt((imageFeatures * imageFeatures).sum(axis: -1)),
                Qwen4MoeReferenceValues.visionImageL2,
                tolerance: 1e-4,
                "Vision tower image L2")

            // 4. Paired-frame 2-fps video parity (4 frames -> 2 temporal tubes -> [8, 64]).
            let rawVideo = Self.deterministicTensor(index: 667, shape: [4, 3, 64, 64])
            let videoFramesList = (0 ..< 4).map { rawVideo[$0 ..< ($0 + 1)] }
            let (videoPatches, videoGrid) = try QwenVL.patchify(
                images: videoFramesList,
                mergeSize: 2, patchSize: 16, temporalPatchSize: 2)
            XCTAssertEqual(videoGrid.values.0, 2)
            XCTAssertEqual(videoGrid.values.1, 4)
            XCTAssertEqual(videoGrid.values.2, 4)
            let (videoFeatures, _) = tower(videoPatches, gridTHW: [videoGrid])
            assertMaxDiff(
                videoFeatures[0..., ..<16],
                Qwen4MoeReferenceValues.visionVideoOutSlice16,
                tolerance: 1e-4,
                "Vision tower paired-frame video slice")
            assertMaxDiff(
                sqrt((videoFeatures * videoFeatures).sum(axis: -1)),
                Qwen4MoeReferenceValues.visionVideoL2,
                tolerance: 1e-4,
                "Vision tower paired-frame video L2")

            // 5. End-to-end multimodal Qwen4VL chunked prefill + decode parity.
            let promptIds = MLXArray(Qwen4MoeReferenceValues.vlmPromptIds).reshaped(1, -1)
            let prefillInput = LMInput(
                text: .init(tokens: promptIds[0..., ..<25]),
                image: .init(pixels: imagePatches, frames: [imageGrid]))
            let cache = try vlm.newCache(parameters: nil)
            let prepared = try vlm.prepare(
                prefillInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 5))
            guard case .logits(var out) = prepared else {
                return XCTFail("Expected .logits from Qwen4VL.prepare")
            }

            // Position 24 is the last prefill token; decode positions 25..<30 one token at a time.
            var tailLogits = [out.logits]
            for i in 25 ..< 30 {
                out = vlm(
                    .init(tokens: promptIds[0..., i ..< (i + 1)]),
                    cache: cache,
                    state: out.state)
                tailLogits.append(out.logits)
            }
            // Positions 24..29 ([1, 6, vocab]).
            let decodedTail = concatenated(tailLogits, axis: 1)
            let expectedSlice = Qwen4MoeReferenceValues.vlmLogitsSlice
            let vSlice = Qwen4MoeReferenceValues.vocabSlice
            // Reference positions [0, 3, 8, 9, 15, 24, 29] -> indices 5 (pos 24) and 6 (pos 29).
            let pos24Expected = Array(expectedSlice[(5 * vSlice) ..< (6 * vSlice)])
            let pos29Expected = Array(expectedSlice[(6 * vSlice) ..< (7 * vSlice)])
            assertMaxDiff(
                decodedTail[0, 0, ..<vSlice], pos24Expected, "VLM chunked prefill pos 24")
            assertMaxDiff(
                decodedTail[0, 5, ..<vSlice], pos29Expected, "VLM post-image decode pos 29")
            XCTAssertEqual(
                argMax(decodedTail[0, 0], axis: -1).item(Int32.self),
                Qwen4MoeReferenceValues.vlmArgmax[24])
            XCTAssertEqual(
                argMax(decodedTail[0, 5], axis: -1).item(Int32.self),
                Qwen4MoeReferenceValues.vlmArgmax[29])
        }
    }

    // MARK: - Checkpoint Sanitization & On-Demand Vision

    func testSanitizeHandlesUnstackedExpertsFP8UnshardedPLEAndVisionLayouts() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceTextModel()
            let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())

            var raw = [
                "mtp.layers.0.weight": MLXArray.zeros([2]),
                "model.mtp.fc.weight": MLXArray.zeros([2]),
                "visual.blocks.0.weight": MLXArray.zeros([2]),
                "model.visual.blocks.0.weight": MLXArray.zeros([2]),
                "vision_tower.blocks.0.weight": MLXArray.zeros([2]),
                "model.vision_tower.blocks.0.weight": MLXArray.zeros([2]),
            ]
            let foldOne = [
                "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
                "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
            ]
            for (key, value) in expected {
                let stored =
                    foldOne.contains(where: { key.hasSuffix($0) })
                    ? value - MLXArray(1, dtype: value.dtype) : value
                if key.contains(".switch_mlp.") {
                    let parts = key.components(separatedBy: ".switch_mlp.")
                    let base = "language_model." + parts[0]
                    let suffix = parts[1]
                    for e in 0 ..< 8 {
                        raw["\(base).experts.\(e).\(suffix)"] = stored[e]
                    }
                } else if key.contains(".ngram_embedding.") {
                    continue
                } else if key.hasPrefix("model.") {
                    raw["language_model." + key] = stored
                } else {
                    raw[key] = stored
                }
            }
            // Unsharded PLE table + scalar weight_scale = 2.0.
            let plePrefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
            let joinedPLE = concatenated(
                (0 ..< 4).map {
                    expected["model.layers.1.ple.ple_embedding.ngram_embedding.\($0).weight"]!
                },
                axis: 0)
            raw["\(plePrefix).weight"] = joinedPLE / Float(2)
            raw["\(plePrefix).weight_scale"] = MLXArray([Float(2)])

            let sanitized = try model.sanitize(weights: raw)
            XCTAssertEqual(Set(sanitized.keys), Set(expected.keys))
            for (key, exp) in expected {
                let act = try XCTUnwrap(sanitized[key], key)
                XCTAssertEqual(act.shape, exp.shape, key)
                let diff = abs(act.asType(.float32) - exp.asType(.float32)).max().item(Float.self)
                XCTAssertLessThan(diff, 1e-6, key)
            }

            // FP8 128x128 block-scale dequantization.
            var fp8Input = expected
            let lmHead = expected["lm_head.weight"]!.asType(.bfloat16)  // [1000, 64]
            fp8Input["lm_head.weight"] = toFP8(lmHead)
            fp8Input["lm_head.weight_scale_inv"] = MLXArray.full(
                [8, 1], values: MLXArray(Float(2)), dtype: .bfloat16)
            let fp8Sanitized = try model.sanitize(weights: fp8Input)
            let expectedFP8 = fromFP8(toFP8(lmHead), dtype: .bfloat16) * Float(2)
            XCTAssertTrue(arrayEqual(fp8Sanitized["lm_head.weight"]!, expectedFP8).item(Bool.self))

            // VLM 3-way patch_embed.proj.weight normalization.
            let vlm = try referenceVLMModel()
            let vlmExpected = Dictionary(uniqueKeysWithValues: vlm.parameters().flattened())
            let conv5D = vlmExpected["vision_tower.patch_embed.proj.weight"]!  // [32, 2, 16, 16, 3]
            let torch5D = conv5D.transposed(0, 4, 1, 2, 3)  // [32, 3, 2, 16, 16]
            let mlxlm2D = torch5D.reshaped(32, -1)  // [32, 1536]

            for (prefix, patchWeight) in [
                ("model.visual.", torch5D),
                ("vision_tower.", conv5D),
                ("model.vision_tower.", mlxlm2D),
            ] {
                var ckpt = vlmExpected
                ckpt.removeValue(forKey: "vision_tower.patch_embed.proj.weight")
                ckpt["\(prefix)patch_embed.proj.weight"] = patchWeight
                let out = try vlm.sanitize(weights: ckpt)
                XCTAssertTrue(
                    arrayEqual(out["vision_tower.patch_embed.proj.weight"]!, conv5D).item(
                        Bool.self),
                    prefix)
            }
        }
    }

    func testOnDemandVisionLoadsOnlyOnMediaAndHonorsExclusions() throws {
        try Device.withDefaultDevice(.cpu) {
            let eager = try referenceVLMModel()
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-vl-ondemand-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            let weights = Dictionary(uniqueKeysWithValues: eager.parameters().flattened())
            try save(arrays: weights, url: dir.appendingPathComponent("model.safetensors"))

            let data = Data(Qwen4MoeReferenceValues.vlmConfiguration.utf8)
            let cfg = try JSONDecoder.json5().decode(Qwen4VLConfiguration.self, from: data)

            // 1. Default `.onFirstUse` leaves vision unloaded across text turns, then loads on image.
            let lazy = Qwen4VL(cfg)
            try loadWeights(modelDirectory: dir, model: lazy, componentLoading: .onFirstUse)
            let visionComponent = try XCTUnwrap(lazy.onDemandComponents.first)
            XCTAssertFalse(visionComponent.isLoaded)

            let textCache = try lazy.newCache(parameters: nil)
            let textInput = LMInput(tokens: MLXArray([Int32(5), 6, 7]).reshaped(1, 3))
            let textPrep = try lazy.prepare(
                textInput, cache: textCache, state: nil, prefill: PrefillParameters())
            if case .logits(let out) = textPrep { eval(out.logits) }
            XCTAssertFalse(visionComponent.isLoaded, "Text-only turn must not load vision weights")

            let rawImage = Self.deterministicTensor(index: 666, shape: [3, 64, 96])
            let (patches, grid) = try QwenVL.patchify(
                images: [rawImage.expandedDimensions(axis: 0)],
                mergeSize: 2, patchSize: 16, temporalPatchSize: 2)
            let promptIds = MLXArray(Qwen4MoeReferenceValues.vlmPromptIds[..<12]).reshaped(1, -1)
            let mediaInput = LMInput(
                text: .init(tokens: promptIds),
                image: .init(pixels: patches, frames: [grid]))

            let lazyMediaCache = try lazy.newCache(parameters: nil)
            let eagerMediaCache = try eager.newCache(parameters: nil)
            guard
                case .logits(let lazyOut) = try lazy.prepare(
                    mediaInput, cache: lazyMediaCache, state: nil, prefill: PrefillParameters()),
                case .logits(let eagerOut) = try eager.prepare(
                    mediaInput, cache: eagerMediaCache, state: nil, prefill: PrefillParameters())
            else {
                return XCTFail("Expected .logits")
            }
            XCTAssertTrue(visionComponent.isLoaded, "Image turn must load vision weights on demand")
            XCTAssertTrue(arrayEqual(lazyOut.logits, eagerOut.logits).item(Bool.self))

            // 2. Excluded `.vision` succeeds on text and throws unavailable(.vision) on image.
            let textOnlyVLM = Qwen4VL(cfg)
            try loadWeights(
                modelDirectory: dir, model: textOnlyVLM,
                excludedComponents: [.vision], componentLoading: .onFirstUse)
            _ = try textOnlyVLM.prepare(
                textInput, cache: try textOnlyVLM.newCache(parameters: nil), state: nil,
                prefill: PrefillParameters())
            XCTAssertThrowsError(
                try textOnlyVLM.prepare(
                    mediaInput, cache: try textOnlyVLM.newCache(parameters: nil), state: nil,
                    prefill: PrefillParameters())
            ) { error in
                guard case OnDemandComponentError.unavailable(.vision) = error else {
                    return XCTFail("Expected unavailable(.vision), got \(error)")
                }
            }
        }
    }

    // MARK: - Video Processor, Cache Splitting, and Chat Conventions

    func testVideoPairedFrameProcessorConfigsAndCacheReuse() throws {
        try Device.withDefaultDevice(.cpu) {
            // 1. Nested HF v5 processor_config.json + minimal processor_config.json decode.
            let nestedJSON = Data(
                """
                {
                  "processor_class": "Qwen4VLProcessor",
                  "image_processor": {
                    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                    "merge_size": 2, "patch_size": 16, "temporal_patch_size": 2,
                    "size": {"longest_edge": 16777216, "shortest_edge": 65536}
                  },
                  "video_processor": {
                    "fps": 2, "merge_size": 2, "patch_size": 16, "temporal_patch_size": 2,
                    "size": {"longest_edge": 25165824, "shortest_edge": 4096}
                  }
                }
                """.utf8)
            let nestedCfg = try JSONDecoder().decode(
                Qwen4VLProcessorConfiguration.self, from: nestedJSON)
            XCTAssertEqual(nestedCfg.minPixels, 65_536)
            XCTAssertEqual(nestedCfg.maxPixels, 16_777_216)
            XCTAssertEqual(nestedCfg.videoMinPixels, 4_096)
            XCTAssertEqual(nestedCfg.videoMaxPixels, 25_165_824)
            XCTAssertEqual(nestedCfg.videoFPS, 2.0)

            let minimalJSON = Data(#"{"processor_class": "Qwen4VLProcessor"}"#.utf8)
            let minimalCfg = try JSONDecoder().decode(
                Qwen4VLProcessorConfiguration.self, from: minimalJSON)
            XCTAssertEqual(minimalCfg.patchSize, 16)
            XCTAssertEqual(minimalCfg.mergeSize, 2)

            // 2. 2-fps paired-frame video timestamp calculation (4 frames at 0.0, 0.5, 1.0, 1.5s -> [0.25, 1.25]).
            let ts = Qwen4VLProcessor.videoGroupTimestamps(
                frameSeconds: [0.0, 0.5, 1.0, 1.5], temporalPatchSize: 2, defaultFPS: 2.0)
            XCTAssertEqual(ts, [0.25, 1.25])

            // 3. PreparedInputSplitting & ModelStateRewinding for multi-turn image -> text cache reuse.
            let vlm = try referenceVLMModel()
            let rawImage = Self.deterministicTensor(index: 666, shape: [3, 64, 96])
            let (patches, grid) = try QwenVL.patchify(
                images: [rawImage.expandedDimensions(axis: 0)],
                mergeSize: 2, patchSize: 16, temporalPatchSize: 2)
            let fullTokens = MLXArray(
                [Int32(5), 6] + Array(repeating: Int32(99), count: 6) + [10, 11, 12]
            )
            .reshaped(1, -1)
            let fullInput = LMInput(
                text: .init(tokens: fullTokens),
                image: .init(pixels: patches, frames: [grid]))
            let suffix = try XCTUnwrap(vlm.splitPreparedInput(fullInput, droppingFirst: 9))
            XCTAssertNil(suffix.image)
            XCTAssertEqual(suffix.text.tokens.asArray(Int32.self), [11, 12])

            let cache = try vlm.newCache(parameters: nil)
            let turn1 = LMInput(
                text: .init(tokens: fullTokens[0..., ..<9]),
                image: .init(pixels: patches, frames: [grid]))
            guard
                case .logits(let out1) = try vlm.prepare(
                    turn1, cache: cache, state: nil, prefill: PrefillParameters()),
                let state1 = out1.state
            else { return XCTFail("Expected state after image turn") }

            let rewoundTextDrop = try XCTUnwrap(
                vlm.rewoundState(state1, keeping: [5, 6, 99, 99, 99, 99, 99, 99], dropping: [10]))
            XCTAssertNotNil(rewoundTextDrop)
            let rewoundAllMedia = try XCTUnwrap(
                vlm.rewoundState(state1, keeping: [5, 6], dropping: [99, 99, 99, 99, 99, 99, 10]))
            XCTAssertNotNil(rewoundAllMedia)
        }
    }

    func testChatConventionsAndReasoningPrefilledBlocks() throws {
        struct StubReasoningTokenizer: Tokenizer {
            var bosToken: String? = nil
            var eosToken: String? = "<|im_end|>"
            var unknownToken: String? = nil
            private let idToTok: [Int: String] = [
                1: "<|im_start|>", 2: "assistant\n", 3: "<think>", 4: "</think>", 5: "Paris.",
            ]
            func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                tokenIds.compactMap { idToTok[$0] }.joined()
            }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { idToTok[id] }
            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        let tokenizer = StubReasoningTokenizer()
        let reasoning = QwenReasoningProtocol.tagged

        // Effort "xhigh" / "high" / "low" ends prompt with open `<think>`.
        let openBlock = try XCTUnwrap(
            reasoning.prefilledBlock(endingPrompt: [1, 2, 3], tokenizer: tokenizer))
        XCTAssertTrue(openBlock.isOpen)

        // Effort "off" ends prompt with closed `<think></think>`.
        let closedBlock = try XCTUnwrap(
            reasoning.prefilledBlock(endingPrompt: [1, 2, 3, 4], tokenizer: tokenizer))
        XCTAssertFalse(closedBlock.isOpen)
    }

    // MARK: - Live Checkpoint Parity (Opt-in via Environment)

    func testLiveQwen435BA3B4BitTextMatchesPythonReference() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let ckptPath = env["MLX_QWEN4_MOE_CHECKPOINT"],
            let refPath = env["MLX_QWEN4_MOE_REFERENCE_FILE"]
        else {
            throw XCTSkip(
                "Set MLX_QWEN4_MOE_CHECKPOINT and MLX_QWEN4_MOE_REFERENCE_FILE to run live 35B check"
            )
        }

        struct LiveCase: Decodable {
            let promptIds: [Int]
            let prefillLastLogitsSlice32: [Float]
            let prefillLastTop5Ids: [Int]
            let greedy16Ids: [Int]?
            let greedy32Ids: [Int]?

            enum CodingKeys: String, CodingKey {
                case promptIds = "prompt_ids"
                case prefillLastLogitsSlice32 = "prefill_last_logits_slice32"
                case prefillLastTop5Ids = "prefill_last_top5_ids"
                case greedy16Ids = "greedy_16_ids"
                case greedy32Ids = "greedy_32_ids"
            }
        }
        struct LiveReference: Decodable {
            let raw19: LiveCase
            let chatEffortOff: LiveCase

            enum CodingKeys: String, CodingKey {
                case raw19 = "raw_19"
                case chatEffortOff = "chat_effort_off"
            }
        }

        let ref = try JSONDecoder().decode(
            LiveReference.self, from: Data(contentsOf: URL(filePath: refPath)))
        let ckptURL = URL(filePath: ckptPath)
        let configData = try Data(contentsOf: ckptURL.appending(component: "config.json"))
        let baseCfg = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: configData, modelType: baseCfg.modelType)
        let qwen4 = try XCTUnwrap(model as? Qwen4ExpModel)
        XCTAssertEqual(qwen4.toolCallFormat, .xmlFunction)
        XCTAssertEqual(qwen4.reasoningConfig, QwenReasoningProtocol.tagged)

        try await loadWeights(
            modelDirectory: ckptURL,
            model: qwen4,
            perLayerQuantization: baseCfg.perLayerQuantization)

        func greedy(_ promptIds: [Int], steps: Int) throws -> (MLXArray, [Int]) {
            let cache = try qwen4.newCache(parameters: nil)
            let input = MLXArray(promptIds.map(Int32.init)).reshaped(1, -1)
            var logits = qwen4(input, cache: cache)[0, -1].asType(.float32)
            eval(logits)
            let prefillLast = logits
            var generated: [Int] = []
            for _ in 0 ..< steps {
                let next = argMax(logits, axis: -1)
                generated.append(next.item(Int.self))
                logits = qwen4(next.reshaped(1, 1), cache: cache)[0, -1].asType(.float32)
                eval(logits)
            }
            return (prefillLast, generated)
        }

        let (prefill19, gen19) = try greedy(ref.raw19.promptIds, steps: 8)
        let drift19 = abs(
            prefill19[..<32] - MLXArray(ref.raw19.prefillLastLogitsSlice32)
        ).max().item(Float.self)
        print("Qwen4-35B raw_19 prefill logits_max_abs=\(drift19)")
        let top1Raw19 = argMax(prefill19, axis: -1).item(Int.self)
        XCTAssertTrue(ref.raw19.prefillLastTop5Ids.contains(top1Raw19))
        let expectedRaw19 = try XCTUnwrap(ref.raw19.greedy16Ids)
        XCTAssertEqual(gen19, Array(expectedRaw19.prefix(8)))

        // <|im_end|> in Qwen4 is token 248046.
        let endOfTurn = 248_046
        let expectedChat = try XCTUnwrap(ref.chatEffortOff.greedy32Ids)
        let prefixLen =
            (expectedChat.firstIndex(of: endOfTurn).map { $0 + 1 }) ?? expectedChat.count
        let (prefillChat, genChat) = try greedy(ref.chatEffortOff.promptIds, steps: prefixLen)
        let driftChat = abs(
            prefillChat[..<32] - MLXArray(ref.chatEffortOff.prefillLastLogitsSlice32)
        ).max().item(Float.self)
        print("Qwen4-35B chat prefill logits_max_abs=\(driftChat)")
        let top1Chat = argMax(prefillChat, axis: -1).item(Int.self)
        XCTAssertTrue(ref.chatEffortOff.prefillLastTop5Ids.contains(top1Chat))
        XCTAssertEqual(genChat, Array(expectedChat.prefix(prefixLen)))
    }
}
