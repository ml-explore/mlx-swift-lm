import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

struct KimiLinearTests {
    static let configJSON = """
        {"model_type": "kimi_linear", "vocab_size": 64, "hidden_size": 64,
         "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
         "intermediate_size": 96, "head_dim": 32, "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
         "linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4],
           "num_heads": 2, "head_dim": 32, "short_conv_kernel_size": 4},
         "model_max_length": 1024, "num_experts": 8, "moe_intermediate_size": 32,
         "kv_lora_rank": 32, "tie_word_embeddings": false, "qk_nope_head_dim": 16,
         "qk_rope_head_dim": 8, "v_head_dim": 16, "mla_use_nope": true,
         "num_experts_per_token": 2, "num_shared_experts": 1,
         "moe_router_activation_func": "sigmoid", "moe_renormalize": true,
         "routed_scaling_factor": 2.4, "first_k_dense_replace": 1, "moe_layer_freq": 1,
         "use_grouped_topk": true, "num_expert_group": 2, "topk_group": 1}
        """

    static var tokens: MLXArray { MLXArray([3, 17, 5, 9, 22, 41, 8, 30, 12, 7]).reshaped(1, 10) }

    static func makeModel() throws -> KimiLinearModel {
        let config = try JSONDecoder().decode(
            KimiLinearConfiguration.self, from: Data(configJSON.utf8))
        // The weights come from their own random state, so the tests that run beside this one cannot
        // change them.
        let model = withRandomState(MLXRandom.RandomState(seed: 0)) { KimiLinearModel(config) }
        model.train(false)
        eval(model)
        return model
    }

    @Test("Kimi Linear prefill and decode agree with a full forward")
    func chunkedMatchesFull() throws {
        let model = try Self.makeModel()
        let full = model(Self.tokens, cache: nil)

        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 4)
        #expect(cache[0] is MambaCache && !(cache[3] is MambaCache))
        var parts = [model(Self.tokens[0..., ..<6], cache: cache)]
        for i in 6 ..< 10 {
            parts.append(model(Self.tokens[0..., i ..< (i + 1)], cache: cache))
        }
        let stepped = concatenated(parts, axis: 1)
        eval(full, stepped)
        #expect(full.shape == [1, 10, 64])
        let diff = abs(full - stepped).max().item(Float.self)
        #expect(diff < MatmulPrecision.splitTolerance)
    }

    @Test func pythonReferenceLogits() async throws {
        let loaded = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.configJSON.utf8), modelType: "kimi_linear")
        let model = try #require(loaded as? KimiLinearModel)
        model.train(false)
        // Same sorted parameter names and per-tensor random keys as the MLX-LM 0.32.2 fixture.
        let params = model.parameters().flattened().sorted { $0.0 < $1.0 }
        let weights = params.enumerated().map { index, entry in
            let (name, value) = entry
            let tensor =
                name.contains("norm.weight")
                ? MLXArray.ones(value.shape)
                : MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(index))) * 0.1
            return (name, tensor)
        }
        try model.update(
            parameters: .unflattened(Dictionary(uniqueKeysWithValues: weights)), verify: .all)
        let logits = model(Self.tokens, cache: nil)
        let sample = logits[0, MLXArray([0, 3, 6, 9]), ..<4]
        let expected = MLXArray(
            [
                1.817530, 0.684062, -0.923723, -1.251965,
                0.105206, 0.581547, -1.066667, -0.766833,
                0.302936, 0.375626, 0.265695, 0.939058,
                0.394967, 0.820032, -0.056510, 0.048247,
            ] as [Float]
        ).reshaped(4, 4)
        #expect(abs(sample - expected).max().item(Float.self) < MatmulPrecision.splitTolerance)
    }

    @Test func compactCacheContinuesFromSavedPrefix() throws {
        let model = try Self.makeModel()
        let cache = model.makeCache()
        let prefix = Self.tokens[0..., ..<7]
        eval(model(prefix, cache: cache))
        #expect(cache[0].state.count == 4)
        #expect(cache[3] is DirectAttentionKVCache)
        #expect(cache[3].state.map { $0.shape } == [[1, 1, 7, 32], [1, 1, 7, 8]])
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: cache)
        let (restored, _) = try loadPromptCache(url: url)
        let suffix = Self.tokens[0..., 7...]
        let expected = model(Self.tokens, cache: nil)[0..., 7..., 0...]
        let actual = model(suffix, cache: restored)
        #expect(abs(actual - expected).max().item(Float.self) < MatmulPrecision.splitTolerance)
    }

    @Test func quantizedDecodeUsesFusedInputProjections() throws {
        let model = try Self.makeModel()
        let layer = try #require(model.model.layers.first?.attention as? KimiDeltaAttention)
        quantize(model: layer, groupSize: 32, bits: 4) { name, _ in
            ["q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj"].contains(name)
        }
        let input = Self.tokens[0..., ..<1]
        let expected = model(input, cache: model.makeCache())
        eval(expected)
        try model.prepare()
        #expect(layer.hasFusedInputProjections)
        let actual = model(input, cache: model.makeCache())
        #expect(abs(actual - expected).max().item(Float.self) < MatmulPrecision.splitTolerance)

        try layer.update(
            modules: ModuleChildren(values: [
                "b_proj": .value(Linear(weight: MLXArray.ones([2, 64])))
            ]), verify: [])
        model.invalidateCompiledTraces()
        #expect(!layer.hasFusedInputProjections)
        let replaced = model(input, cache: model.makeCache())
        let uncompiled = model(input, cache: nil)
        #expect(abs(replaced - uncompiled).max().item(Float.self) < MatmulPrecision.splitTolerance)
        #expect(abs(replaced - actual).max().item(Float.self) > 1e-3)
    }

    @Test func convertsPackedMLAProjection() throws {
        let json = Self.configJSON.replacingOccurrences(
            of: #""qk_nope_head_dim": 16"#, with: #""qk_nope_head_dim": 32"#)
        let config = try JSONDecoder().decode(KimiLinearConfiguration.self, from: Data(json.utf8))
        let model = KimiLinearModel(config)
        let name = "model.layers.3.self_attn"
        let projection = MLXRandom.normal([96, 32], key: MLXRandom.key(10))
        let (weight, scales, biases) = MLX.quantized(projection, groupSize: 32, bits: 4)
        var packed = [
            "\(name).kv_b_proj.weight": weight,
            "\(name).kv_b_proj.scales": scales,
            "\(name).kv_b_proj.biases": try #require(biases),
        ]
        let converted = model.sanitize(weights: packed)
        #expect(converted["\(name).embed_q.weight"]?.shape == [2, 32, 4])
        #expect(converted["\(name).unembed_out.weight"]?.shape == [2, 16, 4])
        #expect(converted["\(name).kv_b_proj.weight"] == nil)
        packed["\(name).kv_b_proj.weight"] = weight[0..., ..<1]
        let invalid = model.sanitize(weights: packed)
        #expect(invalid["\(name).kv_b_proj.weight"] != nil)
        #expect(invalid["\(name).embed_q.weight"] == nil)
    }

    @Test func checkpointMapsShortNamesAndPrecision() throws {
        let model = try Self.makeModel()
        let prefix = "model.layers.3.self_attn."
        let q = BaseConfiguration.Quantization(groupSize: 32, bits: 8)
        let checkpoint = ModelCheckpoint(
            weights: [
                prefix + "kv_a_norm.weight": MLXArray.ones([32]),
                prefix + "kv_a_proj.scales": MLXArray.ones([40, 2]),
                prefix + "kv_b_proj.weight": MLXArray.zeros([64, 32]),
            ],
            perLayerQuantization: .init(
                quantization: .init(groupSize: 32, bits: 4),
                perLayerQuantization: [
                    prefix + "kv_b_proj": .quantize(q), prefix + "kv_a_proj": .quantize(q),
                ]))
        let result = try model.prepareCheckpoint(checkpoint)
        #expect(result.weights[prefix + "kv_a_layernorm.weight"] != nil)
        #expect(result.weights[prefix + "kv_a_proj_with_mqa.scales"] != nil)
        for key in ["kv_a_proj_with_mqa", "embed_q", "unembed_out"] {
            #expect(result.perLayerQuantization?.quantization(layer: prefix + key)?.bits == 8)
        }
        var duplicate = checkpoint
        duplicate.weights[prefix + "kv_a_layernorm.weight"] = MLXArray.ones([32])
        #expect(throws: ModelCheckpoint.MappingError.self) {
            try model.prepareCheckpoint(duplicate)
        }
    }

    @Test(arguments: [200, 100])
    func tiledAttentionUsesTheRightMaskRowsAndUpdatesOnce(scoreBudget: Int) throws {
        let layer = KimiMLAAttention(try Self.makeModel().configuration)
        let regular = DirectAttentionKVCache()
        let tiled = DirectAttentionKVCache()
        for count in [7, 5, 1] {
            let input = MLXRandom.normal([1, count, 64], key: MLXRandom.key(UInt64(count)))
            let mask = createAttentionMask(h: input, cache: regular, returnArray: true)
            let expected = layer(input, mask: mask, cache: regular)
            let actual = layer(input, mask: mask, cache: tiled, scoreBudget: scoreBudget)
            #expect(tiled.offset == regular.offset)
            #expect(abs(actual - expected).max().item(Float.self) < MatmulPrecision.splitTolerance)
        }
    }

    @Test(arguments: [1 << 20, 100])
    func affineCacheContinuesAfterPrefill(scoreBudget: Int) throws {
        let json = Self.configJSON.replacingOccurrences(
            of: #""qk_rope_head_dim": 8"#, with: #""qk_rope_head_dim": 32"#)
        let config = try JSONDecoder().decode(KimiLinearConfiguration.self, from: Data(json.utf8))
        let layer = withRandomState(MLXRandom.RandomState(seed: 42)) { KimiMLAAttention(config) }
        let plain = DirectAttentionKVCache()
        let input = MLXRandom.normal([1, 6, 64], key: MLXRandom.key(42))
        eval(layer(input, mask: .none, cache: plain))
        let quantized = try plain.toQuantized(groupSize: 32, bits: 8)
        for length in [2, 1] {
            let x = MLXRandom.normal([1, length, 64], key: MLXRandom.key(UInt64(length)))
            let mask = createAttentionMask(h: x, cache: plain, returnArray: true)
            let expected = layer(x, mask: mask, cache: plain)
            let actual = layer(x, mask: mask, cache: quantized, scoreBudget: scoreBudget)
            #expect(abs(actual - expected).max().item(Float.self) < 0.02)
        }
    }

    @Test func rejectsInvalidKDALayers() {
        for ids in ["[1, 1]", "[0]", "[5]"] {
            let json = Self.configJSON.replacingOccurrences(of: "[1, 2, 3]", with: ids)
            #expect(throws: ModelFactoryError.self) {
                try JSONDecoder().decode(KimiLinearConfiguration.self, from: Data(json.utf8))
            }
        }
    }

    @Test(arguments: [false, true], [16, 32])
    func vectorDecayMatchesRecurrence(masked: Bool, keyHeads: Int) {
        func random(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed))
        }
        let q = random([2, 9, keyHeads, 64], 0) * 0.05
        let k = random([2, 9, keyHeads, 64], 1) * 0.05
        let v = random([2, 9, 32, 128], 2)
        let a = random([2, 9, 32, 64], 3)
        let b = random([2, 9, 32], 4)
        let state = random([2, 32, 128, 64], 5)
        let mask = masked ? random([2, 9], 6) .> 0 : nil
        func run(_ kernel: Bool) -> (MLXArray, MLXArray) {
            gatedDeltaUpdate(
                q: q, k: k, v: v, a: a, b: b, aLog: random([32, 1], 7),
                dtBias: random([32, 64], 8), state: state, mask: mask, useKernel: kernel)
        }
        let (output, final) = run(true)
        let reference = run(false)
        var expected = reference.0
        if let mask {
            expected = MLX.where(expandedDimensions(mask, axes: [2, 3]), expected, MLXArray(0))
        }
        #expect(abs(output - expected).max().item(Float.self) < 1e-5)
        #expect(abs(final - reference.1).max().item(Float.self) < 1e-5)
    }

    @Test func streamedToolCall() throws {
        let format = try #require(Self.makeModel().toolCallFormat)
        let processor = ToolCallProcessor(format: format)
        for chunk in [
            "<|tool_calls_section_begin|>", "<|tool_call_begin|>functions.read:0",
            "<|tool_call_argument_begin|>", #"{"path":"a.swift"}"#,
            "<|tool_call_end|>", "<|tool_calls_section_end|>",
        ] {
            _ = processor.processChunk(chunk)
        }
        #expect(processor.drainToolCalls().map { $0.function.name } == ["read"])
    }
}
