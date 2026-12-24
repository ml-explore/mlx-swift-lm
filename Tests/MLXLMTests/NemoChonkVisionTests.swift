import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import os

@testable import MLXVLM

struct NemoChonkVisionTests {
    private static let config = Data(
        """
        {"model_type":"mistral_large5","spatial_merge_size":2,"image_token_index":10,
         "image_break_token_id":12,"image_end_token_id":13,"adapter_bias":false,
         "add_pre_mm_projector_layer_norm":true,"projector_gelu_tanh_approximate":true,
         "vision_config":{"model_type":"pixtral","num_hidden_layers":1,"hidden_size":32,
           "intermediate_size":64,"num_attention_heads":2,"patch_size":14,"image_size":112},
         "text_config":{"hidden_size":128,"intermediate_size":256,"vocab_size":256,
           "num_hidden_layers":3,"hybrid_layer_pattern":"M-*EME","rms_norm_eps":0.00001,
           "num_attention_heads":4,"num_key_value_heads":1,"head_dim":32,"v_head_dim":32,
           "num_residual_streams":3,"wide_residual_max_forget":0.1,
           "activation_tanh_clamp_scale":16,"linear_num_key_heads":2,"linear_num_value_heads":2,
           "linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,
           "linear_num_householder":3,"n_routed_experts":8,"num_experts_per_tok":2,
           "n_shared_experts":1,"moe_intermediate_size":64,"moe_latent_size":32,
           "router_bias_space":"score","routed_scaling_factor":3.16,"scoring_func":"sigmoid",
           "norm_topk_prob":true,"index_topk":4,"index_n_heads":2,"index_head_dim":32,
           "indexer_norm_eps":0.000001}}
        """.utf8)

    @Test func packedProjections() throws {
        let checkpoint = try NemoChonkCheckpoint(data: Self.config)
        let layer = "language_model.model.layers.0."
        let source = layer + "self_attn.wqkv_gate"
        let target = layer + "linear_attn."
        let q = try JSONDecoder().decode(
            BaseConfiguration.self,
            from: Data(
                """
                {"model_type":"mistral_large5","quantization":{"bits":3,"group_size":64,
                 "\(source)":{"bits":8,"group_size":64}}}
                """.utf8))
        let converted = try checkpoint.prepare(
            .init(
                weights: [
                    source + ".scales": MLXArray(0 ..< 512).reshaped(512, 1),
                    layer + "attention_wide_residual.retention_logit": MLXArray.zeros([3]),
                    "language_model.mtp.skip": MLXArray(0),
                ], perLayerQuantization: q.perLayerQuantization))
        let gate = try #require(converted.weights[target + "o_gate.scales"])
        #expect(gate.shape == [64, 1])
        #expect(gate[0, 0].item(Int.self) == 448)
        #expect(converted.perLayerQuantization?.quantization(layer: target + "o_gate")?.bits == 8)
        let retain = try #require(converted.weights[layer + "attn_conn.retain_weight"])
        #expect(retain[0].item(Float.self) == 0.95)
        #expect(converted.weights.count == 5)
        #expect(throws: ModelFactoryError.self) {
            try checkpoint.prepare(.init(weights: [source + ".weight": MLXArray.zeros([511, 1])]))
        }
    }

    @Test func packedProjectionDoesNotOverwriteASplitOne() throws {
        let checkpoint = try NemoChonkCheckpoint(data: Self.config)
        let layer = "language_model.model.layers.0."
        var weights = [
            layer + "self_attn.wqkv_gate.weight": MLXArray(0 ..< 512).reshaped(512, 1),
            layer + "linear_attn.q_proj.weight": MLXArray.zeros([64, 1]),
        ]
        #expect(throws: ModelCheckpoint.MappingError.self) {
            try checkpoint.prepare(.init(weights: weights))
        }
        weights.removeValue(forKey: layer + "linear_attn.q_proj.weight")
        #expect(try checkpoint.prepare(.init(weights: weights)).weights.count == 4)
    }

    @Test func packedReflectionsKeepChannelsAligned() throws {
        let checkpoint = try NemoChonkCheckpoint(data: Self.config)
        let layer = "language_model.model.layers.0."
        let src = layer + "self_attn."
        let dst = layer + "linear_attn."
        let rows = MLXArray(0 ..< 512).reshaped(512, 1)
        var weights = [String: MLXArray]()
        for suffix in ["weight", "scales", "biases"] {
            weights[src + "wqkv_gate." + suffix] = rows
            weights[src + "w_decay_beta." + suffix] = rows[..<8]
        }
        weights[src + "conv1d.weight"] = broadcast(
            rows[..<448].reshaped(448, 1, 1), to: [448, 4, 1])
        let converted = try checkpoint.prepare(.init(weights: weights))
        let output = converted.weights
        // Two heads, three reflections per head, 32 channels per K or V vector.
        let order = [0, 3, 1, 4, 2, 5]
        let conv = try #require(output[dst + "conv1d.weight"])
        for suffix in ["weight", "scales", "biases"] {
            let beta = try #require(output[dst + "beta_proj." + suffix])
            #expect(beta.asArray(Int32.self) == order.map { Int32($0 + 2) })
            for (name, offset) in [("k_proj", 64), ("v_proj", 256)] {
                let projection = try #require(output[dst + name + "." + suffix])
                for (i, channel) in order.enumerated() {
                    let expected = offset + channel * 32
                    #expect(projection[i * 32, 0].item(Int.self) == expected)
                    #expect(conv[offset + i * 32, 3, 0].item(Int.self) == expected)
                }
            }
        }
        // Conversion saves these tensors under their prepared names.
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("model.safetensors")
        try MLX.save(arrays: output, url: url)
        let reloaded = try checkpoint.prepare(.init(weights: loadArrays(url: url)))
        let restored = try #require(reloaded.weights[dst + "conv1d.weight"])
        #expect(arrayEqual(conv, restored).item(Bool.self))

        weights[src + "conv1d.weight"] = MLXArray.zeros([448, 1, 4])
        #expect(throws: ModelFactoryError.self) { try checkpoint.prepare(.init(weights: weights)) }
    }

    @Test func pixtralMatchesPython() throws {
        let config = try JSONDecoder().decode(
            PixtralVisionConfiguration.self,
            from: Data(
                """
                {"model_type":"pixtral","num_hidden_layers":1,"hidden_size":8,
                 "intermediate_size":16,"num_attention_heads":2,"patch_size":14,"image_size":112}
                """.utf8))
        let tower = PixtralVision.PixtralVisionModelInner(config)
        var weights = [String: MLXArray]()
        let parameters = tower.parameters().flattened().sorted { $0.0 < $1.0 }
        for (i, (name, param)) in parameters.enumerated() {
            let key = MLXRandom.key(UInt64(i))
            let w = MLXRandom.uniform(-0.125 ..< 0.125, param.shape, key: key)
            weights[name] = param.ndim == 1 ? w + 1 : w
        }
        try tower.update(parameters: ModuleParameters.unflattened(weights), verify: .all)

        // tools/nemochonk-vision-reference.py uses both orientations to check the two RoPE axes.
        let expected: [[Float]] = [
            [
                -0.26232642, -1.6716006, -0.10230988, -1.6215998,
                0.089346707, -0.24187177, 0.4660241, 1.6781927,
                1.7758826, -0.46752793, -0.093738422, 1.8212482,
                -0.91982692, -0.29914165, 0.33258823, -1.0163742,
                0.57536149, 0.77477515, -0.044124439, -0.28893745,
                -0.58936125, -0.0044217166, -2.115191, 1.2455621,
                -0.71449906, -0.4349857, 1.0714214, 0.73887485,
                -0.6150099, -2.3527186, 0.0037033414, -0.98973167,
                -1.2777631, -0.92673773, 0.59029233, -0.2125607,
                0.77986449, 1.2784773, 1.4011618, -0.9265312,
                1.1818318, 1.8791995, -0.029825639, 0.52271783,
                -0.46740633, -0.54738784, 0.42411935, 1.5056984,
                0.49437273, -0.71930432, 0.47904599, 0.99785268,
                -0.070469417, 2.5145965, 0.026340222, -1.1572937,
                0.31707439, -0.11095596, -0.65983486, 0.87145591,
                -0.48697791, -0.5941053, -0.76446044, 2.573437,
            ],
            [
                0.55510932, -0.45269942, 2.3408284, -0.3223227,
                -0.80439335, 0.7393043, 0.27417091, 0.49493781,
                1.2981337, -0.9188031, 0.44978091, -1.3538272,
                -0.54321295, 0.63875866, 0.60672313, 1.7591939,
                -0.43436274, -0.66156948, -2.2054315, -0.88951081,
                -0.38188654, -0.53314304, -0.82340258, -0.52601671,
                -0.80636466, 0.41022325, 0.3716352, -0.11888021,
                2.2592666, 0.5089581, 0.62536502, -0.46070933,
                1.0292566, -1.8234473, 0.14021076, 0.47163737,
                -1.0700707, -0.68351138, 0.61359251, 1.0274669,
                0.92077345, 0.57682216, 0.50902313, -1.7914814,
                0.64807665, -1.2466017, -0.26989529, 1.5694312,
                0.62437207, -1.2633041, 0.8227796, -1.5278097,
                -0.99100435, -0.20201555, -1.1393516, 0.74769032,
                -2.1260891, 1.0444463, 1.3738298, 0.14003848,
                -0.20930223, 0.62111485, 0.081186265, -0.039178062,
            ],
        ]
        // The CPU reference differs by up to 5.92e-5 with TF32 on M5 Max.
        let tolerance: Float = MatmulPrecision.tolerance(float32: 1e-5, reduced: 1e-4)
        for (i, (height, width)) in [(28, 56), (56, 28)].enumerated() {
            let pixels = MLXRandom.uniform(-1 ..< 1, [1, height, width, 3], key: MLXRandom.key(42))
            let features = tower(pixels).0
            try #require(features.shape == [1, 8, 8])
            let error = abs(features.reshaped(-1) - MLXArray(expected[i])).max().item(Float.self)
            #expect(error < tolerance, "\(height) x \(width), max error \(error)")
        }
    }

    @Test func imagePrefill() throws {
        let model = try withRandomState(MLXRandom.RandomState(seed: 2)) {
            try NemoChonkVLM(data: Self.config)
        }
        func run(_ step: Int, _ pixels: MLXArray) throws -> MLXArray {
            let input = LMInput(
                text: .init(tokens: MLXArray([1, 10, 10, 13, 4]).reshaped(1, -1)),
                image: .init(pixels: pixels, frames: [THW(1, 28, 56)]))
            let output = try model.prepare(
                input, cache: try model.newCache(parameters: nil), state: nil,
                prefill: .init(stepSize: step))
            guard case .logits(let result) = output else { throw VLMError.imageRequired }
            return result.logits
        }
        let pixels = MLXArray.ones([28 * 56, 3])
        let full = try run(64, pixels)
        let chunked = try run(2, pixels)
        #expect(full.shape == [1, 1, 256])
        let changed = try run(64, MLXArray.zeros(pixels.shape))
        // Splitting the prompt changes which projections can use TF32.
        let tolerance: Float = MatmulPrecision.tolerance(float32: 1e-4, reduced: 0.004)
        #expect(abs(full - chunked).max().item(Float.self) < tolerance)
        #expect(abs(full - changed).max().item(Float.self) > MatmulPrecision.splitTolerance)
        #expect(throws: VLMError.self) { try run(64, MLXArray.zeros([28 * 28, 3])) }
    }

    @Test func directForwardIgnoresIncompleteCaches() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let tokens = MLXArray([1, 2, 3]).reshaped(1, -1)
        let expected = model(tokens, cache: nil)
        var cache = try model.newCache(parameters: nil)
        cache.removeLast()
        for incomplete in [[], cache] {
            let logits = model(tokens, cache: incomplete)
            #expect(allClose(logits, expected).item(Bool.self))
            #expect(incomplete.allSatisfy { $0.state.isEmpty })
        }
    }

    @Test func rejectsIncompletePromptCache() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let prompt = LMInput(tokens: MLXArray([1, 2, 3]))
        var cache = try model.newCache(parameters: nil)
        cache.removeLast()
        for incomplete in [[], cache] {
            #expect(throws: VLMError.self) {
                try model.prepare(prompt, cache: incomplete, state: nil, prefill: .init())
            }
        }
    }

    @Test func rejectsWrongCacheTypesBeforePrefill() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let prompt = LMInput(tokens: MLXArray([1, 2, 3, 4, 5]))
        let incompatible: [(Int, any KVCache)] = [
            (0, KVCacheSimple()),
            (1, KVCacheSimple()),
            (1, CacheList(KVCacheSimple())),
            (1, CacheList(KVCacheSimple(), KVCacheSimple())),
        ]
        for (index, wrong) in incompatible {
            var invalid = try model.newCache(parameters: nil)
            invalid[index] = wrong
            #expect(throws: VLMError.self) {
                try model.prepare(prompt, cache: invalid, state: nil, prefill: .init(stepSize: 2))
            }
            #expect(invalid.allSatisfy { $0.state.isEmpty })
        }
    }

    @Test func rejectsConvolutionHistoryAsGDPState() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let prompt = LMInput(tokens: MLXArray([1, 2, 3]))
        let rewind = RewindableConvolutionCache(stateLength: 3)
        let prior = MLXArray.zeros([1, 3, 448])
        rewind.record(input: .ones([1, 1, 448]), initialState: prior, currentState: prior)
        var cache = try model.newCache(parameters: nil)
        cache[0] = rewind
        #expect(throws: VLMError.self) {
            try model.prepare(prompt, cache: cache, state: nil, prefill: .init(stepSize: 64))
        }
        #expect(rewind.offset == 1)
        #expect(cache.dropFirst().allSatisfy { $0.state.isEmpty })
    }

    @Test func rejectsMissingOrMalformedGDPStateOnWarmPrefill() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray([1, 2, 3]).reshaped(1, -1), cache: cache))
        let prompt = LMInput(tokens: MLXArray([4, 5]))
        let invalidShape = MambaCache()
        invalidShape[0] = MLXArray.zeros([1, 3, 448])
        invalidShape[1] = MLXArray.zeros([1, 2, 32, 31])
        for replacement in [MambaCache(), invalidShape] {
            var incomplete = cache
            incomplete[0] = replacement
            #expect(throws: VLMError.self) {
                try model.prepare(
                    prompt, cache: incomplete, state: nil, prefill: .init(stepSize: 64))
            }
            #expect((cache[1] as? CacheList)?[0].offset == 3)
        }
    }

    @Test func rejectsFreshAttentionCacheOverRecurrentHistory() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let cache = try model.newCache(parameters: nil)
        eval(model(MLXArray([1, 2, 3]).reshaped(1, -1), cache: cache))
        let fresh = try model.newCache(parameters: nil)
        var mixed = cache
        for (index, entry) in fresh.enumerated() where entry is CacheList { mixed[index] = entry }
        #expect(throws: VLMError.self) {
            try model.prepare(
                LMInput(tokens: MLXArray([4, 5])), cache: mixed, state: nil,
                prefill: .init(stepSize: 64))
        }
        #expect(cache.contains { ($0 as? CacheList)?[0].offset == 3 })
    }

    @Test func rejectsUnsupportedPreparedMedia() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let text = LMInput.Text(tokens: MLXArray([1, 2, 3]))
        let inputs = [
            LMInput(text: text, video: .init(pixels: .zeros([1]))),
            LMInput(text: text, audio: .init(samples: .zeros([1]))),
        ]
        for input in inputs {
            let cache = try model.newCache(parameters: nil)
            #expect(throws: VLMError.self) {
                try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: 2))
            }
            #expect(cache.allSatisfy { $0.state.isEmpty })
        }
    }

    @Test func rejectsAudioBeforeTokenization() async throws {
        let processor = try NemoChonkProcessor(
            data: Self.config, tokenizer: VocabTokenizer(vocabulary: []))
        let audio = UserInput.Audio.array(MLXArray.zeros([2]).materialized())
        let input = UserInput(prompt: "Describe the audio", audios: [audio])
        await #expect(throws: VLMError.self) {
            try await processor.prepare(input: input)
        }
    }

    @Test(arguments: [2, 64])
    func rejectsPaddingBeforePrefill(step: Int) throws {
        let model = try NemoChonkVLM(data: Self.config)
        let cache = try model.newCache(parameters: nil)
        let prompt = LMInput(tokens: MLXArray([0, 1, 2]), mask: MLXArray([0, 1, 1]))
        #expect(throws: VLMError.self) {
            try model.prepare(prompt, cache: cache, state: nil, prefill: .init(stepSize: step))
        }
        #expect(cache.allSatisfy { $0.offset == 0 })
    }

    @Test func textOnlyPromptHasOneBatchAxis() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let prompt = LMInput(
            tokens: MLXArray([1, 2, 3]).reshaped(1, -1), mask: MLXArray.ones([1, 3]))
        let result = try model.prepare(
            prompt, cache: try model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 64))
        guard case .tokens(let text) = result else {
            Issue.record("Expected prompt tokens")
            return
        }
        #expect(text.tokens.shape == [3])
        #expect(text.mask?.shape == [3])
    }

    @Test func nextTokenLogitsProjectsOnlyTheLastRows() throws {
        let model = try NemoChonkVLM(data: Self.config)
        quantize(model: model.language, groupSize: 64, bits: 8) { path, _ in path == "lm_head" }
        let tokens = MLXArray(0 ..< 200).reshaped(1, -1)
        let expected = model(tokens, cache: try model.newCache(parameters: nil))
        let result = model.nextTokenLogits(
            .init(tokens: tokens), cache: try model.newCache(parameters: nil), state: nil)
        #expect(result.logits.dim(1) < tokens.dim(1))
        #expect(arrayEqual(result.logits[0..., -1], expected[0..., -1]).item(Bool.self))
    }

    @Test(arguments: [false, true])
    func prefillKeepsLastFullBlock(emit: Bool) throws {
        let model = try predictionModel()
        let prompt = LMInput(tokens: MLXArray(1 ..< 9).reshaped(1, -1))
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = emit
        let boundaries = OSAllocatedUnfairLock(initialState: [Int]())
        let output = try model.prepare(
            prompt, cache: try model.newCache(parameters: nil), state: state,
            prefill: .init(
                stepSize: 4,
                progress: { count, _ in boundaries.withLock { $0.append(count) } }))
        guard case .logits(let result) = output else {
            Issue.record("Expected the last prompt block to produce logits")
            return
        }
        #expect(result.logits.dim(1) == 1)
        #expect(boundaries.withLock { $0 } == [4, 8])
    }

    private static var predictionConfig: Data {
        let raw = String(decoding: config, as: UTF8.self)
        let text = raw.replacingOccurrences(
            of: #""text_config":{"#,
            with: """
                "text_config":{"mtp_config":{"depth":3,"n_layers":1,"shortcut_moe":true,
                 "is_moe":true,"nope":"nope","target_activation_layers":"-1","norm_strategy":"megatron",
                 "dsa":{"topk":4,"head_dim":32,"n_heads":2,"norm_eps":0.000001}},
                """)
        return Data(text.utf8)
    }

    private func predictionModel() throws -> NemoChonkVLM {
        try withRandomState(MLXRandom.RandomState(seed: 42)) {
            try NemoChonkVLM(data: Self.predictionConfig)
        }
    }

    private func predictionDrafter() throws -> NemoChonkMTPDraftModel {
        try withRandomState(MLXRandom.RandomState(seed: 7)) {
            try NemoChonkMTPDraftModel(
                modelType: "mistral_large5", configuration: Self.predictionConfig)
        }
    }

    /// A checkpoint folder holding the target and its head, as the model's own tensors name them.
    private func writeCheckpoint(
        target: NemoChonkVLM, drafter: NemoChonkMTPDraftModel
    ) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var weights = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        for (key, value) in drafter.parameters().flattened() {
            weights["language_model." + key] = value
        }
        try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        try Self.predictionConfig.write(to: directory.appendingPathComponent("config.json"))
        return directory
    }

    @Test func targetLoadsWithoutThePredictionHead() throws {
        let model = try predictionModel()
        let directory = try writeCheckpoint(target: model, drafter: try predictionDrafter())
        defer { try? FileManager.default.removeItem(at: directory) }
        let input = LMInput(
            text: .init(tokens: MLXArray([1, 10, 10, 13, 4]).reshaped(1, -1)),
            image: .init(pixels: MLXArray.ones([28 * 56, 3]), frames: [THW(1, 28, 56)]))
        func logits() throws -> MLXArray {
            let result = try model.prepare(
                input, cache: try model.newCache(parameters: nil), state: nil,
                prefill: .init(stepSize: 64))
            guard case .logits(let output) = result else { throw VLMError.imageRequired }
            return output.logits
        }
        #expect(!model.parameters().flattened().contains { $0.0.contains(".mtp.") })
        try loadWeights(modelDirectory: directory, model: model, componentLoading: .immediate)
        let expected = try logits()
        eval(expected)
        model.inputOnlyEmbeddings.first?.freeze()
        try loadWeights(modelDirectory: directory, model: model, embeddingStorage: .backed)
        #expect(model.inputOnlyEmbeddings.first is FileBackedEmbedding)
        #expect(!model.namedModules().contains { $0.0 == "vision_tower" })
        #expect(model.evict([.vision]).isEmpty)
        for _ in 0 ..< 2 {
            let actual = try logits()
            #expect(arrayEqual(expected, actual).item(Bool.self))
            #expect(model.evict([.vision]) == [.vision])
        }
    }

    @Test func factoryLoadsThePredictionHeadFromTheTargetCheckpoint() async throws {
        let model = try predictionModel()
        let saved = try predictionDrafter()
        let directory = try writeCheckpoint(target: model, drafter: saved)
        defer { try? FileManager.default.removeItem(at: directory) }
        let context = try await MTPDrafterModelFactory.visionLanguage.load(
            from: directory, using: NoTokenizerLoader())
        let drafter = try #require(context.model as? NemoChonkMTPDraftModel)
        let expected = Dictionary(uniqueKeysWithValues: saved.parameters().flattened())
        let actual = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())
        #expect(!expected.isEmpty)
        #expect(Set(actual.keys) == Set(expected.keys))
        for (key, value) in expected {
            let loaded = try #require(actual[key])
            #expect(arrayEqual(value, loaded).item(Bool.self), "\(key)")
        }
        try drafter.validateCompatibility(with: model)

        // The head drafts for the target the checkpoint came from.
        let input = LMInput(
            text: .init(tokens: MLXArray([1, 10, 10, 13, 4]).reshaped(1, -1)),
            image: .init(pixels: MLXArray.ones([28 * 56, 3]), frames: [THW(1, 28, 56)]))
        var parameters = GenerateParameters(maxTokens: 8, temperature: 0)
        parameters.prefill = .init(stepSize: 2)
        var plain = try TokenIterator(input: input, model: model, parameters: parameters)
        var mtp = try MTPSpeculativeTokenIterator(
            input: input, mainModel: model, drafter: drafter, parameters: parameters, blockSize: 2)
        for _ in 0 ..< 8 {
            let next = plain.next()
            let expectedToken = try #require(next)
            #expect(mtp.next() == expectedToken)
        }
        #expect(mtp.passthroughReason == nil)
        #expect(mtp.proposedCount > 0)
    }

    @Test func loadedPredictionHeadRunsInInferenceMode() async throws {
        let directory = try writeCheckpoint(
            target: try predictionModel(), drafter: try predictionDrafter())
        defer { try? FileManager.default.removeItem(at: directory) }
        let context = try await MTPDrafterModelFactory.visionLanguage.load(
            from: directory, using: NoTokenizerLoader())
        #expect(context.model.namedModules().allSatisfy { !$0.1.training })
    }

    @Test func headRequiresTargetOfItsConfiguration() throws {
        let drafter = try predictionDrafter()
        let model = try predictionModel()
        try drafter.validateCompatibility(with: model)
        // The head fits any target of its text configuration, such as another quantization.
        let plain: any LanguageModel = try NemoChonkVLM(data: Self.config)
        try drafter.validateCompatibility(with: plain)
        let wider = String(decoding: Self.predictionConfig, as: UTF8.self)
            .replacingOccurrences(of: #""hidden_size":128"#, with: #""hidden_size":256"#)
        let other: any LanguageModel = try NemoChonkVLM(data: Data(wider.utf8))
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try drafter.validateCompatibility(with: other)
        }
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try drafter.validateCompatibility(with: try predictionTextOnly())
        }
    }

    private func predictionTextOnly() throws -> NemoChonkModel {
        let checkpoint = try NemoChonkCheckpoint(data: Self.predictionConfig)
        return NemoChonkModel(checkpoint.language)
    }

    @Test func checkpointWithoutAHeadHasNoDrafter() throws {
        #expect(throws: ModelFactoryError.self) {
            try NemoChonkMTPDraftModel(modelType: "mistral_large5", configuration: Self.config)
        }
    }

    @Test(arguments: [true, false])
    func predictionMatchesGreedy(accept: Bool) throws {
        let model = try predictionModel()
        let head = try predictionDrafter()
        // A zero output gives token zero. Force agreement or make only the head propose zero.
        let weight = try #require(
            accept
                ? model.parameters().flattened().first { $0.0 == "language_model.lm_head.weight" }?
                    .1
                : head.parameters().flattened().first { $0.0 == "mtp.norm.weight" }?.1)
        weight[0...] = MLXArray.zeros(weight.shape)
        let input = LMInput(
            text: .init(tokens: MLXArray([1, 10, 10, 13, 4]).reshaped(1, -1)),
            image: .init(pixels: MLXArray.ones([28 * 56, 3]), frames: [THW(1, 28, 56)]))
        var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        parameters.prefill = .init(stepSize: 2)
        var plain = try TokenIterator(input: input, model: model, parameters: parameters)
        var mtp = try MTPSpeculativeTokenIterator(
            input: input, mainModel: model, drafter: head, parameters: parameters, blockSize: 2)
        for _ in 0 ..< 12 {
            let next = plain.next()
            let expected = try #require(next)
            #expect(mtp.next() == expected)
        }
        #expect(mtp.next() == nil)
        #expect(mtp.passthroughReason == nil)
        #expect(mtp.proposedCount > 0)
        if accept {
            #expect(mtp.proposedCount == mtp.acceptedCount)
        } else {
            #expect(mtp.proposedCount > mtp.acceptedCount)
        }
    }

    @Test(arguments: [true, false])
    func predictionAfterVerificationMatchesFreshDrafter(accept: Bool) throws {
        let model = try predictionModel()
        model.train(false)
        let drafter = try predictionDrafter()
        let sampler = ArgMaxSampler()
        var params = GenerateParameters(temperature: 0)
        params.prefill = .init(stepSize: 2)
        var state = drafter.makeState(parameters: params)
        #expect(state.promptPrefill.resolvedStepSize() == 2)
        let prefix = MLXArray([1, 7, 3, 8, 4]).reshaped(1, 5)
        let hidden = MLXRandom.normal([1, 7, 128], key: MLXRandom.key(19))
        let bonus = MLXArray(9).reshaped(1, 1)
        drafter.prepareDrafterState(
            target: model, promptTokens: prefix, targetHidden: hidden[0..., ..<5],
            firstBonus: bonus, positionDeltas: nil, state: &state, sampler: sampler)
        let proposal = drafter.draftBlock(
            target: model, lastToken: bonus, lastHidden: hidden[0..., 4 ..< 5],
            sharedKV: [:], positionDeltas: nil, queryOffset: 5, blockSize: 2,
            state: &state, sampler: sampler)

        let final = MLXArray(17).reshaped(1, 1)
        drafter.commitDrafterState(
            target: model, targetHidden: hidden[0..., 5...],
            draftTokens: accept ? proposal : proposal[0..., ..<0],
            acceptedCount: accept ? 1 : 0, finalToken: final, positionDeltas: nil,
            state: &state, sampler: sampler)
        let actual = try #require(state.seedToken)

        params.prefill = .init(chunking: .unchunked)
        var fresh = drafter.makeState(parameters: params)
        let accepted = concatenated(accept ? [prefix, bonus, proposal] : [prefix, bonus], axis: 1)
        drafter.prepareDrafterState(
            target: model, promptTokens: accepted, targetHidden: hidden[0..., ..<accepted.dim(1)],
            firstBonus: final, positionDeltas: nil, state: &fresh, sampler: sampler)
        let expected = try #require(fresh.seedToken)
        #expect(actual.item(Int.self) == expected.item(Int.self))
        #expect(proposal.item(Int.self) != 0 || actual.item(Int.self) != 0)
        #expect(state.nextPosition == accepted.dim(1))
        #expect(state.nextPosition == fresh.nextPosition)
    }

    @Test func cancelledDrafterPrefillDoesNotSeedPrediction() async throws {
        try await Task {
            let model = try predictionModel()
            let drafter = try predictionDrafter()
            var params = GenerateParameters(temperature: 0)
            params.prefill = .init(stepSize: 2)
            var state = drafter.makeState(parameters: params)
            withUnsafeCurrentTask { $0?.cancel() }
            drafter.prepareDrafterState(
                target: model, promptTokens: MLXArray([1, 2, 3, 4]),
                targetHidden: MLXArray.ones([1, 4, 128]), firstBonus: MLXArray([5]),
                positionDeltas: nil, state: &state, sampler: ArgMaxSampler())
            #expect(state.seedToken == nil)
            #expect(state.nextPosition == 0)
            #expect(state.cache.allSatisfy { $0.state.isEmpty })
        }.value
    }

    @Test func rejectionRestoresRecurrentStateAndAttentionRows() throws {
        let model = try predictionModel()
        let plain = try model.newCache(parameters: nil)
        let verified = try model.newCache(parameters: nil)
        // The first verification pair crosses the four-key index threshold.
        let prompt = MLXArray([1, 2, 3]).reshaped(1, -1)
        _ = model(prompt, cache: plain)
        _ = model(prompt, cache: verified)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpCacheCheckpointIndexKey] = 1
        for token in 4 ... 9 {
            _ = model(MLXArray([token]).reshaped(1, 1), cache: plain)
            let pair = LMInput.Text(tokens: MLXArray([token, 42]).reshaped(1, 2))
            _ = model(pair, cache: verified, state: state)
            let count = rewindSpeculativePromptCache(verified, numTokens: 1)
            #expect(count == 1)
            #expect(verified[0].state.count == 2)
            for (a, b) in zip(plain[0].state, verified[0].state) {
                #expect(abs(a - b).max().item(Float.self) < 1e-5)
            }
            // K, V, and index keys must all exclude the rejected row, even after reuse.
            let expected = plain[1].state
            let restored = verified[1].state
            try #require(expected.count == 3 && restored.count == expected.count)
            for (a, b) in zip(expected, restored) {
                try #require(a.shape == b.shape)
                #expect(a.dim(2) == token)
                #expect(abs(a - b).max().item(Float.self) < 1e-5)
            }
        }
    }
}

private struct NoTokenizerLoader: TokenizerLoader {
    func load(from url: URL) async throws -> any Tokenizer {
        throw ModelFactoryError.invalidConfiguration("A drafter borrows the target tokenizer.")
    }
}
