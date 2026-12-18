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
        let output = try checkpoint.prepare(.init(weights: weights)).weights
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
                -0.26234406, -1.671611, -0.10233329, -1.6216424,
                0.089359403, -0.24187596, 0.46602741, 1.678198,
                1.7758704, -0.46751934, -0.09376578, 1.8211899,
                -0.91979921, -0.29912874, 0.33259517, -1.0163429,
                0.57537401, 0.7747643, -0.044146486, -0.28898177,
                -0.58934087, -0.0044316524, -2.1151795, 1.2455934,
                -0.71451336, -0.43498254, 1.0713948, 0.73881567,
                -0.61497855, -2.3527184, 0.0037134094, -0.98972577,
                -1.2777674, -0.9267413, 0.59027123, -0.21259822,
                0.77986705, 1.2784903, 1.4011457, -0.92650169,
                1.1818221, 1.879198, -0.029878136, 0.52270162,
                -0.46737686, -0.5473845, 0.42410553, 1.5057167,
                0.49437442, -0.71929377, 0.47901395, 0.99782842,
                -0.070446722, 2.5146189, 0.026341099, -1.1572967,
                0.31707281, -0.11094529, -0.65986568, 0.87141764,
                -0.48695782, -0.59409428, -0.76445419, 2.5734572,
            ],
            [
                0.5551185, -0.45268962, 2.3408048, -0.32232764,
                -0.80439049, 0.73927933, 0.27416357, 0.49496436,
                1.2981389, -0.91879958, 0.44974256, -1.3538332,
                -0.54321176, 0.63873523, 0.60673034, 1.7592182,
                -0.43436721, -0.66154969, -2.2054312, -0.88950068,
                -0.38190797, -0.53315866, -0.82342917, -0.52599198,
                -0.80634755, 0.41023579, 0.37165359, -0.11885793,
                2.2592258, 0.50896549, 0.62534326, -0.46066487,
                1.029261, -1.8234342, 0.14020696, 0.47164613,
                -1.0700879, -0.68352306, 0.61358511, 1.0274785,
                0.92077488, 0.57682741, 0.50896668, -1.7914717,
                0.64807898, -1.2466323, -0.26990727, 1.5694491,
                0.62439072, -1.2633042, 0.82277048, -1.5278177,
                -0.99101108, -0.20202892, -1.139346, 0.74771392,
                -2.1260724, 1.0444505, 1.3738278, 0.14003956,
                -0.20931925, 0.62109286, 0.081164792, -0.039136738,
            ],
        ]
        for (i, (height, width)) in [(28, 56), (56, 28)].enumerated() {
            let pixels = MLXRandom.uniform(-1 ..< 1, [1, height, width, 3], key: MLXRandom.key(42))
            let features = tower(pixels, singleImage: true).0
            try #require(features.shape == [1, 8, 8])
            let error = abs(features.reshaped(-1) - MLXArray(expected[i])).max().item(Float.self)
            #expect(error < 1e-5, "\(height) x \(width)")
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

    private func predictionModel() throws -> NemoChonkVLM {
        let raw = String(decoding: Self.config, as: UTF8.self)
        let text = raw.replacingOccurrences(
            of: #""text_config":{"#,
            with: """
                "text_config":{"mtp_config":{"depth":3,"n_layers":1,"shortcut_moe":true,
                 "is_moe":true,"nope":"nope","target_activation_layers":"-1","norm_strategy":"megatron",
                 "dsa":{"topk":4,"head_dim":32,"n_heads":2,"norm_eps":0.000001}},
                """)
        return try withRandomState(MLXRandom.RandomState(seed: 42)) {
            try NemoChonkVLM(data: Data(text.utf8))
        }
    }

    @Test func loadingAndEvictingVisionPreservesPredictionHead() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try predictionModel()
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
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
        try loadWeights(modelDirectory: directory, model: model, componentLoading: .immediate)
        let expected = try logits()
        eval(expected)
        try loadWeights(modelDirectory: directory, model: model)
        #expect(!model.namedModules().contains { $0.0 == "vision_tower" })
        #expect(model.evict([.vision]).isEmpty)
        for _ in 0 ..< 2 {
            let actual = try logits()
            #expect(arrayEqual(expected, actual).item(Bool.self))
            #expect(nemoChonkDrafter(for: model) != nil)
            #expect(model.evict([.vision]) == [.vision])
        }
    }

    @Test func strippedCheckpointLoadsWithoutPredictionHead() throws {
        let model = try predictionModel()
        let weights = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().filter {
                !$0.0.hasPrefix("language_model.mtp.")
            })
        _ = try model.prepareCheckpoint(ModelCheckpoint(weights: weights))
        try model.update(parameters: .unflattened(weights), verify: .all)
        #expect(nemoChonkDrafter(for: model) == nil)
    }

    @Test func headRequiresMatchingTarget() throws {
        let plain = try NemoChonkVLM(data: Self.config)
        #expect(nemoChonkDrafter(for: plain) == nil)
        let model = try predictionModel()
        let head = try #require(nemoChonkDrafter(for: model))
        try head.validateCompatibility(with: model)
        #expect(throws: MTPDrafterCompatibilityError.self) {
            try head.validateCompatibility(with: plain)
        }
    }

    @Test(arguments: [true, false])
    func predictionMatchesGreedy(accept: Bool) throws {
        let model = try predictionModel()
        let head = try #require(nemoChonkDrafter(for: model))
        // A zero output gives token zero. Force agreement or make only the head propose zero.
        let key = accept ? "language_model.lm_head.weight" : "language_model.mtp.norm.weight"
        let weight = try #require(model.parameters().flattened().first { $0.0 == key }?.1)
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
