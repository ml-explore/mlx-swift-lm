import Foundation
import MLX
import MLXLMCommon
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

    @Test func textOnlyPromptHasOneBatchAxis() throws {
        let model = try NemoChonkVLM(data: Self.config)
        let prompt = LMInput(tokens: MLXArray([1, 2, 3]).reshaped(1, -1))
        let result = try model.prepare(
            prompt, cache: try model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 64))
        guard case .tokens(let text) = result else {
            Issue.record("Expected prompt tokens")
            return
        }
        #expect(text.tokens.shape == [3])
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
