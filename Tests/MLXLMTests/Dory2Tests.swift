import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// NVIDIA Nemotron-Labs Dory 2.0 on a tiny random model.
@Suite(.serialized)
struct Dory2Tests {
    private static func json(
        loops: Int = 2, typesKey: String = "layer_types", outputLayers: Int = 2,
        activation: String = "relu2"
    ) -> String {
        """
        {
          "model_type": "dory2", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
          "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
          "rms_norm_eps": 1e-5, "hidden_act": "\(activation)", "tie_word_embeddings": false,
          "linear_num_value_heads": 4, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
          "linear_key_head_dim": 32, "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
          "n_input_layers": 3, "n_recurrent_layers": 3, "n_output_layers": \(outputLayers),
          "n_recurrent_loops": \(loops), "loop_conditioning_hidden_size": 16,
          "loop_conditioning_max_loops": 4, "loop_adapter_rank": 8, "loop_input_mixing": true,
          "\(typesKey)": ["linear_attention", "full_attention", "mlp", "linear_attention",
                          "full_attention", "mlp", "linear_attention", "mlp"]
        }
        """
    }

    private func configuration(_ json: String) throws -> Dory2Configuration {
        try JSONDecoder().decode(Dory2Configuration.self, from: Data(json.utf8))
    }

    private func model(loops: Int = 2) throws -> Dory2Model {
        MLXRandom.seed(11)
        let model = Dory2Model(try configuration(Self.json(loops: loops)))
        eval(model)
        model.train(false)
        return model
    }

    private let tokens: [Int32] = [3, 9, 27, 17, 51, 25, 11, 40, 8, 33, 60]

    private func batch(_ tokens: [Int32]) -> MLXArray {
        MLXArray(tokens).reshaped([1, tokens.count])
    }

    private func isClose(_ a: MLXArray, _ b: MLXArray, tolerance: Double = 1e-4) -> Bool {
        a.shape == b.shape && allClose(a, b, rtol: tolerance, atol: tolerance).item(Bool.self)
    }

    // MARK: Configuration

    @Test(arguments: ["layer_types", "block_types"])
    func readsTheLayerListUnderEitherName(key: String) throws {
        let configuration = try configuration(Self.json(typesKey: key))
        #expect(configuration.layerTypes.count == 8)
        #expect(configuration.layerTypes[2] == .mlp)
        #expect(configuration.recurrentRange == 3 ..< 6)
    }

    @Test func refusesAConfigurationItCannotRun() {
        #expect(throws: ModelFactoryError.self) { try configuration(Self.json(loops: 5)) }
        #expect(throws: ModelFactoryError.self) { try configuration(Self.json(loops: 0)) }
        #expect(throws: ModelFactoryError.self) { try configuration(Self.json(outputLayers: 3)) }
        #expect(throws: ModelFactoryError.self) {
            try configuration(Self.json(activation: "gelu"))
        }
        #expect(throws: ModelFactoryError.self) { try configuration(Self.json(typesKey: "other")) }
    }

    @Test func isRegistered() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.json().utf8), modelType: "dory2")
        #expect(model is Dory2Model)
    }

    // MARK: Gated delta product

    /// NVIDIA's per-token rule in plain operations: decay once, take every delta step, read the state.
    @Test func theGatedDeltaProductMatchesThePerTokenRule() throws {
        let args = try configuration(Self.json())
        MLXRandom.seed(5)
        let layer = Dory2GatedDeltaProduct(args)
        layer.update(
            parameters: ModuleParameters.unflattened(["A_log": MLXRandom.normal([4]) * 0.3]))
        layer.train(false)
        eval(layer)
        let (S, M, HV, HK, DV, DK) = (6, 3, 4, 2, 8, 32)
        let x = MLXRandom.normal([1, S, 32])

        let mixed = concatenated([layer.vProj(x), layer.kProj(x), layer.qProj(x)], axis: -1)
        let conv = silu(
            layer.conv1d(concatenated([MLXArray.zeros([1, 3, mixed.dim(2)]), mixed], axis: 1)))
        func normalized(_ x: MLXArray) -> MLXArray {
            x / sqrt((x * x).sum(axis: -1, keepDims: true) + 1e-6)
        }
        let decay = exp(-exp(layer.aLog) * log(1 + exp(layer.aProj(x) + layer.dtBias)))
        let beta = sigmoid(layer.bProj(x))
        var state = MLXArray.zeros([HV, DV, DK])
        var rows: [MLXArray] = []
        for t in 0 ..< S {
            let row = conv[0, t]
            state = state * decay[0, t].reshaped(HV, 1, 1)
            for s in 0 ..< M {
                let v = row[(s * HV * DV) ..< ((s + 1) * HV * DV)].reshaped(HV, DV)
                let keyStart = M * HV * DV + s * HK * DK
                let k = repeated(
                    normalized(row[keyStart ..< (keyStart + HK * DK)].reshaped(HK, DK)),
                    count: HV / HK, axis: 0)
                let read = (state * k[0..., .newAxis, 0...]).sum(axis: -1)
                let delta = (v - read) * beta[0, t, (s * HV) ..< ((s + 1) * HV)][0..., .newAxis]
                state = state + delta[0..., 0..., .newAxis] * k[0..., .newAxis, 0...]
            }
            let q = repeated(
                normalized(row[(M * HV * DV + M * HK * DK)...].reshaped(HK, DK)),
                count: HV / HK, axis: 0)
            let out = (state * q[0..., .newAxis, 0...]).sum(axis: -1) / sqrt(Float(DK))
            let gated = (out.flattened() * silu(layer.zProj(x)[0, t])).reshaped(HK, -1)
            let rms = sqrt((gated * gated).mean(axis: -1, keepDims: true) + args.rmsNormEps)
            rows.append((gated / rms).flattened() * layer.norm.weight)
        }
        let expected = layer.outProj(stacked(rows))[.newAxis]

        let cache = MambaCache()
        #expect(isClose(layer(x, mask: nil, cache: cache), expected))
        #expect(isClose(try #require(cache[1]), state[.newAxis]))
    }

    @Test func theKernelAndPlainOperationsAgree() {
        MLXRandom.seed(3)
        let q = MLXRandom.normal([1, 9, 2, 32]) * 0.1
        let k = MLXRandom.normal([1, 9, 2, 32]) * 0.1
        let v = MLXRandom.normal([1, 9, 4, 8])
        let g = MLXRandom.uniform(0 ..< 1, [1, 9, 4])
        let beta = MLXRandom.uniform(0 ..< 1, [1, 9, 4])
        let kernel = gatedDeltaUpdate(q: q, k: k, v: v, g: g, beta: beta)
        let plain = gatedDeltaUpdate(q: q, k: k, v: v, g: g, beta: beta, useKernel: false)
        #expect(isClose(kernel.0, plain.0))
        #expect(isClose(kernel.1, plain.1))
    }

    // MARK: Cache

    @Test(arguments: [1, 2, 4])
    func theCacheHasOneEntryPerLayerAndLoop(loops: Int) throws {
        let cache = try model(loops: loops).newCache(parameters: nil)
        // Outside the block: two gated delta layers and one attention. Inside: one of each per loop.
        #expect(cache.count == 3 + 2 * loops)
        #expect(cache.filter { $0 is MambaCache }.count == 2 + loops)
    }

    @Test(arguments: [1, 2, 4], [1, 4, 7])
    func readingInPiecesMatchesReadingAtOnce(loops: Int, piece: Int) throws {
        let model = try model(loops: loops)
        let whole = model(batch(tokens), cache: nil)
        let cache = try model.newCache(parameters: nil)
        var pieces: [MLXArray] = []
        for start in stride(from: 0, to: tokens.count, by: piece) {
            let end = min(start + piece, tokens.count)
            pieces.append(model(batch(Array(tokens[start ..< end])), cache: cache))
        }
        // M5's matmul rounds a one-token pass differently from a longer one.
        let tolerance = MatmulPrecision.tolerance(float32: 1e-4, reduced: 2e-2)
        #expect(isClose(concatenated(pieces, axis: 1), whole, tolerance: tolerance))
    }

    @Test func aLaterTokenDoesNotChangeEarlierLogits() throws {
        let model = try model()
        var changed = tokens
        changed[changed.count - 1] = 1
        let last = tokens.count - 1
        let (a, b) = (model(batch(tokens), cache: nil), model(batch(changed), cache: nil))
        #expect(isClose(a[0..., ..<last], b[0..., ..<last]))
        #expect(!isClose(a[0..., last...], b[0..., last...]))
    }

    // MARK: Loops

    @Test func theLoopCountChangesTheAnswer() throws {
        let one = try model(loops: 1)
        let two = try model(loops: 2)
        two.update(parameters: one.parameters())
        #expect(!isClose(one(batch(tokens), cache: nil), two(batch(tokens), cache: nil)))
    }

    @Test func preparedConditioningChangesNothing() throws {
        let model = try model()
        let before = model(batch(tokens), cache: nil)
        eval(before)
        try model.prepare()
        #expect(isClose(model(batch(tokens), cache: nil), before, tolerance: 1e-6))
        // The prepared vectors aren't weights.
        #expect(!model.parameters().flattened().contains { $0.0.lowercased().contains("prepared") })
    }

    // MARK: Weights

    @Test func weightNamesMatchTheCheckpoint() throws {
        let names = Set(try model().parameters().flattened().map(\.0))
        for name in [
            "lm_head.weight", "model.embed_tokens.weight", "model.norm_f.weight",
            "model.layers.0.mixer.A_log", "model.layers.0.mixer.dt_bias",
            "model.layers.0.mixer.conv1d.weight", "model.layers.0.mixer.norm.weight",
            "model.layers.1.mixer.o_proj.weight", "model.layers.2.mixer.up_proj.weight",
            "model.layers.3.loop_conditioning.adapter_gate.bias",
            "model.layers.7.loop_conditioning.up_proj.weight",
            "model.loop_conditioner.mlp.0.bias", "model.loop_conditioner.mlp.2.weight",
            "model.loop_seam.input_mix.weight", "model.loop_seam.entry_norm.weight",
            "model.state_update.proj.bias", "model.state_update.base_alpha_raw",
        ] {
            #expect(names.contains(name), "\(name)")
        }
        #expect(!names.contains { $0.hasPrefix("model.layers.2.loop_conditioning") })
    }

    @Test func aPyTorchConvolutionIsTurnedAround() throws {
        let model = try model()
        let name = "model.layers.0.mixer.conv1d.weight"
        let torch = MLXArray.zeros([352, 1, 4])
        #expect(model.sanitize(weights: [name: torch])[name]?.shape == [352, 4, 1])
        let mlx = MLXArray.zeros([352, 4, 1])
        #expect(model.sanitize(weights: [name: mlx])[name]?.shape == [352, 4, 1])
    }

    /// mlx-vlm's conversions put every name under `language_model.`.
    @Test func weightsUnderLanguageModelLoad() throws {
        let source = try model()
        quantize(model: source, groupSize: 32, bits: 8) { path, _ in
            // As in nativ-community's 8-bit: these layers stay unquantized.
            !["loop_", "state_update", "a_proj", "b_proj", "z_proj"].contains { path.contains($0) }
        }
        let expected = source(batch(tokens), cache: nil)
        let prefixed = Dictionary(
            uniqueKeysWithValues: source.parameters().flattened().map {
                ("language_model.\($0.0)", $0.1)
            })
        #expect(prefixed.keys.contains("language_model.model.layers.2.mixer.up_proj.scales"))

        MLXRandom.seed(12)
        let loaded = Dory2Model(try configuration(Self.json()))
        let weights = loaded.sanitize(weights: prefixed)
        quantize(model: loaded, groupSize: 32, bits: 8) { path, _ in
            weights["\(path).scales"] != nil
        }
        try loaded.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        loaded.train(false)
        #expect(isClose(loaded(batch(tokens), cache: nil), expected))
    }
}
