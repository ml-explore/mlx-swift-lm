import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

struct NemoChonkTests {
    static let configJSON = NemoChonkReferenceValues.configuration
    static var tokens: MLXArray { MLXArray([3, 17, 5, 9, 22, 41, 8, 30, 12, 7]).reshaped(1, 10) }

    static func makeModel() throws -> NemoChonkModel {
        let config = try JSONDecoder().decode(
            NemoChonkConfiguration.self, from: Data(configJSON.utf8))
        try config.validateModelConfiguration()
        let model = withRandomState(MLXRandom.RandomState(seed: 0)) { NemoChonkModel(config) }
        eval(model)
        return model
    }

    @Test(arguments: [2, 64])
    func textPrepareRejectsPaddingAndMedia(step: Int) throws {
        let model: any LanguageModel = try Self.makeModel()
        let tokens = MLXArray([1, 2, 3])
        let inputs = [
            LMInput(tokens: tokens, mask: MLXArray([0, 1, 1])),
            LMInput(text: .init(tokens: tokens), image: .init(pixels: .zeros([1]))),
        ]
        for input in inputs {
            let cache = try model.newCache(parameters: nil)
            #expect(throws: (any Error).self) {
                try model.prepare(input, cache: cache, state: nil, prefill: .init(stepSize: step))
            }
            #expect(cache.allSatisfy { $0.state.isEmpty })
        }
    }

    @Test func textProcessorRejectsMediaBeforeTokenization() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(Self.configJSON.utf8).write(to: directory.appendingPathComponent("config.json"))
        let model = try Self.makeModel()
        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
            url: directory.appendingPathComponent("model.safetensors"))
        let context = try await LLMModelFactory.shared.load(
            from: directory, using: NemoChonkFixtureTokenizerLoader())
        let input = UserInput(
            prompt: "Describe the audio", audios: [.url(directory.appendingPathComponent("a.wav"))])
        await #expect(throws: (any Error).self) {
            try await context.processor.prepare(input: input)
        }
    }

    private struct NemoChonkFixtureTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any Tokenizer {
            VocabTokenizer(vocabulary: [])
        }
    }

    @Test func warmPrefillRequiresAttentionToHoldTheRecurrentPrefix() throws {
        let json = Self.configJSON
            .replacingOccurrences(of: "\"num_hidden_layers\": 6", with: "\"num_hidden_layers\": 4")
            .replacingOccurrences(of: "M-*EME", with: "M*E*")
        let config = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 3)) { NemoChonkModel(config) }
        let warm = try model.newCache(parameters: nil)
        eval(model(MLXArray([1, 2, 3]).reshaped(1, -1), cache: warm))
        let next = LMInput.Text(tokens: MLXArray([4, 5]).reshaped(1, -1))
        #expect(model.promptValidationError(next, cache: warm) == nil)

        let fresh = try model.newCache(parameters: nil)
        // The attention layers are 1 and 2.
        var oneLayerReset = warm
        oneLayerReset[2] = fresh[2]
        var attentionReset = oneLayerReset
        attentionReset[1] = fresh[1]
        #expect(model.promptValidationError(next, cache: oneLayerReset) != nil)
        #expect(model.promptValidationError(next, cache: attentionReset) != nil)
    }

    @Test func quantizedInputEmbeddingCanBeFileBacked() throws {
        let model = try Self.makeModel()
        quantize(model: model, groupSize: 64, bits: 8) { path, _ in
            path == "model.embed_tokens"
        }
        let tokens = Self.tokens[0..., ..<3]
        let expected = model(tokens, cache: nil)
        eval(expected)
        let count = try prepareEmbeddingStorage(
            in: model, directory: FileManager.default.temporaryDirectory)
        #expect(count == 1)
        #expect(model.inputOnlyEmbeddings.first is FileBackedQuantizedEmbedding)
        #expect(arrayEqual(expected, model(tokens, cache: nil)).item(Bool.self))
    }

    @Test("Six compatible GDP projections share storage and track parameter replacement")
    func fusedInputProjection() throws {
        let args = try JSONDecoder().decode(
            NemoChonkConfiguration.self, from: Data(Self.configJSON.utf8))
        let wide = NemoGDP(args)
        quantize(model: wide, groupSize: 64, bits: 2)
        #expect(try !wide.prepareProjection())
        let layer = withRandomState(MLXRandom.RandomState(seed: 12)) { NemoGDP(args) }
        layer.train(false)
        #expect(try !layer.prepareProjection())
        quantize(model: layer) { path, _ -> (Int, Int, QuantizationMode)? in
            path.hasSuffix("_proj") || path == "o_gate" ? (64, 4, .affine) : nil
        }
        let input = MLXArray.ones([1, 1, args.hiddenSize])
        let original = layer(input, cache: nil)
        let prompt = MLXArray.ones([1, 4, args.hiddenSize])
        let prefill = layer(prompt, cache: nil)
        eval(original, prefill)
        try #require(try layer.prepareProjection())
        #expect(arrayEqual(original, layer(input, cache: nil)).item(Bool.self))
        #expect(arrayEqual(prefill, layer(prompt, cache: nil)).item(Bool.self))
        let scales = try #require((layer.vProj as? QuantizedLinear)?.scales)
        try layer.update(
            parameters: ModuleParameters.unflattened(["v_proj.scales": scales * 0.5]),
            verify: .noUnusedKeys)
        let updated = layer(input, cache: nil)
        #expect(!arrayEqual(original, updated).item(Bool.self))
        try #require(try layer.prepareProjection())
        #expect(arrayEqual(updated, layer(input, cache: nil)).item(Bool.self))
        try layer.update(
            modules: ModuleChildren(values: [
                "o_gate": .value(
                    Linear(args.hiddenSize, args.gdp.nVHeads * args.gdp.vHeadDim, bias: false))
            ]),
            verify: .noUnusedKeys)
        #expect(try !layer.prepareProjection())
    }

    @Test("DeltaProduct decode matches the reference across successive cache updates")
    func fusedDecode() throws {
        let json = Self.configJSON
            .replacingOccurrences(of: "\"qk_head_dim\": 32", with: "\"qk_head_dim\": 128")
            .replacingOccurrences(of: "\"v_head_dim\": 32", with: "\"v_head_dim\": 64")
        let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        for dtype in [DType.float32, .bfloat16] {
            let layer = withRandomState(MLXRandom.RandomState(seed: 17)) { NemoGDP(args) }
            layer.apply { $0.asType(dtype) }
            let reference = MambaCache()
            let decode = MambaCache()
            var usedKernel = false
            for step in 1 ... 6 {
                let x = MLXRandom.normal([1, 1, args.hiddenSize], key: MLXRandom.key(UInt64(step)))
                    .asType(dtype)
                layer.train(true)
                let expected = layer(x, cache: reference)
                layer.train(false)
                let actual = layer(x, cache: decode)
                let history = try #require(decode[0])
                let previous = try #require(reference[0])
                #expect(arrayEqual(history, previous).item(Bool.self))
                let state = try #require(decode[1])
                let expectedState = try #require(reference[1])
                // The general path repeats itself exactly, so any difference comes from the kernel.
                usedKernel = usedKernel || !arrayEqual(state, expectedState).item(Bool.self)
                let tolerance: Float = dtype == .float32 ? 1e-4 : 0.025
                for (a, b) in [(actual, expected), (state, expectedState)] {
                    let diff = a.asType(.float32) - b.asType(.float32)
                    let rel = sqrt((diff * diff).sum() / (b * b).asType(.float32).sum())
                    #expect(rel.item(Float.self) < tolerance, "\(dtype), step \(step)")
                }
            }
            #expect(
                usedKernel || Device.defaultDevice().deviceType != .gpu,
                "\(dtype) took the general path")
        }
    }

    @Test(
        "Fused residual operations preserve BF16 rounding",
        .enabled(if: nemoHasTensorOps && Device.defaultDevice().deviceType == .gpu))
    func residualRounding() {
        let norm = RMSNorm(dimensions: 3072, eps: 1e-5)
        let weight = MLXRandom.normal([3072], key: MLXRandom.key(7)).asType(.bfloat16)
        norm.update(parameters: .unflattened(["weight": weight]))
        let connection = NemoConnection(3)
        let mix = MLXArray([0.2931, -0.1849, 0.4524] as [Float])
        connection.update(
            parameters: .unflattened([
                "retain_weight": MLXArray([0.9132, 0.4679, -0.32399] as [Float]),
                "write_weight": mix,
            ]))
        let update = MLXRandom.normal([1, 3, 3072], key: MLXRandom.key(8)).asType(.bfloat16)
        for streams in [1, 3] {
            let x = MLXRandom.normal([1, 3, streams, 3072], key: MLXRandom.key(20))
                .asType(.bfloat16)
            norm.train(true)
            connection.train(true)
            let expectedRead = readNorm(x, mix, norm)
            let expectedWrite = connection.write(x, update)
            norm.train(false)
            connection.train(false)
            #expect(arrayEqual(readNorm(x, mix, norm), expectedRead).item(Bool.self))
            #expect(arrayEqual(connection.write(x, update), expectedWrite).item(Bool.self))
        }
    }

    @Test("The checkpoint selects the vocabulary projection precision before rounding")
    func vocabularyPrecision() throws {
        let json = #"{"unemb_logits_in_fp32":true,"# + Self.configJSON.dropFirst()
        for source in [Self.configJSON, json] {
            let args = try JSONDecoder().decode(
                NemoChonkConfiguration.self, from: Data(source.utf8))
            let model = NemoChonkModel(args)
            model.apply { $0.asType(.bfloat16) }
            let hidden = MLXRandom.normal([1, 1, args.hiddenSize], key: MLXRandom.key(22))
                .asType(.bfloat16)
            let dtype: DType = source == json ? .float32 : .bfloat16
            let logits = model.logits(hidden)
            #expect(logits.dtype == dtype)
            #expect(arrayEqual(logits, model.lmHead(hidden.asType(dtype))).item(Bool.self))
        }
    }

    @Test("Small dense projections use the decode reduction for both verification rows")
    func pairedDenseProjections() {
        let layer = withRandomState(MLXRandom.RandomState(seed: 19)) {
            Linear(3072, 72, bias: false)
        }
        let x = MLXRandom.normal([1, 2, 3072], key: MLXRandom.key(15))
        for dtype in [DType.float32, .bfloat16] {
            layer.apply { $0.asType(dtype) }
            let input = x.asType(dtype)
            let expected = concatenated(
                [layer(input[0..., ..<1]), layer(input[0..., 1...])], axis: 1)
            #expect(arrayEqual(projectRows(layer, input), expected).item(Bool.self))
        }
    }

    @Test(
        "Paired affine projections match two independent decode rows",
        .enabled(if: Device.defaultDevice().deviceType == .gpu))
    func pairedProjections() {
        for bits in [4, 8] {
            for width in [256, 1536, 8192, 65536] {
                let linear = withRandomState(MLXRandom.RandomState(seed: 31)) {
                    Linear(1024, width, bias: false)
                }
                linear.apply { $0.asType(.bfloat16) }
                let layer = QuantizedLinear(linear, groupSize: 64, bits: bits, mode: .affine)
                layer.train(false)
                let x = MLXRandom.normal([1, 2, 1024], key: MLXRandom.key(8)).asType(.bfloat16)
                for input in [x, x.asType(.float32)] {
                    let expected = concatenated(
                        [layer(input[0..., ..<1]), layer(input[0..., 1...])], axis: 1)
                    #expect(arrayEqual(projectRows(layer, input), expected).item(Bool.self))
                    let first = projectRows(layer, input[0..., ..<1])
                    #expect(arrayEqual(first, expected[0..., ..<1]).item(Bool.self))
                }
            }
        }
    }

    @Test(
        "With FP32 time biases, a verified pair has the same state as two decode steps",
        .enabled(if: Device.defaultDevice().deviceType == .gpu), arguments: [4, 8])
    func mixedPrecisionVerification(bits: Int) throws {
        let json = Self.configJSON
            .replacingOccurrences(of: "\"qk_head_dim\": 32", with: "\"qk_head_dim\": 128")
            .replacingOccurrences(of: "\"v_head_dim\": 32", with: "\"v_head_dim\": 64")
        let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let layer = withRandomState(MLXRandom.RandomState(seed: 37)) { NemoGDP(args) }
        layer.apply { $0.asType(.bfloat16) }
        try layer.update(
            parameters: ModuleParameters.unflattened(["dt_bias": MLXArray([Float(0.3), -0.1])]),
            verify: .noUnusedKeys)
        quantize(model: layer) { path, _ -> (Int, Int, QuantizationMode)? in
            ["q_proj", "k_proj", "v_proj", "o_gate", "o_proj"].contains(path)
                ? (64, bits, .affine) : nil
        }
        layer.train(false)
        try #require(try layer.prepareProjection())
        let plain = MambaCache()
        let verified = MambaCache()
        for seed in 1 ... 3 {
            let x = MLXRandom.normal([1, 2, args.hiddenSize], key: MLXRandom.key(UInt64(seed)))
                .asType(.bfloat16)
            let pair = layer(x, cache: verified, checkpoint: true)
            let first = layer(x[0..., 0 ..< 1], cache: plain)
            let accepted = plain.state
            let second = layer(x[0..., 1...], cache: plain)
            #expect(arrayEqual(pair, concatenated([first, second], axis: 1)).item(Bool.self))
            for (a, b) in zip(plain.state, verified.state) {
                #expect(arrayEqual(a, b).item(Bool.self))
            }
            try #require(verified.restoreSpeculativeCheckpoint())
            for (a, b) in zip(accepted, verified.state) {
                #expect(arrayEqual(a, b).item(Bool.self))
            }
            _ = layer(x[0..., 1...], cache: verified)
        }
    }

    @Test(
        "Indexed decode matches attention over the selected cache rows",
        .enabled(if: nemoHasTensorOps && Device.defaultDevice().deviceType == .gpu))
    func indexedDecode() throws {
        func tensor(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        }
        let q = tensor([1, 16, 2, 256], 11)
        let k = tensor([1, 1, 4096, 256], 12)
        let v = tensor(k.shape, 13)
        for i in 0 ..< 2 {
            let query = q[0..., 0..., i ..< i + 1]
            let indices = MLXArray(Array(stride(from: 4095 - i, through: 0, by: -2)))
                .asType(.uint32).reshaped(1, 1, 1, 2048)
            let actual = try #require(
                nemoIndexedDecode(
                    query: query, keys: k, values: v, indices: indices, scale: 0.0625))
            let rows = broadcast(indices.swappedAxes(2, 3), to: [1, 1, 2048, 256])
            let reference = MLXFast.scaledDotProductAttention(
                queries: query, keys: takeAlong(k, rows, axis: 2),
                values: takeAlong(v, rows, axis: 2), scale: 0.0625, mask: .none)
            #expect(abs(actual - reference).max().item(Float.self) < 0.002)
        }
    }

    @Test(
        "Tensor Ops index scores preserve the visible prefix across partial tiles",
        .enabled(if: nemoHasTensorOps && Device.defaultDevice().deviceType == .gpu))
    func tensorIndexScores() throws {
        let rows = 21
        let columns = 255
        let mask = createCausalMask(n: rows, offset: columns - rows)
        let weights = MLXRandom.normal([1, rows, 4], key: MLXRandom.key(173)) * 0.04
        for dtype in [DType.bfloat16, .float16] {
            let q = MLXRandom.normal([1, rows, 4, 128], key: MLXRandom.key(171)).asType(dtype)
            let k = MLXRandom.normal([1, 1, columns, 128], key: MLXRandom.key(172)).asType(dtype)
            let scores = try #require(nemoCausalIndexScores(q, k, weights))
            let dots = matmul(q.asType(.float32), k[0..., 0].asType(.float32).swappedAxes(-1, -2))
            let expected = (maximum(dots, 0) * weights[.ellipsis, .newAxis])
                .sum(axis: 2).expandedDimensions(axis: 1)
            let error = which(mask, abs(scores - expected), MLXArray(0))
            #expect(error.max().item(Float.self) < 1e-4)
            #expect(((scores .== -Float.infinity) .== logicalNot(mask)).all().item(Bool.self))
            #expect(nemoCausalIndexScores(q[0..., ..<1], k, weights[0..., ..<1]) == nil)
        }
    }

    @Test("A 512-token prefill keeps every index tile on the same path through 64K")
    func longContextIndexTiles() {
        // Greedy tiling at 49,152 keys left two queries after three 170-row tiles.
        for width in stride(from: 32_768, through: 65_536, by: 512) {
            let size = nemoIndexTileSize(rows: 512, batch: 1, width: width)
            let tail = 511 % size + 1
            #expect(tail >= 8)
            #expect(size * width <= 8 * 1024 * 1024)
        }
    }

    @Test(
        "Sliced index queries mask later cache rows and preserve BF16 ties",
        .enabled(if: nemoHasTensorOps && Device.defaultDevice().deviceType == .gpu))
    func indexTileOffset() throws {
        let q = MLXArray.ones([1, 17, 4, 128], dtype: .bfloat16)
        let k = MLXArray.ones([1, 1, 257, 128], dtype: .bfloat16)
        let weights = MLXArray.ones([1, 17, 4]) * 0.03125
        let scores = try #require(
            nemoCausalIndexScores(q, k, weights, offset: 193, roundScores: true))
        let rows = MLXArray(193 ..< 210).reshaped(17, 1)
        let visible = MLXArray(0 ..< 257) .<= rows
        #expect(scores.dtype == .bfloat16)
        #expect(((scores .== 16) .== visible).all().item(Bool.self))
        #expect(((scores .== -Float.infinity) .== logicalNot(visible)).all().item(Bool.self))
    }

    @Test(
        "Tensor Ops prefill preserves causal selection across a cached prefix",
        .enabled(if: nemoHasTensorOps && Device.defaultDevice().deviceType == .gpu))
    func tensorPrefill() throws {
        let json = Self.configJSON
            .replacingOccurrences(of: "\"num_hidden_layers\": 6", with: "\"num_hidden_layers\": 1")
            .replacingOccurrences(of: "M-*EME", with: "*")
            .replacingOccurrences(
                of: "\"num_attention_heads\": 4", with: "\"num_attention_heads\": 16"
            )
            .replacingOccurrences(of: "\"head_dim\": 32,", with: "\"head_dim\": 256,")
            .replacingOccurrences(of: "\"topk\": 4", with: "\"topk\": 64")
            .replacingOccurrences(of: "\"n_heads\": 2", with: "\"n_heads\": 4")
            .replacingOccurrences(
                of: "\"head_dim\": 256, \"norm_eps", with: "\"head_dim\": 128, \"norm_eps")
        let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 29)) { NemoChonkModel(args) }
        model.apply { $0.asType(.bfloat16) }
        func run(training: Bool) throws -> MLXArray {
            model.train(training)
            let cache = try model.newCache(parameters: nil)
            eval(model(MLXArray(0 ..< 63).reshaped(1, -1), cache: cache))
            let logits = model(MLXArray(63 ..< 145).reshaped(1, -1), cache: cache)
            eval(logits)
            return logits.asType(.float32)
        }
        let reference = try run(training: true)
        let diff = try run(training: false) - reference
        let relative = sqrt((diff * diff).sum() / (reference * reference).sum())
        #expect(relative.item(Float.self) < 0.02)
    }

    @Test("NemoChonk logits match mlx-lm before and after sparse selection")
    func referenceLogits() throws {
        let model = try Self.makeModel()
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        for dtype in [DType.float32, .bfloat16] {
            var weights = [String: MLXArray]()
            for (i, (name, param)) in parameters.enumerated() {
                let key = MLXRandom.key(UInt64(i))
                var w = MLXRandom.uniform(-0.125 ..< 0.125, param.shape, key: key)
                if param.ndim == 1 && (name.hasSuffix("weight") || name.hasSuffix("o_norm")) {
                    w = w + 1
                }
                weights[name] = w.asType(dtype)
            }
            try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
            let expected =
                dtype == .float32
                ? NemoChonkReferenceValues.float32 : NemoChonkReferenceValues.bfloat16
            let tolerance: Float = dtype == .float32 ? MatmulPrecision.splitTolerance : 0.04
            for (i, tokens) in NemoChonkReferenceValues.prompts.enumerated() {
                let logits = model(MLXArray(tokens).reshaped(1, -1), cache: nil)
                let actual = logits[0, -1, ..<expected[i].count].asType(.float32)
                let error = abs(actual - MLXArray(expected[i])).max().item(Float.self)
                #expect(error < tolerance, "\(dtype), prompt \(i)")
            }
        }
    }

    // Generate MLX_NEMOCHONK_REFERENCE with tools/nemochonk-reference.py
    // --checkpoint "$MLX_NEMOCHONK_MODEL" --output "$MLX_NEMOCHONK_REFERENCE".
    // Build with MTL_FAST_MATH=NO to match the Python reference kernels.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLX_NEMOCHONK_MODEL"] != nil))
    func localCheckpointMatchesPython() throws {
        let env = ProcessInfo.processInfo.environment
        let path = try #require(env["MLX_NEMOCHONK_MODEL"])
        let reference = try #require(env["MLX_NEMOCHONK_REFERENCE"])
        let directory = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: data)
        try args.validateModelConfiguration()
        let model = NemoChonkModel(args)
        try loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: base.perLayerQuantization)
        let arrays = try loadArrays(url: URL(fileURLWithPath: reference))
        let tokens = try #require(arrays["tokens"])
        let expected = try #require(arrays["logits"])
        let decodeTokens = try #require(arrays["decode_tokens"], "Regenerate the Python reference.")
        let decodeLogits = try #require(arrays["decode_logits"], "Regenerate the Python reference.")
        func compare(_ actual: MLXArray, _ expected: MLXArray, step: Int, training: Bool) throws {
            try #require(actual.shape == expected.shape)
            let diff = actual.asType(.float32) - expected
            let error = sqrt((diff * diff).sum() / (expected * expected).sum()).item(Float.self)
            #expect(error < 0.02, "step \(step), training \(training), relative error \(error)")
        }

        for training in [true, false] {
            model.train(training)
            if !training { try model.prepare() }
            let cache = try model.newCache(parameters: nil)
            var prefix: LMOutput?
            for start in stride(from: 0, to: tokens.dim(1), by: 512) {
                let input = LMInput.Text(
                    tokens: tokens[0..., start ..< min(start + 512, tokens.dim(1))])
                prefix = model.nextTokenLogits(input, cache: cache, state: nil)
                eval(cache)
            }
            let logits = try #require(prefix?.logits)
            try compare(logits[0..., -1, 0...], expected, step: 0, training: training)
            for i in 0 ..< decodeTokens.dim(1) {
                let input = LMInput.Text(tokens: decodeTokens[0..., i ..< i + 1])
                let next = model.nextTokenLogits(input, cache: cache, state: nil)
                try compare(
                    next.logits[0..., -1, 0...], decodeLogits[i ..< i + 1],
                    step: i + 1, training: training)
            }
        }
    }

    @Test("Index cache rejects keys with a different width than the saved configuration")
    func invalidIndexWidth() throws {
        let model = try Self.makeModel()
        let cache = try model.newCache(parameters: nil)
        let list = try #require(cache[1] as? CacheList)
        let index = list[1]
        var old = try type(of: index).restore(
            state: [MLXArray.zeros([1, 1, 2, 32])], metaState: [""])
        #expect(old.metaState == index.metaState)
        old.metaState = ["16"]
        #expect(old.metaState == index.metaState)
        #expect(throws: (any Error).self) {
            try type(of: index).restore(
                state: [MLXArray.zeros([1, 1, 2, 16])], metaState: index.metaState)
        }
    }

    @Test("NemoChonk prefill and decode agree across the sparse attention threshold")
    func chunkedMatchesFull() throws {
        let model = try Self.makeModel()
        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 3)
        let full = model(Self.tokens, cache: nil)
        let chunks = [0 ..< 3, 3 ..< 8, 8 ..< 9, 9 ..< 10].map {
            model(Self.tokens[0..., $0], cache: cache)
        }
        let joined = concatenated(chunks, axis: 1)
        eval(full, joined)
        #expect(abs(full - joined).max().item(Float.self) < MatmulPrecision.splitTolerance)
    }

    @Test("A sparse prefill tile boundary preserves the causal prefix")
    func tiledPrefill() throws {
        let model = try Self.makeModel()
        let tokens = MLXArray(0 ..< 521).reshaped(1, -1) % 256
        let full = model(tokens, cache: nil)
        let cache = try model.newCache(parameters: nil)
        let prefix = model(tokens[0..., ..<257], cache: cache)
        let rest = model(tokens[0..., 257...], cache: cache)
        let diff = full - concatenated([prefix, rest], axis: 1)
        #expect(abs(diff).max().item(Float.self) < MatmulPrecision.splitTolerance)
    }

    @Test("Next-token projection preserves logits and the full cache prefix")
    func nextTokenProjection() throws {
        let model = try Self.makeModel()
        quantize(model: model) { path, _ -> (Int, Int, QuantizationMode)? in
            path == "lm_head" ? (64, 8, .affine) : nil
        }
        let tokens = MLXArray(0 ..< 192).reshaped(1, -1)
        let full = model(tokens, cache: nil)
        let cache = try model.newCache(parameters: nil)
        let next = model.nextTokenLogits(.init(tokens: tokens), cache: cache, state: nil).logits
        #expect(next.dim(1) < tokens.dim(1))
        #expect(arrayEqual(next[0, -1], full[0, -1]).item(Bool.self))
        let list = try #require(cache[1] as? CacheList)
        #expect(list[0].offset == tokens.dim(1))
        #expect(list[1].offset == tokens.dim(1))
    }

    @Test("Single-token routing keeps biased selection separate from sigmoid weights")
    func decodeRouting() throws {
        for space in ["score", "logit"] {
            let json = Self.configJSON.replacingOccurrences(of: "score", with: space)
            let args = try JSONDecoder().decode(NemoChonkConfiguration.self, from: Data(json.utf8))
            let model = withRandomState(MLXRandom.RandomState(seed: 0)) { NemoChonkModel(args) }
            let bias = MLXArray([Float(1), 0, -1, 0, 0.5, 0, -0.5, 0])
            try model.update(
                parameters: ModuleParameters.unflattened([
                    "model.layers.1.mlp.router_biases": bias,
                    "model.layers.2.mlp.router_biases": bias,
                ]), verify: .noUnusedKeys)
            let token = Self.tokens[0..., ..<1]
            model.train(true)
            let expected = model(token, cache: nil)
            eval(expected)
            model.train(false)
            let actual = model(token, cache: nil)
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test("Quantized KV and index keys stay aligned across sparse prefill and decode")
    func quantizedCache() throws {
        let model = try Self.makeModel()
        var cache = try model.newCache(parameters: nil)
        eval(model(Self.tokens[0..., ..<3], cache: cache))
        maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 32)
        let list = try #require(cache[1] as? CacheList)
        try #require(list[0] is QuantizedKVCache)
        #expect(list[1] is any AuxiliaryKVCache)
        let continuation = LMInput(tokens: Self.tokens[0, 3...])
        let restored = cache.map { $0.copy() }
        _ = try model.prepare(
            continuation, cache: restored, state: nil, prefill: .init(stepSize: 2))
        let other = cache.map { $0.copy() }
        let chunk = model(Self.tokens[0..., 3 ..< 9], cache: cache)
        let last = model(Self.tokens[0..., 9...], cache: cache)
        let steps = (3 ..< 10).map { model(Self.tokens[0..., $0 ..< ($0 + 1)], cache: other) }
        let diff = concatenated([chunk, last], axis: 1) - concatenated(steps, axis: 1)
        #expect(abs(diff).max().item(Float.self) < MatmulPrecision.splitTolerance)
        #expect(list[0].offset == 10)
        #expect(list[1].offset == 10)
    }

    @Test(
        "A verification pair over a quantized cache matches two single-token steps",
        arguments: [3, 6])
    func quantizedVerificationPair(prefix: Int) throws {
        let model = try Self.makeModel()
        var cache = try model.newCache(parameters: nil)
        eval(model(Self.tokens[0..., ..<prefix], cache: cache))
        maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 32)
        let list = try #require(cache[1] as? CacheList)
        try #require(list[0] is QuantizedKVCache)
        let other = cache.map { $0.copy() }
        let pair = model(Self.tokens[0..., prefix ..< (prefix + 2)], cache: cache)
        let steps = (prefix ..< (prefix + 2)).map {
            model(Self.tokens[0..., $0 ..< ($0 + 1)], cache: other)
        }
        #expect(arrayEqual(pair, concatenated(steps, axis: 1)).item(Bool.self))
        #expect(list[0].offset == prefix + 2)
        #expect(list[1].offset == prefix + 2)
    }

    @Test("Selected decode over a quantized cache reads only the selected rows", arguments: [4, 8])
    func selectedQuantizedDecode(bits: Int) throws {
        let n = 48
        let scale = Float(0.125)
        let queries = MLXRandom.normal([1, 4, 1, 64], key: MLXRandom.key(1))
        let keys = MLXRandom.normal([1, 1, n, 64], key: MLXRandom.key(2))
        let values = MLXRandom.normal([1, 1, n, 64], key: MLXRandom.key(3))
        let indices = MLXArray([0, 3, 7, 12, 19, 25, 40, 47] as [UInt32]).reshaped(1, 1, 1, 8)
        func quantizedPrefix() throws -> QuantizedKVCache {
            let simple = KVCacheSimple()
            _ = simple.update(
                keys: keys[0..., 0..., ..<(n - 1)], values: values[0..., 0..., ..<(n - 1)])
            return try simple.toQuantized(groupSize: 32, bits: bits)
        }
        let last = (keys[0..., 0..., (n - 1)...], values[0..., 0..., (n - 1)...])

        let reference = nemoSelectedPrefillAttention(
            queries: queries, keys: last.0, values: last.1, indices: indices, offset: n - 1,
            width: n, cache: try quantizedPrefix(), scale: scale)

        let cache = try quantizedPrefix()
        let (cachedKeys, cachedValues) = cache.updateQuantized(keys: last.0, values: last.1)
        func decode(
            _ keys: (MLXArray, MLXArray, MLXArray?), _ values: (MLXArray, MLXArray, MLXArray?)
        )
            -> MLXArray
        {
            nemoSelectedQuantizedDecode(
                queries: queries, keys: keys, values: values, indices: indices, scale: scale,
                groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode)
        }
        let actual = decode(cachedKeys, cachedValues)
        #expect(abs(actual - reference).max().item(Float.self) < MatmulPrecision.splitTolerance)

        // Rows outside the selection must not reach the result, even when they are not finite.
        let selected = putAlong(
            MLXArray.zeros([1, 1, n, 1], dtype: .bool), indices.swappedAxes(2, 3),
            values: MLXArray(true), axis: 2)
        let nan = MLXArray(Float.nan)
        let corrupted = decode(
            (cachedKeys.0, which(selected, cachedKeys.1, nan), cachedKeys.2),
            (cachedValues.0, which(selected, cachedValues.1, nan), cachedValues.2))
        #expect(arrayEqual(corrupted, actual).item(Bool.self))
    }

    @Test("DeltaProduct matches the CPU recurrence for multiple tokens and reflections")
    func deltaProductFallback() {
        func run() -> (MLXArray, MLXArray) {
            let q = MLXArray(0 ..< 96).asType(.float32).reshaped(1, 3, 1, 32) / 256
            let k = MLXArray(0 ..< 192).asType(.float32).reshaped(1, 6, 1, 32) / 1024
            let v = MLXArray(0 ..< 24).asType(.float32).reshaped(1, 6, 1, 4) / 32
            let result = nemoDeltaProduct(
                q: q, k: k, v: v, decay: MLXArray.ones([1, 3, 1]) * 0.75,
                beta: MLXArray.ones([1, 6, 1]) * 0.5, state: MLXArray.ones([1, 1, 4, 32]))
            eval(result.0, result.1)
            return result
        }
        let (expected, state) = Device.withDefaultDevice(.cpu) { run() }
        let (actual, next) = run()
        #expect(abs(actual - expected).max().item(Float.self) < 1e-5)
        #expect(abs(next - state).max().item(Float.self) < 1e-5)
    }

    @Test("NemoChonk registers as a text model and rejects a bounded cache")
    func registeredModel() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.configJSON.utf8), modelType: "nemochonk")
        #expect(model is MLXLLM.NemoChonkModel)
        #expect(throws: KVCacheConfigurationError.self) {
            try model.newCache(parameters: GenerateParameters(maxKVSize: 64))
        }
    }

    @Test("Appending past a buffer boundary preserves the prefix after trimming")
    func indexCacheGrowth() throws {
        let model = try Self.makeModel()
        let cache = try model.newCache(parameters: nil)
        let list = try #require(cache[1] as? CacheList)
        // Fill one allocation step, trim one token, then grow into the next step.
        let step = 256
        let kept = step - 1
        _ = model(MLXArray.zeros([1, step], dtype: .int32), cache: cache)
        let prefix = list[1].state[0][.ellipsis, ..<kept, 0...]
        eval(prefix)
        #expect(list.trim(1) == 1)
        _ = model(Self.tokens, cache: cache)
        #expect(list[1].offset == kept + Self.tokens.dim(1))
        #expect(arrayEqual(list[1].state[0][.ellipsis, ..<kept, 0...], prefix).item(Bool.self))
    }

    @Test("Sparse index keys survive a prompt cache round trip and trim independently")
    func indexCacheRoundTrip() throws {
        let model = try Self.makeModel()
        let cache = try model.newCache(parameters: nil)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("nemo-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        _ = model(Self.tokens[0..., ..<9], cache: cache)
        try savePromptCache(url: url, cache: cache)
        let (restored, _) = try loadPromptCache(url: url)
        let list = try #require(restored[1] as? CacheList)
        #expect(list[1] is any AuxiliaryKVCache)
        #expect(list[1].state.map { $0.shape } == [[1, 1, 9, 32]])
        let copy = list[1].copy()
        #expect(copy.trim(3) == 3)
        #expect(copy.offset == 6)
        #expect(list[1].offset == 9)

        let next = Self.tokens[0..., 9...]
        let expected = model(next, cache: cache)
        let actual = model(next, cache: restored)
        #expect(arrayEqual(actual, expected).item(Bool.self))
        #expect(list[1].offset == 10)
    }

    @Test("NemoChonk rejects unsupported head counts and malformed block patterns")
    func invalidConfiguration() throws {
        let config = Self.configJSON
        for (invalid, field) in [
            (config.replacingOccurrences(of: "M-*EME", with: "M--EME"), "hybrid_layer_pattern"),
            (
                config.replacingOccurrences(of: "\"n_v_heads\": 2", with: "\"n_v_heads\": 1"),
                "n_v_heads"
            ),
            (
                config.replacingOccurrences(
                    of: "\"num_experts_per_tok\": 2", with: "\"num_experts_per_tok\": 9"),
                "num_experts_per_tok"
            ),
        ] {
            let args = try JSONDecoder().decode(
                NemoChonkConfiguration.self, from: Data(invalid.utf8))
            do {
                try args.validateModelConfiguration()
                Issue.record("Accepted invalid \(field)")
            } catch ModelFactoryError.invalidConfiguration(let reason) {
                #expect(reason.contains(field))
            }
        }
    }

    @Test("Expert-only MXFP4 leaves dense NemoChonk blocks unchanged")
    func expertOnlyQuantization() throws {
        let model = try Self.makeModel()
        quantize(model: model) { path, _ -> (Int, Int, QuantizationMode)? in
            path.contains("switch_mlp") ? (32, 4, .mxfp4) : nil
        }
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(weights["model.layers.0.linear_attn.q_proj.weight"] != nil)
        #expect(weights["model.layers.0.linear_attn.q_proj.scales"] == nil)
        #expect(weights["model.layers.1.mlp.switch_mlp.w1.scales"] != nil)
        #expect(abs(model(Self.tokens, cache: nil)).max().item(Float.self).isFinite)
    }

    @Test("NemoChonk routes quantized experts with the checkpoint's names")
    func quantizedExperts() throws {
        for (bits, group, mode) in [
            (2, 32, QuantizationMode.affine), (3, 64, .affine), (4, 32, .mxfp4),
        ] {
            let json = Self.configJSON.replacingOccurrences(
                of: "\"expert_latent_dim\": 32", with: "\"expert_latent_dim\": 64")
            let config = try JSONDecoder().decode(
                NemoChonkConfiguration.self, from: Data(json.utf8))
            let model = withRandomState(MLXRandom.RandomState(seed: 0)) { NemoChonkModel(config) }
            quantize(model: model) { path, _ -> (Int, Int, QuantizationMode)? in
                if path.contains("switch_mlp") { return (group, bits, mode) }
                if path.hasSuffix("q_proj") || path == "lm_head" || path == "model.embed_tokens" {
                    return (64, 8, .affine)
                }
                return nil
            }
            let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            #expect(weights["model.layers.1.mlp.switch_mlp.w1.scales"] != nil)
            #expect(weights["model.layers.2.mlp.switch_mlp.w2.scales"] != nil)
            let output = model(Self.tokens, cache: nil)
            #expect(output.shape == [1, 10, 256])
            #expect(abs(output).max().item(Float.self).isFinite)
            let cache = try model.newCache(parameters: nil)
            eval(model(Self.tokens, cache: cache))
            let next = model(Self.tokens[0..., ..<1], cache: cache)
            #expect(abs(next).max().item(Float.self).isFinite)
        }
    }

    @Test("NemoChonk applies decay once per token and reads after the last reflection")
    func deltaProduct() {
        let q = MLXArray.ones([1, 2, 1, 32])
        let k = MLXArray.eye(32)[..<3]
        let keys = concatenated([k, k], axis: 0).reshaped(1, 6, 1, 32)
        let values = MLXArray([Float(2), 4, 6, 8, 10, 12]).reshaped(1, 6, 1, 1)
        let (y, state) = nemoDeltaProduct(
            q: q, k: keys, v: values, decay: MLXArray.ones([1, 2, 1]) * 0.5,
            beta: MLXArray.ones([1, 6, 1]) * 0.5, state: MLXArray.zeros([1, 1, 1, 32]))
        // Basis keys give s = 0.25 * previous + 0.5 * value. Queries sum the three entries.
        #expect(y.asArray(Float.self) == [6, 16.5])
        #expect(state[0, 0, 0, ..<3].asArray(Float.self) == [4.25, 5.5, 6.75])
    }

    @Test("NemoChonk keeps recurrent state separate across batches and heads")
    func recurrentState() {
        let q = MLXArray.ones([2, 1, 2, 128])
        let k = MLXArray.zeros([2, 3, 2, 128])
        let v = MLXArray.ones([2, 3, 2, 64])
        let decay = MLXArray([Float(1), 0.5, 0.25, 0.125]).reshaped(2, 1, 2)
        let initial = MLXArray.ones([2, 2, 64, 128])
        let (output, state) = nemoDeltaProduct(
            q: q, k: k, v: v, decay: decay, beta: MLXArray.ones([2, 3, 2]), state: initial)
        #expect(abs(state - decay.reshaped(2, 2, 1, 1)).max().item(Float.self) == 0)
        #expect(abs(output - decay[.ellipsis, .newAxis] * 128).max().item(Float.self) == 0)
    }
}
