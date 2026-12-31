// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXScriptedLM
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class FlintTests: XCTestCase {
    private func configJSON(hiddenSize: Int = 64, intermediateSize: Int = 96) -> String {
        """
        {
            "model_type": "flint", "hidden_size": \(hiddenSize), "num_hidden_layers": 2,
            "intermediate_size": \(intermediateSize),
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "mlp_only_layers": [0], "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": 5, "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_theta": 10000, "rope_parameters": {"rope_theta": 20000}
        }
        """
    }

    private func configuration(
        hiddenSize: Int = 64, intermediateSize: Int = 96
    ) throws -> FlintConfiguration {
        try JSONDecoder().decode(
            FlintConfiguration.self,
            from: Data(configJSON(hiddenSize: hiddenSize, intermediateSize: intermediateSize).utf8))
    }

    func testRegistrationAndCacheLayout() async throws {
        let args = try configuration()
        XCTAssertEqual(args.theta, 20_000)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: JSONEncoder().encode(args), modelType: "flint")
        let flint = try XCTUnwrap(model as? FlintModel)
        let cache = try flint.newCache(parameters: nil)
        XCTAssertTrue(cache[0] is DirectAttentionKVCache)
        let bounded = try flint.newCache(parameters: GenerateParameters(maxKVSize: 2048))
        XCTAssertTrue(bounded[0] is RotatingKVCache)
        XCTAssertEqual(bounded[0].maxSize, 2048)
        XCTAssertTrue(cache[1] is RotatingKVCache)
        XCTAssertEqual(cache[1].maxSize, 5)
        XCTAssertEqual(flint.inputOnlyEmbeddings.count, 1)
        let names = Set(flint.parameters().flattened().map { $0.0 })
        XCTAssertTrue(names.contains("model.layers.0.self_attn.softmax_offset"))
        XCTAssertTrue(names.contains("model.layers.0.mlp.down_proj.weight"))
        XCTAssertTrue(names.contains("model.layers.1.mlp.gate.weight"))
        XCTAssertTrue(names.contains("model.layers.1.mlp.shared_expert.up_proj.weight"))
        XCTAssertTrue(names.contains("model.layers.1.mlp.switch_mlp.gate_proj.weight"))
    }

    func testSlidingWindowMatchesSingleTokenSteps() throws {
        MLXRandom.seed(7)
        let model = FlintModel(try configuration())
        let tokens = MLXArray((0 ..< 48).map { Int32($0 * 7 % 64) }).reshaped(1, -1)
        func logits(_ chunks: [Range<Int>], maxSize: Int) -> MLXArray {
            let cache: [KVCache] = [DirectAttentionKVCache(), RotatingKVCache(maxSize: maxSize)]
            return concatenated(chunks.map { model(tokens[0..., $0], cache: cache) }, axis: 1)
        }
        // `maxKVSize` can make the cache smaller than the window of 5.
        for maxSize in [5, 3] {
            // A single token reads the whole ring, so these steps use neither a mask nor a window.
            let expected = logits((0 ..< 48).map { $0 ..< $0 + 1 }, maxSize: maxSize)
            let actual = logits(
                [0 ..< 6, 6 ..< 7, 7 ..< 8, 8 ..< 16, 16 ..< 48], maxSize: maxSize)
            assertClose(
                actual, expected, rtol: 1e-4, atol: 1e-4, reducedAtol: 2e-2, "cache of \(maxSize)")
            if maxSize == 5 {
                assertClose(
                    model(tokens, cache: nil), expected, rtol: 1e-4, atol: 1e-4,
                    reducedAtol: 2e-2, "no cache")
            }
        }
    }

    /// Hides the type of a rotating cache, so the model gets the window as an array mask.
    private final class MaskedCache: BaseKVCache {
        let ring: RotatingKVCache

        init(_ ring: RotatingKVCache) {
            self.ring = ring
            super.init()
        }

        override var maxSize: Int? { ring.maxSize }

        override func innerState() -> [MLXArray] { ring.innerState() }

        override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            defer { offset = ring.offset }
            return ring.update(keys: keys, values: values)
        }

        override func makeMask(
            n: Int, windowSize: Int?, returnArray: Bool
        ) -> MLXFast.ScaledDotProductAttentionMaskMode {
            ring.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
        }
    }

    func testSlidingWindowMatchesArrayMask() throws {
        MLXRandom.seed(23)
        let model = FlintModel(try configuration())
        let caches: [(String, () -> RotatingKVCache)] = [
            ("window", { RotatingKVCache(maxSize: 5) }),
            ("smaller than the window", { RotatingKVCache(maxSize: 3) }),
            ("larger than the window", { RotatingKVCache(maxSize: 40) }),
            ("pinned prefix", { RotatingKVCache(maxSize: 5, keep: 2) }),
            ("rewind reserve", { RotatingKVCache(maxSize: 5, rewindCapacity: 6) }),
        ]
        for (name, makeRing) in caches {
            let actual: [KVCache] = [DirectAttentionKVCache(), makeRing()]
            let masked: [KVCache] = [DirectAttentionKVCache(), MaskedCache(makeRing())]
            var start = 0
            // Around the vector kernel limit of 8 queries and the kernel tiles of 16 and 32.
            for count in [6, 1, 1, 8, 9, 2, 33, 1, 64, 40] {
                let row = (start ..< start + count).map { Int32($0 * 7 % 64) }
                let batch = MLXArray(row + row.reversed()).reshaped(2, count)
                assertClose(
                    model(batch, cache: actual), model(batch, cache: masked),
                    rtol: 1e-5, atol: 1e-5, reducedAtol: 2e-2, "\(name), \(count) at \(start)")
                start += count
            }
        }
    }

    func testTrainingThroughTheSlidingWindow() throws {
        MLXRandom.seed(3)
        let model = FlintModel(try configuration())
        model.train()
        let tokens = MLXArray((0 ..< 40).map { Int32($0 * 7 % 64) }).reshaped(1, -1)
        func gradients(_ cache: [KVCache]?) -> [(String, MLXArray)] {
            let (_, grads) = valueAndGrad(model: model) { model, tokens, _ in
                model(tokens, cache: cache).square().mean()
            }(model, tokens, tokens)
            return grads.flattened()
        }
        let masked = [DirectAttentionKVCache(), MaskedCache(RotatingKVCache(maxSize: 5))]
        let expected = Dictionary(uniqueKeysWithValues: gradients(masked))
        let actual = gradients(nil)
        XCTAssertFalse(actual.isEmpty)
        for (name, gradient) in actual {
            assertClose(
                gradient, try XCTUnwrap(expected[name]), rtol: 1e-4, atol: 1e-6,
                reducedAtol: 2e-2, name)
        }
    }

    private struct FlintTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any Tokenizer {
            ScriptedTokenizer(corpus: ["hello"], specials: ["<think>", "</think>"])
        }
    }

    func testBareAssistantPromptPrimesReasoning() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Data(configJSON().utf8).write(to: folder.appendingPathComponent("config.json"))
        let model = FlintModel(try configuration())
        try save(
            arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
            url: folder.appendingPathComponent("model.safetensors"))
        let context = try await LLMModelFactory.shared.load(
            from: folder, using: FlintTokenizerLoader())
        let config = try XCTUnwrap(context.configuration.reasoningConfig)
        let input = try await context.processor.prepare(input: UserInput(prompt: "hello"))
        let primed = promptPrimesReasoning(
            input: input, modelConfiguration: context.configuration, tokenizer: context.tokenizer)
        XCTAssertTrue(primed)
        XCTAssertEqual(
            config.promptStrategy, .templateFlag(key: "enable_thinking", defaultOn: true))
        var emitter = ReasoningEventEmitter(config: config, primedInside: primed)
        XCTAssertEqual(emitter.process("draft</thi"), [.reasoning("draft")])
        XCTAssertEqual(emitter.process("nk>hello"), [.response("hello")])

        let flags = try config.promptStrategy.additionalContext(forThinkingEnabled: false)
        let off = try await context.processor.prepare(
            input: UserInput(prompt: "hello", additionalContext: flags))
        let tokens = off.text.tokens.asArray(Int.self)
        XCTAssertTrue(
            context.tokenizer.decode(tokenIds: tokens).hasSuffix("<|assistant|><think></think>"))
    }

    func testFlintLeavesExplicitPrefixesAndHistoryAlone() throws {
        let tokenizer = ScriptedTokenizer(corpus: [], specials: ["<think>", "</think>"])
        let config = try FlintModel(configuration()).reasoningConfig
        let prompt = try XCTUnwrap(FlintPrompt(tokenizer: tokenizer, reasoning: config))
        for suffix in ["<think>", "<think></think>", "answer"] {
            let original = tokenizer.encode(text: "<|assistant|>" + suffix)
            var tokens = original
            prompt.prime(&tokens, context: nil)
            XCTAssertEqual(tokens, original)
        }
        let history = tokenizer.encode(text: "<|assistant|>")
        var tokens = history
        prompt.prime(&tokens, context: ["add_generation_prompt": false])
        XCTAssertEqual(tokens, history)
    }

    func testStreamingToolCalls() throws {
        let model = FlintModel(try configuration())
        let processor = ToolCallProcessor(format: try XCTUnwrap(model.toolCallFormat))
        let text =
            "<tool_call>read<arg_key>path</arg_key><arg_value>a.swift</arg_value></tool_call>"
            + "<tool_call>list<arg_key>limit</arg_key><arg_value>3</arg_value></tool_call>"
        for character in text {
            _ = processor.processChunk(String(character))
        }
        processor.processEOS()
        XCTAssertEqual(processor.toolCalls.map(\.function.name), ["read", "list"])
        let first = try XCTUnwrap(processor.toolCalls.first)
        XCTAssertEqual(first.function.arguments["path"], .string("a.swift"))
    }

    func testFP16ExpertProductCanExceedHalfRange() throws {
        let model = FlintModel(try configuration())
        let experts = try XCTUnwrap(model.modules().compactMap { $0 as? SwitchGLU }.first)
        let w = MLXArray.ones([4, 64, 64], dtype: .float16)
        experts.update(
            parameters: ModuleParameters.unflattened([
                "gate_proj.weight": w * 5, "up_proj.weight": w * 5,
                "down_proj.weight": w / 1024,
            ]))
        // 320 * 320 overflows Float16, but the projected output is only 6400.
        let x = MLXArray.ones([1, 1, 64], dtype: .float16)
        let result = experts(x, MLXArray([UInt32(0), 1]).reshaped(1, 1, 2))
        XCTAssertEqual(result.max().item(Float.self), 6400, accuracy: 1)
    }

    func testQuantizedCacheKeepsFullAttentionSinks() throws {
        MLXRandom.seed(11)
        let model = FlintModel(try configuration())
        func logits(sink: Float, quantized: Bool) throws -> MLXArray {
            model.update(
                parameters: ModuleParameters.unflattened([
                    "model.layers.0.self_attn.softmax_offset": MLXArray.ones([4]) * sink
                ]))
            var cache = try model.newCache(parameters: nil)
            eval(model(MLXArray(Int32(0) ..< 10).reshaped(1, -1), cache: cache))
            if quantized {
                maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 64, quantizedKVStart: 0)
                XCTAssertTrue(cache[0] is QuantizedKVCache)
                XCTAssertTrue(cache[1] is RotatingKVCache)
            }
            let result = model(MLXArray([Int32(10)]).reshaped(1, 1), cache: cache)
            eval(result)
            return result
        }
        let expected = try logits(sink: 4, quantized: false)
        let actual = try logits(sink: 4, quantized: true)
        let neutral = try logits(sink: -100, quantized: true)
        XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 0.03)
        XCTAssertGreaterThan(abs(actual - neutral).max().item(Float.self), 0.05)
    }

    func testPrefillOverQuantizedCacheMatchesPlainCache() throws {
        // Chunks of 64 tokens or more go through the fused kernel, shorter ones do not.
        for count in [63, 64, 100] {
            MLXRandom.seed(11)
            let model = FlintModel(try configuration())
            model.update(
                parameters: ModuleParameters.unflattened([
                    "model.layers.0.self_attn.softmax_offset": MLXArray.ones([4]) * 4
                ]))
            let tokens = MLXArray((0 ..< Int32(count + 10)).map { $0 * 7 % 64 })
                .reshaped(1, -1)
            func logits(quantized: Bool) throws -> MLXArray {
                var cache = try model.newCache(parameters: nil)
                eval(model(tokens[0..., ..<10], cache: cache))
                if quantized {
                    maybeQuantizeKVCache(
                        cache: &cache, kvBits: 8, kvGroupSize: 64, quantizedKVStart: 0)
                    XCTAssertTrue(cache[0] is QuantizedKVCache)
                }
                return model(tokens[0..., 10...], cache: cache)
            }
            let difference = abs(try logits(quantized: true) - logits(quantized: false)).max()
            XCTAssertLessThan(difference.item(Float.self), 0.05, "\(count) tokens")
        }
    }

    func testPrefillOverQuantizedCacheAvoidsTheScoreMatrix() throws {
        let model = FlintModel(try configuration())
        eval(model.parameters())
        let (heads, count, context) = (4, 512, 4096)
        var cache = try model.newCache(parameters: nil)
        eval(model(MLXArray.zeros([1, context], dtype: .int32), cache: cache))
        maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 64, quantizedKVStart: 0)
        XCTAssertTrue(cache[0] is QuantizedKVCache)
        eval(cache)
        Memory.clearCache()
        Memory.peakMemory = 0
        let base = Memory.activeMemory
        eval(model(MLXArray.zeros([1, count], dtype: .int32), cache: cache))
        let scores = heads * count * (context + count) * DType.float32.size
        XCTAssertLessThan(Memory.peakMemory - base, scores)
    }

    func testPreparedModelKeepsTheSameLogits() throws {
        MLXRandom.seed(5)
        let model = FlintModel(try configuration())
        quantize(model: model, groupSize: 32, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        model.update(
            parameters: model.mapParameters { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 })
        let tokens = MLXArray((0 ..< 24).map { Int32($0 * 7 % 64) }).reshaped(1, -1)
        func logits() throws -> MLXArray {
            let cache = try model.newCache(parameters: nil)
            // Prompt chunks, a draft of 3 tokens and single tokens.
            let parts = [0 ..< 12, 12 ..< 18, 18 ..< 21, 21 ..< 22, 22 ..< 23, 23 ..< 24]
            let output = concatenated(
                parts.map { model(tokens[0..., $0], cache: cache) }, axis: 1)
            eval(output)
            return output
        }
        func assertSame(_ expected: MLXArray, fused: Int, line: UInt = #line) throws {
            XCTAssertEqual(model.fusedProjectionCount, fused, line: line)
            XCTAssertTrue(arrayEqual(try logits(), expected).item(Bool.self), line: line)
        }

        let names = Set(model.parameters().flattened().map(\.0))
        let expected = try logits()
        XCTAssertEqual(model.fusedProjectionCount, 0)
        try model.prepare()
        try assertSame(expected, fused: 4)
        XCTAssertEqual(Set(model.parameters().flattened().map(\.0)), names)
        let router = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        XCTAssertEqual(router["model.layers.1.mlp.gate.weight"]?.dtype, .float32)

        // New weights must not meet the fused copy of the old ones.
        let changed = [
            "model.layers.0.self_attn.q_proj.scales", "model.layers.0.mlp.up_proj.scales",
        ].map { ($0, router[$0]! * 2) }
        model.update(parameters: ModuleParameters.unflattened(changed))
        let updated = try logits()
        XCTAssertFalse(arrayEqual(updated, expected).item(Bool.self))
        XCTAssertEqual(model.fusedProjectionCount, 2)
        try model.prepare()
        try assertSame(updated, fused: 4)
    }

    /// The fused MLP is wide enough here for MLX to pick another kernel than for its two halves.
    func testPreparedModelKeepsTheSameLogitsForSeveralRows() throws {
        MLXRandom.seed(5)
        let model = FlintModel(try configuration(hiddenSize: 512, intermediateSize: 1024))
        quantize(model: model, groupSize: 32, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        let inputs = (1 ... 16).map { rows in
            MLXArray((0 ..< rows).map { Int32($0 * 7 % 64) }).reshaped(1, -1)
        }
        let expected = inputs.map { model($0, cache: nil) }
        eval(expected)
        try model.prepare()
        XCTAssertEqual(model.fusedProjectionCount, 4)
        for (input, expected) in zip(inputs, expected) {
            XCTAssertTrue(
                arrayEqual(model(input, cache: nil), expected).item(Bool.self),
                "\(input.size) rows")
        }
    }

    func testAdapterReplacesFusedProjections() throws {
        MLXRandom.seed(5)
        let model = FlintModel(try configuration())
        quantize(model: model, groupSize: 32, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        try model.prepare()
        XCTAssertEqual(model.fusedProjectionCount, 4)
        let tokens = MLXArray([Int32(3)]).reshaped(1, 1)
        let before = model(tokens, cache: nil)
        eval(before)
        let path = "model.layers.0.self_attn.q_proj"
        let q = try XCTUnwrap(
            Dictionary(uniqueKeysWithValues: model.leafModules().flattened())[path] as? Linear)
        let adapter = try XCTUnwrap(LoRALinear.from(linear: q, rank: 4, scale: 1) as? Linear)
        adapter.update(
            parameters: ModuleParameters(values: ["lora_b": .value(MLXArray.ones([4, 256]))]))
        try model.update(modules: ModuleChildren.unflattened([(path, adapter)]), verify: [])
        XCTAssertEqual(model.fusedProjectionCount, 3)
        XCTAssertFalse(arrayEqual(model(tokens, cache: nil), before).item(Bool.self))
    }

    func testConversionKeepsRoutersDense() throws {
        let model = FlintModel(try configuration())
        func dense(_ options: ModelConversionOptions) throws -> [String] {
            try modelConversionQuantizationDecisions(model: model, options: options)
                .filter { $0.2 == .skip }.map(\.0)
        }
        XCTAssertEqual(try dense(.init()), ["model.layers.1.mlp.gate"])
        // The caller's predicate still decides.
        XCTAssertEqual(try dense(.init(quantizationPredicate: { _, _ in .quantize() })), [])
    }

    func testWrappedFlintPreservesRouterPrecisionAndRejectsAliases() throws {
        let model = FlintModel(try configuration())
        let path = "model.layers.1.mlp.gate"
        let name = "language_model." + path
        let router = MLXArray.zeros([4, 64])
        let settings = BaseConfiguration.PerLayerQuantization(
            quantization: .init(groupSize: 64, bits: 4),
            perLayerQuantization: [name: .quantize(.init(groupSize: 64, bits: 8))])
        var source = ModelCheckpoint(
            weights: [name + ".weight": router], perLayerQuantization: settings)
        let mapped = try model.prepareCheckpoint(source)
        XCTAssertNotNil(mapped.weights[path + ".weight"])
        XCTAssertEqual(mapped.perLayerQuantization?.quantization(layer: path)?.bits, 8)
        source.weights[path + ".weight"] = router
        XCTAssertThrowsError(try model.prepareCheckpoint(source))
        source.weights = [:]
        source.perLayerQuantization?.perLayerQuantization[path] = .skip
        XCTAssertThrowsError(try model.prepareCheckpoint(source))
    }

    func testWrappedNVFP4UsesTheSelectedExpertScale() throws {
        let model = FlintModel(try configuration())
        let expert = "model.layers.1.mlp.switch_mlp.up_proj"
        let dense = "model.layers.0.self_attn.q_proj"
        let scales = MLXArray([Float(1), 2, 3, 4])
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let json = """
            {"model_type":"flint","quantization":{"group_size":16,"bits":4,"mode":"nvfp4",
            "language_model.model.layers.1.mlp.gate":{"group_size":64,"bits":8}}}
            """
        let config = try JSONDecoder().decode(BaseConfiguration.self, from: Data(json.utf8))
        for path in [dense, expert] {
            let shape = try XCTUnwrap(weights[path + ".weight"]).shape
            let (w, s, _) = MLX.quantized(
                MLXArray.ones(shape), groupSize: 16, bits: 4, mode: .nvfp4)
            weights[path + ".weight"] = w
            weights[path + ".scales"] = s
            weights[path + ".weight_scale_2"] = path == dense ? MLXArray(Float(2)) : scales
        }
        let gate = "model.layers.1.mlp.gate"
        let (w, s, b) = MLX.quantized(
            try XCTUnwrap(weights[gate + ".weight"]), groupSize: 64, bits: 8)
        weights[gate + ".weight"] = w
        weights[gate + ".scales"] = s
        weights[gate + ".biases"] = b
        let wrapped = Dictionary(uniqueKeysWithValues: weights.map { ("language_model." + $0, $1) })
        let checkpoint = try model.prepareCheckpoint(
            .init(weights: wrapped, perLayerQuantization: config.perLayerQuantization))
        try applyCheckpoint(checkpoint, to: model)
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        XCTAssertEqual((modules[gate] as? QuantizedLinear)?.bits, 8)
        let projection = try XCTUnwrap(modules[dense] as? Linear)
        let experts = try XCTUnwrap(modules[expert] as? SwitchLinear)
        let x = MLXArray.ones([1, 1, 64])
        let first = projection(x)[0, 0, 0].item(Float.self)
        XCTAssertEqual(first, 128, accuracy: 8)
        let ids = MLXArray([UInt32(3), 1, 0, 3])
        let rows = experts(x, ids)[0..., 0, 0].asArray(Float.self)
        XCTAssertEqual(rows, [2 * first, first, first / 2, 2 * first])
    }

    func testExpertBiasOnlyAffectsSelection() throws {
        let model = FlintModel(try configuration())
        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        let path = "model.layers.1.mlp"
        let mlp = try XCTUnwrap(modules[path] as? UnaryLayer)
        let experts = try XCTUnwrap(modules[path + ".switch_mlp"] as? SwitchGLU)
        let shared = try XCTUnwrap(modules[path + ".shared_expert"] as? UnaryLayer)
        let x = MLXArray.ones([1, 1, 64])
        model.update(
            parameters: ModuleParameters.unflattened([
                path + ".gate.weight": MLXArray([Float(2), 1, 0, -1]).reshaped(4, 1)
                    * MLXArray.ones([4, 64]) / 64,
                path + ".expert_bias": MLXArray([Float(0), 0, 1, 2]),
            ]))
        let selected = experts(x, MLXArray([UInt32(3), 2]).reshaped(1, 1, 2))
        let scores = sigmoid(MLXArray([Float(-1), 0]))
        let expected = weightedExpertSum(selected, scores / scores.sum()) + shared(x)
        for training in [true, false] {
            model.train(training)
            XCTAssertTrue(allClose(mlp(x), expected, atol: 1e-5).item(Bool.self))
        }
    }

    func testPackedWeightsAndExpertOrder() throws {
        let model = FlintModel(try configuration())
        let prefix = "model.layers.1.mlp"
        let bytes = MLXArray(Array(UInt8(0) ..< 64)).reshaped(1, 64)
        var weights = [
            "model.embed_tokens.weight": bytes,
            "model.embed_tokens.scales": MLXArray.ones([1, 1]),
        ]
        for i in 0 ..< 4 {
            weights["\(prefix).experts.\(i).up_proj.weight"] = MLXArray([Int32(i)])
        }
        let checkpoint = try model.prepareCheckpoint(
            ModelCheckpoint(
                weights: weights,
                perLayerQuantization: .init(
                    quantization: .init(groupSize: 64, bits: 4), perLayerQuantization: [:])))
        let packed = try XCTUnwrap(checkpoint.weights["model.embed_tokens.weight"])
        XCTAssertEqual(packed.dtype, .uint32)
        XCTAssertTrue(arrayEqual(packed.view(dtype: .uint8), bytes).item(Bool.self))
        XCTAssertEqual(
            checkpoint.perLayerQuantization?.quantization(layer: "model.embed_tokens")?.bits, 8)
        let stacked = try XCTUnwrap(checkpoint.weights["\(prefix).switch_mlp.up_proj.weight"])
        XCTAssertEqual(stacked.shape, [4, 1])
        XCTAssertEqual(stacked.asArray(Int32.self), [0, 1, 2, 3])
        for missing in [2, 3] {
            var incomplete = weights
            incomplete.removeValue(forKey: "\(prefix).experts.\(missing).up_proj.weight")
            XCTAssertThrowsError(try model.sanitize(weights: incomplete))
        }
    }
}
