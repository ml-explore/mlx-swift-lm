// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXScriptedLM
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class FlintTests: XCTestCase {
    private let configJSON = """
        {
            "model_type": "flint", "hidden_size": 64, "num_hidden_layers": 2,
            "intermediate_size": 96, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "mlp_only_layers": [0], "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": 5, "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_theta": 10000, "rope_parameters": {"rope_theta": 20000}
        }
        """

    private func configuration() throws -> FlintConfiguration {
        try JSONDecoder().decode(FlintConfiguration.self, from: Data(configJSON.utf8))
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

    func testDecodeAndChunkedPrefillAfterWrap() throws {
        MLXRandom.seed(7)
        let model = FlintModel(try configuration())
        model.train(false)
        let tokens = MLXArray(Int32(0) ..< 16).reshaped(1, 16)
        let reference = model(tokens, cache: nil)
        let cache = try model.newCache(parameters: nil)
        let parts = [0 ..< 6, 6 ..< 7, 7 ..< 8, 8 ..< 16].map {
            model(tokens[0..., $0], cache: cache)
        }
        XCTAssertEqual(cache.map(\.offset), [16, 16])
        assertClose(
            concatenated(parts, axis: 1), reference, rtol: 1e-4, atol: 1e-4, reducedAtol: 2e-2)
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
        try Data(configJSON.utf8).write(to: folder.appendingPathComponent("config.json"))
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

    func testBandedModelPrefillMatchesUncachedLogits() throws {
        MLXRandom.seed(23)
        let model = FlintModel(try configuration())
        model.train(false)
        let tokens = MLXArray((0 ..< 1024).map { Int32($0 % 64) }).reshaped(1, -1)
        let expected = model(tokens, cache: nil)
        let actual = model(tokens, cache: try model.newCache(parameters: nil))
        assertClose(actual, expected, rtol: 1e-5, atol: 1e-5, reducedAtol: 2e-2)
    }

    func testBandedPrefillMatchesSingleSDPA() throws {
        MLXRandom.seed(0)
        for (dim, window, prior, length) in [
            (64, 513, 0, 1024), (128, 513, 700, 2048),
            (128, 300, 700, 785), (64, 1024, 2048, 1024),
        ] {
            let cache = RotatingKVCache(maxSize: 513)
            func rows(_ n: Int, heads: Int = 2) -> MLXArray {
                MLXRandom.normal([1, heads, n, dim]).asType(.bfloat16)
            }
            if prior > 0 {
                _ = cache.update(keys: rows(prior), values: rows(prior))
                for _ in 0 ..< 5 {
                    _ = cache.update(keys: rows(1), values: rows(1))
                }
            }
            let mask = cache.makeMask(n: length, windowSize: window, returnArray: true)
            let (k, v) = cache.update(keys: rows(length), values: rows(length))
            let q = rows(length, heads: 8)
            let scale = pow(Float(dim), -0.5)
            let sinks = MLXRandom.normal([8]).asType(.bfloat16)
            let expected = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: mask, sinks: sinks)
            let actual = try XCTUnwrap(
                FlintAttention.banded(
                    queries: q, keys: k, values: v, cache: cache, scale: scale,
                    mask: mask, sinks: sinks, window: window))
            XCTAssertTrue(
                arrayEqual(actual, expected).item(Bool.self), "dim \(dim), window \(window)")
        }
    }

    func testUnsupportedShapesKeepSingleSDPA() {
        for (dim, n, keep) in [(256, 1024, 0), (64, 1032, 0), (128, 1024, 1), (64, 512, 0)] {
            let x = MLXArray.zeros([1, 1, n, dim])
            let cache = RotatingKVCache(maxSize: 32, keep: keep)
            XCTAssertNil(
                FlintAttention.banded(
                    queries: x, keys: x, values: x, cache: cache, scale: 1,
                    mask: cache.makeMask(n: n, windowSize: 32, returnArray: true),
                    sinks: MLXArray.zeros([1]), window: 32))
        }
    }
}
