import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

final class LFM3OmniComponentTests: XCTestCase {
    private struct MediaProcessor: UserInputProcessor {
        func prepare(input: UserInput) throws -> LMInput {
            LMInput(
                text: .init(tokens: MLXArray([1, 10, 11, 12, 12, 2])),
                image: .init(pixels: MLXArray.ones([4, 24]), frames: [THW(1, 2, 2)]),
                video: .init(pixels: MLXArray.ones([4, 24]), frames: [THW(1, 2, 2)]),
                audio: .init(features: MLXArray.ones([1, 16, 9]), mask: MLXArray.ones([1, 9])))
        }
    }

    private final class LoadObserver: @unchecked Sendable {
        private let lock = NSLock()
        private var counts: [ModelComponent: Int] = [:]
        private var backgroundOnly = true

        func record(_ component: ModelComponent) {
            let outsideTask = withUnsafeCurrentTask { $0 == nil }
            lock.withLock {
                counts[component, default: 0] += 1
                backgroundOnly = backgroundOnly && outsideTask
            }
        }

        var snapshot: ([ModelComponent: Int], Bool) {
            lock.withLock { (counts, backgroundOnly) }
        }
    }

    private final class WeakCodec: @unchecked Sendable {
        weak var value: LiquidCodec?

        init(_ value: LiquidCodec) { self.value = value }
    }

    private func model(
        headDim: Int = 8, speechHiddenSize: Int = 16, revealSchedule: [Int] = [1, 1]
    ) throws -> LFM3Omni {
        let json = """
            {"text_config": {"model_type":"lfm3", "vocab_size":32,
              "hidden_size":16, "num_hidden_layers":2, "num_attention_heads":2,
              "num_key_value_heads":1, "head_dim":\(headDim), "intermediate_size":24,
              "layer_types":["conv","full_attention"]},
             "vision_config": {"hidden_size":16, "intermediate_size":24,
              "num_attention_heads":2, "num_key_value_heads":1, "patch_size":2,
              "temporal_patch_size":2, "spatial_merge_size":2, "in_channels":3,
              "conv_kernel_size":3, "norm_eps":0.00001, "num_hidden_layers":2,
              "layer_types":["conv","full_attention"],
              "rope_parameters":{"rope_type":"axial","rope_theta":1000000}},
             "image_token_id":10, "video_token_id":11, "downsample_factor":2,
             "projector_hidden_size":64, "projector_bias":true,
             "projector_layer_norm_eps":0.00001, "projector_hidden_act":"gelu"}
            """
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        object["audio_encoder_config"] = [
            "conv_channels": 4, "hidden_size": 16, "num_mel_bins": 16, "sliding_window": 4,
            "text_config": [
                "model_type": "lfm2", "vocab_size": 32, "hidden_size": 16,
                "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
                "layer_types": ["conv", "full_attention"], "norm_eps": 0.00001,
                "block_ff_dim": 24, "block_auto_adjust_ff_dim": false,
            ] as [String: Any],
        ]
        object["depth_config"] =
            [
                "model_type": "lfm3", "vocab_size": 1, "hidden_size": speechHiddenSize,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 8, "intermediate_size": 24, "layer_types": ["full_attention"],
            ] as [String: Any]
        for (key, value) in [
            "audio_token_id": 12, "audio_out_token_id": 13, "audio_start_token_id": 14,
            "mixed_start_token_id": 15, "text_end_token_id": 16, "audio_eos_code": 6,
            "codebook_size": 7, "num_codebooks": 2, "interleaved_n_text": 2,
            "interleaved_n_audio": 2,
        ] { object[key] = value }
        object["maskgit_schedule"] = revealSchedule
        let config = try JSONDecoder().decode(
            LFM3OmniConfiguration.self, from: JSONSerialization.data(withJSONObject: object))
        let codec = LiquidCodecConfiguration(
            hiddenSize: speechHiddenSize, channels: 4, fftSize: 16, hopSize: 4, windowSize: 16,
            frameStack: 4, quantizerSize: 8, levels: [2, 3], codebooks: 2,
            decoderWindow: 4, sampleRate: 24000)
        return try LFM3Omni(config, codecConfiguration: codec)
    }

    private func checkpoint(
        convertedCodec: Bool = false, audioNamespace: String = "audio_encoder",
        speechHiddenSize: Int = 16
    )
        throws -> URL
    {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(
            at: directory.appending(path: "audio_tokenizer"), withIntermediateDirectories: true)
        let source = try model(speechHiddenSize: speechHiddenSize)
        var main = [String: MLXArray]()
        var codec = [String: MLXArray]()
        for (index, entry) in source.parameters().flattened().sorted(by: { $0.0 < $1.0 })
            .enumerated()
        {
            let (name, value) = entry
            let weight =
                name == "audio_tokenizer.decoder.istft.window"
                ? value
                : (sin(MLXArray(0 ..< value.size).asType(.float32) * 0.13 + Float(index)) * 0.1)
                    .reshaped(value.shape)
            if name.hasPrefix("audio_tokenizer.") {
                let key = String(name.dropFirst("audio_tokenizer.".count))
                if convertedCodec {
                    codec[name] = weight
                } else {
                    let transpose =
                        key.hasSuffix(".conv.weight")
                        || (key.hasPrefix("frontend.") && weight.ndim == 3)
                    codec[key] = transpose ? weight.transposed(0, 2, 1) : weight
                }
            } else if name.hasPrefix("audio_encoder.") {
                main[audioNamespace + name.dropFirst("audio_encoder".count)] = weight
            } else {
                main[name] = weight
            }
        }
        try MLX.save(arrays: main, url: directory.appending(path: "model.safetensors"))
        try MLX.save(
            arrays: codec, url: directory.appending(path: "audio_tokenizer/model.safetensors"))
        let c = try source.speech().codec.config
        let configuration: [String: Any] = [
            "encoder_dim": c.hiddenSize, "encoder_conv_dim": c.channels, "stft_n_fft": c.fftSize,
            "stft_hop_length": c.hopSize, "stft_win_length": c.windowSize,
            "stft_frame_stack": c.frameStack, "quantizer_dim": c.quantizerSize,
            "fsq_levels": c.levels, "n_q": c.codebooks, "decoder_window": c.decoderWindow,
            "sampling_rate": c.sampleRate,
        ]
        try JSONSerialization.data(withJSONObject: configuration)
            .write(to: directory.appending(path: "audio_tokenizer/config.json"))
        return directory
    }

    private func hidden(_ model: LFM3Omni, component: ModelComponent? = nil) throws -> MLXArray {
        let input: LMInput
        switch component {
        case .vision:
            input = LMInput(
                text: .init(tokens: MLXArray([1, 10, 2])),
                image: .init(pixels: MLXArray.ones([4, 24]), frames: [THW(1, 2, 2)]))
        case .audio:
            input = LMInput(
                text: .init(tokens: MLXArray([1, 12, 12, 2])),
                audio: .init(features: MLXArray.ones([1, 16, 9]), mask: MLXArray.ones([1, 9])))
        default:
            input = LMInput(text: .init(tokens: MLXArray([1, 2, 3])))
        }
        let result = try model.embeddings(input)
        eval(result)
        return result
    }

    func testSpeechLayersSupportQuantization() throws {
        let directory = try checkpoint(convertedCodec: true, speechHiddenSize: 32)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = try model(speechHiddenSize: 32)
        try loadWeights(modelDirectory: directory, model: source, componentLoading: .immediate)
        let speech = try source.speech()
        quantize(
            model: speech.decoder, groupSize: 32, bits: 4,
            filter: { path, _ in
                path.hasPrefix("depth_embeddings.") && path.hasSuffix(".embedding")
            })
        quantize(
            model: speech.codec, groupSize: 32, bits: 4,
            filter: { path, _ in path == "decoder.lin" })
        let embeddings = speech.decoder.namedModules().filter {
            $0.0.hasPrefix("depth_embeddings.") && $0.0.hasSuffix(".embedding")
        }
        XCTAssertEqual(embeddings.count, 2)
        XCTAssertTrue(embeddings.allSatisfy { $0.1 is QuantizedEmbedding })
        XCTAssertTrue(
            speech.codec.namedModules().contains {
                $0.0 == "decoder.lin" && $0.1 is QuantizedLinear
            })
        let logits = try speech.decoder(
            hidden: MLXArray.ones([1, 16]), codes: MLXArray.zeros([1, 2], dtype: .int32),
            masked: MLXArray.ones([1, 2], dtype: .bool))
        XCTAssertEqual(logits.shape, [1, 2, 7])
        XCTAssertTrue(all(isFinite(logits)).item(Bool.self))
        let audio = try speech.codec.decode(MLXArray.zeros([1, 2, 2], dtype: .int32))
        XCTAssertEqual(audio.shape, [1, 32])
        XCTAssertTrue(all(isFinite(audio)).item(Bool.self))
    }

    func testGPUCodebookSamplingMatchesSequentialSampling() throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        for schedule in [[1, 1], [2]] {
            let model = try model(revealSchedule: schedule)
            try loadWeights(modelDirectory: directory, model: model)
            let decoder = try model.speech().decoder
            let hidden = MLXArray.ones([1, 16])
            let history = [[0, 2], [0, 2], [1, 3]]
            let orders = [
                MLXArray([0, 1]), MLXArray([1, 0]),
                MLXArray([1, 0]).asType(.uint32),
                MLXRandom.permutation(2, key: MLXRandom.RandomState(seed: 73)),
            ]
            for order in orders {
                let permutation = order.asArray(Int.self)
                for temperature in [Float(0), 0.6] {
                    for penalty in [Float(1), 1.2] {
                        let sampler = GenerateParameters(temperature: temperature, seed: 42)
                            .sampler()
                        let codes = MLXArray.zeros([1, 2], dtype: .int32)
                        let masked = MLXArray.ones([1, 2], dtype: .bool)
                        var offset = 0
                        for count in schedule {
                            let logits = try decoder(hidden: hidden, codes: codes, masked: masked)
                            for book in permutation[offset ..< offset + count] {
                                let scores = logits[0, book].asType(.float32)
                                if penalty != 1 {
                                    let indices = MLXArray(
                                        Array(Set(history.map { $0[book] })).sorted())
                                    let seen = scores[indices]
                                    scores[indices] = MLX.where(
                                        seen .< 0, seen * penalty, seen / penalty)
                                }
                                codes[0, book] = sampler.sample(
                                    logits: scores.expandedDimensions(axis: 0)
                                ).squeezed()
                            }
                            masked[0, MLXArray(Array(permutation[offset ..< offset + count]))] =
                                MLXArray(
                                    false)
                            offset += count
                        }
                        let actual = try decoder.sampleFrame(
                            hidden: hidden,
                            sampler: GenerateParameters(temperature: temperature, seed: 42)
                                .sampler(),
                            order: order, history: history.map { MLXArray($0) },
                            penalty: penalty)
                        XCTAssertEqual(actual.asArray(Int.self), codes[0].asArray(Int.self))
                    }
                }
            }
            for invalid in [MLXArray([-1, 0]), MLXArray([0, 7]), MLXArray([Float(0), 0])] {
                XCTAssertThrowsError(
                    try decoder(
                        hidden: hidden, codes: invalid.reshaped(1, 2),
                        masked: MLXArray.ones([1, 2], dtype: .bool)))
                XCTAssertThrowsError(try model.codebookEmbeddings(invalid.reshaped(1, 2)))
            }
        }
    }

    func testCacheDefersCompressionUntilAfterPrefill() throws {
        let model = try model()
        XCTAssertEqual(model.kvCacheStart, .deferred)
        let parameters = GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
        let cache = try model.newCache(parameters: parameters)
        XCTAssertEqual(cache.count, 2)
        XCTAssertTrue(cache[0] is MambaCache)
        XCTAssertTrue(cache[1] is KVCacheSimple)
        let logits = model(MLXArray([1, 2, 3]).expandedDimensions(axis: 0), cache: cache)
        XCTAssertEqual(logits.shape, [1, 3, 32])
        XCTAssertFalse(any(isNaN(logits)).item(Bool.self))
        XCTAssertFalse(model.onDemandComponents.contains { $0.isLoaded })
    }

    func testSplitDropsMediaOnlyPastTheLastPlaceholder() throws {
        let model = try model()
        let ids = [1, 10, 10, 11, 12, 12, 13, 2, 3]
        for batched in [false, true] {
            let tokens = batched ? MLXArray(ids).reshaped(1, -1) : MLXArray(ids)
            let input = LMInput(
                text: .init(tokens: tokens, mask: MLXArray.ones([1, ids.count], dtype: .int32)),
                image: .init(pixels: MLXArray.zeros([4, 24])),
                video: .init(pixels: MLXArray.zeros([4, 24])),
                audio: .init(features: MLXArray.zeros([1, 16, 9])))
            for cut in [-1, 0, 1, 2, 3, 4, 5, 6, ids.count, ids.count + 1] {
                XCTAssertNil(model.splitPreparedInput(input, droppingFirst: cut))
            }
            let suffix = try XCTUnwrap(model.splitPreparedInput(input, droppingFirst: 7))
            XCTAssertEqual(suffix.text.tokens.asArray(Int.self), [2, 3])
            XCTAssertEqual(suffix.text.tokens.shape, batched ? [1, 2] : [2])
            XCTAssertEqual(suffix.text.mask?.shape, [1, 2])
            XCTAssertNil(suffix.image)
            XCTAssertNil(suffix.video)
            XCTAssertNil(suffix.audio)
        }
        let tokens = MLXArray([1, 10, 2, 3]).reshaped(1, -1)
        for input in [
            LMInput(text: .init(tokens: tokens, mask: MLXArray([1, 1, 1, 0]).reshaped(1, -1))),
            LMInput(text: .init(tokens: tokens, mask: MLXArray.ones([4]))),
            LMInput(text: .init(tokens: concatenated([tokens, tokens], axis: 0))),
            LMInput(text: .init(tokens: tokens), multimodalTokenTypes: MLXArray.zeros([1, 4])),
        ] {
            XCTAssertNil(model.splitPreparedInput(input, droppingFirst: 3))
        }
    }

    func testTextSuffixAfterMediaMatchesColdPrefill() throws {
        let model = try model()
        eval(model)
        for token in [10, 11, 12] {
            let prefix = token == 12 ? [1, token, token, 2] : [1, token, 2]
            let image = LMInput.ProcessedImage(
                pixels: MLXArray.ones([4, 24]), frames: [THW(1, 2, 2)])
            let video = LMInput.ProcessedVideo(
                pixels: MLXArray.ones([4, 24]), frames: [THW(1, 2, 2)])
            let audio = LMInput.ProcessedAudio(
                features: MLXArray.ones([1, 16, 9]), mask: MLXArray.ones([1, 9]))
            func input(_ ids: [Int]) -> LMInput {
                LMInput(
                    text: .init(tokens: MLXArray(ids).reshaped(1, -1)),
                    image: token == 10 ? image : nil, video: token == 11 ? video : nil,
                    audio: token == 12 ? audio : nil)
            }
            func logits(_ input: LMInput, cache: [KVCache]) throws -> MLXArray {
                guard
                    case .logits(let result) = try model.prepare(
                        input, cache: cache, state: nil, prefill: .init(stepSize: 2))
                else { throw VLMError.processing("Expected Omni logits") }
                return result.logits
            }
            let cache = try model.newCache(parameters: nil)
            eval(try logits(input(prefix), cache: cache), cache)
            let full = input(prefix + [3, 4])
            let suffix = try XCTUnwrap(
                model.splitPreparedInput(full, droppingFirst: prefix.count))
            let warm = try logits(suffix, cache: cache)
            let cold = try logits(full, cache: model.newCache(parameters: nil))
            assertClose(warm, cold, atol: 1e-4, reducedAtol: 2e-2)
            XCTAssertEqual(cache[1].offset, prefix.count + 2)
        }
    }

    func testSuppressionPreservesRawModelLogProbabilities() throws {
        let model = try model()
        eval(model)
        let input = LMInput(tokens: MLXArray([1, 2, 3]))
        let raw = model(input.text.tokens.reshaped(1, -1), cache: nil)[0, -1]
        XCTAssertTrue(all(isFinite(raw)).item(Bool.self))
        let defaults = model.suppressedTokenIds
        XCTAssertEqual(defaults, [10, 11, 12, 13, 14, 15])
        mergeGenerationConfigSuppressedTokens(
            .init(suppressTokens: IntOrIntArray([1, 4])), into: model)
        XCTAssertEqual(model.suppressedTokenIds, defaults.union([1, 4]))
        model.suppressedTokenIds.formUnion(Set(0 ..< model.vocabularySize).subtracting([2]))
        for source in [LogProbabilitySource.model, .processed] {
            var iterator = try TokenIterator(
                input: input, model: model,
                parameters: .init(
                    maxTokens: 1, temperature: 0, logProbabilities: 32,
                    logProbabilitySource: source, prefill: .init(chunking: .unchunked)))
            XCTAssertEqual(iterator.next(), 2)
            let probabilities = try XCTUnwrap(iterator.lastLogProbabilities).materialize()
            let expected = source == .model ? logSoftmax(raw)[2].item(Float.self) : 0
            XCTAssertEqual(probabilities.chosen.logProbability, expected, accuracy: 1e-5)
            if source == .model {
                XCTAssertTrue(
                    probabilities.topLogProbabilities.allSatisfy { $0.logProbability.isFinite })
            }
        }
    }

    func testOmniGenerationAppliesDeferredCachePlanAfterPrefillAndDecode() throws {
        let model = try model(headDim: 32)
        eval(model)
        model.suppressedTokenIds = Set(0 ..< model.vocabularySize).subtracting([2])
        let input = LMInput(tokens: MLXArray([1, 2, 3]))
        for start in [0, 4, 100] {
            let parameters = GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: start)
            var cache = try model.newCache(parameters: parameters)
            let result = try model.generateOmni(
                input: input, cache: &cache,
                parameters: .init(mode: .text, maxSteps: 2, textTemperature: 0),
                generateParameters: parameters, stopTokens: start == 0 ? [2] : []
            ) { _ in }
            XCTAssertEqual(result.tokens, start == 0 ? [2] : [2, 2])
            XCTAssertEqual(cache[1].offset, start == 0 ? 3 : 5)
            XCTAssertTrue(cache[0] is MambaCache)
            if start == 100 {
                XCTAssertTrue(cache[1] is KVCacheSimple)
            } else {
                XCTAssertTrue(cache[1] is QuantizedKVCache)
            }
        }
    }

    func testOmniGenerationHonorsPrefillChunksAndCacheCapacity() throws {
        final class Progress: @unchecked Sendable {
            let lock = NSLock()
            var positions = [Int]()
            func append(_ position: Int) { lock.withLock { positions.append(position) } }
        }
        let model = try model()
        eval(model)
        let progress = Progress()
        let parameters = GenerateParameters(
            maxKVSize: 6,
            prefill: .init(stepSize: 2, progress: { processed, _ in progress.append(processed) }))
        var cache = try model.newCache(parameters: parameters)
        _ = try model.generateOmni(
            input: LMInput(tokens: MLXArray([1, 2, 3, 4, 5, 6, 7, 8, 9])), cache: &cache,
            parameters: .init(mode: .text, maxSteps: 1, textTemperature: 0),
            generateParameters: parameters, stopTokens: Set(0 ..< model.vocabularySize)
        ) { _ in }
        XCTAssertEqual(progress.positions, [2, 4, 6, 8, 9])
        XCTAssertTrue(cache[1] is RotatingKVCache)
        XCTAssertEqual(cache[1].maxSize, 6)
        XCTAssertEqual(cache[1].offset, 9)
        XCTAssertLessThanOrEqual(cache[1].state[0].dim(2), 6)
    }

    func testOmniSuppressionAllowsAutomaticSpeechButHonorsExplicitSuppression() throws {
        let model = try model()
        let head = Linear(16, 32, bias: true)
        let bias = MLXArray.zeros([32])
        bias[14] = MLXArray(Float(100))
        bias[2] = MLXArray(Float(50))
        try head.update(
            parameters: .unflattened(["weight": MLXArray.zeros([32, 16]), "bias": bias]))
        model.languageModel.head = head
        eval(model)
        for (mode, suppressed, expected) in [
            (LFM3OmniGenerationMode.automatic, Set<Int>(), 14),
            (.automatic, [14], 2), (.text, [], 2),
        ] {
            var cache = try model.newCache(parameters: nil)
            let result = try model.generateOmni(
                input: LMInput(tokens: MLXArray([1, 2, 3])), cache: &cache,
                parameters: .init(mode: mode, maxSteps: 1, textTemperature: 0),
                stopTokens: [], suppressedTokens: suppressed
            ) { _ in }
            XCTAssertEqual(result.tokens, [expected])
        }
    }

    func testComponentsLoadIndependentlyAndMatchImmediateLoading() throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let lazy = try model()
        let eager = try model()
        try loadWeights(modelDirectory: directory, model: lazy)
        try loadWeights(modelDirectory: directory, model: eager, componentLoading: .immediate)
        let tree = lazy.namedModules().map(\.0)
        XCTAssertTrue(lazy.onDemandComponents.allSatisfy { !$0.isLoaded })
        XCTAssertTrue(allClose(try hidden(lazy), try hidden(eager)).item(Bool.self))
        XCTAssertTrue(try lazy.memory().components.isEmpty)
        for component in [ModelComponent.vision, .audio] {
            XCTAssertTrue(
                allClose(
                    try hidden(lazy, component: component), try hidden(eager, component: component)
                ).item(Bool.self))
            XCTAssertTrue(lazy.onDemandComponents.first { $0.component == component }!.isLoaded)
            XCTAssertFalse(lazy.onDemandComponents.first { $0.component == .speech }!.isLoaded)
        }
        let holder = try XCTUnwrap(lazy.onDemandComponents.first { $0.component == .speech })
        final class Loads: @unchecked Sendable {
            let lock = NSLock()
            var identities = Set<ObjectIdentifier>()
            var errors = [String]()
        }
        let loads = Loads()
        DispatchQueue.concurrentPerform(iterations: 8) { _ in
            do {
                let identity = ObjectIdentifier(try holder.loadModule())
                loads.lock.withLock { _ = loads.identities.insert(identity) }
            } catch {
                loads.lock.withLock { loads.errors.append(String(describing: error)) }
            }
        }
        XCTAssertTrue(loads.errors.isEmpty, loads.errors.description)
        XCTAssertEqual(loads.identities.count, 1)
        let speech = try lazy.speech()
        let codes = MLXArray.zeros([1, 2, 2], dtype: .int32)
        XCTAssertTrue(
            allClose(
                try speech.codec.decode(codes), try eager.speech().codec.decode(codes), rtol: 0.001,
                atol: 0.0001
            ).item(Bool.self))
        let memory = try lazy.memory()
        XCTAssertEqual(Set(memory.components.map(\.kind)), [.vision, .audio, .speech])
        XCTAssertTrue(memory.components.allSatisfy { $0.bytes > 0 })
        XCTAssertEqual(lazy.namedModules().map(\.0), tree)
    }

    func testEvictedComponentsReloadWithTheSameOutput() throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try model()
        try loadWeights(modelDirectory: directory, model: model)
        let tree = model.namedModules().map(\.0)
        for component in [ModelComponent.vision, .audio, .speech] {
            let holder = try XCTUnwrap(model.onDemandComponents.first { $0.component == component })
            func output() throws -> MLXArray {
                if component == .speech {
                    return try model.speech().codec.decode(
                        MLXArray.zeros([1, 2, 2], dtype: .int32))
                }
                return try hidden(model, component: component)
            }
            let expected = try output()
            eval(expected)
            let original = try holder.loadModule()
            XCTAssertEqual(model.evict([component]), [component])
            XCTAssertFalse(holder.isLoaded)
            XCTAssertTrue(holder.isPending)
            let actual = try output()
            XCTAssertTrue(holder.isLoaded)
            XCTAssertFalse(try holder.loadModule() === original)
            XCTAssertTrue(allClose(actual, expected, rtol: 1e-5, atol: 1e-5).item(Bool.self))
        }
        XCTAssertEqual(model.namedModules().map(\.0), tree)
        XCTAssertEqual(Set(try model.memory().components.map(\.kind)), [.vision, .audio, .speech])
    }

    func testExcludedComponentsSupportTextAndRejectTheirInputs() async throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try model()
        try FileManager.default.removeItem(
            at: directory.appending(path: "audio_tokenizer/model.safetensors"))
        try await loadWeights(
            modelDirectory: directory, model: model, excludedComponents: [.vision, .audio, .speech])
        XCTAssertNoThrow(try hidden(model))
        for component in [ModelComponent.vision, .audio, .speech] {
            XCTAssertThrowsError(
                try component == .speech
                    ? model.speech().embedding(MLXArray([0])) : hidden(model, component: component)
            ) { error in
                guard case OnDemandComponentError.unavailable(component) = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
        let processor = TestInputProcessor()
        let context = ModelContext(
            configuration: .init(id: "test"), model: model,
            processor: processor, tokenizer: processor.tokenizer)
        do {
            _ = try await LFM3OmniSession(ModelContainer(context: context))
            XCTFail("Expected excluded speech to be rejected")
        } catch {
            guard case OnDemandComponentError.unavailable(.speech) = error else {
                return XCTFail("Unexpected session error: \(error)")
            }
        }
        XCTAssertTrue(model.onDemandComponents.allSatisfy { !$0.isLoaded })
    }

    func testConvertedCodecLayoutMatchesTheOriginalCheckpoint() throws {
        let raw = try checkpoint()
        let converted = try checkpoint(convertedCodec: true)
        defer {
            try? FileManager.default.removeItem(at: raw)
            try? FileManager.default.removeItem(at: converted)
        }
        let originalModel = try model()
        let convertedModel = try model()
        try loadWeights(modelDirectory: raw, model: originalModel)
        try loadWeights(modelDirectory: converted, model: convertedModel)
        let codes = MLXArray.zeros([1, 2, 2], dtype: .int32)
        XCTAssertTrue(
            allClose(
                try originalModel.speech().codec.decode(codes),
                try convertedModel.speech().codec.decode(codes), rtol: 0.001, atol: 0.0001
            ).item(Bool.self))
    }

    func testAudioTowerAliasesLoadImmediatelyAndOnDemand() throws {
        let canonical = try checkpoint()
        defer { try? FileManager.default.removeItem(at: canonical) }
        let reference = try model()
        try loadWeights(modelDirectory: canonical, model: reference)
        let expected = try hidden(reference, component: .audio)
        eval(expected)
        for namespace in ["audio_tower", "model.audio_tower", "model.audio_encoder"] {
            let directory = try checkpoint(audioNamespace: namespace)
            defer { try? FileManager.default.removeItem(at: directory) }
            for loading in [ComponentLoading.onFirstUse, .immediate] {
                let candidate = try model()
                try loadWeights(
                    modelDirectory: directory, model: candidate, componentLoading: loading)
                if case .onFirstUse = loading {
                    XCTAssertTrue(candidate.onDemandComponents.allSatisfy { !$0.isLoaded })
                }
                XCTAssertTrue(
                    allClose(
                        try hidden(candidate, component: .audio), expected, rtol: 1e-5, atol: 1e-5
                    )
                    .item(Bool.self))
                if case .onFirstUse = loading {
                    XCTAssertEqual(
                        candidate.onDemandComponents.filter(\.isLoaded).map(\.component), [.audio])
                }
            }
        }
    }

    func testAudioTowerAliasesRespectAudioExclusion() throws {
        for namespace in ["audio_tower", "model.audio_tower"] {
            let directory = try checkpoint(audioNamespace: namespace)
            defer { try? FileManager.default.removeItem(at: directory) }
            for loading in [ComponentLoading.onFirstUse, .immediate] {
                let candidate = try model()
                try loadWeights(
                    modelDirectory: directory, model: candidate, excludedComponents: [.audio],
                    componentLoading: loading)
                XCTAssertNoThrow(try hidden(candidate))
                XCTAssertThrowsError(try hidden(candidate, component: .audio)) { error in
                    guard case OnDemandComponentError.unavailable(.audio) = error else {
                        return XCTFail("Unexpected error: \(error)")
                    }
                }
            }
        }
    }

    func testAudioTowerRenamingPreservesMLXLayoutsAndPrecision() throws {
        let model = try model()
        let path = "audio_encoder.downsample.conv_in.weight"
        let tensor = try XCTUnwrap(model.parameters().flattened().first { $0.0 == path }).1
        for namespace in ["audio_tower", "model.audio_tower"] {
            let name = namespace + ".downsample.conv_in.weight"
            let checkpoint = ModelCheckpoint(
                weights: [name: tensor],
                perLayerQuantization: .init(
                    quantization: .init(groupSize: 64, bits: 4),
                    perLayerQuantization: [
                        namespace: .skip, namespace + ".downsample.conv_in": .skip,
                    ]))
            let prepared = try model.prepareCheckpoint(checkpoint)
            let renamed = try XCTUnwrap(prepared.weights[path])
            XCTAssertEqual(renamed.shape, tensor.shape)
            XCTAssertEqual(renamed.dtype, tensor.dtype)
            XCTAssertTrue(arrayEqual(renamed, tensor).item(Bool.self))
            for key in ["audio_encoder", "audio_encoder.downsample.conv_in"] {
                guard case .skip = prepared.perLayerQuantization?.perLayerQuantization[key] else {
                    return XCTFail("Audio precision must follow its renamed module")
                }
            }
            XCTAssertThrowsError(
                try model.prepareCheckpoint(.init(weights: [name: tensor, path: tensor])))
        }
    }

    func testCodecRenamingPreservesPackedWeightsAndLayerPrecision() throws {
        let model = try model()
        let checkpoint = ModelCheckpoint(
            weights: ["to_quantizer.weight": MLXArray.zeros([8, 2], dtype: .uint32)],
            perLayerQuantization: .init(
                quantization: .init(groupSize: 64, bits: 4),
                perLayerQuantization: ["to_quantizer": .skip]))
        let prepared = try model.prepareCheckpoint(checkpoint)
        XCTAssertEqual(prepared.weights["audio_tokenizer.to_quantizer.weight"]?.dtype, .uint32)
        guard
            case .skip = prepared.perLayerQuantization?.perLayerQuantization[
                "audio_tokenizer.to_quantizer"]
        else {
            return XCTFail("Codec precision must follow its renamed module")
        }
    }

    func testSessionLoadsComponentsInBackgroundAndReloadsEvictedCodec() async throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try model()
        try await loadWeights(modelDirectory: directory, model: model)
        let observer = LoadObserver()
        for holder in model.onDemandComponents {
            let component = holder.component
            holder.setSource(
                .init(
                    urls: [
                        directory.appending(path: "model.safetensors"),
                        directory.appending(path: "audio_tokenizer/model.safetensors"),
                    ],
                    namespaces: model.modelComponents[component]!.flatMap(\.namespaces),
                    perLayerQuantization: nil,
                    prepare: { [weak model] checkpoint in
                        observer.record(component)
                        return try XCTUnwrap(model).prepareCheckpoint(checkpoint)
                    }))
        }
        let container = ModelContainer(
            context: ModelContext(
                configuration: .init(directory: directory), model: model,
                processor: MediaProcessor(), tokenizer: TestInputProcessor().tokenizer))
        let session = try await LFM3OmniSession(container)
        XCTAssertEqual(observer.snapshot.0, [.speech: 1])
        let original = try await container.perform { context in
            WeakCodec(try XCTUnwrap(context.model as? LFM3Omni).speech().codec)
        }
        XCTAssertNotNil(original.value)
        do {
            _ = try await session.respond(
                to: .init(
                    prompt: "test", tools: [["type": "function", "function": ["name": "test"]]]))
            XCTFail("Expected unsupported tools to be rejected")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("use ChatSession for tool calls"))
        }
        XCTAssertEqual(observer.snapshot.0, [.speech: 1])
        let response = try await session.respond(
            to: .init(prompt: "test"), parameters: .init(mode: .text, maxSteps: 1))
        XCTAssertTrue(response.audio.isEmpty)
        XCTAssertEqual(response.stopReason, .length)
        XCTAssertEqual(observer.snapshot.0, [.speech: 1, .vision: 1, .audio: 1])
        let evicted = await container.evict([.speech, .vision, .audio])
        XCTAssertEqual(evicted, [.speech, .vision, .audio])
        XCTAssertNil(original.value)
        let codes = [[0, 0], [1, 1]]
        let decoded = try await session.decodeAudio(codes)
        XCTAssertFalse(decoded.isEmpty)
        XCTAssertTrue(decoded.allSatisfy(\.isFinite))
        XCTAssertEqual(observer.snapshot.0, [.speech: 2, .vision: 1, .audio: 1])
        _ = await container.evict([.speech])
        let encoded = try await session.encodeAudio(Array(repeating: 0, count: 32))
        XCTAssertFalse(encoded.isEmpty)
        XCTAssertEqual(observer.snapshot.0, [.speech: 3, .vision: 1, .audio: 1])
        _ = await container.evict([.speech])
        _ = try await session.respond(
            to: .init(prompt: "test", tools: []), parameters: .init(mode: .text, maxSteps: 1))
        XCTAssertEqual(observer.snapshot.0, [.speech: 4, .vision: 2, .audio: 2])
        XCTAssertTrue(observer.snapshot.1, "Checkpoint preparation must run outside Swift tasks")
    }

    func testSessionValidatesTheBundledCodecConfiguration() async throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try model()
        try await loadWeights(modelDirectory: directory, model: model)
        let processor = TestInputProcessor()
        let container = ModelContainer(
            context: ModelContext(
                configuration: .init(directory: directory), model: model,
                processor: processor, tokenizer: processor.tokenizer))
        _ = try await LFM3OmniSession(container)
        let url = directory.appending(path: "audio_tokenizer/config.json")
        var json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        json["stft_hop_length"] = try model.speech().codec.config.hopSize + 1
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        do {
            _ = try await LFM3OmniSession(container)
            XCTFail("Expected mismatched codec configuration to be rejected")
        } catch {
            XCTAssertTrue(
                error.localizedDescription.contains("Unsupported LiquidCodec configuration"))
        }
    }

    func testTextAndAudioDoNotReadMissingSpeechWeightsAndFailedLoadCanRetry() throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let mainURL = directory.appending(path: "model.safetensors")
        let weights = try MLX.loadArrays(url: mainURL)
        eval(Array(weights.values))
        try MLX.save(
            arrays: weights.filter {
                !$0.key.hasPrefix("depth_decoder.") && !$0.key.hasPrefix("codebook_embedding.")
            }, url: mainURL)
        let model = try model()
        try loadWeights(modelDirectory: directory, model: model)
        _ = try hidden(model, component: .audio)
        XCTAssertThrowsError(try model.speech())
        XCTAssertFalse(model.onDemandComponents.first { $0.component == .speech }!.isLoaded)
        try MLX.save(arrays: weights, url: mainURL)
        XCTAssertNoThrow(try model.speech())
    }
}
