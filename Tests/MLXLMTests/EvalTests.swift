// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import MLXScriptedLM
import XCTest

public class EvalTests: XCTestCase {

    private enum TestKVCacheMode: String {
        case fp16
        case affine4
        case varianceNormalized4Value2

        var parameters: GenerateParameters {
            switch self {
            case .fp16:
                GenerateParameters(temperature: 0)
            case .affine4:
                GenerateParameters(
                    kvBits: 4,
                    kvGroupSize: 32,
                    quantizedKVStart: 0,
                    temperature: 0)
            case .varianceNormalized4Value2:
                // Prefer typed configuration once rebased on main's cache plan API.
                GenerateParameters(
                    kvCache: .init(
                        strategy: .varianceNormalized(
                            try! .init(
                                keyBits: 4, valueBits: 2, tileSize: 32, sinkhornIterations: 4)),
                        compatibility: .allowPartial),
                    temperature: 0)
            }
        }
    }

    private struct DecodeResult {
        var tokens: [Int]
        var cacheBytes: Int
        var elapsed: TimeInterval

        var tokensPerSecond: Double {
            Double(tokens.count) / elapsed
        }
    }

    private func makeQualityGateLlamaModel(seed: UInt64 = 11) -> LlamaModel {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let config = LlamaConfiguration(
                hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 2,
                rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 1)
            let model = LlamaModel(config)
            eval(model)
            return model
        }
    }

    private func applyDynamicKVQuantization(cache: inout [KVCache], mode: TestKVCacheMode) throws {
        if let configuration = mode.parameters.kvCache {
            _ = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)
            return
        }
        maybeQuantizeKVCache(
            cache: &cache,
            kvBits: mode.parameters.kvBits,
            kvGroupSize: mode.parameters.kvGroupSize,
            quantizedKVStart: mode.parameters.quantizedKVStart,
            kvScheme: mode.parameters.kvScheme)
    }

    private func cacheBytes(_ cache: [KVCache]) -> Int {
        let arrays = cache.flatMap { $0.state }
        if !arrays.isEmpty {
            eval(arrays)
        }
        return arrays.reduce(0) { $0 + $1.nbytes }
    }

    private func nextToken(
        model: LlamaModel,
        token: Int,
        cache: [KVCache]
    ) -> Int {
        let input = MLXArray([token])[.newAxis, .ellipsis]
        let logits = model.callAsFunction(input, cache: cache)
        let next = argMax(logits[0..., -1, 0...], axis: -1)
        eval(next)
        return next.item(Int.self)
    }

    private func generateTokens(
        model: LlamaModel,
        prompt: [Int],
        maxTokens: Int,
        mode: TestKVCacheMode
    ) throws -> DecodeResult {
        var cache = try model.newCache(parameters: nil)
        let start = Date.timeIntervalSinceReferenceDate
        let promptLogits = model.callAsFunction(MLXArray(prompt)[.newAxis, .ellipsis], cache: cache)
        eval(promptLogits)
        try applyDynamicKVQuantization(cache: &cache, mode: mode)

        var previous = argMax(promptLogits[0..., -1, 0...], axis: -1).item(Int.self)
        var generated: [Int] = []
        generated.reserveCapacity(maxTokens)

        for _ in 0 ..< maxTokens {
            generated.append(previous)
            previous = nextToken(model: model, token: previous, cache: cache)
            try applyDynamicKVQuantization(cache: &cache, mode: mode)
        }

        return DecodeResult(
            tokens: generated,
            cacheBytes: cacheBytes(cache),
            elapsed: Date.timeIntervalSinceReferenceDate - start)
    }

    private func autoregressiveCrossEntropy(
        model: LlamaModel,
        sequence: [Int],
        mode: TestKVCacheMode
    ) throws -> Float {
        precondition(sequence.count > 1)
        var cache = try model.newCache(parameters: nil)
        var loss: Float = 0

        for i in 0 ..< sequence.count - 1 {
            let input = MLXArray([sequence[i]])[.newAxis, .ellipsis]
            let target = MLXArray([sequence[i + 1]])[.newAxis, .ellipsis]
            let logits = model.callAsFunction(input, cache: cache)
            let tokenLoss = mean(crossEntropy(logits: logits, targets: target))
            eval(tokenLoss)
            loss += tokenLoss.item(Float.self)
            try applyDynamicKVQuantization(cache: &cache, mode: mode)
        }

        return loss / Float(sequence.count - 1)
    }

    private func tokenAgreement(_ lhs: [Int], _ rhs: [Int]) -> Float {
        precondition(lhs.count == rhs.count)
        let matches = zip(lhs, rhs).filter { $0 == $1 }.count
        return Float(matches) / Float(lhs.count)
    }

    private func firstTokenMismatch(_ lhs: [Int], _ rhs: [Int]) -> String {
        for (index, pair) in zip(lhs, rhs).enumerated() where pair.0 != pair.1 {
            return "index \(index): \(pair.0) != \(pair.1)"
        }
        return "none"
    }

    func testLlamaEval() throws {
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 16, intermediateSize: 512, attentionHeads: 32,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 8)
        let model = LlamaModel(config)
        quantize(model: model, groupSize: 64, bits: 4)

        let input = MLXArray([1, 2, 3, 4, 5])[.newAxis, .ellipsis]
        let output = model.callAsFunction(input, cache: nil)

        XCTAssertEqual(output.shape, [1, 5, 100])
    }

    func testTokenIteratorReportsChosenAndTopLogProbabilities() throws {
        let model = makeQualityGateLlamaModel()
        var iterator = try TokenIterator(
            input: LMInput(text: .init(tokens: MLXArray([1, 2, 3]))),
            model: model,
            parameters: .init(maxTokens: 2, temperature: 0, logProbabilities: 3))

        let token = try XCTUnwrap(iterator.next())
        let deferred = try XCTUnwrap(iterator.lastLogProbabilities)
        let probabilities = deferred.materialize()

        XCTAssertEqual(probabilities.chosen.token, token)
        XCTAssertEqual(probabilities.topLogProbabilities.count, 3)
        XCTAssertEqual(probabilities.topLogProbabilities.first?.token, token)
        XCTAssertLessThanOrEqual(probabilities.chosen.logProbability, 0)
        for (first, second) in zip(
            probabilities.topLogProbabilities,
            probabilities.topLogProbabilities.dropFirst()
        ) {
            XCTAssertGreaterThanOrEqual(first.logProbability, second.logProbability)
        }

        // Deferred values keep describing their token after the iterator moves on.
        XCTAssertNotNil(iterator.next())
        XCTAssertEqual(deferred.materialize(), probabilities)
    }

    func testLogProbabilitiesMatchProcessedLogitsBeforeSamplingFilters() throws {
        let model = makeQualityGateLlamaModel()
        let parameters = GenerateParameters(
            maxTokens: 3, temperature: 0.6, topK: 1, logProbabilities: 100,
            repetitionPenalty: 1.3, presencePenalty: 1.2, seed: 42)
        let prompt = MLXArray([1, 2, 3])
        var iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, parameters: parameters)
        let cache = try model.newCache(parameters: parameters)
        var processor = parameters.processor()
        processor?.prompt(prompt)
        var previous = prompt

        for _ in 0 ..< 3 {
            let logits = model(previous[.newAxis, .ellipsis], cache: cache)[0..., -1, 0...]
            let expected = logSoftmax(processor?.process(logits: logits) ?? logits).asArray(
                Float.self)
            let token = try XCTUnwrap(iterator.next())
            let values = try XCTUnwrap(iterator.lastLogProbabilities).materialize()

            XCTAssertEqual(values.chosen.token, token)
            XCTAssertEqual(values.chosen.logProbability, expected[token], accuracy: 2e-5)
            XCTAssertEqual(Set(values.topLogProbabilities.map(\.token)), Set(0 ..< 100))
            for candidate in values.topLogProbabilities {
                XCTAssertEqual(candidate.logProbability, expected[candidate.token], accuracy: 2e-5)
            }
            XCTAssertEqual(
                values.topLogProbabilities.reduce(0) { $0 + exp(Double($1.logProbability)) },
                1, accuracy: 2e-5)
            let expectedEntropy = -expected.reduce(0) { $0 + exp(Double($1)) * Double($1) }
            XCTAssertEqual(Double(try XCTUnwrap(values.entropy)), expectedEntropy, accuracy: 1e-4)

            previous = MLXArray([token])
            processor?.didSample(token: previous)
        }
    }

    func testModelLogProbabilitiesIgnoreTheLogitProcessors() throws {
        let model = makeQualityGateLlamaModel()
        var parameters = GenerateParameters(
            maxTokens: 3, temperature: 0.6, topK: 1, logProbabilities: 100,
            repetitionPenalty: 1.3, presencePenalty: 1.2, seed: 42)
        let prompt = MLXArray([1, 2, 3])
        var processed = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, parameters: parameters)
        parameters.logProbabilitySource = .model
        var iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, parameters: parameters)
        let cache = try model.newCache(parameters: parameters)
        var previous = prompt

        for _ in 0 ..< 3 {
            let logits = model(previous[.newAxis, .ellipsis], cache: cache)[0..., -1, 0...]
            let expected = logSoftmax(logits).asArray(Float.self)
            let token = try XCTUnwrap(iterator.next())
            let values = try XCTUnwrap(iterator.lastLogProbabilities).materialize()

            XCTAssertEqual(processed.next(), token)
            XCTAssertNotEqual(processed.lastLogProbabilities?.materialize(), values)
            XCTAssertEqual(values.chosen.token, token)
            XCTAssertEqual(values.chosen.logProbability, expected[token], accuracy: 2e-5)
            for candidate in values.topLogProbabilities {
                XCTAssertEqual(candidate.logProbability, expected[candidate.token], accuracy: 2e-5)
            }
            let expectedEntropy = -expected.reduce(0) { $0 + exp(Double($1)) * Double($1) }
            XCTAssertEqual(Double(try XCTUnwrap(values.entropy)), expectedEntropy, accuracy: 1e-4)

            previous = MLXArray([token])
        }
    }

    /// Masks the first 50 tokens, either in place or into a new array.
    private struct MaskLowTokens: LogitProcessor {
        let inPlace: Bool

        func prompt(_ prompt: MLXArray) {}
        func didSample(token: MLXArray) {}
        func process(logits: MLXArray) -> MLXArray {
            guard inPlace else {
                let ids = MLXArray(Int32(0) ..< Int32(logits.dim(-1)))
                return which(ids .< 50, MLXArray(-Float.infinity), logits)
            }
            logits[0..., ..<50] = MLXArray(-Float.infinity)
            return logits
        }
    }

    func testModelLogProbabilitiesIgnoreAProcessorThatEditsItsInput() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = makeQualityGateLlamaModel()
            let prompt = LMInput(tokens: MLXArray([1, 2, 3]))
            let parameters = GenerateParameters(
                maxTokens: 6, temperature: 0, logProbabilities: 5, logProbabilitySource: .model)

            func run(
                inPlace: Bool, speculative: Bool, prefillLogits: Bool = false
            ) throws -> [GenerateTokenLogProbabilities] {
                let components = GenerationComponents(logitProcessorFactory: {
                    MaskLowTokens(inPlace: inPlace)
                })
                var iterator: any TokenIteratorProtocol =
                    speculative
                    ? try SpeculativeTokenIterator(
                        input: prompt,
                        mainModel: prefillLogits ? LogitsPrefillModel(model) : model,
                        draftModel: model,
                        parameters: parameters, numDraftTokens: 3, components: components)
                    : try TokenIterator(
                        input: prompt, model: model, parameters: parameters,
                        components: components)
                var values = [GenerateTokenLogProbabilities]()
                while let token = iterator.next() {
                    let reported = try XCTUnwrap(iterator.lastLogProbabilities).materialize()
                    XCTAssertEqual(reported.chosen.token, token)
                    XCTAssertGreaterThanOrEqual(token, 50)
                    values.append(reported)
                }
                return values
            }

            for (speculative, prefillLogits) in [(false, false), (true, false), (true, true)] {
                let expected = try run(
                    inPlace: false, speculative: speculative, prefillLogits: prefillLogits)
                let actual = try run(
                    inPlace: true, speculative: speculative, prefillLogits: prefillLogits)
                XCTAssertEqual(actual.count, expected.count)
                for (a, e) in zip(actual, expected) {
                    XCTAssertEqual(a.chosen.token, e.chosen.token)
                    XCTAssertEqual(a.chosen.logProbability, e.chosen.logProbability, accuracy: 1e-5)
                    XCTAssertEqual(
                        a.topLogProbabilities.map(\.token), e.topLogProbabilities.map(\.token))
                }
                // The model's distribution keeps the masked tokens.
                XCTAssertTrue(
                    expected.contains { $0.topLogProbabilities.contains { $0.token < 50 } })
            }
        }
    }

    /// Prefills the whole prompt and returns its logits, as a vision model does, so the first
    /// token comes from `prepare`.
    private final class LogitsPrefillModel: Module, LanguageModel {
        let base: any LanguageModel

        init(_ base: any LanguageModel) {
            self.base = base
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
            prefill: PrefillParameters
        ) throws -> PrepareResult {
            .logits(base(input.text[text: .newAxis], cache: cache, state: state))
        }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            base(input, cache: cache, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try base.newCache(parameters: parameters)
        }
    }

    /// Adds the same value to every logit, which leaves the distribution unchanged.
    private struct Shift: LogitProcessor {
        let value: Float

        func prompt(_ prompt: MLXArray) {}
        func didSample(token: MLXArray) {}
        func process(logits: MLXArray) -> MLXArray { logits + value }
    }

    /// float16 logits are normalized in float32: a uniform distribution over a large vocabulary
    /// reports the largest possible entropy, whatever the common logit value.
    func testFloat16LogProbabilitiesAreNormalizedInFloat32() throws {
        let vocabulary = 151_936
        let model = LlamaModel(
            LlamaConfiguration(
                hiddenSize: 16, hiddenLayers: 1, intermediateSize: 32, attentionHeads: 2,
                rmsNormEps: 1e-5, vocabularySize: vocabulary, kvHeads: 1))
        model.update(
            parameters: model.parameters().mapValues { MLXArray.zeros($0.shape, dtype: .float16) })
        eval(model)

        for shift in [Float(0), 16, 128] {
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray([1, 2, 3])), model: model,
                parameters: .init(maxTokens: 1, temperature: 0, logProbabilities: 1),
                components: .init(logitProcessorFactory: { Shift(value: shift) }))
            XCTAssertNotNil(iterator.next())
            let values = try XCTUnwrap(iterator.lastLogProbabilities).materialize()
            let uniform = -log(Double(vocabulary))
            XCTAssertEqual(Double(values.chosen.logProbability), uniform, accuracy: 1e-4)
            XCTAssertEqual(
                Double(try XCTUnwrap(values.entropy)), -uniform, accuracy: 1e-3,
                "shift \(shift)")
        }

        // Filtered sampling reads the same normalized values, so a seeded float16 run samples
        // the same tokens with and without reported log probabilities.
        let sampling = makeQualityGateLlamaModel()
        sampling.update(parameters: sampling.parameters().mapValues { $0.asType(.float16) })
        eval(sampling)
        func tokens(logProbabilities: Int?) throws -> [Int] {
            let iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray([1, 2, 3])), model: sampling,
                parameters: .init(
                    maxTokens: 16, temperature: 0.8, topP: 0.9,
                    logProbabilities: logProbabilities, seed: 7))
            return Array(iterator)
        }
        XCTAssertEqual(try tokens(logProbabilities: 5), try tokens(logProbabilities: nil))
    }

    func testEntropyCoversTheWholeVocabularyAndSkipsMaskedTokens() throws {
        // Six candidates hold half the probability and 50 tokens share the rest. The other
        // 44 tokens are masked, as a grammar would mask them.
        struct FixedDistribution: LogitProcessor {
            static let probabilities: [Float] =
                [0.3] + Array(repeating: 0.04, count: 5) + Array(repeating: 0.01, count: 50)

            func prompt(_ prompt: MLXArray) {}
            func didSample(token: MLXArray) {}
            func process(logits: MLXArray) -> MLXArray {
                let masked = Array(
                    repeating: -Float.infinity, count: 100 - Self.probabilities.count)
                return MLXArray(Self.probabilities.map { log($0) } + masked)[.newAxis, 0...]
            }
        }
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([1, 2, 3])), model: makeQualityGateLlamaModel(),
            parameters: .init(maxTokens: 1, temperature: 0, logProbabilities: 6),
            components: .init(logitProcessorFactory: { FixedDistribution() }))

        XCTAssertEqual(iterator.next(), 0)
        let values = try XCTUnwrap(iterator.lastLogProbabilities).materialize()

        let expected = -FixedDistribution.probabilities.reduce(0) {
            $0 + Double($1) * log(Double($1))
        }
        XCTAssertEqual(Double(try XCTUnwrap(values.entropy)), expected, accuracy: 1e-4)
        XCTAssertEqual(values.topLogProbabilities.count, 6)
    }

    func testSpeculativeLogProbabilitiesMatchTheMainModelDecodingAlone() throws {
        // Two decodes of the same model are compared value for value and by top-k order, which
        // TF32 matmuls (neural accelerators) perturb by up to ~3e-3 and reorder near-ties. CPU
        // pins IEEE FP32; see MatmulPrecision.
        try Device.withDefaultDevice(.cpu) {
            try speculativeLogProbabilitiesMatchTheMainModelDecodingAlone()
        }
    }

    private func speculativeLogProbabilitiesMatchTheMainModelDecodingAlone() throws {
        let main = makeQualityGateLlamaModel()
        let stranger = makeQualityGateLlamaModel(seed: 19)
        let prompt = LMInput(tokens: MLXArray([1, 2, 3]))

        let runs: [(draft: LlamaModel, repetitionPenalty: Float?, source: LogProbabilitySource)] = [
            (main, nil, .processed), (stranger, nil, .processed), (stranger, 1.3, .processed),
            (stranger, 1.3, .model),
        ]
        for (draft, repetitionPenalty, source) in runs {
            let parameters = GenerateParameters(
                maxTokens: 12, temperature: 0, logProbabilities: 5,
                logProbabilitySource: source, repetitionPenalty: repetitionPenalty)
            var plain = try TokenIterator(input: prompt, model: main, parameters: parameters)
            var speculative = try SpeculativeTokenIterator(
                input: prompt, mainModel: main, draftModel: draft,
                parameters: parameters, numDraftTokens: 3)

            while let token = plain.next() {
                let expected = try XCTUnwrap(plain.lastLogProbabilities).materialize()
                XCTAssertEqual(speculative.next(), token)
                let actual = try XCTUnwrap(speculative.lastLogProbabilities).materialize()

                XCTAssertEqual(actual.chosen.token, token)
                XCTAssertEqual(
                    actual.chosen.logProbability, expected.chosen.logProbability, accuracy: 1e-4)
                XCTAssertEqual(
                    actual.topLogProbabilities.map(\.token),
                    expected.topLogProbabilities.map(\.token))
                for (a, e) in zip(actual.topLogProbabilities, expected.topLogProbabilities) {
                    XCTAssertEqual(a.logProbability, e.logProbability, accuracy: 1e-4)
                }
                XCTAssertEqual(
                    try XCTUnwrap(actual.entropy), try XCTUnwrap(expected.entropy), accuracy: 1e-4)
            }
            XCTAssertNil(speculative.next())

            let telemetry = try XCTUnwrap(speculative.speculativeDecodingTelemetry)
            if draft === main {
                XCTAssertEqual(telemetry.acceptedDraftTokenCount, telemetry.draftTokenCount)
            } else {
                XCTAssertGreaterThan(telemetry.acceptedDraftTokenCount, 0)
                XCTAssertLessThan(telemetry.acceptedDraftTokenCount, telemetry.draftTokenCount)
            }
        }
    }

    func testLogProbabilityReportingPreservesSeededSampling() throws {
        let model = makeQualityGateLlamaModel()
        let input = LMInput(text: .init(tokens: MLXArray([1, 2, 3])))

        func generate(_ parameters: GenerateParameters, logProbabilities: Int?) throws -> [Int] {
            var parameters = parameters
            parameters.logProbabilities = logProbabilities
            var iterator = try TokenIterator(
                input: input,
                model: model,
                parameters: parameters)
            var tokens: [Int] = []
            while let token = iterator.next() {
                tokens.append(token)
                if logProbabilities == nil { XCTAssertNil(iterator.lastLogProbabilities) }
            }
            return tokens
        }

        for parameters in [
            GenerateParameters(maxTokens: 16, temperature: 0, seed: 42),
            GenerateParameters(maxTokens: 16, temperature: 0.6, seed: 42),
            GenerateParameters(
                maxTokens: 16, temperature: 0.6, topP: 0.8, topK: 5, minP: 0.02, seed: 42),
        ] {
            XCTAssertEqual(
                try generate(parameters, logProbabilities: nil),
                try generate(parameters, logProbabilities: 5))
        }
    }

    func testLlamaVarianceNormalizedKVCacheGenerationPath() throws {
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 2,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 1)
        let model = LlamaModel(config)
        let parameters = GenerateParameters(
            kvCache: .init(
                strategy: .varianceNormalized(
                    try .init(keyBits: 4, valueBits: 4, tileSize: 32, sinkhornIterations: 4)),
                compatibility: .allowPartial),
            temperature: 0)

        var cache = try model.newCache(parameters: parameters)
        // Llama declares its head dimension, so the cache starts variance-normalized.
        XCTAssertTrue(cache.allSatisfy { $0 is VarianceNormalizedKVCache })

        let prompt = MLXArray([1, 2, 3, 4])[.newAxis, .ellipsis]
        let output = model.callAsFunction(prompt, cache: cache)
        eval(output)
        XCTAssertEqual(output.shape, [1, 4, 100])

        let configuration = try XCTUnwrap(parameters.kvCache)
        let result = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)
        XCTAssertEqual(result.convertedLayerCount, 0)
        XCTAssertEqual(result.alreadyCompatibleLayerCount, 2)
        XCTAssertTrue(cache.allSatisfy { $0 is VarianceNormalizedKVCache })

        let next = MLXArray([5])[.newAxis, .ellipsis]
        let nextOutput = model.callAsFunction(next, cache: cache)
        eval(nextOutput)
        XCTAssertEqual(nextOutput.shape, [1, 1, 100])
    }

    func testLlamaVarianceNormalizedKVCacheAutoregressivePerplexityTracksBaselines() throws {
        let model = makeQualityGateLlamaModel()
        let sequence = (0 ..< 128).map { (($0 * 37 + 11) % 99) + 1 }

        let fp16Loss = try autoregressiveCrossEntropy(model: model, sequence: sequence, mode: .fp16)
        let affineLoss = try autoregressiveCrossEntropy(
            model: model, sequence: sequence, mode: .affine4)
        let varianceNormalizedLoss = try autoregressiveCrossEntropy(
            model: model, sequence: sequence, mode: .varianceNormalized4Value2)

        let affineDrift = abs(affineLoss - fp16Loss)
        let varianceNormalizedDrift = abs(varianceNormalizedLoss - fp16Loss)
        print(
            "KV perplexity gate: fp16=\(fp16Loss), affine4=\(affineLoss), "
                + "varianceNormalized4/value2=\(varianceNormalizedLoss)"
        )

        XCTAssertLessThan(affineDrift, 0.20)
        XCTAssertLessThan(varianceNormalizedDrift, 0.20)
    }

    func testLlamaVarianceNormalizedKVCacheGreedyDecodeTracksFP16ForOneHundredTokens() throws {
        let model = makeQualityGateLlamaModel()
        let prompt = [1, 7, 13, 29, 31, 43, 59, 61]
        let fp16 = try generateTokens(model: model, prompt: prompt, maxTokens: 100, mode: .fp16)
        let affine = try generateTokens(
            model: model, prompt: prompt, maxTokens: 100, mode: .affine4)
        let varianceNormalized = try generateTokens(
            model: model, prompt: prompt, maxTokens: 100, mode: .varianceNormalized4Value2)

        let affineAgreement = tokenAgreement(affine.tokens, fp16.tokens)
        let varianceNormalizedAgreement = tokenAgreement(varianceNormalized.tokens, fp16.tokens)
        print(
            "KV token agreement: affine4=\(affineAgreement) "
                + "(first mismatch: \(firstTokenMismatch(affine.tokens, fp16.tokens))), "
                + "varianceNormalized4/value2=\(varianceNormalizedAgreement) "
                + "(first mismatch: \(firstTokenMismatch(varianceNormalized.tokens, fp16.tokens)))"
        )

        XCTAssertGreaterThanOrEqual(affineAgreement, 0.95)
        XCTAssertGreaterThanOrEqual(varianceNormalizedAgreement, 0.95)
    }

    func testLlamaVarianceNormalizedKVCacheAppleSiliconDecodePerformanceSmoke() throws {
        #if os(macOS) && arch(arm64)
        let model = makeQualityGateLlamaModel()
        let prompt = [3, 5, 8, 13, 21, 34, 55, 89]

        _ = try generateTokens(model: model, prompt: prompt, maxTokens: 16, mode: .fp16)
        _ = try generateTokens(model: model, prompt: prompt, maxTokens: 16, mode: .affine4)
        _ = try generateTokens(
            model: model, prompt: prompt, maxTokens: 16, mode: .varianceNormalized4Value2)

        let fp16 = try generateTokens(model: model, prompt: prompt, maxTokens: 96, mode: .fp16)
        let affine = try generateTokens(model: model, prompt: prompt, maxTokens: 96, mode: .affine4)
        let varianceNormalized = try generateTokens(
            model: model, prompt: prompt, maxTokens: 96, mode: .varianceNormalized4Value2)

        print(
            "KV decode smoke: fp16=\(fp16.tokensPerSecond) tok/s "
                + "(\(fp16.cacheBytes) bytes), affine4=\(affine.tokensPerSecond) tok/s "
                + "(\(affine.cacheBytes) bytes), varianceNormalized4/value2="
                + "\(varianceNormalized.tokensPerSecond) tok/s "
                + "(\(varianceNormalized.cacheBytes) bytes)"
        )

        XCTAssertGreaterThan(fp16.tokensPerSecond, 0)
        XCTAssertGreaterThan(affine.tokensPerSecond, 0)
        XCTAssertGreaterThan(varianceNormalized.tokensPerSecond, 0)
        XCTAssertLessThan(affine.cacheBytes, fp16.cacheBytes)
        XCTAssertLessThan(varianceNormalized.cacheBytes, fp16.cacheBytes)

        // This is a smoke threshold for Apple Silicon CI variance, not a benchmark claim.
        XCTAssertLessThan(varianceNormalized.elapsed, fp16.elapsed * 10)
        XCTAssertLessThan(varianceNormalized.elapsed, affine.elapsed * 10)
        #else
        throw XCTSkip("Apple Silicon decode performance smoke test requires arm64 macOS.")
        #endif
    }

    func testVarianceNormalizedKVCache32KIngestAndDecodePeakMetalMemorySmoke() throws {
        #if os(macOS) && arch(arm64)
        let tokenCount = 32_768
        let cache = VarianceNormalizedKVCache(
            tileSize: 128, keyBits: 4, valueBits: 2, sinkhornIterations: 8)
        // Qwen3-4B-like grouped-query attention exercises the bounded four-KV-head
        // normalization batches instead of measuring only the unsplit four-head path.
        let queries = MLXRandom.normal([1, 32, 1, 128]).asType(.float16)
        let keys = MLXRandom.normal([1, 8, tokenCount, 128]).asType(.float16)
        let values = MLXRandom.normal([1, 8, tokenCount, 128]).asType(.float16)
        eval(queries, keys, values)
        Memory.clearCache()
        let baselineActiveMemory = Memory.activeMemory
        Memory.peakMemory = 0

        let start = Date.timeIntervalSinceReferenceDate
        let output = cache.updateAndAttend(
            queries: queries,
            keys: keys,
            values: values,
            scale: 1 / sqrt(Float(128)))
        eval(output)
        let elapsed = Date.timeIntervalSinceReferenceDate - start
        let peakWorkspaceBytes = max(0, Memory.peakMemory - baselineActiveMemory)
        let rawKVBytes = keys.nbytes + values.nbytes
        let compactBytes = cache.state.reduce(0) { $0 + $1.nbytes }

        func decodeStep() -> TimeInterval {
            let query = MLXRandom.normal([1, 32, 1, 128]).asType(.float16)
            let key = MLXRandom.normal([1, 8, 1, 128]).asType(.float16)
            let value = MLXRandom.normal([1, 8, 1, 128]).asType(.float16)
            eval(query, key, value)
            let start = Date.timeIntervalSinceReferenceDate
            let output = cache.updateAndAttend(
                queries: query, keys: key, values: value, scale: 1 / sqrt(Float(128)))
            eval(output)
            return Date.timeIntervalSinceReferenceDate - start
        }
        // A step that first uses a kernel variant also builds its Metal pipeline, about 0.2 s
        // on a cold shader cache. Assert on the fastest step, which times only the decode.
        let decodeTimes = (0 ..< 8).map { _ in decodeStep() }
        let decodeElapsed = decodeTimes.min()!

        print(
            "KVarN 32K ingest/decode smoke: elapsed=\(elapsed)s, raw=\(rawKVBytes) bytes, "
                + "compact=\(compactBytes) bytes, peak workspace=\(peakWorkspaceBytes) bytes, "
                + "one-layer decode=\(decodeTimes)s")

        XCTAssertEqual(output.shape, [1, 32, 1, 128])
        XCTAssertLessThan(compactBytes, rawKVBytes)
        // A regression guard against retaining prompt-sized geometric spare capacity or an
        // unbounded normalization graph. This is deliberately loose for different Apple GPUs.
        XCTAssertLessThan(peakWorkspaceBytes, 768 * 1_024 * 1_024)
        XCTAssertLessThan(decodeElapsed, 0.25)
        #else
        throw XCTSkip("Metal memory instrumentation requires arm64 macOS.")
        #endif
    }

    func testLlamaLora() throws {
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 16, intermediateSize: 512, attentionHeads: 32,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 8)
        let model = LlamaModel(config)
        quantize(model: model, groupSize: 64, bits: 4)

        let optimizer = Adam(learningRate: 1e-5)

        let train = ["the quick brown fox", "jumps over the", "lazy sleeping dog"]
        let valid = ["a cat sat", "on the mat", "in the sun"]

        let tokenizer = PseudoWordTokenizer()
        let parameters = LoRATrain.Parameters(iterations: 5)

        try LoRATrain.train(
            model: model, train: train, validate: valid, optimizer: optimizer,
            tokenizer: tokenizer,
            parameters: parameters
        ) { progress in
            print(progress)
            return .more
        }

        let input = MLXArray([1, 2, 3, 4, 5])[.newAxis, .ellipsis]
        let output = model.callAsFunction(input, cache: nil)

        XCTAssertEqual(output.shape, [1, 5, 100])
    }

    func testConcurrentEvaluation() async throws {
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 4, intermediateSize: 128, attentionHeads: 8,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 4)
        let model = LlamaModel(config)
        quantize(model: model, groupSize: 64, bits: 4)

        // Force evaluation of all model weights before concurrent usage
        // This ensures all weight promises are realized and avoids race conditions
        eval(model)

        let processor = TestInputProcessor()
        let container = ModelContainer(
            context: .init(
                configuration: processor.configuration, model: model, processor: processor,
                tokenizer: processor.tokenizer))

        let numTasks = 3
        let shapes = await withTaskGroup(of: [Int].self) { group in
            var allResults: [[Int]] = []

            for taskId in 0 ..< numTasks {
                group.addTask {
                    await container.perform { context in
                        let input = MLXArray([
                            1 + taskId, 2 + taskId, 3 + taskId, 4 + taskId, 5 + taskId,
                        ])[.newAxis, .ellipsis]

                        let output = context.model.callAsFunction(input, cache: nil)
                        eval(output)

                        return output.shape
                    }
                }
            }

            for await result in group {
                allResults.append(result)
            }

            return allResults
        }

        XCTAssertEqual(shapes.count, numTasks)

        for result in shapes {
            XCTAssertEqual(result, [1, 5, 100])
        }
    }

    func testConcurrentSampling() async throws {
        let vocabSize = 100

        let numSamplers = 4
        let results = try await withThrowingTaskGroup(of: Int.self) { group in
            var samplerResults: [Int] = []

            for samplerId in 0 ..< numSamplers {
                group.addTask {
                    let logits = MLXRandom.normal([1, vocabSize])
                    return withRandomState(MLXRandom.RandomState(seed: UInt64(samplerId))) {
                        if samplerId % 2 == 0 {
                            return categorical(logits).item(Int.self)
                        } else {
                            return logits.argMax(axis: -1).item(Int.self)
                        }
                    }
                }
            }

            for try await result in group {
                samplerResults.append(result)
            }

            return samplerResults
        }

        XCTAssertEqual(results.count, numSamplers)

        for result in results {
            XCTAssertGreaterThanOrEqual(result, 0)
            XCTAssertLessThan(result, vocabSize)
        }
    }

    func testRandomStateIsolation() async throws {
        // the logit sampler will not use shared random state
        let numSamplers = 5
        let samplesPerTask = 10

        let allResults = try await withThrowingTaskGroup(of: [Int].self) { group in
            var results: [[Int]] = []

            for samplerId in 0 ..< numSamplers {
                group.addTask {
                    let logits = MLXArray.ones([1, 50])
                    var taskResults: [Int] = []
                    let sampler = CategoricalSampler(temperature: 1.0)

                    for sampleId in 0 ..< samplesPerTask {
                        let token = withRandomState(
                            MLXRandom.RandomState(seed: UInt64(samplerId * 1000 + sampleId))
                        ) {
                            return sampler.sample(logits: logits)
                        }
                        taskResults.append(token.item(Int.self))
                    }

                    return taskResults
                }
            }

            for try await result in group {
                results.append(result)
            }

            return results
        }

        XCTAssertEqual(allResults.count, numSamplers)

        for samplerResults in allResults {
            XCTAssertEqual(samplerResults.count, samplesPerTask)
        }

        let uniqueSequences = Set(allResults.map { $0.description })
        XCTAssertGreaterThan(uniqueSequences.count, 0)
    }
}
