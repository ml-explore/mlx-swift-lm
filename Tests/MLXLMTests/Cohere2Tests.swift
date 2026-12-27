// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

/// Cohere2 against mlx-lm, through `Cohere2ReferenceValues` from `tools/cohere2-reference.py`:
/// 4 sliding layers and 1 full layer, 4-token window, 12-token prompt.
final class Cohere2Tests: XCTestCase {

    private func configuration(_ json: String) throws -> Cohere2Configuration {
        try JSONDecoder().decode(Cohere2Configuration.self, from: Data(json.utf8))
    }

    private func makeModel() throws -> Cohere2Model {
        let model = Cohere2Model(try configuration(Cohere2ReferenceValues.configuration))
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        XCTAssertEqual(parameters.map(\.0), Cohere2ReferenceValues.parameterNames)
        let weights = parameters.enumerated().map { i, parameter in
            let (name, value) = parameter
            let offset: Float = name.hasSuffix("norm.weight") ? 1 : 0
            let values = (0 ..< value.size).map { j in
                Float((j * j * 7 + j * (13 + 2 * i) + i * 31) % 97 - 48) / 128 + offset
            }
            return (name, MLXArray(values, value.shape))
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        return model
    }

    private func assertMatchesReference(
        _ logits: MLXArray, _ message: String = "", file: StaticString = #filePath,
        line: UInt = #line
    ) {
        assertClose(
            logits, MLXArray(Cohere2ReferenceValues.logits, logits.shape), atol: 2e-5,
            reducedAtol: 2e-5, message, file: file, line: line)
    }

    func testForwardMatchesReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let prompt = MLXArray(Cohere2ReferenceValues.prompt)[.newAxis]
            assertMatchesReference(try makeModel()(prompt, cache: nil))
        }
    }

    func testCachedForwardMatchesReferenceAtEveryChunking() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try makeModel()
            let prompt = MLXArray(Cohere2ReferenceValues.prompt)[.newAxis]
            for step in [1, 3, 5, 12] {
                let cache = try model.newCache(parameters: nil)
                let logits = stride(from: 0, to: prompt.dim(1), by: step).map { start in
                    model(prompt[0..., start ..< min(start + step, prompt.dim(1))], cache: cache)
                }
                assertMatchesReference(concatenated(logits, axis: 1), "step \(step)")
            }
        }
    }

    func testOnlySlidingLayersUseRotatingCaches() throws {
        let cache = try makeModel().newCache(parameters: nil)
        XCTAssertEqual(cache.map { $0 is RotatingKVCache }, [true, true, true, false, true])
        XCTAssertEqual(cache.map(\.maxSize), [4, 4, 4, nil, 4])
    }

    func testCompressedCacheOnFullAttention() throws {
        try Device.withDefaultDevice(.cpu) {
            MLXRandom.seed(17)
            let model = Cohere2Model(
                try configuration(
                    """
                    {"vocab_size": 16, "hidden_size": 64, "head_dim": 32, "intermediate_size": 48,
                     "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
                     "sliding_window": 4}
                    """))
            let prompt = MLXArray(Cohere2ReferenceValues.prompt)[.newAxis]
            let cache = try model.newCache(
                parameters: GenerateParameters(kvBits: 8, kvGroupSize: 32))
            XCTAssertEqual(
                cache.map { $0 is QuantizedKVCacheProtocol }, [false, false, false, true])

            let logits = [0 ..< 7, 7 ..< 11, 11 ..< 12].map {
                model(prompt[0..., $0], cache: cache)
            }
            assertClose(
                concatenated(logits, axis: 1), model(prompt, cache: nil), atol: 1e-2,
                reducedAtol: 1e-2)
            XCTAssertEqual(cache.map(\.offset), [12, 12, 12, 12])
        }
    }

    func testDefaultsMatchMLXLM() throws {
        let defaults = try configuration("{}")
        XCTAssertEqual(
            [
                defaults.hiddenSize, defaults.headDim, defaults.hiddenLayers,
                defaults.intermediateSize, defaults.attentionHeads, defaults.kvHeads,
                defaults.vocabularySize, defaults.slidingWindow, defaults.slidingWindowPattern,
            ], [4096, 128, 32, 14336, 32, 8, 256_000, 4096, 4])
        XCTAssertEqual(
            [defaults.ropeTheta, defaults.layerNormEps, defaults.logitScale],
            [50_000, 1e-5, 0.0625])
        XCTAssertFalse(defaults.attentionBias)
        XCTAssertFalse(defaults.layerNormBias)
    }

    func testSanitizeDropsTheUnusedHead() throws {
        let weights = ["model.embed_tokens.weight", "lm_head.weight", "lm_head.scales"]
        let sanitized = try makeModel().sanitize(
            weights: Dictionary(uniqueKeysWithValues: weights.map { ($0, MLXArray(0)) }))
        XCTAssertEqual(Array(sanitized.keys), ["model.embed_tokens.weight"])
    }

    func testInvalidConfigurationIsRejected() throws {
        XCTAssertNoThrow(try configuration("{}").validateModelConfiguration())
        for json in [
            #"{"hidden_size": 100}"#, #"{"num_hidden_layers": 0}"#, #"{"sliding_window": 0}"#,
            #"{"sliding_window_pattern": 0}"#, #"{"num_key_value_heads": 0}"#,
            #"{"num_key_value_heads": 3}"#, #"{"head_dim": 3, "hidden_size": 96}"#,
            #"{"vocab_size": 0}"#, #"{"hidden_size": 0, "head_dim": 0}"#,
        ] {
            XCTAssertThrowsError(try configuration(json).validateModelConfiguration(), json)
        }
    }
}
