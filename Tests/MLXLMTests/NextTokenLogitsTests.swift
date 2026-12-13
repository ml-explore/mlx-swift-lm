// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest

/// `nextTokenLogits` may project fewer prompt rows than the full forward, but the last row and
/// the cache must match it exactly.
final class NextTokenLogitsTests: XCTestCase {
    private func makeModels(tied: Bool, bits: Int?, dtype: DType = .bfloat16) throws
        -> [any LanguageModel]
    {
        let configuration = Data(
            """
            {"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,
             "num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":0.000001,
             "vocab_size":256,"max_position_embeddings":2048,
             "original_max_position_embeddings":2048,"logits_scaling":8.0,
             "attention_multiplier":0.015625,"embedding_multiplier":12.0,
             "residual_multiplier":0.22,"attention_bias":false,"mlp_bias":false,
             "tie_word_embeddings":\(tied)}
            """.utf8)
        let decoder = JSONDecoder()
        MLXRandom.seed(17)
        let models: [Module & LanguageModel] = [
            LlamaModel(try decoder.decode(LlamaConfiguration.self, from: configuration)),
            Qwen2Model(try decoder.decode(Qwen2Configuration.self, from: configuration)),
            Phi3Model(try decoder.decode(Phi3Configuration.self, from: configuration)),
            GraniteModel(try decoder.decode(GraniteConfiguration.self, from: configuration)),
        ]
        for model in models {
            if let bits {
                quantize(model: model, groupSize: 32, bits: bits)
            }
            model.apply { $0.dtype == .float32 ? $0.asType(dtype) : $0 }
            eval(model)
        }
        return models
    }

    private func input(_ count: Int, batch: Int = 1) -> LMInput.Text {
        .init(
            tokens: MLXArray((0 ..< count * batch).map { ($0 * 37 + 11) % 256 })
                .reshaped(batch, count))
    }

    private func assertEqual(
        _ actual: MLXArray, _ expected: MLXArray, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, message, file: file, line: line)
        XCTAssertEqual(actual.dtype, expected.dtype, message, file: file, line: line)
        XCTAssertTrue(
            allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self),
            "Expected exact equality: \(message)", file: file, line: line)
    }

    func testQuantizedHeadsProjectFewerRowsWithTheSameLastRowAndCache() throws {
        // The iterator hands over at most one prefill step, 512 tokens by default.
        let lengths = [1, 32, 33, 96, 97, 128, 129, 255, 256, 257, 511, 512]
        for tied in [true, false] {
            for bits in [4, 6, 8] {
                for dtype: DType in [.float32, .float16, .bfloat16] {
                    for model in try makeModels(tied: tied, bits: bits, dtype: dtype) {
                        for length in lengths {
                            try autoreleasepool {
                                let message =
                                    "\(type(of: model)) tied=\(tied) bits=\(bits) \(dtype) length=\(length)"
                                let expectedCache = try model.newCache(parameters: nil)
                                let actualCache = try model.newCache(parameters: nil)
                                let text = input(length)
                                let expected = model(text, cache: expectedCache, state: nil)
                                let actual = model.nextTokenLogits(
                                    text, cache: actualCache, state: nil)
                                XCTAssertEqual(expected.logits.dim(1), length, message)
                                if length >= 97 {
                                    XCTAssertLessThanOrEqual(actual.logits.dim(1), 96, message)
                                }
                                assertEqual(
                                    actual.logits[0..., -1, 0...], expected.logits[0..., -1, 0...],
                                    message)
                                for (a, b) in zip(actualCache, expectedCache) {
                                    XCTAssertEqual(a.offset, b.offset, message)
                                    for (x, y) in zip(a.state, b.state) {
                                        assertEqual(x, y, message)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    func testGemma4RunsTheLastTokenAloneWithTheSameLogitsAndCache() throws {
        let configuration = Data(
            """
            {"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":4,
             "intermediate_size":128,"num_attention_heads":2,"head_dim":32,"global_head_dim":32,
             "num_key_value_heads":1,"num_kv_shared_layers":2,"hidden_size_per_layer_input":8,
             "vocab_size":256,"vocab_size_per_layer_input":256,"sliding_window":8,
             "layer_types":["sliding_attention","full_attention","sliding_attention",
              "full_attention"]}
            """.utf8)
        let decoder = JSONDecoder()
        MLXRandom.seed(17)
        let models: [Module & LanguageModel] = [
            Gemma4TextModel(try decoder.decode(Gemma4TextConfiguration.self, from: configuration)),
            Gemma4Model(try decoder.decode(Gemma4Configuration.self, from: configuration)),
        ]
        func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
            abs(a - b).max().item(Float.self)
        }
        for model in models {
            eval(model)
            // Shorter than, equal to and longer than the sliding window, on an empty and a
            // warm cache.
            for prefix in [0, 6] {
                for length in [5, 8, 13] {
                    let message = "\(type(of: model)) prefix=\(prefix) length=\(length)"
                    let expectedCache = try model.newCache(parameters: nil)
                    let actualCache = try model.newCache(parameters: nil)
                    for cache in [expectedCache, actualCache] where prefix > 0 {
                        eval(model(input(prefix), cache: cache, state: nil).logits)
                    }
                    let text = input(length)
                    let expected = model(text, cache: expectedCache, state: nil).logits
                    let actual = model.nextTokenLogits(text, cache: actualCache, state: nil).logits
                    XCTAssertEqual(actual.dim(1), 1, message)
                    XCTAssertLessThanOrEqual(
                        maxAbsDiff(actual[0..., -1, 0...], expected[0..., -1, 0...]),
                        MatmulPrecision.splitTolerance, message)
                    XCTAssertEqual(actualCache.map(\.offset), expectedCache.map(\.offset), message)
                    // A longer prompt leaves the sliding cache in another layout, so compare
                    // the next step through each cache.
                    XCTAssertLessThanOrEqual(
                        maxAbsDiff(
                            model(input(1), cache: actualCache, state: nil).logits,
                            model(input(1), cache: expectedCache, state: nil).logits),
                        MatmulPrecision.splitTolerance, message)
                }
            }
            // Without a cache every row is projected as before.
            XCTAssertEqual(
                model.nextTokenLogits(input(13), cache: nil, state: nil).logits.dim(1), 13)
        }
    }

    func testUnquantizedAndBatchedForwardsKeepAllRows() throws {
        for (tied, bits, batch) in [
            (true, nil, 1), (false, nil, 1), (true, Optional(2), 1), (true, Optional(4), 2),
        ] {
            for model in try makeModels(tied: tied, bits: bits) {
                let text = input(128, batch: batch)
                let expected = model(text, cache: nil, state: nil)
                let actual = model.nextTokenLogits(text, cache: nil, state: nil)
                assertEqual(
                    actual.logits, expected.logits,
                    "\(type(of: model)) tied=\(tied) bits=\(String(describing: bits)) batch=\(batch)"
                )
            }
        }
    }
}
