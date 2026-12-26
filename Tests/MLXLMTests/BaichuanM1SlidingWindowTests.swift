// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

/// Baichuan M1 mixes full attention layers with layers that see only the sliding window.
struct BaichuanM1SlidingWindowTests {

    private static func model(slidingLayers: [Int]) throws -> BaichuanM1Model {
        let json = """
            {
                "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
                "rope_theta": 10000.0, "sliding_window": 4,
                "sliding_window_layers": \(slidingLayers), "conv_window": 2,
                "rms_norm_eps": 1e-5, "tie_word_embeddings": false
            }
            """
        let model = BaichuanM1Model(
            try JSONDecoder().decode(BaichuanM1Configuration.self, from: Data(json.utf8)))
        // The convolutions of the keys and values start as zeros, which would hide the attention.
        let convolutions = model.parameters().flattened()
            .filter { $0.0.contains("conv_") }
            .map { ($0.0, MLXRandom.normal($0.1.shape)) }
        #expect(convolutions.count == 4)
        model.update(parameters: ModuleParameters.unflattened(convolutions))
        return model
    }

    @Test(arguments: [[0], [1], [0, 1], []])
    func `a prompt read in parts gives the logits of the whole prompt`(slidingLayers: [Int])
        throws
    {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try Self.model(slidingLayers: slidingLayers)
            let tokens = MLXArray((0 ..< 12).map { ($0 * 13 + 7) % 64 })[.newAxis]
            let uncached = model(tokens, cache: nil)
            let whole = model(tokens, cache: try model.newCache(parameters: nil))
            #expect(allClose(whole, uncached, atol: 1e-4).item(Bool.self))

            for part in [1, 3, 5] {
                let cache = try model.newCache(parameters: nil)
                let parts = stride(from: 0, to: 12, by: part).map {
                    model(tokens[0..., $0 ..< min($0 + part, 12)], cache: cache)
                }
                #expect(
                    allClose(concatenated(parts, axis: 1), uncached, atol: 1e-4).item(Bool.self),
                    "parts of \(part)")
            }
        }
    }

    /// A capacity below the window limits both kinds of layers.
    @Test func `a prompt read in parts matches decoding with a short cache`() throws {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try Self.model(slidingLayers: [1])
            let tokens = MLXArray((0 ..< 12).map { ($0 * 13 + 7) % 64 })[.newAxis]
            func logits(parts part: Int) throws -> MLXArray {
                let cache = try model.newCache(parameters: GenerateParameters(maxKVSize: 3))
                return concatenated(
                    stride(from: 0, to: 12, by: part).map {
                        model(tokens[0..., $0 ..< min($0 + part, 12)], cache: cache)
                    }, axis: 1)
            }
            let decoded = try logits(parts: 1)
            for part in [2, 5] {
                #expect(
                    allClose(try logits(parts: part), decoded, atol: 1e-4).item(Bool.self),
                    "parts of \(part)")
            }
        }
    }
}
