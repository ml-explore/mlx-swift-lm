// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("EXAONE 4 sliding window")
struct Exaone4SlidingWindowTests {

    private static let length = 24
    private static var tokens: MLXArray {
        MLXArray((0 ..< length).map { Int32($0 * 7 % 32) }).reshaped(1, length)
    }

    private static func makeModel() throws -> Exaone4Model {
        let json = """
            {
              "hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
              "num_attention_heads": 4, "rms_norm_eps": 1e-5, "vocab_size": 32,
              "num_key_value_heads": 2, "max_position_embeddings": 128,
              "rope_theta": 10000.0, "head_dim": 8, "tie_word_embeddings": true,
              "sliding_window": 8, "sliding_window_pattern": "LLLG"
            }
            """
        let config = try JSONDecoder().decode(Exaone4Configuration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 4)) {
            let model = Exaone4Model(config)
            eval(model)
            return model
        }
    }

    /// The logits of the last position after the prompt was read in chunks.
    private static func lastLogits(
        _ model: Exaone4Model, chunk: Int, parameters: GenerateParameters? = nil
    ) throws -> MLXArray {
        let cache = try model.newCache(parameters: parameters)
        var logits = MLXArray(0)
        for start in stride(from: 0, to: length, by: chunk) {
            logits = model(tokens[0..., start ..< min(start + chunk, length)], cache: cache)
            eval(logits)
        }
        return logits[0, -1]
    }

    /// A single token needs no mask, so reading one at a time is the reference.
    @Test("A prompt past the window gives the same logits in any chunks", arguments: [24, 12, 5])
    func chunks(chunk: Int) throws {
        let model = try Self.makeModel()

        let expected = try Self.lastLogits(model, chunk: 1)
        let logits = try Self.lastLogits(model, chunk: chunk)

        #expect(allClose(logits, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self))
    }

    @Test("A cache shorter than the window limits a chunk as well", arguments: [12, 5])
    func shortCache(chunk: Int) throws {
        let model = try Self.makeModel()
        let parameters = GenerateParameters(maxKVSize: 3)

        let expected = try Self.lastLogits(model, chunk: 1, parameters: parameters)
        let logits = try Self.lastLogits(model, chunk: chunk, parameters: parameters)

        let difference = abs(logits - expected).max().item(Float.self)
        #expect(difference < 1e-4, "\(difference)")
    }

    @Test("The window holds without a cache")
    func withoutCache() throws {
        let model = try Self.makeModel()

        let expected = try Self.lastLogits(model, chunk: 1)
        let logits = model(Self.tokens, cache: nil)[0, -1]

        #expect(allClose(logits, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self))
    }
}
