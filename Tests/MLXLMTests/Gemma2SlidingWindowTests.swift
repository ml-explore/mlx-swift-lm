// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

/// The layers of Gemma 2 alternate between a sliding window and full attention, starting with the
/// window.
struct Gemma2SlidingWindowTests {

    private static func model(layers: Int) throws -> Gemma2Model {
        let json = """
            {
                "hidden_size": 32, "num_hidden_layers": \(layers), "intermediate_size": 64,
                "num_attention_heads": 4, "head_dim": 8, "rms_norm_eps": 1e-5,
                "vocab_size": 64, "num_key_value_heads": 2, "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0, "query_pre_attn_scalar": 8,
                "sliding_window": 4
            }
            """
        return Gemma2Model(
            try JSONDecoder().decode(Gemma2Configuration.self, from: Data(json.utf8)))
    }

    private static func tokens(first: Int = 7) -> MLXArray {
        MLXArray([first] + (1 ..< 12).map { ($0 * 13 + 7) % 64 })[.newAxis]
    }

    /// Only a full attention layer carries the first token past the window.
    @Test(arguments: [(1, false), (2, true)])
    func `the first layer sees only the window`(layers: Int, reachesFirstToken: Bool) throws {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try Self.model(layers: layers)
            for cached in [false, true] {
                func last(_ first: Int) throws -> MLXArray {
                    let cache = cached ? try model.newCache(parameters: nil) : nil
                    return model(Self.tokens(first: first), cache: cache)[0, -1]
                }
                let moved = abs(try last(7) - last(50)).max().item(Float.self)
                #expect((moved > 0) == reachesFirstToken)
            }
        }
    }

    @Test func `a prompt read in parts gives the logits of the whole prompt`() throws {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try Self.model(layers: 4)
            let whole = model(Self.tokens(), cache: nil)
            for part in [1, 3, 5, 12] {
                let cache = try model.newCache(parameters: nil)
                let parts = stride(from: 0, to: 12, by: part).map {
                    model(Self.tokens()[0..., $0 ..< min($0 + part, 12)], cache: cache)
                }
                #expect(
                    allClose(concatenated(parts, axis: 1), whole, atol: 1e-4).item(Bool.self),
                    "parts of \(part)")
            }
        }
    }

    /// A capacity below the window limits both kinds of layers.
    @Test func `a prompt read in parts matches decoding with a short cache`() throws {
        try withRandomState(MLXRandom.RandomState(seed: 3)) {
            let model = try Self.model(layers: 2)
            let tokens = Self.tokens()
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
