// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// InternLM2 rotates queries and keys laid out as `[batch, heads, length, head dim]`.
struct Internlm2RoPETests {

    private let limit = 64
    private let dims = 16  // hidden size 64 over 4 heads

    private func configuration(scaling: [String: Any]?) throws -> InternLM2Configuration {
        var json: [String: Any] = [
            "hidden_size": 64, "num_hidden_layers": 1, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-5,
            "vocab_size": 32, "max_position_embeddings": limit,
        ]
        if let scaling { json["rope_scaling"] = scaling }
        return try JSONDecoder().decode(
            InternLM2Configuration.self, from: JSONSerialization.data(withJSONObject: json))
    }

    private func attention(scaling: [String: Any]?) throws -> Internlm2Attention {
        Internlm2Attention(try configuration(scaling: scaling))
    }

    private func rotate(_ attention: Internlm2Attention, _ x: MLXArray, offset: Int) -> MLXArray {
        applyRotaryPosition(attention.rope, to: x, offset: .scalar(offset))
    }

    private func dynamic(_ factor: Double) -> [String: Any] {
        ["type": "dynamic", "factor": factor]
    }

    /// The base for a sequence of `length` positions.
    private func scaledBase(length: Int, factor: Float) -> Float {
        let length = max(length, limit)
        let growth = factor * Float(length) / Float(limit) - (factor - 1)
        return 10000 * pow(growth, Float(dims) / Float(dims - 2))
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    @Test func dynamicScalingFollowsTheNumberOfPositions() throws {
        let attention = try attention(scaling: dynamic(2))
        let x = MLXRandom.normal([1, 4, 128, dims])
        let expected = MLXFast.RoPE(
            x, dimensions: dims, traditional: false,
            base: scaledBase(length: 128, factor: 2), scale: 1.0, offset: 0)

        #expect(maxDifference(rotate(attention, x, offset: 0), expected) < 1e-5)
    }

    @Test func queriesAndKeysShareOneBase() throws {
        let attention = try attention(scaling: dynamic(2))
        let queries = MLXRandom.normal([1, 4, 1, dims])
        let keys = queries[0..., 0 ..< 2, 0..., 0...]  // the same vectors, two key heads

        let rotatedQueries = rotate(attention, queries, offset: 100)[0..., 0 ..< 2, 0..., 0...]
        let rotatedKeys = rotate(attention, keys, offset: 100)

        #expect(maxDifference(rotatedQueries, rotatedKeys) < 1e-6)
    }

    @Test func dynamicFactorSetsTheBase() throws {
        let x = MLXRandom.normal([1, 4, 128, dims])

        let doubled = rotate(try attention(scaling: dynamic(2)), x, offset: 0)
        let quadrupled = rotate(try attention(scaling: dynamic(4)), x, offset: 0)

        #expect(maxDifference(doubled, quadrupled) > 0.1)
    }

    @Test func dynamicScalingLeavesAShortSequenceAlone() throws {
        let attention = try attention(scaling: dynamic(2))
        let x = MLXRandom.normal([1, 4, 32, dims])
        let plain = MLXFast.RoPE(
            x, dimensions: dims, traditional: false, base: 10000, scale: 1.0, offset: 16)

        #expect(maxDifference(rotate(attention, x, offset: 16), plain) < 1e-6)
    }

    @Test func linearScalingOnlyScalesPositions() throws {
        let attention = try attention(scaling: ["type": "linear", "factor": 4.0])
        let x = MLXRandom.normal([1, 4, 28, dims])
        let expected = MLXFast.RoPE(
            x, dimensions: dims, traditional: false, base: 10000, scale: 0.25, offset: 100)

        #expect(maxDifference(rotate(attention, x, offset: 100), expected) < 1e-5)
    }

    @Test func ropeTypeIsReadLikeType() throws {
        let x = MLXRandom.normal([1, 4, 128, dims])

        let withType = rotate(try attention(scaling: dynamic(2)), x, offset: 0)
        let withRopeType = rotate(
            try attention(scaling: ["rope_type": "dynamic", "factor": 2.0]), x, offset: 0)

        #expect(maxDifference(withType, withRopeType) < 1e-6)
    }

    @Test func scalingWithoutATypeIsAnInvalidConfiguration() {
        #expect(throws: ModelFactoryError.self) {
            try configuration(scaling: ["factor": 2.0])
        }
    }

    @Test func nonNumericFactorIsAnInvalidConfiguration() {
        #expect(throws: ModelFactoryError.self) {
            try configuration(scaling: ["type": "dynamic", "factor": "2"])
        }
    }

    @Test func modelRunsPastTheTrainedLength() throws {
        let config = try configuration(scaling: dynamic(2))
        let logits = withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = InternLM2Model(config)
            let tokens = (MLXArray(0 ..< 80) % 32).reshaped(1, 80)
            let logits = model(tokens, cache: nil)
            eval(logits)
            return logits
        }

        #expect(logits.shape == [1, 80, 32])
        #expect(MLX.isNaN(logits).any().item(Bool.self) == false)
    }
}
