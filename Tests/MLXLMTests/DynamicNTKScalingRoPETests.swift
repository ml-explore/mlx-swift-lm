// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// `rope_scaling` of type `dynamic` raises the base once a sequence is longer than the
/// context the model was trained for, and leaves shorter sequences alone.
struct DynamicNTKScalingRoPETests {

    private let dims = 64
    private let limit = 2048
    private let factor: Float = 2

    private func makeRope() -> any RoPELayer {
        initializeRope(
            dims: dims, base: 10000, traditional: false,
            scalingConfig: ["type": .string("dynamic"), "factor": .float(factor)],
            maxPositionEmbeddings: limit)
    }

    private func plain(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: dims, traditional: false, base: 10000, scale: 1.0, offset: offset)
    }

    /// The base for a sequence of `length` positions.
    private func scaledBase(length: Int) -> Float {
        let length = max(length, limit)
        let growth = factor * Float(length) / Float(limit) - (factor - 1)
        return 10000 * pow(growth, Float(dims) / Float(dims - 2))
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    @Test func prefillPastTheTrainedLengthUsesTheScaledBase() {
        let x = MLXRandom.normal([1, 4, 4096, dims])
        let expected = MLXFast.RoPE(
            x, dimensions: dims, traditional: false, base: scaledBase(length: 4096), scale: 1.0,
            offset: 0)

        let actual = applyRotaryPosition(makeRope(), to: x, offset: .scalar(0))

        #expect(maxDifference(actual, expected) < 1e-5)
        #expect(maxDifference(actual, plain(x, offset: 0)) > 0.1)
    }

    @Test func decodeCountsTheCachedPositions() {
        let x = MLXRandom.normal([1, 4, 1, dims])
        let expected = MLXFast.RoPE(
            x, dimensions: dims, traditional: false, base: scaledBase(length: 3001), scale: 1.0,
            offset: 3000)

        let actual = applyRotaryPosition(makeRope(), to: x, offset: .scalar(3000))

        #expect(maxDifference(actual, expected) < 1e-5)
        #expect(maxDifference(actual, plain(x, offset: 3000)) > 0.1)
    }

    @Test func sequenceWithinTheTrainedLengthRotatesAsPlainRoPE() {
        let x = MLXRandom.normal([1, 4, 512, dims])

        let actual = applyRotaryPosition(makeRope(), to: x, offset: .scalar(1000))

        #expect(maxDifference(actual, plain(x, offset: 1000)) < 1e-6)
    }

    @Test func offsetArrayMatchesTheScalarOffset() {
        let x = MLXRandom.normal([2, 4, 1, dims])
        let rope = makeRope()

        let scalar = applyRotaryPosition(rope, to: x, offset: .scalar(3000))
        let array = applyRotaryPosition(
            rope, to: x, offset: .batch(MLXArray([Int32(3000), 3000])))

        #expect(maxDifference(scalar, array) < 1e-6)
    }

    // MARK: - Models that accept the type

    private static func configuration(scaling: [String: Any]?) -> Data {
        var json: [String: Any] = [
            "hidden_size": 64, "num_hidden_layers": 1, "intermediate_size": 128,
            "num_attention_heads": 4, "rms_norm_eps": 1e-5, "vocab_size": 32,
            "max_position_embeddings": 16,
        ]
        if let scaling { json["rope_scaling"] = scaling }
        return try! JSONSerialization.data(withJSONObject: json)
    }

    private static var dynamicScaling: [String: Any] { ["type": "dynamic", "factor": 2.0] }

    private func llamaLogits(scaling: [String: Any]?, tokens: Int) throws -> MLXArray {
        let config = try JSONDecoder().decode(
            LlamaConfiguration.self, from: Self.configuration(scaling: scaling))
        return withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = LlamaModel(config)
            let logits = model(MLXArray(0 ..< tokens).reshaped(1, tokens), cache: nil)
            eval(logits)
            return logits
        }
    }

    @Test func llamaRunsWithDynamicScaling() throws {
        let logits = try llamaLogits(scaling: Self.dynamicScaling, tokens: 24)

        #expect(logits.shape == [1, 24, 32])
        #expect(MLX.isNaN(logits).any().item(Bool.self) == false)
    }

    @Test func llamaMatchesUnscaledWithinTheTrainedLength() throws {
        let scaled = try llamaLogits(scaling: Self.dynamicScaling, tokens: 12)
        let unscaled = try llamaLogits(scaling: nil, tokens: 12)

        #expect(maxDifference(scaled, unscaled) < 1e-5)
    }

    @Test func llamaDiffersFromUnscaledPastTheTrainedLength() throws {
        let scaled = try llamaLogits(scaling: Self.dynamicScaling, tokens: 24)
        let unscaled = try llamaLogits(scaling: nil, tokens: 24)

        #expect(maxDifference(scaled, unscaled) > 1e-4)
    }

    @Test func apertusRunsWithDynamicScaling() throws {
        let config = try JSONDecoder().decode(
            ApertusConfiguration.self, from: Self.configuration(scaling: Self.dynamicScaling))
        let logits = withRandomState(MLXRandom.RandomState(seed: 7)) {
            let model = ApertusModel(config)
            let logits = model(MLXArray(0 ..< 24).reshaped(1, 24), cache: nil)
            eval(logits)
            return logits
        }

        #expect(logits.shape == [1, 24, 32])
        #expect(MLX.isNaN(logits).any().item(Bool.self) == false)
    }
}
