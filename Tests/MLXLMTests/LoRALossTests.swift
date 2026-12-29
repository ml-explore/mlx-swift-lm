// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

/// Predicts the same distribution at every position, so a target's loss depends on the target alone.
private final class FixedLogitModel: Module, LLMModel {
    static let logits: [Float] = [0, 1, 2, 3, 4, 5]

    var loraLayers: [Module] { [] }
    let vocabularySize = FixedLogitModel.logits.count

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let (batch, length) = (inputs.dim(0), inputs.dim(1))
        let row = MLXArray(Self.logits).reshaped(1, 1, -1)
        return broadcast(row, to: [batch, length, vocabularySize])
    }
}

struct LoRALossTests {

    /// Cross entropy of a target under ``FixedLogitModel``.
    static func crossEntropy(_ target: Int) -> Float {
        let logits = FixedLogitModel.logits
        let normalizer = Float(log(logits.map { exp(Double($0)) }.reduce(0, +)))
        return normalizer - logits[target]
    }

    /// Pads the way the batch iterator does: inputs drop the last column, targets the first.
    static func batch(_ samples: [[Int32]]) -> (MLXArray, MLXArray, MLXArray) {
        let width = samples.map(\.count).max() ?? 0
        let rows = samples.map { $0 + Array(repeating: Int32(0), count: width - $0.count) }
        let padded = MLXArray(rows.flatMap { $0 }, [rows.count, width])
        return (padded[0..., ..<(width - 1)], padded[0..., 1...], MLXArray(samples.map(\.count)))
    }

    @Test func `a shorter sample counts one target fewer than its tokens`() {
        // [1, 2] predicts one token and [3, 4, 0, 5] three. The 0 inside the second sample is a
        // real token, so padding cannot be told from it by value.
        let (inputs, targets, lengths) = Self.batch([[1, 2], [3, 4, 0, 5]])
        let (_, count) = LoRATrain.loss(
            model: FixedLogitModel(), inputs: inputs, targets: targets, lengths: lengths)
        #expect(count.item(Int.self) == 4)
    }

    @Test func `padding after a sample does not enter the loss`() {
        let (inputs, targets, lengths) = Self.batch([[1, 2], [3, 4, 0, 5]])
        let (loss, _) = LoRATrain.loss(
            model: FixedLogitModel(), inputs: inputs, targets: targets, lengths: lengths)
        let expected = [2, 4, 0, 5].map(Self.crossEntropy).reduce(0, +) / 4
        #expect(abs(loss.item(Float.self) - expected) < 1e-5)
    }

    @Test func `the longest sample counts every target`() {
        let (inputs, targets, lengths) = Self.batch([[1, 2, 3, 4]])
        let (_, count) = LoRATrain.loss(
            model: FixedLogitModel(), inputs: inputs, targets: targets, lengths: lengths)
        #expect(count.item(Int.self) == 3)
    }
}
