// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

/// Grouped-query attention over a quantized cache takes the same masks as
/// `MLXFast.scaledDotProductAttention`, including one row of the mask per query head.
@Suite("Quantized attention head mask")
struct QuantizedAttentionHeadMaskTests {
    let queryHeads = 8
    let kvHeads = 2
    let headDim = 64
    let keyCount = 12

    /// Each query head sees a different number of trailing keys.
    private func perHeadMask(queryLength: Int) -> MLXArray {
        let visible = (0 ..< queryHeads).flatMap { head in
            (0 ..< queryLength).flatMap { _ in
                (0 ..< keyCount).map { $0 >= head }
            }
        }
        return MLXArray(visible, [1, queryHeads, queryLength, keyCount])
    }

    private func compare(mask: MLXArray, queryLength: Int) throws {
        let queries = MLXRandom.normal(
            [1, queryHeads, queryLength, headDim], key: MLXRandom.key(1))
        let keys = MLXRandom.normal([1, kvHeads, keyCount, headDim], key: MLXRandom.key(2))
        let values = MLXRandom.normal([1, kvHeads, keyCount, headDim], key: MLXRandom.key(3))
        let quantizedKeys = quantized(keys, groupSize: 64, bits: 8)
        let quantizedValues = quantized(values, groupSize: 64, bits: 8)
        let scale = 1 / Float(headDim).squareRoot()

        let output = try withError {
            let output = quantizedScaledDotProductAttention(
                queries: queries,
                quantizedKeys: (quantizedKeys.wq, quantizedKeys.scales, quantizedKeys.biases),
                quantizedValues: (
                    quantizedValues.wq, quantizedValues.scales, quantizedValues.biases
                ),
                scale: scale, mask: .array(mask), groupSize: 64, bits: 8)
            eval(output)
            return output
        }

        let expected = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: dequantized(
                quantizedKeys.wq, scales: quantizedKeys.scales, biases: quantizedKeys.biases,
                groupSize: 64, bits: 8),
            values: dequantized(
                quantizedValues.wq, scales: quantizedValues.scales,
                biases: quantizedValues.biases, groupSize: 64, bits: 8),
            scale: scale, mask: .array(mask))
        #expect(output.shape == expected.shape)
        #expect(allClose(output, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self))
    }

    @Test(arguments: [1, 3])
    func booleanMaskPerQueryHead(queryLength: Int) throws {
        try compare(mask: perHeadMask(queryLength: queryLength), queryLength: queryLength)
    }

    @Test func additiveMaskPerQueryHead() throws {
        let mask = MLX.where(
            perHeadMask(queryLength: 1), MLXArray(Float(0)), MLXArray(-Float.infinity))
        try compare(mask: mask, queryLength: 1)
    }

    @Test func maskPerQueryHeadWithoutBatchAxis() throws {
        try compare(mask: perHeadMask(queryLength: 1).squeezed(axis: 0), queryLength: 1)
    }

    @Test func sharedMaskStillBroadcasts() throws {
        try compare(mask: perHeadMask(queryLength: 1)[0..., 3 ..< 4], queryLength: 1)
    }

    /// A mask already shaped like the grouped scores is used as it is.
    @Test func maskShapedLikeTheGroupedScores() throws {
        let queries = MLXRandom.normal([2, queryHeads, 1, headDim], key: MLXRandom.key(1))
        let keys = MLXRandom.normal([2, 1, keyCount, headDim], key: MLXRandom.key(2))
        let values = MLXRandom.normal([2, 1, keyCount, headDim], key: MLXRandom.key(3))
        let quantizedKeys = quantized(keys, groupSize: 64, bits: 8)
        let quantizedValues = quantized(values, groupSize: 64, bits: 8)
        let scale = 1 / Float(headDim).squareRoot()
        let mask = concatenated([perHeadMask(queryLength: 1), perHeadMask(queryLength: 1)])

        let output = try withError {
            let output = quantizedScaledDotProductAttention(
                queries: queries,
                quantizedKeys: (quantizedKeys.wq, quantizedKeys.scales, quantizedKeys.biases),
                quantizedValues: (
                    quantizedValues.wq, quantizedValues.scales, quantizedValues.biases
                ),
                scale: scale, mask: .array(mask.reshaped(2, 1, queryHeads, 1, keyCount)),
                groupSize: 64, bits: 8)
            eval(output)
            return output
        }

        let expected = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: dequantized(
                quantizedKeys.wq, scales: quantizedKeys.scales, biases: quantizedKeys.biases,
                groupSize: 64, bits: 8),
            values: dequantized(
                quantizedValues.wq, scales: quantizedValues.scales,
                biases: quantizedValues.biases, groupSize: 64, bits: 8),
            scale: scale, mask: .array(mask))
        #expect(output.shape == expected.shape)
        #expect(allClose(output, expected, rtol: 1e-3, atol: 1e-3).item(Bool.self))
    }
}
