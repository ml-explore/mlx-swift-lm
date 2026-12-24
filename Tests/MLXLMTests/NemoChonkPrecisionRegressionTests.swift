// Copyright © 2026 Apple Inc.

import MLX
import Testing

@testable import MLXLMCommon

private struct NemoPrecisionFixture {
    static func activation() -> [Float] {
        let input = MLXArray((0 ... 2048).map { Float($0 - 1024) / 128 })
            .asType(.bfloat16)
        func rounded(_ x: MLXArray) -> MLXArray {
            x.asType(.bfloat16).asType(.float32)
        }
        return [Float(1.6), 2.5, 8].map { limit in
            let scale = rounded(MLXArray(limit))
            let reciprocal = rounded(1 / scale)
            let argument = rounded(input.asType(.float32) * reciprocal)
            let bounded = rounded(tanh(argument))
            let activated = maximum(rounded(scale * bounded), 0)
            let expected = rounded(activated * activated)
            let actual = squaredReLU(input, limit: limit).asType(.float32)
            return abs(actual - expected).max().item(Float.self)
        }
    }

    struct AttentionResult {
        let visibleCounts: [Int]
        let maskedGatherError: Float
        let unmaskedEarlyError: Float
        let unmaskedPastBoundaryError: Float
        let prefillError: Float
    }

    static func attention() -> AttentionResult {
        let topK = 32
        let rows = 3
        let offset = topK - 2
        let width = offset + rows
        let dim = 256
        let heads = 16
        let scale: Float = 0.0625
        let causal = broadcast(
            createCausalMask(n: rows, offset: offset), to: [1, 1, rows, width])
        let scores = MLXArray(0 ..< width).asType(.float32)
        let causalScores = which(causal, scores, MLXArray(-Float.infinity))
        let indices = argPartition(-causalScores, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        let visible = takeAlong(causal, indices, axis: -1).reshaped(rows, 1, 1, topK)
        let mask =
            putAlong(
                MLXArray.zeros([1, 1, rows, width], dtype: .bool),
                indices, values: MLXArray(true), axis: -1) & causal

        let q = MLXRandom.normal([1, heads, rows, dim], key: MLXRandom.key(83))
        let k = MLXRandom.normal([1, 1, width, dim], key: MLXRandom.key(84))
        let v = broadcast(
            (MLXArray(0 ..< width).asType(.float32) / Float(topK)).reshaped(1, 1, width, 1),
            to: k.shape)
        let dense = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .array(mask))
        let positions = indices.reshaped(rows, topK)
        let gatheredKeys = take(k.reshaped(width, dim), positions, axis: 0).expandedDimensions(
            axis: 1)
        let gatheredValues = take(v.reshaped(width, dim), positions, axis: 0).expandedDimensions(
            axis: 1)
        func gathered(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
            MLXFast.scaledDotProductAttention(
                queries: q.swappedAxes(0, 2), keys: gatheredKeys, values: gatheredValues,
                scale: scale, mask: mask
            ).swappedAxes(0, 2)
        }
        let masked = gathered(.array(visible))
        let unmasked = gathered(.none)

        // The first query uses dense attention in the model. Exercise the sparse
        // prefill kernel only for queries with at least top-k visible positions.
        let sparseRows = 1 ..< rows
        let sparseQ = q[0..., 0..., sparseRows].asType(.bfloat16)
        let sparseK = k.asType(.bfloat16)
        let sparseV = v.asType(.bfloat16)
        let sparseIndices = indices[0..., 0..., sparseRows]
        let reference = MLXFast.scaledDotProductAttention(
            queries: sparseQ, keys: sparseK, values: sparseV, scale: scale,
            mask: .array(mask[0..., 0..., sparseRows]))
        let actual = nemoSelectedPrefillAttention(
            queries: sparseQ, keys: sparseK, values: sparseV, indices: sparseIndices,
            offset: offset + 1, width: width, cache: nil, scale: scale)

        return AttentionResult(
            visibleCounts: visible.sum(axis: -1).asArray(Int.self),
            maskedGatherError: abs(masked - dense).max().item(Float.self),
            unmaskedEarlyError: abs(unmasked[0, 0..., 0] - dense[0, 0..., 0]).max().item(
                Float.self),
            unmaskedPastBoundaryError: abs(unmasked[0..., 0..., 1...] - dense[0..., 0..., 1...])
                .max().item(Float.self),
            prefillError: abs(actual.asType(.float32) - reference.asType(.float32)).max().item(
                Float.self))
    }
}

struct NemoChonkPrecisionRegressionTests {
    @Test("Clamped squared ReLU preserves BF16 rounding at each stage")
    func clampedSquaredReLUMatchesBF16Reference() {
        #expect(NemoPrecisionFixture.activation() == [0, 0, 0])
    }

    @Test("Sparse prefill preserves causal selection across top-k")
    func sparsePrefillAndGatherUseTheSameCausalKeys() {
        let result = NemoPrecisionFixture.attention()
        #expect(result.visibleCounts == [31, 32, 32])
        #expect(result.maskedGatherError < 5e-4)
        #expect(result.unmaskedEarlyError > 0.01)
        #expect(result.unmaskedPastBoundaryError < 5e-4)
        #expect(result.prefillError == 0)
    }
}
