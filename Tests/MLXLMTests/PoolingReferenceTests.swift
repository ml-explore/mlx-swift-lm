// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXEmbedders

/// Pooling checked against Sentence Transformers.
struct PoolingReferenceTests {

    private func output(_ values: [Float], width: Int = 1, pooled: [Float]? = nil)
        -> EmbeddingModelOutput
    {
        EmbeddingModelOutput(
            hiddenStates: MLXArray(values).reshaped(1, values.count / width, width),
            pooledOutput: pooled.map { MLXArray($0).reshaped(1, -1) })
    }

    private func values(_ array: MLXArray) -> [Float] {
        array.reshaped(-1).asArray(Float.self)
    }

    @Test
    func maxPoolingIgnoresPadding() {
        let pooled = Pooling(strategy: .max)(
            output([-5, -2, 8]), mask: MLXArray([Int32(1), 1, 0]).reshaped(1, 3))
        #expect(values(pooled) == [-2])
    }

    /// A row without tokens pools to zero, also in half precision, where the padding value
    /// would round to `-inf`.
    @Test
    func maxPoolingOfARowWithoutTokensIsZero() {
        let hiddenStates = MLXArray([Float(-1), 2, -3, 4]).reshaped(1, 2, 2).asType(.float16)
        let pooled = Pooling(strategy: .max)(
            EmbeddingModelOutput(hiddenStates: hiddenStates, pooledOutput: nil),
            mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled.asType(.float32)) == [0, 0])
    }

    @Test
    func lastPoolingFindsTheLastTokenAfterLeftPadding() {
        let pooled = Pooling(strategy: .last)(
            output([0, 1, 2]), mask: MLXArray([Int32(0), 1, 1]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func lastPoolingFindsTheLastTokenBeforeRightPadding() {
        let pooled = Pooling(strategy: .last)(
            output([1, 2, 0]), mask: MLXArray([Int32(1), 1, 0]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func lastPoolingOfARowWithoutTokensIsZero() {
        let pooled = Pooling(strategy: .last)(
            output([2, 4, 6, 8], width: 2), mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled) == [0, 0])
    }

    @Test
    func meanPoolingOfARowWithoutTokensIsZero() {
        let pooled = Pooling(strategy: .mean)(
            output([2, 4, 6, 8], width: 2), mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled) == [0, 0])
    }

    /// An encoder returns NaN for a row whose every position is masked.
    @Test
    func meanPoolingOfAMaskedRowIgnoresItsHiddenStates() {
        let pooled = Pooling(strategy: .mean)(
            output([.nan, .nan, 6, 8], width: 2),
            mask: MLXArray([Int32(0), 1]).reshaped(1, 2))
        #expect(values(pooled) == [6, 8])
        let empty = Pooling(strategy: .mean)(
            output([.nan, .nan, .nan, .nan], width: 2),
            mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(empty) == [0, 0])
    }

    @Test
    func meanPoolingAcceptsABooleanMask() {
        let pooled = Pooling(strategy: .mean)(
            output([1, 3, 100]), mask: MLXArray([true, true, false]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func meanPoolingWeighsAFractionalMask() {
        let pooled = Pooling(strategy: .mean)(
            output([1, 3]), mask: MLXArray([Float(1), 0.5]).reshaped(1, 2))
        // (1 * 1 + 0.5 * 3) / 1.5; a 0/1 mask would give 2.
        #expect(abs(values(pooled)[0] - 5 / 3) < 1e-5)
    }

    /// A model that truncates a long input returns fewer positions than the mask covers.
    @Test
    func poolingCutsAMaskLongerThanTheHiddenStates() {
        let pooled = Pooling(strategy: .mean)(
            output([2, 4]), mask: MLXArray([Int32(1), 1, 1, 1]).reshaped(1, 4))
        #expect(values(pooled) == [3])
    }

    private func pooling(_ modes: String) throws -> Pooling {
        let json = #"{"word_embedding_dimension": 2, \#(modes)}"#
        return Pooling(
            config: try JSONDecoder().decode(PoolingConfiguration.self, from: Data(json.utf8)))
    }

    /// Sentence Transformers' CLS mode takes the first token, not a model's pooler output.
    @Test
    func clsModeTakesTheFirstTokenState() throws {
        let pooled = try pooling(#""pooling_mode_cls_token": true"#)(
            output([2, 4, 6, 8], width: 2, pooled: [0.2, 0.4]))
        #expect(values(pooled) == [2, 4])
    }

    /// Sentence Transformers concatenates the enabled modes: CLS, max, mean, last.
    @Test
    func enabledModesAreConcatenated() throws {
        let pooled = try pooling(
            #""pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": true"#)(
                output([2, 4, 6, 8], width: 2))
        #expect(values(pooled) == [6, 8, 4, 6])
    }

    /// A token count past 256 does not survive bfloat16, so the weights are summed in the
    /// mask's own type.
    @Test
    func meanOfOnesStaysOneInBFloat16() {
        let output = EmbeddingModelOutput(
            hiddenStates: MLXArray.ones([1, 257, 4], dtype: .bfloat16), pooledOutput: nil)
        let pooled = Pooling(strategy: .mean)(output, mask: MLXArray.ones([1, 257]))
        #expect(pooled.asType(.float32).max().item(Float.self) == 1)
        #expect(pooled.asType(.float32).min().item(Float.self) == 1)
    }
}
