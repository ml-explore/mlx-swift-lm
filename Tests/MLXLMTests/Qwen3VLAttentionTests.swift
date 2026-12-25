// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXVLM

final class Qwen3VLAttentionTests: XCTestCase {
    func testNAXArchitectures() {
        XCTAssertFalse(supportsNAX(architecture: "unknown"))
        XCTAssertFalse(supportsNAX(architecture: "applegpu_g16d"))
        XCTAssertFalse(supportsNAX(architecture: "applegpu_g17p"))
        if #available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *) {
            XCTAssertTrue(supportsNAX(architecture: "applegpu_g17d"))
            XCTAssertTrue(supportsNAX(architecture: "applegpu_g18p"))
        }
    }

    func testPaddingDependsOnEachImageLength() {
        func width(_ length: Int, _ dtype: DType = .float16, nax: Bool = true, dim: Int = 72) -> Int
        {
            Qwen3VLVision.fusedHeadDimension(dim, length: length, dtype: dtype, useNAX: nax)
        }

        XCTAssertEqual(width(511), 80)
        XCTAssertEqual(width(512), 96)
        XCTAssertEqual(width(4800, .bfloat16), 96)
        XCTAssertEqual(width(256), 80)
        XCTAssertEqual(width(4800, .float32), 80)
        XCTAssertEqual(width(4800, nax: false), 80)
        XCTAssertEqual(width(4800, dim: 64), 64)
        XCTAssertEqual(width(4800, dim: 80), 80)
        XCTAssertEqual(width(4800, dim: 128), 128)
    }

    func testMixedImageLengthsPreserveScaleAndBoundaries() {
        let layer = withRandomState(MLXRandom.RandomState(seed: 691)) {
            Qwen3VLVision.Attention(dim: 72, numHeads: 1)
        }
        layer.update(parameters: layer.parameters().mapValues { $0.asType(.float16) })
        let x = MLXRandom.normal([528, 72], key: MLXRandom.key(691)).asType(.float16)
        let actual = layer(
            x, cuSeqlens: MLXArray([0, 16, 528]), rotaryPosEmb: MLXArray.zeros([528, 36]))

        // With zero rotary angles each image should match ordinary, unpadded attention.
        let qkv = layer.qkv(x).reshaped(528, 3, 72).asType(.float32)
        func reference(_ rows: Range<Int>) -> MLXArray {
            let q = qkv[rows, 0]
            let k = qkv[rows, 1]
            let v = qkv[rows, 2]
            let scores = matmul(q, k.T) / sqrt(Float(72))
            return matmul(softmax(scores, axis: -1), v)
        }
        let expected = layer.proj(
            concatenated([reference(0 ..< 16), reference(16 ..< 528)], axis: 0).asType(.float16))
        XCTAssertEqual(actual.shape, x.shape)
        XCTAssertEqual(actual.dtype, x.dtype)
        XCTAssertTrue(allClose(actual, expected, rtol: 0.01, atol: 0.001).item(Bool.self))
    }
}
