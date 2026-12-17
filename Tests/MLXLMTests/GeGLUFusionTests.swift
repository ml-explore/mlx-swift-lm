// Copyright © 2026 Apple Inc.

import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The Gemma MLPs run `geluApproximate(gate) * up` as one compiled kernel.
/// The fused result must match the two-kernel form it replaced.
final class GeGLUFusionTests: XCTestCase {

    private let dtypes: [DType] = [.float16, .bfloat16, .float32]

    /// Half types must be bit-equal. Float32 gets a tight tolerance, as in `SwiGLUFusionTests`.
    private func assertFusedMatches(
        _ fused: MLXArray, _ unfused: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        eval(fused, unfused)
        XCTAssertEqual(fused.dtype, unfused.dtype, label, file: file, line: line)
        let matches =
            fused.dtype == .float32
            ? allClose(fused, unfused, rtol: 1e-5, atol: 1e-5) : arrayEqual(fused, unfused)
        let diff = abs(fused.asType(.float32) - unfused.asType(.float32)).max().item(Float.self)
        XCTAssertTrue(matches.item(Bool.self), "\(label): maxAbs=\(diff)", file: file, line: line)
    }

    func testFusedActivationMatchesUnfused() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            for shape in [[1, 1, 6912], [1, 7, 1024], [4, 1, 3072]] {
                let gate = (MLXRandom.normal(shape) * 8).asType(dtype)
                let up = (MLXRandom.normal(shape) * 4).asType(dtype)
                assertFusedMatches(geGLU(gate, up), geluApproximate(gate) * up, "\(dtype) \(shape)")
            }
        }
    }

    func testMixedDTypeFallbackIsBitEqual() {
        MLXRandom.seed(2373)
        for (gateType, upType) in [(DType.float16, DType.float32), (.float32, .bfloat16)] {
            let gate = (MLXRandom.normal([1, 4, 256]) * 8).asType(gateType)
            let up = (MLXRandom.normal([1, 4, 256]) * 4).asType(upType)
            let fused = geGLU(gate, up)
            let unfused = geluApproximate(gate) * up
            eval(fused, unfused)
            XCTAssertEqual(fused.dtype, unfused.dtype)
            XCTAssertTrue(arrayEqual(fused, unfused).item(Bool.self), "\(gateType)/\(upType)")
        }
    }

    func testGemma3MLPMatchesUnfused() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            let mlp = Gemma3MLP(dimensions: 64, hiddenDimensions: 128)
            mlp.update(parameters: mlp.parameters().mapValues { $0.asType(dtype) })
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXRandom.normal([1, 3, 64]).asType(dtype)
            let unfused = mlp.downProj(geluApproximate(mlp.gateProj(x)) * mlp.upProj(x))
            assertFusedMatches(mlp(x), unfused, "\(dtype)")
        }
    }
}
