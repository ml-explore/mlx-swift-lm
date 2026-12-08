// Copyright © 2026 Apple Inc.

import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The Llama and Qwen3 MLP run `silu(gate) * up` as one compiled kernel.
/// The fused result must match the two-kernel form it replaced.
final class SwiGLUFusionTests: XCTestCase {

    private let dtypes: [DType] = [.float16, .bfloat16, .float32]

    /// Largest absolute difference and count of unequal elements, for the failure message.
    private func mismatch(_ a: MLXArray, _ b: MLXArray) -> String {
        let diff = abs(a.asType(.float32) - b.asType(.float32))
        let count = (a .!= b).asType(.int32).sum().item(Int.self)
        return "unequal=\(count)/\(a.size) maxAbs=\(diff.max().item(Float.self))"
    }

    /// Half types must be bit-equal. Float32 can differ by a few ULPs on some
    /// machines, so it gets a tight relative tolerance instead.
    private func assertFusedMatches(
        _ fused: MLXArray, _ unfused: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let matches =
            fused.dtype == .float32
            ? allClose(fused, unfused, rtol: 1e-5, atol: 1e-5) : arrayEqual(fused, unfused)
        XCTAssertTrue(
            matches.item(Bool.self), "\(label): \(mismatch(fused, unfused))", file: file,
            line: line)
    }

    func testFusedActivationIsBitEqual() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            for shape in [[1, 1, 14336], [1, 7, 1024], [4, 1, 3072]] {
                // Wide range: covers saturation of sigmoid at both ends.
                let gate = (MLXRandom.normal(shape) * 8).asType(dtype)
                let up = (MLXRandom.normal(shape) * 4).asType(dtype)
                let fused = swiGLU(gate, up)
                let unfused = silu(gate) * up
                eval(fused, unfused)
                XCTAssertEqual(fused.dtype, unfused.dtype)
                assertFusedMatches(fused, unfused, "\(dtype) \(shape)")
            }
        }
    }

    func testLlamaMLPIsBitEqualToUnfused() {
        MLXRandom.seed(2373)
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 1, intermediateSize: 128,
            attentionHeads: 8, rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 4)
        for dtype in dtypes {
            let mlp = LlamaMLP(config)
            mlp.update(parameters: mlp.parameters().mapValues { $0.asType(dtype) })
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXRandom.normal([1, 3, 64]).asType(dtype)
            let fused = mlp(x)
            let unfused = mlp.down(silu(mlp.gate(x)) * mlp.up(x))
            eval(fused, unfused)
            assertFusedMatches(fused, unfused, "\(dtype)")
        }
    }

    func testQwen3MLPIsBitEqualToUnfused() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            let mlp = Qwen3MLP(dimensions: 64, hiddenDimensions: 128)
            mlp.update(parameters: mlp.parameters().mapValues { $0.asType(dtype) })
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXRandom.normal([1, 3, 64]).asType(dtype)
            let fused = mlp(x)
            let unfused = mlp.down(silu(mlp.gate(x)) * mlp.up(x))
            eval(fused, unfused)
            assertFusedMatches(fused, unfused, "\(dtype)")
        }
    }

    func testMixedDTypeFallbackIsBitEqual() {
        MLXRandom.seed(2373)
        let pairs: [(DType, DType)] = [
            (.float16, .float32), (.bfloat16, .float32), (.float32, .float16),
        ]
        for (gateType, upType) in pairs {
            let gate = (MLXRandom.normal([1, 4, 256]) * 8).asType(gateType)
            let up = (MLXRandom.normal([1, 4, 256]) * 4).asType(upType)
            let fused = swiGLU(gate, up)
            let unfused = silu(gate) * up
            eval(fused, unfused)
            XCTAssertEqual(fused.dtype, unfused.dtype)
            XCTAssertTrue(
                arrayEqual(fused, unfused).item(Bool.self),
                "\(gateType)/\(upType): \(mismatch(fused, unfused))")
        }
    }

    func testQwen2MLPIsBitEqualToUnfused() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            let mlp = Qwen2MLP(dimensions: 64, hiddenDimensions: 128)
            mlp.update(parameters: mlp.parameters().mapValues { $0.asType(dtype) })
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXRandom.normal([1, 3, 64]).asType(dtype)
            let fused = mlp(x)
            let unfused = mlp.down(silu(mlp.gate(x)) * mlp.up(x))
            eval(fused, unfused)
            assertFusedMatches(fused, unfused, "\(dtype)")
        }
    }

    func testPhi3SplitGateUpMLPIsBitEqualToUnfused() {
        MLXRandom.seed(2373)
        for dtype in dtypes {
            let mlp = Phi3MLP(dimensions: 64, hiddenDimensions: 128)
            mlp.update(parameters: mlp.parameters().mapValues { $0.asType(dtype) })
            quantize(model: mlp, groupSize: 64, bits: 4)
            let x = MLXRandom.normal([1, 3, 64]).asType(dtype)
            let fused = mlp(x)
            let gu = split(mlp.gate_up(x), parts: 2, axis: -1)
            let unfused = mlp.down(silu(gu[0]) * gu[1])
            eval(fused, unfused)
            assertFusedMatches(fused, unfused, "\(dtype)")
        }
    }

    func testSharedLFM2MLPIsBitEqualToUnfused() {
        MLXRandom.seed(2373)
        let pairs: [(DType, DType)] = [
            (.float16, .float16), (.bfloat16, .bfloat16), (.float32, .float32),
            (.float16, .float32), (.bfloat16, .float32),
        ]
        for (gateType, upType) in pairs {
            let mlp = MLXLMCommon.LFM2MLP(
                dim: 64, ffDim: 128, multipleOf: 64,
                autoAdjustFFDim: false, ffnDimMultiplier: nil)
            mlp.w1.update(parameters: mlp.w1.parameters().mapValues { $0.asType(gateType) })
            mlp.w3.update(parameters: mlp.w3.parameters().mapValues { $0.asType(upType) })
            let x = MLXRandom.normal([1, 3, 64]).asType(gateType)
            let fused = mlp(x)
            let unfused = mlp.w2(silu(mlp.w1(x)) * mlp.w3(x))
            eval(fused, unfused)
            XCTAssertEqual(fused.dtype, unfused.dtype)
            XCTAssertTrue(
                arrayEqual(fused, unfused).item(Bool.self),
                "\(gateType)/\(upType): \(mismatch(fused, unfused))")
        }
    }

    func testSwiGLUInsideOuterCompileIsBitEqual() {
        MLXRandom.seed(2373)
        let outer: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { inputs in
            [swiGLU(inputs[0], inputs[1])]
        }
        for dtype in dtypes {
            let gate = (MLXRandom.normal([1, 5, 256]) * 6).asType(dtype)
            let up = (MLXRandom.normal([1, 5, 256]) * 3).asType(dtype)
            let fused = outer([gate, up])[0]
            let unfused = silu(gate) * up
            eval(fused, unfused)
            XCTAssertEqual(fused.dtype, unfused.dtype)
            assertFusedMatches(fused, unfused, "\(dtype)")
        }
    }
}
