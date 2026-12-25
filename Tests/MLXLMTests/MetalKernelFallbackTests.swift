// Copyright © 2026 Apple Inc.

import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class MetalKernelFallbackTests: XCTestCase {
    func testNearestOnCPU() {
        Device.withDefaultDevice(.cpu) {
            let x = MLXArray(0 ..< 6).reshaped(1, 1, 2, 3).asType(.float16)
            let y = nearestInterpolate(x, scaleFactor: (1.5, 0.75))
            XCTAssertEqual(y.shape, [1, 1, 3, 2])
            XCTAssertEqual(y.dtype, x.dtype)
            XCTAssertEqual(y.asType(.float32).asArray(Float.self), [0, 1, 0, 1, 3, 4])
        }
    }

    func testBicubicOnCPU() {
        Device.withDefaultDevice(.cpu) {
            let x = MLXArray(0 ..< 4).reshaped(1, 1, 2, 2).asType(.float32)
            let y = bicubicInterpolate(x, size: (3, 3))
            XCTAssertEqual(y.shape, [1, 1, 3, 3])
            let pixels = y.asArray(Float.self)
            XCTAssertEqual(pixels[0], -0.19736842, accuracy: 1e-5)
            XCTAssertEqual(pixels[4], 1.5, accuracy: 1e-5)
            XCTAssertEqual(pixels[8], 3.19736842, accuracy: 1e-5)
        }
    }

    func testBicubicMatchesMetal() throws {
        guard Device.defaultDevice().deviceType == .gpu else { throw XCTSkip("Requires Metal") }
        let x = MLXArray(0 ..< 240).asType(.float32).reshaped(2, 3, 5, 8).swappedAxes(2, 3) / 240
        for size in [(3, 7), (9, 2), (1, 4)] {
            for align in [false, true] {
                for antialias in [false, true] {
                    func resize() -> MLXArray {
                        bicubicInterpolate(
                            x, size: size, alignCorners: align, antialias: antialias)
                    }
                    let metal = resize()
                    let cpu = Device.withDefaultDevice(.cpu) { resize() }
                    XCTAssertEqual(cpu.shape, metal.shape)
                    XCTAssertTrue(
                        allClose(cpu, metal, rtol: 0, atol: 1e-5).item(Bool.self),
                        "size \(size), alignCorners \(align), antialias \(antialias)")
                }
            }
        }
    }

    func testBitLinearOnCPU() {
        Device.withDefaultDevice(.cpu) {
            // Each byte stores four output rows, spaced two rows apart.
            let weight = MLXArray(
                [UInt8](repeating: 0x24, count: 4)
                    + [UInt8](repeating: 0x49, count: 4))
            let x = MLXArray(1 ... 8).reshaped(1, 2, 4).asType(.float32)
            for invert in [false, true] {
                let layer = BitLinear(4, 8, bias: true, invertWeightScales: invert)
                layer.update(
                    parameters: ModuleParameters.unflattened([
                        "weight": weight.reshaped(2, 4),
                        "weight_scale": MLXArray([Float(2)]),
                        "bias": MLXArray.ones([8]),
                    ]))
                let result = layer(x)
                XCTAssertEqual(result.shape, [1, 2, 8])
                XCTAssertEqual(result.dtype, x.dtype)
                let signs: [Float] = [-1, 0, 0, 1, 1, -1, -1, 0]
                let scale: Float = invert ? 0.5 : 2
                let expected = [Float(10), 26].flatMap { sum in signs.map { $0 * sum * scale + 1 } }
                XCTAssertEqual(result.asArray(Float.self), expected)
            }
        }
    }
}
