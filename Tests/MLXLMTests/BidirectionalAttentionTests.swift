// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXEmbedders

/// Attention with explicit scores and the full mask, in IEEE float32 on the CPU stream, so it
/// depends neither on MLX's attention kernels nor on TF32.
private func reference(
    _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float, halfWindow: Int?,
    paddingMask: MLXArray?
) -> MLXArray {
    let (q, k, v) = (q.asType(.float32), k.asType(.float32), v.asType(.float32))
    var scores = matmul(q * scale, k.transposed(0, 1, 3, 2), stream: .cpu)
    let mode = createBidirectionalAttentionMask(
        length: q.dim(2), halfWindow: halfWindow, paddingMask: paddingMask)
    if case .array(let mask) = mode {
        scores = MLX.where(mask, scores, MLXArray(-Float.infinity), stream: .cpu)
    }
    return matmul(softmax(scores, axis: -1, precise: true, stream: .cpu), v, stream: .cpu)
}

/// The boolean `[batch, 1, 1, length]` key mask the model builds from a padding mask.
private func keyMask(_ paddingMask: MLXArray?) -> MLXArray? {
    paddingMask.map { $0.asType(.bool)[0..., .newAxis, .newAxis, 0...] }
}

/// Max difference on the rows of real tokens, relative to the largest reference value there.
private func relativeError(_ output: MLXArray, _ expected: MLXArray, paddingMask: MLXArray?)
    -> Float
{
    var difference = abs(output.asType(.float32) - expected)
    var magnitude = abs(expected)
    if let paddingMask {
        let rows = paddingMask.asType(.float32)[0..., .newAxis, 0..., .newAxis]
        difference = difference * rows
        magnitude = magnitude * rows
    }
    return (difference.max() / magnitude.max()).item(Float.self)
}

/// True when no value is NaN or infinite.
private func allFinite(_ x: MLXArray) -> Bool {
    isFinite(x).all().item(Bool.self)
}

/// Four rows of padding: right, left, a hole in the middle, and a single real token.
private func paddingMask(length: Int) -> MLXArray {
    let half = (length + 1) / 2
    let rows: [(Int) -> Bool] = [
        { $0 < half },
        { $0 >= length - half },
        { $0 < length / 3 || $0 >= 2 * length / 3 },
        { $0 == 0 },
    ]
    let flags = rows.flatMap { row in (0 ..< length).map { row($0) ? Int32(1) : Int32(0) } }
    return MLXArray(flags, [rows.count, length])
}

private func randomInputs(batch: Int, length: Int, headDim: Int, seed: UInt64, dtype: DType)
    -> (MLXArray, MLXArray, MLXArray)
{
    let shape = [batch, 2, length, headDim]
    return (
        MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(dtype),
        MLXRandom.normal(shape, key: MLXRandom.key(seed + 1)).asType(dtype),
        MLXRandom.normal(shape, key: MLXRandom.key(seed + 2)).asType(dtype)
    )
}

private let halfWindows: [Int?] = [nil, 0, 1, 4, 64]
// Up to 8 queries MLX uses another kernel; 256 is a multiple of the kernel's blocks, 300 is not.
// 6 is half window 4 plus 2: the window then drops only the two corner pairs.
private let lengths = [1, 5, 6, 8, 9, 40, 97, 256, 300]

/// Runs every window, length and padding case for one head size and dtype.
private func checkGrid(headDim: Int, dtype: DType, tolerance: Float) {
    var seed: UInt64 = 0
    for halfWindow in halfWindows {
        for length in lengths {
            for padded in [false, true] {
                seed += 3
                let mask = padded ? paddingMask(length: length) : nil
                let (q, k, v) = randomInputs(
                    batch: padded ? 4 : 1, length: length, headDim: headDim, seed: seed,
                    dtype: dtype)
                let scale = 1 / Float(headDim).squareRoot()
                let output = bidirectionalAttention(
                    queries: q, keys: k, values: v, scale: scale, halfWindow: halfWindow,
                    keyMask: keyMask(mask))
                let expected = reference(
                    q, k, v, scale: scale, halfWindow: halfWindow, paddingMask: mask)
                let label =
                    "head \(headDim), window \(String(describing: halfWindow)), "
                    + "length \(length), padded \(padded)"

                #expect(output.shape == q.shape, "\(label)")
                #expect(output.dtype == dtype, "\(label)")
                // Padding rows are not compared, but they must not carry NaN into later layers.
                #expect(allFinite(output), "\(label)")
                #expect(relativeError(output, expected, paddingMask: mask) <= tolerance, "\(label)")
            }
        }
    }
}

// TF32 matmuls (neural accelerators) need more; 5e-3 is a guess. See MatmulPrecision.
private let float32Tolerance = MatmulPrecision.tolerance(float32: Float(1e-5), reduced: 5e-3)

struct BidirectionalAttentionTests {

    @Test("Float32 matches the full mask on real tokens", arguments: [8, 32, 64])
    func float32(headDim: Int) {
        checkGrid(
            headDim: headDim, dtype: .float32,
            tolerance: float32Tolerance)
    }

    // Sized for the fused GPU kernel: MLX's unfused path measured up to 1.1e-2 in bfloat16.
    @Test(
        "Float16 and bfloat16 stay close to float32 on the GPU",
        .enabled(if: Device.defaultDevice().deviceType == .gpu, "needs a GPU"),
        arguments: [8, 32, 64])
    func reducedPrecision(headDim: Int) {
        // A benchmark measured at most 4.4e-4 (float16) and 3.0e-3 (bfloat16).
        checkGrid(headDim: headDim, dtype: .float16, tolerance: 2e-3)
        checkGrid(headDim: headDim, dtype: .bfloat16, tolerance: 1e-2)
    }

    @Test(
        "A window one key narrower on each side is detected",
        arguments: [(halfWindow: 4, length: 40), (64, 97), (64, 300)])
    func narrowerWindow(halfWindow: Int, length: Int) {
        let (q, k, v) = randomInputs(
            batch: 1, length: length, headDim: 32, seed: 1000, dtype: .float32)
        let scale = 1 / Float(32).squareRoot()
        let narrower = bidirectionalAttention(
            queries: q, keys: k, values: v, scale: scale, halfWindow: halfWindow - 1, keyMask: nil)
        let expected = reference(
            q, k, v, scale: scale, halfWindow: halfWindow, paddingMask: nil)
        // Well above the float32 bound, also with TF32; a benchmark measured 3e-2 (63 vs 64).
        #expect(
            relativeError(narrower, expected, paddingMask: nil) > max(1e-3, 2 * float32Tolerance))
    }

    @Test(
        "On the GPU, heads of 32 run the fused kernel",
        .enabled(if: Device.defaultDevice().deviceType == .gpu, "needs a GPU"),
        arguments: [false, true])
    func fusedOnGPU(padded: Bool) {
        let mask = keyMask(padded ? paddingMask(length: 40) : nil)
        let (q, k, v) = randomInputs(
            batch: padded ? 4 : 1, length: 40, headDim: 32, seed: 3000, dtype: .float32)
        let scale = 1 / Float(32).squareRoot()
        let output = bidirectionalAttention(
            queries: q, keys: k, values: v, scale: scale, halfWindow: 4, keyMask: mask)
        // forceFused fails rather than fall back, so equal bits mean the same fused kernel ran.
        let widths: [IntOrPair] = [0, 0, 0, .init((0, 32))]
        let fused = MLXFast.scaledDotProductAttention(
            queries: MLX.padded(q, widths: widths), keys: MLX.padded(k, widths: widths),
            values: MLX.padded(v, widths: widths), scale: scale, windowSize: 5,
            mask: mask.map { .array($0) } ?? .none, forceFused: true
        )[.ellipsis, ..<32]
        #expect((output .== fused).all().item(Bool.self))
    }

    @Test(
        "On the CPU, window blocks match the full mask",
        arguments: [DType.float32, .bfloat16], [32, 64])
    func cpuBlocks(dtype: DType, headDim: Int) {
        // A benchmark (12 heads, up to 1,000 tokens) measured 1.4e-2 in bfloat16 against float32,
        // for the blocks and for MLX's full CPU path alike.
        let tolerance: Float = dtype == .float32 ? 1e-5 : 2e-2
        // Nothing compiled runs here, so the CPU scope cannot leak into other tests.
        Device.withDefaultDevice(.cpu) {
            // Lengths on both sides of where blocks take over: 64, 68, 80 and 320 tokens.
            let cases = [
                (0, 1), (0, 63), (0, 64), (1, 5), (1, 67), (1, 68), (4, 6), (4, 40), (4, 79),
                (4, 80), (4, 97), (64, 300), (64, 319), (64, 320), (64, 333), (64, 500),
            ]
            var seed: UInt64 = 4000
            for (halfWindow, length) in cases {
                for padded in [false, true] {
                    seed += 3
                    let mask = padded ? paddingMask(length: length) : nil
                    // Built as the model builds them: a transposed view of [batch, length, heads, dim].
                    let shape = [padded ? 4 : 2, length, 2, headDim]
                    let qkv = (0 ..< 3).map {
                        MLXRandom.normal(shape, key: MLXRandom.key(seed + UInt64($0)))
                            .asType(dtype).transposed(0, 2, 1, 3)
                    }
                    let (q, k, v) = (qkv[0], qkv[1], qkv[2])
                    let scale = 1 / Float(headDim).squareRoot()
                    let blocks = blockedWindowAttention(
                        queries: q, keys: k, values: v, scale: scale, halfWindow: halfWindow,
                        keyMask: keyMask(mask))
                    let output = bidirectionalAttention(
                        queries: q, keys: k, values: v, scale: scale, halfWindow: halfWindow,
                        keyMask: keyMask(mask))
                    let expected = reference(
                        q, k, v, scale: scale, halfWindow: halfWindow, paddingMask: mask)
                    let label = "window \(halfWindow), length \(length), padded \(padded)"

                    #expect(blocks.shape == q.shape && blocks.dtype == dtype, "\(label)")
                    #expect(allFinite(blocks) && allFinite(output), "\(label)")
                    #expect(
                        relativeError(blocks, expected, paddingMask: mask) <= tolerance, "\(label)")
                    #expect(
                        relativeError(output, expected, paddingMask: mask) <= tolerance, "\(label)")
                    if usesWindowBlocks(length: length, halfWindow: halfWindow) {
                        #expect((output .== blocks).all().item(Bool.self), "\(label)")
                    }
                }
            }
        }
    }

    @Test("Blocks start at twice a block's key span")
    func windowBlocksThreshold() {
        for (length, halfWindow, blocks) in [
            (67, 1, false), (68, 1, true), (79, 4, false), (80, 4, true), (319, 64, false),
            (320, 64, true), (100, Int.max, false),
        ] {
            #expect(usesWindowBlocks(length: length, halfWindow: halfWindow) == blocks)
        }
    }

    @Test("On the CPU, blocks detect a window one key narrower on each side")
    func narrowerWindowInBlocks() {
        Device.withDefaultDevice(.cpu) {
            let (q, k, v) = randomInputs(
                batch: 1, length: 333, headDim: 32, seed: 5000, dtype: .float32)
            let scale = 1 / Float(32).squareRoot()
            let narrower = blockedWindowAttention(
                queries: q, keys: k, values: v, scale: scale, halfWindow: 63, keyMask: nil)
            let expected = reference(q, k, v, scale: scale, halfWindow: 64, paddingMask: nil)
            #expect(relativeError(narrower, expected, paddingMask: nil) > 1e-3)
        }
    }
}
