// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

// Keep the two verification rows as separate matvecs. Collapsing them into a
// matrix picks a different reduction in MLX and can change a greedy token.
func projectRows(_ layer: Linear, _ x: MLXArray) -> MLXArray {
    let paired = x.dim(1) == 2
    // A single FP32 vocabulary row can read BF16 scales directly, too.
    guard x.dim(0) == 1, paired || (x.dim(1) == 1 && x.dtype == .float32)
    else { return layer(x) }
    // A batched dense product can change the reduction for small decay and beta outputs.
    if paired, !(layer is QuantizedLinear) {
        return concatenated([layer(x[0..., ..<1]), layer(x[0..., 1...])], axis: 1)
    }
    guard type(of: layer) == QuantizedLinear.self, let q = layer as? QuantizedLinear,
        q.mode == .affine, q.bias == nil
    else { return layer(x) }
    let width = x.dim(-1)
    let rows = q.weight.dim(0)
    let minRows = q.bits == 8 ? 1536 : 8192
    if rows >= minRows, !layer.training, nemoHasTensorOps,
        Device.defaultDevice().deviceType == .gpu,
        q.groupSize == 64,
        q.bits == 4 || q.bits == 8, x.dtype == .bfloat16 || x.dtype == .float32,
        q.weight.dtype == .uint32,
        let biases = q.biases, biases.dtype == .bfloat16, q.scales.dtype == biases.dtype,
        width > 0, width.isMultiple(of: 512), rows.isMultiple(of: 8),
        q.weight.shape == [rows, width / (32 / q.bits)],
        q.scales.shape == [rows, width / 64], biases.shape == q.scales.shape,
        rows <= Int(Int32.max) / width
    {
        return pairProjection(
            [x, q.weight, q.scales, biases, MLXArray([Int32(width), Int32(rows)])],
            template: [("T", x.dtype), ("Bits", q.bits), ("Pair", paired)],
            grid: (rows * 8, 1, 1), threadGroup: (rows >= 65536 ? 256 : 64, 1, 1),
            outputShapes: [[1, x.dim(1), rows]], outputDTypes: [x.dtype])[0]
    }
    guard paired else { return layer(x) }
    return quantizedMM(
        x.swappedAxes(0, 1), q.weight.expandedDimensions(axis: 0),
        scales: q.scales.expandedDimensions(axis: 0),
        biases: q.biases?.expandedDimensions(axis: 0), transpose: true, groupSize: q.groupSize,
        bits: q.bits, mode: q.mode
    ).swappedAxes(0, 1)
}

// Compute both rows with the reduction used by the single-vector affine kernel.
// Each lane reads its packed weights once and accumulates both dot products.
private let pairProjection = MLXFast.metalKernel(
    name: "nemo_pair_projection", inputNames: ["x", "w", "scales", "biases", "sizes"],
    outputNames: ["y"],
    source: """
        constexpr int count = 64 / Bits;
        const int width = sizes[0], rows = sizes[1];
        const int lane = thread_index_in_simdgroup;
        const int base = thread_position_in_grid.x / 32 * 4;
        float2 sums[4] = {};
        for (int k = lane * count; k < width; k += 32 * count) {
            float2 values[count];
            float2 total = 0;
            for (int i = 0; i < count; ++i) {
                values[i] = float2(x[k + i], Pair ? float(x[width + k + i]) : 0.f);
                if (Bits == 8) total += values[i];
            }
            if (Bits == 4) {
                for (int i = 0; i < count; i += 4)
                    total += values[i] + values[i+1] + values[i+2] + values[i+3];
            }
            for (int r = 0; r < 4; ++r) {
                const int pos = (base + r) * width + k;
                uint2 packed = reinterpret_cast<const device uint2*>(w)[pos / count];
                float2 dot = 0;
                float2 products[count];
                for (int i = 0; i < count; ++i) {
                    constexpr int perWord = 32 / Bits;
                    uint code = (packed[i / perWord] >> (Bits * (i % perWord))) & ((1u << Bits) - 1);
                    products[i] = values[i] * float(code);
                }
                if (Bits == 4) {
                    for (int i = 0; i < count; i += 4)
                        dot += products[i] + products[i+1] + products[i+2] + products[i+3];
                } else {
                    for (int i = 0; i < count; ++i) dot += products[i];
                }
                sums[r] += float(scales[pos / 64]) * dot + total * float(biases[pos / 64]);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float2 result = simd_sum(sums[r]);
            if (lane == 0) {
                y[base + r] = T(result.x);
                if (Pair) y[rows + base + r] = T(result.y);
            }
        }
        """)
