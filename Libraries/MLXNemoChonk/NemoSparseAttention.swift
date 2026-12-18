// Copyright © 2026 Apple Inc.

import MLX

#if canImport(Metal)
import Metal
#endif

let nemoHasTensorOps: Bool = {
    #if canImport(Metal) && compiler(>=6.2)
    if #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) {
        return MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true
    }
    #endif
    return false
}()

// One SIMD group processes the 16 heads of a query. The score pass tiles over
// selected keys, the value pass over output channels. Neither expands the KV cache.
private let sparseTile = MLXFast.metalKernel(
    name: "nemo_sparse_tile", inputNames: ["lhs", "kv", "indices", "sizes"],
    outputNames: ["out"],
    source: """
        using namespace mpp::tensor_ops;
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        auto a = op.get_left_input_cooperative_tensor<T, T, float>();
        auto b = op.get_right_input_cooperative_tensor<T, T, float>();
        using Left = decltype(op.get_left_input_cooperative_tensor<T, T, float>());
        using Right = decltype(op.get_right_input_cooperative_tensor<T, T, float>());
        auto c = op.get_destination_cooperative_tensor<Left, Right, float>();
        const int token = threadgroup_position_in_grid.y;
        const int col = 32 * threadgroup_position_in_grid.x;
        const int count = sizes;
        const int depth = Scores ? D : count;
        const int width = Scores ? count : D;
        const auto rows = indices + token * count;
        for (int i = 0; i < c.get_capacity(); ++i) c[i] = 0;
        for (int k = 0; k < depth; k += 32) {
            for (int i = 0; i < a.get_capacity(); ++i) {
                auto p = a.get_multidimensional_index(i);
                a[i] = lhs[(token * 16 + p[1]) * depth + k + p[0]];
            }
            for (int i = 0; i < b.get_capacity(); ++i) {
                auto p = b.get_multidimensional_index(i);
                int row = Scores ? col + p[0] : k + p[1];
                int d = Scores ? k + p[1] : col + p[0];
                b[i] = kv[rows[row] * D + d];
            }
            op.run(a, b, c);
        }
        for (int i = 0; i < c.get_capacity(); ++i) {
            auto p = c.get_multidimensional_index(i);
            out[(token * 16 + p[1]) * width + col + p[0]] = T(float(c[i]));
        }
        """,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")

func nemoSparseAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, indices: MLXArray, scale: Float
) -> MLXArray? {
    let t = queries.dim(2)
    let d = queries.dim(3)
    let count = indices.dim(-1)
    guard nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu,
        queries.dim(0) == 1, queries.dim(1) == 16, d == 256,
        queries.dtype == .bfloat16 || queries.dtype == .float16,
        keys.dtype == queries.dtype, values.dtype == queries.dtype,
        keys.dim(0) == 1, keys.dim(1) == 1, keys.dim(3) == d, values.shape == keys.shape,
        indices.shape == [1, 1, t, count], count > 0, count <= 2048, count.isMultiple(of: 32)
    else { return nil }

    func multiply(_ lhs: MLXArray, _ kv: MLXArray, scores: Bool) -> MLXArray {
        let width = scores ? count : d
        return sparseTile(
            [lhs, kv, indices, MLXArray(count)],
            template: [
                ("T", queries.dtype), ("D", d), ("Scores", scores),

            ],
            grid: (width, t, 1), threadGroup: (32, 1, 1),
            outputShapes: [[1, t, 16, width]],
            outputDTypes: [queries.dtype])[0]
    }
    let logits = multiply(queries.swappedAxes(1, 2), keys, scores: true)
    let probs = softmax(logits.asType(.float32) * scale, axis: -1).asType(queries.dtype)
    return multiply(probs, values, scores: false).swappedAxes(1, 2)
}

// Bound FP32 scores to 32 MiB. A short last tile can switch to decode precision.
func nemoIndexTileSize(rows: Int, batch: Int, width: Int) -> Int {
    let limit = max(1, min(512, (8 * 1024 * 1024) / batch / width))
    let tiles = max(1, (rows + limit - 1) / limit)
    return max(1, (rows + tiles - 1) / tiles)
}

// Accumulate the four index heads in registers. Only the final causal scores
// cross the memory boundary, even when the prefix is much longer than the tile.
private let indexTile = MLXFast.metalKernel(
    name: "nemo_index_tile", inputNames: ["q", "keys", "weights", "sizes"],
    outputNames: ["out"],
    source: """
        using namespace mpp::tensor_ops;
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        auto a = op.get_left_input_cooperative_tensor<T, T, float>();
        auto b = op.get_right_input_cooperative_tensor<T, T, float>();
        using Left = decltype(op.get_left_input_cooperative_tensor<T, T, float>());
        using Right = decltype(op.get_right_input_cooperative_tensor<T, T, float>());
        auto c = op.get_destination_cooperative_tensor<Left, Right, float>();
        auto scores = op.get_destination_cooperative_tensor<Left, Right, float>();
        const int rows = sizes[0], cols = sizes[1];
        const int row = 16 * threadgroup_position_in_grid.y;
        const int col = 32 * threadgroup_position_in_grid.x;
        for (int i = 0; i < scores.get_capacity(); ++i) scores[i] = 0;
        for (int h = 0; h < 4; ++h) {
            for (int i = 0; i < c.get_capacity(); ++i) c[i] = 0;
            for (int k = 0; k < 128; k += 16) {
                for (int i = 0; i < a.get_capacity(); ++i) {
                    auto p = a.get_multidimensional_index(i);
                    int r = min(row + int(p[1]), rows - 1);
                    a[i] = q[(r * 4 + h) * 128 + k + p[0]];
                }
                for (int i = 0; i < b.get_capacity(); ++i) {
                    auto p = b.get_multidimensional_index(i);
                    int j = min(col + int(p[1]), cols - 1);
                    b[i] = keys[j * 128 + k + p[0]];
                }
                op.run(a, b, c);
            }
            for (int i = 0; i < c.get_capacity(); ++i) {
                auto p = c.get_multidimensional_index(i);
                int r = min(row + int(p[1]), rows - 1);
                // Round each product before adding the next head to preserve top-k ties.
                scores[i] += fma(max(float(c[i]), 0.0f), float(weights[r * 4 + h]), 0.0f);
            }
        }
        for (int i = 0; i < scores.get_capacity(); ++i) {
            auto p = scores.get_multidimensional_index(i);
            int r = row + p[1], j = col + p[0];
            if (r < rows && j < cols)
                out[r * cols + j] = OutT(j <= sizes[2] + r ? float(scores[i]) : -INFINITY);
        }
        """,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")

func nemoCausalIndexScores(
    _ q: MLXArray, _ keys: MLXArray, _ weights: MLXArray, offset: Int? = nil,
    roundScores: Bool = false
) -> MLXArray? {
    let t = q.dim(1)
    let n = keys.dim(2)
    guard nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu,
        t >= 8, n >= t, q.shape == [1, t, 4, 128], keys.shape == [1, 1, n, 128],
        q.dtype == .bfloat16 || q.dtype == .float16, keys.dtype == q.dtype,
        weights.shape == [1, t, 4], weights.dtype == .float32
    else { return nil }
    return indexTile(
        [
            q, keys, roundScores ? weights.asType(q.dtype) : weights,
            MLXArray([Int32(t), Int32(n), Int32(offset ?? (n - t))]),
        ], template: [("T", q.dtype), ("OutT", roundScores ? q.dtype : DType.float32)],
        grid: ((n + 31) / 32 * 32, (t + 15) / 16, 1), threadGroup: (32, 1, 1),
        outputShapes: [[1, 1, t, n]], outputDTypes: [roundScores ? q.dtype : .float32])[0]
}

// Each SIMD group follows one strided subset of the selected token positions.
// The second pass combines partial softmax results without gathering K and V.
private let indexedAttention = MLXFast.metalKernel(
    name: "nemo_indexed_attention",
    inputNames: ["q", "k", "v", "ids", "scale"], outputNames: ["partial", "peak", "mass"],
    source: """
        const int lane = thread_index_in_simdgroup;
        const int head = thread_position_in_grid.x / 32;
        const int block = thread_position_in_grid.y;
        const int slot = head * 128 + block;
        float query[8], acc[8] = {};
        for (int i = 0; i < 8; ++i)
            query[i] = float(q[head * 256 + lane * 8 + i]) * scale;
        float high = -INFINITY, total = 0;
        // Match SDPA rounding before merging the 128 partial softmax results.
        for (int i = block; i < 2048; i += 128) {
            const uint row = ids[i] * 256 + lane * 8;
            float score = 0;
            for (int j = 0; j < 8; ++j) score += query[j] * float(k[row+j]);
            score = simd_sum(score);
            float next = max(high, score);
            float keep = fast::exp(high - next), add = fast::exp(score - next);
            for (int j = 0; j < 8; ++j)
                acc[j] = fma(keep, acc[j], add * float(v[row+j]));
            total = fma(total, keep, add);
            high = next;
        }
        if (lane == 0) {
            peak[slot] = high;
            mass[slot] = total;
        }
        for (int i = 0; i < 8; ++i) partial[slot * 256 + lane * 8 + i] = T(acc[i]);
        """)

private let mergeAttention = MLXFast.metalKernel(
    name: "nemo_merge_attention", inputNames: ["partial", "peak", "mass"], outputNames: ["y"],
    source: """
        const int lane = thread_index_in_simdgroup;
        const int head = thread_position_in_grid.y;
        const int column = thread_position_in_grid.x / 32 * 8;
        const int first = head * 128 + lane;
        float high = peak[first];
        for (int i = 32; i < 128; i += 32) high = max(high, peak[first+i]);
        high = simd_max(high);
        float total = 0, acc[8] = {};
        for (int i = first; i < first + 128; i += 32) {
            float w = fast::exp(peak[i] - high);
            total += w * mass[i];
            for (int j = 0; j < 8; ++j)
                acc[j] += w * float(partial[i * 256 + column + j]);
        }
        total = simd_sum(total);
        for (int j = 0; j < 8; ++j) {
            float value = simd_sum(acc[j]);
            if (lane == 0) y[head * 256 + column + j] = T(precise::divide(value, total));
        }
        """)

func nemoIndexedDecode(
    query: MLXArray, keys: MLXArray, values: MLXArray, indices: MLXArray, scale: Float
) -> MLXArray? {
    guard nemoHasTensorOps, Device.defaultDevice().deviceType == .gpu,
        query.shape == [1, 16, 1, 256], query.dtype == .bfloat16,
        keys.dtype == query.dtype, values.dtype == query.dtype, keys.shape == values.shape,
        keys.dim(0) == 1, keys.dim(1) == 1, keys.dim(3) == 256,
        keys.dim(2) <= Int(UInt32.max) / 256, indices.dtype == .uint32,
        indices.shape == [1, 1, 1, 2048]
    else { return nil }
    let parts = indexedAttention(
        [query, keys, values, indices, MLXArray(scale)], template: [("T", query.dtype)],
        grid: (512, 128, 1), threadGroup: (256, 1, 1),
        outputShapes: [[16, 128, 256], [16, 128], [16, 128]],
        outputDTypes: [query.dtype, .float32, .float32])
    return mergeAttention(
        parts, template: [("T", query.dtype)], grid: (1024, 16, 1), threadGroup: (128, 1, 1),
        outputShapes: [query.shape], outputDTypes: [query.dtype])[0]
}
