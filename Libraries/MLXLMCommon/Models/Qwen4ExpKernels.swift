// Copyright © 2026 Apple Inc.
//
// Metal kernels of the Qwen4Exp decode and MoE paths. Each one repeats the arithmetic of the
// mlx operations it replaces: the same dtype at every step, the same order of every sum and
// no fused multiply-add where mlx rounds in between, so the outputs match them bit for bit.

import Foundation
import MLX
import MLXNN

private final class Qwen4ExpKernels: Sendable {
    static let shared = Qwen4ExpKernels()

    let hyperConnectionDown: MLXFast.MLXFastKernel
    let hyperConnectionUp: MLXFast.MLXFastKernel
    let hyperConnectionDownSplit: MLXFast.MLXFastKernel
    let hyperConnectionUpSplit: MLXFast.MLXFastKernel
    let hyperConnectionInjectDown: MLXFast.MLXFastKernel
    let router: MLXFast.MLXFastKernel
    let gatedDeltaNet: MLXFast.MLXFastKernel
    let moeCombine: MLXFast.MLXFastKernel
    let moeCombineInject: MLXFast.MLXFastKernel
    let ngramEmbeddingFirst: MLXFast.MLXFastKernel
    let moeExpertsUp: MLXFast.MLXFastKernel
    let moeExpertsDown: MLXFast.MLXFastKernel
    let ngramEmbeddingNext: MLXFast.MLXFastKernel

    private init() {
        hyperConnectionDown = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_down",
            inputNames: ["h", "norm_weight", "w", "scales", "biases", "eps"],
            outputNames: ["normed", "down"], source: hyperConnectionDownSource,
            header: mlxOperationsHeader)
        hyperConnectionUp = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_up",
            inputNames: ["down", "normed", "w", "scales", "biases"],
            outputNames: ["mixed"], source: hyperConnectionUpSource, header: mlxOperationsHeader)
        let downInputs = ["h", "norm_weight", "w", "scales", "biases", "eps"]
        let upInputs = ["down", "normed", "w", "scales", "biases"]
        hyperConnectionDownSplit = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_down_split", inputNames: downInputs,
            outputNames: ["normed", "down"],
            source: hyperConnectionDownSplitSource(injecting: false), header: mlxOperationsHeader)
        hyperConnectionInjectDown = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_inject_down",
            inputNames: downInputs + ["y", "inject"],
            outputNames: ["normed", "down", "hyper"],
            source: hyperConnectionDownSplitSource(injecting: true), header: mlxOperationsHeader)
        hyperConnectionUpSplit = MLXFast.metalKernel(
            name: "qwen4_exp_hyper_connection_up_split", inputNames: upInputs,
            outputNames: ["mixed"], source: hyperConnectionUpSplitSource,
            header: mlxOperationsHeader)
        router = MLXFast.metalKernel(
            name: "qwen4_exp_router", inputNames: ["x", "w"], outputNames: ["logits"],
            source: routerSource)
        gatedDeltaNet = MLXFast.metalKernel(
            name: "qwen4_exp_gated_delta_net",
            inputNames: [
                "qkv", "z", "b", "a", "conv_state", "conv_w", "a_log", "dt_bias", "state_in",
                "norm_w", "scales", "params",
            ],
            outputNames: [
                "y", "new_conv_state", "state_out", "checkpoint_conv_state", "checkpoint_state",
            ],
            source: gatedDeltaNetSource,
            header: mlxOperationsHeader)
        let combine = ["sorted", "inverse", "logits", "shared_gate", "shared"]
        moeCombine = MLXFast.metalKernel(
            name: "qwen4_exp_moe_combine", inputNames: combine, outputNames: ["out"],
            source: moeCombineSource + moeCombineStore, header: mlxOperationsHeader)
        moeCombineInject = MLXFast.metalKernel(
            name: "qwen4_exp_moe_combine_inject", inputNames: combine + ["hyper", "inject"],
            outputNames: ["out"], source: moeCombineSource + moeCombineInjectStore,
            header: mlxOperationsHeader)
        moeExpertsUp = MLXFast.metalKernel(
            name: "qwen4_exp_moe_experts_up",
            inputNames: [
                "x", "idx", "gw", "gs", "gb", "uw", "us", "ub", "shw", "shs", "shb", "suw", "sus",
                "sub", "sgw", "sgs", "sgb",
            ],
            outputNames: ["act", "shared_gate"], source: moeExpertsUpSource,
            header: mlxOperationsHeader)
        moeExpertsDown = MLXFast.metalKernel(
            name: "qwen4_exp_moe_experts_down",
            inputNames: [
                "act", "shared_gate", "idx", "logits", "dw", "ds", "db", "sdw", "sds", "sdb",
                "hyper", "inject",
            ],
            outputNames: ["out"], source: moeExpertsDownSource, header: mlxOperationsHeader)
        let tables = (0 ..< ngramKernelHeads).flatMap { ["w\($0)", "s\($0)", "b\($0)"] }
        ngramEmbeddingFirst = MLXFast.metalKernel(
            name: "qwen4_exp_ngram_embedding_first", inputNames: ["history", "hash"] + tables,
            outputNames: ["out"], source: ngramEmbeddingSource(copiesPrevious: false))
        ngramEmbeddingNext = MLXFast.metalKernel(
            name: "qwen4_exp_ngram_embedding_next",
            inputNames: ["history", "hash"] + tables + ["previous"], outputNames: ["out"],
            source: ngramEmbeddingSource(copiesPrevious: true))
    }
}

/// mlx's `Sigmoid` and `LogAddExp` (kernels/unary_ops.h, binary_ops.h), and its 4-bit
/// `load_vector` and `qdot` (kernels/quantized.h).
private let mlxOperationsHeader = """
        template <typename T> inline T mlx_sigmoid(T x) {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
        }

        template <typename T> inline T mlx_logaddexp(T x, T y) {
            if (metal::isnan(x) || metal::isnan(y)) {
                return metal::numeric_limits<T>::quiet_NaN();
            }
            constexpr T inf = metal::numeric_limits<T>::infinity();
            T maxval = metal::max(x, y);
            T minval = metal::min(x, y);
            return (minval == -inf || maxval == inf)
                ? maxval : (maxval + log1p(metal::exp(minval - maxval)));
        }

        // mlx's 4-bit load_vector and qdot (kernels/quantized.h), for the same sums.
        template <typename T, int V>
        inline float load_vector4(const threadgroup T* x, thread float* x_thread) {
            float sum = 0;
            for (int i = 0; i < V; i += 4) {
                sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                x_thread[i] = x[i];
                x_thread[i + 1] = x[i + 1] / 16.0f;
                x_thread[i + 2] = x[i + 2] / 256.0f;
                x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
            return sum;
        }

        template <typename T, int V, typename P>
        inline float load_vector4_from(P x, thread float* x_thread) {
            float sum = 0;
            for (int i = 0; i < V; i += 4) {
                sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
                x_thread[i] = x[i];
                x_thread[i + 1] = x[i + 1] / 16.0f;
                x_thread[i + 2] = x[i + 2] / 256.0f;
                x_thread[i + 3] = x[i + 3] / 4096.0f;
            }
            return sum;
        }

        template <int V>
        inline float qdot4(
            const device uint8_t* w, const thread float* x_thread, float scale, float bias,
            float sum) {
            const device uint16_t* ws = (const device uint16_t*)w;
            float accum = 0;
            for (int i = 0; i < V / 4; i++) {
                accum +=
                    (x_thread[4 * i] * (ws[i] & 0x000f) + x_thread[4 * i + 1] * (ws[i] & 0x00f0)
                     + x_thread[4 * i + 2] * (ws[i] & 0x0f00)
                     + x_thread[4 * i + 3] * (ws[i] & 0xf000));
            }
            return scale * accum + sum * bias;
        }

        // mlx's affine qmv_wide for one row of a 4-bit matrix (kernels/quantized.h): 8 lanes
        // per row, each a strided subset of the groups, decoded 8 values at a time, then a
        // shuffle ladder. The sum is in the first lane of each 8.
        template <typename T, int GS, int K>
        inline float qdot_wide4(
            const device uint8_t* wrow, const device T* srow, const device T* brow,
            const threadgroup T* x, uint k_lane) {
            float result = 0;
            for (int g = k_lane; g < K / GS; g += 8) {
                float scale = srow[g];
                float bias = brow[g];
                for (int sc = 0; sc < GS / 8; sc++) {
                    const int k0 = g * GS + sc * 8;
                    const device uint8_t* wc = wrow + k0 / 2;
                    float sc2[2] = {scale, scale / 16.0f};
                    float w_dq[8];
                    for (int i = 0; i < 4; i++) {
                        w_dq[2 * i] = sc2[0] * (wc[i] & 0x0f) + bias;
                        w_dq[2 * i + 1] = sc2[1] * (wc[i] & 0xf0) + bias;
                    }
                    float acc = 0;
                    for (int i = 0; i < 8; i++) {
                        acc += static_cast<float>(x[k0 + i]) * w_dq[i];
                    }
                    result += acc;
                }
            }
            result += simd_shuffle_down(result, 4);
            result += simd_shuffle_down(result, 2);
            result += simd_shuffle_down(result, 1);
            return result;
        }

        // mlx's qmv_fast for one 4-bit row of KD values (kernels/quantized.h): per lane, 16
        // values of every 512, then a simd_sum. All lanes must call it.
        template <typename T, int GS, int KD>
        inline float qrow_fast(
            const device uint8_t* w, const device T* scales, const device T* biases,
            const threadgroup T* x, uint lane) {
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            const device uint8_t* ws = w + lane * 8;
            const device T* sl = scales + lane / (GS / V);
            const device T* bl = biases + lane / (GS / V);
            thread float x_thread[V];
            float result = 0;
            for (int k = 0; k < KD; k += BLOCK) {
                float sum = load_vector4<T, V>(x + k + lane * V, x_thread);
                result += qdot4<V>(ws, x_thread, float(sl[0]), float(bl[0]), sum);
                ws += BLOCK / 2;
                sl += BLOCK / GS;
                bl += BLOCK / GS;
            }
            return simd_sum(result);
        }

        // The lane's part of `qrow_fast`, before the simd_sum.
        template <typename T, int GS, int KD>
        inline float qrow_fast_lane(
            const device uint8_t* w, const device T* scales, const device T* biases,
            const threadgroup T* x, uint lane) {
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            const device uint8_t* ws = w + lane * 8;
            const device T* sl = scales + lane / (GS / V);
            const device T* bl = biases + lane / (GS / V);
            thread float x_thread[V];
            float result = 0;
            for (int k = 0; k < KD; k += BLOCK) {
                float sum = load_vector4<T, V>(x + k + lane * V, x_thread);
                result += qdot4<V>(ws, x_thread, float(sl[0]), float(bl[0]), sum);
                ws += BLOCK / 2;
                sl += BLOCK / GS;
                bl += BLOCK / GS;
            }
            return result;
        }
    """

/// Whether the decode kernels run for arrays of `dtype` on the default device.
private func runsDecodeKernels(_ dtype: DType) -> Bool {
    Device.defaultDevice().deviceType == .gpu && (dtype == .bfloat16 || dtype == .float16)
}

// MARK: - Hyper-connections

/// Grouped RMSNorm of `h` [G * D] times `norm_weight` (mlx's rms_single_row), then the 4-bit
/// down projection [N] (mlx's qmv_fast). 8 rows per threadgroup of 256 threads.
private let hyperConnectionDownSource = """
        constexpr int HC = G * D;
        constexpr int WORDS = HC / 8;
        // mlx's rms_single_row: per group, D / 4 threads square 4 values each, then a
        // simd_sum per simdgroup and one over the simdgroups. Each pass replays 256 of them.
        constexpr int READS = 4;
        constexpr int PASSES = HC / READS / 256;
        constexpr int SIMDS = D / READS / 32;
        threadgroup T normed_tg[HC];
        threadgroup float partial[HC / READS / 32];
        threadgroup float inv_rms[G];

        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint tg = threadgroup_position_in_grid.x;
        uint token = threadgroup_position_in_grid.y;
        h += token * HC;
        normed += token * HC;
        down += token * N;

        for (int p = 0; p < PASSES; p++) {
            int v = p * 256 + tid;
            float acc = 0.0f;
            for (int i = 0; i < READS; i++) {
                float x = static_cast<float>(h[v * READS + i]);
                acc += x * x;
            }
            acc = simd_sum(acc);
            if (lane == 0) partial[p * 8 + sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < G) {
            float acc = simd_sum(lane < SIMDS ? partial[sg * SIMDS + lane] : 0.0f);
            if (lane == 0) inv_rms[sg] = metal::precise::rsqrt(acc / D + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = tid; k < HC; k += 256) {
            T n = static_cast<T>(static_cast<float>(h[k]) * inv_rms[k / D]);
            T out = n * norm_weight[k];
            normed_tg[k] = out;
            if (tg == 0) normed[k] = out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (WIDE) {
            // mlx's qmv_wide, as it runs two or more rows: 4 rows per simdgroup.
            int row = tg * 32 + sg * 4 + lane / 8;
            float result = 0;
            if (row < N) {
                result = qdot_wide4<T, GS, HC>(
                    (const device uint8_t*)(w + row * WORDS), scales + row * (HC / GS),
                    biases + row * (HC / GS), normed_tg, lane % 8);
            }
            if (lane % 8 == 0 && row < N) down[row] = static_cast<T>(result);
            return;
        }

        // mlx's qmv_fast, as it runs one row: per lane, 16 values of every 512, then a
        // simd_sum. One row per simdgroup.
        int row = tg * 8 + sg;
        if (row < N) {
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            const device uint8_t* ws = (const device uint8_t*)(w + row * WORDS) + lane * 8;
            const device T* sl = scales + row * (HC / GS) + lane / (GS / V);
            const device T* bl = biases + row * (HC / GS) + lane / (GS / V);
            thread float x_thread[V];
            float result = 0;
            for (int k = 0; k < HC; k += BLOCK) {
                float sum = load_vector4<T, V>(normed_tg + k + lane * V, x_thread);
                result += qdot4<V>(ws, x_thread, float(sl[0]), float(bl[0]), sum);
                ws += BLOCK / 2;
                sl += BLOCK / GS;
                bl += BLOCK / GS;
            }
            result = simd_sum(result);
            if (lane == 0) down[row] = static_cast<T>(result);
        }
    """

/// silu(down[:LR] / G), the 4-bit up projection [G * D] (mlx's qmv_impl), then the mean over
/// the G streams of sigmoid(up) * normed. One simdgroup per output column.
private let hyperConnectionUpSource = """
        constexpr int WORDS = LR / 8;
        constexpr int GROUPS = LR / GS;
        threadgroup T gate_tg[LR];
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint token = threadgroup_position_in_grid.y;
        down += token * N;
        normed += token * G * D;
        mixed += token * D;
        for (int i = tid; i < LR; i += 256) {
            T t = down[i] / static_cast<T>(G);
            gate_tg[i] = t * mlx_sigmoid(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int d = threadgroup_position_in_grid.x * 8 + sg;
        if (WIDE) {
            // mlx's qmv_wide, as it runs two or more rows: stream s in lanes 8s to 8s + 7.
            int s = lane / 8;
            float result = 0;
            if (s < G) {
                int row = s * D + d;
                result = qdot_wide4<T, GS, LR>(
                    (const device uint8_t*)(w + row * WORDS), scales + row * GROUPS,
                    biases + row * GROUPS, gate_tg, lane % 8);
            }
            T total = 0;
            for (int s = 0; s < G; s++) {
                T up = static_cast<T>(simd_shuffle(result, s * 8));
                T product = mlx_sigmoid(up) * normed[s * D + d];
                total = s == 0 ? product : static_cast<T>(total + product);
            }
            if (lane == 0) mixed[d] = total * static_cast<T>(1.0f / G);
            return;
        }

        // mlx's qmv_impl for K <= 256, as it runs one row: per lane, the 8 values from
        // lane * 8, then a simd_sum.
        constexpr int V = 8;
        bool active = lane * V < LR;
        thread float x_thread[V];
        float sum = active ? load_vector4<T, V>(gate_tg + lane * V, x_thread) : 0.0f;
        T total = 0;
        for (int s = 0; s < G; s++) {
            int row = s * D + d;
            float result = 0;
            if (active) {
                const device uint8_t* wl = (const device uint8_t*)(w + row * WORDS) + lane * 4;
                int g = row * GROUPS + lane / (GS / V);
                result = qdot4<V>(wl, x_thread, float(scales[g]), float(biases[g]), sum);
            }
            T up = static_cast<T>(simd_sum(result));
            T product = mlx_sigmoid(up) * normed[row];
            total = s == 0 ? product : static_cast<T>(total + product);
        }
        if (lane == 0) mixed[d] = total * static_cast<T>(1.0f / G);
    """

/// One token of ``hyperConnectionDownSource`` with each row's 512-value blocks in parallel:
/// a simdgroup per (row, block) computes the block's `qdot`, then each row adds its blocks in
/// qmv_fast's order. 1024 threads, the grouped RMSNorm as `rms_single_row` reduces it.
private func hyperConnectionDownSplitSource(injecting: Bool) -> String {
    // With `injecting`, `h` is first updated as the compiled inject rounds it:
    // h + y * (2 * sigmoid(inject / G)), per stream. The new streams go to `hyper`.
    let read =
        injecting
        ? "(h[k] + y[k % D] * scale_tg[k / D])"
        : "h[k]"
    let prologue =
        injecting
        ? """
            threadgroup T scale_tg[G];
            if (tid < G) {
                #pragma clang fp contract(off)
                scale_tg[tid] = static_cast<T>(2) * mlx_sigmoid(inject[tid] / static_cast<T>(G));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """ : ""
    return """
            constexpr int HC = G * D;
            constexpr int WORDS = HC / 8;
            constexpr int READS = 4;
            constexpr int SIMDS = D / READS / 32;
            constexpr int V = 16;
            constexpr int BLOCK = V * 32;
            constexpr int BLOCKS = HC / BLOCK;
            constexpr int UNITS = RPT * BLOCKS;
            threadgroup float partial[HC / READS / 32];
            threadgroup float inv_rms[G];
            threadgroup float parts[UNITS][32];

            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tg = threadgroup_position_in_grid.x;
            \(prologue)
            // The streams, as `T`: with an inject, the updated ones.
            #define HV(k) static_cast<T>(\(read))
            for (int base = 0; base < HC / READS; base += 1024) {
                int v = base + tid;
                if (v < HC / READS) {
                    float acc = 0.0f;
                    for (int i = 0; i < READS; i++) {
                        #pragma clang fp contract(off)
                        int k = v * READS + i;
                        float x = static_cast<float>(HV(k));
                        acc += x * x;
                    }
                    acc = simd_sum(acc);
                    if (lane == 0) partial[v / 32] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < G) {
                float acc = simd_sum(lane < SIMDS ? partial[sg * SIMDS + lane] : 0.0f);
                if (lane == 0) inv_rms[sg] = metal::precise::rsqrt(acc / D + eps[0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg == 0) {
                for (int k = tid; k < HC; k += 1024) {
                    #pragma clang fp contract(off)
                    T hk = HV(k);
                    \(injecting ? "hyper[k] = hk;" : "")
                    normed[k] = static_cast<T>(static_cast<float>(hk) * inv_rms[k / D]) * norm_weight[k];
                }
            }

            // Each simdgroup: (row, block) units, the normed block computed on the fly.
            for (int u = sg; u < UNITS; u += 32) {
                int row = tg * RPT + u / BLOCKS;
                int b = u % BLOCKS;
                if (row >= N) break;
                int k0 = b * BLOCK + lane * V;
                thread T xs[V];
                for (int i = 0; i < V; i++) {
                    #pragma clang fp contract(off)
                    int k = k0 + i;
                    T hk = HV(k);
                    xs[i] = static_cast<T>(static_cast<float>(hk) * inv_rms[k / D]) * norm_weight[k];
                }
                thread float x_thread[V];
                float sum = load_vector4_from<T, V>(xs, x_thread);
                const device uint8_t* ws = (const device uint8_t*)(w + row * WORDS) + k0 / 2;
                int g = row * (HC / GS) + k0 / GS;
                parts[u][lane] = qdot4<V>(ws, x_thread, float(scales[g]), float(biases[g]), sum);
            }
            #undef HV
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int row = tg * RPT + sg;
            if (sg < RPT && row < N) {
                float result = 0;
                for (int i = 0; i < BLOCKS; i++) result += parts[sg * BLOCKS + i][lane];
                result = simd_sum(result);
                if (lane == 0) down[row] = static_cast<T>(result);
            }
        """
}

/// The rows one threadgroup of the split down kernel projects: its (row, block) partial sums
/// fill at most 16 KB.
private func qwen4ExpHyperConnectionRows(width: Int) -> Int {
    Swift.max(1, Swift.min(32, 128 / (width / 512)))
}

/// One token of ``hyperConnectionUpSource`` with a simdgroup per (column, stream); each column
/// then adds its streams in order.
private let hyperConnectionUpSplitSource = """
        constexpr int WORDS = LR / 8;
        constexpr int GROUPS = LR / GS;
        constexpr int COLS = 8 / G;
        threadgroup T gate_tg[LR];
        threadgroup T products[8];
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        for (int i = tid; i < LR; i += 256) {
            T t = down[i] / static_cast<T>(G);
            gate_tg[i] = t * mlx_sigmoid(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int s = sg % G;
        int d = threadgroup_position_in_grid.x * COLS + sg / G;
        int row = s * D + d;
        constexpr int V = 8;
        bool active = lane * V < LR;
        thread float x_thread[V];
        float sum = active ? load_vector4<T, V>(gate_tg + lane * V, x_thread) : 0.0f;
        float result = 0;
        if (active) {
            const device uint8_t* wl = (const device uint8_t*)(w + row * WORDS) + lane * 4;
            int g = row * GROUPS + lane / (GS / V);
            result = qdot4<V>(wl, x_thread, float(scales[g]), float(biases[g]), sum);
        }
        T up = static_cast<T>(simd_sum(result));
        if (lane == 0) products[sg] = mlx_sigmoid(up) * normed[row];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0 && lane == 0) {
            T total = 0;
            for (int i = 0; i < G; i++) {
                T product = products[sg + i];
                total = i == 0 ? product : static_cast<T>(total + product);
            }
            mixed[d] = total * static_cast<T>(1.0f / G);
        }
    """

/// The most token rows the decode kernels take: up to it, mlx runs each row through the same
/// matrix-vector arithmetic, and its gated delta step runs token by token.
let qwen4ExpKernelRows = 8

/// Whether ``qwen4ExpHyperConnection(_:normWeight:eps:down:up:streams:lowrank:)`` runs for
/// the rows of `hyper` with these projections.
func qwen4ExpSupportsHyperConnection(
    _ hyper: MLXArray, normWeight: MLXArray, down: Linear, up: Linear, streams: Int,
    lowrank: Int
) -> Bool {
    let width = hyper.dim(-1)
    let d = width / max(streams, 1)
    let tokens = hyper.size / max(width, 1)
    guard runsDecodeKernels(hyper.dtype), tokens <= qwen4ExpKernelRows,
        normWeight.dtype == hyper.dtype, [1, 2, 4, 8].contains(streams), d * streams == width,
        tokens == 1 || streams <= 4,
        d % 128 == 0, d <= 4096, width % 1024 == 0, lowrank % 8 == 0, lowrank <= 256,
        let down = down as? QuantizedLinear, let up = up as? QuantizedLinear
    else { return false }
    return [down, up].allSatisfy { linear in
        type(of: linear) == QuantizedLinear.self && linear.mode == .affine && linear.bits == 4
            && [32, 64, 128].contains(linear.groupSize) && linear.bias == nil
            && linear.biases != nil && linear.scales.dtype == hyper.dtype
            && linear.biases?.dtype == hyper.dtype
    } && down.shape.1 == width && down.shape.0 >= lowrank && up.shape == (width, lowrank)
        && lowrank % up.groupSize == 0
}

/// The hyper-connection mixer of a few rows in two kernels instead of eight.
///
/// - Parameters:
///   - hyper: `[..., streams * d]`, the streams of up to ``qwen4ExpKernelRows`` tokens.
///   - down: the 4-bit down projection, `lowrank` gate rows then the inject rows.
/// - Returns: the mixed streams `[tokens, d]` and the down projection `[tokens, rows]`.
func qwen4ExpHyperConnection(
    _ hyper: MLXArray, normWeight: MLXArray, eps: Float, down: Linear, up: Linear,
    streams: Int, lowrank: Int
) -> (mixed: MLXArray, down: MLXArray) {
    let down = down as! QuantizedLinear
    let up = up as! QuantizedLinear
    let width = hyper.dim(-1)
    let tokens = hyper.size / width
    let d = width / streams
    let rows = down.shape.0
    let dtype = hyper.dtype
    // mlx reduces two or more rows with qmv_wide, one row with qmv_fast and qmv.
    let wide = tokens > 1
    let blocks = width / 512
    if !wide, width % 512 == 0, blocks <= 128 {
        let kernels = Qwen4ExpKernels.shared
        let rowsPerGroup = qwen4ExpHyperConnectionRows(width: width)
        let first = kernels.hyperConnectionDownSplit(
            [
                hyper.reshaped(-1), normWeight, down.weight, down.scales, down.biases!,
                MLXArray([eps]),
            ],
            template: [
                ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("GS", down.groupSize),
                ("RPT", rowsPerGroup),
            ],
            grid: (1024 * ((rows + rowsPerGroup - 1) / rowsPerGroup), 1, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [[1, width], [1, rows]],
            outputDTypes: [dtype, dtype])
        let mixed = kernels.hyperConnectionUpSplit(
            [first[1], first[0], up.weight, up.scales, up.biases!],
            template: [
                ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("LR", lowrank),
                ("GS", up.groupSize),
            ],
            grid: (256 * (d * streams / 8), 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, d]],
            outputDTypes: [dtype])[0]
        return (mixed, first[1])
    }
    let first = Qwen4ExpKernels.shared.hyperConnectionDown(
        [
            hyper.reshaped(-1), normWeight, down.weight, down.scales, down.biases!,
            MLXArray([eps]),
        ],
        template: [
            ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("GS", down.groupSize),
            ("WIDE", wide),
        ],
        grid: (256 * ((rows + (wide ? 31 : 7)) / (wide ? 32 : 8)), tokens, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[tokens, width], [tokens, rows]],
        outputDTypes: [dtype, dtype])
    let mixed = Qwen4ExpKernels.shared.hyperConnectionUp(
        [first[1], first[0], up.weight, up.scales, up.biases!],
        template: [
            ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("LR", lowrank),
            ("GS", up.groupSize), ("WIDE", wide),
        ],
        grid: (256 * (d / 8), tokens, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[tokens, d]],
        outputDTypes: [dtype])[0]
    return (mixed, first[1])
}

/// Whether ``qwen4ExpHyperConnectionStep(_:injecting:inject:normWeight:eps:down:up:streams:lowrank:)``
/// runs: one token, with the projections ``qwen4ExpHyperConnection(_:normWeight:eps:down:up:streams:lowrank:)``
/// takes.
func qwen4ExpSupportsHyperConnectionStep(
    _ hyper: MLXArray, injecting y: MLXArray, inject: MLXArray, normWeight: MLXArray,
    down: Linear, up: Linear, streams: Int, lowrank: Int
) -> Bool {
    let width = hyper.dim(-1)
    return hyper.size == width && width % 512 == 0 && width / 512 <= 128
        && y.dtype == hyper.dtype && inject.dtype == hyper.dtype && y.size * streams == width
        && inject.size == streams
        && qwen4ExpSupportsHyperConnection(
            hyper, normWeight: normWeight, down: down, up: up, streams: streams, lowrank: lowrank)
}

/// The streams of one token after the inject of `y`, then their hyper-connection mixer, in
/// two kernels instead of three.
///
/// - Returns: the new streams `hyper + y * (2 * sigmoid(inject / streams))`, shaped as
///   `hyper`, the mixed streams `[1, d]` and the down projection `[1, rows]`.
func qwen4ExpHyperConnectionStep(
    _ hyper: MLXArray, injecting y: MLXArray, inject: MLXArray, normWeight: MLXArray, eps: Float,
    down: Linear, up: Linear, streams: Int, lowrank: Int
) -> (hyper: MLXArray, mixed: MLXArray, down: MLXArray) {
    let down = down as! QuantizedLinear
    let up = up as! QuantizedLinear
    let width = hyper.dim(-1)
    let d = width / streams
    let rows = down.shape.0
    let dtype = hyper.dtype
    let rowsPerGroup = qwen4ExpHyperConnectionRows(width: width)
    let kernels = Qwen4ExpKernels.shared
    let first = kernels.hyperConnectionInjectDown(
        [hyper, normWeight, down.weight, down.scales, down.biases!, MLXArray([eps]), y, inject],
        template: [
            ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("GS", down.groupSize),
            ("RPT", rowsPerGroup),
        ],
        grid: (1024 * ((rows + rowsPerGroup - 1) / rowsPerGroup), 1, 1),
        threadGroup: (1024, 1, 1),
        outputShapes: [[1, width], [1, rows], hyper.shape],
        outputDTypes: [dtype, dtype, dtype])
    let mixed = kernels.hyperConnectionUpSplit(
        [first[1], first[0], up.weight, up.scales, up.biases!],
        template: [
            ("T", dtype), ("G", streams), ("D", d), ("N", rows), ("LR", lowrank),
            ("GS", up.groupSize),
        ],
        grid: (256 * (width / 8), 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[1, d]],
        outputDTypes: [dtype])
    return (first[2], mixed[0], first[1])
}

// MARK: - Gated DeltaNet decode

/// One threadgroup of 1024 threads per value head, over S tokens in order: the depthwise conv
/// and its silu, the q and k RMSNorms, the decay and update rate, mlx's gated_delta_seq step
/// and the gated RMSNorm. With SPLIT > 0, also the states after the first SPLIT tokens.
private let gatedDeltaNetSource = """
        constexpr int C = 2 * HK * DK + HV * DV;
        constexpr int R = HV / HK;
        constexpr int NPT = DK / 32;
        constexpr int ROWS = DV / 32;
        uint h = threadgroup_position_in_grid.x;
        uint kh = h / R;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;

        threadgroup T raw[2 * DK + DV];
        threadgroup float qf[DK];
        threadgroup float kf[DK];
        threadgroup float gb[2];
        threadgroup T yt[DV];

        // The q, k and v channels of this head; the q and k channels of a key head are shared,
        // and its first value head stores their conv states.
        int c = tid < DK ? kh * DK + tid
            : tid < 2 * DK ? HK * DK + kh * DK + (tid - DK)
                           : 2 * HK * DK + h * DV + (tid - 2 * DK);
        bool channel = tid < 2 * DK + DV;
        bool stores = channel && (tid >= 2 * DK || h % R == 0);

        // The recurrent state of this simdgroup's dv rows, in registers across the tokens.
        float state[ROWS][NPT];
        for (int i = 0; i < ROWS; i++) {
            const device float* is = state_in + (h * DV + sg + 32 * i) * DK;
            for (int n = 0; n < NPT; ++n) state[i][n] = is[NPT * lane + n];
        }

        for (int t = 0; t < S; t++) {
            // The conv over the window of token t (mlx's depthwise_conv_1d), then silu.
            if (channel) {
                float acc = 0.0;
                for (int j = 0; j < KS; j++) {
                    int row = t + j;
                    T x = row < KS - 1 ? conv_state[row * C + c] : qkv[(row - (KS - 1)) * C + c];
                    acc += static_cast<float>(x) * conv_w[c * KS + j];
                }
                T conv = static_cast<T>(acc);
                raw[tid] = conv * mlx_sigmoid(conv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // q and k: RMSNorm without weight (mlx's rms_single_row, 4 values per lane), times
            // their scales. The decay and the update rate of the head.
            if (sg < 2) {
                const threadgroup T* x = raw + sg * DK;
                float acc = 0;
                float xs[DK / 32];
                for (int i = 0; i < DK / 32; i++) {
                    xs[i] = x[lane * (DK / 32) + i];
                    acc += xs[i] * xs[i];
                }
                acc = simd_sum(acc);
                float inv = metal::precise::rsqrt(
                    simd_sum(lane == 0 ? acc : 0.0f) / DK + params[0]);
                T scale = static_cast<T>(scales[sg]);
                threadgroup float* out = sg == 0 ? qf : kf;
                for (int i = 0; i < DK / 32; i++) {
                    out[lane * (DK / 32) + i] =
                        static_cast<float>(scale * static_cast<T>(xs[i] * inv));
                }
            } else if (sg == 2 && lane == 0) {
                T sp = mlx_logaddexp(
                    static_cast<T>(a[t * HV + h] + dt_bias[h]), static_cast<T>(0));
                gb[0] = metal::precise::exp(
                    -metal::precise::exp(static_cast<float>(a_log[h])) * static_cast<float>(sp));
                gb[1] = static_cast<float>(mlx_sigmoid(b[t * HV + h]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // mlx's gated_delta_seq step in float32: 4 dk values per lane, one dv row a pass.
            float g = gb[0];
            float beta = gb[1];
            for (int i = 0; i < ROWS; i++) {
                int r = sg + 32 * i;
                float kv_mem = 0.0f;
                for (int n = 0; n < NPT; ++n) {
                    state[i][n] = state[i][n] * g;
                    kv_mem += state[i][n] * kf[NPT * lane + n];
                }
                kv_mem = simd_sum(kv_mem);
                auto delta = (static_cast<float>(raw[2 * DK + r]) - kv_mem) * beta;
                float out = 0.0f;
                for (int n = 0; n < NPT; ++n) {
                    state[i][n] = state[i][n] + kf[NPT * lane + n] * delta;
                    out += state[i][n] * qf[NPT * lane + n];
                }
                out = simd_sum(out);
                if (lane == 0) yt[r] = static_cast<T>(out);
                if (t == SPLIT - 1) {
                    device float* cs = checkpoint_state + (h * DV + r) * DK;
                    for (int n = 0; n < NPT; ++n) cs[NPT * lane + n] = state[i][n];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // The gated RMSNorm of the head: rms_single_row with weight, then out * sigmoid(z)
            // in float32.
            if (sg == 0) {
                float acc = 0;
                for (int i = 0; i < DV / 32; i++) {
                    float x = yt[lane * (DV / 32) + i];
                    acc += x * x;
                }
                acc = simd_sum(acc);
                float inv = metal::precise::rsqrt(
                    simd_sum(lane == 0 ? acc : 0.0f) / DV + params[1]);
                for (int i = 0; i < DV / 32; i++) {
                    int r = lane * (DV / 32) + i;
                    T o = norm_w[r] * static_cast<T>(static_cast<float>(yt[r]) * inv);
                    float zg = mlx_sigmoid(static_cast<float>(z[(t * HV + h) * DV + r]));
                    y[(t * HV + h) * DV + r] = static_cast<T>(static_cast<float>(o) * zg);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < ROWS; i++) {
            device float* os = state_out + (h * DV + sg + 32 * i) * DK;
            for (int n = 0; n < NPT; ++n) os[NPT * lane + n] = state[i][n];
        }
        // The last KS - 1 rows of [conv_state, qkv], and those after the first SPLIT tokens.
        if (stores) {
            for (int j = 0; j < KS - 1; j++) {
                int row = S + j;
                new_conv_state[j * C + c] =
                    row < KS - 1 ? conv_state[row * C + c] : qkv[(row - (KS - 1)) * C + c];
                if (SPLIT > 0) {
                    row = SPLIT + j;
                    checkpoint_conv_state[j * C + c] =
                        row < KS - 1 ? conv_state[row * C + c] : qkv[(row - (KS - 1)) * C + c];
                }
            }
        }
    """

/// Whether ``qwen4ExpGatedDeltaNet(qkv:z:b:a:convState:convWeight:aLog:dtBias:state:normWeight:keyHeads:valueHeads:keyHeadDim:valueHeadDim:normEps:checkpointAfter:)``
/// runs: up to ``qwen4ExpKernelRows`` tokens of one sequence whose unfused step takes mlx's
/// fused gated delta kernel.
func qwen4ExpSupportsGatedDeltaNet(
    qkv: MLXArray, convState: MLXArray, state: MLXArray, convWeight: MLXArray,
    parameters: [MLXArray], keyHeads: Int, valueHeads: Int, keyHeadDim: Int,
    valueHeadDim: Int, sigmoidGate: Bool
) -> Bool {
    let dtype = qkv.dtype
    let kernelSize = convWeight.dim(1)
    return runsDecodeKernels(dtype) && qkv.dim(0) == 1 && qkv.dim(1) <= qwen4ExpKernelRows
        && sigmoidGate && valueHeads % keyHeads == 0
        && hasFastGatedDelta(
            keyHeads: keyHeads, keyDim: keyHeadDim, valueHeads: valueHeads,
            valueDim: valueHeadDim)
        && convState.dtype == dtype && convState.dim(0) == 1
        && convState.dim(1) == kernelSize - 1 && kernelSize >= 2
        && convWeight.dtype == dtype && state.dtype == .float32
        && state.shape == [1, valueHeads, valueHeadDim, keyHeadDim]
        && parameters.allSatisfy { $0.dtype == dtype }
}

/// The Gated DeltaNet step of a few tokens, from the input projections to the input of the
/// output projection, in one kernel instead of about a dozen.
///
/// - Parameter checkpointAfter: a token count; the states after those tokens come back too.
/// - Returns: the gated output `[1, tokens, valueHeads * valueHeadDim]`, the conv state and
///   the recurrent state, and with `checkpointAfter` the conv and recurrent checkpoint.
func qwen4ExpGatedDeltaNet(
    qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, convState: MLXArray,
    convWeight: MLXArray, aLog: MLXArray, dtBias: MLXArray, state: MLXArray,
    normWeight: MLXArray, keyHeads: Int, valueHeads: Int, keyHeadDim: Int,
    valueHeadDim: Int, normEps: Float, checkpointAfter: Int? = nil
) -> (y: MLXArray, convState: MLXArray, state: MLXArray, checkpoint: (MLXArray, MLXArray)?) {
    let dtype = qkv.dtype
    let tokens = qkv.dim(1)
    let kernelSize = convWeight.dim(1)
    let convShape = [1, kernelSize - 1, convState.dim(-1)]
    let split = checkpointAfter ?? 0
    // As the unfused step scales q and k and sets the epsilon of their norms.
    let invScale = pow(Float(keyHeadDim), -0.5)
    let out = Qwen4ExpKernels.shared.gatedDeltaNet(
        [
            qkv.reshaped(-1), z.reshaped(-1), b.reshaped(-1), a.reshaped(-1),
            convState.reshaped(-1), convWeight.reshaped(-1), aLog, dtBias, state, normWeight,
            MLXArray([invScale * invScale, invScale]),
            MLXArray([1e-6 * invScale * invScale, normEps]),
        ],
        template: [
            ("T", dtype), ("HK", keyHeads), ("HV", valueHeads), ("DK", keyHeadDim),
            ("DV", valueHeadDim), ("KS", kernelSize), ("S", tokens), ("SPLIT", split),
        ],
        grid: (1024 * valueHeads, 1, 1),
        threadGroup: (1024, 1, 1),
        outputShapes: [
            [1, tokens, valueHeads * valueHeadDim], convShape, state.shape,
            split > 0 ? convShape : [1], split > 0 ? state.shape : [1],
        ],
        outputDTypes: [dtype, dtype, .float32, dtype, .float32])
    return (out[0], out[1], out[2], split > 0 ? (out[3], out[4]) : nil)
}

// MARK: - MoE combine

/// One thread per (token, feature): mlx's softmax_single_row of the top-k logits (4 per lane,
/// fast::exp), then the weighted sum of the expert rows in route order and the gated shared
/// expert. The product and the sum are separate mlx operations: no fused multiply-add.
private let moeCombineSource = """
        uint f = thread_position_in_grid.x;
        uint t = thread_position_in_grid.y;
        auto x = logits + t * K;
        float maxval = Limits<float>::finite_min;
        for (int j = 0; j < K; j++) {
            maxval = (maxval < x[j]) ? x[j] : maxval;
        }
        float e[K];
        float lanes[K / 4];
        for (int l = 0; l < K / 4; l++) {
            float normalizer = 0;
            for (int i = 0; i < 4; i++) {
                e[4 * l + i] = fast::exp(x[4 * l + i] - maxval);
                normalizer += e[4 * l + i];
            }
            lanes[l] = normalizer;
        }
        float total = lanes[0];
        for (int l = 1; l < K / 4; l++) total += lanes[l];
        float inv = 1 / total;

        float acc = 0.0f;
        for (int j = 0; j < K; j++) {
            #pragma clang fp contract(off)
            uint row = inverse[t * K + j];
            acc += static_cast<float>(sorted[row * D + f]) * (e[j] * inv);
        }
        T gated = mlx_sigmoid(shared_gate[t]) * shared[t * D + f];
        T y = static_cast<T>(acc) + gated;
    """

private let moeCombineStore = """
        out[t * D + f] = y;
    """

/// The hyper-connection inject, as its compiled elementwise kernel rounds it.
private let moeCombineInjectStore = """
        for (int s = 0; s < G; s++) {
            #pragma clang fp contract(off)
            T scale = static_cast<T>(2) * mlx_sigmoid(inject[t * G + s] / static_cast<T>(G));
            out[(t * G + s) * D + f] = hyper[(t * G + s) * D + f] + y * scale;
        }
    """

/// Whether ``qwen4ExpMoECombine(sorted:inverseOrder:logits:sharedGate:shared:residual:)``
/// runs. With 4 or 8 routes, mlx's softmax adds at most two lane sums, in an order that does
/// not change the result.
func qwen4ExpSupportsMoECombine(
    sorted: MLXArray, inverseOrder: MLXArray, logits: MLXArray, sharedGate: MLXArray,
    shared: MLXArray
) -> Bool {
    let hidden = shared.dim(-1)
    let tokens = shared.size / hidden
    let k = logits.dim(-1)
    return runsDecodeKernels(shared.dtype) && sorted.dtype == shared.dtype
        && sharedGate.dtype == shared.dtype && [4, 8].contains(k) && logits.dtype == .float32
        && logits.size == tokens * k && sharedGate.size == tokens
        && sorted.size == tokens * k * hidden && inverseOrder.size == tokens * k
        && hidden % 256 == 0
}

/// Whether ``qwen4ExpMoECombine(sorted:inverseOrder:logits:sharedGate:shared:residual:)`` can
/// inject its output into these hyper-connection streams.
func qwen4ExpSupportsMoECombineInject(
    shared: MLXArray, hyper: MLXArray, inject: MLXArray, streams: Int
) -> Bool {
    hyper.dtype == shared.dtype && inject.dtype == shared.dtype && streams > 0
        && hyper.size == shared.size * streams
        && inject.size * shared.dim(-1) == shared.size * streams
}

/// The MoE output in one kernel instead of the softmax, the unsort gather, the float32
/// `[tokens, k, hidden]` product, its sum and the shared expert gate.
///
/// - Parameters:
///   - sorted: the expert rows `[routes, 1, hidden]`, in the order `inverseOrder` undoes.
///   - logits: float32 `[..., k]`, the top-k router logits.
///   - residual: the hyper-connection streams `[..., streams * hidden]` and their inject
///     `[..., streams]`.
/// - Returns: `y = (unsorted * softmax(logits)).sum(-2) + sigmoid(sharedGate) * shared`,
///   shaped as `shared`; with `residual`, the streams with `y` injected.
func qwen4ExpMoECombine(
    sorted: MLXArray, inverseOrder: MLXArray, logits: MLXArray, sharedGate: MLXArray,
    shared: MLXArray, residual: (hyper: MLXArray, inject: MLXArray, streams: Int)? = nil
) -> MLXArray {
    let hidden = shared.dim(-1)
    let tokens = shared.size / hidden
    var inputs = [
        sorted.reshaped(-1, hidden), inverseOrder.asType(.uint32).reshaped(-1),
        logits.reshaped(-1), sharedGate.reshaped(-1), shared.reshaped(-1, hidden),
    ]
    var template: [(String, any KernelTemplateArg)] = [
        ("T", shared.dtype), ("K", logits.dim(-1)), ("D", hidden),
    ]
    let streams = residual?.streams ?? 1
    if let residual {
        inputs += [residual.hyper.reshaped(-1), residual.inject.reshaped(-1)]
        template.append(("G", streams))
    }
    let kernels = Qwen4ExpKernels.shared
    return (residual == nil ? kernels.moeCombine : kernels.moeCombineInject)(
        inputs, template: template,
        grid: (hidden, tokens, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[tokens, streams * hidden]],
        outputDTypes: [shared.dtype]
    )[0].reshaped(residual?.hyper.shape ?? shared.shape)
}

// MARK: - N-gram embedding

/// The hash heads one kernel reads; a kernel takes at most 31 buffers, 3 per head.
private let ngramKernelHeads = 8

/// The heads of one n-gram order: the hash of the order's n-gram (mlx's int64 ops), then
/// row `hash % size` of each head's 4-bit table, as mlx's gather and `affine_dequantize`.
/// One thread per packed word; with `previous`, the heads of the lower orders are copied first.
private func ngramEmbeddingSource(copiesPrevious: Bool) -> String {
    let tables = (0 ..< ngramKernelHeads).map { h in
        "case \(h): val = w\(h)[offset]; scale = s\(h)[g]; bias = b\(h)[g]; break;"
    }.joined(separator: "\n            ")
    let copy =
        copiesPrevious
        ? """
            if (word < FIRST * WORDS) {
                for (int i = 0; i < 8; i++) {
                    out[token * WIDTH + word * 8 + i] = previous[token * FIRST * DIM + word * 8 + i];
                }
            }
        """ : ""
    return """
            constexpr int WORDS = DIM / 8;
            constexpr int WIDTH = (FIRST + HEADS) * DIM;
            uint word = thread_position_in_grid.x;
            uint t = thread_position_in_grid.y;
            uint length = threads_per_grid.y;
            uint token = thread_position_in_grid.z * length + t;
            \(copy)
            if (word >= HEADS * WORDS) return;
            uint head = word / WORDS;
            uint column = word % WORDS;

            // x[t], x[t-1], ...; past an EOS, older tokens read as EOS.
            auto x = history + thread_position_in_grid.z * (length + N - 1) + t;
            long tokens[N];
            tokens[0] = x[N - 1];
            tokens[1] = x[N - 2];
            for (int s = 2; s < N; s++) {
                tokens[s] = tokens[s - 1] == EOS ? long(EOS) : long(x[N - 1 - s]);
            }
            long mixed = tokens[0] * hash[0];
            for (int s = 1; s <= ORDER; s++) mixed = mixed ^ (tokens[s] * hash[s]);
            long table_row = mixed % hash[N + head];

            long offset = table_row * WORDS + column;
            long g = table_row * (DIM / GS) + (column * 8) / GS;
            uint val;
            T scale;
            T bias;
            switch (head) {
            \(tables)
            default: return;
            }
            device T* o = out + token * WIDTH + FIRST * DIM + head * DIM + column * 8;
            for (int i = 0; i < 8; i++) {
                uint8_t d = (val >> (4 * i)) & 0x0f;
                o[i] = scale * d + bias;
            }
        """
}

/// Whether ``qwen4ExpNGramEmbedding(history:tables:multipliers:sizes:ngramSize:headsPerNgram:eos:)``
/// runs for these tables: 4-bit affine tables of one dtype on the GPU.
func qwen4ExpSupportsNGramEmbedding(_ tables: [Embedding], headsPerNgram: Int) -> Bool {
    guard let first = tables.first as? QuantizedEmbedding, runsDecodeKernels(first.scales.dtype),
        headsPerNgram <= ngramKernelHeads, tables.count % headsPerNgram == 0
    else { return false }
    let dims = first.weight.dim(1) * 8
    return tables.allSatisfy { table in
        guard let table = table as? QuantizedEmbedding else { return false }
        return type(of: table) == QuantizedEmbedding.self && table.mode == .affine
            && table.bits == 4 && table.biases?.dtype == first.scales.dtype
            && table.scales.dtype == first.scales.dtype && table.weight.dim(1) * 8 == dims
            && dims % table.groupSize == 0 && table.groupSize % 8 == 0
            && table.groupSize == first.groupSize
    }
}

/// The n-gram embedding `[B, S, heads * dims]` in one kernel per n-gram order instead of the
/// int64 hash ops and four ops per table.
///
/// - Parameters:
///   - history: int32 `[B, ngramSize - 1 + S]`, the n-1 tokens before the new ones first.
///   - multipliers: the hash multipliers, one per n-gram position.
///   - sizes: the row count of each table.
func qwen4ExpNGramEmbedding(
    history: MLXArray, tables: [Embedding], multipliers: [Int64], sizes: [Int], ngramSize: Int,
    headsPerNgram: Int, eos: Int
) -> MLXArray {
    let tables = tables.map { $0 as! QuantizedEmbedding }
    let first = tables[0]
    let dtype = first.scales.dtype
    let dims = first.weight.dim(1) * 8
    let batch = history.dim(0)
    let length = history.dim(1) - (ngramSize - 1)
    let kernels = Qwen4ExpKernels.shared
    var out: MLXArray?
    for order in 1 ..< ngramSize {
        let heads = Array(tables[((order - 1) * headsPerNgram)...].prefix(headsPerNgram))
        let headSizes = Array(sizes[((order - 1) * headsPerNgram)...].prefix(headsPerNgram))
        let hash = MLXArray(multipliers + headSizes.map(Int64.init))
        var inputs: [MLXArray] = [history.asType(.int32), hash]
        for h in 0 ..< ngramKernelHeads {
            let table = heads[Swift.min(h, heads.count - 1)]
            inputs += [table.weight, table.scales, table.biases!]
        }
        let firstHeads = (order - 1) * headsPerNgram
        if let out { inputs.append(out) }
        let words = Swift.max(heads.count, firstHeads) * dims / 8
        out =
            (out == nil ? kernels.ngramEmbeddingFirst : kernels.ngramEmbeddingNext)(
                inputs,
                template: [
                    ("T", dtype), ("N", ngramSize), ("ORDER", order), ("HEADS", heads.count),
                    ("FIRST", firstHeads), ("DIM", dims), ("GS", first.groupSize), ("EOS", eos),
                ],
                grid: (words, length, batch),
                threadGroup: (Swift.min(words, 256), 1, 1),
                outputShapes: [[batch * length, (firstHeads + heads.count) * dims]],
                outputDTypes: [dtype])[0]
    }
    return out!.reshaped(batch, length, -1)
}

// MARK: - MoE decode

/// One token's experts up to their activation: for each of the K routed experts and the shared
/// expert, the gate and up rows (mlx's gather_qmv_fast and qmv_fast) and `silu(gate) * up` as
/// its compiled kernel rounds it; then the shared expert gate. A simdgroup per (expert, row).
private let moeExpertsUpSource = """
        constexpr int V = 16;
        constexpr int BLOCK = V * 32;
        constexpr int UNITS = (K + 1) * I / 2;
        uint lane = thread_index_in_simdgroup;
        int unit = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
        if (unit > UNITS) return;
        thread float x_thread[V];
        if (unit == UNITS) {
            // The shared expert gate.
            float result = 0;
            for (int k = 0; k < D; k += BLOCK) {
                float sum = load_vector4_from<T, V>(x + k + lane * V, x_thread);
                int g = (k + lane * V) / GS;
                result += qdot4<V>(
                    (const device uint8_t*)sgw + (k + lane * V) / 2, x_thread, float(sgs[g]),
                    float(sgb[g]), sum);
            }
            result = simd_sum(result);
            if (lane == 0) shared_gate[0] = static_cast<T>(result);
            return;
        }

        // Rows 2u and 2u + 1 of one expert's gate and up projections.
        int slot = unit / (I / 2);
        int i = (unit % (I / 2)) * 2;
        bool routed = slot < K;
        long row = routed ? long(idx[slot]) * I + i : long(i);
        const device uint8_t* gw0 = (const device uint8_t*)(routed ? gw : shw) + row * (D / 2);
        const device uint8_t* uw0 = (const device uint8_t*)(routed ? uw : suw) + row * (D / 2);
        const device T* gs0 = (routed ? gs : shs) + row * (D / GS);
        const device T* gb0 = (routed ? gb : shb) + row * (D / GS);
        const device T* us0 = (routed ? us : sus) + row * (D / GS);
        const device T* ub0 = (routed ? ub : sub) + row * (D / GS);
        constexpr int RW = D / 2;
        constexpr int RG = D / GS;
        float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
        for (int k = 0; k < D; k += BLOCK) {
            float sum = load_vector4_from<T, V>(x + k + lane * V, x_thread);
            int g = (k + lane * V) / GS;
            int o = (k + lane * V) / 2;
            g0 += qdot4<V>(gw0 + o, x_thread, float(gs0[g]), float(gb0[g]), sum);
            g1 += qdot4<V>(gw0 + RW + o, x_thread, float(gs0[RG + g]), float(gb0[RG + g]), sum);
            u0 += qdot4<V>(uw0 + o, x_thread, float(us0[g]), float(ub0[g]), sum);
            u1 += qdot4<V>(uw0 + RW + o, x_thread, float(us0[RG + g]), float(ub0[RG + g]), sum);
        }
        g0 = simd_sum(g0);
        g1 = simd_sum(g1);
        u0 = simd_sum(u0);
        u1 = simd_sum(u1);
        if (lane == 0) {
            #pragma clang fp contract(off)
            T a = static_cast<T>(g0);
            T b = static_cast<T>(u0);
            act[unit * 2] = (a * mlx_sigmoid(a)) * b;
            T c = static_cast<T>(g1);
            T d = static_cast<T>(u1);
            act[unit * 2 + 1] = (c * mlx_sigmoid(c)) * d;
        }
    """

/// One token's expert down rows (mlx's gather_qmv_fast and qmv_fast), then the combine of
/// ``moeCombineSource`` and the inject of ``moeCombineInjectStore``. A threadgroup per 4
/// features, a simdgroup per expert.
private let moeExpertsDownSource = """
        constexpr int V = 16;
        constexpr int BLOCK = V * 32;
        constexpr int F = 4;
        constexpr int RW = I / 2;
        constexpr int RG = I / GS;
        threadgroup T rows_tg[K + 1][F];
        uint lane = thread_index_in_simdgroup;
        int j = simdgroup_index_in_threadgroup;
        int f0 = threadgroup_position_in_grid.x * F;

        // Simdgroup j: rows f0 to f0 + F - 1 of routed expert j's down projection, or of the
        // shared one for j = K.
        long row = j < K ? long(idx[j]) * D + f0 : long(f0);
        const device uint8_t* w = (const device uint8_t*)(j < K ? dw : sdw) + row * RW;
        const device T* sc = (j < K ? ds : sds) + row * RG;
        const device T* bi = (j < K ? db : sdb) + row * RG;
        float parts[F] = {0, 0, 0, 0};
        thread float x_thread[V];
        for (int k = 0; k < I; k += BLOCK) {
            float sum = load_vector4_from<T, V>(act + j * I + k + lane * V, x_thread);
            int g = (k + lane * V) / GS;
            int o = (k + lane * V) / 2;
            for (int r = 0; r < F; r++) {
                parts[r] += qdot4<V>(
                    w + r * RW + o, x_thread, float(sc[r * RG + g]), float(bi[r * RG + g]), sum);
            }
        }
        for (int r = 0; r < F; r++) {
            float total = simd_sum(parts[r]);
            if (lane == 0) rows_tg[j][r] = static_cast<T>(total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j != 0 || lane != 0) return;

        float maxval = Limits<float>::finite_min;
        for (int j = 0; j < K; j++) {
            maxval = (maxval < logits[j]) ? logits[j] : maxval;
        }
        float e[K];
        float lanes[K / 4];
        for (int l = 0; l < K / 4; l++) {
            float normalizer = 0;
            for (int i = 0; i < 4; i++) {
                e[4 * l + i] = fast::exp(logits[4 * l + i] - maxval);
                normalizer += e[4 * l + i];
            }
            lanes[l] = normalizer;
        }
        float total = lanes[0];
        for (int l = 1; l < K / 4; l++) total += lanes[l];
        float inv = 1 / total;

        for (int r = 0; r < F; r++) {
            int f = f0 + r;
            float acc = 0.0f;
            for (int j = 0; j < K; j++) {
                #pragma clang fp contract(off)
                acc += static_cast<float>(rows_tg[j][r]) * (e[j] * inv);
            }
            T gated = mlx_sigmoid(shared_gate[0]) * rows_tg[K][r];
            T y = static_cast<T>(acc) + gated;
            for (int s = 0; s < G; s++) {
                #pragma clang fp contract(off)
                T scale = static_cast<T>(2) * mlx_sigmoid(inject[s] / static_cast<T>(G));
                out[s * D + f] = hyper[s * D + f] + y * scale;
            }
        }
    """

/// The decode MoE's quantized projections: the routed experts' gate, up and down tables, and the
/// shared expert's gate, up and down projections and its gate.
struct Qwen4ExpMoEDecodeWeights {
    let gate: QuantizedSwitchLinear
    let up: QuantizedSwitchLinear
    let down: QuantizedSwitchLinear
    let sharedGate: QuantizedLinear
    let sharedUp: QuantizedLinear
    let sharedDown: QuantizedLinear
    let sharedExpertGate: QuantizedLinear

    /// The weights when every projection is a plain 4-bit affine one of `dtype` and group size.
    init?(
        gate: SwitchLinear, up: SwitchLinear, down: SwitchLinear, sharedGate: Linear,
        sharedUp: Linear, sharedDown: Linear, sharedExpertGate: Linear, dtype: DType
    ) {
        guard let gate = gate as? QuantizedSwitchLinear, let up = up as? QuantizedSwitchLinear,
            let down = down as? QuantizedSwitchLinear,
            let sharedGate = sharedGate as? QuantizedLinear,
            let sharedUp = sharedUp as? QuantizedLinear,
            let sharedDown = sharedDown as? QuantizedLinear,
            let sharedExpertGate = sharedExpertGate as? QuantizedLinear
        else { return nil }
        let switches = [gate, up, down]
        let linears = [sharedGate, sharedUp, sharedDown, sharedExpertGate]
        let groupSize = gate.groupSize
        guard
            switches.allSatisfy({
                type(of: $0) == QuantizedSwitchLinear.self && $0.bias == nil && $0.bits == 4
                    && $0.mode == .affine && $0.groupSize == groupSize
                    && $0.scales.dtype == dtype && $0.biases?.dtype == dtype
            }),
            linears.allSatisfy({
                type(of: $0) == QuantizedLinear.self && $0.bias == nil && $0.bits == 4
                    && $0.mode == .affine && $0.groupSize == groupSize
                    && $0.scales.dtype == dtype && $0.biases?.dtype == dtype
            }),
            [32, 64, 128].contains(groupSize)
        else { return nil }
        let hidden = gate.inputDims
        let intermediate = gate.outputDims
        guard hidden % 512 == 0, intermediate % 512 == 0, up.inputDims == hidden,
            up.outputDims == intermediate, down.inputDims == intermediate,
            down.outputDims == hidden, sharedGate.shape == (intermediate, hidden),
            sharedUp.shape == (intermediate, hidden), sharedDown.shape == (hidden, intermediate),
            sharedExpertGate.shape == (1, hidden)
        else { return nil }
        self.gate = gate
        self.up = up
        self.down = down
        self.sharedGate = sharedGate
        self.sharedUp = sharedUp
        self.sharedDown = sharedDown
        self.sharedExpertGate = sharedExpertGate
    }
}

/// Whether ``qwen4ExpMoEDecode(_:indices:logits:weights:hyper:inject:streams:)`` runs for one
/// token routed to 4 or 8 experts.
func qwen4ExpSupportsMoEDecode(
    _ x: MLXArray, indices: MLXArray, logits: MLXArray, hyper: MLXArray, inject: MLXArray,
    streams: Int
) -> Bool {
    let hidden = x.dim(-1)
    return runsDecodeKernels(x.dtype) && x.size == hidden && [4, 8].contains(indices.size)
        && logits.size == indices.size && logits.dtype == .float32
        && indices.dtype == .uint32 && hyper.dtype == x.dtype && inject.dtype == x.dtype
        && hyper.size == hidden * streams && inject.size == streams && hidden % 8 == 0
}

/// One token's routed and shared experts, their combine and its inject into the
/// hyper-connection streams, in two kernels instead of about ten.
///
/// - Returns: the streams `hyper` with the MoE output injected, as
///   ``qwen4ExpMoECombine(sorted:inverseOrder:logits:sharedGate:shared:residual:)`` gives them.
func qwen4ExpMoEDecode(
    _ x: MLXArray, indices: MLXArray, logits: MLXArray, weights: Qwen4ExpMoEDecodeWeights,
    hyper: MLXArray, inject: MLXArray, streams: Int
) -> MLXArray {
    let dtype = x.dtype
    let hidden = x.dim(-1)
    let k = indices.size
    let intermediate = weights.gate.outputDims
    let groupSize = weights.gate.groupSize
    let kernels = Qwen4ExpKernels.shared
    let units = (k + 1) * intermediate / 2 + 1
    let up = kernels.moeExpertsUp(
        [
            x.reshaped(-1), indices.reshaped(-1),
            weights.gate.weight, weights.gate.scales, weights.gate.biases!,
            weights.up.weight, weights.up.scales, weights.up.biases!,
            weights.sharedGate.weight, weights.sharedGate.scales, weights.sharedGate.biases!,
            weights.sharedUp.weight, weights.sharedUp.scales, weights.sharedUp.biases!,
            weights.sharedExpertGate.weight, weights.sharedExpertGate.scales,
            weights.sharedExpertGate.biases!,
        ],
        template: [("T", dtype), ("K", k), ("D", hidden), ("I", intermediate), ("GS", groupSize)],
        grid: (64 * ((units + 1) / 2), 1, 1),
        threadGroup: (64, 1, 1),
        outputShapes: [[(k + 1) * intermediate], [1]],
        outputDTypes: [dtype, dtype])
    return kernels.moeExpertsDown(
        [
            up[0], up[1], indices.reshaped(-1), logits.reshaped(-1),
            weights.down.weight, weights.down.scales, weights.down.biases!,
            weights.sharedDown.weight, weights.sharedDown.scales, weights.sharedDown.biases!,
            hyper.reshaped(-1), inject.reshaped(-1),
        ],
        template: [
            ("T", dtype), ("K", k), ("D", hidden), ("I", intermediate), ("GS", groupSize),
            ("G", streams),
        ],
        grid: (32 * (k + 1) * (hidden / 4), 1, 1),
        threadGroup: (32 * (k + 1), 1, 1),
        outputShapes: [[hyper.size]],
        outputDTypes: [dtype])[0].reshaped(hyper.shape)
}

// MARK: - QSA decode

private final class Qwen4ExpQSAKernels: Sendable {
    static let shared = Qwen4ExpQSAKernels()

    let scores: MLXFast.MLXFastKernel
    let partials: MLXFast.MLXFastKernel
    let reduce: MLXFast.MLXFastKernel

    private init() {
        scores = MLXFast.metalKernel(
            name: "qwen4_exp_qsa_block_scores", inputNames: ["q", "keys"],
            outputNames: ["scores"], source: qsaScoresSource)
        partials = MLXFast.metalKernel(
            name: "qwen4_exp_qsa_decode_partials",
            inputNames: ["q", "k", "v", "top", "params", "scale"],
            outputNames: ["pm", "pl", "po"], source: qsaPartialsSource)
        reduce = MLXFast.metalKernel(
            name: "qwen4_exp_qsa_decode_reduce", inputNames: ["pm", "pl", "po"],
            outputNames: ["out"], source: qsaReduceSource)
    }
}

/// Per block, the sum over the indexer heads of relu(q . k), over sqrt(DK), in float32.
/// A simdgroup per block.
private let qsaScoresSource = """
        uint lane = thread_index_in_simdgroup;
        uint block = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
        if (block >= threads_per_grid.x / 32) return;
        constexpr int P = DK / 32;
        float k[P];
        for (int i = 0; i < P; i++) k[i] = static_cast<float>(keys[block * DK + lane * P + i]);
        float total = 0;
        for (int h = 0; h < HQ; h++) {
            float dot = 0;
            for (int i = 0; i < P; i++) dot += static_cast<float>(q[h * DK + lane * P + i]) * k[i];
            dot = simd_sum(dot);
            total += metal::max(dot, 0.0f);
        }
        if (lane == 0) scores[block] = total / metal::sqrt(static_cast<float>(DK));
    """

/// Online-softmax attention of each query head over one chunk of the selected tokens: the
/// R tokens of each of the KB top blocks, then the query's own block up to `length`. A
/// threadgroup per (chunk, kv head), a simdgroup per query head of the group.
private let qsaPartialsSource = """
        constexpr int G = H / KVH;
        constexpr int P = D / 32;
        constexpr int L = (KB + 1) * R;
        constexpr int C = (L + CH - 1) / CH;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        int chunk = threadgroup_position_in_grid.x;
        int kvh = threadgroup_position_in_grid.y;
        int h = kvh * G + sg;
        int own = params[0];
        int length = params[1];
        int capacity = k_shape[2];

        float qv[P];
        for (int i = 0; i < P; i++) qv[i] = static_cast<float>(q[h * D + lane * P + i]) * scale[0];
        float m = -INFINITY;
        float l = 0;
        float acc[P];
        for (int i = 0; i < P; i++) acc[i] = 0;
        int end = min(L, (chunk + 1) * CH);
        for (int i = chunk * CH; i < end; i++) {
            int b = i / R < KB ? int(top[i / R]) : own;
            int t = b * R + i % R;
            if (t >= length) continue;
            const device T* kr = k + (long(kvh) * capacity + t) * D + lane * P;
            float s = 0;
            for (int j = 0; j < P; j++) s += qv[j] * static_cast<float>(kr[j]);
            s = simd_sum(s);
            float mn = metal::max(m, s);
            float corr = metal::exp(m - mn);
            float p = metal::exp(s - mn);
            l = l * corr + p;
            const device T* vr = v + (long(kvh) * capacity + t) * D + lane * P;
            for (int j = 0; j < P; j++) acc[j] = acc[j] * corr + p * static_cast<float>(vr[j]);
            m = mn;
        }
        if (lane == 0) {
            pm[h * C + chunk] = m;
            pl[h * C + chunk] = l;
        }
        for (int j = 0; j < P; j++) po[(long(h) * C + chunk) * D + lane * P + j] = acc[j];
    """

/// The chunks' partial softmaxes of each head merged: a threadgroup per head, one thread per
/// dimension; the first simdgroup weighs the chunks once.
private let qsaReduceSource = """
        constexpr int L = (KB + 1) * R;
        constexpr int C = (L + CH - 1) / CH;
        threadgroup float weights[C];
        threadgroup float total;
        uint d = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint h = threadgroup_position_in_grid.x;
        if (simdgroup_index_in_threadgroup == 0) {
            float m = -INFINITY;
            for (int c = lane; c < C; c += 32) m = metal::max(m, pm[h * C + c]);
            m = simd_max(m);
            float l = 0;
            for (int c = lane; c < C; c += 32) {
                float mc = pm[h * C + c];
                float w = mc == -INFINITY ? 0.0f : metal::exp(mc - m);
                weights[c] = w;
                l += pl[h * C + c] * w;
            }
            l = simd_sum(l);
            if (lane == 0) total = l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = 0;
        for (int c = 0; c < C; c++) o += po[(long(h) * C + c) * D + d] * weights[c];
        out[h * D + d] = static_cast<T>(o / total);
    """

/// The QSA block scores of one query: `[blocks]` float32, the sum over heads of
/// relu(q . k) over sqrt(dims), for `queries` `[heads, dims]` and pooled `keys` `[blocks, dims]`.
func qwen4ExpQSABlockScores(queries: MLXArray, keys: MLXArray) -> MLXArray {
    let blocks = keys.dim(0)
    let dims = keys.dim(1)
    return Qwen4ExpQSAKernels.shared.scores(
        [queries, keys],
        template: [("HQ", queries.dim(0)), ("DK", dims)],
        grid: (32 * blocks, 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [[blocks]],
        outputDTypes: [.float32])[0]
}

/// Whether ``qwen4ExpQSADecodeAttention(queries:keys:values:top:ownBlock:length:ratio:scale:)``
/// runs for these shapes.
func qwen4ExpSupportsQSADecode(heads: Int, kvHeads: Int, dims: Int, indexerDims: Int, dtype: DType)
    -> Bool
{
    runsDecodeKernels(dtype) && kvHeads > 0 && heads % kvHeads == 0 && heads / kvHeads <= 32
        && dims % 32 == 0 && dims <= 1024 && indexerDims % 32 == 0
}

/// One query's attention `[1, heads, 1, dims]` over the tokens QSA selects for it: the `ratio`
/// tokens of each block in `top`, then those of `ownBlock` before `length`. Reads the rows from
/// the cache buffers `keys` and `values` `[1, kvHeads, capacity, dims]` by index.
func qwen4ExpQSADecodeAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, top: MLXArray, ownBlock: Int,
    length: Int, ratio: Int, scale: Float
) -> MLXArray {
    let heads = queries.dim(1)
    let dims = queries.dim(-1)
    let kvHeads = keys.dim(1)
    let picks = top.size
    let chunk = 32
    let chunks = ((picks + 1) * ratio + chunk - 1) / chunk
    let template: [(String, any KernelTemplateArg)] = [
        ("T", queries.dtype), ("H", heads), ("KVH", kvHeads), ("D", dims), ("R", ratio),
        ("KB", picks), ("CH", chunk),
    ]
    let kernels = Qwen4ExpQSAKernels.shared
    let partials = kernels.partials(
        [
            queries.reshaped(-1), keys, values, top.reshaped(-1),
            MLXArray([Int32(ownBlock), Int32(length)]), MLXArray([scale]),
        ],
        template: template,
        grid: (32 * (heads / kvHeads) * chunks, kvHeads, 1),
        threadGroup: (32 * (heads / kvHeads), 1, 1),
        outputShapes: [[heads * chunks], [heads * chunks], [heads * chunks * dims]],
        outputDTypes: [.float32, .float32, .float32])
    return kernels.reduce(
        partials, template: template,
        grid: (dims * heads, 1, 1),
        threadGroup: (dims, 1, 1),
        outputShapes: [[heads * dims]],
        outputDTypes: [queries.dtype])[0].reshaped(1, heads, 1, dims)
}

// MARK: - Router

/// mlx's float32 gemv (kernels/gemv.h, 4 values per lane per block of 128, then a
/// simd_shuffle_down ladder) of one row of the router, reading the input and the weight in
/// their own dtype. A simdgroup per expert.
private let routerSource = """
        uint lane = thread_index_in_simdgroup;
        uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
        if (row >= E) return;
        const device T* wr = w + long(row) * K;
        float result = 0;
        for (int k = lane * 4; k < K; k += 128) {
            for (int i = 0; i < 4; i++) {
                result += static_cast<float>(wr[k + i]) * static_cast<float>(x[k + i]);
            }
        }
        for (ushort sn = 16; sn >= 1; sn >>= 1) result += simd_shuffle_down(result, sn);
        if (lane == 0) logits[row] = result;
    """

/// Whether ``qwen4ExpRouterLogits(_:weight:)`` runs: one token, a weight of its dtype.
func qwen4ExpSupportsRouterLogits(_ x: MLXArray, weight: MLXArray) -> Bool {
    runsDecodeKernels(x.dtype) && x.size == x.dim(-1) && weight.dtype == x.dtype
        && weight.ndim == 2 && weight.dim(1) == x.dim(-1) && x.dim(-1) % 128 == 0
}

/// One token's router logits `x.asType(.float32) @ weight.asType(.float32).T` in float32, as mlx
/// computes them, without a float32 copy of the weight. Shaped as `x` with `experts` last.
func qwen4ExpRouterLogits(_ x: MLXArray, weight: MLXArray) -> MLXArray {
    let experts = weight.dim(0)
    return Qwen4ExpKernels.shared.router(
        [x, weight],
        template: [("T", x.dtype), ("E", experts), ("K", weight.dim(1))],
        grid: (256 * ((experts + 7) / 8), 1, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [Array(x.shape.dropLast()) + [experts]],
        outputDTypes: [.float32])[0]
}
