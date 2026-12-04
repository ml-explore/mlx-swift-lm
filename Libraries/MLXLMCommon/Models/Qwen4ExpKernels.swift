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
    let gatedDeltaNet: MLXFast.MLXFastKernel
    let moeCombine: MLXFast.MLXFastKernel
    let moeCombineInject: MLXFast.MLXFastKernel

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
                T scale = scales[sg];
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
            MLXArray([invScale * invScale, invScale]).asType(dtype),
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
        const device float* x = logits + t * K;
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
