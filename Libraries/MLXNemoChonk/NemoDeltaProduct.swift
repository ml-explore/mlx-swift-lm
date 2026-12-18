// Copyright © 2026 Apple Inc.

import MLX

// Each SIMD group owns one row of the recurrent state. Apply all reflections
// before reading the row, so only one query and decay are needed per token.
private let deltaProductKernel = MLXFast.metalKernel(
    name: "nemo_delta_product", inputNames: ["q", "k", "v", "decay", "beta", "state", "T"],
    outputNames: ["y", "next"],
    source: """
        constexpr int width = D / 32;
        const int lane = thread_index_in_simdgroup;
        const int row = thread_position_in_grid.y;
        const int bh = thread_position_in_grid.z;
        const int offset = (bh * V + row) * D + lane * width;
        float s[width];
        for (int i = 0; i < width; ++i) s[i] = state[offset + i];

        for (int t = 0; t < T; ++t) {
            int head = (bh / H * T + t) * H + bh % H;
            for (int i = 0; i < width; ++i) s[i] *= float(decay[head]);
            for (int r = 0; r < R; ++r) {
                int j = (bh / H * T * R + t * R + r) * H + bh % H;
                float key[width];
                float dot = 0;
                for (int i = 0; i < width; ++i) {
                    key[i] = float(k[j * D + lane * width + i]);
                    dot += s[i] * key[i];
                }
                float delta = (float(v[j * V + row]) - simd_sum(dot)) * float(beta[j]);
                for (int i = 0; i < width; ++i) s[i] += delta * key[i];
            }
            float value = 0;
            for (int i = 0; i < width; ++i) value += s[i] * float(q[head * D + lane * width + i]);
            value = simd_sum(value);
            if (lane == 0) y[head * V + row] = InT(value);
        }
        for (int i = 0; i < width; ++i) next[offset + i] = s[i];
        """
)

func nemoDeltaProduct(
    q: MLXArray, k: MLXArray, v: MLXArray, decay: MLXArray, beta: MLXArray, state: MLXArray
) -> (MLXArray, MLXArray) {
    let b = q.dim(0)
    let t = q.dim(1)
    let h = q.dim(2)
    let d = q.dim(3)
    let valueDim = v.dim(3)
    let r = k.dim(1) / t
    if Device.defaultDevice().deviceType == .gpu && d.isMultiple(of: 32) {
        let outputs = deltaProductKernel(
            [q, k, v, decay, beta, state, MLXArray(t)],
            template: [("InT", q.dtype), ("H", h), ("D", d), ("V", valueDim), ("R", r)],
            grid: (32, valueDim, b * h), threadGroup: (32, 4, 1),
            outputShapes: [[b, t, h, valueDim], state.shape], outputDTypes: [q.dtype, .float32])
        return (outputs[0], outputs[1])
    }
    var current = state
    var result = [MLXArray]()
    for i in 0 ..< t {
        current = current * decay[0..., i, 0..., .newAxis, .newAxis]
        for j in (i * r) ..< ((i + 1) * r) {
            let key = k[0..., j, 0..., .newAxis, 0...].asType(.float32)
            let value = v[0..., j]
            let delta = (value - (current * key).sum(axis: -1)) * beta[0..., j, 0..., .newAxis]
            current = current + key * delta[.ellipsis, .newAxis]
        }
        result.append((current * q[0..., i, 0..., .newAxis, 0...]).sum(axis: -1))
    }
    return (stacked(result, axis: 1).asType(q.dtype), current)
}

// One threadgroup per GDP head. The 8 SIMD groups share normalized queries and keys,
// then each updates 8 of the 64 value rows. State always accumulates in FP32.
private let deltaDecodeKernel = MLXFast.metalKernel(
    name: "nemo_delta_decode",
    inputNames: [
        "input", "conv", "gate", "decay", "beta", "aLog", "bias", "norm", "state", "params",
    ],
    outputNames: ["y", "next"],
    source: """
        const int h = threadgroup_position_in_grid.x;
        const int tid = thread_index_in_threadgroup;
        const int lane = thread_index_in_simdgroup;
        const int group = simdgroup_index_in_threadgroup;
        constexpr int channels = H * (4 * 128 + 3 * 64);
        threadgroup float mixed[Steps][704];
        threadgroup float factors[Steps][4];
        threadgroup float gated[Steps][64];
        for (int t = 0; t < Steps; ++t) {
            if (tid == 0) {
                float a = float(DecayT(float(decay[t * H + h]) + float(bias[h])));
                float dt = float(DecayT(max(a, 0.f) + log1p(exp(-abs(a)))));
                factors[t][0] = float(T(max(params[1], exp(-exp(float(aLog[h])) * dt))));
                for (int r = 0; r < 3; ++r) {
                    factors[t][1 + r] = float(T(1.f / (1.f + exp(-float(beta[(t * 3 + r) * H + h])))));
                }
            }
            // Q, then three K and three V vectors in reflection-major order.
            for (int i = tid; i < 704; i += 256) {
                int channel = i < 512 ? (i / 128 * H + h) * 128 + i % 128
                                      : H * 512 + ((i - 512) / 64 * H + h) * 64 + i % 64;
                float z = 0;
                for (int j = 0; j < 4; ++j)
                    z += float(input[(t + j) * channels + channel]) * float(conv[channel * 4 + j]);
                z = float(T(z));
                mixed[t][i] = float(T(z * float(T(1.f / (1.f + exp(-z))))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < Steps; ++t) {
            if (group < 4) {
                int base = group * 128 + lane * 4;
                float sum = 0;
                for (int i = 0; i < 4; ++i) sum += mixed[t][base + i] * mixed[t][base + i];
                float inv = rsqrt((simd_sum(sum) + 1e-6f) / 128.f);
                float scale = group == 0 ? 1.f / 128.f : rsqrt(128.f);
                for (int i = 0; i < 4; ++i)
                    mixed[t][base + i] = float(T(float(T(mixed[t][base + i] * inv)) * scale));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int row = group; row < 64; row += 8) {
            int offset = (h * 64 + row) * 128 + lane * 4;
            float4 s = *reinterpret_cast<const device float4*>(state + offset);
            // Keep each row in registers while saving the first step for rejection.
            for (int t = 0; t < Steps; ++t) {
                s *= factors[t][0];
                for (int r = 0; r < 3; ++r) {
                    int base = (1 + r) * 128 + lane * 4;
                    float4 key = float4(mixed[t][base], mixed[t][base+1], mixed[t][base+2], mixed[t][base+3]);
                    float delta = mixed[t][512 + r * 64 + row] - simd_sum(dot(s, key));
                    s += key * (delta * factors[t][1 + r]);
                }
                *reinterpret_cast<device float4*>(next + t * H * 64 * 128 + offset) = s;
                int base = lane * 4;
                float4 q = float4(mixed[t][base], mixed[t][base+1], mixed[t][base+2], mixed[t][base+3]);
                float value = float(T(simd_sum(dot(s, q))));
                if (lane == 0) {
                    float z = float(gate[(t * H + h) * 64 + row]);
                    gated[t][row] = float(T(value * float(T(z * float(T(1.f / (1.f + exp(-z))))))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            for (int t = 0; t < Steps; ++t) {
                float x = gated[t][lane], z = gated[t][lane + 32];
                float inv = rsqrt(simd_sum(x*x + z*z) / 64.f + params[0]);
                for (int i = lane; i < 64; i += 32) {
                    int j = h * 64 + i;
                    y[t * H * 64 + j] = T(float(T(gated[t][i] * inv)) * float(norm[j]));
                }
            }
        }
        """)

func nemoDeltaDecode(
    input: MLXArray, conv: MLXArray, gate: MLXArray, decay: MLXArray, beta: MLXArray,
    aLog: MLXArray, bias: MLXArray, norm: MLXArray, state: MLXArray, eps: Float, floor: Float
) -> (MLXArray, MLXArray) {
    let heads = state.dim(1)
    let steps = input.dim(1) - 3
    let result = deltaDecodeKernel(
        [input, conv, gate, decay, beta, aLog, bias, norm, state, MLXArray([eps, floor])],
        template: [("T", input.dtype), ("DecayT", bias.dtype), ("H", heads), ("Steps", steps)],
        grid: (heads * 256, 1, 1), threadGroup: (256, 1, 1),
        outputShapes: [gate.shape, [steps, heads, 64, 128]], outputDTypes: [input.dtype, .float32])
    return (result[0], result[1])
}

// Eight lanes share a 128-element state row. Each lane owns four groups of four
// adjacent channels, so a reflection never writes intermediate state to memory.
private let normalizedDelta = MLXFast.metalKernel(
    name: "nemo_normalized_delta",
    inputNames: ["q", "k", "v", "g", "beta", "state", "length"],
    outputNames: ["y", "next"],
    source: """
        const uint lane = thread_position_in_grid.x % 8;
        const uint row = thread_position_in_grid.x / 8;
        const uint h = thread_position_in_grid.y;
        const uint base = ((h * 64 + row) * 128) + lane * 4;
        float s[16];
        for (int i = 0; i < 16; ++i) s[i] = state[base + (i / 4) * 32 + i % 4];
        for (int t = 0; t < length; ++t) {
            for (int i = 0; i < 16; ++i) s[i] *= g[t * H + h];
            for (int r = 0; r < 4; ++r) {
                uint j = (t * 3 + r) * H + h;
                uint p = (r == 3 ? t * H + h : j) * 128 + lane * 4;
                float a[16], ss = 0;
                for (int i = 0; i < 16; ++i) {
                    uint pos = p + (i / 4) * 32 + i % 4;
                    a[i] = r == 3 ? float(q[pos]) : float(k[pos]);
                }
                // Sum in the same order for prefill, one token and verification pairs.
                for (int i = 0; i < 16; i += 4)
                    for (int m = 3; m >= 0; --m) ss = fma(a[i + m], a[i + m], ss);
                for (int d = 4; d > 0; d >>= 1) ss += simd_shuffle_xor(ss, d);
                float inv = rsqrt(ss + 1e-6f);
                if (r == 3) inv *= rsqrt(128.f);
                float dot = 0;
                for (int i = 0; i < 16; ++i) {
                    a[i] *= inv;
                    dot = fma(s[i], a[i],dot);
                }
                for (int d = 4; d > 0; d >>= 1) dot += simd_shuffle_xor(dot, d);
                if (r == 3) {
                    if (lane == 0) y[(t * H + h) * 64 + row] = T(dot);
                } else {
                    float diff = (float(v[j * 64 + row]) - dot) * beta[j];
                    for (int i = 0; i < 16; ++i) s[i] = fma(diff, a[i], s[i]);
                }
            }
            if (Save || t + 1 == length) {
                uint p = base + (Save ? t * H * 64 * 128 : 0);
                for (int i = 0; i < 16; ++i) next[p + (i / 4) * 32 + i % 4] = s[i];
            }
        }
        """)

private let gateNorm = MLXFast.metalKernel(
    name: "nemo_gate_norm", inputNames: ["x", "gate", "weight", "eps"], outputNames: ["y"],
    source: """
        uint i = thread_position_in_grid.x;
        uint j = (i / 32) * 64 + i % 32;
        float a = float(gate[j]), b = float(gate[j + 32]);
        a = float(x[j]) * (a / (1.f + exp(-a)));
        b = float(x[j + 32]) * (b / (1.f + exp(-b)));
        float f = rsqrt(simd_sum(a * a + b * b) / 64.f + eps);
        y[j] = T(a * f * float(weight[j % W]));
        y[j + 32] = T(b * f * float(weight[(j + 32) % W]));
        """)

func nemoNormalizedDelta(
    mixed: [MLXArray], decay: MLXArray, beta: MLXArray, state: MLXArray,
    gate: MLXArray, weight: MLXArray, eps: Float, save: Bool
) -> (MLXArray, MLXArray) {
    let t = gate.dim(1)
    let h = state.dim(1)
    let result = normalizedDelta(
        mixed + [decay, beta, state, MLXArray(t)],
        template: [("H", h), ("T", gate.dtype), ("Save", save)],
        grid: (512, h, 1), threadGroup: (32, 1, 1),
        outputShapes: [[1, t, h, 64], [save ? 2 : 1, h, 64, 128]],
        outputDTypes: [gate.dtype, .float32])
    let output = gateNorm(
        [result[0], gate, weight, MLXArray(eps)],
        template: [("W", h * 64), ("T", gate.dtype)], grid: (32 * t * h, 1, 1),
        threadGroup: (32, 1, 1),
        outputShapes: [gate.shape], outputDTypes: [gate.dtype])[0]
    return (output, result[1])
}
