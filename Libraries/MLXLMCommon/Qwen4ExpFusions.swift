// Copyright © 2026 Apple Inc.

import Darwin
import Foundation
import MLX
import MLXNN

/// Parse `MLX_SWIFT_LM_QWEN4_FASTPATHS` (enabled unless `"0"`, `"false"`, or `"off"`).
package func isQwen4ExpFastPathsEnabled(
    environment: [String: String]? = nil
) -> Bool {
    let rawValue: String?
    if let environment {
        rawValue = environment["MLX_SWIFT_LM_QWEN4_FASTPATHS"]
    } else if let cStr = getenv("MLX_SWIFT_LM_QWEN4_FASTPATHS") {
        rawValue = String(cString: cStr)
    } else {
        rawValue = nil
    }
    let raw = rawValue?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    return raw != "0" && raw != "false" && raw != "off"
}

/// Default-on rollback switch for Qwen4Exp decode, QSA, and projection fast paths.
package var qwen4ExpFastPathsEnabled: Bool { isQwen4ExpFastPathsEnabled() }

/// Fine-grained switches used by tests and ablation benchmarks.
package struct Qwen4ExpFastPathOptions: Sendable, Equatable {
    package var hyperConnections: Bool
    package var sparseQSA: Bool
    package var fusedProjections: Bool
    package var compiledDecode: Bool

    package init(
        hyperConnections: Bool = true,
        sparseQSA: Bool = true,
        fusedProjections: Bool = true,
        compiledDecode: Bool = true
    ) {
        self.hyperConnections = hyperConnections
        self.sparseQSA = sparseQSA
        self.fusedProjections = fusedProjections
        self.compiledDecode = compiledDecode
    }

    package static let allEnabled = Self()
    package static let allDisabled = Self(
        hyperConnections: false,
        sparseQSA: false,
        fusedProjections: false,
        compiledDecode: false
    )

    package static func from(environment: [String: String]? = nil) -> Self {
        let rawValue: String?
        if let environment {
            rawValue = environment["MLX_SWIFT_LM_QWEN4_FASTPATHS"]
        } else if let cStr = getenv("MLX_SWIFT_LM_QWEN4_FASTPATHS") {
            rawValue = String(cString: cStr)
        } else {
            rawValue = nil
        }
        guard let raw = rawValue?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else {
            return .allEnabled
        }
        switch raw {
        case "0", "false", "off":
            return .allDisabled
        case "hc":
            return Self(
                hyperConnections: true, sparseQSA: false, fusedProjections: false,
                compiledDecode: false)
        case "qsa":
            return Self(
                hyperConnections: false, sparseQSA: true, fusedProjections: false,
                compiledDecode: false)
        case "proj":
            return Self(
                hyperConnections: false, sparseQSA: false, fusedProjections: true,
                compiledDecode: false)
        case "compile":
            return Self(
                hyperConnections: false, sparseQSA: false, fusedProjections: false,
                compiledDecode: true)
        default:
            return .allEnabled
        }
    }

    package static var processDefault: Self { from() }
}

// MARK: - Grouped RMSNorm and 4-stream hyper-connection kernels

private let groupedRMSNormSource = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint group_row = threadgroup_position_in_grid.y;

    const device T* x_row = x + (ulong)group_row * (ulong)GROUP_SIZE;
    const device T* w_row =
        weight + (ulong)((group_row % (uint)GROUPS_PER_ROW) * (uint)GROUP_SIZE);
    device T* out_row = out + (ulong)group_row * (ulong)GROUP_SIZE;

    float sum_sq = 0.0f;
    for (uint i = tid; i < (uint)GROUP_SIZE; i += (uint)TG_SIZE) {
        float v = static_cast<float>(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sums[8];
    threadgroup float shared_inv;
    if (N_SIMD > 1) {
        if (lane == 0) {
            shared_sums[sg] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float total = (lane < (uint)N_SIMD) ? shared_sums[lane] : 0.0f;
                total = simd_sum(total);
                if (lane == 0) {
                    shared_inv = metal::precise::rsqrt(
                        total / static_cast<float>(GROUP_SIZE)
                            + as_type<float>(static_cast<uint>(EPS_BITS)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (lane == 0) {
                shared_inv = metal::precise::rsqrt(
                    sum_sq / static_cast<float>(GROUP_SIZE)
                        + as_type<float>(static_cast<uint>(EPS_BITS)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

    float inv = shared_inv;
    for (uint i = tid; i < (uint)GROUP_SIZE; i += (uint)TG_SIZE) {
        T normed = static_cast<T>(static_cast<float>(x_row[i]) * inv);
        out_row[i] = normed * w_row[i];
    }
    """

private final class GroupedRMSNormKernel: Sendable {
    static let shared = GroupedRMSNormKernel()
    let kernel: MLXFast.MLXFastKernel

    private init() {
        kernel = MLXFast.metalKernel(
            name: "qwen4_grouped_rms_norm",
            inputNames: ["x", "weight"],
            outputNames: ["out"],
            source: groupedRMSNormSource,
            ensureRowContiguous: true
        )
    }
}

/// Normalize each `groupSize` slice of `x` and scale by `weight` in one dispatch.
package func qwen4GroupedRMSNorm(
    _ x: MLXArray,
    weight: MLXArray,
    groupSize: Int,
    eps: Float,
    enabled: Bool
) -> MLXArray {
    let totalDim = weight.dim(0)
    guard enabled,
        Device.defaultDevice().deviceType == .gpu,
        x.dtype == weight.dtype,
        x.dtype.isFloatingPoint,
        x.size > 0,
        x.dim(-1) == totalDim,
        groupSize >= 32,
        totalDim % groupSize == 0
    else {
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }

    let groupsPerRow = totalDim / groupSize
    let totalGroups = (x.size / totalDim) * groupsPerRow
    let nSimd = Swift.min(8, Swift.max(1, (groupSize + 31) / 32))
    let tgSize = nSimd * 32
    return GroupedRMSNormKernel.shared.kernel(
        [x, weight],
        template: [
            ("T", x.dtype),
            ("GROUP_SIZE", groupSize),
            ("GROUPS_PER_ROW", groupsPerRow),
            ("TG_SIZE", tgSize),
            ("N_SIMD", nSimd),
            ("EPS_BITS", Int(eps.bitPattern)),
        ],
        grid: (tgSize, totalGroups, 1),
        threadGroup: (tgSize, 1, 1),
        outputShapes: [x.shape],
        outputDTypes: [x.dtype]
    )[0]
}

private let hyperStreamMix4Source = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (col >= (uint)D_) return;

    ulong base = (ulong)row * (ulong)(4 * D_) + (ulong)col;
    T s0 = static_cast<T>(1.0f / (1.0f + metal::exp(-static_cast<float>(up[base]))))
        * normed[base];
    T s1 = static_cast<T>(1.0f / (1.0f + metal::exp(-static_cast<float>(up[base + D_]))))
        * normed[base + D_];
    T s2 = static_cast<T>(1.0f / (1.0f + metal::exp(-static_cast<float>(up[base + 2 * D_]))))
        * normed[base + 2 * D_];
    T s3 = static_cast<T>(1.0f / (1.0f + metal::exp(-static_cast<float>(up[base + 3 * D_]))))
        * normed[base + 3 * D_];
    T acc = ((s0 + s1) + s2) + s3;
    out[(ulong)row * (ulong)D_ + (ulong)col] = acc * static_cast<T>(0.25f);
    """

private final class HyperStreamMix4Kernel: Sendable {
    static let shared = HyperStreamMix4Kernel()
    let kernel: MLXFast.MLXFastKernel

    private init() {
        kernel = MLXFast.metalKernel(
            name: "qwen4_hc_stream_mix4",
            inputNames: ["up", "normed"],
            outputNames: ["out"],
            source: hyperStreamMix4Source,
            ensureRowContiguous: true
        )
    }
}

/// Fuse `sigmoid(up) * normed` and the 4-stream mean into one dispatch.
package func qwen4HyperStreamMix(
    up: MLXArray,
    normed: MLXArray,
    hc: Int,
    d: Int,
    enabled: Bool
) -> MLXArray {
    let prefix = Array(up.shape.dropLast())
    guard enabled,
        hc == 4,
        Device.defaultDevice().deviceType == .gpu,
        up.dtype == normed.dtype,
        up.dtype.isFloatingPoint,
        up.size > 0,
        up.shape == normed.shape,
        up.dim(-1) == 4 * d
    else {
        let w = sigmoid(up).reshaped(prefix + [hc, d])
        return (w * normed.reshaped(prefix + [hc, d])).mean(axis: -2)
    }

    let rows = up.size / (4 * d)
    let tgWidth = Swift.min(256, Swift.max(32, ((d + 31) / 32) * 32))
    let gridWidth = ((d + tgWidth - 1) / tgWidth) * tgWidth
    return HyperStreamMix4Kernel.shared.kernel(
        [up, normed],
        template: [
            ("T", up.dtype),
            ("D_", d),
        ],
        grid: (gridWidth, rows, 1),
        threadGroup: (tgWidth, 1, 1),
        outputShapes: [prefix + [d]],
        outputDTypes: [up.dtype]
    )[0]
}

private let compiledScaledSilu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    silu(x * Float(0.25))
}

private let compiledHyperInject: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) {
    inputs in
    let hyper = inputs[0]
    let x = inputs[1]
    let rawInject = inputs[2]
    let inject = Float(2) * sigmoid(rawInject * Float(0.25))
    return [hyper + expandedDimensions(x, axis: -2) * expandedDimensions(inject, axis: -1)]
}

private let compiledSigmoidGate: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { out, gate in
    (out * sigmoid(gate.asType(.float32))).asType(out.dtype)
}

private let compiledSiluGate: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { out, gate in
    (out * silu(gate.asType(.float32))).asType(out.dtype)
}

private let compiledFloatWeightedExpertSum: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { outputs, weights in
    (outputs * expandedDimensions(weights, axis: -1)).sum(axis: -2).asType(outputs.dtype)
}

/// Fuse MoE expert weighting and reduction on GPU while preserving float32 accumulation.
package func qwen4WeightedExpertSum(
    outputs: MLXArray,
    weights: MLXArray,
    enabled: Bool
) -> MLXArray {
    guard enabled, Device.defaultDevice().deviceType == .gpu else {
        return (outputs * weights[.ellipsis, .newAxis]).sum(axis: -2).asType(outputs.dtype)
    }
    return compiledFloatWeightedExpertSum(outputs, weights)
}

/// Compute `silu(x / Float(hc))`, compiled on GPU when `hc == 4`.
package func qwen4HyperScaledSilu(_ x: MLXArray, hc: Int, enabled: Bool) -> MLXArray {
    guard enabled,
        hc == 4,
        Device.defaultDevice().deviceType == .gpu,
        x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32
    else {
        return silu(x / Float(hc))
    }
    return compiledScaledSilu(x)
}

/// Scale `x` by `2 * sigmoid(rawInject / Float(hc))` per stream and add into `hyper`.
package func qwen4HyperInjectResidual(
    hyper: MLXArray,
    x: MLXArray,
    rawInject: MLXArray,
    hc: Int,
    enabled: Bool
) -> MLXArray {
    let prefix = Array(x.shape.dropLast())
    let d = x.dim(-1)
    guard enabled,
        hc == 4,
        Device.defaultDevice().deviceType == .gpu,
        hyper.dtype == x.dtype,
        rawInject.dtype == x.dtype,
        x.dtype == .float16 || x.dtype == .bfloat16 || x.dtype == .float32
    else {
        let inject = 2 * sigmoid(rawInject / Float(hc))
        return hyper
            + (x[.ellipsis, .newAxis, 0...] * inject[.ellipsis, .newAxis])
            .reshaped(prefix + [-1])
    }
    let groupedHyper = hyper.reshaped(prefix + [hc, d])
    return compiledHyperInject([groupedHyper, x, rawInject])[0]
        .reshaped(prefix + [hc * d])
}

/// Apply gated RMSNorm output multiplication with compiled f32 gate activation on GPU.
package func qwen4GatedNormOutput(
    _ normed: MLXArray,
    gate: MLXArray,
    sigmoidGate: Bool,
    enabled: Bool
) -> MLXArray {
    guard enabled, Device.defaultDevice().deviceType == .gpu else {
        let gate32 = gate.asType(.float32)
        return (normed * (sigmoidGate ? sigmoid(gate32) : silu(gate32))).asType(normed.dtype)
    }
    return sigmoidGate ? compiledSigmoidGate(normed, gate) : compiledSiluGate(normed, gate)
}

// MARK: - QSA single-token indexer scoring kernel

private let qsaIndexerScore4x128Source = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint block_idx = threadgroup_position_in_grid.x * 4u + sg;
    if (block_idx >= (uint)N_BLOCKS) return;

    uint d_base = lane * 4u;
    float q0_0 = static_cast<float>(queries[0 * 128 + d_base + 0]);
    float q0_1 = static_cast<float>(queries[0 * 128 + d_base + 1]);
    float q0_2 = static_cast<float>(queries[0 * 128 + d_base + 2]);
    float q0_3 = static_cast<float>(queries[0 * 128 + d_base + 3]);

    float q1_0 = static_cast<float>(queries[1 * 128 + d_base + 0]);
    float q1_1 = static_cast<float>(queries[1 * 128 + d_base + 1]);
    float q1_2 = static_cast<float>(queries[1 * 128 + d_base + 2]);
    float q1_3 = static_cast<float>(queries[1 * 128 + d_base + 3]);

    float q2_0 = static_cast<float>(queries[2 * 128 + d_base + 0]);
    float q2_1 = static_cast<float>(queries[2 * 128 + d_base + 1]);
    float q2_2 = static_cast<float>(queries[2 * 128 + d_base + 2]);
    float q2_3 = static_cast<float>(queries[2 * 128 + d_base + 3]);

    float q3_0 = static_cast<float>(queries[3 * 128 + d_base + 0]);
    float q3_1 = static_cast<float>(queries[3 * 128 + d_base + 1]);
    float q3_2 = static_cast<float>(queries[3 * 128 + d_base + 2]);
    float q3_3 = static_cast<float>(queries[3 * 128 + d_base + 3]);

    const device T* k_ptr = pooled + (ulong)block_idx * 128ul + (ulong)d_base;
    float k0 = static_cast<float>(k_ptr[0]);
    float k1 = static_cast<float>(k_ptr[1]);
    float k2 = static_cast<float>(k_ptr[2]);
    float k3 = static_cast<float>(k_ptr[3]);

    float s0 = simd_sum(fma(q0_3, k3, fma(q0_2, k2, fma(q0_1, k1, q0_0 * k0))));
    float s1 = simd_sum(fma(q1_3, k3, fma(q1_2, k2, fma(q1_1, k1, q1_0 * k0))));
    float s2 = simd_sum(fma(q2_3, k3, fma(q2_2, k2, fma(q2_1, k1, q2_0 * k0))));
    float s3 = simd_sum(fma(q3_3, k3, fma(q3_2, k2, fma(q3_1, k1, q3_0 * k0))));

    if (lane == 0) {
        float total = metal::max(s0, 0.0f) + metal::max(s1, 0.0f)
            + metal::max(s2, 0.0f) + metal::max(s3, 0.0f);
        out[block_idx] = total / 11.313708498984761f;
    }
    """

private final class QSAIndexerScore4x128Kernel: Sendable {
    static let shared = QSAIndexerScore4x128Kernel()
    let kernel: MLXFast.MLXFastKernel

    private init() {
        kernel = MLXFast.metalKernel(
            name: "qwen4_qsa_indexer_scores_4x128",
            inputNames: ["queries", "pooled"],
            outputNames: ["out"],
            source: qsaIndexerScore4x128Source,
            ensureRowContiguous: true
        )
    }
}

/// Score pooled QSA blocks `[B, blockCount, headDim]` against `queries` `[B, heads, S, headDim]`.
package func qwen4QSAIndexerScores(
    queries: MLXArray,
    pooled: MLXArray,
    enabled: Bool
) -> MLXArray {
    let batchSize = queries.dim(0)
    let heads = queries.dim(1)
    let sequenceLength = queries.dim(2)
    let headDim = queries.dim(3)
    let blockCount = pooled.dim(1)

    if enabled,
        Device.defaultDevice().deviceType == .gpu,
        batchSize == 1,
        sequenceLength == 1,
        heads == 4,
        headDim == 128,
        blockCount > 0,
        queries.dtype == pooled.dtype,
        queries.dtype.isFloatingPoint
    {
        let threadgroups = (blockCount + 3) / 4
        return QSAIndexerScore4x128Kernel.shared.kernel(
            [queries.reshaped(4, 128), pooled[0]],
            template: [
                ("T", queries.dtype),
                ("N_BLOCKS", blockCount),
            ],
            grid: (threadgroups * 128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, blockCount]],
            outputDTypes: [.float32]
        )[0]
    }

    if enabled {
        let q32 = queries.asType(.float32)
        let k32 = expandedDimensions(pooled.asType(.float32), axis: 1).swappedAxes(-1, -2)
        return maximum(matmul(q32, k32), 0).sum(axis: 1) / Float(headDim).squareRoot()
    }

    let rawScores = einsum("bhsd,bnd->bsnh", queries.asType(.float32), pooled.asType(.float32))
    return maximum(rawScores, 0).sum(axis: -1) / Float(headDim).squareRoot()
}
