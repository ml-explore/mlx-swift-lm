// Copyright © 2026 Apple Inc.

import MLX

/// Attention for encoder models: each query sees the keys within `halfWindow` positions on
/// either side (inclusive), or all keys when `halfWindow` is nil, except padded keys.
///
/// On real tokens this matches `scaledDotProductAttention` with the mask from
/// `createBidirectionalAttentionMask`. Where MLX uses a fused GPU kernel (at inference, for heads
/// up to 64 thanks to the padding below) it skips the keys outside the window and keeps no L x L
/// array; on the CPU MLX still computes every score. Rows of padding tokens are not specified.
///
/// - Parameters:
///   - queries: `[batch, heads, length, headDim]`, after RoPE.
///   - keys: Same shape as `queries`, after RoPE.
///   - values: Same shape as `queries`.
///   - scale: The score scale for `headDim`.
///   - halfWindow: How many positions each query sees on either side, or nil for all.
///   - keyMask: Boolean `[batch, 1, 1, length]`, true for real keys, or nil without padding.
/// - Returns: The attention output, with the shape of `queries`.
func bidirectionalAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
    halfWindow: Int?, keyMask: MLXArray?
) -> MLXArray {
    let length = queries.dim(2)
    let headDim = queries.dim(-1)
    if let halfWindow {
        precondition(halfWindow >= 0, "halfWindow must not be negative")
    }

    // MLX keys are visible when |i - j| < windowSize. A window covering the whole sequence is
    // no window, which also keeps huge values away from Int32.
    let windowSize = halfWindow.map { $0 < length - 1 ? $0 + 1 : -1 } ?? -1
    let mask: MLXFast.ScaledDotProductAttentionMaskMode = keyMask.map { .array($0) } ?? .none

    // MLX has no fused GPU kernel for heads under 64. Zero lanes change neither q.k nor the
    // output, so pad to 64 there; on the CPU there is no fused kernel at all.
    guard headDim < 64, Device.defaultDevice().deviceType == .gpu else {
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale,
            windowSize: windowSize, mask: mask)
    }
    let widths: [IntOrPair] = [0, 0, 0, .init((0, 64 - headDim))]
    return MLXFast.scaledDotProductAttention(
        queries: MLX.padded(queries, widths: widths),
        keys: MLX.padded(keys, widths: widths),
        values: MLX.padded(values, widths: widths),
        scale: scale, windowSize: windowSize, mask: mask
    )[.ellipsis, ..<headDim]
}
