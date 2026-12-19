// Copyright © 2026 Apple Inc.

import MLX

/// Attention for encoder models: each query sees the keys within `halfWindow` positions on
/// either side (inclusive), or all keys when `halfWindow` is nil, except padded keys.
///
/// On real tokens this matches `scaledDotProductAttention` with the mask from
/// `createBidirectionalAttentionMask`. Where MLX uses a fused GPU kernel (at inference, for heads
/// up to 64 thanks to the padding below) it skips the keys outside the window and keeps no L x L
/// array. MLX has no such kernel on the CPU. There, long sequences with a window run in blocks.
/// Rows of padding tokens are not specified.
///
/// - Parameters:
///   - queries: `[batch, heads, length, headDim]`, after RoPE.
///   - keys: Same shape as `queries`, after RoPE.
///   - values: Same shape as `queries`.
///   - scale: The score scale for `headDim`.
///   - halfWindow: How many positions each query sees on either side, or nil for all.
///   - keyMask: Boolean `[batch, 1, 1, length]`, true for real keys, or nil without padding.
/// - Returns: The attention output, with the shape of `queries`.
package func bidirectionalAttention(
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

    if let halfWindow, Device.defaultDevice().deviceType == .cpu,
        usesWindowBlocks(length: length, halfWindow: halfWindow)
    {
        return blockedWindowAttention(
            queries: queries, keys: keys, values: values, scale: scale, halfWindow: halfWindow,
            keyMask: keyMask)
    }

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

// Queries per block on the CPU. On an M1, 32 beat 8, 16, 64 and 128 for a half window of 64.
private let windowBlockLength = 32

/// Whether the CPU runs this window in blocks: from twice a block's key span. On an M1 with a half
/// window of 64, blocks gained nothing at 256 tokens and were faster at 320.
package func usesWindowBlocks(length: Int, halfWindow: Int) -> Bool {
    // The first check keeps huge half windows away from the multiplication.
    halfWindow < length && length >= 2 * (windowBlockLength + 2 * halfWindow)
}

/// Window attention in blocks of `windowBlockLength` queries, each against its own keys and
/// `halfWindow` more on either side, so the work grows with the length instead of its square.
package func blockedWindowAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, halfWindow: Int,
    keyMask: MLXArray?
) -> MLXArray {
    let (batch, heads, length, headDim) = (
        queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3)
    )
    let blocks = (length + windowBlockLength - 1) / windowBlockLength
    let tail = blocks * windowBlockLength - length
    let span = windowBlockLength + 2 * halfWindow
    let keyPadding = IntOrPair((halfWindow, halfWindow + tail))
    let paddedLength = blocks * windowBlockLength + 2 * halfWindow

    // Block i reads padded positions i * windowBlockLength ..< + span: overlapping views that
    // end exactly at the padded array's end, so K and V are not copied per block.
    func keyBlocks(_ x: MLXArray) -> MLXArray {
        asStrided(
            MLX.padded(x, widths: [0, 0, keyPadding, 0]), [batch, heads, blocks, span, headDim],
            strides: [
                heads * paddedLength * headDim, paddedLength * headDim,
                windowBlockLength * headDim, headDim, 1,
            ])
    }
    let realKeys = MLX.padded(
        keyMask?.reshaped(batch, length) ?? MLXArray.ones([1, length], dtype: .bool),
        widths: [0, keyPadding], value: MLXArray(false))
    let realKeyBlocks = asStrided(
        realKeys, [realKeys.dim(0), 1, blocks, 1, span],
        strides: [paddedLength, 0, windowBlockLength, 0, 1])

    // Query r of a block sits at column r + halfWindow of its keys.
    let row = MLXArray(0 ..< windowBlockLength).reshaped(windowBlockLength, 1)
    let column = MLXArray(0 ..< span).reshaped(1, span)
    let visible = (column .>= row) .&& (column .<= row + 2 * halfWindow) .&& realKeyBlocks

    let queryBlocks = MLX.padded(queries, widths: [0, 0, .init((0, tail)), 0])
        .reshaped(batch, heads, blocks, windowBlockLength, headDim)
    var scores = matmul(queryBlocks * scale, keyBlocks(keys).swappedAxes(-1, -2))
    scores = MLX.where(visible, scores, MLXArray.maskFill(for: scores.dtype))
    let output = matmul(softmax(scores, axis: -1, precise: true), keyBlocks(values))
    return output.reshaped(batch, heads, blocks * windowBlockLength, headDim)[
        0..., 0..., ..<length, 0...]
}
