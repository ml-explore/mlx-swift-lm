// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Rotary embedding for `rope_scaling` of type `dynamic`.
///
/// Once a sequence is longer than `maxPositionEmbeddings` the base grows with its length:
///
/// ```
/// base * (factor * length / maxPositionEmbeddings - (factor - 1)) ^ (dims / (dims - 2))
/// ```
///
/// A sequence that fits in `maxPositionEmbeddings` rotates exactly like plain RoPE.
/// Positions themselves are not scaled.
///
/// The base depends on the sequence length, so a compiled trace around this layer would
/// keep the base of its first call.
public class DynamicNTKScalingRoPE: Module, OffsetLayer, ArrayOffsetLayer {
    let dims: Int
    let maxPositionEmbeddings: Int
    let traditional: Bool
    let base: Float
    let factor: Float

    public init(
        dims: Int,
        maxPositionEmbeddings: Int,
        traditional: Bool = false,
        base: Float = 10000,
        factor: Float
    ) {
        self.dims = dims
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.traditional = traditional
        self.base = base
        self.factor = factor
        super.init()
    }

    private func scaledBase(length: Int) -> Float {
        let length = max(length, maxPositionEmbeddings)
        let growth = factor * Float(length) / Float(maxPositionEmbeddings) - (factor - 1)
        return base * pow(growth, Float(dims) / Float(dims - 2))
    }

    public func callAsFunction(_ x: MLXArray, offset: Int = 0) -> MLXArray {
        MLXFast.RoPE(
            x, dimensions: dims, traditional: traditional,
            base: scaledBase(length: x.dim(-2) + offset), scale: 1.0, offset: offset)
    }

    /// The longest sequence of the batch sets the base for all of its rows.
    public func callAsFunction(_ x: MLXArray, offset: MLXArray) -> MLXArray {
        let longest = offset.max().item(Int.self)
        return MLXFast.RoPE(
            x, dimensions: dims, traditional: traditional,
            base: scaledBase(length: x.dim(-2) + longest), scale: 1.0, offset: offset)
    }
}
