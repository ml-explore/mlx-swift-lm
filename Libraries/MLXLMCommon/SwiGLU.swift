import MLX
import MLXNN

/// `silu(gate) * x` via `compiledSiluProduct` (from `SwitchLayers.swift`).
/// Mixed dtypes keep the uncompiled form so no type promotion happens inside the trace.
package func swiGLU(_ gate: MLXArray, _ x: MLXArray) -> MLXArray {
    guard gate.dtype == x.dtype else { return silu(gate) * x }
    return compiledSiluProduct(gate, x)
}

/// `geluApproximate(gate) * x` via `compiledGeluApproximateProduct`, with the same dtype rule.
package func geGLU(_ gate: MLXArray, _ x: MLXArray) -> MLXArray {
    guard gate.dtype == x.dtype else { return geluApproximate(gate) * x }
    return compiledGeluApproximateProduct(gate, x)
}
