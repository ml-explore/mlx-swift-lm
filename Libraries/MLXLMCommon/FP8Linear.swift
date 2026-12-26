// Copyright © 2026 Apple Inc.

import MLX
import MLXNN

/// A linear layer that keeps the FP8 (E4M3) weights of a published checkpoint, with one scale
/// for the whole layer.
///
/// MLX multiplies these codes as `mxfp8`. The group scales of that format are powers of two, so
/// they are all 1 here, and the scale of the layer multiplies the output.
///
/// Port of `Fp8Linear` in `mlx_lm/models/ministral3/layers.py`.
package final class FP8Linear: QuantizedLinear {

    @ParameterInfo(key: "output_scale") var outputScale: MLXArray

    /// - Parameters:
    ///   - codes: the weights as `uint8`, with a multiple of 32 input dimensions
    ///   - outputScale: the scalar that multiplies the decoded weights
    init(codes: MLXArray, outputScale: MLXArray) {
        self._outputScale.wrappedValue = outputScale
        let groupSize = 32
        super.init(
            weight: codes.view(dtype: .uint32),
            // The scales are exponents with a bias of 127.
            scales: MLXArray.full(
                [codes.dim(0), codes.dim(1) / groupSize], values: MLXArray(127), type: UInt8.self),
            biases: nil, groupSize: groupSize, bits: 8, mode: .mxfp8)
        freeze()
    }

    /// The weights in `bfloat16`, twice the size of the codes.
    var decodedWeight: MLXArray {
        fromFP8(weight.view(dtype: .uint8), dtype: .bfloat16) * outputScale
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x)
        return (y * outputScale).asType(y.dtype)
    }
}

/// Replaces the linear layers of `model` that have FP8 weights in `weights` with ``FP8Linear``.
///
/// `weights` holds the codes of a layer under `weight` and its scale under `weight_scale_inv`.
/// Weights that ``FP8Linear`` cannot hold are decoded to `bfloat16`.
///
/// The parameters of ``FP8Linear`` itself are read as well, with the scale under `output_scale`:
/// a model that was loaded and saved has them.
///
/// - Returns: `weights` with the parameters of the new layers.
package func useFP8Linears(
    in model: Module, weights: [String: MLXArray]
) throws -> [String: MLXArray] {
    let suffix = ".weight_scale_inv"
    let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
    var result = weights
    for (key, scale) in weights where key.hasSuffix(suffix) {
        result[key] = nil
        let path = String(key.dropLast(suffix.count))
        guard let weight = weights["\(path).weight"] else { continue }

        let components = path.split(separator: ".")
        if let linear = modules[path] as? Linear, type(of: linear) == Linear.self,
            let parent = modules[components.dropLast().joined(separator: ".")],
            linear.bias == nil, weight.dtype == .uint8, weight.shape == linear.weight.shape,
            weight.dim(1) % 32 == 0, scale.ndim == 0
        {
            let layer = FP8Linear(codes: weight, outputScale: scale)
            try parent.update(
                modules: .unflattened([(String(components[components.count - 1]), layer)]),
                verify: .none)
            for (name, value) in layer.parameters().flattened() {
                result["\(path).\(name)"] = value
            }
        } else {
            // Safetensors files load FP8 as the codes, in uint8.
            result["\(path).weight"] = fromFP8(weight, dtype: .bfloat16) * scale
        }
    }

    let saved = ".output_scale"
    for (key, scale) in weights where key.hasSuffix(saved) {
        let path = String(key.dropLast(saved.count))
        let components = path.split(separator: ".")
        guard let weight = weights["\(path).weight"], weights["\(path).scales"] != nil,
            let linear = modules[path] as? Linear, type(of: linear) == Linear.self,
            let parent = modules[components.dropLast().joined(separator: ".")],
            linear.bias == nil, weight.dtype == .uint32, scale.ndim == 0,
            linear.weight.dim(1) % 32 == 0,
            weight.shape == [linear.weight.dim(0), linear.weight.dim(1) / 4]
        else { continue }
        let layer = FP8Linear(codes: weight.view(dtype: .uint8), outputScale: scale)
        try parent.update(
            modules: .unflattened([(String(components[components.count - 1]), layer)]),
            verify: .none)
    }
    return result
}
