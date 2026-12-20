// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Reads Meta's packed Muse Glimmer 1.5 INT4 checkpoint as MLX affine quantization.
///
/// `meta-models/Muse-Glimmer-1.5-30B-INT4` stores three layouts, described in its
/// `packed_quant_config.json`:
///
/// - `weight_packed`, `weight_scale`, `weight_offset`: the quantization-aware-trained language
///   model. 4-bit codes in groups of 256, `w = (q + offset) * scale`.
/// - `weight_packed`, `weight_scale`, `weight_min`: vision INT4 in groups of 32,
///   `w = q * scale + min`.
/// - `weight` (int8), `weight_scale`: vision INT8 symmetric in groups of 32, `w = q * scale`.
///
/// Each is `w = q * scale + bias` over codes that MLX packs the same way (low bits first), so
/// the codes are reused bit for bit and the trained grid is never re-rounded. Two MLX limits
/// set the rest:
///
/// - Kernels exist for groups of 32, 64 and 128. A group of 256 becomes two groups of 128 that
///   share its scale and bias, which is exact.
/// - `quantizedMatmul` promotes `bfloat16` activations with `float16` scales to `float32`, so
///   scales and biases are stored in `bfloat16`. Rounding the scale moves every weight by
///   `q * Δscale`; the bias absorbs that error at the group's mean code (least squares). On
///   layer 10's `down_proj` the mean error is 1.2% of a quantization step, against 19% when
///   the dequantized weights are quantized again at group size 64.
enum MuseGlimmerPackedCheckpoint {

    /// Replaces each packed module with `weight`, `scales` and `biases`, and records its
    /// quantization so that the loader builds a matching quantized layer.
    static func convert(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let suffix = ".weight_scale"
        let modules = checkpoint.weights.keys.filter { $0.hasSuffix(suffix) }
            .map { String($0.dropLast(suffix.count)) }
        guard !modules.isEmpty else { return checkpoint }

        var checkpoint = checkpoint
        var layers = checkpoint.perLayerQuantization?.perLayerQuantization ?? [:]
        for module in modules {
            let layer = try PackedLayer(module, in: &checkpoint.weights)
            let groupSize = try layer.groupSize()
            let (scales, biases) = layer.affine(groupSize: groupSize)
            // Stream the large language matrices so their temporary buffers can be reused.
            // Keep vision lazy until the loader releases the original signed weights.
            if groupSize == 128 { asyncEval(scales, biases) }
            checkpoint.weights["\(module).weight"] = layer.bytes.view(dtype: .uint32)
            checkpoint.weights["\(module).scales"] = scales
            checkpoint.weights["\(module).biases"] = biases
            layers[module] = .quantize(.init(groupSize: groupSize, bits: layer.bits))
        }
        checkpoint.perLayerQuantization = .init(
            quantization: checkpoint.perLayerQuantization?.quantization,
            perLayerQuantization: layers)
        return checkpoint
    }
}

// Fuse the two nibble reads and addition into one pass over the packed bytes.
private let nibbleSums: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { bytes in
    (bytes & 0x0F) + (bytes >> 4)
}

/// One packed module, removed from the checkpoint tensors.
private struct PackedLayer {
    /// Codes in MLX packing order: `[N, K * bits / 8]`.
    let bytes: MLXArray
    let bits: Int
    /// `[N, K / sourceGroupSize]`, `float32`.
    let scale: MLXArray
    /// The exact affine bias, `[N, K / sourceGroupSize]`, `float32`.
    let bias: MLXArray
    let module: String

    init(_ module: String, in weights: inout [String: MLXArray]) throws {
        self.module = module
        guard let scale = weights.removeValue(forKey: "\(module).weight_scale") else {
            throw VLMError.processing("\(module) has no weight_scale")
        }
        self.scale = scale.asType(.float32)

        if let packed = weights.removeValue(forKey: "\(module).weight_packed") {
            bytes = packed
            bits = 4
            if let offset = weights.removeValue(forKey: "\(module).weight_offset") {
                bias = offset.asType(.float32) * self.scale
            } else if let minimum = weights.removeValue(forKey: "\(module).weight_min") {
                bias = minimum.asType(.float32)
            } else {
                throw VLMError.processing("\(module) has packed codes but no offset or minimum")
            }
        } else if let weight = weights.removeValue(forKey: "\(module).weight"),
            weight.dtype == .int8
        {
            // Symmetric [-127, 127] becomes unsigned [1, 255] with a bias of -128 * scale.
            bytes = (weight.asType(.int16) + 128).asType(.uint8)
            bits = 8
            bias = -128 * self.scale
        } else {
            throw VLMError.processing("\(module) has a weight_scale but no supported layout")
        }
    }

    var columns: Int { bytes.dim(-1) * 8 / bits }

    /// The largest MLX group size that divides the stored group.
    func groupSize() throws -> Int {
        let sourceGroupSize = columns / scale.dim(-1)
        guard sourceGroupSize * scale.dim(-1) == columns,
            let groupSize = [128, 64, 32].first(where: { sourceGroupSize % $0 == 0 })
        else {
            throw VLMError.processing(
                "\(module) uses \(columns) columns in \(scale.dim(-1)) groups, "
                    + "which MLX cannot represent")
        }
        return groupSize
    }

    /// `bfloat16` scales and least-squares biases for MLX groups of `groupSize`.
    func affine(groupSize: Int) -> (scales: MLXArray, biases: MLXArray) {
        let count = columns / scale.dim(-1) / groupSize
        let scale = repeated(self.scale, count: count, axis: -1)
        let bias = repeated(self.bias, count: count, axis: -1)

        // MLX sums UInt8 into UInt32. Even 128 codes of 255 sum exactly in Float32.
        let codes = bits == 4 ? nibbleSums(bytes) : bytes
        let meanCode =
            codes.reshaped(bytes.dim(0), scale.dim(-1), -1).sum(axis: -1).asType(.float32)
            / Float(groupSize)

        let scales = scale.asType(.bfloat16)
        let biases = bias + meanCode * (scale - scales.asType(.float32))
        return (scales, biases.asType(.bfloat16))
    }
}
