// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// Implementation of LoRA `Linear` replacement layer.
///
/// This layer implements the LoRA capabilities for `Linear` layers, specifically:
///
/// - converting `Linear` or `QuantizedLinear` layers to ``LoRALinear`` / ``QLoRALinear``
/// - converting ``LoRALinear`` back to `Linear` or `QuantizedLinear` via ``LoRALinear/fused()``
/// - implementing the LoRA evaluation
/// - applying optional dropout to the LoRA branch during training
///
/// ``QLoRALinear`` is the equivalent class for `QuantizedLinear`.
///
/// This is not typically used directly -- `LoRATrain.convert(model:layers:)` is used to
/// add the adapter layers to a given model.
///
/// ### See Also
/// - [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
/// - [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
/// - ``QLoRALinear``
public class LoRALinear: Linear, LoRALayer {

    public private(set) var scale: Float
    private let baseScale: Float
    let dropout: Dropout
    public var loraEnabled: Bool = true
    public var supportsAdapterWeightSwap: Bool { true }

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray

    /// Optional runtime weight override used by `setAdapterWeights` so callers
    /// can hot-swap adapters (including across different ranks) in O(1) without
    /// violating `@ParameterInfo`'s immutable-binding contract.
    private var overrideLoraA: MLXArray?
    private var overrideLoraB: MLXArray?

    required public convenience init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, linear: Linear
    ) {
        self.init(
            inputDimensions, outputDimensions, rank: rank, bias: bias, scale: scale,
            dropout: 0.0, linear: linear)
    }

    public init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, dropout: Float, linear: Linear
    ) {
        precondition(type(of: linear) == Linear.self, "LoRALinear cannot adapt \(type(of: linear))")

        // Scale for low-rank update
        self.scale = scale
        self.baseScale = scale
        self.dropout = Dropout(p: dropout)

        // Low rank lora weights
        let loraScale = 1 / sqrt(Float(inputDimensions))
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])

        super.init(weight: linear.weight, bias: linear.bias)

        freeze()
    }

    /// Inference skeleton initializer: allocates zero tensors in `dtype` (defaults to
    /// `linear.weight.dtype`) with `loraEnabled` defaulting to `false` so runtime
    /// multi-adapter swapping does not generate random weights.
    public init(
        skeletonFor linear: Linear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) {
        precondition(type(of: linear) == Linear.self, "LoRALinear cannot adapt \(type(of: linear))")

        let (outputDimensions, inputDimensions) = linear.shape
        let targetDType = dtype ?? linear.weight.dtype
        self.scale = scale
        self.baseScale = scale
        self.dropout = Dropout(p: 0.0)
        self.loraEnabled = enabled
        self._loraA.wrappedValue = MLXArray.zeros([inputDimensions, rank], dtype: targetDType)
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions], dtype: targetDType)

        super.init(weight: linear.weight, bias: linear.bias)

        freeze()
    }

    /// Create an inference-only LoRA skeleton layer wrapping `linear` (or `QuantizedLinear`),
    /// with zero-initialized weights and `loraEnabled` defaulting to `false`.
    public static func skeleton(
        linear: Linear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) -> LoRALayer {
        guard
            let result = skeletonAdapter(
                for: linear, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
        else {
            preconditionFailure("LoRA cannot adapt \(type(of: linear))")
        }
        return result
    }

    /// A LoRA skeleton for `linear`, or `nil` if ``LoRABase`` rejects it.
    static func skeletonAdapter(
        for linear: Linear, rank: Int, scale: Float, dtype: DType?, enabled: Bool
    ) -> LoRALayer? {
        let result: LoRALayer
        switch LoRABase(linear) {
        case .linear(let base):
            result = LoRALinear(
                skeletonFor: base, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
        case .quantized(let base):
            result = QLoRALinear(
                skeletonFor: base, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
        case nil:
            return nil
        }
        result.train(linear.training)
        return result
    }

    /// Replace the active low-rank weight matrices and scale in O(1) for inference.
    ///
    /// - Important: Runtime overrides shadow `@ParameterInfo` (`loraA`/`loraB`) so
    ///   `parameters()`, `trainableParameters()`, and `update(parameters:)` continue to
    ///   see the original `@ParameterInfo` tensors until `clearAdapterWeights()` is called.
    ///   Callers must validate shapes and dtypes via `LoRAContainer.validateAdapterWeights`
    ///   prior to swapping. `loraEnabled` is unchanged by this call.
    public func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.overrideLoraA = loraA
        self.overrideLoraB = loraB
        self.scale = scale
    }

    /// Release any runtime override tensors and restore `@ParameterInfo` visibility and initial scale.
    public func clearAdapterWeights() {
        self.overrideLoraA = nil
        self.overrideLoraB = nil
        self.scale = baseScale
    }

    /// Freeze all parameters except the lora parameters
    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        // realize the keys and omit the lora parameters
        let keys =
            (keys ?? self.filterMap(filter: Self.filterLocalParameters).flattened().map { $0.0 })
            .filter {
                $0 != "lora_a" && $0 != "lora_b"
            }
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    /// Convert a `Linear` or `QuantizedLinear` layer into a new `Linear` layer
    /// that implements the `LoRA` adapter.
    ///
    /// An existing adapter layer is replaced: the new adapter wraps its base layer.
    ///
    /// This is typically called via `LoRATrain.convert(model:layers:)`.
    ///
    /// - Precondition: the base layer is exactly `Linear` or `QuantizedLinear`. Subclasses such
    ///   as `HadamardQuantizedLinear` can carry state the adapter would drop.
    ///
    /// ### See Also
    /// - ``QLoRALinear/from(linear:rank:scale:dropout:)``
    public static func from(
        linear: Linear, rank: Int = 8, scale: Float = 20.0, dropout: Float = 0.0
    ) -> LoRALayer {
        guard let result = adapter(for: linear, rank: rank, scale: scale, dropout: dropout) else {
            preconditionFailure("LoRA cannot adapt \(type(of: linear))")
        }
        return result
    }

    /// A LoRA adapter for `linear` in its training mode, or `nil` if ``LoRABase`` rejects it.
    static func adapter(
        for linear: Linear, rank: Int, scale: Float, dropout: Float
    ) -> LoRALayer? {
        let result: LoRALayer
        switch LoRABase(linear) {
        case .linear(let base):
            let (outputDimensions, inputDimensions) = base.shape
            result = LoRALinear(
                inputDimensions, outputDimensions, rank: rank, scale: scale, dropout: dropout,
                linear: base)
        case .quantized(let base):
            let (outputDimensions, inputDimensions) = base.shape
            result = QLoRALinear(
                inputDimensions, outputDimensions, rank: rank, scale: scale, dropout: dropout,
                linear: base)
        case nil:
            return nil
        }
        result.train(linear.training)
        return result
    }

    /// Convert back into a fused `Linear` layer.
    ///
    /// When `loraEnabled == false` or `scale == 0.0`, returns the unadapted base layer
    /// via `reverted()` instead of baking in inactive adapter weights.
    ///
    /// ### See Also
    /// - ``QLoRALinear/fused()``
    public func fused() -> Module {
        if !loraEnabled || scale == 0.0 {
            return reverted()
        }
        let dtype = weight.dtype
        let activeA = overrideLoraA ?? loraA
        let activeB = overrideLoraB ?? loraB
        let loraB = (scale * activeB.T).asType(dtype)
        let loraA = activeA.T.asType(dtype)
        return Linear(weight: weight + matmul(loraB, loraA), bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        if !loraEnabled || scale == 0.0 { return y }
        let activeA = overrideLoraA ?? self.loraA
        let activeB = overrideLoraB ?? self.loraB
        let xLora = x.dtype == activeA.dtype ? x : x.asType(activeA.dtype)
        let z = matmul(matmul(dropout(xLora), activeA), activeB)
        let scaled = scale == 1.0 ? z : scale * z
        // Adapter checkpoints and base weights can use different 16-bit
        // formats (commonly fp16 LoRA over a bf16 model). MLX promotes
        // bf16 + fp16 to fp32, so adding `z` directly silently changes the
        // projection's public dtype and every downstream kernel
        // specialization. Keep the replacement layer's output contract
        // identical to the base layer, matching mlx-lm's LoRA path.
        return y + scaled.asType(y.dtype)
    }
}

/// Implementation of LoRA `QuantizedLinear` replacement layer.
///
/// See ``LoRALinear`` (equivalent class for `Linear` layers) for more information.
public class QLoRALinear: QuantizedLinear, LoRALayer {

    public private(set) var scale: Float
    private let baseScale: Float
    let dropout: Dropout
    public var loraEnabled: Bool = true
    public var supportsAdapterWeightSwap: Bool { true }

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray

    /// Optional runtime weight override used by `setAdapterWeights` so callers
    /// can hot-swap adapters (including across different ranks) in O(1) without
    /// violating `@ParameterInfo`'s immutable-binding contract.
    private var overrideLoraA: MLXArray?
    private var overrideLoraB: MLXArray?

    required public convenience init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, linear: QuantizedLinear
    ) {
        self.init(
            inputDimensions, outputDimensions, rank: rank, bias: bias, scale: scale,
            dropout: 0.0, linear: linear)
    }

    public init(
        _ inputDimensions: Int, _ outputDimensions: Int, rank: Int = 8, bias: Bool = false,
        scale: Float = 20.0, dropout: Float, linear: QuantizedLinear
    ) {
        precondition(
            type(of: linear) == QuantizedLinear.self,
            "QLoRALinear cannot adapt \(type(of: linear))")

        // Scale for low-rank update
        self.scale = scale
        self.baseScale = scale
        self.dropout = Dropout(p: dropout)

        // Low rank lora weights
        let loraScale = 1 / sqrt(Float(inputDimensions))
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])

        super.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode,
            globalScale: linear.globalScale)

        // start frozen except for the lora keys
        freeze()
    }

    /// Inference skeleton initializer: allocates zero tensors in `dtype` (defaults to
    /// `linear.scales.dtype` when floating-point, otherwise `.bfloat16`) with
    /// `loraEnabled` defaulting to `false` so runtime multi-adapter swapping does not
    /// generate random weights.
    public init(
        skeletonFor linear: QuantizedLinear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) {
        precondition(
            type(of: linear) == QuantizedLinear.self,
            "QLoRALinear cannot adapt \(type(of: linear))")

        let (outputDimensions, inputDimensions) = linear.shape
        let targetDType =
            dtype ?? (linear.scales.dtype.isFloatingPoint ? linear.scales.dtype : .bfloat16)
        self.scale = scale
        self.baseScale = scale
        self.dropout = Dropout(p: 0.0)
        self.loraEnabled = enabled
        self._loraA.wrappedValue = MLXArray.zeros([inputDimensions, rank], dtype: targetDType)
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions], dtype: targetDType)

        super.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode,
            globalScale: linear.globalScale)

        freeze()
    }

    public static func skeleton(
        linear: QuantizedLinear,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil,
        enabled: Bool = false
    ) -> LoRALayer {
        LoRALinear.skeleton(
            linear: linear, rank: rank, scale: scale, dtype: dtype, enabled: enabled)
    }

    /// Replace the active low-rank weight matrices and scale in O(1) for inference.
    ///
    /// - Important: Runtime overrides shadow `@ParameterInfo` (`loraA`/`loraB`) so
    ///   `parameters()`, `trainableParameters()`, and `update(parameters:)` continue to
    ///   see the original `@ParameterInfo` tensors until `clearAdapterWeights()` is called.
    ///   Callers must validate shapes and dtypes via `LoRAContainer.validateAdapterWeights`
    ///   prior to swapping. `loraEnabled` is unchanged by this call.
    public func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float) {
        self.overrideLoraA = loraA
        self.overrideLoraB = loraB
        self.scale = scale
    }

    /// Release any runtime override tensors and restore `@ParameterInfo` visibility and initial scale.
    public func clearAdapterWeights() {
        self.overrideLoraA = nil
        self.overrideLoraB = nil
        self.scale = baseScale
    }

    /// Freeze all parameters except the lora parameters
    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        // realize the keys and omit the lora parameters
        let keys =
            (keys ?? self.filterMap(filter: Self.filterLocalParameters).flattened().map { $0.0 })
            .filter {
                $0 != "lora_a" && $0 != "lora_b"
            }
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    /// Convert a `QuantizedLinear` layer into a new `Linear` layer
    /// that implements the `LoRA` adapter.
    ///
    /// An existing adapter layer is replaced: the new adapter wraps its base layer.
    ///
    /// This is typically called via `LoRATrain.convert(model:layers:)`.
    ///
    /// - Precondition: the base layer is exactly `QuantizedLinear`. Subclasses such as
    ///   `HadamardQuantizedLinear` can carry state the adapter would drop.
    ///
    /// ### See Also
    /// - ``LoRALinear/from(linear:rank:scale:dropout:)``
    public static func from(
        linear: QuantizedLinear, rank: Int = 8, scale: Float = 20.0, dropout: Float = 0.0
    ) -> LoRALayer {
        LoRALinear.from(linear: linear, rank: rank, scale: scale, dropout: dropout)
    }

    /// Convert back into a fused `QuantizedLinear` layer.
    ///
    /// When `loraEnabled == false` or `scale == 0.0`, returns the unadapted base layer
    /// via `reverted()` instead of baking in inactive adapter weights.
    ///
    /// ### See Also
    /// - ``LoRALinear/fused()``
    public func fused() -> Module {
        if !loraEnabled || scale == 0.0 {
            return reverted()
        }
        let weight = dequantizedWeight()
        let dtype = weight.dtype
        let activeA = overrideLoraA ?? loraA
        let activeB = overrideLoraB ?? loraB
        let loraB = (scale * activeB.T).asType(dtype)
        let loraA = activeA.T.asType(dtype)
        return QuantizedLinear(
            weight: weight + matmul(loraB, loraA),
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Microscaled modes store integer scales; only affine scales carry the activation dtype.
        let y = super.callAsFunction(scales.dtype.isFloatingPoint ? x.asType(scales.dtype) : x)
        if !loraEnabled || scale == 0.0 { return y }
        let activeA = overrideLoraA ?? self.loraA
        let activeB = overrideLoraB ?? self.loraB
        let xLora = x.dtype == activeA.dtype ? x : x.asType(activeA.dtype)
        let z = matmul(matmul(dropout(xLora), activeA), activeB)
        let scaled = scale == 1.0 ? z : scale * z
        return y + scaled.asType(y.dtype)
    }
}
