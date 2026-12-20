//
//  LoRAModel.swift
//  mlx-libraries
//
//  Created by Ivan Petrukha on 03.06.2025.
//

import Foundation
import MLX
import MLXNN

/// Metadata describing where a model applies LoRA adapters.
public struct LoRAModelMetadata: Sendable, Equatable {
    /// Number of model layers that support LoRA adapters.
    public let layerCount: Int

    /// Default module paths, relative to each LoRA layer, that receive adapters.
    public let defaultKeys: [String]

    public init(layerCount: Int, defaultKeys: [String]) {
        self.layerCount = layerCount
        self.defaultKeys = defaultKeys
    }
}

extension ModelTypeRegistry where T == any LanguageModel {
    /// Inspects the registered model's LoRA layers without loading checkpoint weights.
    ///
    /// Model construction and metadata access use an independent random state.
    /// Returns `nil` if the model does not conform to ``LoRAModel``.
    public func loraMetadata(configurationData: Data) throws -> LoRAModelMetadata? {
        try withRandomState(MLXRandom.RandomState(seed: 0)) {
            let configuration = try JSONDecoder.json5().decode(
                BaseConfiguration.self, from: configurationData)
            let model = try createModel(
                configuration: configurationData, modelType: configuration.modelType)
            return (model as? LoRAModel)?.loraMetadata
        }
    }
}

public protocol LoRAModel {

    /// Return the layers to apply LoRA adapters to.
    ///
    /// Typically, this includes all transformer layers.
    /// Must be defined explicitly since we can't unify it across all models.
    var loraLayers: [Module] { get }

    /// Default layer keys to apply LoRA adapters to.
    ///
    /// Used when not specified in `adapter_config.json`.
    /// Otherwise, keys from the config are applied.
    var loraDefaultKeys: [String] { get }
}

extension LoRAModel {

    /// Metadata for configuring LoRA without inspecting checkpoint weight names.
    public var loraMetadata: LoRAModelMetadata {
        LoRAModelMetadata(
            layerCount: loraLayers.count,
            defaultKeys: loraDefaultKeys.sorted()
        )
    }

    /// By default we apply LoRA to all Linear layers.
    /// This is aligned with `mlx-lm` Python logic.
    public var loraDefaultKeys: [String] {
        let namedModules = loraLayers.flatMap { $0.namedModules() }
        let linearKeys = namedModules.compactMap { key, module in
            if module is Linear {
                return key
            } else {
                return nil
            }
        }
        let unique = Set(linearKeys)
        return Array(unique)
    }
}

/// A protocol representing a module that includes a LoRA adapter and can be converted
/// back to its original, unadapted form.
public protocol LoRALayer: Module {

    /// Returns a version of the module with the LoRA adapter permanently fused in.
    func fused() -> Module

    /// Returns the original module, without the LoRA adapter applied.
    func reverted() -> Module

    /// When false the layer behaves as the underlying base layer (no LoRA
    /// term added). Used by callers like `linearSpecGenerate` that need to
    /// toggle the adapter between draft and verify phases without unloading
    /// it.
    ///
    /// A default implementation is provided so existing `LoRALayer`
    /// conformers continue to compile unchanged — they appear as
    /// non-toggleable (always-on) layers, and `setLoRAEnabled(_:)` is a
    /// no-op for them. The four built-in implementations (`LoRALinear`,
    /// `QLoRALinear`, `DoRALinear`, `QDoRALinear`) override this with a
    /// stored property to provide the real toggle.
    var loraEnabled: Bool { get set }

    /// True when this conformer implements `setAdapterWeights(loraA:loraB:scale:)`
    /// (`LoRALinear` and `QLoRALinear`). `DoRALinear`, `QDoRALinear`, and custom
    /// conformers inherit the default `false` so callers can reject unsupported swaps.
    var supportsAdapterWeightSwap: Bool { get }

    /// Replace the adapter's low-rank weight matrices and scale in O(1) without
    /// replacing modules or allocating random tensors.
    ///
    /// - Note: Only supported when `supportsAdapterWeightSwap == true` (`LoRALinear`
    ///   and `QLoRALinear`); `DoRALinear`/`QDoRALinear` inherit a no-op default.
    ///   Does not modify `loraEnabled`. Callers must validate shapes and dtypes via
    ///   `LoRAContainer.validateAdapterWeights` before swapping, and call
    ///   `invalidateCompiledTraces()` on the model if compiled decode traces are active.
    func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float)

    /// Release any runtime override tensors installed by `setAdapterWeights` and
    /// restore `@ParameterInfo` parameter visibility and initial scale.
    func clearAdapterWeights()
}

extension LoRALayer {
    /// Default no-op toggle. Returns true (LoRA always applied) and ignores
    /// writes. Concrete classes that want a real toggle override this with a
    /// stored property — see `LoRALinear` etc.
    public var loraEnabled: Bool {
        get { true }
        set { /* no-op: this conformer doesn't support runtime toggling */  }
    }

    public var supportsAdapterWeightSwap: Bool { false }

    public func setAdapterWeights(loraA: MLXArray, loraB: MLXArray, scale: Float) {
        /* no-op: this conformer doesn't support runtime weight swapping */
    }

    public func clearAdapterWeights() {
        /* no-op: this conformer doesn't retain runtime weight overrides */
    }
}

extension Module {
    /// Walk all submodules and set `loraEnabled` on every `LoRALayer` found.
    ///
    /// This is the generic, always-correct path. For hot loops that toggle
    /// the adapter many times per generation (e.g. speculative decoding),
    /// cache the `[LoRALayer]` list once and call `loraEnabled = enabled`
    /// directly on each — see `NemotronLabsDiffusionModel.setLoRAEnabledFast`.
    public func setLoRAEnabled(_ enabled: Bool) {
        for (_, module) in self.namedModules() {
            if let layer = module as? LoRALayer {
                layer.loraEnabled = enabled
            }
        }
    }

    /// Walk all submodules once and return `(path, layer)` pairs for every
    /// attached `LoRALayer`. Callers can cache this list to swap adapters or
    /// toggle `loraEnabled` at runtime with zero reflection.
    public func loraLayerHandles() -> [(path: String, layer: LoRALayer)] {
        self.namedModules().compactMap { path, module in
            guard let layer = module as? LoRALayer else { return nil }
            return (path: path, layer: layer)
        }
    }

    /// Walk all submodules once and return `(path, layer)` pairs for every
    /// attached `QLoRALinear`.
    public func qLoRALayerHandles() -> [(path: String, layer: QLoRALinear)] {
        self.namedModules().compactMap { path, module in
            guard let layer = module as? QLoRALinear else { return nil }
            return (path: path, layer: layer)
        }
    }
}

/// Default implementation of `reverted()` for `Linear` layers, including support for quantized layers.
extension LoRALayer where Self: Linear {
    public func reverted() -> Module {
        if let quantized = self as? QuantizedLinear {
            return QuantizedLinear(
                weight: quantized.weight, bias: quantized.bias,
                scales: quantized.scales, biases: quantized.biases,
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode,
                globalScale: quantized.globalScale
            )
        } else {
            return Linear(weight: weight, bias: bias)
        }
    }
}

/// A layer the built-in adapters can wrap: exactly `Linear` or `QuantizedLinear`.
///
/// The adapters copy the stock arrays of their base layer, so a subclass that adds state or
/// changes the forward pass, such as `HadamardQuantizedLinear`, is excluded (#800).
enum LoRABase {
    case linear(Linear)
    case quantized(QuantizedLinear)

    /// Classifies `layer`, or the base layer of `layer` if it is already an adapter.
    ///
    /// Returns `nil` for any other `Linear` subclass.
    init?(_ layer: Linear) {
        switch (layer as? LoRALayer)?.reverted() as? Linear ?? layer {
        case let base as QuantizedLinear where type(of: base) == QuantizedLinear.self:
            self = .quantized(base)
        case let base where type(of: base) == Linear.self:
            self = .linear(base)
        default:
            return nil
        }
    }
}

/// Extension for `QuantizedLinear` to provide helper properties.
extension QuantizedLinear {

    /// Computes the dequantized weight matrix using the stored quantization parameters.
    ///
    /// Without a `dtype`, MLX infers it from the scales, or uses bfloat16 for integer scales.
    func dequantizedWeight(dtype: DType? = nil) -> MLXArray {
        dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale,
            dtype: dtype
        )
    }
}
