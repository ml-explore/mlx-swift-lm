//
//  LoRA+Container.swift
//  mlx-libraries
//
//  Created by Ivan Petrukha on 02.06.2025.
//

import Foundation
import MLX
import MLXNN

/// Configuration for how LoRA or DoRA should be applied.
///
/// Note: It's compatible with `adapter_config.json` file created during training using MLX libraries.
///
/// Example:
/// ```json
/// {
///   "fine_tune_type": "lora",
///   "num_layers": 28,
///   "lora_parameters": {
///     "rank": 16,
///     "dropout": 0.05,
///     "scale": 20.0
///   }
/// }
/// ```
public struct LoRAConfiguration: Sendable, Codable {

    public enum FineTuneType: String, Sendable, Codable {
        case lora
        case dora
    }

    public struct LoRAParameters: Sendable, Codable {

        public let rank: Int
        public let scale: Float
        /// Probability of dropping LoRA inputs during training. Disabled in evaluation mode.
        public let dropout: Float
        public let keys: [String]?

        public init(
            rank: Int = 8, scale: Float = 10.0, dropout: Float = 0.0,
            keys: [String]? = nil
        ) {
            precondition(
                Self.isValidDropout(dropout),
                "LoRA dropout must be greater than or equal to 0 and less than 1")
            self.rank = rank
            self.scale = scale
            self.dropout = dropout
            self.keys = keys
        }

        enum CodingKeys: String, CodingKey {
            case rank
            case scale
            case dropout
            case keys
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            rank = try container.decode(Int.self, forKey: .rank)
            scale = try container.decode(Float.self, forKey: .scale)
            let dropout = try container.decodeIfPresent(Float.self, forKey: .dropout) ?? 0.0
            guard Self.isValidDropout(dropout) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .dropout, in: container,
                    debugDescription: "LoRA dropout must be in the range [0, 1)")
            }
            self.dropout = dropout
            keys = try container.decodeIfPresent([String].self, forKey: .keys)
        }

        static func isValidDropout(_ dropout: Float) -> Bool {
            (0.0 ..< 1.0).contains(dropout)
        }
    }

    public let numLayers: Int
    public let fineTuneType: FineTuneType
    public let loraParameters: LoRAParameters

    public init(
        numLayers: Int = 16,
        fineTuneType: FineTuneType = .lora,
        loraParameters: LoRAParameters = .init()
    ) {
        self.numLayers = numLayers
        self.fineTuneType = fineTuneType
        self.loraParameters = loraParameters
    }

    enum CodingKeys: String, CodingKey {
        case numLayers = "num_layers"
        case fineTuneType = "fine_tune_type"
        case loraParameters = "lora_parameters"
    }
}

/// Pre-loaded, dtype-normalized LoRA adapter weights ready for O(1) runtime swapping.
///
/// All arrays in `weights` are eagerly evaluated in `init` so the struct is safe to
/// send across concurrency domains (`@unchecked Sendable`).
public struct LoRAPreloadedAdapter: @unchecked Sendable {
    public let configuration: LoRAConfiguration
    public let weights: [String: (a: MLXArray, b: MLXArray)]
    public let effectiveScale: Float
    public let dtype: DType

    public init(
        configuration: LoRAConfiguration,
        weights: [String: (a: MLXArray, b: MLXArray)],
        effectiveScale: Float,
        dtype: DType
    ) {
        self.configuration = configuration
        self.weights = weights
        self.effectiveScale = effectiveScale
        self.dtype = dtype

        let arrays = weights.values.flatMap { [$0.a, $0.b] }
        if !arrays.isEmpty {
            eval(arrays)
        }
    }
}

/// A container for managing LoRA or DoRA adapters and applying them to a language model.
///
/// This struct conforms to `ModelAdapter` and can dynamically inject, remove, or fuse adapters into a model at runtime.
public struct LoRAContainer: ModelAdapter, @unchecked Sendable {

    /// The configuration used to construct this adapter container.
    public let configuration: LoRAConfiguration

    /// The parameter values for the adapter modules.
    ///
    /// * Important: this contains MLXArray which is not Sendable, but in this case
    /// we ensure that they are fully evaluated and never updated.  These static MLXArrays
    /// are usable across threads but we cannot prove so to the type checker so this
    /// is left as `@unchecked Sendable`.
    public let parameters: ModuleParameters

    public init(
        configuration: LoRAConfiguration,
        parameters: consuming ModuleParameters
    ) {
        self.configuration = configuration
        self.parameters = parameters
        // ensure that the parameters are fully evaluated before we promise
        // that they are Sendable
        eval(self.parameters)
    }

    /// Creates a `LoRAContainer` by applying the configuration to a compatible `LanguageModel`.
    ///
    /// Note:  This function freezes the model base weights and applies LoRA layers to it.
    ///
    /// - Throws: ``ModelAdapterError/unsupportedLayer(key:type:)`` if a targeted layer is a
    ///   `Linear` subclass the adapters cannot reproduce. The model is unchanged in that case.
    public static func from(
        model: LanguageModel,
        configuration: LoRAConfiguration = .init()
    ) throws -> LoRAContainer {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "LoRA adapters are not supported on a pipeline-parallel model.")
        }
        guard let lora = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }

        let layers = lora.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        let adapters = try adapterReplacements(
            in: layers, keys: keys, configuration: configuration)
        model.freeze()
        apply(adapters, to: model)

        return LoRAContainer(
            configuration: configuration,
            parameters: model.trainableParameters()
        )
    }

    /// Loads a `LoRAContainer` from a directory containing adapter weights and configuration.
    public static func from(directory: URL) throws -> LoRAContainer {
        let configurationURL = directory.appending(component: "adapter_config.json")
        let configurationData = try Data(contentsOf: configurationURL)
        let configuration = try JSONDecoder()
            .decode(LoRAConfiguration.self, from: configurationData)

        let weightsURL = directory.appending(component: "adapters.safetensors")
        let weights = try MLX.loadArrays(url: weightsURL)
        let parameters = ModuleParameters.unflattened(weights)

        return LoRAContainer(
            configuration: configuration,
            parameters: parameters
        )
    }

    /// Applies adapter modules (LoRA or DoRA) to the given model.
    ///
    /// This method replaces target layers in the model with corresponding
    /// adapter layers based on the configuration. It also loads adapter-specific
    /// weights into the model. Replacement layers preserve the model's current
    /// training or evaluation mode. Models placed in a ``ModelContext`` are in
    /// evaluation mode by default.
    ///
    /// - Throws: ``ModelAdapterError/unsupportedLayer(key:type:)`` if a targeted layer is a
    ///   `Linear` subclass the adapters cannot reproduce. The model is unchanged in that case.
    public func load(into model: LanguageModel) throws {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "LoRA adapters are not supported on a pipeline-parallel model.")
        }
        guard let lora = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }

        let layers = lora.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        let adapters = try adapterReplacements(
            in: layers, keys: keys, configuration: configuration)
        apply(adapters, to: model)

        try model.update(
            parameters: parameters,
            verify: .noUnusedKeys
        )
    }

    /// Permanently fuses the adapter weights into the model's base layers.
    ///
    /// After fusion, adapter weights become part of the model’s original parameters,
    /// and adapter layers are no longer needed.
    ///
    /// - Throws: the errors of ``load(into:)``.
    public func fuse(with model: LanguageModel) throws {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "LoRA adapters are not supported on a pipeline-parallel model.")
        }
        guard let lora = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }

        try load(into: model)
        let layers = lora.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        apply(
            replacements(in: layers, keys: keys) { (_, lora: LoRALayer) in lora.fused() },
            to: model)
    }

    /// Removes adapter layers (LoRA or DoRA) and restores the model to its original form.
    ///
    /// This method reverts each adapted layer to its original linear layer, if possible.
    public func unload(from model: LanguageModel) {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            return
        }
        guard let lora = model as? LoRAModel else {
            return  // Don't throw an error because nothing was likely applied before
        }

        let layers = lora.loraLayers.suffix(configuration.numLayers)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        apply(
            replacements(in: layers, keys: keys) { (_, lora: LoRALayer) in lora.reverted() },
            to: model)
    }

    // MARK: - Runtime Multi-Adapter Support

    /// Installs skeleton `LoRALinear` / `QLoRALinear` layers once (initially disabled with
    /// `loraEnabled = false` and zero-initialized tensors in `dtype`) across the last
    /// `numLayers` entries of `model.loraLayers`.
    ///
    /// - Important: Idempotent — any layer already wrapped as a `LoRALayer` is left untouched
    ///   with its existing `rank`, `scale`, `dtype`, and `loraEnabled` state. Throws
    ///   `ModelAdapterError.invalidAdapterWeights` if zero layers match `targetKeys` within the
    ///   targeted `suffix(numLayers)` range, or `ModelAdapterError.unsupportedLayer(key:type:)`
    ///   if a targeted layer is a `Linear` subclass that cannot be adapted (leaving the model
    ///   unchanged).
    /// - Returns: `(path, layer)` handles scoped to the targeted `suffix(numLayers)` layers,
    ///   keyed by full module path from `model` root (matching `adapters.safetensors` keys
    ///   after stripping `.lora_a`/`.lora_b`).
    @discardableResult
    public static func installSkeleton(
        into model: LanguageModel,
        numLayers: Int,
        keys: [String]? = nil,
        rank: Int = 8,
        scale: Float = 20.0,
        dtype: DType? = nil
    ) throws -> [(path: String, layer: LoRALayer)] {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "LoRA adapters are not supported on a pipeline-parallel model.")
        }
        guard let lora = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }
        guard numLayers > 0 else {
            throw ModelAdapterError.invalidAdapterWeights("numLayers must be > 0 (got \(numLayers))")
        }
        guard rank > 0 else {
            throw ModelAdapterError.invalidAdapterWeights("rank must be > 0 (got \(rank))")
        }
        guard scale.isFinite else {
            throw ModelAdapterError.invalidAdapterWeights("scale must be finite (got \(scale))")
        }

        let layers = lora.loraLayers.suffix(numLayers)
        let targetKeys = keys ?? lora.loraDefaultKeys
        var matchedCount = 0
        let skeletonReplacements = try replacements(in: layers, keys: targetKeys) {
            (key, target: Module) -> Module? in
            if target is LoRALayer {
                matchedCount += 1
                return nil
            }
            guard let linear = target as? Linear else {
                return nil
            }
            guard
                let skeleton = LoRALinear.skeletonAdapter(
                    for: linear, rank: rank, scale: scale, dtype: dtype, enabled: false)
            else {
                throw ModelAdapterError.unsupportedLayer(
                    key: key, type: String(describing: type(of: linear)))
            }
            matchedCount += 1
            return skeleton
        }

        guard matchedCount > 0 else {
            throw ModelAdapterError.invalidAdapterWeights(
                "installSkeleton matched 0 layers (numLayers=\(numLayers), keys=\(targetKeys.count))"
            )
        }

        apply(skeletonReplacements, to: model)
        prepareInferenceState(in: model)

        let targetLayerIDs = Set(layers.flatMap { layer in
            layer.namedModules().compactMap { _, module -> ObjectIdentifier? in
                guard let loraLayer = module as? LoRALayer else { return nil }
                return ObjectIdentifier(loraLayer)
            }
        })
        let handles = model.loraLayerHandles().filter {
            targetLayerIDs.contains(ObjectIdentifier($0.layer))
        }
        let zeroParams = handles.flatMap { _, layer -> [MLXArray] in
            if let q = layer as? QLoRALinear {
                return [q.loraA, q.loraB]
            } else if let l = layer as? LoRALinear {
                return [l.loraA, l.loraB]
            }
            return []
        }
        if !zeroParams.isEmpty {
            eval(zeroParams)
        }
        return handles
    }

    /// Loads MLX-native `adapter_config.json` and `adapters.safetensors` from `directory`
    /// (not PEFT format), validates 100% of tensor keys and rank shapes, casts all adapter
    /// weights to `dtype` (default `.bfloat16`), and optionally folds `scale` into `lora_b`
    /// (yielding `effectiveScale == 1.0`).
    ///
    /// - Note: Full `[inDim, rank]` / `[rank, outDim]` shape checks against a live model are
    ///   deferred to `validateAdapterWeights(_:against:)`. Folding large scales into `.float16`
    ///   may overflow `65504` or underflow `< 6e-8`; prefer `.bfloat16` when `foldScale == true`.
    public static func loadWeightsDictionary(
        from directory: URL,
        dtype: DType = .bfloat16,
        foldScale: Bool = false
    ) throws -> LoRAPreloadedAdapter {
        let configurationURL = directory.appending(component: "adapter_config.json")
        let configurationData = try Data(contentsOf: configurationURL)
        let configuration = try JSONDecoder()
            .decode(LoRAConfiguration.self, from: configurationData)

        guard configuration.fineTuneType == .lora else {
            throw ModelAdapterError.unsupportedAdapterType(configuration.fineTuneType.rawValue)
        }
        guard configuration.numLayers > 0 else {
            throw ModelAdapterError.invalidAdapterWeights(
                "num_layers must be > 0 (got \(configuration.numLayers))")
        }
        let rank = configuration.loraParameters.rank
        guard rank > 0 else {
            throw ModelAdapterError.invalidAdapterWeights("rank must be > 0 (got \(rank))")
        }
        let configScale = configuration.loraParameters.scale
        guard configScale.isFinite else {
            throw ModelAdapterError.invalidAdapterWeights("scale must be finite (got \(configScale))")
        }

        let weightsURL = directory.appending(component: "adapters.safetensors")
        let raw = try MLX.loadArrays(url: weightsURL)
        guard !raw.isEmpty else {
            throw ModelAdapterError.invalidAdapterWeights("adapters.safetensors contains no tensors")
        }

        var loraAMap: [String: MLXArray] = [:]
        var loraBMap: [String: MLXArray] = [:]

        for (key, tensor) in raw {
            if key.hasSuffix(".lora_a") {
                let path = String(key.dropLast(".lora_a".count))
                loraAMap[path] = tensor
            } else if key.hasSuffix(".lora_b") {
                let path = String(key.dropLast(".lora_b".count))
                loraBMap[path] = tensor
            } else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Unexpected tensor key '\(key)' (expected .lora_a or .lora_b)")
            }
        }

        let aKeys = Set(loraAMap.keys)
        let bKeys = Set(loraBMap.keys)
        if aKeys != bKeys {
            let missingB = aKeys.subtracting(bKeys).sorted()
            let missingA = bKeys.subtracting(aKeys).sorted()
            throw ModelAdapterError.invalidAdapterWeights(
                "Unpaired LoRA tensors — missing lora_b: \(missingB.prefix(5)), missing lora_a: \(missingA.prefix(5))"
            )
        }

        let shouldFold = foldScale && configScale != 1.0 && configScale != 0.0
        let effectiveScale: Float = (foldScale && configScale != 0.0) ? 1.0 : configScale

        var result: [String: (a: MLXArray, b: MLXArray)] = [:]
        result.reserveCapacity(loraAMap.count)

        for path in aKeys.sorted() {
            guard let rawA = loraAMap[path], let rawB = loraBMap[path] else { continue }
            guard rawA.ndim == 2, rawA.dim(1) == rank else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Invalid lora_a shape for '\(path)': got \(rawA.shape), expected [in, \(rank)]")
            }
            guard rawB.ndim == 2, rawB.dim(0) == rank else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Invalid lora_b shape for '\(path)': got \(rawB.shape), expected [\(rank), out]")
            }

            let castA = rawA.dtype == dtype ? rawA : rawA.asType(dtype)
            let castB: MLXArray
            if configScale == 0.0 && foldScale {
                castB = MLXArray.zeros(rawB.shape, dtype: dtype)
            } else if shouldFold {
                castB = (rawB.asType(.float32) * configScale).asType(dtype)
            } else {
                castB = rawB.dtype == dtype ? rawB : rawB.asType(dtype)
            }

            result[path] = (a: castA, b: castB)
        }

        return LoRAPreloadedAdapter(
            configuration: configuration,
            weights: result,
            effectiveScale: effectiveScale,
            dtype: dtype
        )
    }

    /// Validates that `preloaded` is non-empty, has a finite `effectiveScale`, matching
    /// weight dtypes, and that 100% of module paths and tensor shapes in `preloaded` match
    /// swappable `LoRALayer` handles (`supportsAdapterWeightSwap == true`) in `layerMap`.
    ///
    /// - Note: Checks `preloaded.weights.keys ⊆ layerMap.keys` (subset, not equality).
    ///   Callers swapping from a wider adapter to a narrower adapter must disable untouched
    ///   handles so stale layers do not remain enabled.
    public static func validateAdapterWeights(
        _ preloaded: LoRAPreloadedAdapter,
        against layerMap: [String: LoRALayer]
    ) throws {
        guard !preloaded.weights.isEmpty else {
            throw ModelAdapterError.invalidAdapterWeights("Preloaded adapter contains no weights")
        }
        guard preloaded.effectiveScale.isFinite else {
            throw ModelAdapterError.invalidAdapterWeights(
                "Preloaded adapter effectiveScale must be finite (got \(preloaded.effectiveScale))"
            )
        }
        let rank = preloaded.configuration.loraParameters.rank
        guard rank > 0 else {
            throw ModelAdapterError.invalidAdapterWeights("Preloaded adapter rank must be > 0 (got \(rank))")
        }
        for (path, pair) in preloaded.weights {
            guard let layer = layerMap[path] else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Adapter layer '\(path)' not found on target model (installed handles: \(layerMap.count))"
                )
            }
            guard layer.supportsAdapterWeightSwap else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Target module '\(path)' (\(type(of: layer))) does not support runtime weight swapping"
                )
            }
            guard let linear = layer as? Linear else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Target module '\(path)' is not a Linear/QuantizedLinear subclass")
            }
            guard pair.a.dtype == preloaded.dtype, pair.b.dtype == preloaded.dtype else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "DType mismatch for '\(path)': lora_a=\(pair.a.dtype), lora_b=\(pair.b.dtype), expected \(preloaded.dtype)"
                )
            }
            let (outDim, inDim) = linear.shape
            guard pair.a.shape == [inDim, rank] else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Shape mismatch for '\(path).lora_a': got \(pair.a.shape), expected [\(inDim), \(rank)]"
                )
            }
            guard pair.b.shape == [rank, outDim] else {
                throw ModelAdapterError.invalidAdapterWeights(
                    "Shape mismatch for '\(path).lora_b': got \(pair.b.shape), expected [\(rank), \(outDim)]"
                )
            }
        }
    }
}

/// Children to replace in each of `layers`, keyed by their path in the layer.
private typealias LayerReplacements = [(layer: Module, children: [(String, Module)])]

/// Adapter layers for the targeted `Linear` children of `layers`.
///
/// Throws before anything is replaced if a target is a layer the adapters cannot reproduce.
private func adapterReplacements(
    in layers: ArraySlice<Module>,
    keys: [String],
    configuration: LoRAConfiguration
) throws -> LayerReplacements {
    let parameters = configuration.loraParameters
    let makeAdapter =
        switch configuration.fineTuneType {
        case .lora: LoRALinear.adapter(for:rank:scale:dropout:)
        case .dora: DoRALinear.adapter(for:rank:scale:dropout:)
        }
    return try replacements(in: layers, keys: keys) { (key, linear: Linear) in
        guard
            let adapter = makeAdapter(
                linear, parameters.rank, parameters.scale, parameters.dropout)
        else {
            throw ModelAdapterError.unsupportedLayer(
                key: key, type: String(describing: type(of: linear)))
        }
        return adapter
    }
}

/// Transforms the children of `layers` whose path is in `keys` and whose type is `T`.
private func replacements<T>(
    in layers: ArraySlice<Module>,
    keys: [String],
    transforming transform: (String, T) throws -> Module?
) rethrows -> LayerReplacements {
    try layers.compactMap { layer in
        let children = try layer.namedModules().compactMap { key, child -> (String, Module)? in
            guard keys.contains(key), let child = child as? T,
                let transformed = try transform(key, child)
            else { return nil }
            return (key, transformed)
        }
        return children.isEmpty ? nil : (layer, children)
    }
}

/// Applies `replacements` to the model's layers.
///
/// Invalidates the model's compiled traces on any replacement: a trace holds the
/// module tree it was built from, so an adapter added, fused, or reverted here
/// would otherwise be invisible to it.
private func apply(_ replacements: LayerReplacements, to model: Module) {
    guard !replacements.isEmpty else { return }
    for (layer, children) in replacements {
        layer.update(modules: .unflattened(children))
    }
    model.invalidateCompiledTraces()
}
