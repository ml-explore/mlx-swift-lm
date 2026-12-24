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

    /// How many of the model's last layers to adapt. Zero or less adapts every layer, as the
    /// `num_layers` of -1 in mlx-lm adapters does.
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

    fileprivate var layerLimit: Int { numLayers > 0 ? numLayers : .max }

    enum CodingKeys: String, CodingKey {
        case numLayers = "num_layers"
        case fineTuneType = "fine_tune_type"
        case loraParameters = "lora_parameters"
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

        let layers = lora.loraLayers.suffix(configuration.layerLimit)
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
    /// Adapter weights for layers before the last `numLayers` are not loaded.
    ///
    /// - Throws: ``ModelAdapterError/unsupportedLayer(key:type:)`` if a targeted layer is a
    ///   `Linear` subclass the adapters cannot reproduce, or an `UpdateError` if a weight has no
    ///   place in the model or the wrong shape. The model is unchanged when this throws.
    public func load(into model: LanguageModel) throws {
        if (model as? any PipelineParallelModel)?.pipelineStage != nil {
            throw PipelineError.unsupportedOperation(
                "LoRA adapters are not supported on a pipeline-parallel model.")
        }
        guard let lora = model as? LoRAModel else {
            throw ModelAdapterError.incompatibleModelType
        }

        let layers = lora.loraLayers.suffix(configuration.layerLimit)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        let adapters = try adapterReplacements(
            in: layers, keys: keys, configuration: configuration)
        let loadable = adapterParameters(
            parameters, excluding: lora.loraLayers.dropLast(configuration.layerLimit),
            of: model)
        let replaced = originals(of: adapters)
        apply(adapters, to: model)

        do {
            // `update` pairs array entries with zip, so weights for layers past the end of the
            // model would be dropped without an error.
            let held = Set(model.parameters().flattened().map(\.0))
            let unplaced = loadable.flattened().map(\.0).filter { !held.contains($0) }
            guard unplaced.isEmpty else {
                throw UpdateError.unhandledKeys(
                    path: [], modules: [String(describing: type(of: model))],
                    keys: unplaced.sorted())
            }
            try model.update(
                parameters: loadable,
                verify: [.noUnusedKeys, .shapeMismatch]
            )
        } catch {
            apply(replaced, to: model)
            throw error
        }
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
        let layers = lora.loraLayers.suffix(configuration.layerLimit)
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

        let layers = lora.loraLayers.suffix(configuration.layerLimit)
        let keys = configuration.loraParameters.keys ?? lora.loraDefaultKeys
        apply(
            replacements(in: layers, keys: keys) { (_, lora: LoRALayer) in lora.reverted() },
            to: model)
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

/// The children that `replacements` replace, to put back when loading fails.
private func originals(of replacements: LayerReplacements) -> LayerReplacements {
    replacements.map { layer, children in
        let current = Dictionary(layer.namedModules(), uniquingKeysWith: { first, _ in first })
        return (layer, children.compactMap { key, _ in current[key].map { (key, $0) } })
    }
}

/// `parameters` without the weights under `layers`, which get no adapters.
private func adapterParameters(
    _ parameters: ModuleParameters, excluding layers: some Collection<Module>, of model: Module
) -> ModuleParameters {
    guard !layers.isEmpty else { return parameters }
    let excluded = Set(layers.map(ObjectIdentifier.init))
    let prefixes = model.namedModules().compactMap { path, module in
        excluded.contains(ObjectIdentifier(module)) ? path + "." : nil
    }
    return .unflattened(
        parameters.flattened().filter { key, _ in !prefixes.contains { key.hasPrefix($0) } })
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
