// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXVLM

/// A decision model and the tokenizer it reads with.
///
/// ``DecisionModelFactory`` loads it and wraps it in a ``DecisionContainer``.
public struct DecisionModelContext {
    /// Identifier of the loaded model.
    public var modelID: String

    /// The model, in evaluation mode.
    public var model: any DecisionModel

    /// The tokenizer the model reads with.
    public var tokenizer: any Tokenizer

    /// Create a context. `model` is put in evaluation mode.
    public init(modelID: String, model: any DecisionModel, tokenizer: any Tokenizer) {
        model.train(false)
        self.modelID = modelID
        self.model = model
        self.tokenizer = tokenizer
    }

    /// Load a model that has no generative counterpart: build it from `config.json` with
    /// `create`, then load its weights and tokenizer.
    public static func load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader,
        create: (Data) throws -> any DecisionModel
    ) async throws -> DecisionModelContext {
        let modelDirectory = configuration.modelDirectory
        let configurationURL = modelDirectory.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configurationURL)
        } catch {
            throw ModelFactoryError.configurationFileError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        let baseConfig: BaseConfiguration
        let model: any DecisionModel
        do {
            baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
            model = try create(configData)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        async let tokenizerTask = tokenizerLoader.load(from: configuration.tokenizerDirectory)
        try await loadWeights(
            modelDirectory: modelDirectory, model: model,
            perLayerQuantization: baseConfig.perLayerQuantization,
            weightFileSelection: configuration.weightFileSelection,
            excludedComponents: configuration.excludedComponents,
            embeddingStorage: configuration.embeddingStorage)
        let tokenizer = try await tokenizerTask
        try model.validate(tokenizer: tokenizer)
        return DecisionModelContext(
            modelID: configuration.name, model: model, tokenizer: tokenizer)
    }
}

/// Loads a decision model from resolved checkpoint and tokenizer directories.
public typealias DecisionModelLoader =
    @Sendable (ResolvedModelConfiguration, any TokenizerLoader) async throws ->
    DecisionModelContext

/// Registry of checkpoint `model_type` values to decision model loaders.
///
/// ``DecisionModelFactory/supports(_:)`` runs a creator to check a checkpoint, so a creator
/// should only read the configuration and return its loader.
public enum DecisionTypeRegistry {

    public static let shared = ModelTypeRegistry<DecisionModelLoader>(creators: [
        "lfm2_vl": d1,
        "lfm2-vl": d1,
        "d1_omni": { _ in
            {
                try await DecisionModelContext.load(configuration: $0, tokenizerLoader: $1) {
                    try D1Omni(configurationData: $0)
                }
            }
        },
    ])

    /// d1-3B shares its `model_type` with LFM2-VL. As in mlx-vlm's `get_model_and_args`, an
    /// `auto_map.AutoModel` that ends in `D1Model` selects it.
    private static func d1(configuration: Data) throws -> DecisionModelLoader {
        let descriptor = try JSONDecoder.json5().decode(
            DecisionDescriptor.self, from: configuration)
        guard descriptor.autoModel?.hasSuffix("D1Model") == true else {
            throw ModelFactoryError.unsupportedModelType(descriptor.modelType)
        }
        return { configuration, tokenizerLoader in
            let (model, tokenizer) = try await loadD1(
                resolved: configuration, tokenizerLoader: tokenizerLoader)
            return DecisionModelContext(
                modelID: configuration.name, model: model, tokenizer: tokenizer)
        }
    }

    /// d1-3B: the LFM2-VL model and processor settings that `VLMModelFactory` loads.
    static func loadD1(
        resolved: ResolvedModelConfiguration, tokenizerLoader: any TokenizerLoader
    ) async throws -> (D1, any Tokenizer) {
        var resolved = resolved
        // Keeps the processor unwrapped.
        resolved.messageGenerator = nil
        let context = try await VLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        guard let base = context.model as? LFM2VL,
            let processor = context.processor as? LFM2VLProcessor
        else {
            throw DecisionError.unsupportedModel(
                "\(resolved.name) did not load as an LFM2-VL model.")
        }
        return (D1(base, imageSettings: processor.imageSettings), context.tokenizer)
    }
}

/// Registry of known decision checkpoints.
public class DecisionRegistry: AbstractModelRegistry, @unchecked Sendable {

    public static let shared = DecisionRegistry(modelConfigurations: [d1_3B, d1_omni_600M])

    /// LiquidAI d1-3B in bfloat16: text, JSON and images.
    public static let d1_3B = ModelConfiguration(id: "LiquidAI/d1-3B")

    /// LiquidAI d1-omni-600M in float32: text, JSON, and images or audio.
    public static let d1_omni_600M = ModelConfiguration(id: "LiquidAI/d1-omni-600M")
}

/// Loads supported decision checkpoints behind one architecture-neutral container.
///
/// The factory reads the checkpoint's `config.json` and picks the loader registered for its
/// `model_type`. A ModernBERT checkpoint with a supported `decision_config.json` loads as
/// GLiDE before the registry is asked. Callers do not provide prompts, answer tokens, or
/// other model details. Use the shared instance or supply registries for application-defined
/// models.
public final class DecisionModelFactory: GenericModelFactory {

    public typealias ContextType = DecisionModelContext
    public typealias ContainerType = DecisionContainer

    /// Shared factory with the standard registries.
    public static let shared = DecisionModelFactory()

    /// Loaders by `model_type`, such as `d1_omni`.
    public let typeRegistry: ModelTypeRegistry<DecisionModelLoader>

    /// Known checkpoints by model identifier, such as `LiquidAI/d1-3B`.
    public let modelRegistry: AbstractModelRegistry

    /// Create a factory.
    public init(
        typeRegistry: ModelTypeRegistry<DecisionModelLoader> = DecisionTypeRegistry.shared,
        modelRegistry: AbstractModelRegistry = DecisionRegistry.shared
    ) {
        self.typeRegistry = typeRegistry
        self.modelRegistry = modelRegistry
    }

    /// Download and load a decision model by its model identifier.
    ///
    /// - Parameters:
    ///   - downloader: Provider used to download model and tokenizer files.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    ///   - id: Model identifier, such as `LiquidAI/d1-3B`.
    ///   - revision: Model revision to download.
    ///   - useLatest: Whether to check for a newer cached revision.
    ///   - progressHandler: Callback that receives model download progress.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        id: String,
        revision: String = "main",
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
    ) async throws -> DecisionContainer {
        try await loadContainer(
            from: downloader,
            using: tokenizerLoader,
            configuration: ModelConfiguration(id: id, revision: revision),
            useLatest: useLatest,
            progress: .download(progressHandler))
    }

    /// Whether `directory` holds a decision checkpoint this factory loads.
    ///
    /// Reads `config.json` and, for ModernBERT, `decision_config.json`, and finds the loader
    /// as `loadContainer(from:using:)` does. A `true` result does not promise that loading
    /// succeeds: weights and the tokenizer are read later.
    ///
    /// - Parameter directory: Directory containing the model configuration.
    /// - Returns: `false` when no loader accepts the configuration.
    /// - Throws: `ModelFactoryError` when `config.json` is missing or malformed, or when a
    ///   ModernBERT `decision_config.json` is present but malformed.
    public func supports(_ directory: URL) async throws -> Bool {
        do {
            _ = try await loader(for: ResolvedModelConfiguration(directory: directory))
            return true
        } catch DecisionError.unsupportedModel {
            return false
        }
    }

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> DecisionModelContext {
        try await loader(for: configuration)(configuration, tokenizerLoader)
    }

    /// GLiDE for a ModernBERT checkpoint with a supported `decision_config.json`, otherwise
    /// the loader ``typeRegistry`` holds for the checkpoint's `config.json`.
    private func loader(for configuration: ResolvedModelConfiguration) async throws
        -> DecisionModelLoader
    {
        let url = configuration.modelDirectory.appending(component: "config.json")
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw ModelFactoryError.configurationFileError(
                url.lastPathComponent, configuration.name, error)
        }

        do {
            let descriptor = try JSONDecoder.json5().decode(DecisionDescriptor.self, from: data)
            if descriptor.modelType == "modernbert",
                let glide = try glideConfiguration(configuration), glide.supported
            {
                return {
                    try await DecisionModelContext.load(configuration: $0, tokenizerLoader: $1) {
                        try GLiDE(configurationData: $0, config: glide)
                    }
                }
            }
            do {
                return try await typeRegistry.createModel(
                    configuration: data, modelType: descriptor.modelType)
            } catch ModelFactoryError.unsupportedModelType {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                url.lastPathComponent, configuration.name, error)
        }
    }

    /// Optional: a ModernBERT checkpoint without `decision_config.json` is not a GLiDE model.
    private func glideConfiguration(_ configuration: ResolvedModelConfiguration) throws
        -> GLiDEConfiguration?
    {
        let sidecar = configuration.modelDirectory.appending(component: "decision_config.json")
        guard let data = try? Data(contentsOf: sidecar) else { return nil }
        do {
            return try JSONDecoder().decode(GLiDEConfiguration.self, from: data)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                sidecar.lastPathComponent, configuration.name, error)
        }
    }

    public func _wrap(_ context: DecisionModelContext) -> DecisionContainer {
        DecisionModelContainer(model: context.model, tokenizer: context.tokenizer)
            .decisionContainer(modelID: context.modelID)
    }
}

/// The `config.json` fields that select a decision model loader.
struct DecisionDescriptor: Decodable, Sendable {
    var modelType: String
    var autoModel: String?

    var unsupportedMessage: String {
        let autoModel = autoModel.map { " with AutoModel '\($0)'" } ?? ""
        return "Unsupported decision model type '\(modelType)'\(autoModel)."
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case autoMap = "auto_map"
    }

    private enum AutoMapKeys: String, CodingKey {
        case autoModel = "AutoModel"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decode(String.self, forKey: .modelType)
        // auto_map entries can be lists; only a string AutoModel names a class.
        let autoMap = try? container.nestedContainer(keyedBy: AutoMapKeys.self, forKey: .autoMap)
        autoModel = try? autoMap?.decodeIfPresent(String.self, forKey: .autoModel)
    }
}
