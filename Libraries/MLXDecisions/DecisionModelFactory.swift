// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXVLM

/// Loads supported decision checkpoints behind one architecture-neutral container.
///
/// The factory reads the checkpoint's configuration and picks the matching
/// implementation. Callers do not provide prompts, answer tokens, or other model details.
public final class DecisionModelFactory: Sendable {
    /// Shared factory with the standard MLX model registries.
    public static let shared = DecisionModelFactory()

    /// Create a factory.
    public init() {}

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
            progressHandler: progressHandler)
    }

    /// Download and load a decision model.
    ///
    /// - Parameters:
    ///   - downloader: Provider used to download model and tokenizer files.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    ///   - configuration: Model and tokenizer source configuration.
    ///   - useLatest: Whether to check for a newer cached revision.
    ///   - progressHandler: Callback that receives model download progress.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
    ) async throws -> DecisionContainer {
        // H2O-Lightning's calibration head ships its weights as `.npz`.
        let resolved = try await resolve(
            configuration: configuration,
            from: downloader,
            matching: modelDownloadPatterns + ["*.npz"],
            useLatest: useLatest,
            progressHandler: progressHandler)
        return try await loadContainer(
            resolved: resolved, modelID: configuration.name, using: tokenizerLoader)
    }

    /// Load a decision model from a local model directory.
    ///
    /// - Parameters:
    ///   - directory: Directory containing the model configuration, tokenizer, and weights.
    ///   - tokenizerLoader: Loader used to construct the model tokenizer.
    /// - Returns: An architecture-neutral decision container.
    public func loadContainer(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader
    ) async throws -> DecisionContainer {
        let resolved = ResolvedModelConfiguration(directory: directory)
        return try await loadContainer(
            resolved: resolved, modelID: resolved.name, using: tokenizerLoader)
    }

    /// Whether `directory` holds a decision checkpoint this factory loads.
    ///
    /// Checks `config.json` and any decision metadata in `decision_config.json`
    /// or `serve_config.json`. Loading also requires compatible weights and a tokenizer.
    ///
    /// - Parameter directory: Directory containing the model configuration.
    /// - Returns: `false` when the configuration names no supported decision model.
    /// - Throws: `ModelFactoryError` when `config.json` is missing or malformed, or when a
    ///   decision sidecar (`decision_config.json` or `serve_config.json`) is malformed.
    public func supports(_ directory: URL) throws -> Bool {
        try loadDescriptor(ResolvedModelConfiguration(directory: directory)).architecture != nil
    }

    private func loadContainer(
        resolved: ResolvedModelConfiguration,
        modelID: String,
        using tokenizerLoader: any TokenizerLoader
    ) async throws -> DecisionContainer {
        let descriptor = try loadDescriptor(resolved)
        switch descriptor.architecture {
        case .glide:
            guard let config = descriptor.glide else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try GLiDE(configurationData: $0, config: config) }
        case .d1:
            let (model, tokenizer) = try await loadD1(
                resolved: resolved, modelID: modelID, tokenizerLoader: tokenizerLoader)
            return DecisionModelContainer(model: model, tokenizer: tokenizer)
                .decisionContainer(modelID: modelID)
        case .oneJev:
            var resolved = resolved
            resolved.messageGenerator = nil
            let factory = VLMModelFactory(
                typeRegistry: .init(creators: [
                    "qwen3_5": { data in
                        let config = try JSONDecoder.json5().decode(
                            Qwen35Configuration.self, from: data)
                        return Qwen35(forDecisions: config)
                    }
                ]),
                processorRegistry: VLMProcessorTypeRegistry.shared,
                modelRegistry: VLMRegistry.shared)
            // The slot readout only touches a few rows of the 509 MB token table.
            if resolved.embeddingStorage == .automatic { resolved.embeddingStorage = .backed }
            let context = try await factory._load(
                configuration: resolved, tokenizerLoader: tokenizerLoader)
            guard let base = context.model as? Qwen35,
                let processor = context.processor as? Qwen3VLProcessor,
                base.config.textConfiguration.tieWordEmbeddings
            else {
                throw DecisionError.unsupportedModel(
                    "OneJev requires Qwen3.5 with tied embeddings.")
            }
            let model = try OneJev(base, processor: processor, tokenizer: context.tokenizer)
            return DecisionModelContainer(model: model, tokenizer: context.tokenizer)
                .decisionContainer(modelID: modelID)
        case .d1Omni:
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try D1Omni(configurationData: $0) }
        case .h2oLightning:
            guard let contract = descriptor.h2oLightning else {
                throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
            }
            let (model, tokenizer) = try await loadH2OLightning(
                resolved: resolved, contract: contract, tokenizerLoader: tokenizerLoader)
            return DecisionModelContainer(model: model, tokenizer: tokenizer)
                .decisionContainer(modelID: modelID)
        case nil:
            throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
        }
    }

    /// d1-3B: the LFM2-VL model and processor settings that `VLMModelFactory` loads.
    func loadD1(
        resolved: ResolvedModelConfiguration, modelID: String, tokenizerLoader: any TokenizerLoader
    ) async throws -> (D1, any Tokenizer) {
        var resolved = resolved
        // Keeps the processor unwrapped.
        resolved.messageGenerator = nil
        let context = try await VLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        guard let base = context.model as? LFM2VL,
            let processor = context.processor as? LFM2VLProcessor
        else {
            throw DecisionError.unsupportedModel("\(modelID) did not load as an LFM2-VL model.")
        }
        return (D1(base, imageSettings: processor.imageSettings), context.tokenizer)
    }

    /// Load the Qwen3.5 prompt reader and optional calibration head.
    func loadH2OLightning(
        resolved: ResolvedModelConfiguration, contract: H2OLightningContract,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> (H2OLightning, any Tokenizer) {
        let directory = resolved.modelDirectory
        let imageProcessing = try resolved.configurationFile("preprocessor_config.json") {
            try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: $0)
        }
        let calibration = try contract.calibrationHead.flatMap { name in
            try resolved.optionalConfigurationFile(name) {
                try H2OLightningCalibration(manifest: $0, directory: directory)
            }
        }

        let probes = try resolved.optionalConfigurationFile("tokenizer_contract.json") {
            try JSONDecoder().decode(H2OLightningPrompt.TokenizerContract.self, from: $0)
        }

        // A decision looks up only the prompt and label rows of the tied table.
        var resolved = resolved
        if resolved.embeddingStorage == .automatic { resolved.embeddingStorage = .backed }
        let (base, tokenizer) = try await loadModel(resolved: resolved, using: tokenizerLoader) {
            let config = try JSONDecoder.json5().decode(Qwen35Configuration.self, from: $0)
            guard config.modelType == "qwen3_5" else {
                throw DecisionError.unsupportedModel("\(resolved.name) is not a Qwen3.5 model.")
            }
            let text = config.textConfiguration
            if let calibration {
                guard calibration.dimensions == text.hiddenSize,
                    calibration.layers.allSatisfy({ (0 ..< text.hiddenLayers).contains($0) })
                else {
                    throw DecisionError.unsupportedModel(
                        "The calibration head does not match the Qwen3.5 layers.")
                }
            }
            guard
                contract.labels.allSatisfy({ label in
                    label.ids.allSatisfy { (0 ..< text.vocabularySize).contains($0) }
                })
            else {
                throw DecisionError.unsupportedModel("serve_config.json has invalid label IDs.")
            }
            return Qwen35(forDecisions: config)
        }
        try probes?.check(tokenizer)
        let model = H2OLightning(
            base, contract: contract, calibration: calibration, imageProcessing: imageProcessing)
        return (model, tokenizer)
    }

    /// Load a decision model that has no generative counterpart: build it from `config.json`
    /// with `create`, load its weights and tokenizer, and wrap it.
    func loadDecisionModel<Model: DecisionModel>(
        resolved: ResolvedModelConfiguration,
        modelID: String,
        using tokenizerLoader: any TokenizerLoader,
        create: (Data) throws -> Model
    ) async throws -> DecisionContainer {
        let (model, tokenizer) = try await loadModel(
            resolved: resolved, using: tokenizerLoader, create: create)
        return DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: modelID)
    }

    private func loadModel<Model: BaseLanguageModel>(
        resolved: ResolvedModelConfiguration, using tokenizerLoader: any TokenizerLoader,
        create: (Data) throws -> Model
    ) async throws -> (Model, any Tokenizer) {
        let modelDirectory = resolved.modelDirectory
        let (baseConfig, model) = try resolved.configurationFile("config.json") { data in
            let config = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
            return (config, try create(data))
        }

        async let tokenizerTask = tokenizerLoader.load(from: resolved.tokenizerDirectory)
        try await loadWeights(
            modelDirectory: modelDirectory, model: model,
            perLayerQuantization: baseConfig.perLayerQuantization,
            weightFileSelection: resolved.weightFileSelection,
            excludedComponents: resolved.excludedComponents,
            embeddingStorage: resolved.embeddingStorage)
        let tokenizer = try await tokenizerTask
        try model.validate(tokenizer: tokenizer)
        return (model, tokenizer)
    }

    private func loadDescriptor(_ resolved: ResolvedModelConfiguration) throws
        -> DecisionDescriptor
    {
        var descriptor = try resolved.configurationFile("config.json") {
            try JSONDecoder.json5().decode(DecisionDescriptor.self, from: $0)
        }
        if descriptor.modelType == "qwen3_5" {
            struct DecisionConfig: Decodable {
                let format_id: String?
            }
            descriptor.formatID = try resolved.optionalConfigurationFile("decision_config.json") {
                try JSONDecoder().decode(DecisionConfig.self, from: $0).format_id
            }
            if descriptor.architecture == nil {
                descriptor.h2oLightning = try resolved.optionalConfigurationFile(
                    "serve_config.json"
                ) {
                    try H2OLightningContract(serveConfiguration: $0)
                }
            }
        }
        if descriptor.modelType == "modernbert" {
            descriptor.glide = try resolved.optionalConfigurationFile("decision_config.json") {
                try JSONDecoder().decode(GLiDEConfiguration.self, from: $0)
            }
        }
        return descriptor
    }
}

extension ResolvedModelConfiguration {
    fileprivate func configurationFile<T>(_ file: String, decode: (Data) throws -> T) throws -> T {
        let data: Data
        do {
            data = try Data(contentsOf: modelDirectory.appending(component: file))
        } catch {
            throw ModelFactoryError.configurationFileError(file, name, error)
        }
        do {
            return try decode(data)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(file, name, error)
        }
    }

    /// A missing sidecar is normal for a checkpoint of the underlying architecture.
    fileprivate func optionalConfigurationFile<T>(_ file: String, decode: (Data) throws -> T?)
        throws -> T?
    {
        do {
            return try configurationFile(file, decode: decode)
        } catch ModelFactoryError.configurationFileError {
            return nil
        }
    }
}

enum DecisionArchitecture: Sendable, Equatable {
    /// LiquidAI d1: LFM2-VL weights with an answer-slot readout.
    case d1
    /// LiquidAI d1-omni: a bidirectional trunk with a decision head.
    case d1Omni
    case glide
    /// OneJev reads answer labels from the tied Qwen3.5 embedding table.
    case oneJev
    /// H2O-Lightning: Qwen3.5 weights read through H2O's serving contract.
    case h2oLightning
}

/// The configuration fields that select a decision architecture.
struct DecisionDescriptor: Decodable, Sendable {
    var modelType: String
    var autoModel: String?
    var glide: GLiDEConfiguration?
    var formatID: String?
    var h2oLightning: H2OLightningContract?

    /// The decision architecture to load.
    var architecture: DecisionArchitecture? {
        switch modelType {
        case "lfm2_vl", "lfm2-vl":
            autoModel?.hasSuffix("D1Model") == true ? .d1 : nil
        case "modernbert":
            glide?.supported == true ? .glide : nil
        case "qwen3_5" where formatID == "onejev-slot-v2":
            .oneJev
        case "d1_omni":
            .d1Omni
        case "qwen3_5":
            h2oLightning != nil ? .h2oLightning : nil
        default:
            nil
        }
    }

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
