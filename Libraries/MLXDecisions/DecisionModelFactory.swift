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
        let resolved = try await resolve(
            configuration: configuration,
            from: downloader,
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
    /// Reads `config.json` and, for ModernBERT or Qwen3.5, `decision_config.json` to
    /// select a model. Loading also requires compatible weights and a tokenizer.
    ///
    /// - Parameter directory: Directory containing the model configuration.
    /// - Returns: `false` when the configuration names no supported decision model.
    /// - Throws: `ModelFactoryError` when `config.json` is missing or malformed, or when a
    ///   ModernBERT `decision_config.json` is present but malformed.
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
        case .d1LFM3:
            let (model, tokenizer) = try await loadD1LFM3(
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
        case .gliner:
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try GLiNER(configurationData: $0) }
        case .d1Omni:
            return try await loadDecisionModel(
                resolved: resolved, modelID: modelID, using: tokenizerLoader
            ) { try D1Omni(configurationData: $0) }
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

    /// `VLMModelFactory.shared` refuses a d1-2B checkpoint as a chat model, so this one builds it.
    private static let lfm3Factory = VLMModelFactory(
        typeRegistry: ModelTypeRegistry(creators: ["lfm3_vl": createLFM3VL]),
        processorRegistry: VLMProcessorTypeRegistry.shared, modelRegistry: VLMRegistry.shared)

    /// d1-2B: an LFM3-VL model with the checkpoint's d1 settings.
    func loadD1LFM3(
        resolved: ResolvedModelConfiguration, modelID: String, tokenizerLoader: any TokenizerLoader
    ) async throws -> (D1LFM3, any Tokenizer) {
        // Read first, so a refused checkpoint loads no weights.
        let configuration = try decode(
            D1LFM3Configuration.self, file: "config.json", in: resolved.modelDirectory,
            name: resolved.name)
        let calibration = try decode(
            D1LFM3Calibration.self, file: "calibration.json", in: resolved.modelDirectory,
            name: resolved.name)
        // The `Tokenizer` protocol cannot list special tokens.
        let specialTokens = try decode(
            D1LFM3SpecialTokens.self, file: "tokenizer.json", in: resolved.tokenizerDirectory,
            name: resolved.name)
        let context = try await Self.lfm3Factory._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        guard let base = context.model as? LFM3VL else {
            throw DecisionError.unsupportedModel("\(modelID) did not load as an LFM3-VL model.")
        }
        let model = D1LFM3(
            base, configuration: configuration, temperature: calibration.temperature,
            specialTokens: specialTokens.names)
        return (model, context.tokenizer)
    }

    /// Load a decision model that has no generative counterpart: build it from `config.json`
    /// with `create`, load its weights and tokenizer, and wrap it.
    func loadDecisionModel(
        resolved: ResolvedModelConfiguration,
        modelID: String,
        using tokenizerLoader: any TokenizerLoader,
        create: (Data) throws -> any DecisionModel
    ) async throws -> DecisionContainer {
        let modelDirectory = resolved.modelDirectory
        let configurationURL = modelDirectory.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configurationURL)
        } catch {
            throw ModelFactoryError.configurationFileError(
                configurationURL.lastPathComponent, resolved.name, error)
        }

        let baseConfig: BaseConfiguration
        let model: any DecisionModel
        do {
            baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
            model = try create(configData)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, resolved.name, error)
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
        return DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: modelID)
    }

    private func loadDescriptor(_ resolved: ResolvedModelConfiguration) throws
        -> DecisionDescriptor
    {
        var descriptor = try decode(
            DecisionDescriptor.self, file: "config.json", in: resolved.modelDirectory,
            name: resolved.name)
        if descriptor.modelType == "qwen3_5" {
            struct DecisionConfig: Decodable {
                let format_id: String
            }
            let marker = resolved.modelDirectory.appending(component: "decision_config.json")
            descriptor.formatID = try? JSONDecoder().decode(
                DecisionConfig.self, from: Data(contentsOf: marker)
            ).format_id
        }
        if descriptor.modelType == "modernbert" {
            let sidecar = resolved.modelDirectory.appending(component: "decision_config.json")
            // Optional: a ModernBERT checkpoint without it is not a GLiDE decision model.
            if let data = try? Data(contentsOf: sidecar) {
                do {
                    descriptor.glide = try JSONDecoder().decode(
                        GLiDEConfiguration.self, from: data)
                } catch let error as DecodingError {
                    throw ModelFactoryError.configurationDecodingError(
                        sidecar.lastPathComponent, resolved.name, error)
                }
            }
        }
        return descriptor
    }

    /// Decode a JSON file of the checkpoint. A file that cannot be read or parsed throws
    /// `ModelFactoryError`; errors the type throws itself pass through.
    private func decode<T: Decodable>(
        _ type: T.Type, file: String, in directory: URL, name: String
    ) throws -> T {
        let data: Data
        do {
            data = try Data(contentsOf: directory.appending(component: file))
        } catch {
            throw ModelFactoryError.configurationFileError(file, name, error)
        }
        do {
            return try JSONDecoder.json5().decode(type, from: data)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(file, name, error)
        }
    }
}

enum DecisionArchitecture: Sendable, Equatable {
    /// LiquidAI d1: LFM2-VL weights with an answer-slot readout.
    case d1
    /// LiquidAI d1-2B: LFM3-VL weights read with set attention at the answer slots.
    case d1LFM3
    /// LiquidAI d1-omni: a bidirectional trunk with a decision head.
    case d1Omni
    case glide
    /// OneJev reads answer labels from the tied Qwen3.5 embedding table.
    case oneJev
    case gliner
}

/// The configuration fields that select a decision architecture.
struct DecisionDescriptor: Decodable, Sendable {
    var modelType: String
    var autoModel: String?
    var architectures: [String]
    var attention: String?
    var glide: GLiDEConfiguration?
    var formatID: String?
    private var supportsGLiNER = false

    /// The decision architecture to load.
    var architecture: DecisionArchitecture? {
        switch modelType {
        case "lfm2_vl", "lfm2-vl":
            autoModel?.hasSuffix("D1Model") == true ? .d1 : nil
        case "lfm3_vl":
            // Only set attention is ported, so `supports` is false for the rest.
            namesD1Model && attention == "set" ? .d1LFM3 : nil
        case "modernbert":
            glide?.supported == true ? .glide : nil
        case "qwen3_5" where formatID == "onejev-slot-v2":
            .oneJev
        case "gliner2":
            supportsGLiNER ? .gliner : nil
        case "d1_omni":
            .d1Omni
        default:
            nil
        }
    }

    private var namesD1Model: Bool {
        autoModel?.hasSuffix("D1Model") == true || architectures.contains("D1Model")
    }

    var unsupportedMessage: String {
        if modelType == "lfm3_vl", namesD1Model {
            // A missing `d1_attention` is `causal` in the reference.
            return "Unsupported d1_attention '\(attention ?? "causal")': only 'set' is supported."
        }
        let autoModel = autoModel.map { " with AutoModel '\($0)'" } ?? ""
        return "Unsupported decision model type '\(modelType)'\(autoModel)."
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case autoMap = "auto_map"
        case architectures
        case attention = "d1_attention"
    }

    private enum AutoMapKeys: String, CodingKey {
        case autoModel = "AutoModel"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decode(String.self, forKey: .modelType)
        if modelType == "gliner2" {
            supportsGLiNER = (try? GLiNERConfiguration(from: decoder))?.supported == true
        }
        // auto_map entries can be lists; only a string AutoModel names a class.
        let autoMap = try? container.nestedContainer(keyedBy: AutoMapKeys.self, forKey: .autoMap)
        autoModel = try? autoMap?.decodeIfPresent(String.self, forKey: .autoModel)
        architectures =
            (try? container.decodeIfPresent([String].self, forKey: .architectures)) ?? []
        attention = try? container.decodeIfPresent(String.self, forKey: .attention)
    }
}
