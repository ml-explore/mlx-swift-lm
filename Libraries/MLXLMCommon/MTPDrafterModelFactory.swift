// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Registries of `model_type` strings (e.g. `"gemma4_assistant"`) to the
/// ``MTPDrafterArchitecture`` that reads the checkpoint.
///
/// The drafters live in MLXLLM and MLXVLM, which MLXLMCommon cannot import. Both
/// registries start with the drafters that the linked modules list through
/// ``ModelFactoryTrampoline/drafters()``.
///
/// Note: ``ModelTypeRegistry`` is an `actor`; registration is `async`.
public enum MTPDrafterTypeRegistry {
    /// The registry of a drafter architecture.
    public enum Kind: Sendable {
        /// ``MTPDrafterTypeRegistry/shared``.
        case shared
        /// ``MTPDrafterTypeRegistry/visionLanguage``.
        case visionLanguage
    }

    /// Registry for drafters that read text target state.
    public static let shared = ModelTypeRegistry(drafters: linked(.shared))

    /// Registry for drafters whose forward pass consumes multimodal position
    /// state. It is separate from ``shared`` because standalone Qwen MTP
    /// checkpoints intentionally ship an empty `vision_config`, so their
    /// target architecture cannot be inferred from drafter metadata alone.
    public static let visionLanguage = ModelTypeRegistry(drafters: linked(.visionLanguage))

    public static subscript(kind: Kind) -> ModelTypeRegistry<any MTPDrafterModel> {
        switch kind {
        case .shared: shared
        case .visionLanguage: visionLanguage
        }
    }

    /// Adds `drafter` to its registry.
    public static func register(_ drafter: any MTPDrafterArchitecture.Type) async {
        await self[drafter.registry].register(drafter)
    }

    private static func linked(_ kind: Kind) -> [any MTPDrafterArchitecture.Type] {
        ModelFactoryRegistry.trampolineClassNames
            .compactMap { NSClassFromString($0) as? any ModelFactoryTrampoline.Type }
            .flatMap { $0.drafters() }
            .filter { $0.registry == kind }
    }
}

/// Registry of model id (e.g. `"mlx-community/gemma-4-31B-it-assistant-bf16"`)
/// to ``ModelConfiguration``. Drafters don't have prompts, so the
/// configurations omit `defaultPrompt`.
public class MTPDrafterRegistry: AbstractModelRegistry, @unchecked Sendable {
    public static let shared = MTPDrafterRegistry(modelConfigurations: all())

    public static let gemma4_26B_assistant_bf16 = ModelConfiguration(
        id: "mlx-community/gemma-4-26B-A4B-it-assistant-bf16"
    )
    public static let gemma4_31B_assistant_bf16 = ModelConfiguration(
        id: "mlx-community/gemma-4-31B-it-assistant-bf16"
    )
    public static let qwen3_8_27b_mtp_4bit = ModelConfiguration(
        id: "mlx-community/Qwen3.8-27B-MTP-4bit"
    )
    public static let lfm2_1_2B_instruct_dspark = ModelConfiguration(
        id: "LiquidAI/LFM2.5-1.2B-Instruct-DSpark"
    )
    public static let lfm2_2_6B_dspark = ModelConfiguration(
        id: "LiquidAI/LFM2.5-2.6B-DSpark"
    )
    public static let lfm2_8B_A1B_dspark = ModelConfiguration(
        id: "LiquidAI/LFM2.5-8B-A1B-DSpark"
    )
    public static let nanbeige4_3_3B_dflash2 = ModelConfiguration(
        id: "Nanbeige/Nanbeige4.3-3B-Dflash2"
    )

    private static func all() -> [ModelConfiguration] {
        [
            gemma4_26B_assistant_bf16,
            gemma4_31B_assistant_bf16,
            qwen3_8_27b_mtp_4bit,
            lfm2_1_2B_instruct_dspark,
            lfm2_2_6B_dspark,
            lfm2_8B_A1B_dspark,
            nanbeige4_3_3B_dflash2,
        ]
    }
}

/// Loader for ``MTPDrafterModel`` checkpoints. Mirrors `LLMModelFactory`
/// in shape, but produces an ``MTPDrafterContext`` (no tokenizer, no user
/// input processor, no message generator — drafters borrow their target's
/// tokenizer).
public final class MTPDrafterModelFactory: GenericModelFactory {
    public typealias ContextType = MTPDrafterContext
    public typealias ContainerType = MTPDrafterContainer

    public static let shared = MTPDrafterModelFactory(
        typeRegistry: MTPDrafterTypeRegistry.shared,
        modelRegistry: MTPDrafterRegistry.shared
    )

    /// Loader for multimodal drafters. Use this factory when the verifier was
    /// loaded by `VLMModelFactory` and can emit multimodal RoPE deltas.
    public static let visionLanguage = MTPDrafterModelFactory(
        typeRegistry: MTPDrafterTypeRegistry.visionLanguage,
        modelRegistry: MTPDrafterRegistry.shared
    )

    public let typeRegistry: ModelTypeRegistry<any MTPDrafterModel>
    public let modelRegistry: AbstractModelRegistry

    public init(
        typeRegistry: ModelTypeRegistry<any MTPDrafterModel>,
        modelRegistry: AbstractModelRegistry
    ) {
        self.typeRegistry = typeRegistry
        self.modelRegistry = modelRegistry
    }

    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> MTPDrafterContext {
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
        do {
            baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        let model: any MTPDrafterModel
        do {
            model = try await typeRegistry.createModel(
                configuration: configData, modelType: baseConfig.modelType)
        } catch let error as DecodingError {
            throw ModelFactoryError.configurationDecodingError(
                configurationURL.lastPathComponent, configuration.name, error)
        }

        try await loadWeights(
            modelDirectory: modelDirectory, model: model,
            perLayerQuantization: baseConfig.perLayerQuantization,
            weightFileSelection: configuration.weightFileSelection,
            excludedComponents: configuration.excludedComponents,
            embeddingStorage: configuration.embeddingStorage
        )

        let modelConfig = ModelConfiguration(
            directory: modelDirectory,
            tokenizerSource: nil,
            defaultPrompt: "",
            embeddingStorage: configuration.embeddingStorage
        )
        return MTPDrafterContext(configuration: modelConfig, model: model)
    }

    public func _wrap(_ context: MTPDrafterContext) -> MTPDrafterContainer {
        .init(context: context)
    }
}
