// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

public actor ModelTypeRegistry<T> {

    private struct CreatorEntry {
        var matches: (Data) -> Bool
        var create: (Data) throws -> T
        var pipeliner: ModelPipeliner<T>? = nil
    }

    private var creators: [String: [CreatorEntry]]

    /// Creates an empty registry.
    public init() {
        self.creators = [:]
    }

    /// Creates a registry with given creators and optional pipeliners.
    public init(
        creators: [String: (Data) throws -> T],
        pipeliners: [String: ModelPipeliner<T>] = [:]
    ) {
        self.creators = Dictionary(
            uniqueKeysWithValues: creators.map { type, creator in
                (
                    type,
                    [
                        CreatorEntry(
                            matches: { _ in true }, create: creator, pipeliner: pipeliners[type])
                    ]
                )
            })
    }

    /// Creates a registry with the model types of `drafters`.
    init(drafters: [any MTPDrafterArchitecture.Type]) where T == any MTPDrafterModel {
        self.creators = drafters.reduce(into: [:]) { Self.add($1, to: &$0) }
    }

    /// Add a new model to the type registry.
    public func registerModelType(
        _ type: String, creator: @escaping (Data) throws -> T
    ) {
        creators[type] = [CreatorEntry(matches: { _ in true }, create: creator)]
    }

    /// Add a new model and its pipeliner to the type registry.
    public func registerModelType(
        _ type: String,
        creator: @escaping (Data) throws -> T,
        pipeliner: ModelPipeliner<T>
    ) {
        creators[type] = [
            CreatorEntry(matches: { _ in true }, create: creator, pipeliner: pipeliner)
        ]
    }

    /// Add a new model to the type registry with a predicate for ambiguous
    /// `model_type` strings shared by multiple package targets.
    public func registerModelType(
        _ type: String,
        matches: @escaping (Data) -> Bool,
        creator: @escaping (Data) throws -> T
    ) {
        creators[type, default: []].append(CreatorEntry(matches: matches, create: creator))
    }

    /// Adds the model types of `drafter`.
    func register(_ drafter: any MTPDrafterArchitecture.Type) where T == any MTPDrafterModel {
        Self.add(drafter, to: &creators)
    }

    private static func add(
        _ drafter: any MTPDrafterArchitecture.Type, to creators: inout [String: [CreatorEntry]]
    ) where T == any MTPDrafterModel {
        for modelType in drafter.modelTypes {
            creators[modelType, default: []].append(
                CreatorEntry(
                    matches: { drafter.reads($0) },
                    create: { try drafter.init(modelType: modelType, configuration: $0) }))
        }
    }

    /// Given a `modelType` and configuration data instantiate a new `LanguageModel`.
    public func createModel(configuration: Data, modelType: String) throws -> sending T {
        guard let entries = creators[modelType] else {
            throw ModelFactoryError.unsupportedModelType(modelType)
        }
        for entry in entries where entry.matches(configuration) {
            return try entry.create(configuration)
        }
        throw ModelFactoryError.unsupportedModelType(modelType)
    }

    /// Given a `modelType`, configuration data, and `pipeline`, instantiate this rank's
    /// stage of the model.
    public func createModel(
        configuration: Data, modelType: String, pipeline: PipelineConfiguration
    ) throws -> sending T {
        guard let entries = creators[modelType] else {
            throw ModelFactoryError.unsupportedModelType(modelType)
        }
        for entry in entries where entry.matches(configuration) {
            guard let pipeliner = entry.pipeliner else {
                throw PipelineError.unsupportedModel(modelType)
            }
            return try pipeliner.createModel(configuration: configuration, pipeline: pipeline)
        }
        throw ModelFactoryError.unsupportedModelType(modelType)
    }

    /// Whether a creator is registered for `modelType` — i.e. this registry can
    /// instantiate that architecture. Lets a caller check support without
    /// attempting a (throwing, allocating) `createModel`, e.g. to decide before
    /// a multi-GB download whether a Hub repo's `model_type` is runnable.
    public func contains(_ modelType: String) -> Bool {
        creators[modelType] != nil
    }

    /// Whether ``createModel(configuration:modelType:)`` would find a creator for
    /// `modelType` that accepts `configuration`. Unlike ``contains(_:)``, this
    /// honours the `matches` predicate of a shared `model_type`, so it answers
    /// for one checkpoint rather than for every architecture with that name.
    public func contains(_ modelType: String, configuration: Data) -> Bool {
        creators[modelType]?.contains { $0.matches(configuration) } ?? false
    }

}

extension ModelTypeRegistry where T == any LanguageModel {
    /// Estimate what generation will need with the model a `config.json` describes,
    /// before its weights are downloaded.
    ///
    /// The estimate covers the caches. The weights are the caller's to count, as in
    /// ``GenerationEstimator/Decode/bytes(tokens:weightBytes:)``.
    ///
    /// The model is built from `configuration` without weights and traced as
    /// ``LanguageModel/estimator(parameters:)`` traces a loaded model, so both give the
    /// same estimate. Nothing is evaluated, so the weights are never allocated.
    ///
    /// The caches hold keys and values in the precision of the weights, or of their
    /// scales when they are quantized. The configuration declares it as `torch_dtype`
    /// or `dtype`, at its top level or in its `text_config`. A configuration that
    /// declares none is taken as `bfloat16`. Some repositories store another precision
    /// than they declare: pass the stored one as `precision`.
    ///
    /// ```swift
    /// // A config.json from a model repository, a few kilobytes.
    /// let (configuration, _) = try await URLSession.shared.data(from: configurationURL)
    /// let estimator = try await LLMTypeRegistry.shared.estimator(configuration: configuration)
    /// let maxTokens = estimator.cache.maxTokens(fittingIn: budgetBytes)
    /// ```
    ///
    /// - Parameters:
    ///   - configuration: The contents of a `config.json`.
    ///   - precision: The precision the weights are stored in, when it differs from the
    ///     one the configuration declares.
    ///   - parameters: The parameters generation will use.
    /// - Throws: `DecodingError` when the configuration has no `model_type` or declares
    ///   a precision other than `float16`, `bfloat16`, or `float32`,
    ///   ``ModelFactoryError/invalidConfiguration(_:)`` when `precision` is not one of
    ///   them, and ``ModelFactoryError/unsupportedModelType(_:)`` when no creator
    ///   accepts the configuration.
    public nonisolated func estimator(
        configuration: Data, precision: DType? = nil, parameters: GenerateParameters? = nil
    ) async throws -> GenerationEstimator {
        let declaration = try JSONDecoder.json5().decode(
            ModelDeclaration.self, from: configuration)
        let precision = precision ?? declaration.precision
        guard [.float16, .bfloat16, .float32].contains(precision) else {
            throw ModelFactoryError.invalidConfiguration(
                "A model in \(precision) cannot be estimated.")
        }
        let model = try await createModel(
            configuration: configuration, modelType: declaration.modelType)
        // A model built without weights holds float32 placeholders.
        model.update(
            parameters: model.parameters().mapValues {
                $0.dtype.isFloatingPoint ? $0.asType(precision) : $0
            })
        return try model.estimator(parameters: parameters)
    }
}

/// What a `config.json` declares about its model: the architecture, and the precision
/// of the weights.
private struct ModelDeclaration: Decodable {
    let modelType: String
    let precision: DType

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case torchDType = "torch_dtype"
        case dtype
        case textConfig = "text_config"
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let text = try? container.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
        func declared(in container: KeyedDecodingContainer<CodingKeys>?) throws -> String? {
            try container?.decodeIfPresent(String.self, forKey: .torchDType)
                ?? container?.decodeIfPresent(String.self, forKey: .dtype)
        }
        modelType = try container.decode(String.self, forKey: .modelType)
        switch try declared(in: container) ?? declared(in: text) ?? "bfloat16" {
        case "bfloat16": precision = .bfloat16
        case "float16": precision = .float16
        case "float32": precision = .float32
        case let name:
            throw DecodingError.dataCorruptedError(
                forKey: .torchDType, in: container,
                debugDescription: "A model in \(name) cannot be estimated.")
        }
    }
}
