// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXNN

extension VLMModelFactory {

    /// Download, quantize, and save a safetensors-backed vision language model.
    ///
    /// Without a `ModelConversionOptions.quantizationPredicate`, only the language model is
    /// quantized. The vision and audio towers hold few of the weights, and some of them read
    /// their embedding tables directly, which quantized tables break.
    public func convert(
        from downloader: any Downloader,
        configuration: ModelConfiguration,
        to outputDirectory: URL,
        options: ModelConversionOptions = .init(),
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (ModelConversionProgress) -> Void = { _ in }
    ) async throws -> ModelConversionResult {
        let resolved = try await resolveForModelConversion(
            configuration: configuration,
            from: downloader,
            useLatest: useLatest,
            progressHandler: { progress in
                progressHandler(
                    .init(
                        stage: .downloading,
                        fractionCompleted: progress.fractionCompleted,
                        message: progress.localizedDescription))
            })

        return try await convert(
            configuration: resolved,
            to: outputDirectory,
            options: options,
            progressHandler: progressHandler)
    }

    /// Quantize and save a local safetensors-backed vision language model.
    public func convert(
        from directory: URL,
        tokenizerDirectory: URL? = nil,
        to outputDirectory: URL,
        options: ModelConversionOptions = .init(),
        progressHandler: @Sendable @escaping (ModelConversionProgress) -> Void = { _ in }
    ) async throws -> ModelConversionResult {
        try await convert(
            configuration: .init(
                modelDirectory: directory,
                tokenizerDirectory: tokenizerDirectory ?? directory,
                name: directory.deletingLastPathComponent().lastPathComponent + "/"
                    + directory.lastPathComponent,
                defaultPrompt: "",
                extraEOSTokens: [],
                eosTokenIds: [],
                toolCallFormat: nil),
            to: outputDirectory,
            options: options,
            progressHandler: progressHandler)
    }

    /// Quantize and save a resolved local safetensors-backed vision language model.
    public func convert(
        configuration: ResolvedModelConfiguration,
        to outputDirectory: URL,
        options: ModelConversionOptions = .init(),
        progressHandler: @Sendable @escaping (ModelConversionProgress) -> Void = { _ in }
    ) async throws -> ModelConversionResult {
        try await convertModel(
            configuration: configuration, to: outputDirectory, options: options,
            progressHandler: progressHandler, defaultPredicate: Self.languageModelPredicate
        ) { configuration, modelType in
            try await typeRegistry.createModel(configuration: configuration, modelType: modelType)
        }
    }

    /// Quantizes only the language model of `model`, or every layer when it has none.
    static func languageModelPredicate(
        for model: BaseLanguageModel
    ) -> ModelConversionQuantizationPredicate? {
        guard model.namedModules().contains(where: { $0.0 == "language_model" }) else {
            return nil
        }
        return { path, _ in
            path == "language_model" || path.hasPrefix("language_model.") ? .quantize() : .skip
        }
    }
}
