// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

extension LLMModelFactory {

    /// Loads this process's part of a model whose layers are split across `group`, producing
    /// a `ModelContext`.
    ///
    /// This is `sharded_load` with a pipeline group in Python mlx-lm. The model keeps only this
    /// rank's layers, see `PipelineStage`. It downloads and reads only the weight files that
    /// hold those layers, the token embedding, the final norm and the output head. It returns
    /// once every rank has loaded its part.
    ///
    /// Every rank then runs the same generation. See <doc:pipeline-parallelism>.
    ///
    /// - Parameters:
    ///   - downloader: the `Downloader` that fetches the model files
    ///   - tokenizerLoader: the `TokenizerLoader` that loads the tokenizer
    ///   - configuration: the model to load
    ///   - group: the processes that share the model
    ///   - split: the number of layers of each rank, in rank order. `nil` splits the layers
    ///     evenly.
    ///   - useLatest: when true, always checks the provider for the latest version
    ///   - progress: callbacks for the download and weight-reading phases
    /// - Throws: `PipelineError` when the model type does not support pipeline parallelism or
    ///   the split does not fit the model.
    public func load(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        pipeline group: MLXDistributed.Group,
        split: [Int]? = nil,
        useLatest: Bool = false,
        progress: LoadProgressHandlers = .init()
    ) async throws -> sending ModelContext {
        let placement = try PipelinePlacement(group: group, split: split)
        let resolved = try await resolve(
            configuration: configuration, placement: placement, from: downloader,
            useLatest: useLatest, progress: progress)
        return try await load(
            configuration: resolved, tokenizerLoader: tokenizerLoader, placement: placement,
            progress: progress)
    }

    /// Loads this process's part of a model whose layers are split across `group`, producing
    /// a `ModelContainer`.
    ///
    /// See ``load(from:using:configuration:pipeline:split:useLatest:progress:)``.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        pipeline group: MLXDistributed.Group,
        split: [Int]? = nil,
        useLatest: Bool = false,
        progress: LoadProgressHandlers = .init()
    ) async throws -> ModelContainer {
        let context = try await load(
            from: downloader, using: tokenizerLoader, configuration: configuration,
            pipeline: group, split: split, useLatest: useLatest, progress: progress)
        return _wrap(context)
    }

    /// Loads this process's part of a model whose layers are split across `group` from a
    /// local directory, producing a `ModelContext`.
    ///
    /// See ``load(from:using:configuration:pipeline:split:useLatest:progress:)``.
    public func load(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader,
        pipeline group: MLXDistributed.Group,
        split: [Int]? = nil,
        progress: LoadProgressHandlers = .init()
    ) async throws -> sending ModelContext {
        try await load(
            configuration: .init(directory: directory), tokenizerLoader: tokenizerLoader,
            placement: try PipelinePlacement(group: group, split: split), progress: progress)
    }

    /// Loads this process's part of a model whose layers are split across `group` from a
    /// local directory, producing a `ModelContainer`.
    ///
    /// See ``load(from:using:configuration:pipeline:split:useLatest:progress:)``.
    public func loadContainer(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader,
        pipeline group: MLXDistributed.Group,
        split: [Int]? = nil,
        progress: LoadProgressHandlers = .init()
    ) async throws -> ModelContainer {
        let context = try await load(
            from: directory, using: tokenizerLoader, pipeline: group, split: split,
            progress: progress)
        return _wrap(context)
    }

    func load(
        configuration: ResolvedModelConfiguration, tokenizerLoader: any TokenizerLoader,
        placement: PipelinePlacement, progress: LoadProgressHandlers = .init()
    ) async throws -> sending ModelContext {
        let context = try await PipelineLoadScope.$placement.withValue(placement) {
            try await _load(
                configuration: configuration, tokenizerLoader: tokenizerLoader,
                progress: progress)
        }
        try placement.synchronize()
        return context
    }

    /// Downloads the configuration first, then only the weight files of this rank.
    func resolve(
        configuration: ModelConfiguration, placement: PipelinePlacement,
        from downloader: any Downloader, useLatest: Bool, progress: LoadProgressHandlers
    ) async throws -> ResolvedModelConfiguration {
        let progressHandler = progress.download ?? { _ in }
        guard case .id = configuration.id else {
            return try await MLXLMCommon.resolve(
                configuration: configuration, from: downloader, useLatest: useLatest,
                progressHandler: progressHandler)
        }

        let metadata = try await MLXLMCommon.resolve(
            configuration: configuration, from: downloader, matching: tokenizerDownloadPatterns,
            useLatest: useLatest, progressHandler: progressHandler)
        let weightFiles = try await self.weightFiles(
            in: metadata.modelDirectory, placement: placement)
        return try await MLXLMCommon.resolve(
            configuration: configuration, from: downloader,
            matching: tokenizerDownloadPatterns + (weightFiles ?? modelDownloadPatterns),
            useLatest: useLatest, progressHandler: progressHandler)
    }

    /// The weight files the part of the model in `placement` reads, or `nil` when the model
    /// directory has no weight index.
    private func weightFiles(in modelDirectory: URL, placement: PipelinePlacement) async throws
        -> [String]?
    {
        let configurationData = try Data(
            contentsOf: modelDirectory.appending(component: "config.json"))
        let baseConfiguration = try JSONDecoder.json5().decode(
            BaseConfiguration.self, from: configurationData)
        let model = try await typeRegistry.createModel(
            configuration: configurationData, modelType: baseConfiguration.modelType)
        try applyPipeline(placement, to: model, modelType: baseConfiguration.modelType)
        return try pipelineWeightFiles(
            in: modelDirectory, excludedNamespaces: model.excludedCheckpointNamespaces)
    }

    func applyPipeline(
        _ placement: PipelinePlacement, to model: any LanguageModel, modelType: String
    ) throws {
        guard let model = model as? any PipelineParallelModel else {
            throw PipelineError.unsupportedModel(modelType)
        }
        model.pipeline(try placement.stage(layerCount: model.pipelineLayerCount))
    }
}
