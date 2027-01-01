// Copyright © 2024 Apple Inc.

import Foundation
import MLXNN

/// File patterns required to resolve a tokenizer without downloading model weights.
package let tokenizerDownloadPatterns = ["*.json", "*.jinja", "tiktoken.model"]
package let modelDownloadPatterns = ["*.safetensors"] + tokenizerDownloadPatterns

public enum ModelFactoryError: LocalizedError {
    case unsupportedModelType(String)
    case unsupportedProcessorType(String)
    case configurationFileError(String, String, Error)
    case configurationDecodingError(String, String, DecodingError)
    case invalidConfiguration(String)
    case noModelFactoryAvailable

    public var errorDescription: String? {
        switch self {
        case .unsupportedModelType(let type):
            return "Unsupported model type: \(type)"
        case .unsupportedProcessorType(let type):
            return "Unsupported processor type: \(type)"
        case .configurationFileError(let file, let modelName, let error):
            return "Error reading '\(file)' for model '\(modelName)': \(error.localizedDescription)"
        case .invalidConfiguration(let message):
            return "Invalid model configuration: \(message)"
        case .noModelFactoryAvailable:
            return "No model factory available via ModelFactoryRegistry"
        case .configurationDecodingError(let file, let modelName, let decodingError):
            let errorDetail = extractDecodingErrorDetail(decodingError)
            return "Failed to parse \(file) for model '\(modelName)': \(errorDetail)"
        }
    }

    private func extractDecodingErrorDetail(_ error: DecodingError) -> String {
        switch error {
        case .keyNotFound(let key, let context):
            let path = (context.codingPath + [key]).map { $0.stringValue }.joined(separator: ".")
            return "Missing field '\(path)'"
        case .typeMismatch(_, let context):
            let path = context.codingPath.map { $0.stringValue }.joined(separator: ".")
            return "Type mismatch at '\(path)'"
        case .valueNotFound(_, let context):
            let path = context.codingPath.map { $0.stringValue }.joined(separator: ".")
            return "Missing value at '\(path)'"
        case .dataCorrupted(let context):
            if context.codingPath.isEmpty {
                return "Invalid JSON"
            } else {
                let path = context.codingPath.map { $0.stringValue }.joined(separator: ".")
                return "Invalid data at '\(path)'"
            }
        @unknown default:
            return error.localizedDescription
        }
    }
}

public protocol ModelConfigurationValidating {
    func validateModelConfiguration() throws
}

/// Context of types that work together to provide a ``LanguageModel`` for inference.
///
/// A ``ModelContext`` is created by ``GenericModelFactory/load(from:using:configuration:useLatest:progress:)``.
/// This contains the following:
///
/// - ``ModelConfiguration``: identifier for the model
/// - ``LanguageModel``: the model itself, see ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)``
/// - ``UserInputProcessor``: can convert ``UserInput`` into ``LMInput``
/// - `Tokenizer` -- the tokenizer used by ``UserInputProcessor``
///
/// See also ``GenericModelFactory/loadContainer(from:using:configuration:useLatest:progress:)`` and
/// ``ModelContainer``.
public struct ModelContext {
    public var configuration: ModelConfiguration
    public var model: any LanguageModel
    public var processor: any UserInputProcessor
    public var tokenizer: Tokenizer

    public init(
        configuration: ModelConfiguration, model: any LanguageModel,
        processor: any UserInputProcessor, tokenizer: any Tokenizer
    ) {
        // MLX modules default to training mode.  A ModelContext is the inference boundary used by
        // generation, so normalize the complete module tree to evaluation mode.  Training APIs
        // explicitly enable training for their duration and restore this state afterwards.
        model.train(false)
        self.configuration = configuration
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
    }
}

extension ModelContext {
    /// Evict cached on-demand components. Their next use loads them again.
    ///
    /// Copies of a context share the model, so eviction applies to every copy and session.
    ///
    /// - Returns: The components whose cached modules were evicted.
    @discardableResult
    public func evict(_ components: Set<ModelComponent>) -> Set<ModelComponent> {
        (model as? any ModelComponentsProviding)?.evict(components) ?? []
    }
}

/// Protocol for code that can load models.
///
/// See concrete implementations in:
///
/// - `LLMModelFactory`
/// - `VLMModelFactory`
/// - `EmbedderModelFactory`
///
/// or, if loading LLM/VLMs, use the free functions:
///
/// - ``loadModel(from:using:configuration:useLatest:progress:)``
/// - ``loadModelContainer(from:using:configuration:useLatest:progress:)``
///
/// or variants.
public protocol GenericModelFactory<ContextType, ContainerType>: Sendable {

    associatedtype ContextType
    associatedtype ContainerType: Sendable

    var modelRegistry: AbstractModelRegistry { get }

    /// load level load of a ``ResolvedModelConfiguration`` (urls) into a
    /// ``ContextType``.  This is typically `struct` that holds the values
    /// needed to run inference in the model and is _not_ `Sendable`.
    /// If the factory loads a tokenizer, call the model's
    /// `validate(tokenizer:)` before returning the context.
    func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ContextType

    /// Load `configuration` with optional pipeline parallelism.
    ///
    /// Factories that support pipeline parallelism override this method. The default
    /// delegates to ``_load(configuration:tokenizerLoader:)`` when `pipeline` is `nil`
    /// and throws ``PipelineError/unsupportedModel(_:)`` otherwise.
    func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader,
        pipeline: PipelineConfiguration?
    ) async throws -> ContextType

    /// Wrap a ``ContextType`` in a ``ContainerType``.
    ///
    /// The `ContainerType` is a `Sendable` container for managing the model contained
    /// in the `ContextType`.
    func _wrap(_ context: ContextType) -> ContainerType
}

extension GenericModelFactory {

    /// Default fallback for factories that do not implement pipeline parallelism.
    public func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader,
        pipeline: PipelineConfiguration?
    ) async throws -> ContextType {
        if pipeline != nil {
            throw PipelineError.unsupportedModel(configuration.name)
        }
        return try await _load(configuration: configuration, tokenizerLoader: tokenizerLoader)
    }

    /// Resolve a model identifier, e.g. "mlx-community/Llama-3.2-3B-Instruct-4bit", into
    /// a ``ModelConfiguration``.
    ///
    /// This will either create a new (mostly unconfigured) ``ModelConfiguration`` or
    /// return a registered instance that matches the id.
    ///
    /// - Note: If the id doesn't exists in the configuration, this will return a new instance of it.
    /// If you want to check if the configuration in model registry, you should use ``contains(id:)``.
    public func configuration(id: String) -> ModelConfiguration {
        modelRegistry.configuration(id: id)
    }

    /// Returns true if ``modelRegistry`` contains a model with the id. Otherwise, false.
    public func contains(id: String) -> Bool {
        modelRegistry.contains(id: id)
    }
}

extension GenericModelFactory {

    /// Load a model from a ``Downloader`` and ``ModelConfiguration``,
    /// producing a ``ModelContext``.
    ///
    /// This resolves the configuration (downloading remote sources via the downloader)
    /// and then loads the model from local files.
    ///
    /// `progress` reports both the download and weight-reading phases. The handlers are
    /// called from background threads.
    ///
    /// ## See Also
    /// - ``loadModel(from:using:configuration:useLatest:progress:)``
    /// - ``loadModelContainer(from:using:configuration:useLatest:progress:)``
    public func load(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progress: LoadProgressHandlers = .init()
    ) async throws -> sending ContextType {
        let resolved = try await resolve(
            configuration: configuration, from: downloader,
            useLatest: useLatest,
            progressHandler: progress.download ?? { _ in })
        return try await _load(
            configuration: resolved, tokenizerLoader: tokenizerLoader, progress: progress)
    }

    /// Load a model while reporting download progress through the legacy callback.
    @available(*, deprecated, message: "Use progress: .download { progress in ... }")
    public func load(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> sending ContextType {
        try await load(
            from: downloader, using: tokenizerLoader, configuration: configuration,
            useLatest: useLatest, progress: .download(progressHandler))
    }

    /// Load a model from a ``Downloader`` and ``ModelConfiguration``,
    /// producing a ``ModelContainer``.
    ///
    /// `progress` carries the callbacks of the load -- see
    /// ``load(from:using:configuration:useLatest:progress:)``.
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progress: LoadProgressHandlers = .init()
    ) async throws -> ContainerType {
        let resolved = try await resolve(
            configuration: configuration, from: downloader,
            useLatest: useLatest,
            progressHandler: progress.download ?? { _ in })
        let context = try await _load(
            configuration: resolved, tokenizerLoader: tokenizerLoader, progress: progress)
        return _wrap(context)
    }

    /// Load a model container while reporting download progress through the legacy callback.
    @available(*, deprecated, message: "Use progress: .download { progress in ... }")
    public func loadContainer(
        from downloader: any Downloader,
        using tokenizerLoader: any TokenizerLoader,
        configuration: ModelConfiguration,
        useLatest: Bool = false,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> ContainerType {
        try await loadContainer(
            from: downloader, using: tokenizerLoader, configuration: configuration,
            useLatest: useLatest, progress: .download(progressHandler))
    }

    /// Load a model from a local directory, producing a ``ModelContext``.
    ///
    /// No downloader is needed — the model and tokenizer are loaded from
    /// the given directory.
    ///
    /// There is nothing to download from a local directory, so of the
    /// ``LoadProgressHandlers`` only `weights` is called.
    public func load(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader,
        progress: LoadProgressHandlers = .init()
    ) async throws -> sending ContextType {
        try await _load(
            configuration: .init(directory: directory), tokenizerLoader: tokenizerLoader,
            progress: progress)
    }

    /// Load a model from a local directory, producing a ``ModelContainer``.
    ///
    /// Of the ``LoadProgressHandlers`` only `weights` is called -- see
    /// ``load(from:using:progress:)``.
    public func loadContainer(
        from directory: URL,
        using tokenizerLoader: any TokenizerLoader,
        progress: LoadProgressHandlers = .init()
    ) async throws -> ContainerType {
        let context = try await _load(
            configuration: .init(directory: directory), tokenizerLoader: tokenizerLoader,
            progress: progress)
        return _wrap(context)
    }

}

extension GenericModelFactory where ContextType == ModelContext, ContainerType == ModelContainer {

    public func _wrap(_ context: ModelContext) -> ModelContainer {
        .init(context: context)
    }

}

/// For backward compatibility: `ModelFactory` refers to an LLM/VLM model factory.
public typealias ModelFactory = GenericModelFactory<ModelContext, ModelContainer>

/// Resolve a ``ModelConfiguration`` into a ``ResolvedModelConfiguration`` by
/// downloading remote sources via a ``Downloader``.
///
/// This handles the `.id` vs `.directory` switch for the model source and
/// resolves ``TokenizerSource`` for the tokenizer.
public func resolve(
    configuration: ModelConfiguration,
    from downloader: any Downloader,
    useLatest: Bool,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> ResolvedModelConfiguration {
    try await resolve(
        configuration: configuration, from: downloader, matching: modelDownloadPatterns,
        useLatest: useLatest, progressHandler: progressHandler)
}

/// Resolves `configuration`, downloading only the model files that match `modelPatterns`.
package func resolve(
    configuration: ModelConfiguration,
    from downloader: any Downloader,
    matching modelPatterns: [String],
    useLatest: Bool,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> ResolvedModelConfiguration {
    let modelDirectory: URL
    switch configuration.id {
    case .id(let id, let revision):
        let subdirectory = try configuration.normalizedModelSubdirectory
        let patterns = modelPatterns.map { pattern in
            subdirectory.map { "\($0)/\(pattern)" } ?? pattern
        }
        let repositoryDirectory = try await downloader.download(
            id: id, revision: revision,
            matching: patterns,
            useLatest: useLatest,
            progressHandler: progressHandler)
        modelDirectory = try configuration.appendingModelSubdirectory(to: repositoryDirectory)
    case .directory(let directory):
        modelDirectory = try configuration.appendingModelSubdirectory(to: directory)
    }

    let tokenizerDirectory: URL
    switch configuration.tokenizerSource {
    case .id(let id, let revision):
        tokenizerDirectory = try await downloader.download(
            id: id, revision: revision,
            matching: tokenizerDownloadPatterns,
            useLatest: useLatest,
            progressHandler: { _ in })
    case .directory(let directory):
        tokenizerDirectory = directory
    case nil:
        tokenizerDirectory = modelDirectory
    }

    return configuration.resolved(
        modelDirectory: modelDirectory,
        tokenizerDirectory: tokenizerDirectory)
}

// MARK: - LLM Model Loading Free Functions -- implied ModelFactory

/// Load a model given a ``ModelConfiguration``, downloading via a ``Downloader``.
///
/// Returns a ``ModelContext`` holding the model and tokenizer without
/// an `actor` providing an isolation context.
///
/// - Parameters:
///   - downloader: the ``Downloader`` to use for fetching remote resources
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - configuration: a ``ModelConfiguration``
///   - useLatest: when true, always checks the provider for the latest version
///   - progress: callbacks for the download and weight-reading phases; called from
///     background threads
/// - Returns: a ``ModelContext``
public func loadModel(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    configuration: ModelConfiguration,
    useLatest: Bool = false,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContext {
    try await load {
        try await $0.load(
            from: downloader, using: tokenizerLoader, configuration: configuration,
            useLatest: useLatest, progress: progress)
    }
}

/// Load a model while reporting download progress through the legacy callback.
@available(*, deprecated, message: "Use progress: .download { progress in ... }")
public func loadModel(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    configuration: ModelConfiguration,
    useLatest: Bool = false,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> sending ModelContext {
    try await loadModel(
        from: downloader, using: tokenizerLoader, configuration: configuration,
        useLatest: useLatest, progress: .download(progressHandler))
}

/// Load a model given a ``ModelConfiguration``, downloading via a ``Downloader``.
///
/// Returns a ``ModelContainer`` holding a ``ModelContext``
/// inside an actor providing isolation control for the values.
///
/// - Parameters:
///   - downloader: the ``Downloader`` to use for fetching remote resources
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - configuration: a ``ModelConfiguration``
///   - useLatest: when true, always checks the provider for the latest version
///   - progress: callbacks for the download and weight-reading phases; called from
///     background threads
/// - Returns: a ``ModelContainer``
public func loadModelContainer(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    configuration: ModelConfiguration,
    useLatest: Bool = false,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContainer {
    try await load {
        try await $0.loadContainer(
            from: downloader, using: tokenizerLoader, configuration: configuration,
            useLatest: useLatest, progress: progress)
    }
}

/// Load a model container while reporting download progress through the legacy callback.
@available(*, deprecated, message: "Use progress: .download { progress in ... }")
public func loadModelContainer(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    configuration: ModelConfiguration,
    useLatest: Bool = false,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> sending ModelContainer {
    try await loadModelContainer(
        from: downloader, using: tokenizerLoader, configuration: configuration,
        useLatest: useLatest, progress: .download(progressHandler))
}

/// Load a model given a model identifier, downloading via a ``Downloader``.
///
/// Returns a ``ModelContext`` holding the model and tokenizer without
/// an `actor` providing an isolation context.
///
/// - Parameters:
///   - downloader: the ``Downloader`` to use for fetching remote resources
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - id: model identifier, e.g "mlx-community/Qwen3-4B-4bit"
///   - revision: revision to download (defaults to "main")
///   - useLatest: when true, always checks the provider for the latest version
///   - progress: callbacks for the download and weight-reading phases; called from
///     background threads
/// - Returns: a ``ModelContext``
public func loadModel(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    id: String,
    revision: String = "main",
    useLatest: Bool = false,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContext {
    try await load {
        try await $0.load(
            from: downloader, using: tokenizerLoader,
            configuration: .init(id: id, revision: revision),
            useLatest: useLatest, progress: progress)
    }
}

/// Load a model by identifier while reporting download progress through the legacy callback.
@available(*, deprecated, message: "Use progress: .download { progress in ... }")
public func loadModel(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    id: String,
    revision: String = "main",
    useLatest: Bool = false,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> sending ModelContext {
    try await loadModel(
        from: downloader, using: tokenizerLoader, id: id, revision: revision,
        useLatest: useLatest, progress: .download(progressHandler))
}

/// Load a model given a model identifier, downloading via a ``Downloader``.
///
/// Returns a ``ModelContainer`` holding a ``ModelContext``
/// inside an actor providing isolation control for the values.
///
/// - Parameters:
///   - downloader: the ``Downloader`` to use for fetching remote resources
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - id: model identifier, e.g "mlx-community/Qwen3-4B-4bit"
///   - revision: revision to download (defaults to "main")
///   - useLatest: when true, always checks the provider for the latest version
///   - progress: callbacks for the download and weight-reading phases; called from
///     background threads
/// - Returns: a ``ModelContainer``
public func loadModelContainer(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    id: String,
    revision: String = "main",
    useLatest: Bool = false,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContainer {
    try await load {
        try await $0.loadContainer(
            from: downloader, using: tokenizerLoader,
            configuration: .init(id: id, revision: revision),
            useLatest: useLatest, progress: progress)
    }
}

/// Load a model container by identifier while reporting download progress through the legacy callback.
@available(*, deprecated, message: "Use progress: .download { progress in ... }")
public func loadModelContainer(
    from downloader: any Downloader,
    using tokenizerLoader: any TokenizerLoader,
    id: String,
    revision: String = "main",
    useLatest: Bool = false,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> sending ModelContainer {
    try await loadModelContainer(
        from: downloader, using: tokenizerLoader, id: id, revision: revision,
        useLatest: useLatest, progress: .download(progressHandler))
}

/// Load a model from a local directory of configuration and weights.
///
/// Returns a ``ModelContext`` holding the model and tokenizer without
/// an `actor` providing an isolation context.
///
/// - Parameters:
///   - directory: directory of configuration and weights
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - progress: the ``LoadProgressHandlers`` of the load -- there is nothing to
///     download from a local directory, so only `weights` is called, from
///     background threads
/// - Returns: a ``ModelContext``
public func loadModel(
    from directory: URL,
    using tokenizerLoader: any TokenizerLoader,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContext {
    try await load {
        try await $0.load(
            from: directory, using: tokenizerLoader,
            progress: progress)
    }
}

/// Load a model from a local directory of configuration and weights.
///
/// Returns a ``ModelContainer`` holding a ``ModelContext``
/// inside an actor providing isolation control for the values.
///
/// - Parameters:
///   - directory: directory of configuration and weights
///   - tokenizerLoader: the ``TokenizerLoader`` to use for loading the tokenizer
///   - progress: the ``LoadProgressHandlers`` of the load -- there is nothing to
///     download from a local directory, so only `weights` is called, from
///     background threads
/// - Returns: a ``ModelContainer``
public func loadModelContainer(
    from directory: URL,
    using tokenizerLoader: any TokenizerLoader,
    progress: LoadProgressHandlers = .init()
) async throws -> sending ModelContainer {
    try await load {
        try await $0.loadContainer(
            from: directory, using: tokenizerLoader,
            progress: progress)
    }
}

private func load<R>(loader: (any ModelFactory) async throws -> sending R) async throws -> sending R
{
    let factories = ModelFactoryRegistry.shared.modelFactories()
    var lastError: Error?
    for factory in factories {
        do {
            let model = try await loader(factory)
            return model
        } catch {
            lastError = error
        }
    }

    if let lastError {
        throw lastError
    } else {
        throw ModelFactoryError.noModelFactoryAvailable
    }
}

/// Protocol for types that can provide ModelFactory instances.
///
/// Not used directly.
///
/// This is used internally to provide dynamic lookup of a trampoline -- this lets
/// API in MLXLMCommon use code present in MLXLLM:
///
/// ```swift
/// public class TrampolineModelFactory: NSObject, ModelFactoryTrampoline {
///     public static func modelFactory() -> (any MLXLMCommon.ModelFactory)? {
///         LLMModelFactory.shared
///     }
/// }
/// ```
///
/// That is looked up dynamically with:
///
/// ```swift
/// {
///     (NSClassFromString("MLXVLM.TrampolineModelFactory") as? ModelFactoryTrampoline.Type)?
///         .modelFactory()
/// }
/// ```
///
/// ## See Also
/// - ``ModelFactoryRegistry``
public protocol ModelFactoryTrampoline {
    static func modelFactory() -> (any GenericModelFactory<ModelContext, ModelContainer>)?

    /// The drafters the module implements. ``MTPDrafterTypeRegistry`` starts with them.
    static func drafters() -> [any MTPDrafterArchitecture.Type]
}

extension ModelFactoryTrampoline {
    public static func drafters() -> [any MTPDrafterArchitecture.Type] { [] }
}

/// Registry of ``ModelFactory`` trampolines.
///
/// This allows ``loadModel(from:using:id:revision:useLatest:progress:)`` to use any ``ModelFactory`` instances
/// available but be defined in the `LLMCommon` layer.  This is not typically used directly -- it is
/// called via ``loadModel(from:using:id:revision:useLatest:progress:)``:
///
/// ```swift
/// let model = try await loadModel(from: downloader, using: tokenizerLoader, id: "mlx-community/Qwen3-4B-4bit")
/// ```
///
/// ## See Also
/// - ``loadModel(from:using:id:revision:useLatest:progress:)``
/// - ``loadModel(from:using:progress:)``
/// - ``loadModelContainer(from:using:id:revision:useLatest:progress:)``
/// - ``loadModelContainer(from:using:progress:)``
final public class ModelFactoryRegistry: @unchecked Sendable {
    public static let shared = ModelFactoryRegistry()

    private let lock = NSLock()
    private var trampolines: [() -> (any ModelFactory)?]

    /// The ``ModelFactoryTrampoline`` classes of the library modules.
    static let trampolineClassNames = [
        "MLXVLM.TrampolineModelFactory", "MLXLLM.TrampolineModelFactory",
    ]

    private init() {
        self.trampolines = Self.trampolineClassNames.map { name in
            { (NSClassFromString(name) as? any ModelFactoryTrampoline.Type)?.modelFactory() }
        }
    }

    public func addTrampoline(_ trampoline: @escaping () -> (any ModelFactory)?) {
        lock.withLock {
            trampolines.append(trampoline)
        }
    }

    public func modelFactories() -> [any ModelFactory] {
        lock.withLock {
            trampolines.compactMap { $0() }
        }
    }
}
