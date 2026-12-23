// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Container for models that guarantees single threaded access.
///
/// Wrap models used by e.g. the UI in a ModelContainer. Callers can access
/// the model and/or tokenizer (any values from the ``ModelContext``):
///
/// ```swift
/// let messages = [["role": "user", "content": prompt]]
/// let promptTokens = try await modelContainer.perform { context in
///     try context.tokenizer.applyChatTemplate(messages: messages)
/// }
/// ```
///
/// or:
///
/// ```swift
/// let userInput: UserInput
/// let result = await modelContainer.perform { context in
///     let input = try await context.processor.prepare(input: userInput)
///     return generate(
///         input: input, parameters: generateParameters, context: context
///     ) { tokens in
///     ...
///     }
/// }
/// ```
public final class ModelContainer: ModelMemoryReporting {
    private let context: SerialAccessContainer<ModelContext>

    /// Checkpoint-recommended sampling settings, with generic defaults used
    /// only when the checkpoint does not provide a value.
    public let defaultGenerateParameters: GenerateParameters

    public var configuration: ModelConfiguration {
        get async {
            await context.readWithoutCancellationCheck { $0.configuration }
        }
    }

    public var processor: UserInputProcessor {
        get async {
            await context.readWithoutCancellationCheck { $0.processor }
        }
    }

    public var tokenizer: Tokenizer {
        get async {
            await context.readWithoutCancellationCheck { $0.tokenizer }
        }
    }

    public init(context: consuming ModelContext) {
        self.defaultGenerateParameters =
            context.configuration.generationConfig?.applyingSamplingDefaults() ?? .init()
        self.context = .init(context)
    }

    /// Perform an action on the model and/or tokenizer. Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    @available(*, deprecated, message: "prefer perform(_:) that uses a ModelContext")
    public func perform<R: Sendable>(
        _ action: @Sendable (any LanguageModel, Tokenizer) throws -> sending R
    )
        async rethrows
        -> sending R
    {
        try await context.readWithoutCancellationCheck {
            try action($0.model, $0.tokenizer)
        }
    }

    /// Perform an action on the model and/or tokenizer with additional context values.
    /// Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    @available(*, deprecated, message: "prefer perform(values:_:) that uses a ModelContext")
    public func perform<V: Sendable, R: Sendable>(
        values: V, _ action: @Sendable (any LanguageModel, Tokenizer, V) throws -> sending R
    ) async rethrows -> sending R {
        try await context.readWithoutCancellationCheck {
            try action($0.model, $0.tokenizer, values)
        }
    }

    /// Perform an action on the ``ModelContext``. Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    ///
    /// - Note: The closure receives `ModelContext` which is not `Sendable`. This is intentional -
    ///   the closure runs within the actor's isolation, ensuring thread-safe access to the model.
    /// - Note: The `sending` keyword indicates the return value is transferred (not shared) across
    ///   isolation boundaries, allowing non-Sendable types to be safely returned.
    /// - Note: Waiting for access does not observe cancellation: a cancelled caller still
    ///   runs `action` when its turn comes. Use `performCheckingCancellation(_:)` to throw
    ///   `CancellationError` instead.
    public func perform<R: Sendable>(
        _ action: @Sendable (ModelContext) async throws -> sending R
    ) async rethrows -> sending R {
        try await context.readWithoutCancellationCheck {
            try await action($0)
        }
    }

    /// Perform an action on the ``ModelContext`` with additional context values.
    /// Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    public func perform<V: Sendable, R: Sendable>(
        values: V, _ action: @Sendable (ModelContext, V) async throws -> R
    ) async rethrows -> sending R {
        try await context.readWithoutCancellationCheck {
            try await action($0, values)
        }
    }

    /// Perform an action on the ``ModelContext`` with additional (non `Sendable`) context values.
    /// Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    public func perform<V, R: Sendable>(
        nonSendable values: consuming V, _ action: @Sendable (ModelContext, V) async throws -> R
    ) async rethrows -> sending R {
        let values = SendableBox(values)
        return try await context.readWithoutCancellationCheck {
            try await action($0, values.consume())
        }
    }

    /// Perform an action on the ``ModelContext``, throwing `CancellationError`
    /// if the calling task is cancelled while waiting for access.
    ///
    /// Like `perform(_:)`, but a cancelled caller never runs `action`.
    /// Callers _must_ eval any `MLXArray` before returning as `MLXArray` is
    /// not `Sendable`.
    public func performCheckingCancellation<R: Sendable>(
        _ action: @Sendable (ModelContext) async throws -> sending R
    ) async throws -> sending R {
        try await context.read {
            try await action($0)
        }
    }

    /// Perform an action on the ``ModelContext`` with additional context values,
    /// throwing `CancellationError` if cancelled while waiting for access.
    /// See `performCheckingCancellation(_:)`.
    public func performCheckingCancellation<V: Sendable, R: Sendable>(
        values: V, _ action: @Sendable (ModelContext, V) async throws -> R
    ) async throws -> sending R {
        try await context.read {
            try await action($0, values)
        }
    }

    /// Perform an action on the ``ModelContext`` with additional (non `Sendable`)
    /// context values, throwing `CancellationError` if cancelled while waiting
    /// for access. See `performCheckingCancellation(_:)`.
    public func performCheckingCancellation<V, R: Sendable>(
        nonSendable values: consuming V, _ action: @Sendable (ModelContext, V) async throws -> R
    ) async throws -> sending R {
        let values = SendableBox(values)
        return try await context.read {
            try await action($0, values.consume())
        }
    }

    /// Update the owned `ModelContext`.
    /// - Parameter action: update action
    public func update(_ action: @Sendable (inout ModelContext) -> Void) async {
        // Non-throwing API: the update always runs, even if cancelled
        // while queued, rather than being silently skipped.
        await context.updateWithoutCancellationCheck {
            action(&$0)
        }
    }

    // MARK: - Thread-safe convenience methods

    public func memory() async throws -> ModelMemory {
        try await context.read { try $0.model.memory() }
    }

    /// Evict cached on-demand components. Their next use loads them again.
    ///
    /// Uses ``ModelContext/evict(_:)`` with serialized access to the model.
    ///
    /// - Returns: The components whose cached modules were evicted.
    @discardableResult
    public func evict(_ components: Set<ModelComponent>) async -> Set<ModelComponent> {
        // Non-throwing API: eviction always runs, even if cancelled
        // while queued, rather than being silently skipped.
        await context.readWithoutCancellationCheck { $0.evict(components) }
    }

    /// Authoritative planned cache status for the given generation parameters.
    ///
    /// Reports topology, capacity provenance, and strategy compatibility without
    /// requiring application code to allocate or cast concrete ``KVCache`` types.
    public func cacheStatus(parameters: GenerateParameters? = nil) async throws
        -> KVCacheStatus
    {
        try await perform { context in
            try context.model.cacheStatus(parameters: parameters)
        }
    }

    /// Estimate what generation with these parameters will need, before it runs.
    ///
    /// Use it, for example, to choose a context length that fits a memory budget.
    /// For what a cache holds now, use ``KVCacheStatus/memoryBytes``.
    public func estimator(parameters: GenerateParameters? = nil) async throws
        -> GenerationEstimator
    {
        try await perform { context in
            try context.model.estimator(parameters: parameters)
        }
    }

    /// The resolved local model directory for the loaded container.
    public var modelDirectory: URL {
        get async throws {
            try (await configuration).modelDirectory
        }
    }

    /// The resolved local tokenizer directory for the loaded container.
    public var tokenizerDirectory: URL {
        get async throws {
            try (await configuration).tokenizerDirectory
        }
    }

    /// Prepare user input for generation.
    ///
    /// This method safely prepares input within the actor's isolation,
    /// avoiding the need for closure-based `perform` calls.
    ///
    /// - Parameter input: The user input to prepare
    /// - Returns: Prepared language model input (transferred via `sending`)
    /// - Note: The `sending` keyword indicates the return value is transferred (not shared),
    ///   allowing non-Sendable types like `LMInput` to safely cross isolation boundaries.
    public func prepare(input: UserInput) async throws -> sending LMInput {
        let processor = await self.processor
        return try await processor.prepare(input: input)
    }

    /// Generate tokens from prepared input, returning an AsyncStream.
    ///
    /// This method provides a thread-safe way to generate tokens without
    /// needing to use closure-based `perform` calls.
    ///
    /// Example:
    /// ```swift
    /// let input = try await modelContainer.prepare(input: userInput)
    /// let stream = try modelContainer.generate(input: input, parameters: parameters)
    /// for await generation in stream {
    ///     switch generation {
    ///     case .chunk(let text): print(text)
    ///     case .reasoning(let text): print(text)
    ///     case .info(let info): print(info.tokensPerSecond)
    ///     case .toolCall(let call): handleToolCall(call)
    ///     case .rejectedToolCall(let rejection): handleRejectedToolCall(rejection)
    ///     case .steering: break
    ///     }
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - input: Prepared language model input (transferred via `sending`)
    ///   - parameters: Generation parameters
    ///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination
    ///   - tools: Optional tool schemas used to parse arguments and authorize function names
    /// - Returns: An AsyncStream of generation events
    /// - Note: The `sending` parameter indicates the input is transferred (not shared),
    ///   allowing non-Sendable types like `LMInput` to safely cross isolation boundaries.
    public func generate(
        input: consuming sending LMInput,
        parameters: GenerateParameters,
        wiredMemoryTicket: WiredMemoryTicket? = nil,
        tools: [[String: any Sendable]]? = nil
    ) async throws -> AsyncStream<Generation> {
        let needed = ModelComponent.needed(by: input)
        let input = SendableBox(input)
        let components = try await context.read { context in
            pendingOnDemandComponents(of: context.model, among: needed)
        }
        try await loadOnDemandComponents(components)

        // Note: this is only visiting the model exclusively
        // for the pre-fill time.  Beyond that there is no
        // shared mutable state.
        //
        // This means that there may be concurrent access to the
        // model weights themselves (but they are already evaluated).

        return try await context.read { context in
            try MLXLMCommon.generate(
                input: input.consume(),
                parameters: parameters,
                context: context,
                wiredMemoryTicket: wiredMemoryTicket,
                tools: tools
            )
        }
    }

    /// Decode token IDs to a string.
    ///
    /// - Parameter tokenIds: Array of token IDs
    /// - Returns: Decoded string
    public func decode(tokenIds: [Int]) async -> String {
        let tokenizer = await self.tokenizer
        return tokenizer.decode(tokenIds: tokenIds)
    }

    @available(*, deprecated, renamed: "decode(tokenIds:)")
    public func decode(tokens: [Int]) async -> String {
        await decode(tokenIds: tokens)
    }

    /// Encode a string to token IDs.
    ///
    /// - Parameter text: Text to encode
    /// - Returns: Array of token IDs
    public func encode(_ text: String) async -> [Int] {
        let tokenizer = await self.tokenizer
        return tokenizer.encode(text: text)
    }

    /// Apply chat template to messages and return token IDs.
    ///
    /// - Parameter messages: Array of message dictionaries with "role" and "content" keys
    /// - Returns: Array of token IDs
    @available(*, deprecated, message: "Use applyChatTemplate directly on tokenizer")
    public func applyChatTemplate(messages: [[String: String]]) async throws -> [Int] {
        let tokenizer = await self.tokenizer
        return try tokenizer.applyChatTemplate(messages: messages)
    }
}
