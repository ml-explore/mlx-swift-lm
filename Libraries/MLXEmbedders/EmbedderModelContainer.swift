// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// Container for embedder models that guarantees single threaded access.
///
/// Wrap models used by e.g. the UI in a ModelContainer. Callers can access
/// the model and/or tokenizer (any values from the ``EmbedderModelContext``):
///
/// ```swift
/// let resultEmbeddings = await modelContainer.perform { context in
///     let tokenizer = context.tokenizer
///     let encoded = inputs.map {
///         tokenizer.encode(text: $0, addSpecialTokens: true)
///     }
///     ...
///     let modelOutput = context.model(
///         padded, positionIds: nil, tokenTypeIds: tokenTypes, attentionMask: mask)
///
///     let result = context.pooling(
///         modelOutput,
///         normalize: true, applyLayerNorm: true
///     )
///     result.eval()
///     return result.map { $0.asArray(Float.self) }
/// }
/// ```
public final class EmbedderModelContainer: ModelMemoryReporting {
    private let context: SerialAccessContainer<EmbedderModelContext>

    public var configuration: ModelConfiguration {
        get async {
            await context.readWithoutCancellationCheck { $0.configuration }
        }
    }

    public var tokenizer: Tokenizer {
        get async {
            await context.readWithoutCancellationCheck { $0.tokenizer }
        }
    }

    public var poolingStrategy: Pooling.Strategy {
        get async {
            await context.readWithoutCancellationCheck { $0.pooling.strategy }
        }
    }

    public init(context: consuming EmbedderModelContext) {
        self.context = .init(context)
    }

    /// Perform an action on the ``EmbedderModelContext``.
    /// Callers _must_ eval any `MLXArray` before returning as `MLXArray` is not `Sendable`.
    ///
    /// - Note: The closure receives `EmbedderModelContext` which is not `Sendable`. This is intentional -
    ///   the closure runs within the actor's isolation, ensuring thread-safe access to the model.
    /// - Note: The `sending` keyword indicates the return value is transferred (not shared) across
    ///   isolation boundaries, allowing non-Sendable types to be safely returned.
    /// - Note: Waiting for access does not observe cancellation: a cancelled caller still
    ///   runs `action` when its turn comes. Use `performCheckingCancellation(_:)` to throw
    ///   `CancellationError` instead.
    public func perform<R: Sendable>(
        _ action: @Sendable (EmbedderModelContext) async throws -> sending R
    ) async rethrows -> sending R {
        try await context.readWithoutCancellationCheck {
            try await action($0)
        }
    }

    @available(*, deprecated, message: "use perform(_: (EmbedderModelContext) -> R) instead")
    public func perform<R: Sendable>(
        _ action: @Sendable (EmbeddingModel, Tokenizer, Pooling) async throws -> sending R
    ) async rethrows -> sending R {
        try await context.readWithoutCancellationCheck {
            try await action($0.model, $0.tokenizer, $0.pooling)
        }
    }

    /// Perform an action on the ``EmbedderModelContext`` with additional (non `Sendable`) context values.
    /// Callers _must_ eval any `MLXArray` before returning as
    /// `MLXArray` is not `Sendable`.
    public func perform<V, R: Sendable>(
        nonSendable values: consuming V,
        _ action: @Sendable (EmbedderModelContext, V) async throws -> R
    ) async rethrows -> sending R {
        let values = SendableBox(values)
        return try await context.readWithoutCancellationCheck {
            try await action($0, values.consume())
        }
    }

    /// Perform an action on the ``EmbedderModelContext``, throwing
    /// `CancellationError` if the calling task is cancelled while waiting
    /// for access.
    ///
    /// Like `perform(_:)`, but a cancelled caller never runs `action`.
    /// Callers _must_ eval any `MLXArray` before returning as `MLXArray` is
    /// not `Sendable`.
    public func performCheckingCancellation<R: Sendable>(
        _ action: @Sendable (EmbedderModelContext) async throws -> sending R
    ) async throws -> sending R {
        try await context.read {
            try await action($0)
        }
    }

    /// Perform an action on the ``EmbedderModelContext`` with additional
    /// (non `Sendable`) context values, throwing `CancellationError` if
    /// cancelled while waiting for access. See `performCheckingCancellation(_:)`.
    public func performCheckingCancellation<V, R: Sendable>(
        nonSendable values: consuming V,
        _ action: @Sendable (EmbedderModelContext, V) async throws -> R
    ) async throws -> sending R {
        let values = SendableBox(values)
        return try await context.read {
            try await action($0, values.consume())
        }
    }

    /// Update the owned `EmbedderModelContext`.
    /// - Parameter action: update action
    public func update(_ action: @Sendable (inout EmbedderModelContext) -> Void) async {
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
    /// Uses `ModelComponentsProviding.evict(_:)` with serialized access to the model.
    ///
    /// - Returns: The components whose cached modules were evicted.
    @discardableResult
    public func evict(_ components: Set<ModelComponent>) async -> Set<ModelComponent> {
        // Non-throwing API: eviction always runs, even if cancelled
        // while queued, rather than being silently skipped.
        await context.readWithoutCancellationCheck { context in
            (context.model as? any ModelComponentsProviding)?.evict(components) ?? []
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
}
