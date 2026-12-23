// Copyright © 2025 Apple Inc.

/// A mutex providing exclusive access with `async` blocks.
///
/// This is used as a building block for ``SerialAccessContainer``.  Normal locks
/// do not work with `async` blocks and an `actor` does not guarantee exclusive access
/// for the duration of an `async` function.
private actor AsyncMutex {
    private var isLocked = false
    private var waiters: [(id: UInt64, cont: CheckedContinuation<Void, any Error>)] = []
    private var nextID: UInt64 = 0

    private func lock() async throws {
        // A cancelled caller never takes the lock.
        try Task.checkCancellation()
        if !isLocked {
            isLocked = true
            return
        }

        let id = nextID
        nextID &+= 1
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (cont: CheckedContinuation<Void, any Error>) in
                // Cancellation may have landed before the waiter was installed.
                if Task.isCancelled {
                    cont.resume(throwing: CancellationError())
                } else {
                    waiters.append((id, cont))
                }
            }
        } onCancel: {
            Task { await self.cancelWaiter(id: id) }
        }

        // Granted, then cancelled before resuming: hand off and throw.
        if Task.isCancelled {
            unlock()
            throw CancellationError()
        }
    }

    /// Like `lock()`, but cancellation does not remove
    /// the waiter: it runs when its turn comes. Shares the same FIFO queue,
    /// so fairness holds across cancellable and non-cancellable waiters.
    private func lockWithoutCancellationCheck() async {
        if !isLocked {
            isLocked = true
            return
        }

        let id = nextID
        nextID &+= 1
        // No cancellation handler is registered, so this never throws:
        // only `unlock()` resumes the waiter, and it resumes with success.
        try? await withCheckedThrowingContinuation {
            (cont: CheckedContinuation<Void, any Error>) in
            waiters.append((id, cont))
        }
    }

    private func cancelWaiter(id: UInt64) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        waiters.remove(at: index).cont.resume(throwing: CancellationError())
    }

    private func unlock() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.cont.resume()
        } else {
            isLocked = false
        }
    }

    func withLock<T>(
        _ body: () async throws -> sending T
    ) async throws -> sending T {
        try await lock()
        defer { unlock() }
        return try await body()
    }

    func withLockWithoutCancellationCheck<T>(
        _ body: () async throws -> sending T
    ) async rethrows -> sending T {
        await lockWithoutCancellationCheck()
        defer { unlock() }
        return try await body()
    }
}

/// Provide serial exclusive access to state `<T>` to async callers.
///
/// Unlike an `actor`, this will guarantee exclusive access for the duration of the async
/// call.  This is important for things like `ModelContainer` that have to perform async
/// work but also need to prevent other callers for using _any_ of the internal state.
package final class SerialAccessContainer<T>: @unchecked Sendable {

    private var value: T
    private let lock = AsyncMutex()

    public init(_ value: consuming T) {
        self.value = consume value
    }

    /// Read the value with exclusive access.
    ///
    /// Throws `CancellationError` if the calling task is cancelled before
    /// access is granted; the body does not run in that case.
    public func read<R>(
        _ body: @Sendable (T) async throws -> sending R
    ) async throws -> sending R {
        try await lock.withLock {
            try await body(value)
        }
    }

    /// Update the value with exclusive access.
    ///
    /// Throws `CancellationError` if the calling task is cancelled before
    /// access is granted; the body does not run in that case.
    public func update<R>(
        _ body: @Sendable (inout T) async throws -> sending R
    ) async throws -> sending R {
        try await lock.withLock {
            try await body(&value)
        }
    }

    /// Read the value with exclusive access, without checking cancellation while
    /// waiting for access.
    ///
    /// For short, bounded operations behind public non-throwing API: a
    /// cancelled caller still runs the body when its turn comes.
    package func readWithoutCancellationCheck<R>(
        _ body: @Sendable (T) async throws -> sending R
    ) async rethrows -> sending R {
        try await lock.withLockWithoutCancellationCheck {
            try await body(value)
        }
    }

    /// Update the value with exclusive access, without checking cancellation while
    /// waiting for access.
    ///
    /// For short, bounded operations behind public non-throwing API: a
    /// cancelled caller still runs the body when its turn comes.
    package func updateWithoutCancellationCheck<R>(
        _ body: @Sendable (inout T) async throws -> sending R
    ) async rethrows -> sending R {
        try await lock.withLockWithoutCancellationCheck {
            try await body(&value)
        }
    }

}

/// Internal box to wrap non-Sendable data to be transferred across
/// task boundaries.
///
/// For example, this can be used to pass non-Sendable context into a task.  Care
/// must be taken to prevent that data from being used in two threads at once --
/// this is `@unchecked Sendable`:
///
/// ```swift
/// public func generateTask(
///     input: consuming LMInput, context: consuming ModelContext,
///     iterator: consuming TokenIterator
/// ) -> (AsyncStream<Generation>, Task<Void, Never>) {
///     let context = SendableBox(context)
///     let iterator = SendableBox(iterator)
///
///     // Launch a Task to perform iteration asynchronously.
///     let task = Task {
///         let context = context.consume()
///         let iterator = iterator.consume()
/// ```
///
/// Note that the parameters are `consuming`.
///
/// Here is an example where ``UserInput`` is consumed and passed to an async block and ``LMInput``
/// is produced and handed back:
///
/// ```swift
/// public func prepare(input: consuming sending UserInput) async throws -> sending LMInput {
///     let input = SendableBox(input)
///     return try await context.read {
///         SendableBox(try await $0.processor.prepare(input: input.consume()))
///     }.consume()
/// }
/// ```
package final class SendableBox<T>: @unchecked Sendable {
    private var value: T?

    package init(_ value: consuming T) {
        self.value = consume value
    }

    package consuming func consume() -> T {
        guard let value else {
            fatalError("value already consumed")
        }
        self.value = nil
        return value
    }
}
