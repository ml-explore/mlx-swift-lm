// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// A tool dispatcher that answers from a transcript and records every call.
///
/// Each call gets the next ``Transcript/ToolExchange`` result in order, whether or not it
/// matches, so the conversation stays on script. A call that differs from the scripted one
/// (by name or arguments) is recorded as a mismatch. A call past the last scripted result
/// gets ``unscriptedResult(for:)`` back. Tests check ``mismatches`` and ``isComplete``.
///
/// ```swift
/// let session = ChatSession(
///     scenario.context, tools: scenario.tools, toolDispatch: scenario.toolDispatcher.toolDispatch)
/// _ = try await session.respond(to: "What time is it?")
/// #expect(scenario.toolDispatcher.isComplete)
/// ```
public final class ScriptedToolDispatcher: @unchecked Sendable {

    /// One call the dispatcher answered.
    public struct Dispatch: Sendable, Equatable {
        /// The call the session made.
        public let call: ToolCall
        /// The call the transcript expected, or `nil` when no scripted result was left.
        public let expected: ToolCall?
        /// What the dispatcher returned.
        public let result: String

        /// Whether the call has the expected name and arguments. Ids are ignored, and
        /// numbers compare by value (`2` matches `2.0`).
        public var matched: Bool {
            expected.map { ScriptedToolDispatcher.sameCall($0, call) } ?? false
        }
    }

    /// The calls and results the transcript scripts, in order.
    public let exchanges: [Transcript.ToolExchange]

    private let lock = NSLock()
    private var log: [Dispatch] = []

    public init(exchanges: [Transcript.ToolExchange]) {
        self.exchanges = exchanges
    }

    public convenience init(transcript: Transcript) throws {
        self.init(exchanges: try transcript.toolExchanges())
    }

    /// Every call so far, in order.
    public var dispatches: [Dispatch] {
        lock.withLock { log }
    }

    /// Calls that did not match the script, including calls past the last scripted result.
    public var mismatches: [Dispatch] {
        dispatches.filter { !$0.matched }
    }

    /// Scripted exchanges that no call has used yet.
    public var remaining: [Transcript.ToolExchange] {
        let count = lock.withLock { log.count }
        return Array(exchanges.dropFirst(count))
    }

    /// Every scripted exchange was used, and every call matched.
    public var isComplete: Bool {
        mismatches.isEmpty && remaining.isEmpty
    }

    /// Answers `call` with the next scripted result and records it.
    public func dispatch(_ call: ToolCall) -> String {
        lock.withLock {
            let exchange = exchanges.indices.contains(log.count) ? exchanges[log.count] : nil
            let result = exchange?.result ?? Self.unscriptedResult(for: call)
            log.append(Dispatch(call: call, expected: exchange?.call, result: result))
            return result
        }
    }

    /// The closure to pass as `ChatSession`'s `toolDispatch`.
    public var toolDispatch: @Sendable (ToolCall) async throws -> String {
        { [self] call in dispatch(call) }
    }

    /// Forgets the recorded calls, so the next call gets the first scripted result.
    public func reset() {
        lock.withLock { log.removeAll() }
    }

    /// The result for a call past the last scripted one.
    public static func unscriptedResult(for call: ToolCall) -> String {
        "error: no scripted result for tool call \(call.function.name)"
    }

    static func sameCall(_ lhs: ToolCall, _ rhs: ToolCall) -> Bool {
        lhs.function.name == rhs.function.name
            && canonical(lhs.function.arguments) == canonical(rhs.function.arguments)
    }

    private static func canonical(_ arguments: [String: JSONValue]) -> String? {
        try? ScriptedToolCallRenderer.json(arguments.mapValues(\.anyValue))
    }
}
