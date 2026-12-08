// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite struct LoadWeightsCancellationTests {
    private final class Model: Module, BaseLanguageModel, @unchecked Sendable {
        @ModuleInfo var layer = Linear(4, 4, bias: false)
        /// Runs on the load thread, after the files are read.
        let onSanitize: @Sendable () -> Void

        init(onSanitize: @escaping @Sendable () -> Void = {}) {
            self.onSanitize = onSanitize
            super.init()
        }

        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
            onSanitize()
            return weights
        }
    }

    /// Cancels a task from another thread once the task is known.
    private final class Canceller: @unchecked Sendable {
        private let lock = NSLock()
        private let ready = DispatchSemaphore(value: 0)
        private var task: Task<Void, any Error>?

        func set(_ task: Task<Void, any Error>) {
            lock.withLock { self.task = task }
            ready.signal()
        }

        func cancel() {
            ready.wait()
            lock.withLock { task }?.cancel()
        }
    }

    private func checkpoint() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try save(
            arrays: ["layer.weight": MLXArray.ones([4, 4])],
            url: directory.appending(path: "model.safetensors"))
        return directory
    }

    @Test func cancelledBeforeTheLoad() async throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = Model()
        let before = model.layer.weight.asArray(Float.self)

        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await loadWeights(modelDirectory: directory, model: model)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(model.layer.weight.asArray(Float.self) == before)
    }

    @Test func cancelledDuringTheLoad() async throws {
        let directory = try checkpoint()
        defer { try? FileManager.default.removeItem(at: directory) }
        let canceller = Canceller()
        let model = Model { canceller.cancel() }
        let before = model.layer.weight.asArray(Float.self)

        let task = Task { try await loadWeights(modelDirectory: directory, model: model) }
        canceller.set(task)
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(model.layer.weight.asArray(Float.self) == before)
    }
}
