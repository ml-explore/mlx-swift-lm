// Copyright © 2026 Apple Inc.

import XCTest

@testable import MLXLMCommon

final class SerialAccessContainerTests: XCTestCase {

    /// A one-shot gate a holder can wait on until the test opens it.
    private actor Gate {
        private var cont: CheckedContinuation<Void, Never>?
        private var isOpen = false

        func wait() async {
            if isOpen { return }
            await withCheckedContinuation { cont = $0 }
        }

        func open() {
            isOpen = true
            cont?.resume()
            cont = nil
        }
    }

    private actor Flag {
        var value = false
        func set() { value = true }
    }

    private func waitUntil(_ condition: @Sendable () async -> Bool) async {
        for _ in 0 ..< 10_000 {
            if await condition() { return }
            try? await Task.sleep(for: .milliseconds(1))
        }
        XCTFail("timed out waiting for condition")
    }

    func testCancelledWaiterThrowsAndBodyNeverRuns() async throws {
        let container = SerialAccessContainer(0)
        let gate = Gate()
        let holderStarted = Flag()
        let waiterRan = Flag()

        let holder = Task {
            await container.readWithoutCancellationCheck { _ in
                await holderStarted.set()
                await gate.wait()
            }
        }
        await waitUntil { await holderStarted.value }

        let waiter = Task {
            try await container.read { _ in
                await waiterRan.set()
            }
        }
        // Give the waiter a chance to queue, then cancel it. It must throw
        // promptly, while the holder still holds the container.
        try await Task.sleep(for: .milliseconds(50))
        waiter.cancel()

        do {
            try await waiter.value
            XCTFail("cancelled waiter should throw")
        } catch is CancellationError {
        }
        let ran = await waiterRan.value
        XCTAssertFalse(ran)

        await gate.open()
        await holder.value

        // The container is usable afterwards.
        let value = await container.readWithoutCancellationCheck { $0 }
        XCTAssertEqual(value, 0)
    }

    func testAlreadyCancelledCallerThrowsWithFreeLock() async {
        let container = SerialAccessContainer(0)
        let task = Task {
            try await Task.sleep(for: .seconds(10))
            return try await container.read { $0 }
        }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("already-cancelled caller should throw")
        } catch is CancellationError {
        } catch {
            XCTFail("unexpected error: \(error)")
        }
    }

    func testFIFOPreservedAfterCancelledWaiter() async throws {
        let container = SerialAccessContainer(0)
        let gate = Gate()
        let holderStarted = Flag()
        let order = OrderRecorder()

        let holder = Task {
            await container.readWithoutCancellationCheck { _ in
                await holderStarted.set()
                await gate.wait()
                await order.record("holder")
            }
        }
        await waitUntil { await holderStarted.value }

        let cancelled = Task {
            try await container.read { _ in
                await order.record("cancelled")
            }
        }
        try await Task.sleep(for: .milliseconds(50))
        let third = Task {
            try await container.read { _ in
                await order.record("third")
            }
        }
        try await Task.sleep(for: .milliseconds(50))
        cancelled.cancel()
        await gate.open()

        do {
            try await cancelled.value
            XCTFail("cancelled waiter should throw")
        } catch is CancellationError {
        }
        await holder.value
        try await third.value

        let recorded = await order.values
        XCTAssertEqual(recorded, ["holder", "third"])
    }

    func testNonCancellingWaiterRunsAfterCancelledThrowingWaiter() async throws {
        let container = SerialAccessContainer(0)
        let gate = Gate()
        let holderStarted = Flag()
        let order = OrderRecorder()

        let holder = Task {
            await container.readWithoutCancellationCheck { _ in
                await holderStarted.set()
                await gate.wait()
                await order.record("holder")
            }
        }
        await waitUntil { await holderStarted.value }

        let cancelled = Task {
            try await container.read { _ in
                await order.record("cancelled")
            }
        }
        try await Task.sleep(for: .milliseconds(50))
        // Queued behind the checking waiter; cancelling its task must not
        // stop it running, and FIFO order is preserved.
        let nonCancelling = Task {
            await container.readWithoutCancellationCheck { _ in
                await order.record("nonCancelling")
            }
        }
        try await Task.sleep(for: .milliseconds(50))
        cancelled.cancel()
        nonCancelling.cancel()
        await gate.open()

        do {
            try await cancelled.value
            XCTFail("cancelled waiter should throw")
        } catch is CancellationError {
        }
        await holder.value
        await nonCancelling.value

        let recorded = await order.values
        XCTAssertEqual(recorded, ["holder", "nonCancelling"])
    }

    func testUnlockCancelRace() async throws {
        for _ in 0 ..< 50 {
            let container = SerialAccessContainer(0)
            let gate = Gate()
            let holderStarted = Flag()
            let waiterRan = Flag()

            let holder = Task {
                await container.readWithoutCancellationCheck { _ in
                    await holderStarted.set()
                    await gate.wait()
                }
            }
            await waitUntil { await holderStarted.value }

            let waiter = Task { () -> Bool in
                do {
                    try await container.read { _ in
                        await waiterRan.set()
                    }
                    return true
                } catch is CancellationError {
                    return false
                }
            }
            try await Task.sleep(for: .milliseconds(10))
            if Bool.random() {
                waiter.cancel()
                await gate.open()
            } else {
                await gate.open()
                waiter.cancel()
            }

            let granted = try await waiter.value
            let ran = await waiterRan.value
            // Exactly one outcome: granted and ran, or cancelled and never ran.
            XCTAssertEqual(granted, ran)
            await holder.value

            // The container always returns to a usable state.
            _ = await container.readWithoutCancellationCheck { $0 }
        }
    }

    private actor OrderRecorder {
        var values: [String] = []
        func record(_ value: String) { values.append(value) }
    }
}
