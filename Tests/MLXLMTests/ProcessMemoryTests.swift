// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

@Suite struct ProcessMemoryTests {
    /// A process that, like iOS, does not report cleared memory as available right away.
    private final class FakeProcess: @unchecked Sendable {
        private let lock = NSLock()
        private let available: Int?
        private var cached: Int
        private var clearCount = 0

        init(available: Int?, cached: Int = 0) {
            self.available = available
            self.cached = cached
        }

        var clears: Int { lock.withLock { clearCount } }

        var memory: ProcessMemory {
            ProcessMemory(
                available: { self.available },
                cached: { self.lock.withLock { self.cached } },
                clearCache: {
                    self.lock.withLock {
                        self.cached = 0
                        self.clearCount += 1
                    }
                })
        }
    }

    private func evaluate(
        _ process: FakeProcess, draftModelBytes: Int,
        policy: SpeculativeDecodingMemoryPolicy = .recommendedWorkingSet
    ) -> SpeculativeDecodingMemoryEvaluation {
        ProcessMemory.$current.withValue(process.memory) {
            policy.evaluateBeforeLoadingDraftModel(
                mainModelBytes: 10, draftModelBytes: draftModelBytes)
        }
    }

    @Test func draftModelMustFitInTheAvailableMemory() {
        let process = FakeProcess(available: 100)

        let fits = evaluate(process, draftModelBytes: 100)
        #expect(fits.isWithinBudget)
        #expect(fits.availableBytes == 100)

        let tooLarge = evaluate(process, draftModelBytes: 101)
        #expect(!tooLarge.isWithinBudget)
        #expect(!tooLarge.shouldUseSpeculativeDecoding)
        #expect(process.clears == 0)
    }

    @Test func unknownAvailableMemoryDoesNotRefuseTheDraftModel() {
        let evaluation = evaluate(FakeProcess(available: nil), draftModelBytes: 101)

        #expect(evaluation.isWithinBudget)
        #expect(evaluation.availableBytes == nil)
    }

    @Test func cacheIsClearedOnlyWhenThatMakesTheDraftModelFit() {
        let enough = FakeProcess(available: 60, cached: 40)
        #expect(evaluate(enough, draftModelBytes: 100).isWithinBudget)
        #expect(enough.clears == 1)

        let notEnough = FakeProcess(available: 60, cached: 39)
        #expect(!evaluate(notEnough, draftModelBytes: 100).isWithinBudget)
        #expect(notEnough.clears == 0)
    }

    @Test func explicitLimitsIgnoreTheAvailableMemory() {
        let evaluation = evaluate(
            FakeProcess(available: 1), draftModelBytes: 100,
            policy: SpeculativeDecodingMemoryPolicy(limitBytes: 200))

        #expect(evaluation.isWithinBudget)
        #expect(evaluation.availableBytes == nil)
    }
}
