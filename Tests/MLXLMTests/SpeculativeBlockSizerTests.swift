// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXLMCommon

@Suite("Speculative block sizer")
struct SpeculativeBlockSizerTests {
    /// A step costs 10 ms; a round costs 12 ms plus 1 ms for each draft.
    private static func roundTime(drafted: Int) -> Duration {
        drafted == 0 ? .milliseconds(10) : .milliseconds(12 + drafted)
    }

    /// Runs `count` rounds on `sizer` and returns the block size of each.
    private static func run(
        _ count: Int, on sizer: inout SpeculativeBlockSizer, keeping kept: (Int) -> Int
    ) -> [Int] {
        (0 ..< count).map { _ in
            let blockSize = sizer.blockSize
            let drafted = blockSize - 1
            sizer.record(
                drafted: drafted, accepted: kept(drafted),
                duration: roundTime(drafted: drafted))
            return blockSize
        }
    }

    @Test("times plain steps first, then drafts the full block")
    func startsOptimistic() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(3, on: &sizer) { $0 }

        #expect(blockSizes == [1, 1, 9])
    }

    @Test("keeps the full block while every draft is kept")
    func keepsFullBlock() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { $0 }

        #expect(blockSizes.dropFirst(2).allSatisfy { $0 == 9 })
    }

    @Test("narrows the block when deep drafts are rejected")
    func narrowsBlock() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { Swift.min($0, 1) }

        #expect(blockSizes.suffix(30).allSatisfy { (2 ... 4).contains($0) })
    }

    @Test("decodes plainly while every draft is rejected, with rare drafting rounds")
    func fallsBackToPlainDecoding() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(100, on: &sizer) { _ in 0 }

        #expect(blockSizes.suffix(90).filter { $0 == 1 }.count >= 80)
    }

    @Test("drafts the full block again once drafts are kept after a rejected stretch")
    func returnsToDrafting() throws {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)
        _ = Self.run(100, on: &sizer) { _ in 0 }

        let blockSizes = Self.run(100, on: &sizer) { $0 }

        let plainSteps = try #require(blockSizes.firstIndex { $0 > 1 })
        #expect(plainSteps < 20)
        #expect(blockSizes.suffix(70).allSatisfy { $0 == 9 })
    }

    @Test("ignores a single stalled round")
    func ignoresStall() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)
        _ = Self.run(20, on: &sizer) { $0 }
        #expect(sizer.blockSize == 9)

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))

        #expect(sizer.blockSize == 9)
    }

    @Test("does not price a block by its first round alone")
    func ignoresColdFirstRound() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
        }

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))
        let blockSizes = Self.run(10, on: &sizer) { $0 }

        #expect(blockSizes.allSatisfy { $0 == 9 })
    }

    @Test("verifies fewer drafts only when they pay")
    func sizesShortDrafts() {
        // A step costs 10 ms, a round 16 ms at any width, and the target keeps one draft.
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: .milliseconds(10))
        }
        for _ in 0 ..< 2 {
            sizer.record(drafted: 1, accepted: 1, duration: .milliseconds(16))
        }
        for _ in 0 ..< 20 {
            sizer.record(drafted: 8, accepted: 1, duration: .milliseconds(16))
        }

        #expect(sizer.blockSize(drafting: []) == 1)
        #expect(sizer.blockSize(drafting: [0]) == 1)
        #expect(sizer.blockSize(drafting: [0, 0, 0, 0]) == 5)
        #expect(sizer.blockSize(drafting: Array(repeating: 0, count: 20)) == sizer.blockSize)
        #expect(sizer.blockSize == 9)
    }

    @Test("learns from drafts it observes without a round")
    func observesDrafts() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 5, kinds: 2)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
            sizer.record(drafted: 4, accepted: 0, duration: Self.roundTime(drafted: 4))
        }
        for _ in 0 ..< 200 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
            sizer.observe(drafts: [0, 0, 0, 0], accepted: 0)
        }
        #expect(sizer.blockSize(drafting: [0, 0, 0, 0]) == 1)

        for _ in 0 ..< 20 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
            sizer.observe(drafts: [1, 1, 1, 1], accepted: 4)
        }
        #expect(sizer.blockSize(drafting: [1, 1, 1, 1]) == 5)
        #expect(sizer.blockSize(drafting: [0, 0, 0, 0]) == 1)
    }

    @Test("estimates how often each kind of draft is kept")
    func sizesByKind() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 5, kinds: 2)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
        }
        for _ in 0 ..< 10 {
            sizer.record(
                drafts: [0, 0, 0, 0], accepted: 0, duration: Self.roundTime(drafted: 4))
            sizer.record(
                drafts: [1, 1, 1, 1], accepted: 4, duration: Self.roundTime(drafted: 4))
        }

        #expect(sizer.blockSize(drafting: [1, 1, 1, 1]) == 5)
        #expect(sizer.blockSize(drafting: [1, 1, 0, 0]) == 3)
        #expect(sizer.blockSize(drafting: [0, 1, 1, 1]) == 1)
        #expect(sizer.blockSize(drafting: [0, 0, 0, 0]) == 1)
    }

    @Test("recomputes interpolated costs when a timing leaves the median window")
    func rollingCosts() {
        var sizer = SpeculativeBlockSizer(maximumBlockSize: 9)
        func time(_ drafts: Int, _ milliseconds: Int) {
            sizer.record(drafted: drafts, accepted: drafts, duration: .milliseconds(milliseconds))
        }

        for _ in 0 ..< 2 {
            time(0, 10)
            time(2, 6)
            time(4, 12)
            time(8, 21)
        }
        // Three tokens in 6 ms beats five in 12 ms and nine in 21 ms.
        #expect(sizer.blockSize == 3)
        time(2, 30)
        #expect(sizer.blockSize == 3)
        time(2, 30)
        #expect(sizer.blockSize == 9)
        #expect(sizer.blockSize(drafting: [0, 0, 0]) == 4)
    }

    @Test("takes the plain step a round waited for off its time")
    func pricesRoundsWithoutTheStepBefore() {
        var waited = SpeculativeBlockSizer(maximumBlockSize: 9)
        var alone = SpeculativeBlockSizer(maximumBlockSize: 9)
        for _ in 0 ..< 2 {
            waited.record(drafted: 0, accepted: 0, duration: .milliseconds(10))
            alone.record(drafted: 0, accepted: 0, duration: .milliseconds(10))
        }
        for drafted in [1, 1, 8, 8, 8] {
            let drafts = Array(repeating: 0, count: drafted)
            waited.record(
                drafts: drafts, accepted: 1, duration: .milliseconds(26), afterStep: true)
            alone.record(drafts: drafts, accepted: 1, duration: .milliseconds(16))
        }

        let drafts = Array(repeating: 0, count: 8)
        #expect(
            (0 ... 8).map { waited.blockSize(drafting: drafts.prefix($0)) }
                == (0 ... 8).map { alone.blockSize(drafting: drafts.prefix($0)) })
        #expect(waited.blockSize > 1)
    }
}
