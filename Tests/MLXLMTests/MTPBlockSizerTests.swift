// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXLMCommon

@Suite("MTP block sizer")
struct MTPBlockSizerTests {
    /// A step costs 10 ms; a round costs 12 ms plus 1 ms for each draft.
    private static func roundTime(drafted: Int) -> Duration {
        drafted == 0 ? .milliseconds(10) : .milliseconds(12 + drafted)
    }

    /// Runs `count` rounds on `sizer` and returns the block size of each.
    private static func run(
        _ count: Int, on sizer: inout MTPBlockSizer, keeping kept: (Int) -> Int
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
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(3, on: &sizer) { $0 }

        #expect(blockSizes == [1, 1, 9])
    }

    @Test("keeps the full block while every draft is kept")
    func keepsFullBlock() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { $0 }

        #expect(blockSizes.dropFirst(2).allSatisfy { $0 == 9 })
    }

    @Test("narrows the block when deep drafts are rejected")
    func narrowsBlock() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(40, on: &sizer) { Swift.min($0, 1) }

        #expect(blockSizes.suffix(30).allSatisfy { (2 ... 4).contains($0) })
    }

    @Test("decodes plainly while every draft is rejected, with rare drafting rounds")
    func fallsBackToPlainDecoding() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)

        let blockSizes = Self.run(100, on: &sizer) { _ in 0 }

        #expect(blockSizes.suffix(90).filter { $0 == 1 }.count >= 80)
    }

    @Test("drafts the full block again once drafts are kept after a rejected stretch")
    func returnsToDrafting() throws {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        _ = Self.run(100, on: &sizer) { _ in 0 }

        let blockSizes = Self.run(100, on: &sizer) { $0 }

        let plainSteps = try #require(blockSizes.firstIndex { $0 > 1 })
        #expect(plainSteps < 20)
        #expect(blockSizes.suffix(70).allSatisfy { $0 == 9 })
    }

    @Test("ignores a single stalled round")
    func ignoresStall() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        _ = Self.run(20, on: &sizer) { $0 }
        #expect(sizer.blockSize == 9)

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))

        #expect(sizer.blockSize == 9)
    }

    @Test("does not price a block by its first round alone")
    func ignoresColdFirstRound() {
        var sizer = MTPBlockSizer(maximumBlockSize: 9)
        for _ in 0 ..< 2 {
            sizer.record(drafted: 0, accepted: 0, duration: Self.roundTime(drafted: 0))
        }

        sizer.record(drafted: 8, accepted: 8, duration: .seconds(1))
        let blockSizes = Self.run(10, on: &sizer) { $0 }

        #expect(blockSizes.allSatisfy { $0 == 9 })
    }
}
