// Copyright © 2026 Apple Inc.

import Foundation

/// How ``MTPSpeculativeTokenIterator`` sizes the verification block of each round.
public enum MTPBlockSizing: Sendable, Hashable {
    /// Every round verifies the configured block size.
    case fixed

    /// Every round verifies the block expected to emit tokens fastest, up to the configured block
    /// size. A block of one token is a plain decoding step, so the iterator decodes without drafts
    /// while drafting does not pay.
    ///
    /// The blocks follow measured round times, so two runs can verify different blocks. When the
    /// target's results depend on the number of verified rows, as with quantized weights, the
    /// outputs of two runs can differ. At a nonzero temperature the random draws depend on the
    /// blocks too, so a fixed `seed` does not reproduce the output. The tokens still follow the
    /// target's sampling distribution: each block is chosen before its round draws.
    case adaptive
}

/// Chooses the verification block of each speculative round from what earlier rounds cost and
/// kept.
///
/// A draft of a given kind is kept with about the same probability at every depth, so a round
/// that drafts `k` tokens of one kind emits `1 + a + a² + … + aᵏ` tokens on average. The sizer
/// estimates `a` for each kind from the drafts kept and rejected over about the last 64 emitted
/// tokens, prices each block size by the median of its recent round times, and picks the block
/// with the least expected time per emitted token. A block size needs two round times before it
/// has a price, so a single slow round, such as the first run of cold kernels, cannot price it.
///
/// The sizer is optimistic about what it has not seen. One kept draft of prior evidence makes it
/// draft fully at first, and again after a stretch of plain decoding lets the evidence against
/// drafting fade. A block size it has not timed costs what the timed sizes around it suggest, and
/// nothing when no smaller size is timed, so it times each size it could choose.
///
/// ``MTPSpeculativeTokenIterator`` drafts one kind, the full block. ``PromptLookupTokenIterator``
/// drafts what its index holds, of a kind for each context length, and verifies the fastest
/// prefix of the drafts.
struct SpeculativeBlockSizer {
    /// The share of its weight that earlier evidence loses with each emitted token.
    private static let memory = 1.0 / 64

    /// The number of recent round times that price a block size.
    private static let timedRounds = 3

    /// The number of round times a block size needs before they price it.
    private static let minimumTimedRounds = 2

    /// The drafts of each kind kept and rejected, as faded evidence.
    private var kept: [Double]
    private var rejected: [Double]

    /// Recent round times, indexed by the number of drafted tokens.
    private var roundTimes: [[Duration]]

    /// The expected round time of each draft count.
    private var costs: [Duration]

    init(maximumBlockSize: Int, kinds: Int = 1) {
        precondition(maximumBlockSize >= 2, "a speculative round verifies at least one draft")
        precondition(kinds >= 1)
        kept = Array(repeating: 0, count: kinds)
        rejected = Array(repeating: 0, count: kinds)
        roundTimes = Array(repeating: [], count: maximumBlockSize)
        costs = Array(repeating: .zero, count: maximumBlockSize)
    }

    /// The block size the next round verifies when it drafts the full block of the first kind.
    var blockSize: Int {
        blockSize(drafting: repeatElement(0, count: roundTimes.count - 1))
    }

    /// The block size the next round verifies when it can draft `drafts`, given by kind.
    ///
    /// The block verifies a prefix of `drafts`, and a block size of one is a plain step.
    func blockSize(drafting drafts: some Sequence<Int>) -> Int {
        let totalKept = kept.reduce(0, +)
        let pool = (totalKept + 1) / (totalKept + rejected.reduce(0, +) + 1)
        var expectedTokens = 1.0
        var reach = 1.0
        var fastest = (blockSize: 1, timePerToken: costs[0])
        for (index, kind) in zip(costs.indices.dropFirst(), drafts) {
            reach *= acceptance(of: kind, pool: pool)
            expectedTokens += reach
            let timePerToken = costs[index] / expectedTokens
            if timePerToken < fastest.timePerToken {
                fastest = (index + 1, timePerToken)
            }
        }
        return fastest.blockSize
    }

    /// The probability that a draft of `kind` is kept when every draft before it was.
    ///
    /// All drafts together count one kept draft of prior evidence. Each kind starts from their
    /// estimate, so a kind seen rarely follows what the others showed.
    private func acceptance(of kind: Int, pool: Double) -> Double {
        guard kept.count > 1 else { return pool }
        return (kept[kind] + pool) / (kept[kind] + rejected[kind] + 1)
    }

    /// Records a round of drafts of the first kind.
    mutating func record(drafted: Int, accepted: Int, duration: Duration) {
        record(drafts: repeatElement(0, count: drafted), accepted: accepted, duration: duration)
    }

    /// Records a round.
    ///
    /// - Parameters:
    ///   - drafts: the kind of each draft the round verified, none for a plain decoding step.
    ///   - accepted: the drafts the round kept.
    ///   - duration: the time from the start of the round to its emitted tokens.
    ///   - afterStep: whether the round also waited for a plain step that ran before it. The
    ///     sizer takes the price of a plain step off its time.
    mutating func record(
        drafts: some Collection<Int>, accepted: Int, duration: Duration, afterStep: Bool = false
    ) {
        let fade = pow(1 - Self.memory, Double(accepted + 1))
        for kind in kept.indices {
            kept[kind] *= fade
            rejected[kind] *= fade
        }
        observe(drafts: drafts, accepted: accepted)
        let step = afterStep ? costs[0] : .zero
        let count = drafts.count
        if roundTimes[count].count == Self.timedRounds { roundTimes[count].removeFirst() }
        roundTimes[count].append(Swift.max(duration - step, .zero))
        updateCosts()
    }

    /// Records drafts checked against emitted tokens without a round, as evidence of how often
    /// drafts are kept. The plain steps that emitted the tokens already faded earlier evidence.
    ///
    /// - Parameters:
    ///   - drafts: the kind of each draft.
    ///   - accepted: the drafts the emitted tokens matched before the first that differed.
    mutating func observe(drafts: some Collection<Int>, accepted: Int) {
        for (depth, kind) in drafts.prefix(accepted + 1).enumerated() {
            if depth < accepted { kept[kind] += 1 } else { rejected[kind] += 1 }
        }
    }

    /// Interpolate between consecutive timed sizes in one pass. Before the first, costs stay zero.
    private mutating func updateCosts() {
        var previous: Int?
        for index in roundTimes.indices {
            guard let cost = Self.median(of: roundTimes[index]) else { continue }
            if let previous {
                let lower = costs[previous]
                for i in (previous + 1) ..< index {
                    let share = Double(i - previous) / Double(index - previous)
                    costs[i] = lower + (cost - lower) * share
                }
            }
            costs[index] = cost
            previous = index
        }
        if let previous {
            for i in (previous + 1) ..< costs.count { costs[i] = costs[previous] }
        }
    }

    /// The lower median of up to three samples, so one stalled round does not set the price.
    private static func median(of durations: [Duration]) -> Duration? {
        guard durations.count >= minimumTimedRounds else { return nil }
        let low = min(durations[0], durations[1])
        guard durations.count == 3 else { return low }
        return max(low, min(max(durations[0], durations[1]), durations[2]))
    }
}
