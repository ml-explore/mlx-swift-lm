// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import XCTest

@testable import MLXLMCommon

final class LogitSamplersTests: XCTestCase {

    // MARK: - DRY

    /// After `a b c c b c y a b c`, `c` extends `a b c`, `y` extends `b c` and `b` extends `c`.
    /// Only repeats of two or more tokens are penalized.
    func testDRYPenalizesTheTokensThatWouldContinueARepeat() {
        let (a, b, c, y) = (1, 2, 3, 4)
        let penalties = DRYProcessor.penalties(
            tokens: [a, b, c, c, b, c, y, a, b, c], settings: .init(multiplier: 0.8), breakers: [])
        XCTAssertEqual(penalties.count, 2)
        XCTAssertEqual(penalties[c] ?? 0, 0.8 * 1.75, accuracy: 1e-6)
        XCTAssertEqual(penalties[y] ?? 0, 0.8, accuracy: 1e-6)
        XCTAssertNil(penalties[b])
    }

    /// A breaker shortens the repeat that `y` would extend from `\n a b c` to `a b c`.
    func testDRYStopsAtASequenceBreaker() {
        let (a, b, c, x, y, newline) = (1, 2, 3, 5, 4, 9)
        let tokens = [x, newline, a, b, c, y, newline, a, b, c]
        let settings = DRYProcessor.Settings(multiplier: 0.8)
        let without = DRYProcessor.penalties(tokens: tokens, settings: settings, breakers: [])
        XCTAssertEqual(without[y] ?? 0, 0.8 * 1.75 * 1.75, accuracy: 1e-6)
        let with = DRYProcessor.penalties(tokens: tokens, settings: settings, breakers: [newline])
        XCTAssertEqual(with[y] ?? 0, 0.8 * 1.75, accuracy: 1e-6)
    }

    /// The penalty grows with the repeat and stays finite.
    func testDRYGrowsWithTheRepeatAndStaysFinite() {
        let tokens = Array(repeating: [1, 2, 3, 4, 5], count: 200).flatMap { $0 }
        let penalties = DRYProcessor.penalties(
            tokens: tokens, settings: .init(multiplier: 1), breakers: [])
        XCTAssertEqual(Array(penalties.keys), [1])
        XCTAssertTrue(penalties[1]!.isFinite && penalties[1]! > 1e30)
    }

    /// Compares the linear search with a direct search on random sequences.
    func testDRYMatchesTheSlowSearchOnRandomSequences() {
        func slow(_ tokens: [Int], _ settings: DRYProcessor.Settings, _ breakers: Set<Int>)
            -> [Int: Float]
        {
            let n = tokens.count
            guard n > settings.allowedLength else { return [:] }
            let limit = (0 ..< n).first { breakers.contains(tokens[n - 1 - $0]) } ?? n
            guard limit >= settings.allowedLength else { return [:] }
            var longest: [Int: Int] = [:]
            for end in 0 ..< (n - 1) {
                var length = 0
                while length <= end, tokens[end - length] == tokens[n - 1 - length] { length += 1 }
                length = min(length, limit)
                guard length >= settings.allowedLength else { continue }
                longest[tokens[end + 1]] = max(longest[tokens[end + 1]] ?? 0, length)
            }
            if settings.allowedLength == 0 { longest[tokens[0]] = longest[tokens[0]] ?? 0 }
            var penalties: [Int: Float] = [:]
            for (token, length) in longest where !breakers.contains(token) {
                penalties[token] =
                    settings.multiplier
                    * pow(settings.base, Float(length - settings.allowedLength))
            }
            return penalties
        }
        var random = SplitMix64(seed: 2026)
        func draw(_ below: Int) -> Int { Int(random.next() % UInt64(below)) }
        for _ in 0 ..< 1000 {
            var settings = DRYProcessor.Settings(multiplier: 0.8)
            settings.allowedLength = draw(4)
            let alphabet = 2 + draw(4)
            let tokens = (0 ..< (1 + draw(60))).map { _ in draw(alphabet) }
            let breakers: Set<Int> = draw(2) == 0 ? [] : [draw(alphabet)]
            let fast = DRYProcessor.penalties(
                tokens: tokens, settings: settings, breakers: breakers)
            let reference = slow(tokens, settings, breakers)
            XCTAssertEqual(Set(fast.keys), Set(reference.keys), "\(tokens) \(breakers)")
            for (token, penalty) in reference {
                XCTAssertEqual(fast[token] ?? -1, penalty, accuracy: 1e-4 * penalty, "\(tokens)")
            }
        }
    }

    func testDRYTakesItsPenaltiesOffTheLogits() throws {
        var processor = try XCTUnwrap(
            DRYProcessor(.init(multiplier: 0.5), contextSize: 100, breakerTokens: []))
        processor.prompt(MLXArray([1, 2, 3, 1, 2].map(Int32.init)))
        processor.didSample(token: MLXArray([Int32(3)]))
        // `1 2 3` came before, followed by `1`.
        let logits = processor.process(logits: MLX.zeros([1, 6])).asArray(Float.self)
        XCTAssertEqual(logits[1], -0.5 * 1.75, accuracy: 1e-6)
        XCTAssertEqual(
            logits.enumerated().filter { $0.offset != 1 }.map(\.element), [0, 0, 0, 0, 0])
    }

    /// Speculative decoding verifies on a copy, which must not change the original.
    func testACopyOfDRYKeepsItsOwnHistory() throws {
        var original = try XCTUnwrap(
            DRYProcessor(.init(multiplier: 0.5), contextSize: 100, breakerTokens: []))
        original.prompt(MLXArray([1, 2, 3, 1, 2].map(Int32.init)))
        var copy = original.copy()
        copy.didSample(token: MLXArray([Int32(5)]))
        _ = copy.process(logits: MLX.zeros([1, 6]))
        original.didSample(token: MLXArray([Int32(3)]))
        _ = original.process(logits: MLX.zeros([1, 6]))
        XCTAssertEqual(original.history.tokens, [1, 2, 3, 1, 2, 3])
        XCTAssertEqual(copy.history.tokens, [1, 2, 3, 1, 2, 5])
    }

    /// A plain copy of the value gets its own history too.
    func testAnAssignedDRYKeepsItsOwnHistory() throws {
        var original = try XCTUnwrap(
            DRYProcessor(.init(multiplier: 0.5), contextSize: 100, breakerTokens: []))
        original.prompt(MLXArray([1, 2, 3, 1, 2].map(Int32.init)))
        var assigned = original
        assigned.didSample(token: MLXArray([Int32(3)]))
        _ = assigned.process(logits: MLX.zeros([1, 6]))
        XCTAssertEqual(original.history.tokens, [1, 2, 3, 1, 2])
        XCTAssertEqual(assigned.history.tokens, [1, 2, 3, 1, 2, 3])
    }

    /// A step that sampled nothing adds no token; reading it used to trap in `process`.
    func testAnEmptySampledTokenAddsNothingToTheHistory() throws {
        var dry = try XCTUnwrap(
            DRYProcessor(.init(multiplier: 0.5), contextSize: 100, breakerTokens: []))
        dry.prompt(MLXArray([1, 2].map(Int32.init)))
        dry.didSample(token: MLXArray([Int32]()))
        dry.didSample(token: MLXArray([Int32(3)]))
        _ = dry.process(logits: MLX.zeros([1, 6]))
        XCTAssertEqual(dry.history.tokens, [1, 2, 3])
    }

    /// Speculative decoding processes only copies; each copy reads the original's tokens once,
    /// so the tokens still to read stay bounded however long the generation runs.
    func testCopiesReadTheOriginalsSampledTokens() throws {
        var original = try XCTUnwrap(
            DRYProcessor(.init(multiplier: 0.5), contextSize: 100, breakerTokens: []))
        original.prompt(MLXArray([Int32(1)]))
        for i in 0 ..< 50 {
            original.didSample(token: MLXArray([Int32(i % 7)]))
            var copy = original.copy()
            _ = copy.process(logits: MLX.zeros([1, 8]))
            XCTAssertTrue(original.history.unread.isEmpty)
        }
        XCTAssertEqual(original.history.tokens, [1] + (0 ..< 50).map { $0 % 7 })
    }

    /// With the full prompt given up front, a partial prompt from a cached generation is ignored.
    func testDRYKeepsTheWholePromptWhenTheLoopHandsOnlyItsTail() throws {
        var processor = try XCTUnwrap(
            DRYProcessor(
                .init(multiplier: 0.5), contextSize: 100, breakerTokens: [],
                prompt: [1, 2, 3, 1, 2]))
        processor.prompt(MLXArray([Int32(2)]))
        processor.didSample(token: MLXArray([Int32(3)]))
        let logits = processor.process(logits: MLX.zeros([1, 6])).asArray(Float.self)
        XCTAssertEqual(processor.history.tokens, [1, 2, 3, 1, 2, 3])
        XCTAssertEqual(logits[1], -0.5 * 1.75, accuracy: 1e-6)
    }

    func testDRYWindowIsCappedByTheContext() throws {
        var settings = DRYProcessor.Settings(multiplier: 0.5)
        settings.window = 2_000_000_000
        let processor = try XCTUnwrap(
            DRYProcessor(settings, contextSize: 4, breakerTokens: [], prompt: [1, 2, 3, 4, 5, 6]))
        XCTAssertEqual(processor.window, 4)
        XCTAssertEqual(processor.history.tokens, [3, 4, 5, 6])
    }

    /// Ids past the vocabulary are never written to.
    func testDRYLeavesOutIdsPastTheVocabulary() throws {
        let processor = try XCTUnwrap(
            DRYProcessor(
                .init(multiplier: 0.5), contextSize: 100, breakerTokens: [],
                prompt: [1, 2, 9, 1, 2, 9, 1, 2]))
        // `9` would extend the repeat, but there are only four logits.
        XCTAssertEqual(
            processor.process(logits: MLX.zeros([1, 4])).asArray(Float.self), [0, 0, 0, 0])
    }

    func testABreakerIsATokenWhoseTextHoldsOne() {
        let tokenizer = WordTokenizer(words: ["a", "b", "\n", "x\ny", ": ", "**", "\r\n"])
        func breakers(_ strings: [String]) -> [Int] {
            let lookup = DRYProcessor.BreakerLookup(breakers: strings, tokenizer: tokenizer)
            return (0 ..< 7).filter(lookup.contains)
        }
        // "\r\n" is one Character, but it holds the newline.
        XCTAssertEqual(breakers(["\n"]), [2, 3, 6])
        XCTAssertEqual(breakers([":", "*"]), [4, 5])
        XCTAssertEqual(breakers(["zz", ""]), [])
    }

    /// No token holds "ab" when it is two tokens, so its last token ends a repeat.
    func testABreakerOfSeveralTokensEndsARepeat() throws {
        let tokenizer = CharacterTokenizer(characters: Array("_abcdeX"))
        var processor = try XCTUnwrap(
            DRYProcessor(
                .init(multiplier: 0.8, breakers: ["ab"]), tokenizer: tokenizer, contextSize: 100))
        // e a b c d X e a b c d: X followed "e a b c d" before.
        processor.prompt(MLXArray([5, 1, 2, 3, 4, 6, 5, 1, 2, 3, 4].map(Int32.init)))
        let logits = processor.process(logits: MLX.zeros([1, 8])).asArray(Float.self)
        // The repeat that X would continue starts after "b": "c d", two tokens.
        XCTAssertEqual(logits[6], -0.8, accuracy: 1e-5)
    }

    func testDRYWithANegativeContextSizeKeepsNoHistory() throws {
        let processor = try XCTUnwrap(
            DRYProcessor(
                .init(multiplier: 0.5), contextSize: -1, breakerTokens: [], prompt: [1, 2, 1]))
        XCTAssertEqual(
            processor.process(logits: MLX.zeros([1, 4])).asArray(Float.self), [0, 0, 0, 0])
    }

    /// Every token that ends generation is protected, not only the tokenizer's own.
    func testXTCSpecialTokensIncludeEveryStopToken() {
        let tokenizer = WordTokenizer(words: ["a", "\n", "<eot>", "<end>"], eosToken: "<end>")
        let configuration = ModelConfiguration(
            id: "xtc", extraEOSTokens: ["<eot>"], eosTokenIds: [0])
        XCTAssertEqual(
            Set(XTCProcessor.specialTokens(of: tokenizer, configuration: configuration)),
            [0, 1, 2, 3])
    }

    func testXTCKeepsTheShapeOfLogitsWithSeveralLeadingAxes() throws {
        let row = log(MLXArray([0.5, 0.3, 0.15, 0.05] as [Float])).reshaped(1, 1, 4)
        let filtered = try XTCProcessor(probability: 1, threshold: 0.1, seed: 7)
            .process(logits: row * MLXArray.ones([2, 3, 4]))
        XCTAssertEqual(filtered.shape, [2, 3, 4])
        XCTAssertEqual(filtered[1, 2].asArray(Float.self)[0], -.infinity)
    }

    func testXTCIgnoresSpecialTokensPastTheLogits() throws {
        let logits = MLXArray([Float(3), 2, 0, -1]).reshaped(1, 4)
        let plain = try XTCProcessor(probability: 1, threshold: 0.1, seed: 7)
        let withFarToken = try XTCProcessor(
            probability: 1, threshold: 0.1, specialTokens: [1_000], seed: 7)
        XCTAssertEqual(
            withFarToken.process(logits: logits).asArray(Float.self),
            plain.process(logits: logits).asArray(Float.self))
    }

    /// A negative multiplier would reward repeats and could reach `+inf`, so it turns DRY off; a
    /// negative allowed length counts as zero.
    func testDRYSettingsOutOfRange() {
        XCTAssertFalse(DRYProcessor.Settings(multiplier: -1).isOn)
        let tokens = [1, 2, 3, 1, 2]
        XCTAssertEqual(
            DRYProcessor.penalties(
                tokens: tokens, settings: .init(multiplier: 1, allowedLength: -5), breakers: []),
            DRYProcessor.penalties(
                tokens: tokens, settings: .init(multiplier: 1, allowedLength: 0), breakers: []))
    }

    /// With an allowed length of zero, every token seen before is penalized, the first one too.
    func testDRYWithZeroAllowedLengthPenalizesSingleTokens() {
        let penalties = DRYProcessor.penalties(
            tokens: [1, 2, 3], settings: .init(multiplier: 1, allowedLength: 0), breakers: [])
        XCTAssertEqual(penalties, [1: 1, 2: 1, 3: 1])
    }

    /// The penalty stays finite however the multiplier and base combine on a long repeat.
    func testDRYPenaltyStaysFinite() {
        let tokens = Array(repeating: [1, 2, 3, 4, 5], count: 200).flatMap { $0 }
        for (base, multiplier) in [(Float(2), Float(1)), (1.75, 2), (1.75, 1e30), (100, 1)] {
            let penalties = DRYProcessor.penalties(
                tokens: tokens, settings: .init(multiplier: multiplier, base: base, window: -1),
                breakers: [])
            XCTAssertEqual(
                penalties[1], Float.greatestFiniteMagnitude,
                "base \(base), multiplier \(multiplier)")
        }
    }

    func testSettingsDefaults() {
        let settings = DRYProcessor.Settings(multiplier: 0.8)
        XCTAssertEqual(settings.base, 1.75)
        XCTAssertEqual(settings.allowedLength, 2)
        XCTAssertEqual(settings.window, 64)
        XCTAssertEqual(settings.breakers, ["\n", ":", "\"", "*"])
        XCTAssertTrue(settings.isOn)
        XCTAssertFalse(DRYProcessor.Settings(multiplier: 0.8, base: 0.5).isOn)
        XCTAssertFalse(DRYProcessor.Settings(multiplier: 0.8, window: 0).isOn)
    }

    /// Missing values decode to their defaults.
    func testSettingsDecodeWithDefaults() throws {
        let decoded = try JSONDecoder().decode(
            DRYProcessor.Settings.self, from: Data(#"{"multiplier": 0.8, "window": -1}"#.utf8))
        XCTAssertEqual(decoded, DRYProcessor.Settings(multiplier: 0.8, window: -1))
        let full = DRYProcessor.Settings(
            multiplier: 1, base: 2, allowedLength: 3, window: 16, breakers: ["\n"])
        let roundTrip = try JSONDecoder().decode(
            DRYProcessor.Settings.self, from: JSONEncoder().encode(full))
        XCTAssertEqual(roundTrip, full)
        XCTAssertThrowsError(
            try JSONDecoder().decode(DRYProcessor.Settings.self, from: Data(#"{"base": 2}"#.utf8)))
    }

    // MARK: - Logit bias

    func testLogitBiasAddsToTheTokensAndBans() throws {
        let processor = try XCTUnwrap(LogitBiasProcessor([2: 1.5, 4: -.infinity, 99: 3]))
        // Token 99 is past the vocabulary.
        let biased = processor.process(logits: MLX.zeros([1, 5])).asArray(Float.self)
        XCTAssertEqual(biased, [0, 0, 1.5, 0, -.infinity])
        XCTAssertNil(LogitBiasProcessor([:]))
        XCTAssertNil(LogitBiasProcessor([Int(Int32.max) + 5: 1, -1: 1]))
    }

    /// Every token of a string gets its bias, and biases for the same token add up.
    func testLogitBiasByString() throws {
        let tokenizer = WordTokenizer(words: ["a", "b", "c"])
        let components = GenerationComponents()
            .appendingLogitBias(["a": -1, "b": -.infinity, "zz": 5], tokenizer: tokenizer)
            .appendingLogitBias(["a": -2], tokenizer: tokenizer)
        var processor = try XCTUnwrap(components.logitProcessor(parameters: GenerateParameters()))
        processor.prompt(MLXArray([Int32(0)]))
        XCTAssertEqual(
            processor.process(logits: MLX.zeros([1, 3])).asArray(Float.self), [-3, -.infinity, 0])
        let nothing = GenerationComponents().appendingLogitBias(["zz": 1], tokenizer: tokenizer)
        XCTAssertNil(nothing.logitProcessor(parameters: GenerateParameters()))
    }

    /// `+inf` and NaN would make the sampler draw from NaN, so they are ignored.
    func testLogitBiasIgnoresInfiniteAndNaNValues() {
        XCTAssertNil(LogitBiasProcessor([1: .infinity, 2: .nan]))
        XCTAssertEqual(
            LogitBiasProcessor.validEntries([1: -.infinity, 2: .infinity]).map(\.id), [1])
    }

    /// A bias too large for float16 stays finite.
    func testALargeBiasOnFloat16LogitsStaysFinite() throws {
        let processor = try XCTUnwrap(LogitBiasProcessor([1: 1e10]))
        let biased = processor.process(logits: MLX.zeros([1, 4], dtype: .float16))
        XCTAssertEqual(biased.dtype, .float32)
        XCTAssertEqual(biased.asArray(Float.self), [0, 1e10, 0, 0])
    }

    // MARK: - Top-n-sigma

    /// Logits 0, 1, 2, 3 and 10 have a mean of 3.2 and a deviation of about 3.54.
    func testTopNSigmaKeepsWhatIsCloseToTheBest() throws {
        let logits = MLXArray([0, 1, 2, 3, 10] as [Float]).reshaped(1, 5)
        let one = try XCTUnwrap(TopNSigmaProcessor(1)).process(logits: logits)
        XCTAssertEqual(
            one.asArray(Float.self), [-.infinity, -.infinity, -.infinity, -.infinity, 10])
        let three = try XCTUnwrap(TopNSigmaProcessor(3)).process(logits: logits)
        XCTAssertEqual(three.asArray(Float.self), [0, 1, 2, 3, 10])
        XCTAssertNil(TopNSigmaProcessor(-1))
    }

    /// Banned tokens don't count toward the mean and deviation.
    func testTopNSigmaIgnoresBannedTokens() throws {
        let logits = MLXArray([0, 10, -Float.infinity] as [Float]).reshaped(1, 3)
        let filtered = try XCTUnwrap(TopNSigmaProcessor(0.5)).process(logits: logits)
        XCTAssertEqual(filtered.asArray(Float.self), [-.infinity, 10, -.infinity])
    }

    // MARK: - XTC

    /// Of the three tokens above 0.1, the two most likely are removed.
    func testXTCTakesOutTheTopChoicesButTheLeastOfThem() throws {
        let logits = log(MLXArray([0.5, 0.3, 0.15, 0.05] as [Float])).reshaped(1, 4)
        let filtered = try XTCProcessor(probability: 1, threshold: 0.1, seed: 7)
            .process(logits: logits).asArray(Float.self)
        XCTAssertEqual(filtered[0], -.infinity)
        XCTAssertEqual(filtered[1], -.infinity)
        XCTAssertTrue(filtered[2].isFinite && filtered[3].isFinite)
    }

    func testXTCNeverRemovesSpecialTokens() throws {
        let logits = log(MLXArray([0.5, 0.3, 0.15, 0.05] as [Float])).reshaped(1, 4)
        let filtered = try XTCProcessor(probability: 1, threshold: 0.1, specialTokens: [0], seed: 7)
            .process(logits: logits).asArray(Float.self)
        XCTAssertTrue(filtered[0].isFinite)
        XCTAssertEqual(filtered[1], -.infinity)
        XCTAssertTrue(filtered[2].isFinite)
    }

    func testXTCSpecialTokensAreNewlineAndEndOfText() {
        let tokenizer = WordTokenizer(words: ["a", "\n", "</s>"], eosToken: "</s>")
        XCTAssertEqual(XTCProcessor.specialTokens(of: tokenizer), [1, 2])
    }

    /// A zero threshold still leaves one token that can be drawn.
    func testXTCWithAZeroThresholdKeepsADrawableToken() throws {
        let logits = MLXArray([2, 1, 0, -Float.infinity] as [Float]).reshaped(1, 4)
        let filtered = try XTCProcessor(probability: 1, threshold: 0, seed: 1)
            .process(logits: logits).asArray(Float.self)
        XCTAssertEqual(filtered, [-.infinity, -.infinity, 0, -.infinity])
    }

    func testXTCRejectsSettingsOutOfRange() {
        XCTAssertThrowsError(try XTCProcessor(probability: 1.5)) {
            XCTAssertEqual($0 as? LogitSamplerError, .invalidXTCProbability(1.5))
        }
        XCTAssertThrowsError(try XTCProcessor(probability: 1, threshold: 0.6)) {
            XCTAssertEqual($0 as? LogitSamplerError, .invalidXTCThreshold(0.6))
        }
        XCTAssertThrowsError(try GenerationComponents().appendingXTC(probability: -1))
    }

    /// The same seed makes the same choices; a probability of 0 changes nothing.
    func testXTCChancesFollowTheSeed() throws {
        let logits = log(MLXArray([0.5, 0.3, 0.15, 0.05] as [Float])).reshaped(1, 4)
        func run(seed: UInt64, probability: Float) throws -> [Bool] {
            var processor = try XTCProcessor(probability: probability, seed: seed)
            var removed: [Bool] = []
            for _ in 0 ..< 32 {
                removed.append(
                    processor.process(logits: logits).asArray(Float.self)[0] == -.infinity)
                processor.didSample(token: MLXArray([Int32(0)]))
            }
            return removed
        }
        let first = try run(seed: 42, probability: 0.5)
        XCTAssertEqual(try run(seed: 42, probability: 0.5), first)
        XCTAssertTrue(first.contains(true) && first.contains(false))
        XCTAssertFalse(try run(seed: 42, probability: 0).contains(true))
    }

    /// Without a seed, each generation from the same components draws its own chances.
    func testXTCWithoutASeedDrawsNewChancesForEachGeneration() throws {
        let components = try GenerationComponents().appendingXTC(probability: 0.5)
        let logits = log(MLXArray([0.5, 0.3, 0.15, 0.05] as [Float])).reshaped(1, 4)
        func run() throws -> [Bool] {
            var processor = try XCTUnwrap(
                components.logitProcessor(parameters: GenerateParameters()))
            var removed: [Bool] = []
            for _ in 0 ..< 64 {
                removed.append(
                    processor.process(logits: logits).asArray(Float.self)[0] == -.infinity)
                processor.didSample(token: MLXArray([Int32(0)]))
            }
            return removed
        }
        XCTAssertNotEqual(try run(), try run())
    }

    /// A ban and an ignored `+inf` or NaN on one token must not add up to NaN and drop the entry.
    func testStringBiasesIgnoreInvalidValuesBeforeAddingThem() throws {
        func biased(_ bias: [String: Float]) throws -> [Float] {
            let components = GenerationComponents().appendingLogitBias(
                bias, tokenizer: MergingTokenizer())
            var processor = try XCTUnwrap(
                components.logitProcessor(parameters: GenerateParameters()))
            processor.prompt(MLXArray([Int32(1)]))
            return processor.process(logits: MLX.zeros([1, 2])).asArray(Float.self)
        }
        XCTAssertEqual(try biased(["a": -.infinity, "b": .infinity]), [-.infinity, 0])
        XCTAssertEqual(try biased(["a": 1, "b": .nan]), [1, 0])
    }

    /// Top-n-sigma measures the tokens the model can emit, so a suppressed token can't leave
    /// every other token below the cutoff.
    func testTopNSigmaIgnoresSuppressedTokens() throws {
        let model = SuppressingModel(suppressedTokenIds: [0])
        let components = GenerationComponents().appendingTopNSigma(1)
        var processor = try XCTUnwrap(
            components.logitProcessor(parameters: GenerateParameters(), model: model))
        processor.prompt(MLXArray([Int32(1)]))
        let logits = processor.process(logits: MLXArray([10, 0, 0] as [Float]).reshaped(1, 3))
        XCTAssertEqual(logits.asArray(Float.self), [-.infinity, 0, 0])
    }

    // MARK: - Through TokenIterator

    private func tinyModel() -> Gemma3TextModel {
        withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = Gemma3TextModel(.tinyConfiguration(vocabularySize: 100))
            eval(model)
            return model
        }
    }

    private func generate(
        _ model: Gemma3TextModel, count: Int, components: GenerationComponents = .init()
    ) throws -> [Int] {
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray([1, 2, 3])), model: model,
            parameters: GenerateParameters(maxTokens: count, temperature: 0),
            components: components)
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        return tokens
    }

    private func repeatedTrigrams(_ tokens: [Int]) -> Int {
        let trigrams = (0 ..< max(0, tokens.count - 2)).map { tokens[$0 ..< $0 + 3].map { $0 } }
        return trigrams.count - Set(trigrams).count
    }

    /// Banned tokens never appear in the output.
    func testBannedTokensNeverComeOutOfAGeneration() throws {
        let model = tinyModel()
        let plain = try generate(model, count: 20)
        let banned = Dictionary(uniqueKeysWithValues: Set(plain).map { ($0, -Float.infinity) })
        let again = try generate(model, count: 20, components: .init().appendingLogitBias(banned))
        XCTAssertEqual(again.count, 20)
        XCTAssertTrue(Set(again).isDisjoint(with: Set(plain)), "\(plain) \(again)")
    }

    /// A random model loops under greedy decoding; a strong DRY penalty breaks the loop.
    func testDRYKeepsAGreedyGenerationOutOfLoops() throws {
        let model = tinyModel()
        let plain = try generate(model, count: 60)
        XCTAssertGreaterThan(
            repeatedTrigrams(plain), 10, "the plain generation should loop: \(plain)")
        var settings = DRYProcessor.Settings(multiplier: 100)
        settings.window = -1
        let dry = try generate(
            model, count: 60,
            components: .init().appendingDRY(
                settings, tokenizer: WordTokenizer(words: (0 ..< 100).map { "w\($0)" }),
                prompt: [1, 2, 3]))
        XCTAssertEqual(dry.count, 60)
        XCTAssertEqual(repeatedTrigrams(dry), 0, "\(dry)")
    }

    /// Under speculative decoding, DRY sees the same tokens as in plain decoding, so a draft
    /// model that proposes other tokens leaves the greedy output unchanged.
    func testDRYUnderSpeculativeDecodingMatchesPlainDecoding() throws {
        let model = tinyModel()
        let draft = withRandomState(MLXRandom.RandomState(seed: 12)) {
            let model = Gemma3TextModel(.tinyConfiguration(vocabularySize: 100))
            eval(model)
            return model
        }
        let components = GenerationComponents().appendingDRY(
            .init(multiplier: 3), tokenizer: WordTokenizer(words: (0 ..< 100).map { "w\($0)" }),
            prompt: [1, 2, 3])
        let plain = try generate(model, count: 60, components: components)
        XCTAssertNotEqual(plain, try generate(model, count: 60), "DRY should change the output")
        for numDraftTokens in [1, 3, 4] {
            var iterator = try SpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray([1, 2, 3])), mainModel: model,
                draftModel: draft, parameters: GenerateParameters(maxTokens: 60, temperature: 0),
                numDraftTokens: numDraftTokens, components: components)
            var tokens: [Int] = []
            while let token = iterator.next() { tokens.append(token) }
            XCTAssertEqual(tokens, plain, "numDraftTokens \(numDraftTokens)")
        }
    }

    /// Two vocabularies that differ only where a sample of their tokens wouldn't look each find
    /// their own breaker.
    func testEachTokenizerFindsItsOwnBreakers() {
        var first = (0 ..< 64).map { "w\($0)" }
        var second = first
        first[1] = "\n"
        second[3] = "\n"
        for (words, breaker) in [(first, 1), (second, 3)] {
            let lookup = DRYProcessor.BreakerLookup(
                breakers: ["\n"], tokenizer: WordTokenizer(words: words))
            XCTAssertEqual((0 ..< 64).filter(lookup.contains), [breaker])
        }
    }

    func testDRYFromATokenizerPenalizesARepeat() throws {
        let tokenizer = WordTokenizer(words: ["a", "b", "c", "\n"])
        let components = GenerationComponents()
            .appendingDRY(.init(multiplier: 0.5), tokenizer: tokenizer, prompt: [0, 1, 2, 0, 1])
        var processor = try XCTUnwrap(components.logitProcessor(parameters: GenerateParameters()))
        processor.prompt(MLXArray([Int32(1)]))
        processor.didSample(token: MLXArray([Int32(2)]))
        // `a b c` came before, followed by `a`.
        let logits = processor.process(logits: MLX.zeros([1, 4])).asArray(Float.self)
        XCTAssertEqual(logits[0], -0.5 * 1.75, accuracy: 1e-6)
    }

    // MARK: - Generation components

    /// Samplers that are off add nothing; the rest run in the order they were added.
    func testComponentsAddOnlyTheSamplersThatAreOn() throws {
        let off = try GenerationComponents()
            .appendingLogitBias([:])
            .appendingDRY(.init(multiplier: 0), tokenizer: WordTokenizer(words: []))
            .appendingXTC(probability: 0)
            .appendingTopNSigma(-1)
        XCTAssertNil(off.logitProcessor(parameters: GenerateParameters()))

        let on = GenerationComponents()
            .appendingLogitBias([0: -.infinity])
            .appendingTopNSigma(1)
        var processor = try XCTUnwrap(on.logitProcessor(parameters: GenerateParameters()))
        processor.prompt(MLXArray([Int32(1)]))
        // The ban runs first, so token 0 doesn't count toward the deviation. With top-n-sigma
        // first, the cutoff would remove token 4 too.
        let logits = MLXArray([20, 0, 1, 2, 10] as [Float]).reshaped(1, 5)
        XCTAssertEqual(
            processor.process(logits: logits).asArray(Float.self),
            [-.infinity, -.infinity, -.infinity, -.infinity, 10])
    }
}

/// A tokenizer with one token per word.
private struct WordTokenizer: Tokenizer {
    let words: [String]
    var eosToken: String? = nil

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        words.firstIndex(of: text).map { [$0] } ?? []
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { words.indices.contains($0) ? words[$0] : "" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { words.firstIndex(of: token) }

    func convertIdToToken(_ id: Int) -> String? { words.indices.contains(id) ? words[id] : nil }

    var bosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// A tokenizer with one token per character.
private struct CharacterTokenizer: Tokenizer {
    let characters: [Character]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.compactMap { characters.firstIndex(of: $0) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(tokenIds.compactMap { characters.indices.contains($0) ? characters[$0] : nil })
    }

    func convertTokenToId(_ token: String) -> Int? {
        token.first.flatMap { characters.firstIndex(of: $0) }
    }

    func convertIdToToken(_ id: Int) -> String? {
        characters.indices.contains(id) ? String(characters[id]) : nil
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// A small seeded generator for random test sequences.
private struct SplitMix64 {
    var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Encodes every text as token 0, so biases of different strings meet on one token.
private struct MergingTokenizer: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [0] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { 0 }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// A model that only declares suppressed tokens.
private final class SuppressingModel: Module, LanguageModel, KVCacheDimensionProvider,
    SuppressedTokensProviding
{
    var kvHeads: [Int] { [1] }
    var kvCacheStart: KVCacheStart { .deferred }
    var suppressedTokenIds: Set<Int>

    init(suppressedTokenIds: Set<Int>) {
        self.suppressedTokenIds = suppressedTokenIds
        super.init()
    }

    func prepare(
        _ input: LMInput, cache _: [KVCache], state _: LMOutput.State?,
        prefill _: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        MLXArray.zeros([1, inputs.dim(-1), 3])
    }
}
