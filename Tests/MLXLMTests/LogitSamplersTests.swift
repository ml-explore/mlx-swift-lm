// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import XCTest

@testable import MLXLMCommon

final class LogitSamplersTests: XCTestCase {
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

    /// Banned tokens never appear in the output.
    func testBannedTokensNeverComeOutOfAGeneration() throws {
        let model = tinyModel()
        let plain = try generate(model, count: 20)
        let banned = Dictionary(uniqueKeysWithValues: Set(plain).map { ($0, -Float.infinity) })
        let again = try generate(model, count: 20, components: .init().appendingLogitBias(banned))
        XCTAssertEqual(again.count, 20)
        XCTAssertTrue(Set(again).isDisjoint(with: Set(plain)), "\(plain) \(again)")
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

