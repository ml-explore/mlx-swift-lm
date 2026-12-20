// Copyright © 2026 Apple Inc.

import Foundation
import MLX
@_spi(Testing) import MLXLLM
import MLXNN
import XCTest

@testable import MLXLMCommon

final class LogitBiasProcessorTests: XCTestCase {
    func testBiasAddsToTheTokensAndBans() throws {
        let processor = try XCTUnwrap(LogitBiasProcessor([2: 1.5, 4: -.infinity, 99: 3]))
        // Token 99 is past the vocabulary.
        let biased = processor.process(logits: MLX.zeros([1, 5])).asArray(Float.self)
        XCTAssertEqual(biased, [0, 0, 1.5, 0, -.infinity])
        XCTAssertNil(LogitBiasProcessor([:]))
        XCTAssertNil(LogitBiasProcessor([Int(Int32.max) + 5: 1, -1: 1]))
    }

    /// `+inf` and NaN would make the sampler draw from NaN, so they are ignored.
    func testBiasIgnoresInfiniteAndNaNValues() throws {
        XCTAssertNil(LogitBiasProcessor([1: .infinity, 2: .nan]))
        let processor = try XCTUnwrap(LogitBiasProcessor([1: -.infinity, 2: .infinity]))
        XCTAssertEqual(
            processor.process(logits: MLX.zeros([1, 4])).asArray(Float.self), [0, -.infinity, 0, 0])
    }

    /// A bias too large for float16 stays finite.
    func testALargeBiasOnFloat16LogitsStaysFinite() throws {
        let processor = try XCTUnwrap(LogitBiasProcessor([1: 1e10]))
        let biased = processor.process(logits: MLX.zeros([1, 4], dtype: .float16))
        XCTAssertEqual(biased.dtype, .float32)
        XCTAssertEqual(biased.asArray(Float.self), [0, 1e10, 0, 0])
    }

    func testComponentsAddOnlyABiasThatHasATokenToChange() throws {
        let parameters = GenerateParameters()
        XCTAssertNil(
            GenerationComponents().appendingLogitBias([1: .nan]).logitProcessor(
                parameters: parameters))
        var processor = try XCTUnwrap(
            GenerationComponents().appendingLogitBias([1: 4]).logitProcessor(
                parameters: parameters))
        processor.prompt(MLXArray([Int32(0)]))
        XCTAssertEqual(
            processor.process(logits: MLX.zeros([1, 3])).asArray(Float.self), [0, 4, 0])
    }

    /// The bias is added after the built-in penalties.
    func testBiasRunsAfterThePenalties() throws {
        let parameters = GenerateParameters(temperature: 0, repetitionPenalty: 2)
        var processor = try XCTUnwrap(
            GenerationComponents().appendingLogitBias([1: 1]).logitProcessor(
                parameters: parameters))
        processor.prompt(MLXArray([Int32(1)]))
        // Token 1 is in the prompt: the penalty halves its positive logit, then the bias adds 1.
        let logits = MLXArray([0, 4, 0] as [Float]).reshaped([1, 3])
        XCTAssertEqual(processor.process(logits: logits).asArray(Float.self), [0, 3, 0])
    }

    /// A bias keeps no state, so greedy MTP verification can try drafts on a copy of it, alone or
    /// chained after the penalties.
    func testBiasSupportsDraftReplay() throws {
        XCTAssertTrue(try XCTUnwrap(LogitBiasProcessor([1: 1])).supportsDraftReplay)
        let chained = try XCTUnwrap(
            GenerationComponents().appendingLogitBias([1: 1]).logitProcessor(
                parameters: GenerateParameters(temperature: 0, repetitionPenalty: 2)))
        XCTAssertTrue(chained.supportsDraftReplay)
    }

    // MARK: - Through the iterators

    private func tinyModel(seed: UInt64 = 11) -> Gemma3TextModel {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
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

    /// Under speculative decoding the target applies the bias, so the greedy output matches plain
    /// decoding whatever the draft model proposes.
    func testBiasUnderSpeculativeDecodingMatchesPlainDecoding() throws {
        let model = tinyModel()
        let draft = tinyModel(seed: 12)
        let plain = try generate(model, count: 30)
        let banned = Dictionary(uniqueKeysWithValues: Set(plain).map { ($0, -Float.infinity) })
        let components = GenerationComponents().appendingLogitBias(banned)
        let biased = try generate(model, count: 30, components: components)
        XCTAssertTrue(Set(biased).isDisjoint(with: Set(plain)), "\(plain) \(biased)")
        for numDraftTokens in [1, 3, 4] {
            var iterator = try SpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray([1, 2, 3])), mainModel: model,
                draftModel: draft, parameters: GenerateParameters(maxTokens: 30, temperature: 0),
                numDraftTokens: numDraftTokens, components: components)
            var tokens: [Int] = []
            while let token = iterator.next() { tokens.append(token) }
            XCTAssertEqual(tokens, biased, "numDraftTokens \(numDraftTokens)")
        }
    }
}
