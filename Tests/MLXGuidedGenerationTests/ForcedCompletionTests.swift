// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXGuidedGeneration

// MARK: - Loop Regression Fixtures

/// Byte-level tokenizer: token id = byte value, 255 = EOS.
private struct ForcedCompletionByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(bytes: tokenIds.filter { $0 != 255 }.map(UInt8.init), encoding: .utf8) ?? ""
    }
    func convertTokenToId(_ token: String) -> Int? {
        if token == "<eos>" { return 255 }
        return token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
    }
    func convertIdToToken(_ id: Int) -> String? {
        if id == 255 { return "<eos>" }
        return id >= 0 && id < 255 ? String(UnicodeScalar(UInt8(id))) : nil
    }
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

private struct ForcedCompletionUnusedProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        fatalError("the test supplies the prepared input")
    }
}

/// Stub model that returns fixed per-token logits at every decoding step.
private final class FixedLogitsModel: Module, LanguageModel {
    let row: [Float]

    init(logitsByByte: [Int: Float]) {
        var row = [Float](repeating: 0.0, count: 256)
        // Deprioritize JSON whitespace so greedy tie-breaking prefers ":" over "\t".
        for ws in [" ", "\t", "\n", "\r"] {
            row[Int(Character(ws).asciiValue!)] = -5.0
        }
        row[Int(Character(":").asciiValue!)] = 10.0
        for (id, value) in logitsByByte {
            row[id] = value
        }
        self.row = row
        super.init()
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [] }

    func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let count = input.tokens.size
        let rows = Array(repeating: row, count: count).flatMap { $0 }
        return LMOutput(logits: MLXArray(rows).reshaped(1, count, 256))
    }
}

/// Forced-completion sampling tests for ``GuidedGenerationLoop/applyMaskAndSample``.
@Suite
struct ForcedCompletionSamplingTests {

    @Test("Closing bias overrides model logit, selecting quote over continuation token")
    func closingBiasSelectsQuoteOverContinuation() {
        // 'A' (65) has higher raw logit than '"' (34),
        // but closing bias on '"' should flip the result.
        var floats = [Float](repeating: 0.0, count: 256)
        floats[65] = 20.0  // 'A' continuation token, high logit
        floats[34] = 1.0  // '"' closing token, low logit
        let logits = MLXArray(floats)

        // Mask allowing both tokens
        var maskWords = [UInt32](repeating: 0, count: 256 / 32)
        maskWords[65 / 32] |= (1 << (65 % 32))
        maskWords[34 / 32] |= (1 << (34 % 32))

        // Closing bias: +100 on '"'
        var biasFloats = [Float](repeating: 0.0, count: 256)
        biasFloats[34] = 100.0
        let closingBias = MLXArray(biasFloats)

        let maskArray = maskWords.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }
        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...],
            maskArray: maskArray,
            closingBias: closingBias)
        #expect(result == 34)  // " wins due to bias despite lower model logit
    }

    @Test("Closing bias has no effect when biased tokens are masked out by grammar")
    func closingBiasIgnoredWhenTokensMaskedOut() {
        // Only continuation tokens ('A'=65 and 'B'=66) are allowed.
        // '"' (34) has closing bias but is masked out -- must not be selected.
        var floats = [Float](repeating: 0.0, count: 256)
        floats[65] = 20.0  // 'A'
        floats[66] = 10.0  // 'B'
        floats[34] = 1.0  // '"' -- will be masked out
        let logits = MLXArray(floats)

        // Mask allowing only 'A' and 'B'
        var maskWords = [UInt32](repeating: 0, count: 256 / 32)
        maskWords[65 / 32] |= (1 << (65 % 32))
        maskWords[66 / 32] |= (1 << (66 % 32))

        // Closing bias: +100 on '"'
        var biasFloats = [Float](repeating: 0.0, count: 256)
        biasFloats[34] = 100.0
        let closingBias = MLXArray(biasFloats)

        let maskArray = maskWords.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }
        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...],
            maskArray: maskArray,
            closingBias: closingBias)
        #expect(result == 65)  // 'A' wins -- highest logit among allowed tokens
    }

    @Test("Whitespace bias suppresses whitespace token, argmax selects non-whitespace")
    func whitespaceBiasSuppressesWhitespaceToken() {
        // Space (32) has the highest raw logit, but whitespace bias should
        // push it below 'A' (65) so the non-whitespace token wins.
        var floats = [Float](repeating: 0.0, count: 256)
        floats[32] = 30.0  // space -- highest raw logit
        floats[65] = 10.0  // 'A' -- lower raw logit
        let logits = MLXArray(floats)

        // Mask allowing both tokens
        var maskWords = [UInt32](repeating: 0, count: 256 / 32)
        maskWords[32 / 32] |= (1 << (32 % 32))  // space
        maskWords[65 / 32] |= (1 << (65 % 32))  // 'A'

        // Whitespace bias: -200 on space token
        var biasFloats = [Float](repeating: 0.0, count: 256)
        biasFloats[32] = -200.0
        let whitespaceBias = MLXArray(biasFloats)

        let maskArray = maskWords.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }
        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...],
            maskArray: maskArray,
            closingBias: whitespaceBias)
        #expect(result == 65)  // 'A' wins -- whitespace bias suppressed space
    }

    @Test(
        "When all grammar-allowed tokens are whitespace, bias reduces but does not block selection"
    )
    func whitespaceBiasDoesNotBlockWhenAllAllowedAreWhitespace() {
        // Grammar allows only space (32) and tab (9). Both are whitespace.
        // Whitespace bias makes them negative, but they should still be
        // selectable (least-negative beats -inf on disallowed tokens).
        var floats = [Float](repeating: 0.0, count: 256)
        floats[32] = 10.0  // space -- higher raw logit
        floats[9] = 5.0  // tab -- lower raw logit
        let logits = MLXArray(floats)

        // Mask allowing only space and tab
        var maskWords = [UInt32](repeating: 0, count: 256 / 32)
        maskWords[32 / 32] |= (1 << (32 % 32))  // space
        maskWords[9 / 32] |= (1 << (9 % 32))  // tab

        // Whitespace bias: -200 on both whitespace tokens
        var biasFloats = [Float](repeating: 0.0, count: 256)
        biasFloats[32] = -200.0
        biasFloats[9] = -200.0
        let whitespaceBias = MLXArray(biasFloats)

        let maskArray = maskWords.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }
        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...],
            maskArray: maskArray,
            closingBias: whitespaceBias)
        // Space has logit 10 + bias -200 = -190; tab has 5 + -200 = -195.
        // All other tokens are -inf (masked out). Space wins as least-negative.
        #expect(result == 32)
    }

    @Test("nil closingBias selects highest allowed logit")
    func nilClosingBiasMatchesOriginalBehavior() {
        // Without closing bias, argmax of allowed tokens wins.
        var floats = [Float](repeating: 0.0, count: 256)
        floats[65] = 20.0  // 'A' -- highest
        floats[34] = 15.0  // '"' -- second highest
        let logits = MLXArray(floats)

        // Mask allowing both
        var maskWords = [UInt32](repeating: 0, count: 256 / 32)
        maskWords[65 / 32] |= (1 << (65 % 32))
        maskWords[34 / 32] |= (1 << (34 % 32))

        let maskArray = maskWords.withUnsafeBufferPointer {
            GuidedGenerationLoop.bitmaskToMLXArray(
                $0.baseAddress!, maskBitCount: 256, totalCount: 256)
        }
        let result = GuidedGenerationLoop.applyMaskAndSample(
            logits: logits[.newAxis, .newAxis, 0...],
            maskArray: maskArray,
            closingBias: nil)
        #expect(result == 65)  // 'A' wins -- no bias applied
    }

    @Test(
        "Closing bias does not trap integer field in a digit loop before another required key",
        arguments: [0, 24]
    )
    func closingBiasDoesNotTrapNumberBeforeRequiredKey(hardReserve: Int) throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let tokenizer = ForcedCompletionByteTokenizer()
            let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
            let schema = """
                {
                  "type": "object",
                  "required": ["order", "name"],
                  "properties": {
                    "order": {"type": "integer"},
                    "name": {"type": "string"}
                  },
                  "additionalProperties": false
                }
                """
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: schema,
                fastForward: true, hostTokenizer: tokenizer)
            // After emitting a digit for "order", the model prefers "," over continuing digits.
            let model = FixedLogitsModel(logitsByByte: [
                Int(Character(",").asciiValue!): 10.0,
                Int(Character("\"").asciiValue!): 8.0,
                Int(Character("}").asciiValue!): 8.0,
                Int(Character("1").asciiValue!): 5.0,
                Int(Character("0").asciiValue!): 4.0,
                255: 20.0,
            ])
            let context = ModelContext(
                configuration: ModelConfiguration(id: "fixed-logits"),
                model: model, processor: ForcedCompletionUnusedProcessor(), tokenizer: tokenizer)
            let closingBias = ClosingTokenBias.compute(tokenizer: tokenizer, eosTokenId: 255)

            var output = ""
            _ = try GuidedGenerationLoop.run(
                input: LMInput(tokens: MLXArray([Int32(1)])),
                context: context,
                constraint: constraint,
                maxTokens: 32,
                vocabSize: 256,
                completionReserve: 32,
                hardReserve: hardReserve,
                closingBias: closingBias
            ) {
                output += $0
                return true
            }

            let data = try #require(output.data(using: .utf8))
            let object = try #require(
                try JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(object["order"] as? Int == 1)
            #expect(object["name"] as? String == "")
        }
    }

    @Test(
        "Closing bias closes an open string instead of looping on digits",
        arguments: [0, 24]
    )
    func closingBiasClosesStringContainingDigits(hardReserve: Int) throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let tokenizer = ForcedCompletionByteTokenizer()
            let vocabulary = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary, vocabType: .byteFallback, eosTokenId: 255)
            let schema = """
                {
                  "type": "object",
                  "required": ["code"],
                  "properties": {
                    "code": {"type": "string"}
                  },
                  "additionalProperties": false
                }
                """
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: schema,
                fastForward: true, hostTokenizer: tokenizer)
            // Inside the string, digit "3" has a higher raw logit than the closing quote.
            let model = FixedLogitsModel(logitsByByte: [
                Int(Character("3").asciiValue!): 10.0,
                Int(Character("\"").asciiValue!): 5.0,
                Int(Character("}").asciiValue!): 5.0,
                255: 20.0,
            ])
            let context = ModelContext(
                configuration: ModelConfiguration(id: "fixed-logits"),
                model: model, processor: ForcedCompletionUnusedProcessor(), tokenizer: tokenizer)
            let closingBias = ClosingTokenBias.compute(tokenizer: tokenizer, eosTokenId: 255)

            var output = ""
            _ = try GuidedGenerationLoop.run(
                input: LMInput(tokens: MLXArray([Int32(1)])),
                context: context,
                constraint: constraint,
                maxTokens: 32,
                vocabSize: 256,
                completionReserve: 32,
                hardReserve: hardReserve,
                closingBias: closingBias
            ) {
                output += $0
                return true
            }

            let data = try #require(output.data(using: .utf8))
            let object = try #require(
                try JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(object["code"] as? String == "")
        }
    }
}
