// Copyright © 2026 Apple Inc.

import MLXGuidedGeneration
import Testing

@Suite
struct JSONSchemaWhitespaceTests {

    private func makeByteFallbackTokenizer() throws -> GrammarTokenizer {
        let vocab: [String] = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        return try GrammarTokenizer(vocab: vocab, vocabType: .byteFallback, eosTokenId: 255)
    }

    private func allows(_ mask: MaskResult, _ byte: UInt8) -> Bool {
        let token = Int(byte)
        return (UInt32(bitPattern: mask.mask[token / 32]) >> UInt32(token % 32)) & 1 == 1
    }

    private func commit(_ text: String, into constraint: GrammarConstraint) throws {
        for byte in text.utf8 {
            _ = try constraint.commitToken(Int32(byte))
        }
    }

    @Test(arguments: [nil, true, false] as [Bool?])
    func newlineBetweenValueAndComma(anyWhitespace: Bool?) throws {
        let tokenizer = try makeByteFallbackTokenizer()
        let schema = #"{"type":"array","items":{"type":"string"}}"#
        let constraint: GrammarConstraint
        if let anyWhitespace {
            constraint = try GrammarConstraint(
                tokenizer: tokenizer,
                jsonSchema: schema,
                anyWhitespace: anyWhitespace
            )
        } else {
            constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
        }

        try commit(#"["a""#, into: constraint)

        let maskAfterValue = try constraint.computeMask()
        let expectsNewline = anyWhitespace ?? true
        #expect(allows(maskAfterValue, UInt8(ascii: "\n")) == expectsNewline)
        #expect(allows(maskAfterValue, UInt8(ascii: ",")))
        #expect(allows(maskAfterValue, UInt8(ascii: "]")))

        if expectsNewline {
            try commit("\n", into: constraint)
            let maskAfterNewline = try constraint.computeMask()
            #expect(allows(maskAfterNewline, UInt8(ascii: ",")))
            try commit(#","b"]"#, into: constraint)
        } else {
            do {
                _ = try constraint.commitToken(Int32(UInt8(ascii: "\n")))
                Issue.record("Expected commitToken to reject newline when anyWhitespace is false")
            } catch GrammarError.commitFailed {
                // Matcher state is unchanged on rejection.
            }
            try commit(#", "b"]"#, into: constraint)
        }

        let maskAfterArray = try constraint.computeMask()
        #expect(allows(maskAfterArray, 255))
    }
}
