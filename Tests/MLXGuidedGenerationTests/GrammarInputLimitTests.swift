// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXGuidedGeneration

/// Grammars and schemas the compiler must reject with an error instead of terminating the
/// process.
struct GrammarInputLimitTests {

    private func makeTokenizer() throws -> GrammarTokenizer {
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        return try GrammarTokenizer(vocab: vocab, vocabType: .byteFallback, eosTokenId: 255)
    }

    private final class Outcome: @unchecked Sendable {
        var error: (any Error)?
    }

    /// Compiles on a thread with the 512 KB stack of a secondary or Swift concurrency thread
    /// and returns the error the compiler threw, if any.
    private func compileOnSecondaryThread(
        _ compile: @escaping @Sendable () throws -> Void
    ) -> (any Error)? {
        let outcome = Outcome()
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            do { try compile() } catch { outcome.error = error }
            done.signal()
        }
        thread.stackSize = 512 * 1024
        thread.start()
        done.wait()
        return outcome.error
    }

    @Test
    func deeplyNestedGrammarThrows() throws {
        let tokenizer = try makeTokenizer()
        let depth = 30_000
        let grammar =
            "root ::= " + String(repeating: "(", count: depth) + "\"a\""
            + String(repeating: ")", count: depth)

        let error = compileOnSecondaryThread {
            _ = try GrammarConstraint(tokenizer: tokenizer, grammar: grammar)
        }
        #expect(error is GrammarError)
    }

    @Test
    func deeplyNestedSchemaThrows() throws {
        let tokenizer = try makeTokenizer()
        let depth = 30_000
        let schema =
            String(repeating: #"{"type":"array","items":"#, count: depth) + #"{"type":"string"}"#
            + String(repeating: "}", count: depth)

        let error = compileOnSecondaryThread {
            _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
        }
        #expect(error is GrammarError)
    }

    /// Tool parameter schemas reach xgrammar inside a structural tag.
    @Test
    func deeplyNestedToolSchemaThrows() throws {
        let tokenizer = try makeTokenizer()
        let depth = 30_000
        let schema =
            String(repeating: #"{"type":"array","items":"#, count: depth) + #"{"type":"string"}"#
            + String(repeating: "}", count: depth)
        let structuralTag = """
            {"type":"structural_tag","format":{"type":"tag","begin":"<call>",\
            "content":{"type":"json_schema","json_schema":\(schema)},"end":"</call>"}}
            """

        let error = compileOnSecondaryThread {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: structuralTag)
        }
        #expect(error is GrammarError)
    }

    @Test
    func patternStartingWithNullThrows() throws {
        let tokenizer = try makeTokenizer()
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(
                tokenizer: tokenizer, jsonSchema: #"{"type":"string","pattern":"\u0000"}"#)
        }
    }

    @Test
    func repetitionBoundBeyondInt32Throws() throws {
        let tokenizer = try makeTokenizer()
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(
                tokenizer: tokenizer,
                jsonSchema: #"{"type":"string","pattern":"a{16222222,2222222226}"}"#)
        }
    }
}
