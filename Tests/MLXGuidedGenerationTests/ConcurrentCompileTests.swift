// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXGuidedGeneration

/// Each compile runs on a thread of its own, which hands back its result or error. Compiles
/// started together from Swift concurrency threads must each get their own.
struct ConcurrentCompileTests {

    private static let endOfSequence: Int32 = 255

    private static func makeTokenizer() throws -> GrammarTokenizer {
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        return try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: endOfSequence)
    }

    /// Compiles a schema that accepts only `{"n":<index>}`, or an invalid one for odd indexes,
    /// and reports what came back.
    private static func compile(_ index: Int, tokenizer: GrammarTokenizer) -> String {
        guard index.isMultiple(of: 2) else {
            do {
                _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: #"{"type":"bogus"}"#)
                return "compiled"
            } catch GrammarError.invalidJSONSchema(let message) {
                return message.isEmpty ? "no message" : "invalid"
            } catch {
                return "\(error)"
            }
        }
        do {
            let schema =
                #"{"type":"object","properties":{"n":{"const":\#(index)}},"required":["n"]}"#
            let constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
            for byte in #"{"n":\#(index)}"#.utf8 {
                _ = try constraint.commitToken(Int32(byte))
            }
            return try constraint.commitToken(endOfSequence).isTerminated ? "matched" : "open"
        } catch {
            return "\(error)"
        }
    }

    @Test
    func constraintsCompileConcurrently() async throws {
        let tokenizer = try Self.makeTokenizer()
        let count = 16
        let outcomes = await withTaskGroup(of: (Int, String).self) { group in
            for index in 0 ..< count {
                group.addTask { (index, Self.compile(index, tokenizer: tokenizer)) }
            }
            var outcomes = [String](repeating: "", count: count)
            for await (index, outcome) in group {
                outcomes[index] = outcome
            }
            return outcomes
        }

        for (index, outcome) in outcomes.enumerated() {
            #expect(outcome == (index.isMultiple(of: 2) ? "matched" : "invalid"), "\(index)")
        }
    }
}
