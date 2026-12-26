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

    /// xgrammar's regex converter recurses once per group; 20,000 of them overflowed even the
    /// compile thread's stack.
    @Test(arguments: ["(", "(?:", "(a|"])
    func deeplyNestedPatternThrows(group: String) throws {
        let tokenizer = try makeTokenizer()
        let depth = 20_000
        let pattern =
            String(repeating: group, count: depth) + "a" + String(repeating: ")", count: depth)
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(
                tokenizer: tokenizer, jsonSchema: #"{"type":"string","pattern":"\#(pattern)"}"#)
        }
        // A pattern people write still compiles.
        _ = try GrammarConstraint(
            tokenizer: tokenizer, jsonSchema: #"{"type":"string","pattern":"((a|b)(c)){2,3}"}"#)
    }

    /// A bound of 2^32 + 1 wrapped to 1, so the pattern accepted a single "a".
    @Test(arguments: ["a{4294967297}", "a{4294967296}", "a{1,4294967297}", "a{2147483648,}"])
    func repetitionBoundThatWrapsThrows(pattern: String) throws {
        let tokenizer = try makeTokenizer()
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(
                tokenizer: tokenizer, jsonSchema: #"{"type":"string","pattern":"\#(pattern)"}"#)
        }
    }

    /// A structural tag takes a regular expression directly, without a schema around it.
    @Test
    func repetitionBoundThatWrapsInATagThrows() throws {
        let tokenizer = try makeTokenizer()
        func tag(_ pattern: String) -> String {
            """
            {"type":"structural_tag","format":{"type":"tag","begin":"<call>",\
            "content":{"type":"regex","pattern":"\(pattern)"},"end":"</call>"}}
            """
        }
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag("a{4294967297}"))
        }
        _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag("a{2,3}"))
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

    /// A grammar takes a regular expression in `Regex(...)`. 16,000 groups in one overflowed
    /// the compile thread's stack.
    @Test
    func deeplyNestedRegexInAGrammarThrows() throws {
        let tokenizer = try makeTokenizer()
        let depth = 20_000
        let pattern =
            String(repeating: "(", count: depth) + "a" + String(repeating: ")", count: depth)
        let grammar = #"root ::= Regex("\#(pattern)")"#

        let error = compileOnSecondaryThread {
            _ = try GrammarConstraint(tokenizer: tokenizer, grammar: grammar)
        }
        #expect(error is GrammarError)

        let tag = """
            {"type":"structural_tag","format":{"type":"grammar",\
            "grammar":"root ::= Regex(\\"\(pattern)\\")"}}
            """
        let tagError = compileOnSecondaryThread {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        }
        #expect(tagError is GrammarError)
    }

    /// A count of 2^32 + 1 was narrowed to 1, so the grammar matched a single "a".
    @Test(arguments: ["{4294967297}", "{4294967296}", "{1,4294967297}", "{2147483648,}"])
    func repetitionCountThatWrapsInAGrammarThrows(count: String) throws {
        let tokenizer = try makeTokenizer()
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, grammar: #"root ::= "a""# + count)
        }
        let tag = """
            {"type":"structural_tag","format":{"type":"grammar","grammar":"root ::= [a-z]\(count)"}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        }
        _ = try GrammarConstraint(tokenizer: tokenizer, grammar: #"root ::= "a"{2,3}"#)
    }

    /// Under xgrammar's own limit of 10,000 levels a schema still compiles, in time that grows
    /// with the cube of the depth: 800 levels of arrays took 53 seconds.
    @Test
    func schemaNestedPastTheDepthLimitThrows() throws {
        let tokenizer = try makeTokenizer()
        func arrays(_ depth: Int) -> String {
            String(repeating: #"{"type":"array","items":"#, count: depth) + #"{"type":"integer"}"#
                + String(repeating: "}", count: depth)
        }
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: arrays(300))
        }
        let tag = """
            {"type":"structural_tag","format":{"type":"json_schema","json_schema":\(arrays(300))}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        }
        _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: arrays(64))
    }

    /// Inlining the repeated rule never ended, also for a rule the root does not use.
    @Test(arguments: [
        "root ::= \"a\"\nr ::= r{0,2}",
        "root ::= r \"a\" | \"a\"\nr ::= r{1,2}",
        "root ::= r \"a\"\nr ::= s{0,2}\ns ::= r{0,2}",
    ])
    func ruleThatRepeatsItselfCompiles(grammar: String) throws {
        let constraint = try GrammarConstraint(tokenizer: makeTokenizer(), grammar: grammar)
        let a = Int(UInt8(ascii: "a"))
        #expect(try constraint.computeMask().mask[a / 32] >> (a % 32) & 1 == 1)
    }

    @Test
    func schemaKeyPastTheLengthLimitThrows() throws {
        let tokenizer = try makeTokenizer()
        func object(_ length: Int) -> String {
            let name = String(repeating: "p", count: length)
            return #"{"type":"object","properties":{"\#(name)":{"type":"string"}}}"#
        }
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: object(4097))
        }
        let tag = """
            {"type":"structural_tag","format":{"type":"json_schema","json_schema":\(object(4097))}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        }
        _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: object(4096))
    }

    /// The keys of an example or a default value are no property names, unless a reference makes
    /// a schema of that value.
    @Test
    func longKeyInAnExampleCompiles() throws {
        let tokenizer = try makeTokenizer()
        let name = String(repeating: "p", count: 5000)
        let annotated = """
            {"type":"object","properties":{"a":{"type":"string"}},\
            "examples":[{"\(name)":1}],"default":{"\(name)":{"\(name)":2}}}
            """
        _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: annotated)
        // A property that is called `examples` is a schema like any other.
        let property = """
            {"type":"object","properties":{"examples":{"type":"object",\
            "properties":{"\(name)":{"type":"string"}},"additionalProperties":true}}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: property)
        }
    }

    @Test(arguments: [
        ("#/default", false), ("#/%64efault", false), ("#/examples/0", false),
        ("#/$defs/a%2Fdefault", false), ("#/$defs/a/default", false), ("#/$defs/b", true),
    ])
    func longKeyInAnExampleCountsWhenAReferenceReachesIt(ref: String, compiles: Bool) throws {
        let tokenizer = try makeTokenizer()
        let name = String(repeating: "p", count: 5000)
        let object = #"{"type":"object","properties":{"\#(name)":{"type":"string"}}}"#
        let schema = """
            {"type":"object","properties":{"x":{"$ref":"\(ref)"}},\
            "$defs":{"a":{"type":"string","default":\(object)},"b":{"type":"string"}},\
            "default":\(object),"examples":[\(object)]}
            """
        let compile = { _ = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema) }
        if compiles {
            try compile()
        } else {
            #expect(throws: GrammarError.self) { try compile() }
        }
    }
}
