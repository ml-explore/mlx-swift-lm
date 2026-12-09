// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXGuidedGeneration

/// Values a compiled JSON schema accepts and rejects, checked byte by byte against the grammar.
struct JSONSchemaConformanceTests {

    private func makeTokenizer(extraTokens: [String] = []) throws -> GrammarTokenizer {
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) } + extraTokens
        return try GrammarTokenizer(vocab: vocab, vocabType: .byteFallback, eosTokenId: 0)
    }

    /// Returns whether the schema's grammar accepts `json` as a complete value.
    private func accepts(_ schema: String, _ json: String) throws -> Bool {
        let constraint = try GrammarConstraint(tokenizer: try makeTokenizer(), jsonSchema: schema)
        do {
            for byte in json.utf8 {
                _ = try constraint.commitToken(Int32(byte))
            }
        } catch {
            return false
        }
        let mask = try constraint.computeMask()
        return mask.mask[0] & 1 == 1
    }

    @Test func propertiesWithTheSameNameKeepTheirOwnTypes() throws {
        let schema = """
            {"type":"object","properties":{\
            "book":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"]},\
            "rank":{"type":"object","properties":{"title":{"type":"integer"}},"required":["title"]}},\
            "required":["book","rank"]}
            """
        #expect(try accepts(schema, #"{"book":{"title":"x"},"rank":{"title":1}}"#))
        #expect(try !accepts(schema, #"{"book":{"title":"x"},"rank":{"title":"y"}}"#))
    }

    @Test func whitespaceClassMatchesNoBreakSpace() throws {
        let schema = #"{"type":"string","pattern":"^\\s$"}"#
        #expect(try accepts(schema, "\"\u{A0}\""))
        #expect(try accepts(schema, #"" ""#))
    }

    @Test func constantWithSlashMatchesItself() throws {
        #expect(try accepts(#"{"const":"a/b"}"#, #""a/b""#))
    }

    @Test func patternWithTopLevelAlternationStaysInsideTheString() throws {
        let schema = """
            {"type":"object","properties":{"total":{"type":"string",\
            "pattern":"-|-?[0-9]+(\\\\.[0-9]+)?"}},"required":["total"]}
            """
        #expect(try accepts(schema, #"{"total":"49.35"}"#))
        #expect(try accepts(schema, #"{"total":"-"}"#))
        #expect(try !accepts(schema, #"{"total":49.35}"#))
    }

    @Test func structuralTagResolvesTokenElements() throws {
        let tokenizer = try makeTokenizer(extraTokens: ["<tool_call>"])
        let tag = #"{"type":"structural_tag","format":{"type":"token","token":"<tool_call>"}}"#
        let constraint = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        _ = try constraint.commitToken(256)
        let mask = try constraint.computeMask()
        #expect(mask.mask[0] & 1 == 1)
    }

    // The cases below are open in xgrammar. Each records a known issue until a vendored update
    // fixes it, and then fails so the expectation can move to the passing tests above.

    @Test func referencedArrayLeavesOtherArraysOpen() throws {
        let schema = """
            {"type":"object","properties":{"fromRef":{"$ref":"#/$defs/list"},\
            "inline":{"type":"array"}},"required":["fromRef","inline"],\
            "$defs":{"list":{"type":"array"}}}
            """
        withKnownIssue("xgrammar caches the referenced rule under the inline schema's key") {
            let accepted = try accepts(schema, #"{"fromRef":[],"inline":[1]}"#)
            #expect(accepted)
        }
    }

    @Test func prefixItemsAcceptTrue() throws {
        withKnownIssue("xgrammar rejects a boolean schema in prefixItems") {
            let schema = #"{"type":"array","prefixItems":[true],"items":false}"#
            let accepted = try accepts(schema, "[42]")
            #expect(accepted)
        }
    }

    @Test func patternWithLookaheadIsNotWidened() throws {
        let schema = #"{"type":"string","pattern":"^(?!bad$)[a-z]+$"}"#
        withKnownIssue("xgrammar drops lookahead assertions from patterns") {
            let accepted = try accepts(schema, #""bad""#)
            #expect(!accepted)
        }
    }
}
