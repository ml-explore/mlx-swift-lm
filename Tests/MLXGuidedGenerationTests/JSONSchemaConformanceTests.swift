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

    @Test(arguments: [
        #"{"type":"string","pattern":"^(?!bad$)[a-z]+$"}"#,
        #"{"type":"string","pattern":"(?<=a)b"}"#,
        #"{"type":"object","patternProperties":{"^(?=x)":{"type":"integer"}}}"#,
        #"{"type":"object","properties":{"default":{"type":"string","pattern":"a(?=b)"}}}"#,
        ##"{"$defs":{"word":{"type":"string","pattern":"(?<!x)y"}},"$ref":"#/$defs/word"}"##,
        ##"{"type":"object","properties":{"a":{"$ref":"#/x-p"}},"x-p":{"type":"string","pattern":"^(?=a)b$"}}"##,
        ##"{"$defs":{"a b":{"type":"string","pattern":"^(?!bad$)[a-z]+$"}},"$ref":"#/$defs/a%20b"}"##,
    ])
    func lookaroundPatternIsRejected(schema: String) throws {
        // xgrammar drops the assertion, so "bad" would match "^(?!bad$)[a-z]+$".
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: try makeTokenizer(), jsonSchema: schema)
        }
    }

    /// The check follows a long chain of references to the pattern at its end without
    /// running out of stack.
    @Test func lookaroundAtTheEndOfALongReferenceChainIsRejected() throws {
        let links = 150_000
        let definitions = (0 ..< links).map { ##""d\##($0)":{"$ref":"#/$defs/d\##($0 + 1)"}"## }
        let schema =
            ##"{"$ref":"#/$defs/d0","$defs":{"##
            + definitions.joined(separator: ",")
            + ##","d\##(links)":{"type":"string","pattern":"(?=x)y"}}}"##
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: try makeTokenizer(), jsonSchema: schema)
        }
    }

    @Test func lookaroundInStructuralTagSchemaIsRejected() throws {
        let tag = """
            {"type":"structural_tag","format":{"type":"json_schema",\
            "json_schema":{"type":"string","pattern":"^(?!bad$)[a-z]+$"}}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: try makeTokenizer(), structuralTag: tag)
        }
    }

    /// A grammar's `Regex(...)` is compiled like a schema pattern, and the assertion dropped.
    @Test func lookaroundInAGrammarRegexIsRejected() throws {
        let tokenizer = try makeTokenizer()
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(
                tokenizer: tokenizer, grammar: #"root ::= Regex("(?!bad)[a-z]+")"#)
        }
        let tag = """
            {"type":"structural_tag","format":{"type":"grammar",\
            "grammar":"root ::= Regex(\\"(?!bad)[a-z]+\\")"}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: tokenizer, structuralTag: tag)
        }

        let plain = try GrammarConstraint(
            tokenizer: tokenizer, grammar: #"root ::= Regex("[a-z]+")"#)
        for byte in "ok".utf8 {
            _ = try plain.commitToken(Int32(byte))
        }
        #expect(try plain.computeMask().mask[0] & 1 == 1)
    }

    /// A Lark grammar carries schemas and regular expressions the checks cannot reach: the
    /// lookahead of this schema was dropped, so the grammar accepted "bad".
    @Test func larkGrammarFormatIsRefused() throws {
        let tag = """
            {"type":"structural_tag","format":{"type":"grammar","syntax":"lark",\
            "grammar":"start: %json {\\"type\\":\\"string\\",\\"pattern\\":\\"^(?!bad$)[a-z]+$\\"}"}}
            """
        #expect(throws: GrammarError.self) {
            _ = try GrammarConstraint(tokenizer: try makeTokenizer(), structuralTag: tag)
        }
        let ebnf = """
            {"type":"structural_tag","format":{"type":"grammar","syntax":"ebnf",\
            "grammar":"root ::= [a-z]+"}}
            """
        _ = try GrammarConstraint(tokenizer: try makeTokenizer(), structuralTag: ebnf)
    }

    @Test(arguments: [#"\\(?=x"#, #"[(?=]x"#, #"(?<name>a)x"#, #"(?:a)x"#])
    func groupsThatAreNotLookaroundStillCompile(pattern: String) throws {
        let schema = #"{"type":"string","pattern":""# + pattern + #""}"#
        _ = try GrammarConstraint(tokenizer: try makeTokenizer(), jsonSchema: schema)
    }

    @Test(arguments: [
        #"{"type":"object","const":{"pattern":"(?=x)"}}"#,
        #"{"type":"string","x-ui":{"pattern":"(?=draft)"}}"#,
        #"{"type":"string","examples":[{"pattern":"(?!x)"}],"description":"(?=x)"}"#,
        #"{"type":"string","$defs":{"unused":{"type":"string","pattern":"(?=x)y"}}}"#,
        #"{"type":"string","not":{"pattern":"(?=x)y"}}"#,
    ])
    func annotationsAndValuesAreNotReadAsSchemas(schema: String) throws {
        _ = try GrammarConstraint(tokenizer: try makeTokenizer(), jsonSchema: schema)
    }

    /// xgrammar reads a pattern only for a string that is not a `$ref`, a `const` or an
    /// `enum`. Each schema accepts a value its pattern does not match, and compiles with a
    /// lookahead there. If an update starts reading one of these patterns, the first
    /// expectation fails and the lookahead check has to cover it.
    @Test(arguments: [
        (#"{"type":"integer","pattern":"PATTERN"}"#, "5"),
        (#"{"enum":["a"],"pattern":"PATTERN"}"#, #""a""#),
        (#"{"const":"a","pattern":"PATTERN"}"#, #""a""#),
        (##"{"$ref":"#/$defs/s","pattern":"PATTERN","$defs":{"s":{"type":"string"}}}"##, #""a""#),
    ])
    func patternIsNotCheckedWhereItIsNotRead(schema: String, value: String) throws {
        #expect(try accepts(schema.replacingOccurrences(of: "PATTERN", with: "^b$"), value))
        #expect(try accepts(schema.replacingOccurrences(of: "PATTERN", with: "^(?!a)b$"), value))
    }

    @Test func lookaroundMessageKeepsTheStartOfALongPattern() throws {
        let pattern = "(?=a)" + String(repeating: "a", count: 100_000)
        do {
            _ = try GrammarConstraint(
                tokenizer: try makeTokenizer(),
                jsonSchema: #"{"type":"string","pattern":"\#(pattern)"}"#)
            Issue.record("a lookahead compiled")
        } catch GrammarError.invalidJSONSchema(let message) {
            #expect(message.contains("(?=a)"))
            #expect(message.count < 200)
        }
    }

    @Test func referencedArrayLeavesOtherArraysOpen() throws {
        let schema = """
            {"type":"object","properties":{"fromRef":{"$ref":"#/$defs/list"},\
            "inline":{"type":"array"}},"required":["fromRef","inline"],\
            "$defs":{"list":{"type":"array"}}}
            """
        #expect(try accepts(schema, #"{"fromRef":[],"inline":[1]}"#))
    }

    @Test func referencedObjectLeavesOtherObjectsOpen() throws {
        let schema = """
            {"type":"object","properties":{"fromRef":{"$ref":"#/$defs/map"},\
            "inline":{"type":"object"}},"required":["fromRef","inline"],\
            "$defs":{"map":{"type":"object"}}}
            """
        #expect(try accepts(schema, #"{"fromRef":{},"inline":{"a":1}}"#))
    }

    @Test func prefixItemsAcceptTrue() throws {
        let schema = #"{"type":"array","prefixItems":[true],"items":false}"#
        #expect(try accepts(schema, "[42]"))
    }

    @Test func optionalGroupInAPatternIsWholeOrAbsent() throws {
        let schema = #"{"type":"string","pattern":"^[0-9]+\\.[0-9]+(-[a-z]+)?$"}"#
        #expect(try accepts(schema, #""1.2""#))
        #expect(try accepts(schema, #""1.2-rc""#))
        #expect(try !accepts(schema, #""1.2rc""#))
    }

    @Test func openRepeatInAPatternStartsTheGroupAgain() throws {
        let schema = #"{"type":"string","pattern":"^(bc*|a){1,}$"}"#
        #expect(try accepts(schema, #""abcca""#))
        #expect(try !accepts(schema, #""aac""#))
    }

    @Test func overlappingAlternativesInAPatternKeepTheirLimit() throws {
        let schema = #"{"type":"string","pattern":"^([0-9]|[0-9]{1,3})$"}"#
        #expect(try accepts(schema, #""123""#))
        #expect(try !accepts(schema, #""1234""#))
    }

    @Test func eightDigitEscapeInAPatternIsOneCharacter() throws {
        let schema = #"{"type":"string","pattern":"^[\\U00010000-\\U0010FFFF]$"}"#
        #expect(try accepts(schema, "\"\u{1F600}\""))
        #expect(try !accepts(schema, #""A""#))
    }

    /// The text of the stop token could complete a character class, which ended the output early.
    @Test func stopTokenWaitsForTheMinimumLength() throws {
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) } + ["<|im_end|>"]
        let tokenizer = try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: 256)
        let any = #"{"type":"structural_tag","format":{"type":"regex","pattern":".+"}}"#
        let twelve = #"root ::= [^\n]{12,}"#
        for (constraint, text) in [
            (try GrammarConstraint(tokenizer: tokenizer, structuralTag: any), "a"),
            (try GrammarConstraint(tokenizer: tokenizer, grammar: twelve), "twelve bytes"),
        ] {
            for byte in text.utf8 {
                #expect(try constraint.computeMask().mask[8] & 1 == 0)
                _ = try constraint.commitToken(Int32(byte))
            }
            #expect(try constraint.computeMask().mask[8] & 1 == 1)
        }
    }

    /// A repeat over 128 is a counter. Its mask replayed most of the vocabulary for every token,
    /// about a thousand times the work of a repeat below that.
    @Test func largeRepeatInAPatternKeepsTheMaskFast() throws {
        let letters = "abcdefghijklmnopqrstuvwxyz".map(String.init)
        let words = letters.flatMap { a in
            letters.flatMap { b in letters.map { c in a + b + c } }
        }
        let tokenizer = try makeTokenizer(extraTokens: words)
        func fillTime(bound: Int) throws -> Duration {
            let schema = #"{"type":"string","pattern":"^.{1,\#(bound)}$"}"#
            let constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
            _ = try constraint.commitToken(Int32(UInt8(ascii: "\"")))
            _ = try constraint.commitToken(Int32(UInt8(ascii: "a")))
            return try (0 ..< 5).map { _ in
                try ContinuousClock().measure { _ = try constraint.computeMask() }
            }.min()!
        }
        #expect(try fillTime(bound: 255) < fillTime(bound: 100) * 10)
    }

    @Test func patternMatchesEscapedCharacters() throws {
        let any = #"{"type":"string","pattern":"^.*$"}"#
        #expect(try accepts(any, #""a \"quoted\" word""#))
        #expect(try accepts(any, #""C:\\dir""#))
        #expect(try !accepts(any, #""a"b""#))
        let lines = #"{"type":"string","pattern":"^[a-z]+\\n[a-z]+$"}"#
        #expect(try accepts(lines, #""one\ntwo""#))
        #expect(try !accepts(lines, #""onentwo""#))
    }

    /// An escape is one character of the decoded string, and so is a surrogate pair.
    @Test(arguments: [
        (#""ab\"c""#, true), (#""ab\nc""#, true), (#""a\\bc""#, true), (#""ab\u00e9c""#, true),
        (#""\ud83d\ude00abc""#, true), (#""\n\n\n\n\n""#, true), (#""a\"b""#, false),
        (#""\n\n\n\n\n\n""#, false), (#""\ud83dabcd""#, false), ("\"ab\tcd\"", false),
        ("\"ab\u{1}cd\"", false),
    ])
    func stringWithALengthLimitTakesEscapes(json: String, isValid: Bool) throws {
        let schema = #"{"type":"string","minLength":4,"maxLength":5}"#
        #expect(try accepts(schema, json) == isValid)
    }

    /// Checked after a letter and after the backslash of an escape: each needs its own counted
    /// mask, without which most of the vocabulary is replayed for every token.
    @Test(arguments: ["\"a", "\"a\\"])
    func stringLengthLimitKeepsTheMaskFast(prefix: String) throws {
        let letters = "abcdefghijklmnopqrstuvwxyz".map(String.init)
        let words = letters.flatMap { a in
            letters.flatMap { b in letters.flatMap { c in [a + b + c, "n" + a + b + c] } }
        }
        let tokenizer = try makeTokenizer(extraTokens: words)
        func fillTime(_ schema: String) throws -> Duration {
            let constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
            for byte in prefix.utf8 { _ = try constraint.commitToken(Int32(byte)) }
            return try (0 ..< 5).map { _ in
                try ContinuousClock().measure { _ = try constraint.computeMask() }
            }.min()!
        }
        let unlimited = try fillTime(#"{"type":"string"}"#)
        let limited = try fillTime(#"{"type":"string","minLength":1,"maxLength":8000}"#)
        #expect(limited < unlimited * 20, "\(limited) against \(unlimited)")
    }
}
