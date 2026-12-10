// Copyright © 2026 Apple Inc.

import Foundation
import XCTest

@testable import MLXLMCommon

/// A tokenizer whose `decode` is deliberately NOT append-only: a two-space
/// token followed by a comma decodes to `" ,"` (one space), mirroring the
/// SentencePiece whitespace normalization that Gemma's real tokenizer performs
/// (`decode([\n,"  "]) == "\n  "` but `decode([\n,"  ",","]) == "\n ,"`).
private struct WhitespaceCollapsingTokenizer: MLXLMCommon.Tokenizer {
    static let pieces: [Int: String] = [10: "\n", 20: "  ", 30: ",", 40: "\""]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let joined = tokenIds.map { Self.pieces[$0] ?? "" }.joined()
        // SentencePiece-style: collapse the run of spaces before a comma.
        return joined.replacingOccurrences(of: "  ,", with: " ,")
    }

    func convertTokenToId(_ token: String) -> Int? {
        Self.pieces.first { $0.value == token }?.key
    }
    func convertIdToToken(_ id: Int) -> String? { Self.pieces[id] }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// A normal append-only tokenizer: `decode` is exactly the concatenation of
/// per-token pieces. Guards against the fix changing well-behaved tokenizers.
private struct AppendOnlyTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [Int: String]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { pieces[$0] ?? "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { pieces.first { $0.value == token }?.key }
    func convertIdToToken(_ id: Int) -> String? { pieces[id] }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Models a multi-byte character split across two byte-fallback tokens: token
/// 50 alone decodes to the Unicode REPLACEMENT CHARACTER (incomplete), and the
/// pair [50, 51] decodes to the completed character. Mirrors how a SentencePiece
/// byte-fallback tokenizer emits a partial UTF-8 sequence mid-generation.
private struct SplitMultibyteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var out = ""
        var i = 0
        while i < tokenIds.count {
            switch tokenIds[i] {
            case 50:
                if i + 1 < tokenIds.count, tokenIds[i + 1] == 51 {
                    out += "\u{4E2D}"  // 中 — completed once the second half arrives
                    i += 2
                    continue
                }
                out += "\u{fffd}"  // incomplete: only the first half so far
            case 51:
                out += "\u{fffd}"  // second half without its first half
            case 60: out += "\u{FE0F}"  // VARIATION SELECTOR-16, its own token
            case 65: out += "a"
            case 66: out += "b"
            default: break
            }
            i += 1
        }
        return out
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Decodes concatenated per-token byte slices as UTF-8, emitting U+FFFD for an
/// incomplete trailing multi-byte sequence just as byte-level BPE decoders do.
private struct ByteTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [Int: [UInt8]]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.flatMap { pieces[$0] ?? [] }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Counts the tokens every `decode` call reads, to measure the detokenizer's cost.
private final class DecodeCountingTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    let pieces: [Int: String]
    private(set) var decodedTokens = 0

    init(pieces: [Int: String]) {
        self.pieces = pieces
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        decodedTokens += tokenIds.count
        return tokenIds.map { pieces[$0] ?? "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { pieces[id] }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// SentencePiece-style word pieces: `\u{2581}` marks a space, and a leading space of the
/// decoded text is dropped, so a segment that starts mid-line decodes without it.
private struct WordPieceTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [Int: String]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let text = tokenIds.map { pieces[$0] ?? "" }.joined()
            .replacingOccurrences(of: "\u{2581}", with: " ")
        return text.hasPrefix(" ") ? String(text.dropFirst()) : text
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { pieces[id] }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

final class StreamingDetokenizerTests: XCTestCase {

    private func stream(_ tokens: [Int], _ tokenizer: any Tokenizer) -> String {
        var det = tokenizer.makeStreamingDetokenizer()
        var out = ""
        for id in tokens {
            det.append(token: id)
            if let text = det.next() { out += text }
        }
        if let text = det.finish() { out += text }
        return out
    }

    func testFinishFlushesIncompleteMultibyteTextExactlyOnce() {
        let tokenizer = SplitMultibyteTokenizer()
        for tokens in [[50], [65, 50], [65, 50, 51], [65, 50, 51, 66, 50]] {
            var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
            var output = ""
            for token in tokens {
                det.append(token: token)
                if let text = det.next() { output += text }
            }
            if let text = det.finish() { output += text }
            XCTAssertEqual(output, tokenizer.decode(tokenIds: tokens))
            XCTAssertNil(det.finish())
        }
    }

    func testFinishPreservesLiteralReplacementCharacterAndHeldPrefix() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "valid prefix\u{fffd}"])
        var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        det.append(token: 1)
        XCTAssertNil(det.next())
        XCTAssertEqual(det.finish(), "valid prefix\u{fffd}")
        XCTAssertNil(det.finish())
    }

    func testFinishFlushesUnreadTokens() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "done", 2: "."])
        var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        det.append(token: 1)
        det.append(token: 2)
        XCTAssertEqual(det.finish(), "done.")
        XCTAssertNil(det.finish())
    }

    func testFinishAfterNewlineDoesNotRepeatThePreviousSegment() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "line\n", 2: "tail\u{fffd}"])
        var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        det.append(token: 1)
        XCTAssertEqual(det.next(), "line\n")
        det.append(token: 2)
        XCTAssertNil(det.next())
        XCTAssertEqual(det.finish(), "tail\u{fffd}")
        XCTAssertNil(det.finish())
    }

    func testFinishWithNoPendingTextReturnsNil() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "done"])
        var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        XCTAssertNil(det.finish())
        det.append(token: 1)
        XCTAssertEqual(det.next(), "done")
        XCTAssertNil(det.finish())
        XCTAssertNil(det.finish())
    }

    /// Regression for the guided-generation "dropped required property" bug:
    /// a structural comma committed to the grammar must not vanish from the
    /// emitted text just because the tokenizer's decode is not append-only.
    func testDoesNotDropCommaWhenDecodeIsNotAppendOnly() {
        let tokenizer = WhitespaceCollapsingTokenizer()
        let tokens = [10, 20, 30, 40]  // \n  "  "  ,  "

        let full = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
        XCTAssertTrue(full.contains(","), "sanity: full decode should contain the comma")

        let streamed = stream(tokens, tokenizer)
        XCTAssertTrue(
            streamed.contains(","),
            "streaming detokenizer dropped the comma: \(streamed.debugDescription)")
    }

    /// The fix must not change behavior for a normal append-only tokenizer.
    func testAppendOnlyStreamMatchesFullDecode() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "Hel", 2: "lo", 3: ", ", 4: "world"])
        let tokens = [1, 2, 3, 4]
        XCTAssertEqual(
            stream(tokens, tokenizer),
            tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
    }

    /// A multi-byte character split across tokens must be emitted exactly once,
    /// after its final byte arrives — not dropped, not duplicated, and the
    /// intermediate REPLACEMENT CHARACTER must be suppressed. Exercises the
    /// `new.last == "\u{fffd}"` early-return branch in `next()`.
    func testSplitMultibyteUnicodeEmitsCompletedCharacterOnce() {
        let tokenizer = SplitMultibyteTokenizer()
        let tokens = [65, 50, 51, 66]  // "a", 中(first half), 中(second half), "b"

        let streamed = stream(tokens, tokenizer)
        XCTAssertEqual(
            streamed, "a\u{4E2D}b",
            "expected 'a中b', got \(streamed.debugDescription)")
        XCTAssertFalse(
            streamed.contains("\u{fffd}"),
            "replacement character leaked into output: \(streamed.debugDescription)")
        XCTAssertEqual(
            streamed, tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
    }

    /// The newline-triggered `startNewSegment()` reset must still preserve a
    /// structural character when the post-reset decode is non-append-only.
    func testNewlineResetPreservesCommaWithNonAppendOnlyDecode() {
        let tokenizer = WhitespaceCollapsingTokenizer()
        let tokens = [10, 20, 30]  // "\n" (resets segment), "  ", "," (collapses "  ," -> " ,")

        let streamed = stream(tokens, tokenizer)
        XCTAssertTrue(
            streamed.contains(","),
            "comma dropped across a newline segment reset: \(streamed.debugDescription)")
    }

    // MARK: grapheme clusters that grow across a token boundary

    /// Exact scalar sequences: `String ==` compares under canonical
    /// equivalence, which would let `e` + U+0301 equal `é`.
    private func scalars(_ text: String) -> [UInt32] {
        text.unicodeScalars.map(\.value)
    }

    /// A token that appends a combining scalar to the previous token's
    /// character must emit only that scalar. A `Character`-level common
    /// prefix treats `🏳` and `🏳️` as different characters and re-emits the
    /// base, so `🏳️‍🌈` streamed as `🏳🏳️🏳️‍🏳️‍🌈`.
    func testCombiningScalarAppendedToPreviousCharacterIsEmittedOnce() {
        let tokenizer = AppendOnlyTokenizer(pieces: [
            1: "\u{1F3F3}",  // 🏳 WAVING WHITE FLAG
            2: "\u{FE0F}",  // VARIATION SELECTOR-16
            3: "\u{200D}",  // ZERO WIDTH JOINER
            4: "\u{1F308}",  // 🌈 RAINBOW
        ])
        let tokens = [1, 2, 3, 4]
        let streamed = stream(tokens, tokenizer)
        XCTAssertEqual(
            scalars(streamed), [0x1F3F3, 0xFE0F, 0x200D, 0x1F308],
            "base character re-emitted: \(streamed.debugDescription)")
        XCTAssertEqual(
            streamed, tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
    }

    /// The same growth on an ASCII base: `'` then U+FE0F then `'` is three
    /// scalars, not four.
    func testVariationSelectorAfterASCIIDoesNotRepeatTheBase() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "'", 2: "\u{FE0F}", 3: "'"])
        let streamed = stream([1, 2, 3], tokenizer)
        XCTAssertEqual(scalars(streamed), [0x27, 0xFE0F, 0x27], streamed.debugDescription)
    }

    /// A combining accent arriving as its own token: `e` + U+0301 + `x`.
    func testCombiningAccentDoesNotRepeatTheBase() {
        let tokenizer = AppendOnlyTokenizer(pieces: [1: "e", 2: "\u{0301}", 3: "x"])
        let streamed = stream([1, 2, 3], tokenizer)
        XCTAssertEqual(scalars(streamed), [0x65, 0x0301, 0x78], streamed.debugDescription)
    }

    /// The REPLACEMENT CHARACTER hold-back and the cluster growth compose:
    /// a multi-byte character completed across two tokens, then a variation
    /// selector token joining it, emits each scalar exactly once.
    func testVariationSelectorAfterSplitMultibyteCharacterIsEmittedOnce() {
        let tokenizer = SplitMultibyteTokenizer()
        let tokens = [65, 50, 51, 60, 66]  // "a", 中(first half), 中(second half), U+FE0F, "b"
        let streamed = stream(tokens, tokenizer)
        XCTAssertEqual(scalars(streamed), [0x61, 0x4E2D, 0xFE0F, 0x62], streamed.debugDescription)
        XCTAssertEqual(
            streamed, tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false))
    }

    /// U+0600 (Prepend) merges with a following U+FFFD into one Character, so
    /// `new.last == "\u{fffd}"` is false while `new.unicodeScalars.last` holds it.
    func testPrependScalarWithIncompleteUTF8HoldsUntilComplete() {
        let tokenizer = ByteTokenizer(pieces: [
            1: Array("\u{0600}".utf8) + [0xF0, 0x9F, 0x91],
            2: [0x8B],
        ])
        let partial = tokenizer.decode(tokenIds: [1], skipSpecialTokens: false)
        XCTAssertNotEqual(partial.last, "\u{fffd}")
        XCTAssertEqual(scalars(partial), [0x0600, 0xFFFD])

        var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        det.append(token: 1)
        XCTAssertNil(det.next())
        det.append(token: 2)
        let completed = det.next()
        XCTAssertEqual(completed, "\u{0600}\u{1F44B}")
        XCTAssertEqual(scalars(completed ?? ""), [0x0600, 0x1F44B])
        XCTAssertNil(det.finish())

        var truncated = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        truncated.append(token: 1)
        XCTAssertNil(truncated.next())
        XCTAssertEqual(truncated.finish(), "\u{0600}\u{fffd}")
        XCTAssertNil(truncated.finish())
    }

    /// A 4-byte UTF-8 scalar split across 3 or 4 byte tokens stays held until
    /// its final byte arrives, then emits once with no U+FFFD leaked.
    func testFourByteUTF8EmojiSplitAcrossByteTokensHoldsUntilFinalByte() {
        let tokenizer = ByteTokenizer(pieces: [
            1: Array("Hi ".utf8),
            2: [0xF0],
            3: [0x9F],
            4: [0x91],
            5: [0x8B],
            6: [0xF0, 0x9F],
            7: [0x9F, 0x91],
            8: [0x91, 0x8B],
            9: Array("!".utf8),
        ])

        for emojiTokens in [[2, 3, 4, 5], [6, 4, 5], [2, 7, 5], [2, 3, 8]] {
            var det = NaiveStreamingDetokenizer(tokenizer: tokenizer)
            det.append(token: 1)
            XCTAssertEqual(det.next(), "Hi ")

            for id in emojiTokens.dropLast() {
                det.append(token: id)
                XCTAssertNil(det.next())
            }

            det.append(token: emojiTokens[emojiTokens.count - 1])
            XCTAssertEqual(det.next(), "\u{1F44B}")

            det.append(token: 9)
            XCTAssertEqual(det.next(), "!")
            XCTAssertNil(det.finish())

            let allTokens = [1] + emojiTokens + [9]
            let streamed = stream(allTokens, tokenizer)
            XCTAssertFalse(streamed.unicodeScalars.contains("\u{fffd}"))
            XCTAssertEqual(streamed, tokenizer.decode(tokenIds: allTokens))
        }
    }

    // MARK: segment length

    private func decodedTokens(streaming count: Int) -> Int {
        let tokenizer = DecodeCountingTokenizer(pieces: [1: "a"])
        _ = stream(Array(repeating: 1, count: count), tokenizer)
        return tokenizer.decodedTokens
    }

    /// A line without a newline costs time linear in its length.
    func testLongLineCostGrowsLinearly() {
        let short = decodedTokens(streaming: 2000)
        let long = decodedTokens(streaming: 4000)
        XCTAssertLessThan(Double(long) / Double(short), 2.2, "short \(short), long \(long)")
    }

    func testCarriageReturnLineFeedStartsANewSegment() {
        var det = NaiveStreamingDetokenizer(
            tokenizer: AppendOnlyTokenizer(pieces: [1: "a", 2: "\r\n"]))
        for _ in 0 ..< 10 {
            det.append(token: 1)
            _ = det.next()
            det.append(token: 2)
            _ = det.next()
        }
        XCTAssertEqual(det.segmentTokens, [2])
    }

    /// A segment doesn't start after a token that decodes to nothing, which gives the next word
    /// no context for its leading space.
    func testSegmentDoesNotStartAfterAnEmptyToken() {
        let tokenizer = WordPieceTokenizer(pieces: [1: "x", 2: "", 3: "\u{2581}cat"])
        let tokens = Array(repeating: 1, count: 63) + [2, 3]
        XCTAssertEqual(stream(tokens, tokenizer), tokenizer.decode(tokenIds: tokens))
    }

    /// A lone space piece decodes to nothing, so a segment doesn't start after it either: a
    /// zero-width joiner next would join the space and keep it from being dropped.
    func testSegmentDoesNotStartAfterASpacePiece() {
        let tokenizer = WordPieceTokenizer(pieces: [1: "x", 2: "\u{2581}", 3: "\u{200D}"])
        let tokens = Array(repeating: 1, count: 63) + [2, 3]
        XCTAssertEqual(stream(tokens, tokenizer), tokenizer.decode(tokenIds: tokens))
    }

    /// Segments that start mid-line keep the space before the next word.
    func testLongLineAcrossSegmentsMatchesFullDecode() {
        let tokenizer = WordPieceTokenizer(
            pieces: [1: "\u{2581}the", 2: "\u{2581}cat", 3: ",", 4: "\u{2581}sat"])
        let tokens = (0 ..< 500).map { [1, 2, 3, 4][$0 % 4] }
        XCTAssertEqual(stream(tokens, tokenizer), tokenizer.decode(tokenIds: tokens))
    }
}
