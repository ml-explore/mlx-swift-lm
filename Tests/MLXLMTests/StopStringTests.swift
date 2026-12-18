// Copyright © 2026 Apple Inc.

import Foundation
import MLXLLM
import MLXVLM
import XCTest

@testable import MLXLMCommon

final class StopStringTests: XCTestCase {

    func testGenerationConfigDecodesStopStringsArray() throws {
        let data = Data(
            """
            {
              "eos_token_id": [1, 2],
              "stop_strings": ["<|im_end|>", "<end_of_turn>"]
            }
            """.utf8)

        let config = try JSONDecoder().decode(GenerationConfigFile.self, from: data)

        XCTAssertEqual(config.eosTokenIds?.values, [1, 2])
        XCTAssertEqual(config.stopStrings, ["<|im_end|>", "<end_of_turn>"])
    }

    func testGenerationConfigDecodesSingleStopStringAndStopAlias() throws {
        let data = Data(
            """
            {
              "stop_strings": "<turn|>",
              "stop": ["<fallback>"]
            }
            """.utf8)

        let config = try JSONDecoder().decode(GenerationConfigFile.self, from: data)

        XCTAssertEqual(config.stopStrings, ["<turn|>", "<fallback>"])
    }

    func testGenerationConfigAppliesCheckpointSamplingDefaults() throws {
        let data = Data(
            """
            {
              "temperature": 0.1,
              "top_p": 0.95,
              "top_k": 50,
              "min_p": 0.02,
              "repetition_penalty": 1.1
            }
            """.utf8)

        let config = try JSONDecoder().decode(GenerationConfigFile.self, from: data)
        let defaults = config.applyingSamplingDefaults()

        XCTAssertEqual(defaults.temperature, 0.1)
        XCTAssertEqual(defaults.topP, 0.95)
        XCTAssertEqual(defaults.topK, 50)
        XCTAssertEqual(defaults.minP, 0.02)
        XCTAssertEqual(defaults.repetitionPenalty, 1.1)
    }

    func testModelConfigurationResolutionFallsBackToExtraEOSTokens() {
        let config = ModelConfiguration(
            id: "org/model",
            extraEOSTokens: ["<extra>"],
            eosTokenIds: [7]
        )

        let resolved = config.resolved(
            modelDirectory: URL(filePath: "/tmp/model"),
            tokenizerDirectory: URL(filePath: "/tmp/tokenizer")
        )

        XCTAssertNil(config.stopStrings)
        XCTAssertEqual(config.effectiveStopStrings, ["<extra>"])
        XCTAssertEqual(resolved.extraEOSTokens, ["<extra>"])
        XCTAssertEqual(resolved.stopStrings, ["<extra>"])
        XCTAssertEqual(resolved.eosTokenIds, [7])
    }

    func testModelConfigurationResolutionPreservesExplicitStopStrings() {
        let config = ModelConfiguration(
            id: "org/model",
            extraEOSTokens: ["<extra>"],
            stopStrings: ["<stop>"]
        )

        let resolved = config.resolved(
            modelDirectory: URL(filePath: "/tmp/model"),
            tokenizerDirectory: URL(filePath: "/tmp/tokenizer")
        )

        XCTAssertEqual(config.stopStrings, Set(["<stop>"]))
        XCTAssertEqual(config.effectiveStopStrings, ["<stop>"])
        XCTAssertEqual(resolved.stopStrings, ["<stop>"])
    }

    func testModelConfigurationResolutionPreservesExplicitEmptyStopStrings() {
        let config = ModelConfiguration(
            id: "org/model",
            extraEOSTokens: ["<extra>"],
            stopStrings: []
        )

        let resolved = config.resolved(
            modelDirectory: URL(filePath: "/tmp/model"),
            tokenizerDirectory: URL(filePath: "/tmp/tokenizer")
        )

        XCTAssertEqual(config.stopStrings, Set<String>())
        XCTAssertEqual(config.effectiveStopStrings, [])
        XCTAssertEqual(resolved.stopStrings, [])
    }

    func testStopStringSplitAcrossChunksStopsAndIsNotEmitted() {
        var filter = StopStringFilter(stopStrings: ["<stop>"])

        let first = filter.process("hel")
        let second = filter.process("lo<")
        let third = filter.process("stop")
        let fourth = filter.process(">hidden")
        let fifth = filter.process("tail")

        XCTAssertEqual(first.text, "hel")
        XCTAssertFalse(first.stopped)
        XCTAssertEqual(second.text, "lo")
        XCTAssertFalse(second.stopped)
        XCTAssertNil(third.text)
        XCTAssertFalse(third.stopped)
        XCTAssertNil(fourth.text)
        XCTAssertTrue(fourth.stopped)
        XCTAssertNil(fifth.text)
        XCTAssertTrue(fifth.stopped)
    }

    func testTokenLoopStopsOnStopStringAcrossDecodedTokenChunks() {
        let tokenizer = DeterministicStopStringTokenizer(decoding: [
            1: "hel",
            2: "lo<",
            3: "stop",
            4: ">hidden",
            5: "tail",
        ])
        let result = runStopStringLoop(
            tokens: [1, 2, 3, 4, 5],
            tokenizer: tokenizer,
            stopStrings: ["<stop>"]
        )

        XCTAssertEqual(result.chunks, ["hel", "lo"])
        XCTAssertEqual(result.consumedTokens, 4)
        guard case .stop = result.stopReason else {
            XCTFail("expected stop reason, got \(result.stopReason)")
            return
        }
    }

    func testStopStringFilterFlushesBufferedSuffixWhenNoStopArrives() {
        var filter = StopStringFilter(stopStrings: ["<stop>"])

        let first = filter.process("hello<")
        let second = filter.process("world")

        XCTAssertEqual(first.text, "hello")
        XCTAssertFalse(first.stopped)
        XCTAssertEqual(second.text, "<world")
        XCTAssertFalse(second.stopped)
        XCTAssertNil(filter.finish())
    }

    /// "\r\n" is a single Character, so a "\r" ending one chunk must be held as a scalar.
    /// "\r\n" is one character, so a "\n" stop inside it was found only when the two arrived in
    /// separate chunks.
    func testStopInsideACharacterDoesNotDependOnChunking() {
        for (stop, text) in [
            ("\n", "a\r\n b"), ("\r", "a\r\n b"), ("e\u{301}", "xe\u{301}\u{301}y"),
        ] {
            var whole = StopStringFilter(stopStrings: [stop])
            let wholeResult = whole.process(text)
            var split = StopStringFilter(stopStrings: [stop])
            var splitText = ""
            var splitStopped = false
            for scalar in text.unicodeScalars where !splitStopped {
                let result = split.process(String(scalar))
                splitText += result.text ?? ""
                splitStopped = result.stopped
            }
            XCTAssertTrue(wholeResult.stopped, "\(stop.debugDescription) in one chunk")
            XCTAssertTrue(splitStopped, "\(stop.debugDescription) scalar by scalar")
            XCTAssertEqual(
                wholeResult.text.map { Array($0.unicodeScalars) },
                splitText.isEmpty ? nil : Array(splitText.unicodeScalars), stop.debugDescription)
        }
    }

    func testCarriageReturnLineFeedStopsWhenSplitAcrossChunks() {
        var filter = StopStringFilter(stopStrings: ["\r\n"])

        let first = filter.process("ab\r")
        let second = filter.process("\ncd")

        XCTAssertEqual(first.text, "ab")
        XCTAssertFalse(first.stopped)
        XCTAssertNil(second.text)
        XCTAssertTrue(second.stopped)
    }

    func testHeldCarriageReturnIsReleasedWhenTheStopDoesNotFollow() {
        var filter = StopStringFilter(stopStrings: ["\r\n"])

        let first = filter.process("ab\r")
        let second = filter.process("cd")

        XCTAssertEqual(first.text, "ab")
        XCTAssertEqual(second.text, "\rcd")
        XCTAssertFalse(second.stopped)
    }

    /// The stop matches under canonical equivalence, so the held text must too.
    func testDecomposedTextIsHeldForAComposedStopString() {
        var filter = StopStringFilter(stopStrings: ["\u{E9}x"])

        let first = filter.process("ab" + "e\u{301}")
        let second = filter.process("x")

        XCTAssertEqual(first.text, "ab")
        XCTAssertTrue(second.stopped)
    }

    func testEmptyStopStringsAreIgnored() {
        var filter = StopStringFilter(stopStrings: [""])

        let result = filter.process("visible")

        XCTAssertEqual(result.text, "visible")
        XCTAssertFalse(result.stopped)
    }

    func testStandardDecoderAppliesStopStringsBeforeToolCallParsing() {
        let tokenizer = DeterministicStopStringTokenizer(decoding: [
            1: #"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#
        ])
        var decoder = StandardTokenStreamDecoder(
            tokenizer: tokenizer,
            format: .json,
            tools: nil,
            stopStrings: ["arguments"])
        var stopped = false
        var toolCalls: [ToolCall] = []

        let continued = decoder.push(1) { event in
            switch event {
            case .reasoning:
                return true
            case .response:
                return true
            case .toolCall(let toolCall):
                toolCalls.append(toolCall)
                return true
            case .protocolError, .rejectedToolCall:
                return true
            case .stop:
                stopped = true
                return false
            }
        }

        XCTAssertFalse(continued)
        XCTAssertTrue(stopped)
        XCTAssertTrue(toolCalls.isEmpty)
    }

    func testKnownRegistryEntriesExposeFamilyStopDefaults() {
        assertStops(LLMRegistry.gemma3_1B_qat_4bit, "<end_of_turn>")
        assertStops(LLMRegistry.gemma3n_E4B_it_lm_4bit, "<end_of_turn>")
        assertStops(LLMRegistry.gemma4_e2b_it_4bit, "<turn|>")
        assertStops(LLMRegistry.qwen3_0_6b_4bit, "<|im_end|>")
        assertStops(LLMRegistry.qwen3_5_2b_4bit, "<|im_end|>")
        assertStops(LLMRegistry.phi3_5_4bit, "<|end|>")
        assertStops(LLMRegistry.phi3_5MoE, "<|end|>")
        assertStops(LLMRegistry.llama3_8B_4bit, "<|eot_id|>")
        assertStops(LLMRegistry.llama3_2_3B_4bit, "<|eot_id|>")

        assertStops(VLMRegistry.gemma3_4B_qat_4bit, "<end_of_turn>")
        assertStops(VLMRegistry.qwen2VL2BInstruct4Bit, "<|im_end|>")
        assertStops(VLMRegistry.qwen3VL4BInstruct8Bit, "<|im_end|>")
        assertStops(VLMRegistry.qwen3_5_27B_4bit, "<|im_end|>")
    }

    private func assertStops(
        _ configuration: ModelConfiguration,
        _ token: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertTrue(configuration.extraEOSTokens.contains(token), file: file, line: line)
        XCTAssertTrue(configuration.effectiveStopStrings.contains(token), file: file, line: line)
        XCTAssertNil(configuration.stopStrings, file: file, line: line)
    }
}

private func runStopStringLoop(
    tokens: [Int],
    tokenizer: Tokenizer,
    stopStrings: Set<String>
) -> (chunks: [String], consumedTokens: Int, stopReason: GenerateStopReason) {
    var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
    var filter = StopStringFilter(stopStrings: stopStrings)
    var chunks: [String] = []
    var consumedTokens = 0

    for token in tokens {
        consumedTokens += 1
        detokenizer.append(token: token)
        guard let chunk = detokenizer.next() else {
            continue
        }
        let result = filter.process(chunk)
        if let text = result.text {
            chunks.append(text)
        }
        if result.stopped {
            return (chunks, consumedTokens, .stop)
        }
    }

    if let text = filter.finish() {
        chunks.append(text)
    }
    return (chunks, consumedTokens, .length)
}

private struct DeterministicStopStringTokenizer: Tokenizer {
    let decoding: [Int: String]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        []
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { decoding[$0] ?? "" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        decoding[id]
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}
