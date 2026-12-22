// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXDecisions
@testable import MLXVLM

struct OneJevTests {
    @Test func prompt() throws {
        let choice = try OneJevPrompt.suffix(
            .choice(
                " Which team? ",
                options: [
                    DecisionOption("billing", description: " Charges "), "technical",
                ]))
        #expect(
            choice.text
                == "Question: Which team?\n\nOptions:\nA. billing: Charges\nB. technical\n\nAnswer with one letter: A, B.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        #expect(OneJevPrompt.prefix("x").hasSuffix("<state>\nx\n</state>\n\n"))
        #expect(OneJevPrompt.labels.count == 256)
        #expect(OneJevPrompt.labels[26] == "AA")
        #expect(!OneJevPrompt.labels.contains("BQ"))
        let score = try OneJevPrompt.suffix(.score("", levels: ["low", "high"]))
        #expect(score.text.hasPrefix("Rate the state: Which level describes the state?"))
        #expect(score.text.contains("A. level 0: low\nB. level 1: high"))
    }

    @Test func booleanOrder() {
        let probabilities = OneJevPrompt.probabilities([1001, 1000], boolean: true)
        #expect(abs(probabilities[1] - 0.73105858) < 1e-7)
    }

    private struct SlotTokenizer: Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            if let index = OneJevPrompt.labels.firstIndex(of: text) { return [index] }
            return text.utf8.map { 256 + Int($0) }
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            OneJevPrompt.labels[tokenIds[0]]
        }

        func convertTokenToId(_ token: String) -> Int? { OneJevPrompt.labels.firstIndex(of: token) }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    @Test func onlyTheDecisionModelCanPageItsTiedTable() throws {
        let chat = try Qwen35ContinuationTests.makeModel(tied: true)
        #expect(chat.inputOnlyEmbeddings.isEmpty)
        let model = Qwen35(forDecisions: chat.config)
        let ids = MLXArray([Int32(1), 7, 42])
        let expected = model.embeddingRows(ids).asArray(Float.self)
        #if canImport(Darwin)
        let count = try prepareEmbeddingStorage(
            in: model, policy: .backed, directory: FileManager.default.temporaryDirectory)
        #expect(count == 1)
        eval(model)
        #expect(try model.memory().backed > 0)
        #endif
        #expect(model.embeddingRows(ids).asArray(Float.self) == expected)
    }

    @Test func visualTokensReplaceOnlyTheirEmbeddingRows() throws {
        let ids = MLXArray([Int32(1), 500, 7, 501, 500, 8], [2, 3])
        let features = MLXArray([Float(1), 2, 3, 4, 5, 6], [3, 2])
        let (result, indices) = try Qwen3VL.mergeInputIdsWithImageFeatures(
            imageFeatures: features, inputEmbeds: .zeros([2, 3, 2]), inputIds: ids,
            imageTokenIndex: 500, videoTokenIndex: 501)
        #expect(indices == [1, 3, 4])
        #expect(result.asArray(Float.self) == [0, 0, 1, 2, 0, 0, 3, 4, 5, 6, 0, 0])
        #expect(throws: (any Error).self) {
            _ = try Qwen3VL.mergeInputIdsWithImageFeatures(
                imageFeatures: features, inputEmbeds: .zeros([2, 3, 2]), inputIds: ids,
                imageTokenIndex: 500, videoTokenIndex: 502)
        }
    }

    @Test func sharedStateMatchesIndependentQuestions() async throws {
        let base = try Qwen35ContinuationTests.makeModel(tied: true)
        let tokenizer = SlotTokenizer()
        let processor = Qwen3VLProcessor(
            .init(qwen35VisionConfiguration: base.config.visionConfiguration), tokenizer: tokenizer)
        let model = try OneJev(base, processor: processor, tokenizer: tokenizer)
        eval(model)
        let container = DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: "tiny")
        let team = DecisionQuestion.choice("Team?", options: ["a", "b", "c"])
        let refund = DecisionQuestion.bool("Refund?")
        let cold = try await container.memory()
        let first = try await container.predict(state: "x", questions: ["team": team])
        let warm = try await container.memory()
        #expect(warm.model > cold.model)
        let other = try await container.predict(state: "different state", questions: ["team": team])
        let uncached = try await container.predict(
            state: "different state", questions: ["team": team], options: .init(tokenBudget: 64))
        #expect(try await container.memory() == warm)
        for (lhs, rhs) in zip(other.answers[0].probabilities, uncached.answers[0].probabilities) {
            #expect(abs(lhs - rhs) < 1e-4)
        }
        let second = try await container.predict(state: "x", questions: ["refund": refund])
        for budget in [16384, 64] {
            let both = try await container.predict(
                state: "x", questions: ["team": team, "refund": refund],
                options: .init(tokenBudget: budget))
            #expect(
                both.inputTokens == first.inputTokens + second.inputTokens
                    - OneJevPrompt.prefix("x").utf8.count)
            for (answer, reference) in zip(both.answers, first.answers + second.answers) {
                #expect(answer.name == reference.name)
                let errors = zip(answer.probabilities, reference.probabilities).map { abs($0 - $1) }
                #expect((errors.max() ?? 1) < 1e-4)
            }
        }
    }

    @Test func headerCacheDoesNotBlockWeightUpdates() async throws {
        let base = try Qwen35ContinuationTests.makeModel(tied: true)
        let tokenizer = SlotTokenizer()
        let processor = Qwen3VLProcessor(
            .init(qwen35VisionConfiguration: base.config.visionConfiguration), tokenizer: tokenizer)
        let model = try OneJev(base, processor: processor, tokenizer: tokenizer)
        eval(model)
        // Snapshot the weights before the header cache exists.
        let weights = model.parameters()
        let container = DecisionModelContainer(model: model, tokenizer: tokenizer)
            .decisionContainer(modelID: "tiny")
        let cold = try await container.memory()
        _ = try await container.predict(
            state: "x", questions: ["team": .choice("Team?", options: ["a", "b", "c"])])
        #expect(try await container.memory().model > cold.model)
        // The retained header is memory, not a parameter: reloading weights after the
        // first request (e.g. LoRA) must still validate.
        try model.update(parameters: weights, verify: .all)
    }
}
