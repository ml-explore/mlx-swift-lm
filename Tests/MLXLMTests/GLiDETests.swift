// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import Testing

@testable import MLXDecisions

struct GLiDETests {
    private let config = GLiDEConfiguration(
        backbone: "encoder", attention_mode: "noncausal_bidirectional_encoder",
        pooling: "last", prompt_format: "quick-empty-think-medium-v1", prompt_layout: "std",
        format_version: 1, max_len: 7999, trunc_head: 1024, temperature: 1,
        codes: ["A", "B", "C", "D"] + (4 ..< 255).map(String.init))

    @Test func routingRequiresDecisionMetadata() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"model_type":"modernbert"}"#.utf8).write(
            to: dir.appendingPathComponent("config.json"))
        let factory = DecisionModelFactory.shared
        #expect(try await !factory.supports(dir))
        let file = dir.appendingPathComponent("decision_config.json")
        try JSONEncoder().encode(config).write(to: file)
        #expect(try await factory.supports(dir))
        let data = try String(contentsOf: file, encoding: .utf8)
        try Data(data.replacingOccurrences(of: "last", with: "cls").utf8).write(to: file)
        #expect(try await !factory.supports(dir))
        // A present but malformed sidecar is an error, not an unsupported model.
        try Data(#"{"format_version": 1,"#.utf8).write(to: file)
        await #expect {
            try await factory.supports(dir)
        } throws: { error in
            if case ModelFactoryError.configurationDecodingError(
                "decision_config.json", _, _) = error
            {
                return true
            }
            return false
        }
    }

    @Test func truncationPreservesAnswerCue() {
        #expect(config.wrap([1, 2], cls: 50281, sep: 50282) == [50281, 1, 2, 50282])
        let ids = config.wrap(Array(0 ..< 8000), cls: 50281, sep: 50282)
        #expect(ids.count == 7999)
        #expect(ids[1024] == 1023)
        #expect(ids[1025] == 1027)
        #expect(ids.suffix(2) == [7999, 50282])
    }

    @Test func referencePrompts() throws {
        // The model card's example, as Fastino's Prompter renders it with render_tokenizer.
        let state: DecisionState = .json([
            "ticket": "I was charged twice for order #4821 and the second charge is still pending.",
            "customer_tier": "gold",
        ])
        let intent = DecisionQuestion.choice(
            "What does the customer want?",
            options: [
                DecisionOption("refund", description: "Get money back"),
                DecisionOption("cancel", description: "Cancel the order"),
                DecisionOption("track", description: "Track a delivery"),
                DecisionOption("other", description: "Something else"),
            ])
        let rendered = try config.prompt(
            state: state.serialized(indent: nil), named: .init(name: "intent", question: intent))
        #expect(rendered.1 == 4)
        #expect(
            rendered.0 == """
                <|im_start|>user
                Context:
                {"ticket": "I was charged twice for order #4821 and the second charge is still pending.", "customer_tier": "gold"}

                Question: What does the customer want?

                Options:
                (A) refund: Get money back
                (B) cancel: Cancel the order
                (C) track: Track a delivery
                (D) other: Something else

                Think it through briefly, then answer with the option letter only.<|im_end|>
                <|im_start|>assistant
                <think>

                </think>

                Answer: (
                """)

        func prompt(_ question: DecisionQuestion) throws -> String {
            try config.prompt(
                state: "Mi piace molto!", named: .init(name: "sentiment", question: question)
            ).0
        }
        #expect(try prompt(.bool("OK?", whenFalse: "")).contains("(A) true: Yes\n(B) false: No"))
        #expect(
            try prompt(.score("Rate", levels: ["low", "high"])).contains("(A) 0: low\n(B) 1: high"))
        // Python strips the body's trailing white space before the closing instruction.
        #expect(
            try prompt(.score("Rate", levels: ["low", ""])).contains(
                "(B) 1:\n\nThink it through"))
        #expect(throws: DecisionError.optionsDoNotFit(name: "sentiment")) {
            try prompt(.choice("?", options: (0 ... 255).map { DecisionOption(String($0)) }))
        }
    }

    @Test func paddedBatchMatchesSingleQuestions() async throws {
        let encoder: [String: Any] = [
            "model_type": "modernbert", "vocab_size": 64, "hidden_size": 64,
            "intermediate_size": 64, "num_hidden_layers": 4, "num_attention_heads": 2,
            "local_attention": 8, "cls_token_id": 1, "sep_token_id": 2, "pad_token_id": 3,
        ]
        let model = try GLiDE(
            configurationData: JSONSerialization.data(withJSONObject: encoder), config: config)
        let weights = model.parameters().flattened().sorted { $0.0 < $1.0 }.enumerated().map {
            index, entry in
            let (name, value) = entry
            return (
                name,
                value.ndim == 2
                    ? MLXRandom.normal(value.shape, scale: 0.1, key: MLXRandom.key(UInt64(index)))
                    : value
            )
        }
        try model.update(
            parameters: .unflattened(Dictionary(uniqueKeysWithValues: weights)), verify: .all)
        func request() -> DecisionRequest {
            DecisionRequest(
                state: "I was charged twice",
                questions: [
                    "refund": .bool("Refund?"),
                    "team": .choice(
                        "Which team should handle this customer request today?",
                        options: ["billing", "technical", "fraud"]),
                    "urgency": .score("Urgent?", levels: ["no", "yes"]),
                ])
        }
        let tokenizer = PseudoWordTokenizer(vocabularySize: 64)
        let together = try await model.decisionProbabilities(
            request(), tokenizer: tokenizer, options: .init())
        let alone = try await model.decisionProbabilities(
            request(), tokenizer: tokenizer, options: .init(tokenBudget: 1))
        #expect(together.inputTokens == alone.inputTokens)
        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 1e-3)
        for (a, b) in zip(together.probabilities, alone.probabilities) {
            #expect(a.count == b.count)
            #expect(zip(a, b).allSatisfy { abs($0 - $1) <= tolerance }, "\(a) vs \(b)")
        }
    }
}
