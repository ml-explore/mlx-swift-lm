// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXEmbedders
@testable import MLXLMCommon

/// Checks on the labels and special tokens a reranker depends on.
struct RerankerInputChecksTests {

    /// Two positive-looking labels are ambiguous, so neither one is used.
    @Test
    func ambiguousPositiveLabelsHaveNoScorePolicy() throws {
        let json = """
            {"model_type": "bert", "hidden_size": 32, "num_attention_heads": 4,
             "intermediate_size": 64, "num_hidden_layers": 1, "vocab_size": 50,
             "max_position_embeddings": 64, "num_labels": 3,
             "architectures": ["BertForSequenceClassification"],
             "id2label": {"0": "irrelevant", "1": "relevant", "2": "positive"}}
            """
        let config = try JSONDecoder().decode(BertConfiguration.self, from: Data(json.utf8))
        #expect(config.encoderRerankerConfiguration.scorePolicy == nil)
    }

    /// A tokenizer that maps any missing token to `[UNK]`, as BERT tokenizers do.
    @Test
    func aSpecialTokenMissingFromTheVocabularyIsReported() throws {
        let tokenizer = UnknownMappingTokenizer(vocabulary: ["[UNK]": 0, "[CLS]": 1, "a": 2])
        do {
            _ = try BERTRerankerInputProcessor().encode(
                query: "a", document: "a", tokenizer: tokenizer, maxInputTokens: nil,
                truncation: .truncate)
            Issue.record("Expected missingSpecialToken")
        } catch RerankerError.missingSpecialToken(let token) {
            #expect(token == "[SEP]")
        }
    }

    @Test
    func aClassifierTokenMissingFromTheVocabularyIsReported() throws {
        let tokenizer = UnknownMappingTokenizer(vocabulary: ["[UNK]": 0, "yes": 1])
        do {
            _ = try CausalRerankerScoring.margin(positive: "yes", negative: "no")
                .defaultPolicy(tokenizer: tokenizer)
            Issue.record("Expected missingClassifierToken")
        } catch RerankerError.missingClassifierToken(let token) {
            #expect(token == "no")
        }
    }
}

private struct UnknownMappingTokenizer: Tokenizer {
    let vocabulary: [String: Int]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        [vocabulary[text] ?? 0]
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { vocabulary[token] ?? 0 }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { "[UNK]" }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
