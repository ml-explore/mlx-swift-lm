// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXEmbedders
@testable import MLXLMCommon

/// Embedder and reranker behavior checked against Sentence Transformers, the Hugging Face
/// BERT models, and the reference Nomic BERT.
struct EmbedderReferenceTests {

    // MARK: - Pooling

    private func output(_ values: [Float], width: Int = 1, pooled: [Float]? = nil)
        -> EmbeddingModelOutput
    {
        EmbeddingModelOutput(
            hiddenStates: MLXArray(values).reshaped(1, values.count / width, width),
            pooledOutput: pooled.map { MLXArray($0).reshaped(1, -1) })
    }

    private func values(_ array: MLXArray) -> [Float] {
        array.reshaped(-1).asArray(Float.self)
    }

    @Test
    func maxPoolingIgnoresPadding() {
        let pooled = Pooling(strategy: .max)(
            output([-5, -2, 8]), mask: MLXArray([Int32(1), 1, 0]).reshaped(1, 3))
        #expect(values(pooled) == [-2])
    }

    /// A row without tokens pools to zero, also in half precision, where the padding value
    /// would round to `-inf`.
    @Test
    func maxPoolingOfARowWithoutTokensIsZero() {
        let hiddenStates = MLXArray([Float(-1), 2, -3, 4]).reshaped(1, 2, 2).asType(.float16)
        let pooled = Pooling(strategy: .max)(
            EmbeddingModelOutput(hiddenStates: hiddenStates, pooledOutput: nil),
            mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled.asType(.float32)) == [0, 0])
    }

    @Test
    func lastPoolingFindsTheLastTokenAfterLeftPadding() {
        let pooled = Pooling(strategy: .last)(
            output([0, 1, 2]), mask: MLXArray([Int32(0), 1, 1]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func lastPoolingFindsTheLastTokenBeforeRightPadding() {
        let pooled = Pooling(strategy: .last)(
            output([1, 2, 0]), mask: MLXArray([Int32(1), 1, 0]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func lastPoolingOfARowWithoutTokensIsZero() {
        let pooled = Pooling(strategy: .last)(
            output([2, 4, 6, 8], width: 2), mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled) == [0, 0])
    }

    @Test
    func meanPoolingOfARowWithoutTokensIsZero() {
        let pooled = Pooling(strategy: .mean)(
            output([2, 4, 6, 8], width: 2), mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(pooled) == [0, 0])
    }

    /// An encoder returns NaN for a row whose every position is masked.
    @Test
    func meanPoolingOfAMaskedRowIgnoresItsHiddenStates() {
        let pooled = Pooling(strategy: .mean)(
            output([.nan, .nan, 6, 8], width: 2),
            mask: MLXArray([Int32(0), 1]).reshaped(1, 2))
        #expect(values(pooled) == [6, 8])
        let empty = Pooling(strategy: .mean)(
            output([.nan, .nan, .nan, .nan], width: 2),
            mask: MLXArray([Int32(0), 0]).reshaped(1, 2))
        #expect(values(empty) == [0, 0])
    }

    @Test
    func meanPoolingAcceptsABooleanMask() {
        let pooled = Pooling(strategy: .mean)(
            output([1, 3, 100]), mask: MLXArray([true, true, false]).reshaped(1, 3))
        #expect(values(pooled) == [2])
    }

    @Test
    func meanPoolingWeighsAFractionalMask() {
        let pooled = Pooling(strategy: .mean)(
            output([1, 3]), mask: MLXArray([Float(1), 0.5]).reshaped(1, 2))
        // (1 * 1 + 0.5 * 3) / 1.5; a 0/1 mask would give 2.
        #expect(abs(values(pooled)[0] - 5 / 3) < 1e-5)
    }

    private func pooling(_ modes: String) throws -> Pooling {
        let json = #"{"word_embedding_dimension": 2, \#(modes)}"#
        return Pooling(
            config: try JSONDecoder().decode(PoolingConfiguration.self, from: Data(json.utf8)))
    }

    /// Sentence Transformers' CLS mode takes the first token, not a model's pooler output.
    @Test
    func clsModeTakesTheFirstTokenState() throws {
        let pooled = try pooling(#""pooling_mode_cls_token": true"#)(
            output([2, 4, 6, 8], width: 2, pooled: [0.2, 0.4]))
        #expect(values(pooled) == [2, 4])
    }

    /// Sentence Transformers concatenates the enabled modes: CLS, max, mean, last.
    @Test
    func enabledModesAreConcatenated() throws {
        let pooled = try pooling(
            #""pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": true"#)(
                output([2, 4, 6, 8], width: 2))
        #expect(values(pooled) == [6, 8, 4, 6])
    }

    // MARK: - Nomic BERT

    private func nomic(_ extra: String = "") throws -> NomicBertModel {
        let json = """
            {
              "vocab_size": 50, "n_embd": 32, "n_head": 4, "n_layer": 1, "n_inner": 64,
              "max_position_embeddings": 16, "max_trained_positions": 16,
              "rotary_emb_fraction": 1.0, "type_vocab_size": 2\(extra)
            }
            """
        return NomicBertModel(
            try JSONDecoder().decode(NomicBertConfiguration.self, from: Data(json.utf8)))
    }

    /// Rotary positions have no table to run past, so long inputs are not cut.
    @Test
    func rotaryNomicReadsPastMaxPositionEmbeddings() throws {
        let model = try nomic()
        let ids = MLXArray((0 ..< 20).map { Int32(3 + $0) }).reshaped(1, -1)

        #expect(model.maxPositionEmbeddings == nil)
        #expect(model(ids).hiddenStates!.dim(1) == 20)
    }

    /// The scaling factor only raises the base beyond the trained length.
    @Test
    func scalingFactorLeavesInputsWithinTheTrainedLengthUnchanged() throws {
        let plain = try nomic()
        let scaled = try nomic(#", "rotary_scaling_factor": 2.0"#)
        try scaled.update(parameters: plain.parameters(), verify: [.noUnusedKeys])
        let ids = MLXArray([Int32(3), 7, 9, 11, 13, 15]).reshaped(1, -1)

        let difference = abs(plain(ids).hiddenStates! - scaled(ids).hiddenStates!).max()
        #expect(difference.item(Float.self) < 1e-6)
    }

    /// Beyond the trained length the base becomes
    /// `base * (s * L / Lmax - (s - 1)) ^ (d / (d - 2))`, as in the reference.
    @Test
    func scalingFactorRaisesTheBaseBeyondTheTrainedLength() throws {
        // 20 tokens, a trained length of 16, a factor of 2, a head size of 8 and Nomic's
        // default base of 1000.
        let base = 1_000 * pow(Float(2 * 20) / 16 - 1, Float(8) / 6)
        let scaled = try nomic(#", "rotary_scaling_factor": 2.0"#)
        let expected = try nomic(#", "rotary_emb_base": \#(base)"#)
        let unscaled = try nomic()
        try expected.update(parameters: scaled.parameters(), verify: [.noUnusedKeys])
        try unscaled.update(parameters: scaled.parameters(), verify: [.noUnusedKeys])
        let ids = MLXArray((0 ..< 20).map { Int32(3 + $0) }).reshaped(1, -1)

        let output = scaled(ids).hiddenStates!
        let difference = abs(output - expected(ids).hiddenStates!).max().item(Float.self)
        let control = abs(output - unscaled(ids).hiddenStates!).max().item(Float.self)
        #expect(difference < 1e-5)
        #expect(control > 1e-3)
    }

    // MARK: - Model registry and rerankers

    @Test
    func distilBertConfigurationCreatesADistilBertModel() async throws {
        let json = """
            {"model_type": "distilbert", "dim": 32, "n_heads": 4, "hidden_dim": 64,
             "n_layers": 1, "vocab_size": 50, "max_position_embeddings": 64}
            """
        let model = try await EmbedderTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: "distilbert")
        #expect(model is DistilBertModel)
    }

    /// Hugging Face DistilBERT checkpoints have no pooler, and loading checks every key.
    @Test
    func distilBertLoadsACheckpointWithoutAPooler() async throws {
        let json = """
            {"model_type": "distilbert", "dim": 8, "n_heads": 2, "hidden_dim": 16,
             "n_layers": 1, "vocab_size": 20, "max_position_embeddings": 12}
            """
        let model = try await EmbedderTypeRegistry.shared.createModel(
            configuration: Data(json.utf8), modelType: "distilbert")
        var weights: [String: MLXArray] = [
            "distilbert.embeddings.word_embeddings.weight": MLXArray.zeros([20, 8]),
            "distilbert.embeddings.position_embeddings.weight": MLXArray.zeros([12, 8]),
            "distilbert.embeddings.LayerNorm.weight": MLXArray.ones([8]),
            "distilbert.embeddings.LayerNorm.bias": MLXArray.zeros([8]),
        ]
        let layer = "distilbert.transformer.layer.0."
        for name in ["q_lin", "k_lin", "v_lin", "out_lin"] {
            weights[layer + "attention.\(name).weight"] = MLXArray.zeros([8, 8])
            weights[layer + "attention.\(name).bias"] = MLXArray.zeros([8])
        }
        for name in ["sa_layer_norm", "output_layer_norm"] {
            weights[layer + "\(name).weight"] = MLXArray.ones([8])
            weights[layer + "\(name).bias"] = MLXArray.zeros([8])
        }
        weights[layer + "ffn.lin1.weight"] = MLXArray.zeros([16, 8])
        weights[layer + "ffn.lin1.bias"] = MLXArray.zeros([16])
        weights[layer + "ffn.lin2.weight"] = MLXArray.zeros([8, 16])
        weights[layer + "ffn.lin2.bias"] = MLXArray.zeros([8])

        try model.update(
            parameters: ModuleParameters.unflattened(try model.sanitize(weights: weights)),
            verify: [.all])
    }

    /// A token count past 256 does not survive bfloat16, so the weights are summed in the
    /// mask's own type.
    @Test
    func meanOfOnesStaysOneInBFloat16() {
        let output = EmbeddingModelOutput(
            hiddenStates: MLXArray.ones([1, 257, 4], dtype: .bfloat16), pooledOutput: nil)
        let pooled = Pooling(strategy: .mean)(output, mask: MLXArray.ones([1, 257]))
        #expect(pooled.asType(.float32).max().item(Float.self) == 1)
        #expect(pooled.asType(.float32).min().item(Float.self) == 1)
    }

    /// Two positive-looking labels are ambiguous; the documentation promises rejection.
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
