// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXEmbedders

struct DistilBertTests {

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
    /// `distilbert-base-uncased` also ships its masked-language head.
    @Test(arguments: [false, true])
    func distilBertLoadsACheckpointWithoutAPooler(withLanguageHead: Bool) async throws {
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
        if withLanguageHead {
            weights["vocab_transform.weight"] = MLXArray.zeros([8, 8])
            weights["vocab_transform.bias"] = MLXArray.zeros([8])
            weights["vocab_layer_norm.weight"] = MLXArray.ones([8])
            weights["vocab_layer_norm.bias"] = MLXArray.zeros([8])
            weights["vocab_projector.bias"] = MLXArray.zeros([20])
        }

        try model.update(
            parameters: ModuleParameters.unflattened(try model.sanitize(weights: weights)),
            verify: [.all])
    }
}
