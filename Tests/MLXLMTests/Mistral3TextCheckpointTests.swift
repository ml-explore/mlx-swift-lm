// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A Ministral 3 checkpoint carries a vision tower and a projector that the text model drops.
@Suite(.serialized)
struct Mistral3TextCheckpointTests {
    private let configuration = """
        {
            "model_type": "mistral3", "hidden_size": 16, "num_hidden_layers": 2,
            "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "rms_norm_eps": 1e-5, "vocab_size": 32, "tie_word_embeddings": true,
            "layer_types": ["full_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
        }
        """

    /// Saves the text tensors under `language_model.` next to the tensors the model drops, as a
    /// converted checkpoint lays them out.
    private func writeCheckpoint(
        for model: Mistral3TextModel, in directory: URL
    ) throws -> URL {
        var weights: [String: MLXArray] = [:]
        for (name, value) in model.parameters().flattened() {
            weights["language_model." + name] = value
        }
        weights["vision_tower.transformer.layers.0.attention.q_proj.weight"] = MLXArray.zeros([
            2, 2,
        ])
        weights["multi_modal_projector.linear_1.weight"] = MLXArray.zeros([2, 2])
        let url = directory.appendingPathComponent("model.safetensors")
        try save(arrays: weights, url: url)
        return url
    }

    private func makeDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("Mistral3TextCheckpointTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    @Test("the loader does not read the vision tower or the projector")
    func visionTensorsAreNotRead() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = Mistral3TextModel(
            try JSONDecoder().decode(Mistral3TextConfiguration.self, from: Data(configuration.utf8))
        )
        let url = try writeCheckpoint(for: model, in: directory)

        let read = try loadModelCheckpoint(
            urls: [url], excludedNamespaces: model.excludedCheckpointNamespaces
        ).weights.keys

        #expect(!read.contains { $0.hasPrefix("vision_tower") })
        #expect(!read.contains { $0.hasPrefix("multi_modal_projector") })
    }

    @Test("the text tensors still load from the same checkpoint")
    func textTensorsStillLoad() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = Mistral3TextModel(
            try JSONDecoder().decode(Mistral3TextConfiguration.self, from: Data(configuration.utf8))
        )
        _ = try writeCheckpoint(for: model, in: directory)

        try loadWeights(modelDirectory: directory, model: model)

        let loaded = Set(model.parameters().flattened().map(\.0))
        #expect(loaded.contains("model.embed_tokens.weight"))
    }
}
