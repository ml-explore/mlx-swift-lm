// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

/// Adapters on Mistral 3 with packed FP8 weights, against the same model with decoded weights.
@Suite("Adapters on FP8 linear layers")
struct FP8AdapterTests {

    private static func model() throws -> Mistral3TextModel {
        let configuration = Data(
            """
            {
                "model_type": "mistral3",
                "hidden_size": 32, "num_hidden_layers": 2, "intermediate_size": 64,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                "rms_norm_eps": 1e-5, "vocab_size": 64, "tie_word_embeddings": false,
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
            }
            """.utf8)
        return Mistral3TextModel(
            try JSONDecoder().decode(Mistral3TextConfiguration.self, from: configuration))
    }

    /// A model loaded from FP8 weights, and one that holds their decoded values.
    private static func models() async throws -> (packed: Mistral3TextModel, Mistral3TextModel) {
        let (packed, decoded) = (try model(), try model())
        var expected = [String: MLXArray]()
        var weights = [String: MLXArray]()
        for (key, value) in decoded.parameters().flattened() {
            let value = value.asType(.bfloat16)
            (expected[key], weights[key]) = (value, value)
            guard key.hasSuffix("_proj.weight") else { continue }
            let scale = MLXArray(0.25 + 0.125 * Float(weights.count % 8)).asType(.bfloat16)
            weights[key] = toFP8(value)
            weights["\(key)_scale_inv"] = scale
            expected[key] = fromFP8(toFP8(value), dtype: .bfloat16) * scale
        }
        try decoded.update(parameters: .unflattened(expected), verify: .all)

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        try await loadWeights(modelDirectory: directory, model: packed)
        packed.train(false)
        decoded.train(false)
        return (packed, decoded)
    }

    /// An adapter for `model` with random values, which is left without it.
    private static func adapter(
        for model: Mistral3TextModel, _ configuration: LoRAConfiguration
    ) throws -> LoRAContainer {
        let container = try LoRAContainer.from(model: model, configuration: configuration)
        container.unload(from: model)
        var parameters = [String: MLXArray]()
        for (key, value) in container.parameters.flattened() {
            parameters[key] =
                key.hasSuffix(".lora_b") ? 0.1 * MLXRandom.normal(value.shape) : value
        }
        return LoRAContainer(configuration: configuration, parameters: .unflattened(parameters))
    }

    private static func logits(_ model: Mistral3TextModel) -> MLXArray {
        model(MLXArray([3, 7, 1, 12, 9]).reshaped(1, 5), cache: nil)
    }

    /// The number of packed projections in each layer.
    private static func packedCounts(_ model: Mistral3TextModel) -> [Int] {
        model.loraLayers.map { layer in
            layer.leafModules().flattened().count { $0.1 is QuantizedLinear }
        }
    }

    @Test(
        "An adapter gives the output of the decoded model",
        arguments: [LoRAConfiguration.FineTuneType.lora, .dora])
    func load(_ type: LoRAConfiguration.FineTuneType) async throws {
        let (packed, decoded) = try await Self.models()
        #expect(Self.packedCounts(packed) == [7, 7])
        let base = Self.logits(decoded)
        let adapter = try Self.adapter(
            for: decoded,
            LoRAConfiguration(
                numLayers: 2, fineTuneType: type, loraParameters: .init(rank: 4, scale: 2)))

        try adapter.load(into: packed)
        try adapter.load(into: decoded)
        let adapted = Self.logits(decoded)
        #expect(!allClose(adapted, base, rtol: 0, atol: 0.01).item(Bool.self))
        #expect(arrayEqual(Self.logits(packed), adapted).item(Bool.self))

        adapter.unload(from: packed)
        #expect(arrayEqual(Self.logits(packed), base).item(Bool.self))
        #expect(Self.packedCounts(packed) == [0, 0])

        adapter.unload(from: decoded)
        try adapter.fuse(with: packed)
        try adapter.fuse(with: decoded)
        #expect(arrayEqual(Self.logits(packed), Self.logits(decoded)).item(Bool.self))
    }

    /// The other layers stay packed, and gradients pass through them.
    @Test("Only the layers with an adapter are decoded")
    func train() async throws {
        let (packed, decoded) = try await Self.models()
        let configuration = LoRAConfiguration(
            numLayers: 1, loraParameters: .init(rank: 4, scale: 2, keys: ["self_attn.q_proj"]))
        let adapter = try Self.adapter(for: decoded, configuration)

        func gradients(_ model: Mistral3TextModel) throws -> [String: MLXArray] {
            model.freeze()
            try adapter.load(into: model)
            let (_, gradients) = valueAndGrad(model: model) { model, _ in
                [logSumExp(Self.logits(model).asType(.float32), axis: -1).mean()]
            }(model, [])
            return Dictionary(uniqueKeysWithValues: gradients.flattened())
        }
        let expected = try gradients(decoded)
        let actual = try gradients(packed)
        #expect(Self.packedCounts(packed) == [7, 6])
        #expect(expected.count == 2)
        #expect(Set(actual.keys) == Set(expected.keys))
        for (key, value) in expected {
            let largest = abs(value).max().item(Float.self)
            #expect(largest > 0)
            let difference = abs(try #require(actual[key]) - value).max().item(Float.self)
            #expect(difference < 0.05 * largest, "\(key)")
        }
    }
}
