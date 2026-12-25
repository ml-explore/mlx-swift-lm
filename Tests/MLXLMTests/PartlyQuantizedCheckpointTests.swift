// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXVLM
import Testing

@testable import MLXLMCommon

/// Checkpoints that quantize some layers of a list and leave others in full precision.
@Suite("Partly quantized checkpoints")
struct PartlyQuantizedCheckpointTests {

    private final class Block: Module {
        @ModuleInfo var proj = Linear(32, 32, bias: false)
        let norm = RMSNorm(dimensions: 32)
    }

    private final class Stack: Module {
        let layers = [Block(), Block(), Block()]
        @ModuleInfo var mlp: [Module] = [Linear(32, 32), GELU(), Linear(32, 32)]
        @ModuleInfo var head = Linear(32, 32, bias: false)
    }

    private static let linears = [
        "head", "layers.0.proj", "layers.1.proj", "layers.2.proj", "mlp.0", "mlp.2",
    ]

    /// The weights of `module` with `paths` quantized to 4 bits.
    private static func weights(
        of module: Module, quantizing paths: some Sequence<String>
    ) throws -> [String: MLXArray] {
        var weights = [String: MLXArray](uniqueKeysWithValues: module.parameters().flattened())
        for path in paths {
            let (weight, scales, biases) = MLX.quantized(
                try #require(weights["\(path).weight"]), groupSize: 32, bits: 4)
            weights["\(path).weight"] = weight
            weights["\(path).scales"] = scales
            weights["\(path).biases"] = biases
        }
        return weights
    }

    private static func quantizedPaths(_ module: Module) -> Set<String> {
        Set(module.leafModules().flattened().filter { $0.1 is Quantized }.map(\.0))
    }

    private static let format = BaseConfiguration.PerLayerQuantization(
        quantization: .init(groupSize: 32, bits: 4), perLayerQuantization: [:])

    @Test("Any subset of the layers can be quantized", arguments: 0 ..< 64)
    func subset(_ mask: Int) throws {
        let paths = Set(
            Self.linears.enumerated().filter { mask & (1 << $0.offset) != 0 }.map(\.element))
        let source = Stack()
        let weights = try Self.weights(of: source, quantizing: paths)
        let model = Stack()
        try applyCheckpoint(
            ModelCheckpoint(weights: weights, perLayerQuantization: Self.format), to: model)

        #expect(Self.quantizedPaths(model) == paths)
        #expect(model.mlp.count == 3 && model.mlp[1] is GELU)
        let loaded = [String: MLXArray](uniqueKeysWithValues: model.parameters().flattened())
        #expect(Set(loaded.keys) == Set(weights.keys))
        for (name, value) in weights {
            #expect(arrayEqual(try #require(loaded[name]), value).item(Bool.self), "\(name)")
        }
    }

    @Test("A module that cannot be replaced is an error")
    func fixedModule() throws {
        final class Fixed: Module {
            let proj = Linear(32, 32, bias: false)
        }
        let weights = try Self.weights(of: Fixed(), quantizing: ["proj"])
        #expect(throws: UpdateError.self) {
            try applyCheckpoint(
                ModelCheckpoint(weights: weights, perLayerQuantization: Self.format), to: Fixed())
        }
    }

    private static func load(
        _ make: () async throws -> any BaseLanguageModel, quantizing paths: [String]
    ) async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(
            arrays: try weights(of: try await make(), quantizing: paths),
            url: directory.appendingPathComponent("model.safetensors"))
        let model = try await make()
        try await loadWeights(modelDirectory: directory, model: model, perLayerQuantization: format)
        #expect(quantizedPaths(model) == Set(paths))
    }

    private static let llama = Data(
        """
        {
          "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 3,
          "intermediate_size": 128, "num_attention_heads": 4, "rms_norm_eps": 1e-5,
          "vocab_size": 32, "tie_word_embeddings": false
        }
        """.utf8)

    @Test("A text model with a quantized second layer loads")
    func textModel() async throws {
        try await Self.load(
            {
                try await LLMTypeRegistry.shared.createModel(
                    configuration: Self.llama, modelType: "llama")
            },
            quantizing: ["model.layers.1.self_attn.o_proj", "model.layers.1.mlp.up_proj"])
    }

    @Test("A converted model can keep its first layer in full precision")
    func conversion() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        let source = directory.appendingPathComponent("source")
        let output = directory.appendingPathComponent("output")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let make = {
            try await LLMTypeRegistry.shared.createModel(
                configuration: Self.llama, modelType: "llama")
        }
        try Self.llama.write(to: source.appendingPathComponent("config.json"))
        try save(
            arrays: [String: MLXArray](
                uniqueKeysWithValues: try await make().parameters().flattened()),
            url: source.appendingPathComponent("model.safetensors"))

        _ = try convert(
            modelDirectory: source, model: try await make(), to: output,
            options: .init(
                bits: 4, groupSize: 32,
                quantizationPredicate: { path, _ in
                    path.hasPrefix("model.layers.0.") ? .skip : .quantize(nil)
                }))

        let configuration = try JSONDecoder.json5().decode(
            BaseConfiguration.self,
            from: Data(contentsOf: output.appendingPathComponent("config.json")))
        let model = try await make()
        try await loadWeights(
            modelDirectory: output, model: model,
            perLayerQuantization: configuration.perLayerQuantization)
        let quantized = Self.quantizedPaths(model)
        #expect(quantized.contains("model.layers.1.mlp.up_proj"))
        #expect(!quantized.contains { $0.hasPrefix("model.layers.0.") })
    }

    /// Gemma 3 quantizes its text model in `sanitize`.
    @Test("Gemma 3 with a quantized head and second layer loads")
    func gemma3() async throws {
        let make = {
            try await VLMTypeRegistry.shared.createModel(
                configuration: Data(
                    """
                    {
                      "model_type": "gemma3", "mm_tokens_per_image": 4,
                      "quantization": {"group_size": 32, "bits": 4},
                      "text_config": {
                        "model_type": "gemma3_text", "hidden_size": 32, "num_hidden_layers": 2,
                        "intermediate_size": 64, "sliding_window": 8, "num_attention_heads": 2,
                        "num_key_value_heads": 1, "head_dim": 16, "query_pre_attn_scalar": 16,
                        "vocab_size": 64
                      },
                      "vision_config": {
                        "model_type": "siglip_vision_model", "num_hidden_layers": 1,
                        "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
                        "patch_size": 4, "image_size": 16
                      }
                    }
                    """.utf8), modelType: "gemma3")
        }
        try await Self.load(
            make,
            quantizing: ["language_model.lm_head", "language_model.model.layers.1.mlp.up_proj"])
    }

    @Test("A Hadamard manifest can leave out the first layer")
    func hadamard() throws {
        let policy = try HadamardQuantizedCheckpointPolicy(
            manifest: HadamardQuantizedManifest(
                baseModelType: "tiny", tensorNamespace: "tiny",
                modules: [.init(path: "layers.1.proj", block: 32)],
                quantization: .init(groupSize: 32, bits: 2)),
            baseModelType: "tiny", tensorNamespace: "tiny")
        let model = Stack()
        try policy.substituteModules(in: model)
        #expect(model.layers[1].proj is HadamardQuantizedLinear)
        #expect(Self.quantizedPaths(model) == ["layers.1.proj"])
    }
}
