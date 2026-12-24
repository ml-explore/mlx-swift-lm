// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

/// PEFT adapter conversion against the PEFT `LoraConfig` and `LoraLayer` semantics.
struct PEFTAdapterTests {

    private static let width = 8

    private func adapterDirectory(config: String, layers: [Int] = [0]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        for layer in layers {
            let prefix = "base_model.model.model.layers.\(layer).q_proj"
            arrays["\(prefix).lora_A.weight"] = MLXArray.zeros([4, Self.width])
            arrays["\(prefix).lora_B.weight"] = MLXArray.zeros([Self.width, 4])
        }
        try save(arrays: arrays, url: directory.appending(component: "adapter_model.safetensors"))
        return directory
    }

    private func config(_ extra: String = "") -> String {
        """
        {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]\(extra)}
        """
    }

    @Test
    func rankStabilizedScaleDividesBySquareRootOfRank() throws {
        let directory = try adapterDirectory(config: config(", \"use_rslora\": true"))
        defer { try? FileManager.default.removeItem(at: directory) }

        let adapter = try LoRAContainer.fromPEFT(directory: directory)

        #expect(adapter.configuration.loraParameters.scale == 4)
    }

    @Test
    func scaleDividesByRankWithoutRankStabilization() throws {
        let directory = try adapterDirectory(config: config())
        defer { try? FileManager.default.removeItem(at: directory) }

        let adapter = try LoRAContainer.fromPEFT(directory: directory)

        #expect(adapter.configuration.loraParameters.scale == 2)
    }

    @Test(arguments: [
        ", \"modules_to_save\": [\"lm_head\"]",
        ", \"rank_pattern\": {\"q_proj\": 8}",
        ", \"alpha_pattern\": {\"q_proj\": 16}",
        ", \"lora_bias\": true",
        ", \"alora_invocation_tokens\": [42, 43]",
        ", \"target_parameters\": [\"experts.gate_up_proj\"]",
        ", \"layer_replication\": [[0, 1], [0, 1]]",
    ])
    func settingsTheContainerCannotHoldAreRejected(extra: String) throws {
        let directory = try adapterDirectory(config: config(extra))
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    /// Trained biases are refused, but a model without biases saves none and loads.
    @Test(arguments: ["all", "lora_only"])
    func biasModesAreRefusedOnlyWithBiasWeights(mode: String) throws {
        let directory = try adapterDirectory(config: config(", \"bias\": \"\(mode)\""))
        defer { try? FileManager.default.removeItem(at: directory) }
        _ = try LoRAContainer.fromPEFT(directory: directory)

        let url = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: url)
        arrays["base_model.model.model.layers.0.q_proj.bias"] = MLXArray.zeros([Self.width])
        try save(arrays: arrays, url: url)
        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    /// PEFT saves `target_modules` as a regular expression when it was given as a string.
    @Test
    func targetModulesAsARegularExpressionAreAccepted() throws {
        let directory = try adapterDirectory(
            config: """
                {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ".*q_proj"}
                """)
        defer { try? FileManager.default.removeItem(at: directory) }

        let adapter = try LoRAContainer.fromPEFT(directory: directory)

        #expect(adapter.configuration.loraParameters.scale == 2)
    }

    /// Token deltas from `trainable_token_indices` have no `lora_` in their keys.
    @Test
    func trainedTokenDeltasAreRejected() throws {
        let directory = try adapterDirectory(config: config())
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: url)
        arrays["base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta"] =
            MLXArray.zeros([2, Self.width])
        try save(arrays: arrays, url: url)

        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    @Test
    func emptyOptionalSettingsAreAccepted() throws {
        let directory = try adapterDirectory(
            config: config(
                ", \"modules_to_save\": null, \"rank_pattern\": {}, \"alpha_pattern\": {}"
                    + ", \"lora_bias\": false, \"alora_invocation_tokens\": null"))
        defer { try? FileManager.default.removeItem(at: directory) }

        _ = try LoRAContainer.fromPEFT(directory: directory)
    }

    /// Patterns that repeat the global rank and alpha change nothing.
    @Test
    func patternsMatchingTheGlobalSettingsAreAccepted() throws {
        let directory = try adapterDirectory(
            config: config(
                ", \"rank_pattern\": {\"q_proj\": 4}, \"alpha_pattern\": {\"q_proj\": 8},"
                    + " \"bias\": \"none\""))
        defer { try? FileManager.default.removeItem(at: directory) }

        let adapter = try LoRAContainer.fromPEFT(directory: directory)

        #expect(adapter.configuration.loraParameters.rank == 4)
        #expect(adapter.configuration.loraParameters.scale == 2)
    }

    /// A module needs both matrices: the missing one would keep its initial value.
    @Test(arguments: ["lora_A", "lora_B"])
    func aModuleWithOneMatrixIsRejected(missing: String) throws {
        let directory = try adapterDirectory(config: config())
        defer { try? FileManager.default.removeItem(at: directory) }
        let weightsURL = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: weightsURL)
        arrays["base_model.model.model.layers.0.q_proj.\(missing).weight"] = nil
        try save(arrays: arrays, url: weightsURL)

        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    /// Keys this loader cannot place, such as an embedding's matrices or matrices under an
    /// adapter name, are refused instead of dropped, as is a file with no LoRA matrix at all.
    @Test(arguments: [
        ["embed_tokens.lora_embedding_A", "embed_tokens.lora_embedding_B"],
        ["layers.0.q_proj.lora_A.default.weight", "layers.0.q_proj.lora_B.default.weight"],
    ])
    func loraWeightsTheLoaderCannotPlaceAreRejected(keys: [String]) throws {
        // The file also holds a valid module, so only the unplaceable keys can fail the load.
        let directory = try adapterDirectory(config: config())
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: url)
        for key in keys {
            arrays["base_model.model.model.\(key)"] = MLXArray.zeros([4, Self.width])
        }
        try save(arrays: arrays, url: url)

        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    /// A matrix shaped for another model fails the load, not the first forward pass.
    @Test
    func matricesOfTheWrongShapeAreRejected() throws {
        let directory = try adapterDirectory(config: config())
        defer { try? FileManager.default.removeItem(at: directory) }
        let weightsURL = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: weightsURL)
        arrays["base_model.model.model.layers.0.q_proj.lora_A.weight"] = MLXArray.zeros([
            4, Self.width + 1,
        ])
        try save(arrays: arrays, url: weightsURL)

        let adapter = try LoRAContainer.fromPEFT(directory: directory)
        #expect(throws: (any Error).self) {
            try adapter.load(into: TwoLayerModel())
        }
    }

    /// `update` pairs layers with zip, so weights for a layer the model lacks were dropped.
    @Test
    func layersBeyondTheModelAreRejected() throws {
        let directory = try adapterDirectory(config: config(), layers: [0, 1, 2])
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = TwoLayerModel()

        let adapter = try LoRAContainer.fromPEFT(directory: directory)
        #expect(throws: (any Error).self) {
            try adapter.load(into: model)
        }
        #expect(!(model.model.layers[0].qProj is LoRALinear))
    }

    /// A load that fails on a later layer takes back the adapters it added to earlier ones.
    @Test
    func aFailedLoadLeavesTheModelUnchanged() throws {
        let directory = try adapterDirectory(config: config(), layers: [0, 1])
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(component: "adapter_model.safetensors")
        var arrays = try MLX.loadArrays(url: url)
        arrays["base_model.model.model.layers.1.q_proj.lora_A.weight"] = MLXArray.zeros([
            4, Self.width + 1,
        ])
        try save(arrays: arrays, url: url)
        let model = TwoLayerModel()

        let adapter = try LoRAContainer.fromPEFT(directory: directory)
        #expect(throws: (any Error).self) {
            try adapter.load(into: model)
        }
        #expect(!(model.model.layers[0].qProj is LoRALinear))
        #expect(!(model.model.layers[1].qProj is LoRALinear))
    }

    /// A rank of zero gave an infinite scale, and a negative or oversized one stopped the process
    /// when the layers were built.
    @Test(arguments: ["0", "-1", "8", "1099511627776"])
    func aRankTheWeightsDoNotHoldIsRejected(rank: String) throws {
        let json = """
            {"peft_type": "LORA", "r": \(rank), "lora_alpha": 8, "target_modules": ["q_proj"]}
            """
        let directory = try adapterDirectory(config: json)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    /// `Module.update` indexes the layers with the number in the key.
    @Test
    func aNegativeLayerIndexIsRejected() throws {
        let directory = try adapterDirectory(config: config(), layers: [-1])
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: ModelAdapterError.self) {
            try LoRAContainer.fromPEFT(directory: directory)
        }
    }

    @Test(arguments: [0, -1])
    func aLayerLimitOfZeroOrLessAdaptsEveryLayer(numLayers: Int) throws {
        let directory = try adapterDirectory(config: config(), layers: [0, 1])
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = TwoLayerModel()

        let adapter = try LoRAContainer.fromPEFT(directory: directory, numLayers: numLayers)
        try adapter.load(into: model)

        #expect(model.model.layers.allSatisfy { $0.qProj is LoRALinear })
        adapter.unload(from: model)
        #expect(!model.model.layers.contains { $0.qProj is LoRALinear })
    }

    /// mlx-lm writes `"num_layers": -1` when every layer was trained.
    @Test
    func anMLXAdapterForAllLayersIsLoaded() throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let json = """
            {"fine_tune_type": "lora", "num_layers": -1,
             "lora_parameters": {"rank": 4, "scale": 2.0, "dropout": 0.0}}
            """
        try Data(json.utf8).write(to: directory.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        for layer in 0 ..< 2 {
            arrays["model.layers.\(layer).q_proj.lora_a"] = MLXArray.ones([Self.width, 4])
            arrays["model.layers.\(layer).q_proj.lora_b"] = MLXArray.ones([4, Self.width])
        }
        try save(arrays: arrays, url: directory.appending(component: "adapters.safetensors"))
        let model = TwoLayerModel()

        try LoRAContainer.from(directory: directory).load(into: model)

        for layer in model.model.layers {
            let adapted = try #require(layer.qProj as? LoRALinear)
            let loraB = try #require(
                adapted.parameters().flattened().first { $0.0 == "lora_b" }?.1)
            #expect(arrayEqual(loraB, MLXArray.ones([4, Self.width])).item(Bool.self))
        }
    }

    @Test
    func layerLimitLoadsOnlyTheLastLayers() throws {
        let directory = try adapterDirectory(config: config(), layers: [0, 1])
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = TwoLayerModel()

        let adapter = try LoRAContainer.fromPEFT(directory: directory, numLayers: 1)
        try adapter.load(into: model)

        #expect(!(model.model.layers[0].qProj is LoRALinear))
        #expect(model.model.layers[1].qProj is LoRALinear)
    }
}

private final class Block: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear

    override init() {
        _qProj.wrappedValue = Linear(8, 8)
        super.init()
    }
}

private final class Backbone: Module {
    let layers: [Block] = [Block(), Block()]
}

private final class TwoLayerModel: Module, LanguageModel, LoRAModel, KVCacheDimensionProvider {
    let model = Backbone()

    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }

    var loraLayers: [Module] { model.layers }
    var loraDefaultKeys: [String] { ["q_proj"] }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inputs
    }
}
