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
}
