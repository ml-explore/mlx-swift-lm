// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

struct Mistral3VLMCheckpointTests {

    /// Mistral publishes the kernel of `patch_conv` as [output, input, height, width], and
    /// converted checkpoints hold it as [output, height, width, input].
    @Test("Mistral 3 loads its vision tower in either axis order", arguments: [true, false])
    func patchConvolution(published: Bool) async throws {
        let model = try VLMImageTokenMismatchTests.makeTinyMistral3()
        let expected = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ($0, $1 + 1) })

        var weights = expected
        if published {
            weights = [:]
            for (key, value) in expected {
                let name = key.replacingOccurrences(
                    of: "vision_tower.vision_model", with: "vision_tower")
                weights[name] = name.contains("patch_conv") ? value.transposed(0, 3, 1, 2) : value
            }
            #expect(weights["vision_tower.patch_conv.weight"]?.shape == [32, 3, 8, 8])
        }

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        try await loadWeights(modelDirectory: directory, model: model)

        for (key, value) in model.parameters().flattened() {
            let expected = try #require(expected[key])
            #expect(arrayEqual(value, expected).item(Bool.self), "\(key)")
        }
    }
}
