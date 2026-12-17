// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXScriptedLM
import Testing

@testable import MLXEmbedders

// Two tiny random ModernBERT checkpoints with the states transformers 5.17 computes for them
// (eager attention, float32, CPU), in expected.safetensors:
// - tiny-silu: SiLU, keys without prefix and a transformers 4 config.json, as the Granite 97M.
// - tiny-gelu: GELU, saved as ModernBertForMaskedLM (keys under `model.` plus the head) with a
//   transformers 5 config.json, as answerdotai/ModernBERT-base.
// Cases: "long" [1, 24] (wider than the local window of 4 + 1 + 4), "short" [1, 5], and "batch"
// [2, 16], right-padded (the second row has 9 real tokens).

private struct FixtureTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        PseudoWordTokenizer(vocabularySize: 64)
    }
}

private func fixture(_ name: String) throws -> URL {
    try #require(
        Bundle.module.url(
            forResource: "config", withExtension: "json", subdirectory: "ModernBert/\(name)")
    )
    .deletingLastPathComponent()
}

private func relNorm(_ a: MLXArray, _ b: MLXArray) -> Float {
    let difference = (a - b).square().sum().sqrt()
    return (difference / b.square().sum().sqrt()).item(Float.self)
}

private func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
    ((a * b).sum() / (a.square().sum().sqrt() * b.square().sum().sqrt())).item(Float.self)
}

/// A new empty directory, removed when `body` returns.
private func withTemporaryDirectory<R>(_ body: (URL) async throws -> R) async throws -> R {
    let directory = FileManager.default.temporaryDirectory
        .appending(path: "ModernBertTests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    return try await body(directory)
}

private func writeConfig(_ config: [String: Any], to directory: URL) throws {
    try JSONSerialization.data(withJSONObject: config)
        .write(to: directory.appending(path: "config.json"))
}

private func decode(_ json: String) throws -> ModernBertConfiguration {
    try JSONDecoder().decode(ModernBertConfiguration.self, from: Data(json.utf8))
}

private let tinyConfig = """
    "model_type": "modernbert", "vocab_size": 64, "hidden_size": 16, "intermediate_size": 32,
    "num_hidden_layers": 4, "num_attention_heads": 2
    """

/// Bound for float32 results computed two ways (MLX or transformers). TF32 matmuls (neural
/// accelerators) need more; 5e-3 is a guess, not measured. See MatmulPrecision.
private let float32Tolerance = MatmulPrecision.tolerance(float32: Float(1e-5), reduced: 5e-3)

// No CPU scope here: compiled `silu` traced in one stays on the CPU for later tests on the same
// thread, and bit-exact tests such as CancelledPrefillTests then fail.
struct ModernBertTests {

    @Test(
        "Every layer matches transformers on the tiny checkpoints",
        arguments: ["tiny-silu", "tiny-gelu"])
    func layerParity(name: String) async throws {
        let directory = try fixture(name)
        let context = try await EmbedderModelFactory.shared.load(
            from: directory, using: FixtureTokenizerLoader())
        let model = try #require(context.model as? ModernBertModel)
        let expected = try loadArrays(url: directory.appending(path: "expected.safetensors"))
        let names =
            ["emb"]
            + (0 ..< model.configuration.hiddenLayers).map { String(format: "layer.%02d", $0) }
            + ["final"]

        for test in ["long", "short", "batch"] {
            let ids = try #require(expected["\(test).input_ids"])
            let mask = try #require(expected["\(test).attention_mask"])
            let cls = try #require(expected["\(test).cls"])
            // Padded positions are not compared: each side fills them its own way. Real
            // tokens never see padded keys.
            let real = mask.asType(.float32)[.ellipsis, .newAxis]
            // "long" and "short" have no padding, so they also run without a mask.
            let runs: [(String, MLXArray?)] =
                test == "batch" ? [("mask", mask)] : [("mask", mask), ("no mask", nil)]

            for (label, attentionMask) in runs {
                let states = model.layerStates(ids, attentionMask: attentionMask)
                #expect(states.count == names.count)
                for (state, stateName) in zip(states, names) {
                    let reference = try #require(expected["\(test).\(stateName)"])
                    #expect(
                        relNorm(state * real, reference * real) <= float32Tolerance,
                        "\(test), \(label): \(stateName)")
                }

                let output = model(
                    ids, positionIds: nil, tokenTypeIds: nil, attentionMask: attentionMask)
                let pooled = context.pooling(output, normalize: true)
                #expect(relNorm(pooled, cls) <= float32Tolerance, "\(test), \(label): cls")
            }
        }
    }

    @Test("A transformers 5 config is read from rope_parameters and layer_types")
    func transformers5Config() throws {
        // Values that differ from the defaults and from the i % 3 pattern.
        let configuration = try decode(
            """
            {\(tinyConfig),
             "layer_types": ["full_attention", "full_attention", "sliding_attention", "full_attention"],
             "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 150000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 20000.0}}}
            """)
        #expect(configuration.globalRopeTheta == 150_000)
        #expect(configuration.localRopeTheta == 20_000)
        #expect(configuration.globalLayers == [true, true, false, true])
    }

    @Test("A transformers 4 config, and the defaults")
    func transformers4Config() throws {
        let legacy = try decode(
            """
            {\(tinyConfig), "global_rope_theta": 150000.0, "local_rope_theta": 160000.0,
             "global_attn_every_n_layers": 2, "hidden_activation": "silu", "rope_scaling": null}
            """)
        #expect(legacy.globalRopeTheta == 150_000)
        #expect(legacy.localRopeTheta == 160_000)
        #expect(legacy.globalLayers == [true, false, true, false])
        #expect(legacy.hiddenActivation == .silu)

        let defaults = try decode("{\(tinyConfig)}")
        #expect(defaults.globalRopeTheta == 160_000)
        #expect(defaults.localRopeTheta == 10_000)
        #expect(defaults.globalLayers == [true, false, false, true])
        #expect(defaults.hiddenActivation == .gelu)
        #expect(defaults.localAttention == 128)
    }

    @Test(
        "Configs the port cannot run fail to decode",
        arguments: [
            #""rope_scaling": {"type": "linear", "factor": 2.0}"#,
            #""rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 2.0}}"#,
            #""rope_parameters": {"sliding_attention": {"type": "linear", "factor": 2.0}}"#,
            #""hidden_activation": "gelu_pytorch_tanh""#,
            #""local_attention": 127"#,
            #""layer_types": ["full_attention", "full_attention", "sliding_attention", "full_attention"], "global_attn_every_n_layers": 3"#,
            #""layer_types": ["full_attention"]"#,
        ])
    func rejectedConfig(entry: String) {
        #expect(throws: DecodingError.self) { try decode("{\(tinyConfig), \(entry)}") }
    }

    @Test(
        "Each row of a padded batch matches the row run alone",
        arguments: ["tiny-silu", "tiny-gelu"])
    func paddedBatchMatchesSingles(name: String) async throws {
        let directory = try fixture(name)
        let context = try await EmbedderModelFactory.shared.load(
            from: directory, using: FixtureTokenizerLoader())
        let model = try #require(context.model as? ModernBertModel)
        let expected = try loadArrays(url: directory.appending(path: "expected.safetensors"))
        let ids = try #require(expected["batch.input_ids"])
        let mask = try #require(expected["batch.attention_mask"])

        let batch = try #require(model(ids, attentionMask: mask).hiddenStates)
        for row in 0 ..< ids.dim(0) {
            let length = mask[row].asType(.int32).sum().item(Int.self)
            let single = try #require(model(ids[row, ..<length]).hiddenStates)
            #expect(
                relNorm(batch[row, ..<length], single[0]) <= float32Tolerance,
                "row \(row), length \(length)")
        }
    }

    @Test("A local window one token narrower on each side fails the layer comparison")
    func narrowerWindowIsDetected() async throws {
        let source = try fixture("tiny-silu")
        let expected = try loadArrays(url: source.appending(path: "expected.safetensors"))
        var config =
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: source.appending(path: "config.json"))) as! [String: Any]
        // 6 instead of 8: local layers see 3 tokens on each side instead of 4.
        config["local_attention"] = 6

        try await withTemporaryDirectory { directory in
            try writeConfig(config, to: directory)
            try FileManager.default.copyItem(
                at: source.appending(path: "model.safetensors"),
                to: directory.appending(path: "model.safetensors"))
            let context = try await EmbedderModelFactory.shared.load(
                from: directory, using: FixtureTokenizerLoader())
            let model = try #require(context.model as? ModernBertModel)
            // Layer 0 is global, layer 1 is the first local layer.
            #expect(model.configuration.globalLayers == [true, false, false, true])

            let states = model.layerStates(try #require(expected["long.input_ids"]))
            let embedding = try #require(expected["long.emb"])
            let global = try #require(expected["long.layer.00"])
            let local = try #require(expected["long.layer.01"])
            #expect(relNorm(states[0], embedding) <= float32Tolerance)
            #expect(relNorm(states[1], global) <= float32Tolerance)
            #expect(relNorm(states[2], local) > max(1e-3, 2 * float32Tolerance))
        }
    }

    @Test(
        "A quantized checkpoint loads and stays close to float32",
        arguments: [(bits: 8, minimumCosine: Float(0.999)), (bits: 4, minimumCosine: Float(0.95))])
    func quantizedCheckpoint(bits: Int, minimumCosine: Float) async throws {
        // Every quantized dimension is 64, a multiple of the group size.
        let config: [String: Any] = [
            "model_type": "modernbert", "vocab_size": 64, "hidden_size": 64,
            "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 2,
            "local_attention": 8, "global_attn_every_n_layers": 3, "hidden_activation": "silu",
        ]
        let model = ModernBertModel(
            try JSONDecoder().decode(
                ModernBertConfiguration.self,
                from: JSONSerialization.data(withJSONObject: config)))
        // Random matrices from fixed keys, so the weights do not depend on the global seed.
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
        let ids = MLXArray((0 ..< 24).map { Int32($0 * 7 % 64) }).reshaped(1, -1)

        try await withTemporaryDirectory { directory in
            let reference = try #require(model(ids).hiddenStates)
            quantize(model: model, groupSize: 32, bits: bits)
            let quantized = try #require(model(ids).hiddenStates)

            var quantizedConfig = config
            quantizedConfig["quantization"] = ["group_size": 32, "bits": bits]
            try writeConfig(quantizedConfig, to: directory)
            try save(
                arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
                url: directory.appending(path: "model.safetensors"))
            let context = try await EmbedderModelFactory.shared.load(
                from: directory, using: FixtureTokenizerLoader())
            let loaded = try #require(context.model as? ModernBertModel)
            #expect(
                loaded.leafModules().flattened().contains { $0.1 is QuantizedLinear },
                "no quantized layer after loading")

            let output = try #require(loaded(ids).hiddenStates)
            #expect(relNorm(output, quantized) <= 1e-6)
            #expect(cosine(output[0, 0], reference[0, 0]) >= minimumCosine)
        }
    }
}
