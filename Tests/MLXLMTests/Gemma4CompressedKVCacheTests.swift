// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXVLM
import Testing

@testable import MLXLMCommon

private let prompt: [Int32] = (0 ..< 40).map { Int32(($0 * 7 + 3) % 48) }
/// Two steps, then a short chunk and one long enough to decode the whole cache.
private let chunks: [[Int32]] = [
    [11], [29], [5, 41, 2, 17], (0 ..< 70).map { Int32($0 * 7 % 48) },
]

/// Counts the updates that return the whole cache in full precision.
private final class CountingCache: VarianceNormalizedKVCache {
    var fullUpdates = 0

    convenience init(_ cache: VarianceNormalizedKVCache) {
        self.init(tileSize: 32, keyBits: 4, valueBits: 4)
        metaState = cache.metaState
        state = cache.state
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fullUpdates += 1
        return super.update(keys: keys, values: values)
    }
}

/// Builds a model with small weights that are the same in every run.
private func makeModel(_ create: () async throws -> any LanguageModel) async throws
    -> any LanguageModel
{
    let model = try await withRandomState(MLXRandom.RandomState(seed: 0)) { try await create() }
    let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
    let weights = parameters.enumerated().map { index, parameter -> (String, MLXArray) in
        let (name, value) = parameter
        let isSink = name.contains("sink")
        guard value.ndim >= 2 || isSink, value.dtype == .float32 else { return parameter }
        let key = MLXRandom.key(UInt64(index))
        return (name, MLXRandom.normal(value.shape, key: key) * (isSink ? 1 : 0.06))
    }
    model.update(parameters: ModuleParameters.unflattened(weights))
    eval(model)
    return model
}

/// Runs a prompt and the chunks over a cache as generation does, and compares the last logits of
/// each with one pass without a cache.
///
/// - Parameter tolerance: the largest difference, as a share of the range of the logits.
private func check(
    _ model: any LanguageModel, _ parameters: GenerateParameters, compressedLayers: Int,
    tolerance: Float
) throws {
    func logits(_ tokens: [Int32], _ cache: [KVCache]?) -> MLXArray {
        let text = LMInput.Text(tokens: MLXArray(tokens).reshaped(1, tokens.count))
        let output = model(text, cache: cache, state: nil).logits[0].asType(.float32)
        eval(output)
        return output
    }

    let plan = try parameters.kvCachePlan()
    var cache = try model.newCache(parameters: parameters)
    let expected = logits(prompt + chunks.flatMap { $0 }, nil)
    var end = 0
    var worst: Float = 0
    for tokens in [prompt] + chunks {
        let output = logits(tokens, cache)[-1]
        end += tokens.count
        plan.apply(to: &cache)
        cache = cache.map { layer in
            guard let varn = layer as? VarianceNormalizedKVCache, !(varn is CountingCache) else {
                return layer
            }
            return CountingCache(varn)
        }
        let reference = expected[end - 1]
        let range = (reference.max() - reference.min()).item(Float.self)
        worst = max(worst, abs(output - reference).max().item(Float.self) / range)
    }

    #expect(worst < tolerance)
    #expect(KVCacheTree.leaves(in: cache).count(where: \.isCompressed) == compressedLayers)
    #expect(cache.allSatisfy { ($0 as? TurboQuantKVCache)?.isCompressed != false })
    #expect(cache.allSatisfy { ($0 as? CountingCache)?.fullUpdates ?? 0 == 0 })
}

@Suite(.serialized)
struct Gemma4CompressedKVCacheTests {
    private static let schemes = [nil, "affine8", "turbo0v4", "turbo8v4", "turbo4", "varn4v4t32"]

    private static let gemma4Text = """
        "hidden_size": 128, "num_hidden_layers": 8, "intermediate_size": 128,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
        "global_head_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 64,
        "vocab_size_per_layer_input": 64, "num_kv_shared_layers": 2,
        "hidden_size_per_layer_input": 0, "sliding_window": 16, "sliding_window_pattern": 2,
        "max_position_embeddings": 512, "use_double_wide_mlp": false,
        "layer_types": ["sliding_attention", "full_attention", "full_attention",
                        "full_attention", "full_attention", "full_attention",
                        "sliding_attention", "full_attention"],
        "tie_word_embeddings": true
        """

    @Test(arguments: schemes)
    func textModel(scheme: String?) async throws {
        let configuration = "{\"model_type\": \"gemma4_text\", \(Self.gemma4Text)}"
        let model = try await makeModel {
            try await LLMTypeRegistry.shared.createModel(
                configuration: Data(configuration.utf8), modelType: "gemma4_text")
        }
        try check(
            model, GenerateParameters(kvScheme: scheme),
            compressedLayers: scheme == nil ? 0 : 5, tolerance: scheme == nil ? 1e-3 : 0.7)
    }

    @Test(arguments: schemes)
    func visionModel(scheme: String?) async throws {
        let configuration = """
            {"model_type": "gemma4", "image_token_id": 60, "boi_token_id": 61,
             "eoi_token_id": 62, "text_config": {\(Self.gemma4Text)},
             "vision_config": {
                "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "head_dim": 8, "patch_size": 4,
                "default_output_length": 4, "pooling_kernel_size": 1,
                "position_embedding_size": 8}}
            """
        let model = try await makeModel {
            try await VLMTypeRegistry.shared.createModel(
                configuration: Data(configuration.utf8), modelType: "gemma4")
        }
        try check(
            model, GenerateParameters(kvScheme: scheme),
            compressedLayers: scheme == nil ? 0 : 5, tolerance: scheme == nil ? 1e-3 : 0.7)
    }

    /// A drafter reads the keys and values of its target, which a compressed cache does not have.
    @Test(arguments: [nil, "affine8", "turbo8v4", "varn4v4t32"])
    func drafterStopsWithCompression(scheme: String?) async throws {
        let layers = """
            "layer_types": ["sliding_attention", "full_attention", "full_attention",
                            "full_attention"]
            """
        func text(_ entries: String) -> String {
            """
            "model_type": "gemma4_text", "hidden_size": 128, "intermediate_size": 128,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "global_head_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 64,
            "hidden_size_per_layer_input": 0, "sliding_window": 16,
            "use_double_wide_mlp": false, "rope_parameters": {}, \(entries)
            """
        }
        let configuration = """
            {"model_type": "gemma4", "image_token_id": 60, "boi_token_id": 61,
             "eoi_token_id": 62,
             "text_config": {\(text("\"num_hidden_layers\": 4, \"num_kv_shared_layers\": 0, \(layers)"))},
             "vision_config": {
                "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 32,
                "num_attention_heads": 2, "head_dim": 8, "patch_size": 4,
                "default_output_length": 4, "pooling_kernel_size": 1,
                "position_embedding_size": 8}}
            """
        let target = try await makeModel {
            try await VLMTypeRegistry.shared.createModel(
                configuration: Data(configuration.utf8), modelType: "gemma4")
        }
        let drafter = Gemma4AssistantDraftModel(
            try JSONDecoder().decode(
                Gemma4AssistantConfiguration.self,
                from: Data(
                    """
                    {"model_type": "gemma4_assistant", "backbone_hidden_size": 128,
                     "text_config": {\(text("\"num_hidden_layers\": 2, \"num_kv_shared_layers\": 2, \"layer_types\": [\"sliding_attention\", \"full_attention\"]"))}}
                    """.utf8)))
        eval(drafter)

        let parameters = GenerateParameters(maxTokens: 24, kvScheme: scheme, temperature: 0)
        let input = LMInput(tokens: MLXArray(prompt).reshaped(1, prompt.count))
        var plain = try TokenIterator(input: input, model: target, parameters: parameters)
        var drafted = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: drafter, parameters: parameters, blockSize: 3)
        let expected = Array(AnyIterator { plain.next() })
        let tokens = Array(AnyIterator { drafted.next() })

        #expect(tokens.count == 24)
        #expect(
            drafted.passthroughReason
                == (scheme == nil ? nil : "main model did not emit drafter state"))
        if scheme == nil {
            #expect(tokens == expected)
        }
    }
}
