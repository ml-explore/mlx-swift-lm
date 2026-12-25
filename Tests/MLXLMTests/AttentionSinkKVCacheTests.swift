// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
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
struct AttentionSinkKVCacheTests {
    private static let schemes = [nil, "affine8", "turbo0v4", "turbo8v4", "turbo4", "varn4v4t32"]

    /// GPT-OSS always has attention sinks. Its sliding layer keeps full precision, and so does
    /// one of the others.
    @Test(arguments: schemes)
    func gptOSS(scheme: String?) async throws {
        let configuration = """
            {"model_type": "gpt_oss", "num_hidden_layers": 7, "num_local_experts": 4,
             "num_experts_per_tok": 4, "vocab_size": 64, "rms_norm_eps": 1e-5,
             "hidden_size": 128, "intermediate_size": 64, "head_dim": 64,
             "num_attention_heads": 4, "num_key_value_heads": 2, "sliding_window": 16,
             "rope_theta": 10000.0,
             "layer_types": ["sliding_attention", "full_attention", "full_attention",
                             "full_attention", "full_attention", "full_attention",
                             "full_attention"]}
            """
        let model = try await makeModel {
            try await LLMTypeRegistry.shared.createModel(
                configuration: Data(configuration.utf8), modelType: "gpt_oss")
        }
        try check(
            model, GenerateParameters(kvScheme: scheme),
            compressedLayers: scheme == nil ? 0 : 6, tolerance: scheme == nil ? 1e-3 : 0.2)
    }

    @Test(arguments: [false, true], schemes)
    func miMoV2Flash(sinks: Bool, scheme: String?) async throws {
        let configuration = """
            {"model_type": "mimo_v2_flash", "num_experts_per_tok": 2,
             "hybrid_layer_pattern": [1, 0, 0, 0, 0, 0, 0],
             "moe_layer_freq": [0, 0, 0, 0, 0, 0, 0],
             "add_swa_attention_sink_bias": \(sinks), "add_full_attention_sink_bias": \(sinks),
             "sliding_window_size": 16, "vocab_size": 64, "hidden_size": 128,
             "intermediate_size": 64, "moe_intermediate_size": 32, "num_hidden_layers": 7,
             "num_attention_heads": 2, "num_key_value_heads": 1, "topk_method": "greedy",
             "scoring_func": "softmax", "norm_topk_prob": true, "n_group": 1,
             "topk_group": 1, "max_position_embeddings": 128, "layernorm_epsilon": 1e-6,
             "rope_theta": 10000.0, "swa_rope_theta": 10000.0, "swa_num_attention_heads": 2,
             "swa_num_key_value_heads": 1, "head_dim": 64, "v_head_dim": 64,
             "swa_head_dim": 64, "swa_v_head_dim": 64, "partial_rotary_factor": 1.0}
            """
        let model = try await makeModel {
            try await LLMTypeRegistry.shared.createModel(
                configuration: Data(configuration.utf8), modelType: "mimo_v2_flash")
        }
        try check(
            model, GenerateParameters(kvScheme: scheme),
            compressedLayers: scheme == nil ? 0 : 6, tolerance: scheme == nil ? 1e-3 : 0.2)
    }

    enum Mask: CaseIterable {
        case none, causal, array
    }

    /// The query lengths reach the decode step, the short chunk and the chunk that decodes the
    /// whole cache.
    @Test(
        arguments: schemes.compactMap { $0 },
        [(1, Mask.none), (4, .causal), (4, .array), (70, .causal), (70, .array)])
    func sinksTakeTheirShare(scheme: String, query: (length: Int, mask: Mask)) throws {
        let sinks = MLXArray([4, 5, 6, 7] as [Float])
        let context = 70
        let length = query.length
        func random(_ heads: Int, _ length: Int, seed: UInt64) -> MLXArray {
            MLXRandom.normal([1, heads, length, 64], key: MLXRandom.key(seed))
        }
        let keys = random(2, context + length, seed: 1)
        let values = random(2, context + length, seed: 2)
        let queries = random(4, length, seed: 3)

        var caches: [KVCache] = (0 ..< 6).map { _ in KVCacheSimple() }
        for cache in caches {
            _ = cache.update(
                keys: keys[.ellipsis, ..<(context - 1), 0...],
                values: values[.ellipsis, ..<(context - 1), 0...])
        }
        try GenerateParameters(kvScheme: scheme).kvCachePlan().apply(to: &caches)
        let cache = caches[3]

        let causal = createCausalMask(n: length, offset: context)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode =
            switch query.mask {
            case .none: .none
            case .causal: .causal
            case .array: .array(causal)
            }
        // TurboQuant compresses at the first single token.
        _ = AttentionKVState.update(
            keys: keys[.ellipsis, (context - 1) ..< context, 0...],
            values: values[.ellipsis, (context - 1) ..< context, 0...], cache: cache)
        let output = AttentionKVState.update(
            keys: keys[.ellipsis, context..., 0...], values: values[.ellipsis, context..., 0...],
            cache: cache
        ).attend(queries: queries, scale: 0.125, mask: mask, sinks: sinks)

        func distance(_ sinks: MLXArray?) -> Float {
            let reference = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: 0.125, mask: .array(causal),
                sinks: sinks)
            return (sqrt((output - reference).square().mean()) / sqrt(reference.square().mean()))
                .item(Float.self)
        }
        #expect(distance(sinks) < 0.5)
        #expect(distance(nil) > 0.5)
    }
}
