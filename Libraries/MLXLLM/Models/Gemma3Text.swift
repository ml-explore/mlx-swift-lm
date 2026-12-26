//
//  Gemma3Text.swift
//  mlx-swift-lm
//
//  Created by Anthony DePasquale on 14.03.2025.
//

// Based on https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma3_text.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Gemma3TextConfiguration: Codable {
    let modelType: String
    @_spi(GemmaEncoder) public let hiddenSize: Int
    @_spi(GemmaEncoder) public let hiddenLayers: Int
    let intermediateSize: Int
    let attentionHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let vocabularySize: Int
    let kvHeads: Int
    let ropeTheta: Float
    let ropeLocalBaseFreq: Float
    let ropeTraditional: Bool
    let queryPreAttnScalar: Float
    let slidingWindow: Int
    let slidingWindowPattern: Int
    let maxPositionEmbeddings: Int
    let ropeScaling: [String: StringOrNumber]?

    /// Creates a configuration for a small model with the given
    /// `vocabularySize`.  This is suitable for creating random
    /// weight models for tests.
    @_spi(Testing) public static func smallConfiguration(
        modelType: String = "text", vocabularySize: Int
    ) -> Self {
        Gemma3TextConfiguration(
            modelType: modelType,
            hiddenSize: 64, hiddenLayers: 8,
            intermediateSize: 64, attentionHeads: 4,
            headDim: 64,
            rmsNormEps: 0.00001, vocabularySize: vocabularySize, kvHeads: 4,
            ropeTheta: 1_000_000, ropeLocalBaseFreq: 10_000,
            ropeTraditional: false, queryPreAttnScalar: 256,
            slidingWindow: 512, slidingWindowPattern: 6,
            maxPositionEmbeddings: 32768
        )
    }

    /// Creates a configuration for the smallest model with the given
    /// `vocabularySize`. It has one layer, so every layer uses global attention.
    @_spi(Testing) public static func tinyConfiguration(
        modelType: String = "gemma3_text", vocabularySize: Int
    ) -> Self {
        Gemma3TextConfiguration(
            modelType: modelType,
            hiddenSize: 8,
            hiddenLayers: 1,
            intermediateSize: 16,
            attentionHeads: 2,
            headDim: 4,
            rmsNormEps: 1e-6,
            vocabularySize: vocabularySize,
            kvHeads: 1,
            ropeTheta: 1_000_000.0,
            ropeLocalBaseFreq: 10_000.0,
            ropeTraditional: false,
            queryPreAttnScalar: 256,
            slidingWindow: 16,
            slidingWindowPattern: 1,
            maxPositionEmbeddings: 64
        )
    }

    public init(
        modelType: String, hiddenSize: Int, hiddenLayers: Int, intermediateSize: Int,
        attentionHeads: Int, headDim: Int, rmsNormEps: Float, vocabularySize: Int, kvHeads: Int,
        ropeTheta: Float, ropeLocalBaseFreq: Float, ropeTraditional: Bool,
        queryPreAttnScalar: Float, slidingWindow: Int, slidingWindowPattern: Int,
        maxPositionEmbeddings: Int, ropeScaling: [String: StringOrNumber]? = nil
    ) {
        self.modelType = modelType
        self.hiddenSize = hiddenSize
        self.hiddenLayers = hiddenLayers
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.headDim = headDim
        self.rmsNormEps = rmsNormEps
        self.vocabularySize = vocabularySize
        self.kvHeads = kvHeads
        self.ropeTheta = ropeTheta
        self.ropeLocalBaseFreq = ropeLocalBaseFreq
        self.ropeTraditional = ropeTraditional
        self.queryPreAttnScalar = queryPreAttnScalar
        self.slidingWindow = slidingWindow
        self.slidingWindowPattern = slidingWindowPattern
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.ropeScaling = ropeScaling
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case ropeLocalBaseFreq = "rope_local_base_freq"
        case ropeTraditional = "rope_traditional"
        case queryPreAttnScalar = "query_pre_attn_scalar"
        case slidingWindow = "sliding_window"
        case slidingWindowPattern = "sliding_window_pattern"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeScaling = "rope_scaling"
    }

    enum VLMCodingKeys: String, CodingKey {
        case textConfig = "text_config"
    }

    // Kept out of `CodingKeys` so the synthesized `Encodable` is unchanged.
    private enum RopeParametersCodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let nestedContainer = try decoder.container(keyedBy: VLMCodingKeys.self)

        // in the case of VLM models convertered using mlx_lm.convert
        // the configuration will still match the VLMs and be under text_config
        let container =
            if nestedContainer.contains(.textConfig) {
                try nestedContainer.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig)
            } else {
                try decoder.container(keyedBy: CodingKeys.self)
            }

        // The configuration of a vision model leaves out the values that equal its own defaults.
        let isNested = nestedContainer.contains(.textConfig)

        modelType = try container.decode(String.self, forKey: .modelType)
        hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
        hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 26
        intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 6912
        attentionHeads =
            try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? (isNested ? 8 : 4)
        headDim = try container.decodeIfPresent(Int.self, forKey: .headDim) ?? 256
        rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1.0e-6
        vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 262144
        kvHeads =
            try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? (isNested ? 4 : 1)
        ropeTheta =
            try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000.0
        ropeLocalBaseFreq =
            try container.decodeIfPresent(Float.self, forKey: .ropeLocalBaseFreq) ?? 10_000.0
        ropeTraditional =
            try container.decodeIfPresent(Bool.self, forKey: .ropeTraditional) ?? false
        queryPreAttnScalar =
            try container.decodeIfPresent(Float.self, forKey: .queryPreAttnScalar) ?? 256
        slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 512
        slidingWindowPattern =
            try container.decodeIfPresent(Int.self, forKey: .slidingWindowPattern) ?? 6
        maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
        ropeScaling =
            try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
            ?? Self.fullAttentionRopeParameters(from: decoder)
    }

    /// Newer `transformers` exports set `rope_scaling` to null and write `rope_parameters`
    /// instead, either keyed by layer type or flat.
    private static func fullAttentionRopeParameters(
        from decoder: Decoder
    ) -> [String: StringOrNumber]? {
        guard var container = try? decoder.container(keyedBy: RopeParametersCodingKeys.self)
        else { return nil }
        if let textConfig = try? container.nestedContainer(
            keyedBy: RopeParametersCodingKeys.self, forKey: .textConfig)
        {
            container = textConfig
        }
        if let byLayerType = try? container.decodeIfPresent(
            [String: [String: StringOrNumber]].self, forKey: .ropeParameters)
        {
            return byLayerType["full_attention"]
        }
        return try? container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)
    }
}

class Gemma3Attention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let repeats: Int
    let headDim: Int
    let layerIdx: Int
    let scale: Float
    let isSliding: Bool
    let slidingWindow: Int
    let slidingWindowPattern: Int

    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear

    @ModuleInfo(key: "q_norm") var queryNorm: Gemma.RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: Gemma.RMSNorm

    @ModuleInfo var rope: RoPELayer

    init(_ config: Gemma3TextConfiguration, layerIdx: Int) {
        let dim = config.hiddenSize
        self.nHeads = config.attentionHeads
        self.nKVHeads = config.kvHeads
        self.repeats = nHeads / nKVHeads
        self.headDim = config.headDim
        self.layerIdx = layerIdx
        self.slidingWindow = config.slidingWindow
        self.slidingWindowPattern = config.slidingWindowPattern

        self.scale = pow(config.queryPreAttnScalar, -0.5)

        self._queryProj.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        self._keyProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._valueProj.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._outputProj.wrappedValue = Linear(nHeads * headDim, dim, bias: false)

        self._queryNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: headDim, eps: config.rmsNormEps)
        self._keyNorm.wrappedValue = Gemma.RMSNorm(dimensions: headDim, eps: config.rmsNormEps)

        self.isSliding = (layerIdx + 1) % config.slidingWindowPattern != 0

        if isSliding {
            self.rope = initializeRope(
                dims: headDim, base: config.ropeLocalBaseFreq, traditional: false,
                scalingConfig: nil, maxPositionEmbeddings: nil)
        } else {
            self.rope = initializeRope(
                dims: headDim, base: config.ropeTheta, traditional: false,
                scalingConfig: config.ropeScaling,
                maxPositionEmbeddings: config.maxPositionEmbeddings)
        }

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache? = nil
    ) -> MLXArray {
        let (B, L, _) = (x.dim(0), x.dim(1), x.dim(2))

        var queries = queryProj(x)
        var keys = keyProj(x)
        var values = valueProj(x)

        queries = queries.reshaped(B, L, nHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)

        queries = queryNorm(queries)
        keys = keyNorm(keys)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)
        return outputProj(output)
    }
}

class Gemma3MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        self._gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        return downProj(geGLU(gateProj(x), upProj(x)))
    }
}

/// A single Gemma 3 transformer layer.
///
/// Exposed at `@_spi(GemmaEncoder)` scope so opted-in client code can drive the
/// layer stack directly — e.g. encoder-style taps that collect every layer's
/// hidden state — without this becoming advertised public API. Construction
/// remains internal to ``Gemma3Model``.
@_spi(GemmaEncoder) public class Gemma3TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: Gemma3Attention
    @ModuleInfo var mlp: Gemma3MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: Gemma.RMSNorm

    let numAttentionHeads: Int
    let hiddenSize: Int
    let layerIdx: Int

    init(_ config: Gemma3TextConfiguration, layerIdx: Int) {
        self.numAttentionHeads = config.attentionHeads
        self.hiddenSize = config.hiddenSize
        self.layerIdx = layerIdx

        self._selfAttention.wrappedValue = Gemma3Attention(config, layerIdx: layerIdx)
        self.mlp = Gemma3MLP(
            dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)

        self._inputLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)

        super.init()
    }

    @_spi(GemmaEncoder) public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache? = nil
    ) -> MLXArray {
        let inputNorm = inputLayerNorm(x)
        let r = selfAttention(inputNorm, mask: mask, cache: cache)
        let attnNorm = postAttentionLayerNorm(r)
        let h = Gemma.clipResidual(x, attnNorm)
        let preMLPNorm = preFeedforwardLayerNorm(h)
        let r2 = mlp(preMLPNorm)
        let postMLPNorm = postFeedforwardLayerNorm(r2)
        let out = Gemma.clipResidual(h, postMLPNorm)
        return out
    }
}

public class Gemma3Model: Module {
    /// Token embedding table.
    ///
    /// Exposed at `@_spi(GemmaEncoder)` scope. Callers must scale its output by
    /// `sqrt(hiddenSize)` (computed in bfloat16) to match Gemma 3 semantics, as
    /// this type's own `callAsFunction(_:mask:cache:)` does.
    @ModuleInfo(key: "embed_tokens") @_spi(GemmaEncoder) public var embedTokens: Embedding
    /// The transformer layer stack, exposed at `@_spi(GemmaEncoder)` scope for
    /// encoder-style client taps.
    @ModuleInfo @_spi(GemmaEncoder) public var layers: [Gemma3TransformerBlock]
    @ModuleInfo var norm: Gemma.RMSNorm

    @_spi(GemmaEncoder) public let config: Gemma3TextConfiguration

    init(_ config: Gemma3TextConfiguration) {
        self.config = config

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize,
            dimensions: config.hiddenSize
        )

        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { layerIdx in
            Gemma3TransformerBlock(config, layerIdx: layerIdx)
        }

        self.norm = Gemma.RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)

        super.init()
    }

    func callAsFunction(
        _ inputs: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache?]? = nil
    )
        -> MLXArray
    {
        var h: MLXArray
        h = embedTokens(inputs)
        let scale = MLXArray(sqrt(Float(config.hiddenSize)), dtype: .bfloat16)
        h = h * scale.asType(h.dtype)
        var layerCache = cache
        if layerCache == nil {
            layerCache = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let globalMask = createAttentionMask(h: h, cache: cache?[config.slidingWindowPattern - 1])
        let slidingWindowMask =
            if config.slidingWindowPattern > 1 {
                createAttentionMask(h: h, cache: cache?[0], windowSize: config.slidingWindow)
            } else {
                MLXFast.ScaledDotProductAttentionMaskMode.none
            }

        for (i, layer) in layers.enumerated() {
            let isGlobal = (i % config.slidingWindowPattern == config.slidingWindowPattern - 1)
            let mask = isGlobal ? globalMask : slidingWindowMask
            h = layer(h, mask: mask, cache: layerCache?[i])
        }
        return norm(h)
    }
}

public class Gemma3TextModel: Module, LLMModel {

    @ModuleInfo public var model: Gemma3Model
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public let config: Gemma3TextConfiguration
    public var vocabularySize: Int { config.vocabularySize }

    public init(_ config: Gemma3TextConfiguration) {
        self.config = config
        self.model = Gemma3Model(config)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var out = model(inputs, mask: nil, cache: cache)
        out = lmHead(out)
        return out
    }

    public func sanitize(weights: [String: MLXArray])
        -> [String: MLXArray]
    {
        var processedWeights = weights

        // VLM models converted using mlx_vlm.convert will still have
        // the weights are under a language_model key
        let unflattened = ModuleParameters.unflattened(weights)
        if let lm = unflattened["language_model"] {
            processedWeights = Dictionary(uniqueKeysWithValues: lm.flattened())
        }

        let expectedVocab = config.vocabularySize
        let keysToCheck = [
            "model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases",
            "lm_head.weight", "lm_head.scales", "lm_head.biases",
        ]

        for key in keysToCheck {
            if let tensor = processedWeights[key], tensor.dim(0) > expectedVocab {
                processedWeights[key] = tensor[0 ..< expectedVocab]
            }
        }

        if processedWeights["lm_head.weight"] == nil {
            ["weight", "scales", "biases"].forEach { key in
                if let embedWeight = processedWeights["model.embed_tokens.\(key)"] {
                    processedWeights["lm_head.\(key)"] = embedWeight
                }
            }
        }
        return processedWeights
    }

    public func newCache(parameters: GenerateParameters? = nil) throws -> [KVCache] {
        let slidingWindow = config.slidingWindow
        let slidingWindowPattern = config.slidingWindowPattern

        return try (0 ..< config.hiddenLayers).map { i in
            let isGlobalLayer = (i % slidingWindowPattern == slidingWindowPattern - 1)
            if isGlobalLayer {
                // Global (full-attention) layers honor maxKVSize. When unbounded,
                // use a larger allocation step for long-context efficiency.
                let cache = try makeAttentionKVCache(
                    parameters: parameters, start: .compressed(headDim: config.headDim))
                if let simple = cache as? StandardKVCache {
                    simple.step = 1024
                }
                return cache
            } else {
                return try makeSlidingWindowKVCache(
                    parameters: parameters, window: slidingWindow)
            }
        }
    }

    /// Handles prompt processing for sequences
    public func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        let promptTokens = input.text.tokens
        let promptCount = promptTokens.dim(0)

        guard promptCount > 0 else {
            print("Warning: Preparing with empty prompt tokens.")
            let emptyToken = MLXArray(Int32(0))[0 ..< 0]
            return .tokens(.init(tokens: emptyToken))
        }

        // Prefill through the inner model (no lm_head) to fill the KV cache, handing only
        // the last token to the TokenIterator — skipping the 262k-vocab lm_head over every
        // prompt position is the speedup. Tuned 128 default, capped at the sliding window.
        let y = input.text
        let processed = try prefill.forEachChunk(
            total: y.tokens.size,
            defaultStepSize: Self.defaultPrefillChunkSize,
            maximumStepSize: config.slidingWindow
        ) { range in
            _ = model(y[.newAxis, range].tokens, mask: nil, cache: cache)
            asyncEval(cache)
        }
        return .tokens(y[processed...])
    }

    /// Prefill chunk size when the caller sets none, tuned for this path on Apple Silicon.
    private static let defaultPrefillChunkSize = 128
}

/// Message generator for TranslateGemma, Google's translation fine-tunes of Gemma 3.
///
/// TranslateGemma's chat template needs each user turn tagged with `source_lang_code` /
/// `target_lang_code` (ISO 639-1); supply them via `UserInput.additionalContext`. Without
/// those codes this behaves exactly like `DefaultMessageGenerator`.
public struct TranslateGemma3MessageGenerator: MessageGenerator {
    public init() {}

    public func generate(from input: UserInput) -> [Message] {
        guard
            let source = input.additionalContext?["source_lang_code"] as? String,
            let target = input.additionalContext?["target_lang_code"] as? String
        else {
            return DefaultMessageGenerator().generate(from: input)
        }
        return translationMessages(from: input, source: source, target: target)
    }

    private func translationMessages(
        from input: UserInput, source: String, target: String
    ) -> [Message] {
        let messages: [Chat.Message]
        switch input.prompt {
        case .text(let text):
            messages = [.user(text)]
        case .chat(let chat):
            messages = chat
        case .messages(let raw):
            // Already model-specific dictionaries; pass through unchanged.
            return raw
        }

        // The TranslateGemma template only supports alternating user/assistant turns.
        return messages.compactMap { message in
            switch message.role {
            case .user:
                return [
                    "role": "user",
                    "content": [
                        [
                            "type": "text",
                            "source_lang_code": source,
                            "target_lang_code": target,
                            "text": message.content,
                        ]
                    ],
                ]
            case .assistant:
                return ["role": "assistant", "content": message.content]
            case .system, .tool:
                return nil
            }
        }
    }
}

extension Gemma3TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
