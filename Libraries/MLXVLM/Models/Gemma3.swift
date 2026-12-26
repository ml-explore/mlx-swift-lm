import CoreImage
import MLX
import MLXLMCommon
import MLXNN

// Based on https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/gemma3

// MARK: - Text Configuration

public struct Gemma3TextConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let intermediateSize: Int
    public let slidingWindow: Int
    public let ropeScaling: [String: StringOrNumber]?
    public let finalLogitSoftcapping: Float?

    public let vocabularySize: Int = 262208
    public let rmsNormEps: Float = 1.0e-6

    // Decoded from JSON when present, with fallback if not

    private let _attentionHeads: Int?
    private let _kvHeads: Int?
    private let _headDim: Int?
    private let _queryPreAttnScalar: Float?

    // Not included in 4B model config.json, included for 12B and 27B models
    public var attentionHeads: Int {
        _attentionHeads ?? 8
    }

    // Not included in 4B model config.json, included for 12B and 27B models
    public var kvHeads: Int {
        _kvHeads ?? 4
    }

    // Not included in 4B and 12B model config.json, included for 27B model
    public var headDim: Int {
        _headDim ?? 256
    }

    // Not included in 4B and 12B model config.json, included for 27B model
    public var queryPreAttnScalar: Float {
        _queryPreAttnScalar ?? 256
    }

    public let ropeTheta: Float = 1_000_000.0
    public let ropeLocalBaseFreq: Float = 10_000.0
    public let ropeTraditional: Bool = false
    public let mmTokensPerImage: Int = 256
    public let slidingWindowPattern: Int = 6
    public let maxPositionEmbeddings: Int = 4096

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case slidingWindow = "sliding_window"
        case ropeScaling = "rope_scaling"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case _attentionHeads = "num_attention_heads"
        case _kvHeads = "num_key_value_heads"
        case _headDim = "head_dim"
        case _queryPreAttnScalar = "query_pre_attn_scalar"
    }

    // Kept out of `CodingKeys` so the synthesized `Encodable` is unchanged.
    private enum RopeParametersCodingKeys: String, CodingKey {
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decode(String.self, forKey: .modelType)
        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        slidingWindow = try container.decode(Int.self, forKey: .slidingWindow)
        ropeScaling =
            try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
            ?? Self.fullAttentionRopeParameters(from: decoder)
        finalLogitSoftcapping = try container.decodeIfPresent(
            Float.self, forKey: .finalLogitSoftcapping)
        _attentionHeads = try container.decodeIfPresent(Int.self, forKey: ._attentionHeads)
        _kvHeads = try container.decodeIfPresent(Int.self, forKey: ._kvHeads)
        _headDim = try container.decodeIfPresent(Int.self, forKey: ._headDim)
        _queryPreAttnScalar = try container.decodeIfPresent(
            Float.self, forKey: ._queryPreAttnScalar)
    }

    /// Newer `transformers` exports set `rope_scaling` to null and write `rope_parameters`
    /// instead, either keyed by layer type or flat.
    private static func fullAttentionRopeParameters(
        from decoder: Decoder
    ) -> [String: StringOrNumber]? {
        guard let container = try? decoder.container(keyedBy: RopeParametersCodingKeys.self)
        else { return nil }
        if let byLayerType = try? container.decodeIfPresent(
            [String: [String: StringOrNumber]].self, forKey: .ropeParameters)
        {
            return byLayerType["full_attention"]
        }
        return try? container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)
    }
}

// MARK: - Vision Configuration

public struct Gemma3VisionConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenLayers: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let attentionHeads: Int
    public let patchSize: Int
    public let imageSize: Int

    public let numChannels: Int = 3
    public let layerNormEps: Float = 1e-6

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenLayers = "num_hidden_layers"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case patchSize = "patch_size"
        case imageSize = "image_size"
    }
}

// MARK: - Model Configuration

public struct Gemma3Configuration: Codable, Sendable {
    public let textConfiguration: Gemma3TextConfiguration
    public let visionConfiguration: Gemma3VisionConfiguration
    public let modelType: String
    public let mmTokensPerImage: Int
    public let quantization: BaseConfiguration.Quantization?

    private let _vocabularySize: Int?
    private let _padTokenId: Int?

    // Computed properties that use the text configuration or provide defaults

    public var vocabularySize: Int {
        _vocabularySize ?? textConfiguration.vocabularySize
    }

    public var hiddenSize: Int {
        textConfiguration.hiddenSize
    }

    public var padTokenId: Int {
        _padTokenId ?? 0
    }

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case modelType = "model_type"
        case mmTokensPerImage = "mm_tokens_per_image"
        case quantization

        case _vocabularySize = "vocab_size"
        case _padTokenId = "pad_token_id"
    }
}

// MARK: - Attention

private class Attention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let repeats: Int
    let headDim: Int
    let layerIdx: Int
    let scale: Float
    let isSliding: Bool

    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "o_proj") var outputProj: Linear

    @ModuleInfo(key: "q_norm") var queryNorm: Gemma.RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: Gemma.RMSNorm

    @ModuleInfo var rope: RoPELayer

    init(config: Gemma3TextConfiguration, layerIdx: Int) {
        let dim = config.hiddenSize
        self.numHeads = config.attentionHeads
        self.numKVHeads = config.kvHeads
        self.repeats = numHeads / numKVHeads
        self.headDim = config.headDim
        self.layerIdx = layerIdx

        self.scale = pow(config.queryPreAttnScalar, -0.5)

        self._queryProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
        self._keyProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        self._valueProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
        self._outputProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)

        self._queryNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: headDim, eps: config.rmsNormEps)
        self._keyNorm.wrappedValue = Gemma.RMSNorm(dimensions: headDim, eps: config.rmsNormEps)

        // Gemma3 uses sliding window attention pattern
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

        // Reshape for multi-head attention
        queries = queries.reshaped(B, L, numHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, numKVHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, numKVHeads, -1).transposed(0, 2, 1, 3)

        // Apply normalization
        queries = queryNorm(queries)
        keys = keyNorm(keys)

        // Apply rotary position embedding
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

// MARK: - MLP

private class MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        self._gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(geGLU(gateProj(x), upProj(x)))
    }
}

// MARK: - TransformerBlock

private class TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: Attention
    @ModuleInfo var mlp: MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm: Gemma.RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: Gemma.RMSNorm

    let numAttentionHeads: Int
    let hiddenSize: Int

    init(config: Gemma3TextConfiguration, layerIdx: Int) {
        self.numAttentionHeads = config.attentionHeads
        self.hiddenSize = config.hiddenSize

        self._selfAttention.wrappedValue = Attention(config: config, layerIdx: layerIdx)
        self.mlp = MLP(dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)

        self._inputLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache? = nil
    ) -> MLXArray {
        let r = selfAttention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = Gemma.clipResidual(x, postAttentionLayerNorm(r))
        let r2 = mlp(preFeedforwardLayerNorm(h))
        let out = Gemma.clipResidual(h, postFeedforwardLayerNorm(r2))
        return out
    }
}

// MARK: - GemmaModel

private class GemmaModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [TransformerBlock]
    @ModuleInfo var norm: Gemma.RMSNorm

    let config: Gemma3TextConfiguration

    init(_ config: Gemma3TextConfiguration) {
        self.config = config

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize,
            dimensions: config.hiddenSize
        )

        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { layerIdx in
            TransformerBlock(config: config, layerIdx: layerIdx)
        }

        self.norm = Gemma.RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil,
        inputEmbedding: MLXArray? = nil,
        imageMask: MLXArray? = nil,
        cache: [KVCache?]? = nil
    ) -> MLXArray {
        var h: MLXArray
        if let inputEmbedding = inputEmbedding {
            h = inputEmbedding
        } else if let inputs = inputs {
            h = embedTokens(inputs)
        } else {
            fatalError("Either inputs or inputEmbedding must be provided")
        }

        // Apply embedding scaling in the embeddings' dtype: the token ids' integer dtype
        // would truncate it.
        let scale = MLXArray(sqrtf(Float(config.hiddenSize)), dtype: .bfloat16).asType(h.dtype)
        h = h * scale

        var layerCache = cache
        if layerCache == nil {
            layerCache = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let globalCache = cache?[config.slidingWindowPattern - 1]
        var globalMask = createAttentionMask(
            h: h, cache: globalCache, returnArray: imageMask != nil)
        var slidingWindowMask =
            if config.slidingWindowPattern > 1 {
                createAttentionMask(
                    h: h, cache: cache?[0], windowSize: config.slidingWindow,
                    returnArray: imageMask != nil)
            } else {
                MLXFast.ScaledDotProductAttentionMaskMode.none
            }
        if let imageMask {
            // The soft tokens of one image attend to each other in both directions. An image is
            // shorter than the window, so the sliding mask needs no other change.
            let tokenTypeIds = imageMask.asType(.int32)
            globalMask = gemma4ApplyBlockwiseBidirectionalOverlay(
                globalMask, tokenTypeIds: tokenTypeIds, sequenceLength: h.dim(1),
                cacheOffset: globalCache?.offset ?? 0, windowSize: nil)
            slidingWindowMask = gemma4ApplyBlockwiseBidirectionalOverlay(
                slidingWindowMask, tokenTypeIds: tokenTypeIds, sequenceLength: h.dim(1),
                cacheOffset: cache?[0]?.offset ?? 0, windowSize: config.slidingWindow)
        }

        for (i, layer) in layers.enumerated() {
            let isGlobal = (i % config.slidingWindowPattern == config.slidingWindowPattern - 1)
            let mask = isGlobal ? globalMask : slidingWindowMask
            h = layer(h, mask: mask, cache: layerCache?[i])
        }
        return norm(h)
    }
}

// MARK: - LanguageModel

private class LanguageModel: Module, KVCacheDimensionProvider {
    @ModuleInfo var model: GemmaModel
    @ModuleInfo(key: "lm_head") var lmHead: Module  // Can be Linear or QuantizedLinear

    let config: Gemma3TextConfiguration
    var kvHeads: [Int]
    var kvCacheStart: KVCacheStart { .deferred }

    init(_ config: Gemma3TextConfiguration) {
        self.config = config
        self.model = GemmaModel(config)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        self.kvHeads = Array(repeating: config.kvHeads, count: config.hiddenLayers)
    }

    /// Creates appropriate cache types for each layer.
    /// Global layers honor caller-requested capacity. Local layers retain the
    /// architecture sliding window for typed requests and are capped by legacy
    /// ``GenerateParameters/maxKVSize``.
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let slidingWindow = config.slidingWindow > 0 ? config.slidingWindow : 4096
        let slidingWindowPattern = config.slidingWindowPattern
        return try (0 ..< config.hiddenLayers).map { i in
            let isGlobalLayer = (i % slidingWindowPattern == slidingWindowPattern - 1)
            if isGlobalLayer {
                return try makeAttentionKVCache(parameters: parameters, start: .deferred)
            } else {
                return try makeSlidingWindowKVCache(
                    parameters: parameters, window: slidingWindow)
            }
        }
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil,
        cache: [KVCache]? = nil,
        inputEmbedding: MLXArray? = nil,
        imageMask: MLXArray? = nil
    ) -> LMOutput {
        let optionalCache = cache?.map { $0 as KVCache? }
        let out = model(
            inputs, inputEmbedding: inputEmbedding, imageMask: imageMask, cache: optionalCache)

        // Call the lmHead (works whether it's Linear or QuantizedLinear)
        var finalLogits: MLXArray
        if let linear = lmHead as? Linear {
            finalLogits = linear(out)
        } else if let quantized = lmHead as? QuantizedLinear {
            finalLogits = quantized(out)
        } else {
            fatalError("lmHead must be Linear or QuantizedLinear")
        }

        // Apply final logit softcapping if configured
        if let softcap = config.finalLogitSoftcapping, softcap > 0 {
            let scale = MLXArray(softcap)
            finalLogits = tanh(finalLogits / scale) * scale
        }

        return LMOutput(logits: finalLogits)
    }

    func sanitize(
        weights: [String: MLXArray], quantizationConfig: BaseConfiguration.Quantization? = nil
    )
        -> [String: MLXArray]
    {
        var processedWeights = weights

        // Check if we have quantized weights
        let hasQuantizedLmHead = hasQuantizedWeights(
            layerPath: "language_model.lm_head", in: weights)

        if hasQuantizedLmHead {
            // Use quantization config from model configuration if available
            let q = quantizationConfig?.asTuple ?? (64, 4, .affine)

            // Only quantize layers that actually have quantized weights
            quantize(model: self) { path, module in
                // Check each specific layer path for quantized weights
                let fullPath = "language_model.\(path)"
                if weights["\(fullPath).scales"] != nil
                    && weights["\(fullPath).weight"]?.dtype == .uint32
                {
                    return q
                }
                return nil
            }
        } else {
            // Handle weight tying for regular (non-quantized) lm_head
            if processedWeights["language_model.lm_head.weight"] == nil {
                if let embedWeight = processedWeights["language_model.model.embed_tokens.weight"] {
                    processedWeights["language_model.lm_head.weight"] = embedWeight
                }
            }
        }

        // Remove unused precomputed rotary freqs
        return processedWeights.filter { key, _ in
            !key.contains("self_attn.rotary_emb.inv_freq")
        }
    }

    /// Check if a layer has quantized weights
    private func hasQuantizedWeights(layerPath: String, in weights: [String: MLXArray]) -> Bool {
        let scalesKey = "\(layerPath).scales"
        let biasesKey = "\(layerPath).biases"
        let weightKey = "\(layerPath).weight"

        let hasScales = weights[scalesKey] != nil
        let hasBiases = weights[biasesKey] != nil
        let hasWeight = weights[weightKey]?.dtype == .uint32

        return hasScales && hasBiases && hasWeight
    }
}

// MARK: - Vision Model Components

private class VisionAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProj: Linear
    @ModuleInfo(key: "k_proj") var keyProj: Linear
    @ModuleInfo(key: "v_proj") var valueProj: Linear
    @ModuleInfo(key: "out_proj") var outputProj: Linear

    let numHeads: Int
    let scale: Float

    init(
        dimensions: Int,
        numHeads: Int,
        queryInputDimensions: Int? = nil,
        keyInputDimensions: Int? = nil,
        valueInputDimensions: Int? = nil,
        valueDimensions: Int? = nil,
        valueOutputDimensions: Int? = nil,
        bias: Bool = true
    ) {
        if dimensions % numHeads != 0 {
            fatalError("The input feature dimensions should be divisible by the number of heads")
        }

        self.numHeads = numHeads
        let headDim = dimensions / numHeads
        self.scale = pow(Float(headDim), -0.5)

        let queryInputDims = queryInputDimensions ?? dimensions
        let keyInputDims = keyInputDimensions ?? dimensions
        let valueInputDims = valueInputDimensions ?? keyInputDims
        let valueDims = valueDimensions ?? dimensions
        let valueOutputDims = valueOutputDimensions ?? dimensions

        self._queryProj.wrappedValue = Linear(queryInputDims, dimensions, bias: bias)
        self._keyProj.wrappedValue = Linear(keyInputDims, dimensions, bias: bias)
        self._valueProj.wrappedValue = Linear(valueInputDims, valueDims, bias: bias)
        self._outputProj.wrappedValue = Linear(valueDims, valueOutputDims, bias: bias)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none)
        -> MLXArray
    {
        var queries = queryProj(x)
        var keys = keyProj(x)
        var values = valueProj(x)

        let (B, L, _) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let S = keys.dim(1)

        queries = queries.reshaped(B, L, numHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, S, numHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, S, numHeads, -1).transposed(0, 2, 1, 3)

        let output = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return outputProj(output)
    }
}

private class VisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo var activationFn: GELU

    init(config: Gemma3VisionConfiguration) {
        self.activationFn = GELU(approximation: .precise)
        self._fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
        self._fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = fc1(x)
        x = activationFn(x)
        return fc2(x)
    }
}

private class EncoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: VisionAttention
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo var mlp: VisionMLP
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm

    let embedDim: Int

    init(config: Gemma3VisionConfiguration) {
        self.embedDim = config.hiddenSize

        self._selfAttention.wrappedValue = VisionAttention(
            dimensions: config.hiddenSize,
            numHeads: config.attentionHeads,
            bias: true
        )

        self._layerNorm1.wrappedValue = LayerNorm(dimensions: embedDim, eps: config.layerNormEps)
        self.mlp = VisionMLP(config: config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: embedDim, eps: config.layerNormEps)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none)
        -> MLXArray
    {
        let r = selfAttention(layerNorm1(x), mask: mask)
        let h = x + r
        let r2 = mlp(layerNorm2(h))
        return h + r2
    }
}

private class Encoder: Module {
    @ModuleInfo var layers: [EncoderLayer]

    init(config: Gemma3VisionConfiguration) {
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in
            EncoderLayer(config: config)
        }
    }

    func callAsFunction(
        _ x: MLXArray,
        outputHiddenStates: Bool = false,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> (MLXArray, [MLXArray]?) {
        var encoderStates: [MLXArray]? = outputHiddenStates ? [x] : nil
        var h = x

        for layer in layers {
            h = layer(h, mask: mask)
            if outputHiddenStates {
                encoderStates?.append(h)
            }
        }

        return (h, encoderStates)
    }
}

private class VisionEmbeddings: Module, UnaryLayer {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    let config: Gemma3VisionConfiguration
    let embedDim: Int
    let imageSize: Int
    let patchSize: Int
    let numPatches: Int
    let numPositions: Int

    init(config: Gemma3VisionConfiguration) {
        self.config = config
        self.embedDim = config.hiddenSize
        self.imageSize = config.imageSize
        self.patchSize = config.patchSize

        self._patchEmbedding.wrappedValue = Conv2d(
            inputChannels: config.numChannels,
            outputChannels: embedDim,
            kernelSize: IntOrPair(patchSize),
            stride: IntOrPair(patchSize)
        )

        self.numPatches = (imageSize / patchSize) * (imageSize / patchSize)
        self.numPositions = numPatches

        self._positionEmbedding.wrappedValue = Embedding(
            embeddingCount: numPositions,
            dimensions: embedDim
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var patchEmbeddings = patchEmbedding(x)
        patchEmbeddings = flattened(patchEmbeddings, start: 1, end: 2)

        // Check if we have the expected number of patches (safety net for config mismatches)
        let actualNumPatches = patchEmbeddings.dim(1)
        let useNumPositions = min(actualNumPatches, numPositions)

        // Use position IDs from 0 to numPositions
        let positionIds = MLXArray(Array(0 ..< useNumPositions))[.newAxis, 0...]
        var embeddings = patchEmbeddings

        // Add position embeddings only to the patches we have positions for
        if useNumPositions == actualNumPatches {
            // Normal case: add position embeddings to all patches
            embeddings = embeddings + positionEmbedding(positionIds)
        } else {
            // Safety case: only add to first N patches to avoid broadcast error
            let positionedPatches =
                embeddings[0..., ..<useNumPositions, 0...] + positionEmbedding(positionIds)
            let remainingPatches = embeddings[0..., useNumPositions..., 0...]
            embeddings = concatenated([positionedPatches, remainingPatches], axis: 1)
        }

        return embeddings
    }
}

private class SigLipVisionModel: Module {
    @ModuleInfo var embeddings: VisionEmbeddings
    @ModuleInfo var encoder: Encoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm

    init(config: Gemma3VisionConfiguration) {
        self.embeddings = VisionEmbeddings(config: config)
        self.encoder = Encoder(config: config)
        self._postLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        outputHiddenStates: Bool = false
    ) -> (MLXArray, MLXArray, [MLXArray]?) {
        let x = embeddings(x)

        let (encoderOutput, encoderStates) = encoder(
            x,
            outputHiddenStates: outputHiddenStates,
            mask: .none
        )

        let poolerOutput = postLayerNorm(encoderOutput)

        return (poolerOutput, x, encoderStates)
    }
}

private class VisionModel: Module {
    @ModuleInfo(key: "vision_model") var visionModel: SigLipVisionModel

    let modelType: String

    init(config: Gemma3VisionConfiguration) {
        self.modelType = config.modelType
        self._visionModel.wrappedValue = SigLipVisionModel(config: config)
    }

    func callAsFunction(
        _ x: MLXArray,
        outputHiddenStates: Bool = false
    ) -> (MLXArray, MLXArray, [MLXArray]?) {
        visionModel(x, outputHiddenStates: outputHiddenStates)
    }

    /// Check if array is already in MLX format for conv2d weights
    private func checkArrayShape(_ arr: MLXArray) -> Bool {
        let shape = arr.shape

        // Check if the shape has 4 dimensions
        guard shape.count == 4 else { return false }

        let (outChannels, kH, kW, _) = (shape[0], shape[1], shape[2], shape[3])

        // Check if out_channels is the largest, and kH and kW are the same
        return (outChannels >= kH) && (outChannels >= kW) && (kH == kW)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitizedWeights = [String: MLXArray]()

        for (k, v) in weights {
            // Handle vision model quantized weights if they exist
            if k.contains("vision_tower") && hasQuantizedWeights(layerPath: k, in: weights) {
                // Keep quantized weights as-is - they will be handled by QuantizedLinear at runtime
                sanitizedWeights[k] = v
            } else if k.contains("patch_embedding.weight") {
                // PyTorch conv2d weight tensors have shape:
                //   [out_channels, in_channels, kH, KW]
                // MLX conv2d expects the weight be of shape:
                //   [out_channels, kH, KW, in_channels]
                if checkArrayShape(v) {
                    sanitizedWeights[k] = v
                } else {
                    sanitizedWeights[k] = v.transposed(0, 2, 3, 1)
                }
            } else {
                sanitizedWeights[k] = v
            }
        }

        return sanitizedWeights
    }

    /// Check if a layer has quantized weights (copied from LanguageModel)
    private func hasQuantizedWeights(layerPath: String, in weights: [String: MLXArray]) -> Bool {
        let scalesKey = "\(layerPath).scales"
        let biasesKey = "\(layerPath).biases"
        let weightKey = "\(layerPath).weight"

        return weights[scalesKey] != nil && weights[biasesKey] != nil
            && weights[weightKey]?.dtype == .uint32
    }
}

// MARK: - Multimodal Projector

class Gemma3MultiModalProjector: Module, UnaryLayer {
    @ModuleInfo(key: "mm_input_projection_weight") var mmInputProjectionWeight: MLXArray
    @ModuleInfo(key: "mm_soft_emb_norm") var mmSoftEmbNorm: Gemma.RMSNorm
    @ModuleInfo var avgPool: AvgPool2d

    let config: Gemma3Configuration
    let patchesPerImage: Int
    let tokensPerSide: Int
    let kernelSize: Int

    init(config: Gemma3Configuration) {
        self.config = config

        self._mmInputProjectionWeight.wrappedValue = ones([
            config.visionConfiguration.hiddenSize,
            config.textConfiguration.hiddenSize,
        ])

        self._mmSoftEmbNorm.wrappedValue = Gemma.RMSNorm(
            dimensions: config.visionConfiguration.hiddenSize,
            eps: config.visionConfiguration.layerNormEps
        )

        self.patchesPerImage =
            config.visionConfiguration.imageSize / config.visionConfiguration.patchSize

        self.tokensPerSide = Int(sqrt(Double(config.mmTokensPerImage)))
        self.kernelSize = patchesPerImage / tokensPerSide

        self.avgPool = AvgPool2d(
            kernelSize: IntOrPair(kernelSize),
            stride: IntOrPair(kernelSize)
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, _, l) = (x.dim(0), x.dim(1), x.dim(2))

        // Use fixed config values
        var reshapedVisionOutputs = x.transposed(0, 2, 1)
        reshapedVisionOutputs = reshapedVisionOutputs.reshaped(
            b, l, patchesPerImage, patchesPerImage
        )

        // Transpose to place spatial dimensions in indices 1, 2
        reshapedVisionOutputs = reshapedVisionOutputs.transposed(0, 2, 3, 1)
        // Use fixed average pooling
        var pooledVisionOutputs = avgPool(reshapedVisionOutputs)
        pooledVisionOutputs = pooledVisionOutputs.transposed(0, 3, 1, 2).flattened(start: 2)
        pooledVisionOutputs = pooledVisionOutputs.transposed(0, 2, 1)

        let normedVisionOutputs = mmSoftEmbNorm(pooledVisionOutputs)

        let projectedVisionOutputs = einsum(
            "btm,md->btd",
            normedVisionOutputs,
            mmInputProjectionWeight
        )

        return projectedVisionOutputs.asType(x.dtype)
    }
}

/// Inserts image features into text embeddings at specified token positions
/// Implements the multimodal fusion approach used in Gemma3 VLM
private func maskedScatter(
    finalEmbedding: MLXArray,
    imageMaskExpanded: MLXArray,
    scaledImageFeatures: MLXArray
) -> MLXArray {
    // Reshape the tensors to 1D
    let finalEmbeddingShape = finalEmbedding.shape
    let scaledImageFeaturesFlattened = scaledImageFeatures.flattened()
    let finalEmbeddingFlattened = finalEmbedding.flattened()
    let imageMaskExpandedFlattened = imageMaskExpanded.flattened()

    let maskValues = imageMaskExpandedFlattened.asArray(Bool.self)
    let imagePositionIndices = maskValues.enumerated().compactMap { index, value in
        value ? UInt32(index) : nil
    }

    guard !imagePositionIndices.isEmpty else {
        return finalEmbedding
    }

    // Scatter the scaled image features into the special image token positions
    let imagePositions = MLXArray(imagePositionIndices)
    guard scaledImageFeaturesFlattened.dim(0) == imagePositions.dim(0) else {
        fatalError(
            """
            Critical error in maskedScatter: Size mismatch between image features and positions.
            Image features: \(scaledImageFeaturesFlattened.dim(0))
            Image positions: \(imagePositions.dim(0))
            """)
    }
    finalEmbeddingFlattened[imagePositions] = scaledImageFeaturesFlattened
    return finalEmbeddingFlattened.reshaped(finalEmbeddingShape)
}

// MARK: - Gemma 3 Model

public class Gemma3: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_tower") private var visionTower: VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: LanguageModel
    @ModuleInfo(key: "multi_modal_projector") var multiModalProjector: Gemma3MultiModalProjector

    public let config: Gemma3Configuration

    /// The image placeholder after the processor expands `<start_of_image>`.
    static let imageTokenId = 262144

    public var vocabularySize: Int { config.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }

    /// Create cache with proper types for each layer
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        return try languageModel.newCache(parameters: parameters)
    }

    public init(_ config: Gemma3Configuration) {
        self.config = config

        self._visionTower.wrappedValue = VisionModel(config: config.visionConfiguration)
        self._languageModel.wrappedValue = LanguageModel(config.textConfiguration)
        self._multiModalProjector.wrappedValue = Gemma3MultiModalProjector(config: config)
    }

    private func getInputEmbeddings(
        inputIds: MLXArray? = nil,
        pixelValues: MLXArray? = nil,
        mask: MLXArray? = nil
    ) -> (MLXArray, MLXArray?) {
        guard let pixelValues else {
            return (languageModel.model.embedTokens(inputIds!), nil)
        }

        let inputsEmbeds = languageModel.model.embedTokens(inputIds!)

        // Process image through vision tower
        let processedPixels = pixelValues.transposed(0, 2, 3, 1).asType(inputsEmbeds.dtype)

        let (hiddenState, _, _) = visionTower(
            processedPixels,
            outputHiddenStates: true
        )

        let imageFeatures = multiModalProjector(hiddenState)

        let (finalEmbedding, finalAttentionMask4d) = prepareInputsForMultimodal(
            imageFeatures: imageFeatures,
            inputsEmbeds: inputsEmbeds,
            inputIds: inputIds!,
            attentionMask: mask
        )

        return (finalEmbedding, finalAttentionMask4d)
    }

    private func prepareInputsForMultimodal(
        imageFeatures: MLXArray,
        inputsEmbeds: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXArray?
    ) -> (MLXArray, MLXArray?) {
        let embedDim = inputsEmbeds.dim(2)

        // Scale image features to match text embedding magnitude
        let scaledImageFeatures = imageFeatures / sqrt(Float(config.textConfiguration.hiddenSize))

        // Use input embeddings as starting point
        var finalEmbedding = inputsEmbeds

        let padTokenId = config.padTokenId
        let imageTokenId = Self.imageTokenId

        // Create masks for different token types
        let imageMask = MLX.equal(inputIds, MLXArray(imageTokenId))
        let padMask = MLX.equal(inputIds, MLXArray(padTokenId))

        // Expand masks to match embedding dimension
        var imageMaskExpanded = expandedDimensions(imageMask, axis: -1)
        imageMaskExpanded = repeated(imageMaskExpanded, count: embedDim, axis: -1)

        // Apply pad mask to final embedding
        var padMaskExpanded = expandedDimensions(padMask, axis: -1)
        padMaskExpanded = repeated(padMaskExpanded, count: embedDim, axis: -1)
        finalEmbedding = MLX.where(
            padMaskExpanded, MLXArray.zeros(like: finalEmbedding), finalEmbedding)

        // Insert image token embeddings using masked_scatter
        finalEmbedding = maskedScatter(
            finalEmbedding: finalEmbedding,
            imageMaskExpanded: imageMaskExpanded,
            scaledImageFeatures: scaledImageFeatures
        )

        var finalAttentionMask4d: MLXArray? = nil
        if let attentionMask = attentionMask {
            let attentionMaskExpanded1 = expandedDimensions(attentionMask, axis: 1)
            let attentionMaskExpanded2 = expandedDimensions(attentionMask, axis: 2)
            finalAttentionMask4d = attentionMaskExpanded1 * attentionMaskExpanded2
            finalAttentionMask4d = expandedDimensions(finalAttentionMask4d!, axis: 1)
        }

        return (finalEmbedding.asType(inputsEmbeds.dtype), finalAttentionMask4d)
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws
        -> PrepareResult
    {
        let convertedCache = cache.compactMap { $0 as KVCache }

        guard let imagePixels = input.image?.pixels else {
            var tokens = input.text.tokens
            if tokens.ndim == 1 { tokens = tokens.expandedDimensions(axis: 0) }
            let totalPositions = tokens.dim(1)
            let processed = try prefill.forEachChunk(total: totalPositions) { range in
                _ = languageModel(tokens[0..., range], cache: convertedCache)
                asyncEval(cache)
            }
            if processed > 0 { eval(cache) }
            let result = languageModel(tokens[0..., processed...], cache: convertedCache)
            prefill.progress?(totalPositions, totalPositions)
            return .logits(result)
        }

        let (inputEmbeddings, _) = getInputEmbeddings(
            inputIds: input.text.tokens,
            pixelValues: imagePixels,
            mask: input.text.mask
        )

        let imageMask = input.text.tokens .== Self.imageTokenId
        let spans = Self.imageSpans(imageMask)
        func forward(_ range: Range<Int>) -> LMOutput {
            languageModel(
                nil, cache: convertedCache,
                inputEmbedding: inputEmbeddings[0..., range, 0...],
                imageMask: spans.contains { $0.overlaps(range) } ? imageMask[0..., range] : nil)
        }

        let totalPositions = inputEmbeddings.dim(1)
        let processed = try prefill.forEachChunk(total: totalPositions, keepingWhole: spans) {
            range in
            _ = forward(range)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let result = forward(processed ..< totalPositions)
        prefill.progress?(totalPositions, totalPositions)
        return .logits(result)
    }

    /// The runs of positions that hold an image token in any row of `imageMask`.
    private static func imageSpans(_ imageMask: MLXArray) -> [Range<Int>] {
        var spans: [Range<Int>] = []
        for (index, isImage) in imageMask.any(axis: 0).asArray(Bool.self).enumerated()
        where isImage {
            if let last = spans.last, last.upperBound == index {
                spans[spans.count - 1] = last.lowerBound ..< index + 1
            } else {
                spans.append(index ..< index + 1)
            }
        }
        return spans
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        return languageModel(inputs, cache: cache).logits
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // Handle language model sanitization first (quantization, weight tying, etc.)
        var processedWeights = languageModel.sanitize(
            weights: weights, quantizationConfig: config.quantization)

        // Handle vision model sanitization (conv2d weight reshaping, etc.)
        processedWeights = visionTower.sanitize(weights: processedWeights)

        return processedWeights
    }
}

public struct Gemma3Processor: UserInputProcessor {
    private let config: Gemma3ProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: Gemma3ProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    public func preprocess(images: [CIImage], processing: UserInput.Processing?) throws -> (
        MLXArray, THW
    ) {
        var userProcessing = processing ?? UserInput.Processing()
        // Always use the vision configuration's imageSize. Ignore UserInput resize setting.
        let targetSize = CGSize(width: config.imageSize, height: config.imageSize)

        // Force the correct size for vision model alignment
        userProcessing.resize = targetSize

        let processedImages = images.map { image in
            let processedImage = MediaProcessing.apply(image, processing: userProcessing)
            let srgbImage = MediaProcessing.inSRGBToneCurveSpace(processedImage)
            let resizedImage = MediaProcessing.resampleBicubic(srgbImage, to: targetSize)
            let normalizedImage = MediaProcessing.normalize(
                resizedImage, mean: config.imageMeanTuple, std: config.imageStdTuple)
            return MediaProcessing.asMLXArray(normalizedImage)
        }

        let pixelValues = concatenated(processedImages)

        return (pixelValues, THW(images.count, config.imageSize, config.imageSize))
    }

    /// Replaces each `<start_of_image>` with the image as the model was trained to read it:
    /// a blank line, the start token, the soft tokens, the end token and another blank line.
    private func expandImages(in promptTokens: [Int]) -> [Int] {
        let startOfImageTokenId = 255999
        let endOfImageTokenId = 256000
        let image =
            [startOfImageTokenId]
            + Array(repeating: config.imageTokenId, count: config.imageSeqLength)
            + [endOfImageTokenId]

        // A run of newlines is one token, so the blank lines join the newlines next to them.
        func newlines(_ token: Int) -> String? {
            guard let text = tokenizer.convertIdToToken(token), !text.isEmpty,
                text.allSatisfy({ $0 == "\n" })
            else { return nil }
            return text
        }
        func encode(_ newlines: String) -> [Int] {
            newlines.isEmpty ? [] : tokenizer.encode(text: newlines, addSpecialTokens: false)
        }

        var expanded: [Int] = []
        // The newlines after an image that are not in `expanded` yet.
        var pending = ""
        for token in promptTokens {
            if token == startOfImageTokenId {
                while let last = expanded.last, let text = newlines(last) {
                    pending = text + pending
                    expanded.removeLast()
                }
                expanded += encode(pending + "\n\n") + image
                pending = "\n\n"
            } else if !pending.isEmpty, let text = newlines(token) {
                pending += text
            } else {
                expanded += encode(pending) + [token]
                pending = ""
            }
        }
        return expanded + encode(pending)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        // Use structured content message generator for Gemma3's chat template
        let messages = Qwen2VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))

        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)

        if input.images.isEmpty {
            // No mask: one unpadded sequence needs none, and a mask stops prompt-cache reuse.
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        // Process images if any
        var processedImage: LMInput.ProcessedImage?

        if !input.images.isEmpty {
            let imagePixelsAndFrames = try input.images.map {
                try preprocess(images: [$0.asCIImage()], processing: input.processing)
            }
            let imagePixelsConcatenated = concatenated(imagePixelsAndFrames.map { $0.0 })
            processedImage = LMInput.ProcessedImage(
                pixels: imagePixelsConcatenated,
                frames: imagePixelsAndFrames.map { $0.1 }
            )

            promptTokens = expandImages(in: promptTokens)
        }

        return LMInput(
            text: .init(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0)),
            image: processedImage
        )
    }
}

public struct Gemma3ProcessorConfiguration: Codable, Sendable {
    // Fields from the preprocessor_config.json
    public let processorClass: String
    public let imageProcessorType: String
    public let doNormalize: Bool
    public let doRescale: Bool
    public let doResize: Bool
    public let imageMean: [CGFloat]
    public let imageStd: [CGFloat]
    public let imageSeqLength: Int
    public let resample: Int
    public let rescaleFactor: Float
    public let size: ImageSize

    // Optional fields
    public let doConvertRgb: Bool?
    public let doPanAndScan: Bool?
    public let panAndScanMaxNumCrops: Int?
    public let panAndScanMinCropSize: Int?
    public let panAndScanMinRatioToActivate: Float?

    // Image token identifier from model configuration
    public let imageTokenId: Int = 262144

    public struct ImageSize: Codable, Sendable {
        public let height: Int
        public let width: Int
    }

    // Computed properties for convenience
    public var imageSize: Int { size.height }

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageMean[0], imageMean[1], imageMean[2])
    }

    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageStd[0], imageStd[1], imageStd[2])
    }

    enum CodingKeys: String, CodingKey {
        case processorClass = "processor_class"
        case imageProcessorType = "image_processor_type"
        case doNormalize = "do_normalize"
        case doRescale = "do_rescale"
        case doResize = "do_resize"
        case doConvertRgb = "do_convert_rgb"
        case doPanAndScan = "do_pan_and_scan"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case imageSeqLength = "image_seq_length"
        case resample
        case rescaleFactor = "rescale_factor"
        case size
        case panAndScanMaxNumCrops = "pan_and_scan_max_num_crops"
        case panAndScanMinCropSize = "pan_and_scan_min_crop_size"
        case panAndScanMinRatioToActivate = "pan_and_scan_min_ratio_to_activate"
    }
}

extension Gemma3: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Gemma3: PreparedInputSplitting {

    /// Keep the images whose placeholders fall in the suffix. Each image is one row of
    /// the vision batch, encoded on its own, and no token attends to a later image, so
    /// dropping cached images leaves the rest unchanged.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard input.image?.pixels.ndim == 4 else { return nil }
        return ImagePromptSplit.rows(
            input, droppingFirst: prefixTokenCount, imageTokenId: Self.imageTokenId)
    }
}
