//
//  Idefics3.swift
//  mlx-swift-lm
//
//  Created by SHUHONG WU on 12/13/24.
//

// port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/idefics3

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct Idefics3Configuration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public let modelType: String
        public let hiddenSize: Int
        public var numHiddenLayers: Int { _numHiddenLayers ?? 32 }
        public let intermediateSize: Int
        public let numAttentionHeads: Int
        public let rmsNormEps: Float
        public let vocabSize: Int
        public let numKeyValueHeads: Int
        public let ropeTheta: Float
        public var ropeTraditional: Bool { _ropeTraditional ?? false }
        public var tieWordEmbeddings: Bool { _tieWordEmbeddings ?? false }

        private let _numHiddenLayers: Int?
        private let _ropeTraditional: Bool?
        private let _tieWordEmbeddings: Bool?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case _numHiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case numAttentionHeads = "num_attention_heads"
            case rmsNormEps = "rms_norm_eps"
            case vocabSize = "vocab_size"
            case numKeyValueHeads = "num_key_value_heads"
            case ropeTheta = "rope_theta"
            case _ropeTraditional = "rope_traditional"
            case _tieWordEmbeddings = "tie_word_embeddings"
        }
    }

    public struct VisionConfiguration: Codable, Sendable {
        public let modelType: String
        public var numHiddenLayers: Int { _numHiddenLayers ?? 12 }
        public let hiddenSize: Int
        public var intermediateSize: Int { _intermediateSize ?? 3072 }
        public let numAttentionHeads: Int
        public let patchSize: Int
        public let imageSize: Int
        public var numChannels: Int { _numChannels ?? 3 }
        public var layerNormEps: Float { _layerNormEps ?? 1e-6 }

        private let _numHiddenLayers: Int?
        private let _intermediateSize: Int?
        private let _numChannels: Int?
        private let _layerNormEps: Float?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case _numHiddenLayers = "num_hidden_layers"
            case hiddenSize = "hidden_size"
            case _intermediateSize = "intermediate_size"
            case numAttentionHeads = "num_attention_heads"
            case patchSize = "patch_size"
            case imageSize = "image_size"
            case _numChannels = "num_channels"
            case _layerNormEps = "layer_norm_eps"
        }
    }

    public let textConfig: TextConfiguration
    public let visionConfig: VisionConfiguration
    public let modelType: String
    public let ignoreIndex: Int
    public let vocabSize: Int
    public let scaleFactor: Int
    public let imageTokenId: Int
    public let imageTokenIndex: Int

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case modelType = "model_type"
        case ignoreIndex = "ignore_index"
        case vocabSize = "vocab_size"
        case scaleFactor = "scale_factor"
        case imageTokenId = "image_token_id"
        case imageTokenIndex = "image_token_index"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.textConfig =
            try container
            .decode(TextConfiguration.self, forKey: .textConfig)
        self.visionConfig =
            try container
            .decode(VisionConfiguration.self, forKey: .visionConfig)
        self.modelType = try container.decode(String.self, forKey: .modelType)
        self.ignoreIndex = (try? container.decode(Int.self, forKey: .ignoreIndex)) ?? -100
        self.vocabSize = (try? container.decode(Int.self, forKey: .vocabSize)) ?? 128259
        self.scaleFactor = (try? container.decode(Int.self, forKey: .scaleFactor)) ?? 2
        self.imageTokenId = (try? container.decode(Int.self, forKey: .imageTokenId)) ?? 49153
        self.imageTokenIndex =
            (try? container.decode(Int.self, forKey: .imageTokenIndex)) ?? self.imageTokenId
    }
}

// MARK: - Connector

private class Idefics3MLP: Module, UnaryLayer {
    @ModuleInfo var proj: Linear
    init(_ config: Idefics3Configuration) {
        let inputSize = config.visionConfig.hiddenSize * (config.scaleFactor * config.scaleFactor)
        let outputSize = config.textConfig.hiddenSize
        self._proj.wrappedValue = Linear(inputSize, outputSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let out = proj(x)
        return out
    }
}

private class Idefics3Connector: Module {
    let scaleFactor: Int
    @ModuleInfo(key: "modality_projection") var modalityProjection: Idefics3MLP

    init(_ config: Idefics3Configuration) {
        self.scaleFactor = config.scaleFactor
        self._modalityProjection.wrappedValue = Idefics3MLP(config)
    }

    func pixelShuffle(_ x: MLXArray, scaleFactor: Int) -> MLXArray {
        let B = x.dim(0)
        let seq = x.dim(1)
        let embed_dim = x.dim(2)
        let side = Int(Double(seq).squareRoot())

        var reshaped = x.reshaped(B, side, side, embed_dim)
        reshaped =
            reshaped
            .reshaped(B, side, side / scaleFactor, embed_dim * scaleFactor)
        reshaped = reshaped.transposed(0, 2, 1, 3)
        reshaped =
            reshaped
            .reshaped(
                B,
                side / scaleFactor,
                side / scaleFactor,
                embed_dim * (scaleFactor * scaleFactor)
            )
        reshaped = reshaped.transposed(0, 2, 1, 3)
        reshaped =
            reshaped
            .reshaped(
                B,
                seq / (scaleFactor * scaleFactor),
                embed_dim * (scaleFactor * scaleFactor)
            )
        return reshaped
    }

    func callAsFunction(_ imageHiddenStates: MLXArray) -> MLXArray {
        let shuffled = pixelShuffle(imageHiddenStates, scaleFactor: scaleFactor)
        let out = modalityProjection(shuffled)
        return out
    }
}

// MARK: - Language

private enum Language {
    fileprivate class Attention: Module {
        let nHeads: Int
        let nKVHeads: Int
        let scale: Float
        @ModuleInfo(key: "q_proj") var q_proj: Linear
        @ModuleInfo(key: "k_proj") var k_proj: Linear
        @ModuleInfo(key: "v_proj") var v_proj: Linear
        @ModuleInfo(key: "o_proj") var o_proj: Linear
        @ModuleInfo(key: "rope") var ropeEmbed: RoPE

        init(_ config: Idefics3Configuration.TextConfiguration) {
            let dim = config.hiddenSize
            self.nHeads = config.numAttentionHeads
            self.nKVHeads = config.numKeyValueHeads
            let headDim = dim / nHeads
            self.scale = pow(Float(headDim), -0.5)

            self._q_proj.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
            self._k_proj.wrappedValue = Linear(
                dim,
                nKVHeads * headDim,
                bias: false
            )
            self._v_proj.wrappedValue = Linear(
                dim,
                nKVHeads * headDim,
                bias: false
            )
            self._o_proj.wrappedValue = Linear(nHeads * headDim, dim, bias: false)

            self._ropeEmbed.wrappedValue = RoPE(
                dimensions: headDim,
                traditional: config.ropeTraditional,
                base: config.ropeTheta
            )
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache? = nil
        ) -> MLXArray {
            let B = x.dim(0)
            let L = x.dim(1)
            var q = q_proj(x)
            var k = k_proj(x)
            var v = v_proj(x)

            q = q.reshaped(B, L, nHeads, -1).transposed(0, 2, 1, 3)
            k = k.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)
            v = v.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)

            let offset = cache?.ropeOffset
            q = applyRotaryPosition(ropeEmbed, to: q, offset: offset)
            k = applyRotaryPosition(ropeEmbed, to: k, offset: offset)

            let output = attentionWithCacheUpdate(
                queries: q,
                keys: k,
                values: v,
                cache: cache,
                scale: scale,
                mask: mask
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, -1)
            let final = o_proj(output)
            return final
        }
    }

    fileprivate class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "gate_proj") var gate_proj: Linear
        @ModuleInfo(key: "down_proj") var down_proj: Linear
        @ModuleInfo(key: "up_proj") var up_proj: Linear
        init(dim: Int, hiddenDim: Int) {
            self._gate_proj.wrappedValue = Linear(dim, hiddenDim, bias: false)
            self._down_proj.wrappedValue = Linear(hiddenDim, dim, bias: false)
            self._up_proj.wrappedValue = Linear(dim, hiddenDim, bias: false)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            down_proj(swiGLU(gate_proj(x), up_proj(x)))
        }
    }

    fileprivate class TransformerBlock: Module {
        @ModuleInfo(key: "self_attn") var selfAttn: Attention
        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(
            key: "post_attention_layernorm"
        ) var postAttentionLayerNorm: RMSNorm
        let mlp: MLP

        init(_ config: Idefics3Configuration.TextConfiguration) {
            self._selfAttn.wrappedValue = Attention(config)
            self._inputLayerNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize,
                eps: config.rmsNormEps
            )
            self._postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize,
                eps: config.rmsNormEps
            )
            self.mlp = MLP(
                dim: config.hiddenSize,
                hiddenDim: config.intermediateSize
            )
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
        ) -> MLXArray {
            let a = selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
            let h = x + a
            let m = mlp(postAttentionLayerNorm(h))
            let out = h + m
            return out
        }
    }

    fileprivate class LanguageModel: Module, KVCacheDimensionProvider {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        var layers: [TransformerBlock]
        let norm: RMSNorm
        let config: Idefics3Configuration.TextConfiguration
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        var kvHeads: [Int] {
            (0 ..< config.numHiddenLayers).map { _ in config.numKeyValueHeads }
        }
        var kvCacheStart: KVCacheStart { .deferred }
        var headDim: MLX.IntOrPair {
            .init(config.hiddenSize / config.numAttentionHeads)
        }

        init(_ config: Idefics3Configuration.TextConfiguration) {
            self.config = config
            self._embedTokens.wrappedValue = Embedding(
                embeddingCount: config.vocabSize,
                dimensions: config.hiddenSize
            )
            self.layers = (0 ..< config.numHiddenLayers)
                .map { _ in TransformerBlock(config) }
            self.norm = RMSNorm(
                dimensions: config.hiddenSize,
                eps: config.rmsNormEps
            )
            let lmHeadNeeded = !config.tieWordEmbeddings
            if lmHeadNeeded {
                self._lmHead.wrappedValue = Linear(
                    config.hiddenSize,
                    config.vocabSize,
                    bias: false
                )
            }
        }

        func getEmbeddings(for inputIds: MLXArray) -> MLXArray {
            let e = embedTokens(inputIds)
            return e
        }

        func callAsFunction(
            _ inputs: MLXArray?, cache: [KVCache]? = nil, inputs_embeds: MLXArray? = nil
        ) -> LMOutput {
            let h: MLXArray
            if let inputs_embeds = inputs_embeds {
                h = inputs_embeds.asType(norm.weight.dtype)
            } else if let inputs = inputs {
                h = embedTokens(inputs)
            } else {
                fatalError(
                    "At least one of inputs or inputs_embeds must be provided."
                )
            }

            let mask = createAttentionMask(h: h, cache: cache?.first)
            var x = h
            for (i, layer) in layers.enumerated() {
                let c = i < (cache?.count ?? 0) ? cache![i] : nil
                x = layer(x, mask: mask, cache: c)
            }

            x = norm(x)
            let out = lmHead != nil ? lmHead!(x) : embedTokens.asLinear(x)
            return LMOutput(logits: out)
        }

        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
            // filter out rotary_emb.inv_freq
            return
                weights
                .filter { !$0.key.contains("self_attn.rotary_emb.inv_freq") }
        }
    }
}

// MARK: - Vision

private enum Vision {
    static func checkArrayShape(_ arr: MLXArray) -> Bool {
        if arr.ndim != 4 { return false }
        let (o, h, w, _) = (arr.dim(0), arr.dim(1), arr.dim(2), arr.dim(3))
        return (o >= h && o >= w && h == w)
    }

    fileprivate class Attention: Module {
        let numHeads: Int
        let scale: Float
        @ModuleInfo(key: "q_proj") var q_proj: Linear
        @ModuleInfo(key: "k_proj") var k_proj: Linear
        @ModuleInfo(key: "v_proj") var v_proj: Linear
        @ModuleInfo(key: "out_proj") var o_proj: Linear

        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self.numHeads = config.numAttentionHeads
            let headDim = config.hiddenSize / config.numAttentionHeads
            self.scale = pow(Float(headDim), -0.5)
            self._q_proj.wrappedValue = Linear(
                config.hiddenSize,
                config.hiddenSize,
                bias: true
            )
            self._k_proj.wrappedValue = Linear(
                config.hiddenSize,
                config.hiddenSize,
                bias: true
            )
            self._v_proj.wrappedValue = Linear(
                config.hiddenSize,
                config.hiddenSize,
                bias: true
            )
            self._o_proj.wrappedValue = Linear(
                config.hiddenSize,
                config.hiddenSize,
                bias: true
            )
        }

        func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none)
            -> MLXArray
        {
            let (B, L, D) = (x.dim(0), x.dim(1), x.dim(2))
            let q = q_proj(x).reshaped(B, L, numHeads, D / numHeads).transposed(
                0,
                2,
                1,
                3
            )
            let k = k_proj(x).reshaped(B, L, numHeads, D / numHeads).transposed(
                0,
                2,
                1,
                3
            )
            let v = v_proj(x).reshaped(B, L, numHeads, D / numHeads).transposed(
                0,
                2,
                1,
                3
            )

            let output = MLXFast.scaledDotProductAttention(
                queries: q,
                keys: k,
                values: v,
                scale: scale,
                mask: mask
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, D)
            let final = o_proj(output)
            return final
        }
    }

    fileprivate class MLP: Module, UnaryLayer {
        @ModuleInfo var fc1: Linear
        @ModuleInfo var fc2: Linear
        let activation = GELU(approximation: .precise)

        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self.fc1 = Linear(
                config.hiddenSize,
                config.intermediateSize,
                bias: true
            )
            self.fc2 = Linear(
                config.intermediateSize,
                config.hiddenSize,
                bias: true
            )
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let out = fc2(activation(fc1(x)))
            return out
        }
    }

    fileprivate class EncoderLayer: Module {
        @ModuleInfo(key: "self_attn") var self_attn: Attention
        @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
        @ModuleInfo var mlp: MLP
        @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm

        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self._self_attn.wrappedValue = Attention(config)
            self._layerNorm1.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize,
                eps: config.layerNormEps
            )
            self.mlp = MLP(config)
            self._layerNorm2.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize,
                eps: config.layerNormEps
            )
        }

        func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none)
            -> MLXArray
        {
            let h = x + self_attn(layerNorm1(x), mask: mask)
            let out = h + mlp(layerNorm2(h))
            return out
        }
    }

    fileprivate class Encoder: Module {
        var layers: [EncoderLayer]
        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self.layers = (0 ..< config.numHiddenLayers)
                .map { _ in EncoderLayer(config) }
        }

        func callAsFunction(
            _ x: MLXArray, outputHiddenStates: Bool = false,
            mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
        )
            -> (
                MLXArray,
                [MLXArray]?
            )
        {
            var encoderStates: [MLXArray]? = outputHiddenStates ? [x] : nil
            var h = x
            for l in layers {
                h = l(h, mask: mask)
                if outputHiddenStates {
                    encoderStates?.append(h)
                }
            }
            return (h, encoderStates)
        }
    }

    fileprivate class VisionEmbeddings: Module, UnaryLayer {
        @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
        @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding
        let numPositions: Int

        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self._patchEmbedding.wrappedValue = Conv2d(
                inputChannels: config.numChannels,
                outputChannels: config.hiddenSize,
                kernelSize: .init(config.patchSize),
                stride: .init(config.patchSize)
            )
            let numPatches =
                (config.imageSize / config.patchSize) * (config.imageSize / config.patchSize)
            self.numPositions = numPatches
            self._positionEmbedding.wrappedValue = Embedding(
                embeddingCount: numPatches,
                dimensions: config.hiddenSize
            )
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var patchEmbeddings = patchEmbedding(x)
            patchEmbeddings = patchEmbeddings.flattened(start: 1, end: 2)
            let positionIds = MLXArray(0 ..< numPositions)[.newAxis, 0...]
            let posEmbedding = positionEmbedding(positionIds)
            let embeddings = patchEmbeddings + posEmbedding
            return embeddings
        }
    }

    fileprivate class VisionModel: Module {
        @ModuleInfo(key: "embeddings") var embeddings: VisionEmbeddings
        @ModuleInfo(key: "encoder") var encoder: Encoder
        @ModuleInfo(key: "post_layernorm") var postLayernorm: LayerNorm
        let config: Idefics3Configuration.VisionConfiguration

        init(_ config: Idefics3Configuration.VisionConfiguration) {
            self.config = config
            self._embeddings.wrappedValue = VisionEmbeddings(config)
            self._encoder.wrappedValue = Encoder(config)
            self._postLayernorm.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize,
                eps: config.layerNormEps
            )
        }

        func callAsFunction(_ x: MLXArray, outputHiddenStates: Bool = true) -> (
            MLXArray,
            MLXArray,
            [MLXArray]?
        ) {
            // Cast to the patch-embedding weight dtype (bf16) before the encoder,
            // matching mlx-vlm's `VisionModel.__call__`. `VisionEmbeddings` sums a
            // float32 conv output with the bf16 position embedding, promoting to
            // float32 — without this the encoder would run in float32, not bf16.
            let e = embeddings(x).asType(embeddings.patchEmbedding.weight.dtype)
            let (encoded, hiddenStates) = encoder(
                e,
                outputHiddenStates: outputHiddenStates
            )
            let pooler_output = postLayernorm(encoded)
            return (pooler_output, e, hiddenStates)
        }

        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
            var sanitizedWeights = [String: MLXArray]()
            for (k, v) in weights {
                if k.contains("position_ids") {
                    continue
                } else if k.contains("patch_embedding.weight") {
                    if Vision.checkArrayShape(v) {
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
    }
}

// MARK: - Model

public class Idefics3: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_model") private var visionModel: Vision.VisionModel
    @ModuleInfo(
        key: "language_model"
    ) private var languageModel: Language.LanguageModel
    @ModuleInfo(key: "connector") private var connector: Idefics3Connector
    public let config: Idefics3Configuration

    public var vocabularySize: Int { config.vocabSize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }
    public var headDim: MLX.IntOrPair { languageModel.headDim }

    public var loraLayers: [Module] {
        languageModel.layers
    }

    public init(_ config: Idefics3Configuration) {
        self.config = config
        self._visionModel.wrappedValue = Vision.VisionModel(config.visionConfig)
        self._languageModel.wrappedValue =
            Language
            .LanguageModel(config.textConfig)
        self._connector.wrappedValue = Idefics3Connector(config)
    }

    private func getInputEmbeddings(inputIds: MLXArray?, pixelValues: MLXArray?) -> MLXArray {
        if pixelValues == nil {
            guard let inputIds = inputIds else {
                fatalError("inputIds required if no pixelValues")
            }
            let inputs_embeds = languageModel.getEmbeddings(for: inputIds)
            return inputs_embeds
        }

        guard let inputIds = inputIds, let pixelValues = pixelValues else {
            fatalError("inputIds and pixelValues required")
        }

        let inputs_embeds = languageModel.getEmbeddings(for: inputIds)
        let (pooler_output, _, _) = visionModel(
            pixelValues,
            outputHiddenStates: true
        )
        // Match dtype with inputs_embeds
        let image_features = connector(
            pooler_output.asType(inputs_embeds.dtype)
        )

        let final = prepareInputsForMultimodal(
            imageFeatures: image_features,
            inputs_embeds: inputs_embeds,
            inputIds: inputIds
        )
        return final
    }

    // inputs_merger
    private func prepareInputsForMultimodal(
        imageFeatures: MLXArray, inputs_embeds: MLXArray, inputIds: MLXArray
    ) -> MLXArray {
        // Assumes bs == 1
        // inputIds shape: (1, seq_len)
        // asArray(Int.self) -> [[Int]], take [0] to get [Int]
        let ids: [[Int]] = [inputIds.asArray(Int.self)]

        let inputIdArray: [Int] = ids[0]

        let imageTokenIndex = config.imageTokenIndex
        let imagePositions = inputIdArray.enumerated().compactMap {
            $1 == imageTokenIndex ? $0 : nil
        }

        var segments = [MLXArray]()
        var start_idx = 0

        let chunkSize = imageFeatures.dim(1)  // 64
        let chunkCount = imagePositions.count / chunkSize  // Should be imageFeatures.dim(0)
        let chunks = (0 ..< chunkCount).map { startIndex in
            let start = startIndex * chunkSize
            let end = start + chunkSize
            return Array(imagePositions[start ..< end])
        }

        for (chunkIndex, chunk) in chunks.enumerated() {
            let currentImage = imageFeatures[chunkIndex]

            for (i, pos) in chunk.enumerated() {
                if pos > start_idx {
                    segments.append(inputs_embeds[0, start_idx ..< pos])
                }
                segments.append(currentImage[i ..< i + 1])
                start_idx = pos + 1
            }
        }

        if start_idx < inputs_embeds.dim(1) {
            segments.append(inputs_embeds[0, start_idx...])
        }

        let finalEmbeds = concatenated(segments, axis: 0)
        return finalEmbeds.expandedDimensions(axis: 0)
    }

    /// Checks the image shape and the image-token count against what the vision
    /// tower and `prepareInputsForMultimodal` assume, so a mismatch throws here
    /// instead of failing inside MLX or dividing by zero.
    private func validateImageInputs(inputIds: MLXArray, pixelValues: MLXArray) throws {
        let vision = config.visionConfig
        let patchSize = vision.patchSize
        let side = vision.imageSize / patchSize
        // pixelValues is (images, height, width, channels)
        guard pixelValues.ndim == 4 else {
            throw VLMError.processing(
                "Idefics3 expects pixel values of shape (images, height, width, channels), got \(pixelValues.shape)."
            )
        }
        guard pixelValues.dim(3) == vision.numChannels else {
            throw VLMError.processing(
                "Idefics3 expects \(vision.numChannels) image channels, got \(pixelValues.dim(3))."
            )
        }
        let height = pixelValues.dim(1)
        let width = pixelValues.dim(2)
        // The patch convolution has stride patch_size and no padding, so it keeps
        // floor(side / patch_size) patches per side (SmolVLM's 384 with patch 14).
        // Any other grid, even one with the right patch count, would give patches
        // the wrong positions and pixel-shuffle neighbours and silently wrong output.
        guard height / patchSize == side, width / patchSize == side else {
            throw VLMError.processing(
                "Idefics3 image of \(height)x\(width) does not give the \(side)x\(side) grid of \(patchSize)-pixel patches the vision model expects (image_size \(vision.imageSize))."
            )
        }

        let scale = config.scaleFactor
        guard scale > 0, side % scale == 0 else {
            throw VLMError.processing(
                "Idefics3 scale_factor \(scale) does not divide the \(side)x\(side) patch grid."
            )
        }
        let featuresPerImage = side * side / (scale * scale)
        let expectedTokens = pixelValues.dim(0) * featuresPerImage
        let imageTokens = inputIds.asArray(Int.self).filter { $0 == config.imageTokenIndex }.count
        guard featuresPerImage > 0, imageTokens == expectedTokens else {
            let tokens = imageTokens == 1 ? "1 image token" : "\(imageTokens) image tokens"
            let images =
                pixelValues.dim(0) == 1 ? "1 image needs" : "\(pixelValues.dim(0)) images need"
            throw VLMError.processing(
                "Idefics3 prompt has \(tokens), but \(images) \(expectedTokens)."
            )
        }
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws
        -> PrepareResult
    {
        var inputIds = input.text.tokens
        if inputIds.ndim == 1 { inputIds = inputIds.expandedDimensions(axis: 0) }
        let pixelValues = input.image?.pixels
        if let pixelValues {
            try validateImageInputs(inputIds: inputIds, pixelValues: pixelValues)
        }
        let embeddings = getInputEmbeddings(
            inputIds: inputIds,
            pixelValues: pixelValues
        )

        // Prefill the merged image+text embeddings in chunks, matching mlx-vlm
        // (and `LLMModel.prepare`'s token chunking): evaluate the KV cache
        // between chunks, leaving the last embedding for the logits.
        let totalTokens = embeddings.dim(1)
        let processed = try prefill.forEachChunk(total: totalTokens) { range in
            _ = languageModel(nil, cache: cache, inputs_embeds: embeddings[0..., range])
            eval(cache)
        }

        // The prefix is now in the KV cache; the final embedding(s) yield the
        // first-token logits.
        let result = languageModel(
            nil, cache: cache, inputs_embeds: embeddings[0..., processed...])
        prefill.progress?(totalTokens, totalTokens)
        return .logits(result)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        let out = languageModel(inputs, cache: cache).logits
        return out
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: config.textConfig.tieWordEmbeddings)

        // Rename keys to match Python logic
        var renamed = [String: MLXArray]()
        for (k, v) in weights {
            var newKey = k
            if newKey.hasPrefix("model.") {
                newKey.removeFirst("model.".count)
            } else if newKey.hasPrefix("lm_head.") {
                newKey = "language_model." + newKey
            }
            renamed[newKey] = v
        }

        var final = [String: MLXArray]()
        for (k, v) in renamed {
            if k.hasPrefix("text_model.") {
                let suffix = String(k.dropFirst("text_model.".count))
                final["language_model." + suffix] = v
            } else {
                final[k] = v
            }
        }

        // Remove rotary_emb.inv_freq
        final = final.filter {
            !$0.key.contains("self_attn.rotary_emb.inv_freq")
        }

        return final
    }
}

// MARK: - Processor Configuration
public struct Idefics3ProcessorConfiguration: Codable, Sendable {
    public struct Size: Codable, Sendable {
        public let longestEdge: Int
        enum CodingKeys: String, CodingKey {
            case longestEdge = "longest_edge"
        }
    }

    public let imageMean: [CGFloat]
    public let imageStd: [CGFloat]
    public let size: Size
    public let maxImageSize: Size?
    public let doImageSplitting: Bool?
    public let imageSequenceLength: Int?

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageMean[0], imageMean[1], imageMean[2])
    }
    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageStd[0], imageStd[1], imageStd[2])
    }

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case size
        case maxImageSize = "max_image_size"
        case doImageSplitting = "do_image_splitting"
        case imageSequenceLength = "image_seq_len"
    }

    static func resolvedConfiguration(_ data: Data, directory: URL) throws -> Data {
        let url = directory.appending(component: "processor_config.json")
        guard FileManager.default.fileExists(atPath: url.path),
            var settings = try JSONSerialization.jsonObject(with: data, options: .json5Allowed)
                as? [String: Any],
            settings["image_seq_len"] == nil,
            let processor = try JSONSerialization.jsonObject(
                with: Data(contentsOf: url), options: .json5Allowed) as? [String: Any],
            let length = processor["image_seq_len"]
        else { return data }
        settings["image_seq_len"] = length
        return try JSONSerialization.data(withJSONObject: settings)
    }
}

// MARK: - Processor

public struct Idefics3Processor: UserInputProcessor {
    private let config: Idefics3ProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(
        _ config: Idefics3ProcessorConfiguration,
        tokenizer: any Tokenizer
    ) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private func prompt(from userInput: UserInput) -> String {
        switch userInput.prompt {
        case .text(let text):
            text
        case .messages(let messages):
            messages.last?["content"] as? String ?? ""
        case .chat(let messages):
            messages.last?.content ?? ""
        }
    }

    public func prepare(input: UserInput) throws -> LMInput {
        guard !input.images.isEmpty else {
            let tokens = tokenizer.encode(text: prompt(from: input))
            return LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        }
        guard input.images.count == 1 else { throw VLMError.singleImageAllowed }

        let messages = SmolVLM2MessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        guard let imageID = tokenizer.singleTokenID(for: "<image>"),
            let index = tokens.firstIndex(of: imageID), index == tokens.lastIndex(of: imageID)
        else {
            throw VLMError.processing("Idefics3 needs exactly one image placeholder in the prompt.")
        }

        guard let length = config.imageSequenceLength, length > 0 else {
            throw VLMError.processing("Idefics3 needs a positive image_seq_len.")
        }
        guard config.imageMean.count == 3, config.imageStd.count == 3 else {
            throw VLMError.processing("Idefics3 needs three channel means and standard deviations.")
        }
        let image = MediaProcessing.apply(
            try input.images[0].asCIImage(), processing: input.processing)
        let crops = try crops(from: image.toSRGB())
        let markers = SmolVLMProcessor.getImagePromptString(
            rows: crops.rows, cols: crops.cols, seqLen: length,
            fakeToken: "<fake_token_around_image>",
            imageToken: "<image>", globalImageToken: "<global-img>")
        tokens.replaceSubrange(
            index ... index, with: tokenizer.encode(text: markers, addSpecialTokens: false))

        // Lanczos can overshoot the input range at high-contrast document edges.
        let pixels = crops.tiles.map {
            $0.applyingFilter("CIColorClamp")
                .normalized(mean: config.imageMeanTuple, std: config.imageStdTuple).asMLXArray()
        }
        return LMInput(
            text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)),
            image: .init(pixels: concatenated(pixels, axis: 0).transposed(0, 2, 3, 1)))
    }

    private func crops(from image: CIImage) throws -> (tiles: [CIImage], rows: Int, cols: Int) {
        let edge = CGFloat((config.maxImageSize ?? config.size).longestEdge)
        let size = image.extent.size
        guard edge > 0, config.size.longestEdge > 0,
            !image.extent.isInfinite, !image.extent.isEmpty
        else {
            throw VLMError.processing("Idefics3 needs a finite image and positive image sizes.")
        }

        let global = image.resampled(to: CGSize(width: edge, height: edge), method: .lanczos)
        let longest = CGFloat(min(config.size.longestEdge, 4096))
        guard config.doImageSplitting != false, longest > edge else { return ([global], 0, 0) }

        // Match Idefics3ImageProcessor: truncate the shorter side, round it up to an
        // even pixel count, then expand the canvas to whole tiles.
        let landscape = size.width >= size.height
        let ratio = min(size.width, size.height) / max(size.width, size.height)
        let shorter = max(1, ceil(floor(longest * ratio) / 2) * 2)
        let longSide = ceil(longest / edge) * edge
        let shortSide = max(edge, ceil(floor(longSide * shorter / longest) / edge) * edge)
        let grid =
            landscape
            ? CGSize(width: longSide, height: shortSide)
            : CGSize(width: shortSide, height: longSide)
        let (tiles, rows, cols) = SmolVLMProcessor.tiles(
            from: image, processingSize: grid, fixedImageSize: edge)
        return (tiles + [global], rows, cols)
    }
}

extension Idefics3: PreparedInputSplitting {

    /// Keep the crops whose placeholders fall in the suffix. Each crop is one row of the
    /// vision batch, encoded and pixel-shuffled on its own, and owns one placeholder run
    /// between its markers, so dropping cached crops leaves the rest unchanged. Positions
    /// come from the cache offset, so the suffix continues where the cache ends.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard input.image?.pixels.ndim == 4 else { return nil }
        return ImagePromptSplit.rows(
            input, droppingFirst: prefixTokenCount, imageTokenId: config.imageTokenIndex)
    }
}
