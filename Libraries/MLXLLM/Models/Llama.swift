// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama.py

class LlamaAttention: Module {

    let args: LlamaConfiguration
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: RoPELayer

    init(_ args: LlamaConfiguration) {
        self.args = args

        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads

        let headDim = args.resolvedHeadDimensions
        self.scale = pow(Float(headDim), -0.5)

        self._wq.wrappedValue = Linear(dim, heads * headDim, bias: args.attentionBias)
        self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attentionBias)
        self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attentionBias)
        self._wo.wrappedValue = Linear(heads * headDim, dim, bias: args.attentionBias)

        self.rope = initializeRope(
            dims: headDim, base: args.ropeTheta,
            traditional: args.ropeTraditional,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        // Prepare the queries, keys and values for the attention computation
        queries = queries.reshaped(B, L, args.attentionHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)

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

        return wo(output)
    }
}

class LlamaMLP: Module, UnaryLayer {

    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(_ args: LlamaConfiguration) {
        self._gate.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: args.mlpBias)
        self._down.wrappedValue = Linear(args.intermediateSize, args.hiddenSize, bias: args.mlpBias)
        self._up.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: args.mlpBias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(swiGLU(gate(x), up(x)))
    }
}

class LlamaTransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: LlamaAttention
    @ModuleInfo(key: "mlp") var mlp: LlamaMLP

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: LlamaConfiguration) {
        self._attention.wrappedValue = LlamaAttention(args)
        self._mlp.wrappedValue = LlamaMLP(args)
        self._inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        r = mlp(postAttentionLayerNorm(h))
        let out = h + r
        return out
    }
}

public class LlamaModelInner: Module {

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [LlamaTransformerBlock]
    let norm: RMSNorm
    let pipeline: PipelineStage?

    init(_ args: LlamaConfiguration, pipeline: PipelineStage? = nil) {
        precondition(args.vocabularySize > 0)
        if let pipeline {
            precondition(
                pipeline.layerCount == args.hiddenLayers,
                "The stage splits \(pipeline.layerCount) layers; the model has \(args.hiddenLayers)."
            )
        }

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        let layerCount = pipeline?.layers.count ?? args.hiddenLayers
        self.layers = (0 ..< layerCount).map { _ in
            LlamaTransformerBlock(args)
        }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self.pipeline = pipeline
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        forward(inputs, cache: cache, gather: true)
    }

    func forward(
        _ inputs: MLXArray, cache: [KVCache]?, gather: Bool, communicate: Bool = true,
        onLayer: ((MLXArray) -> Void)? = nil
    ) -> MLXArray {
        var h = embedTokens(inputs)

        let mask = createAttentionMask(h: h, cache: cache?.first)

        if communicate, let pipeline { h = pipeline.receive(like: h) }

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
            onLayer?(h)
        }

        if communicate, let pipeline { h = pipeline.send(h, gather: gather) }

        return gather ? norm(h) : h
    }
}

/// Model for Llama and Mistral model types.
public class LlamaModel: Module, LLMModel, KVCacheDimensionProvider, InputOnlyEmbeddingsProviding {
    public var inputOnlyEmbeddings: [Embedding] { lmHead == nil ? [] : [model.embedTokens] }

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart {
        .compressed(headDim: configuration.resolvedHeadDimensions)
    }

    public let model: LlamaModelInner

    let configuration: LlamaConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public convenience init(_ args: LlamaConfiguration) {
        self.init(args, pipeline: nil)
    }

    public init(_ args: LlamaConfiguration, pipeline: PipelineStage?) {
        let layerCount = pipeline?.layers.count ?? args.hiddenLayers
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< layerCount).map { _ in args.kvHeads }
        self.model = LlamaModelInner(args, pipeline: pipeline)
        self.configuration = args
        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead {
            return lmHead(out)
        } else {
            return model.embedTokens.asLinear(out)
        }
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        nextTokenLogits(input, cache: cache, state: state, onLayer: nil)
    }

    package func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?,
        onLayer: ((MLXArray) -> Void)?
    ) -> LMOutput {
        if let pipeline = model.pipeline {
            let hidden = model.forward(input.tokens, cache: cache, gather: false)
            return .init(
                logits: pipelineNextTokenLogits(
                    hidden, pipeline: pipeline, norm: model.norm, head: lmHead,
                    embedding: model.embedTokens))
        }
        return .init(
            logits: nextTokenVocabularyProjection(
                model.forward(input.tokens, cache: cache, gather: true, onLayer: onLayer),
                head: lmHead, embedding: model.embedTokens))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // Remove unused precomputed rotary frequencies
        filterLMHeadWeights(
            from: weights.filter {
                !$0.key.contains("self_attn.rotary_emb.inv_freq")
            },
            tiedWordEmbeddings: configuration.tieWordEmbeddings)
    }

    public func messageGenerator(tokenizer: any Tokenizer) -> any MessageGenerator {
        // some models allow the system role and some do not -- this is enforced
        // by the chat template (code).
        do {
            let probe = [
                [
                    "role": "system",
                    "content": "test",
                ]
            ]
            _ = try tokenizer.applyChatTemplate(messages: probe)
            return DefaultMessageGenerator()
        } catch {
            return NoSystemMessageGenerator()
        }
    }
}

extension LlamaModel: LayerObservableLanguageModel {
    package func logits(of tokens: MLXArray, from hiddenStates: MLXArray) -> MLXArray {
        vocabularyProjection(
            model.norm(hiddenStates), of: tokens, head: lmHead, embedding: model.embedTokens)
    }
}

public struct LlamaConfiguration: Codable, Sendable {

    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var attentionHeads: Int
    var headDimensions: Int?
    var rmsNormEps: Float
    var vocabularySize: Int
    var kvHeads: Int
    var maxPositionEmbeddings: Int?
    var ropeTheta: Float = 10_000
    var ropeTraditional: Bool = false
    var ropeScaling: [String: StringOrNumber]?
    var tieWordEmbeddings: Bool = true
    var attentionBias: Bool = false
    var mlpBias: Bool = false

    /// The checkpoint's `model_type`. Load-bearing because this configuration
    /// backs both the `llama` and `mistral` registry entries, and the Llama 3
    /// tool-call format must not be inferred for Mistral checkpoints (Mistral-Nemo
    /// shares Llama 3's large vocabulary).
    var modelType: String?

    public init(
        hiddenSize: Int, hiddenLayers: Int, intermediateSize: Int, attentionHeads: Int,
        headDimensions: Int? = nil, rmsNormEps: Float, vocabularySize: Int, kvHeads: Int,
        maxPositionEmbeddings: Int? = nil, ropeTheta: Float = 10_000, ropeTraditional: Bool = false,
        ropeScaling: [String: StringOrNumber]? = nil, tieWordEmbeddings: Bool = true,
        attentionBias: Bool = false, mlpBias: Bool = false, modelType: String? = nil
    ) {
        self.hiddenSize = hiddenSize
        self.hiddenLayers = hiddenLayers
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.headDimensions = headDimensions
        self.rmsNormEps = rmsNormEps
        self.vocabularySize = vocabularySize
        self.kvHeads = kvHeads
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.ropeTheta = ropeTheta
        self.ropeTraditional = ropeTraditional
        self.ropeScaling = ropeScaling
        self.tieWordEmbeddings = tieWordEmbeddings
        self.attentionBias = attentionBias
        self.mlpBias = mlpBias
        self.modelType = modelType
    }

    var resolvedHeadDimensions: Int {
        headDimensions ?? (hiddenSize / attentionHeads)
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case headDimensions = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeTheta = "rope_theta"
        case ropeTraditional = "rope_traditional"
        case ropeScaling = "rope_scaling"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case modelType = "model_type"
    }

    public init(from decoder: Swift.Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        headDimensions = try container.decodeIfPresent(Int.self, forKey: .headDimensions)
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        maxPositionEmbeddings = try container.decodeIfPresent(
            Int.self, forKey: .maxPositionEmbeddings)
        if let ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) {
            self.ropeTheta = ropeTheta
        }
        if let ropeTraditional = try container.decodeIfPresent(Bool.self, forKey: .ropeTraditional)
        {
            self.ropeTraditional = ropeTraditional
        }
        ropeScaling = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeScaling)
        if let tieWordEmbeddings = try container.decodeIfPresent(
            Bool.self, forKey: .tieWordEmbeddings)
        {
            self.tieWordEmbeddings = tieWordEmbeddings
        }
        if let attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) {
            self.attentionBias = attentionBias
        }
        if let mlpBias = try container.decodeIfPresent(Bool.self, forKey: .mlpBias) {
            self.mlpBias = mlpBias
        }
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType)

        if let ropeScaling {
            if ropeScaling["factor"] == nil {
                throw ModelFactoryError.invalidConfiguration("rope_scaling must contain 'factor'")
            }
            if let ropeType = ropeScaling["type"] ?? ropeScaling["rope_type"] {
                if case .string = ropeType {
                    let options = [
                        StringOrNumber.string("linear"), StringOrNumber.string("dynamic"),
                        StringOrNumber.string("llama3"),
                    ]
                    if !options.contains(ropeType) {
                        throw ModelFactoryError.invalidConfiguration(
                            "rope_scaling 'type' currently only supports 'linear', 'dynamic', or 'llama3'"
                        )
                    }
                }
            } else {
                throw ModelFactoryError.invalidConfiguration(
                    "rope_scaling must contain either 'type' or 'rope_type'")
            }
        }
    }
}

// MARK: - Pipeline

extension LlamaModel: PipelineParallelModel {
    public var pipelineStage: PipelineStage? { model.pipeline }

    public func prefillStep(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput.State? {
        _ = model.forward(input.tokens, cache: cache, gather: false)
        return nil
    }

    public func probeCache(_ input: LMInput.Text, cache: [KVCache]?) {
        _ = model.forward(input.tokens, cache: cache, gather: false, communicate: false)
    }

    public var excludedCheckpointNamespaces: [String] {
        model.pipeline?.excludedNamespaces(layerNamespace: "model.layers") ?? []
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return try model.pipeline?.localLayers(checkpoint, layerNamespace: "model.layers")
            ?? checkpoint
    }
}

// MARK: - LoRA

extension LlamaModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension LlamaModel {
    /// Llama 3 uses an inline `<|python_tag|>` JSON format; Llama 1/2 have no
    /// tool-call convention. The distinction is not in `model_type` alone, so it
    /// comes from two secondary signals in the checkpoint's own configuration.
    ///
    /// Gated on `model_type == "llama"` because this class also backs the
    /// `mistral` registry entry, and Mistral-Nemo's vocabulary (131072) would
    /// otherwise trip the Llama 3 vocabulary signal.
    public var toolCallFormat: ToolCallFormat? {
        guard configuration.modelType?.lowercased() == "llama" else { return nil }

        // Signal 1: Llama 3 uses 128256 tokens, Llama 2 uses 32000.
        if configuration.vocabularySize >= 128_000 {
            return .llama3
        }

        // Signal 2: rope_scaling declaring the llama3 rope type.
        if case .string("llama3") = configuration.ropeScaling?["rope_type"] {
            return .llama3
        }

        return nil
    }
}
