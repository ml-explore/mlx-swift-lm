// Copyright © 2024 Apple Inc.

import MLX
import MLXLMCommon
import MLXNN

// MARK: - Bert Embedding

/// The embedding layer for BERT models, combining token, position, and segment information.
///
/// This module transforms input IDs into a unified hidden representation by summing three
/// distinct embedding vectors:
/// 1. **Word Embeddings**: Represent the semantic meaning of the tokens.
/// 2. **Position Embeddings**: Encode the absolute position of tokens in a sequence.
/// 3. **Token Type Embeddings**: (Optional) Distinguish between different sentence segments (e.g., Sentence A vs Sentence B).
///
/// After summation, a `LayerNorm` is applied to stabilize the hidden state distributions.
private class BertEmbedding: Module {

    /// The number of distinct token types the model can distinguish.
    let typeVocabularySize: Int
    let padTokenID: Int
    let usesPaddingAwarePositionIDs: Bool

    /// The embedding lookup table for the vocabulary.
    @ModuleInfo(key: "word_embeddings") var wordEmbeddings: Embedding

    /// Final normalization layer applied after combining all embeddings.
    @ModuleInfo(key: "norm") var norm: LayerNorm

    /// Optional embeddings for sentence segments. Typically used in BERT's Next Sentence Prediction (NSP) tasks.
    @ModuleInfo(key: "token_type_embeddings") var tokenTypeEmbeddings: Embedding?

    /// The embedding lookup table for positional information.
    @ModuleInfo(key: "position_embeddings") var positionEmbeddings: Embedding

    /// Initializes the embedding layers using a provided BERT configuration.
    /// - Parameter config: The `BertConfiguration` containing dimensions, vocabulary sizes, and epsilon values.
    init(_ config: BertConfiguration) {
        typeVocabularySize = config.typeVocabularySize
        padTokenID = config.padTokenID
        usesPaddingAwarePositionIDs = config.usesPaddingAwarePositionIDs

        // Initialize word embeddings based on vocab size and embedding dimension
        _wordEmbeddings.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.embedDim)

        // Initialize LayerNorm with specified epsilon for numerical stability
        _norm.wrappedValue = LayerNorm(
            dimensions: config.embedDim, eps: config.layerNormEps)

        // Only initialize token type embeddings if the config specifies a type vocabulary
        if config.typeVocabularySize > 0 {
            _tokenTypeEmbeddings.wrappedValue = Embedding(
                embeddingCount: config.typeVocabularySize,
                dimensions: config.embedDim)
        }

        // Initialize position embeddings up to the maximum sequence length supported
        _positionEmbeddings.wrappedValue = Embedding(
            embeddingCount: config.maxPositionEmbeddings,
            dimensions: config.embedDim)
    }

    /// Computes the combined embedding for the input tokens.
    ///
    /// - Parameters:
    ///   - inputIds: An `MLXArray` of token indices with shape `[Batch, SequenceLength]`.
    ///   - positionIds: Optional `MLXArray` of position indices. If `nil`, indices are generated as `0...SequenceLength-1`.
    ///   - tokenTypeIds: Optional `MLXArray` indicating the segment (0 or 1) for each token.
    /// - Returns: A normalized `MLXArray` of hidden states with shape `[Batch, SequenceLength, EmbeddingDimension]`.
    func callAsFunction(
        _ inputIds: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil
    ) -> MLXArray {
        let posIds = positionIds ?? defaultPositionIDs(for: inputIds)

        // Combine word and position embeddings
        var words = wordEmbeddings(inputIds) + positionEmbeddings(posIds)

        if let tokenTypeIds, let tokenTypeEmbeddings {
            words += tokenTypeEmbeddings(tokenTypeIds)
        }

        // Final normalization pass
        return norm(words)
    }

    private func defaultPositionIDs(for inputIDs: MLXArray) -> MLXArray {
        bertPositionIDs(
            inputIDs: inputIDs,
            padTokenID: padTokenID,
            paddingAware: usesPaddingAwarePositionIDs)
    }
}

package func bertPositionIDs(
    inputIDs: MLXArray,
    padTokenID: Int,
    paddingAware: Bool
) -> MLXArray {
    guard paddingAware else {
        return broadcast(MLXArray.arange(inputIDs.dim(1)), to: inputIDs.shape)
    }
    let nonPadding = (inputIDs .!= padTokenID).asType(.int32)
    return MLX.cumsum(nonPadding, axis: 1) * nonPadding + padTokenID
}

/// A single Transformer Encoder layer implementing BERT-style architecture.
///
/// This block consists of two main sub-layers:
/// 1. **Multi-Head Self-Attention**: Allows tokens to attend to other tokens in the sequence.
/// 2. **Feed-Forward Network (MLP)**: A two-stage linear transformation with a non-linear activation.
///
/// Each sub-layer utilizes **Residual Connections** (skip connections) followed by **Layer Normalization**
/// to facilitate deep network training and stable gradients.
private class TransformerBlock: Module {

    /// The self-attention mechanism that computes contextual relationships between tokens.
    let attention: MultiHeadAttention

    /// Normalization applied after the attention sub-layer's residual sum.
    @ModuleInfo(key: "ln1") var preLayerNorm: LayerNorm

    /// Normalization applied after the feed-forward sub-layer's residual sum.
    @ModuleInfo(key: "ln2") var postLayerNorm: LayerNorm

    /// The first linear projection in the MLP (expansion layer).
    @ModuleInfo(key: "linear1") var up: Linear

    /// The second linear projection in the MLP (contraction layer).
    @ModuleInfo(key: "linear2") var down: Linear

    /// Initializes the block components based on the model configuration.
    /// - Parameter config: The `BertConfiguration` defining dimensions and layer parameters.
    init(_ config: BertConfiguration) {
        // Multi-head attention using the model's hidden dimension and head count.
        attention = MultiHeadAttention(
            dimensions: config.embedDim, numHeads: config.numHeads, bias: true)

        // Layer norms initialized with configuration-specific epsilon values.
        _preLayerNorm.wrappedValue = LayerNorm(
            dimensions: config.embedDim, eps: config.layerNormEps)
        _postLayerNorm.wrappedValue = LayerNorm(
            dimensions: config.embedDim, eps: config.layerNormEps)

        // MLP structure: expands the dimension to 'interDim' and then projects back.
        _up.wrappedValue = Linear(config.embedDim, config.interDim)
        _down.wrappedValue = Linear(config.interDim, config.embedDim)
    }

    /// Processes input hidden states through the transformer layer.
    ///
    /// - Parameters:
    ///   - inputs: Input tensor from the previous layer [Batch, Sequence, HiddenDim].
    ///   - mask: Optional attention mask to prevent attending to padding or future tokens.
    /// - Returns: Context-aware hidden states [Batch, Sequence, HiddenDim].
    func callAsFunction(_ inputs: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        // --- 1. Attention Sub-layer ---
        // Self-attention: query, key, and value are all derived from the same inputs.
        let attentionOut = attention(inputs, keys: inputs, values: inputs, mask: mask)

        // Residual Connection + Layer Norm
        let preNorm = preLayerNorm(inputs + attentionOut)

        // --- 2. Feed-Forward (MLP) Sub-layer ---
        // 'up' expands, 'gelu' adds non-linearity, 'down' returns to original dimension.
        let mlpOut = down(gelu(up(preNorm)))

        // Second Residual Connection + Layer Norm
        return postLayerNorm(mlpOut + preNorm)
    }
}

/// The core Transformer backbone consisting of stacked transformer blocks.
///
/// The `Encoder` is responsible for deep contextual processing. It takes the initial
/// embeddings and passes them through a sequence of identical `TransformerBlock` layers.
/// Each layer further refines the understanding of token relationships.
private class Encoder: Module {

    /// The sequence of transformer layers that process the input.
    let layers: [TransformerBlock]

    /// Initializes the encoder stack.
    /// - Parameter config: The `BertConfiguration` specifying the number of layers
    ///   and hidden dimensions.
    init(_ config: BertConfiguration) {
        // Ensure valid configuration before initialization.
        precondition(config.vocabularySize > 0)

        // Dynamically create the layer stack based on config.numLayers (typically 12 or 24).
        layers = (0 ..< config.numLayers).map { _ in TransformerBlock(config) }
    }

    /// Sequentially processes hidden states through all stacked layers.
    ///
    /// - Parameters:
    ///   - inputs: The output from the embedding layer [Batch, Sequence, HiddenDim].
    ///   - attentionMask: Optional mask to prevent the model from attending to padding tokens.
    /// - Returns: The final contextualized hidden states from the last transformer block.
    func callAsFunction(_ inputs: MLXArray, attentionMask: MLXArray? = nil) -> MLXArray {
        var outputs = inputs

        // Pass the output of each layer as the input to the next.
        for layer in layers {
            outputs = layer(outputs, mask: attentionMask)
        }

        return outputs
    }
}

// MARK: - Language Model Head

/// The Task Head used for Masked Language Modeling (MLM).
///
/// The `LMHead` (Language Model Head) transforms the abstract hidden states back
/// into the vocabulary space. It is typically used during pre-training to predict
/// masked tokens or during fine-tuning for specific generative tasks.
private class LMHead: Module {

    /// A intermediate projection layer to refine features before decoding.
    @ModuleInfo(key: "dense") var dense: Linear

    /// Normalization layer to stabilize the projected hidden states.
    @ModuleInfo(key: "ln") var layerNorm: LayerNorm

    /// The final projection layer that maps hidden states to the vocabulary size.
    @ModuleInfo(key: "decoder") var decoder: Linear

    /// Initializes the LM Head components.
    /// - Parameter config: The `BertConfiguration` containing embedding dimensions
    ///   and vocabulary size.
    init(_ config: BertConfiguration) {
        // Project from embedding dimension to same dimension (standard BERT behavior).
        _dense.wrappedValue = Linear(
            config.embedDim, config.embedDim, bias: true)

        _layerNorm.wrappedValue = LayerNorm(
            dimensions: config.embedDim, eps: config.layerNormEps)

        // Map from hidden space to the total number of possible tokens.
        _decoder.wrappedValue = Linear(
            config.embedDim, config.vocabularySize, bias: true)
    }

    /// Maps hidden states to vocabulary logits.
    ///
    /// The process follows: Linear -> SiLU Activation -> LayerNorm -> Vocabulary Projection.
    /// - Parameter inputs: Hidden states from the Encoder [Batch, Sequence, HiddenDim].
    /// - Returns: Logits for each token in the vocabulary [Batch, Sequence, VocabSize].
    func callAsFunction(_ inputs: MLXArray) -> MLXArray {
        // Note: silu (Sigmoid Linear Unit) is used here as the activation function.
        return decoder(layerNorm(silu(dense(inputs))))
    }
}

/// Sequence-classification head used by BERT/RoBERTa reranker checkpoints.
private class SequenceClassificationHead: Module {
    @ModuleInfo(key: "dense") var dense: Linear
    @ModuleInfo(key: "out_proj") var outProjection: Linear

    init(_ config: BertConfiguration) {
        _dense.wrappedValue = Linear(config.embedDim, config.embedDim, bias: true)
        _outProjection.wrappedValue = Linear(config.embedDim, config.numLabels, bias: true)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        outProjection(tanh(dense(hiddenStates[0..., 0])))
    }
}

// MARK: - BERT Model

/// The complete BERT model implementation.
///
/// `BertModel` coordinates the flow of data from raw input tokens to high-level
/// contextual representations. It can be configured in two modes:
/// 1. **Feature Extraction (Default)**: Produces sequence-level hidden states and
///    a pooled sentence embedding (useful for similarity or classification).
/// 2. **Language Modeling**: Attaches an `LMHead` to predict masked tokens.
public class BertModel: Module, EmbeddingModel {

    /// Optional head for Masked Language Modeling tasks.
    @ModuleInfo(key: "lm_head") fileprivate var lmHead: LMHead?

    /// The initial embedding layer (Word + Position + Type).
    @ModuleInfo(key: "embeddings") fileprivate var embedder: BertEmbedding

    /// A linear layer used to "pool" the [CLS] token into a single sentence vector.
    @ModuleInfo var pooler: Linear?

    /// The stack of Transformer layers.
    fileprivate let encoder: Encoder

    /// The total count of tokens in the model's vocabulary.
    public var vocabularySize: Int

    public var maxPositionEmbeddings: Int? {
        _maxPositionEmbeddings > 0 ? _maxPositionEmbeddings : nil
    }
    private let _maxPositionEmbeddings: Int

    /// Initializes a BERT model.
    /// - Parameters:
    ///   - config: The architecture settings (layers, heads, dimensions).
    ///   - lmHead: If `true`, includes the decoder head for token prediction.
    ///     If `false`, includes a pooler for sentence embeddings.
    ///   - pooler: If `false`, leaves out the pooler, for checkpoints without one.
    public init(_ config: BertConfiguration, lmHead: Bool = false, pooler: Bool = true) {
        precondition(config.vocabularySize > 0)
        vocabularySize = config.vocabularySize
        _maxPositionEmbeddings = config.maximumInputTokens ?? 0
        encoder = Encoder(config)
        _embedder.wrappedValue = BertEmbedding(config)

        if lmHead {
            _lmHead.wrappedValue = LMHead(config)
            _pooler.wrappedValue = nil
        } else {
            // Pooler projects the [CLS] token to a hidden state of the same size
            _pooler.wrappedValue = pooler ? Linear(config.embedDim, config.embedDim) : nil
            _lmHead.wrappedValue = nil
        }
    }

    /// Primary inference entry point.
    ///
    /// - Parameters:
    ///   - inputs: Token IDs [Batch, SeqLen].
    ///   - positionIds: Optional indices for positions.
    ///   - tokenTypeIds: Optional segment IDs (0 or 1).
    ///   - attentionMask: Binary mask (1 for active, 0 for padding).
    /// - Returns: An `EmbeddingModelOutput` containing hidden states and/or pooled vectors.
    public func callAsFunction(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> EmbeddingModelOutput {
        let outputs = encodedBertHiddenStates(
            inputs,
            maxPositionEmbeddings: _maxPositionEmbeddings,
            embedder: embedder,
            encoder: encoder,
            positionIds: positionIds,
            tokenTypeIds: tokenTypeIds,
            attentionMask: attentionMask)
        if let lmHead {
            return EmbeddingModelOutput(
                hiddenStates: lmHead(outputs.hiddenStates), pooledOutput: nil,
                readTokens: outputs.readTokens)
        } else {
            return EmbeddingModelOutput(
                hiddenStates: outputs.hiddenStates,
                pooledOutput: pooler.map { tanh($0(outputs.hiddenStates[0..., 0])) },
                readTokens: outputs.readTokens)
        }
    }

    /// Maps external weight names (e.g., from Hugging Face) to this class's internal structure.
    ///
    /// This is essential for loading pre-trained weights, as it renames keys
    /// like `attention.output.dense` to `attention.out_proj`.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitizeBertWeights(weights)
    }
}

/// BERT/RoBERTa-style sequence-classification model used by encoder reranker checkpoints.
public class BertRerankerModel: Module, RerankerModel {

    @ModuleInfo(key: "embeddings") fileprivate var embedder: BertEmbedding
    fileprivate let encoder: Encoder

    /// Sequence-classification head that produces reranker logits.
    @ModuleInfo(key: "classifier") fileprivate var classifier: SequenceClassificationHead

    /// The total count of tokens in the model's vocabulary.
    public var vocabularySize: Int

    public var maxPositionEmbeddings: Int? {
        _maxPositionEmbeddings > 0 ? _maxPositionEmbeddings : nil
    }
    private let _maxPositionEmbeddings: Int
    package let rerankerConfiguration: EncoderRerankerModelConfiguration

    public init(_ config: BertConfiguration) {
        precondition(config.vocabularySize > 0)
        vocabularySize = config.vocabularySize
        rerankerConfiguration = config.encoderRerankerConfiguration
        _maxPositionEmbeddings = config.maximumInputTokens ?? 0
        _embedder.wrappedValue = BertEmbedding(config)
        encoder = Encoder(config)
        _classifier.wrappedValue = SequenceClassificationHead(config)
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> EmbeddingModelOutput {
        let outputs = encodedBertHiddenStates(
            inputs,
            maxPositionEmbeddings: _maxPositionEmbeddings,
            embedder: embedder,
            encoder: encoder,
            positionIds: positionIds,
            tokenTypeIds: tokenTypeIds,
            attentionMask: attentionMask)
        return EmbeddingModelOutput(
            hiddenStates: outputs.hiddenStates, pooledOutput: nil, readTokens: outputs.readTokens)
    }

    public func score(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> MLXArray {
        let outputs = encodedBertHiddenStates(
            inputs,
            maxPositionEmbeddings: _maxPositionEmbeddings,
            embedder: embedder,
            encoder: encoder,
            positionIds: positionIds,
            tokenTypeIds: tokenTypeIds,
            attentionMask: attentionMask)
        return classifier(outputs.hiddenStates)
    }

    /// Maps external weight names (e.g., from Hugging Face) to this class's internal structure.
    ///
    /// This is essential for loading pre-trained weights, as it renames keys
    /// like `attention.output.dense` to `attention.out_proj`.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitizeBertWeights(weights)
    }
}

/// BERT sequence-classification model used by reranker checkpoints with pooled-output heads.
public class BertSequenceClassificationRerankerModel: Module, RerankerModel {

    @ModuleInfo(key: "embeddings") fileprivate var embedder: BertEmbedding
    fileprivate let encoder: Encoder

    /// A linear layer used to pool the [CLS] token before classification.
    @ModuleInfo fileprivate var pooler: Linear

    /// BERT classifier head that produces reranker logits from pooled output.
    @ModuleInfo fileprivate var classifier: Linear

    /// The total count of tokens in the model's vocabulary.
    public var vocabularySize: Int

    public var maxPositionEmbeddings: Int? {
        _maxPositionEmbeddings > 0 ? _maxPositionEmbeddings : nil
    }
    private let _maxPositionEmbeddings: Int
    package let rerankerConfiguration: EncoderRerankerModelConfiguration

    public init(_ config: BertConfiguration) {
        precondition(config.vocabularySize > 0)
        vocabularySize = config.vocabularySize
        rerankerConfiguration = config.encoderRerankerConfiguration
        _maxPositionEmbeddings = config.maximumInputTokens ?? 0
        _embedder.wrappedValue = BertEmbedding(config)
        encoder = Encoder(config)
        _pooler.wrappedValue = Linear(config.embedDim, config.embedDim)
        _classifier.wrappedValue = Linear(config.embedDim, config.numLabels, bias: true)
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> EmbeddingModelOutput {
        let outputs = encodedBertHiddenStates(
            inputs,
            maxPositionEmbeddings: _maxPositionEmbeddings,
            embedder: embedder,
            encoder: encoder,
            positionIds: positionIds,
            tokenTypeIds: tokenTypeIds,
            attentionMask: attentionMask)
        return EmbeddingModelOutput(
            hiddenStates: outputs.hiddenStates, pooledOutput: pooledOutput(outputs.hiddenStates),
            readTokens: outputs.readTokens)
    }

    public func score(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> MLXArray {
        let outputs = encodedBertHiddenStates(
            inputs,
            maxPositionEmbeddings: _maxPositionEmbeddings,
            embedder: embedder,
            encoder: encoder,
            positionIds: positionIds,
            tokenTypeIds: tokenTypeIds,
            attentionMask: attentionMask)
        return classifier(pooledOutput(outputs.hiddenStates))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitizeBertWeights(weights)
    }

    private func pooledOutput(_ hiddenStates: MLXArray) -> MLXArray {
        tanh(pooler(hiddenStates[0..., 0]))
    }
}

/// Fits a padding-aware input to the position table.
///
/// Padding takes no position, so each row keeps its first `limit` tokens wherever its padding
/// is, and a row's dropped tokens become padding. Columns are cut from the end only, never below
/// `limit`, so an input that a model without padding-aware positions would cut to `limit`
/// columns costs no more here.
private func fittedPaddingAwareInputs(
    _ inputs: MLXArray,
    attentionMask: MLXArray?,
    tokenTypeIds: MLXArray?,
    limit: Int,
    padTokenID: Int
) -> (
    inputs: MLXArray, attentionMask: MLXArray?, tokenTypeIds: MLXArray?, readTokens: MLXArray?
) {
    let isToken = inputs .!= padTokenID
    let kept = isToken .&& (MLX.cumsum(isToken.asType(.int32), axis: 1) .<= limit)
    let columns = MLXArray(Int32(1) ... Int32(inputs.dim(1)))
    // A batch without rows has no maximum to take.
    let usedWidth =
        inputs.dim(0) > 0 ? (kept.asType(.int32) * columns).max().item(Int.self) : 0
    var inputs = inputs
    var attentionMask = attentionMask
    var readTokens: MLXArray?
    let width = max(limit, usedWidth)
    let dropped = isToken .&& .!kept
    if dropped.any().item(Bool.self) {
        print("Warning: Input exceeds maxPositionEmbeddings (\(limit)) tokens, truncating.")
        inputs = which(kept, inputs, MLXArray(padTokenID).asType(inputs.dtype))
        // The dropped tokens are padding now, so attention and pooling must skip them. Without
        // a mask the other positions, padding included, are read as before.
        let read = .!dropped
        attentionMask =
            attentionMask.map { which(read, $0, MLXArray.zeros(like: $0)) }
            ?? read.asType(.int32)
        readTokens = read[0..., ..<width]
    }
    return (
        inputs[0..., ..<width], attentionMask?[0..., ..<width], tokenTypeIds?[0..., ..<width],
        readTokens
    )
}

private func encodedBertHiddenStates(
    _ inputs: MLXArray,
    maxPositionEmbeddings: Int,
    embedder: BertEmbedding,
    encoder: Encoder,
    positionIds: MLXArray? = nil,
    tokenTypeIds: MLXArray? = nil,
    attentionMask: MLXArray? = nil
) -> (hiddenStates: MLXArray, readTokens: MLXArray?) {
    var inp = inputs
    if inp.ndim == 1 {
        inp = inp.reshaped(1, -1)
    }
    var mask = attentionMask
    var typeIds = tokenTypeIds
    var posIds = positionIds
    var readTokens: MLXArray?
    if maxPositionEmbeddings > 0, inp.dim(1) > maxPositionEmbeddings, positionIds == nil,
        embedder.usesPaddingAwarePositionIDs
    {
        (inp, mask, typeIds, readTokens) = fittedPaddingAwareInputs(
            inp, attentionMask: mask, tokenTypeIds: typeIds, limit: maxPositionEmbeddings,
            padTokenID: embedder.padTokenID)
    } else if maxPositionEmbeddings > 0, inp.dim(1) > maxPositionEmbeddings {
        print(
            "Warning: Input length \(inp.dim(1)) exceeds maxPositionEmbeddings"
                + " (\(maxPositionEmbeddings)), truncating."
        )
        inp = inp[0..., ..<maxPositionEmbeddings]
        mask = mask?[0..., ..<maxPositionEmbeddings]
        typeIds = typeIds?[0..., ..<maxPositionEmbeddings]
        posIds = posIds?[0..., ..<maxPositionEmbeddings]
    }
    let embeddings = embedder(inp, positionIds: posIds, tokenTypeIds: typeIds)
    if mask != nil {
        // Cast mask to the same dtype as the embeddings output so it is
        // compatible with scaled_dot_product_attention's type promotion
        // rules. Using the embedding weight dtype can produce a mismatch
        // when Linear layers are quantized to float16 but Embedding
        // weights remain float32.
        mask = mask!.asType(embeddings.dtype).expandedDimensions(axes: [
            1, 2,
        ]).log()
    }
    return (encoder(embeddings, attentionMask: mask), readTokens)
}

private func sanitizeBertWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    weights.reduce(into: [:]) { result, item in
        let key = item.key
            .replacingOccurrences(of: ".layer.", with: ".layers.")
            .replacingOccurrences(of: ".self.key.", with: ".key_proj.")
            .replacingOccurrences(of: ".self.query.", with: ".query_proj.")
            .replacingOccurrences(of: ".self.value.", with: ".value_proj.")
            .replacingOccurrences(of: ".attention.output.dense.", with: ".attention.out_proj.")
            .replacingOccurrences(of: ".attention.output.LayerNorm.", with: ".ln1.")
            .replacingOccurrences(of: ".output.LayerNorm.", with: ".ln2.")
            .replacingOccurrences(of: ".intermediate.dense.", with: ".linear1.")
            .replacingOccurrences(of: ".output.dense.", with: ".linear2.")
            .replacingOccurrences(of: ".LayerNorm.", with: ".norm.")
            .replacingOccurrences(of: "pooler.dense.", with: "pooler.")
            .replacingOccurrences(
                of: "cls.predictions.transform.dense.", with: "lm_head.dense."
            )
            .replacingOccurrences(
                of: "cls.predictions.transform.LayerNorm.", with: "lm_head.ln."
            )
            .replacingOccurrences(of: "cls.predictions.decoder", with: "lm_head.decoder")
            .replacingOccurrences(
                of: "cls.predictions.transform.norm.weight", with: "lm_head.ln.weight"
            )
            .replacingOccurrences(
                of: "cls.predictions.transform.norm.bias", with: "lm_head.ln.bias"
            )
            .replacingOccurrences(of: "cls.predictions.bias", with: "lm_head.decoder.bias")
            .replacingOccurrences(of: "bert.", with: "")
            .replacingOccurrences(of: "roberta.", with: "")

        result[key] = item.value
    }.filter { key, _ in
        key != "embeddings.position_ids"
    }
}

// MARK: - DistilBERT

/// A streamlined version of the BERT model.
///
/// DistilBERT is a small, fast, cheap and light Transformer model trained by distilling
/// BERT base. It has less parameters than bert-base-uncased and runs faster
/// while preserving the majority of BERT's performance.
public class DistilBertModel: BertModel {

    /// Remaps DistilBERT-specific weight keys to the internal MLX architecture.
    ///
    /// DistilBERT weights use different naming patterns than standard BERT (e.g., using `ffn`
    /// instead of `intermediate`). This method ensures that weights from models like
    /// `distilbert-base-uncased` map correctly to the Swift property names.
    ///
    /// - Parameter weights: A dictionary of keys and tensors from the model file.
    /// - Returns: A sanitized dictionary compatible with the `Module` property keys.
    public override func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.reduce(into: [:]) { result, item in
            let key = item.key
                .replacingOccurrences(of: ".layer.", with: ".layers.")
                // Architecture-specific remapping
                .replacingOccurrences(of: "transformer.", with: "encoder.")
                .replacingOccurrences(of: "embeddings.LayerNorm", with: "embeddings.norm")
                // Attention mapping
                .replacingOccurrences(of: ".attention.q_lin.", with: ".attention.query_proj.")
                .replacingOccurrences(of: ".attention.k_lin.", with: ".attention.key_proj.")
                .replacingOccurrences(of: ".attention.v_lin.", with: ".attention.value_proj.")
                .replacingOccurrences(of: ".attention.out_lin.", with: ".attention.out_proj.")
                // Layer Norm and Feed-Forward mapping
                .replacingOccurrences(of: ".sa_layer_norm.", with: ".ln1.")
                .replacingOccurrences(of: ".ffn.lin1.", with: ".linear1.")
                .replacingOccurrences(of: ".ffn.lin2.", with: ".linear2.")
                .replacingOccurrences(of: ".output_layer_norm.", with: ".ln2.")
                // Language Modeling Head mapping
                .replacingOccurrences(of: "vocab_transform", with: "lm_head.dense")
                .replacingOccurrences(of: "vocab_layer_norm", with: "lm_head.ln")
                .replacingOccurrences(of: "vocab_projector", with: "lm_head.decoder")
                // Clean up model prefix
                .replacingOccurrences(of: "distilbert.", with: "")

            result[key] = item.value
        }.filter { key, _ in
            // We ignore position_ids because they are generated dynamically in MLX, and the
            // language modeling head when the model is built without one.
            key != "embeddings.position_ids" && (lmHead != nil || !key.hasPrefix("lm_head."))
        }
    }
}

/// Configuration parameters for BERT and DistilBERT models.
///
/// This struct supports `Decodable` to allow direct initialization from a JSON
/// configuration file. It handles the discrepancy between BERT and DistilBERT
/// JSON keys (e.g., BERT's `hidden_size` vs DistilBERT's `dim`).
public struct BertConfiguration: Decodable, Sendable {
    /// Epsilon value for Layer Normalization to prevent division by zero.
    var layerNormEps: Float = 1e-12

    /// Maximum sequence length the model was trained on.
    var maxTrainedPositions: Int = 2048

    /// The size of the hidden embeddings (e.g., 768 for Base models).
    var embedDim: Int = 768

    /// Number of attention heads in the Multi-Head Attention layer.
    var numHeads: Int = 12

    /// Dimensionality of the intermediate (feed-forward) layer.
    var interDim: Int = 3072

    /// Total number of Transformer blocks in the encoder.
    var numLayers: Int = 12

    /// The number of segment types (usually 2 for BERT, 0 for DistilBERT).
    var typeVocabularySize: Int = 2

    /// Number of tokens in the vocabulary.
    var vocabularySize: Int = 30528

    /// The maximum sequence length supported by position embeddings.
    var maxPositionEmbeddings: Int = 0

    /// The identifier for the model (e.g., "bert" or "distilbert").
    var modelType: String

    /// Declared Hugging Face architecture names.
    var architectures: [String] = []

    /// Number of labels for sequence-classification heads.
    var numLabels: Int = 1

    /// Class labels declared by Hugging Face configuration metadata.
    var idToLabel: [Int: String] = [:]

    /// Token ID used for padding.
    var padTokenID: Int = 0

    var usesPaddingAwarePositionIDs: Bool {
        modelType == "roberta" || modelType == "xlm-roberta"
    }

    /// The longest input the position table covers, or `nil` without a table size.
    ///
    /// Padding-aware position IDs start after `padTokenID`, so RoBERTa-style models
    /// use `padTokenID + 1` fewer positions than the table holds.
    var maximumInputTokens: Int? {
        guard maxPositionEmbeddings > 0 else { return nil }
        return usesPaddingAwarePositionIDs
            ? maxPositionEmbeddings - padTokenID - 1 : maxPositionEmbeddings
    }

    var encoderRerankerConfiguration: EncoderRerankerModelConfiguration {
        let inputKind: EncoderRerankerModelConfiguration.InputKind =
            usesPaddingAwarePositionIDs ? .xlmRoberta : .bert
        if numLabels == 1 {
            return .init(
                inputKind: inputKind,
                padTokenID: padTokenID,
                maxInputTokens: maximumInputTokens,
                scorePolicy: .singleLogit(transform: .sigmoid),
                scoreKind: .normalizedRelevance)
        }
        guard let positiveClassIndex else {
            return .init(
                inputKind: inputKind,
                padTokenID: padTokenID,
                maxInputTokens: maximumInputTokens,
                scorePolicy: nil,
                scoreKind: .normalizedRelevance)
        }
        return .init(
            inputKind: inputKind,
            padTokenID: padTokenID,
            maxInputTokens: maximumInputTokens,
            scorePolicy: .softmaxProbability(classIndex: positiveClassIndex),
            scoreKind: .normalizedRelevance)
    }

    private var positiveClassIndex: Int? {
        let positiveLabels: Set<String> = [
            "entailment", "label1", "positive", "relevant", "relevance", "true", "yes",
        ]
        let matches = idToLabel.filter { _, label in
            let normalized = label.lowercased().filter { $0.isLetter || $0.isNumber }
            return positiveLabels.contains(normalized)
        }
        // Two positive-looking labels are ambiguous, and dictionary order would pick one.
        return matches.count == 1 ? matches.first?.key : nil
    }

    var isSequenceClassification: Bool {
        architectures.contains { $0.contains("ForSequenceClassification") }
    }

    // MARK: - Decoding Keys

    enum CodingKeys: String, CodingKey {
        case layerNormEps = "layer_norm_eps"
        case maxTrainedPositions = "max_trained_positions"
        case vocabularySize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case modelType = "model_type"
        case architectures
        case numLabels = "num_labels"
        case padTokenID = "pad_token_id"
        case idToLabel = "id2label"
        case labelToID = "label2id"
    }

    /// Standard BERT naming conventions in JSON.
    enum BertCodingKeys: String, CodingKey {
        case embedDim = "hidden_size"
        case numHeads = "num_attention_heads"
        case interDim = "intermediate_size"
        case numLayers = "num_hidden_layers"
        case typeVocabularySize = "type_vocab_size"
    }

    /// DistilBERT naming conventions in JSON.
    enum DistilBertCodingKeys: String, CodingKey {
        case embedDim = "dim"
        case numLayers = "n_layers"
        case numHeads = "n_heads"
        case interDim = "hidden_dim"
    }

    /// Custom initializer to bridge different JSON schemas into a unified struct.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        // Load common properties
        layerNormEps = try container.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-12
        maxTrainedPositions =
            try container.decodeIfPresent(Int.self, forKey: .maxTrainedPositions) ?? 2048
        vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 30528
        maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 0
        modelType = try container.decode(String.self, forKey: .modelType)
        architectures = try container.decodeIfPresent([String].self, forKey: .architectures) ?? []
        let stringIDToLabel =
            try container.decodeIfPresent([String: String].self, forKey: .idToLabel) ?? [:]
        var parsedIDToLabel: [Int: String] = [:]
        for (key, label) in stringIDToLabel {
            guard let id = Int(key) else { continue }
            guard parsedIDToLabel[id] == nil else {
                throw DecodingError.dataCorruptedError(
                    forKey: .idToLabel, in: container,
                    debugDescription: "id2label key \(key) repeats integer id \(id).")
            }
            parsedIDToLabel[id] = label
        }
        idToLabel = parsedIDToLabel
        let labelToID =
            try container.decodeIfPresent([String: Int].self, forKey: .labelToID) ?? [:]
        for (label, id) in labelToID where idToLabel[id] == nil {
            idToLabel[id] = label
        }
        numLabels =
            try container.decodeIfPresent(Int.self, forKey: .numLabels)
            ?? max((idToLabel.keys.max() ?? -1) + 1, 1)
        padTokenID = try container.decodeIfPresent(Int.self, forKey: .padTokenID) ?? 0
        // Padding-aware positions start after the padding token's, so a table that ends there
        // has no position left for a token.
        let paddingAware = modelType == "roberta" || modelType == "xlm-roberta"
        if paddingAware, maxPositionEmbeddings > 0, maxPositionEmbeddings - padTokenID - 1 <= 0 {
            throw ModelFactoryError.invalidConfiguration(
                "max_position_embeddings \(maxPositionEmbeddings) leaves no position after "
                    + "pad_token_id \(padTokenID)")
        }

        // Switch decoding logic based on model type
        if modelType == "distilbert" {
            let distilBertConfig = try decoder.container(keyedBy: DistilBertCodingKeys.self)
            embedDim = try distilBertConfig.decodeIfPresent(Int.self, forKey: .embedDim) ?? 768
            numHeads = try distilBertConfig.decodeIfPresent(Int.self, forKey: .numHeads) ?? 12
            interDim = try distilBertConfig.decodeIfPresent(Int.self, forKey: .interDim) ?? 3072
            numLayers = try distilBertConfig.decodeIfPresent(Int.self, forKey: .numLayers) ?? 12
            typeVocabularySize = 0  // DistilBERT does not use segment embeddings
        } else {
            let bertConfig = try decoder.container(keyedBy: BertCodingKeys.self)
            embedDim = try bertConfig.decodeIfPresent(Int.self, forKey: .embedDim) ?? 768
            numHeads = try bertConfig.decodeIfPresent(Int.self, forKey: .numHeads) ?? 12
            interDim = try bertConfig.decodeIfPresent(Int.self, forKey: .interDim) ?? 3072
            numLayers = try bertConfig.decodeIfPresent(Int.self, forKey: .numLayers) ?? 12
            typeVocabularySize =
                try bertConfig.decodeIfPresent(Int.self, forKey: .typeVocabularySize) ?? 2
        }
    }
}
