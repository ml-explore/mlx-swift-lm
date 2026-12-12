// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Configuration for the `Pooling` layer, typically loaded from a JSON file.
///
/// This struct defines which pooling strategy to apply and the output dimensions,
/// mapping keys from the standard `sentence-transformers` configuration format.
public struct PoolingConfiguration: Codable {

    /// The target output dimension for the embeddings.
    public let dimension: Int

    /// Whether to use the CLS token (special classification token) for pooling.
    public let poolingModeClsToken: Bool

    /// Whether to use the mean of all sequence tokens for pooling.
    public let poolingModeMeanTokens: Bool

    /// Whether to use the maximum value across sequence tokens for pooling.
    public let poolingModeMaxTokens: Bool

    /// Whether to use the last token in the sequence for pooling.
    public let poolingModeLastToken: Bool

    enum CodingKeys: String, CodingKey {
        case dimension = "word_embedding_dimension"
        case poolingModeClsToken = "pooling_mode_cls_token"
        case poolingModeMeanTokens = "pooling_mode_mean_tokens"
        case poolingModeMaxTokens = "pooling_mode_max_tokens"
        case poolingModeLastToken = "pooling_mode_lasttoken"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        // `word_embedding_dimension` is always present in the sentence-transformers spec.
        dimension = try container.decode(Int.self, forKey: .dimension)
        // The `pooling_mode_*` flags are optional: some sentence-transformers configs (e.g.
        // all-MiniLM-L6-v2) omit keys such as `pooling_mode_lasttoken`. An absent key means
        // that mode is off, so default each missing flag to `false`.
        poolingModeClsToken =
            try container.decodeIfPresent(Bool.self, forKey: .poolingModeClsToken) ?? false
        poolingModeMeanTokens =
            try container.decodeIfPresent(Bool.self, forKey: .poolingModeMeanTokens) ?? false
        poolingModeMaxTokens =
            try container.decodeIfPresent(Bool.self, forKey: .poolingModeMaxTokens) ?? false
        poolingModeLastToken =
            try container.decodeIfPresent(Bool.self, forKey: .poolingModeLastToken) ?? false
    }
}

/// Loads a `Pooling` module from a specific model directory.
///
/// It looks for a configuration file located at `1_Pooling/config.json` within the provided directory.
/// If the file is missing or invalid, it falls back to the embedding model's built-in pooling strategy.
/// If neither source provides a strategy, it returns a `Pooling` module with strategy `.none`.
///
/// - Parameter modelDirectory: The base URL of the model weights and configuration.
/// - Parameter model: The loaded embedding model.
/// - Returns: An initialized `Pooling` module.
func loadPooling(modelDirectory: URL, model: EmbeddingModel) -> Pooling {
    // EmbeddingGemma 2 performs masked pooling and projection inside the model.
    if model is EmbeddingGemma2 { return Pooling(strategy: .none) }
    let configurationURL = modelDirectory.appending(components: "1_Pooling", "config.json")
    if let poolingConfig = try? JSONDecoder.json5().decode(
        PoolingConfiguration.self, from: Data(contentsOf: configurationURL))
    {
        return Pooling(config: poolingConfig)
    }

    if let strategy = model.poolingStrategy {
        return Pooling(strategy: strategy)
    }

    return Pooling(strategy: .none)
}

/// A module that performs pooling operations on hidden states to produce fixed-sized sentence embeddings.
///
/// `Pooling` takes the sequence of hidden states from a transformer model and collapses them
/// into a single vector using strategies like mean, max, or token selection.
open class Pooling: Module {

    /// Supported pooling strategies.
    public enum Strategy: Sendable {
        /// Average all token embeddings (weighted by mask).
        case mean
        /// Use the pooled output (CLS) provided by the model.
        case cls
        /// Use the first token in the sequence.
        case first
        /// Use the last token in the sequence.
        case last
        /// Use the maximum value across the sequence length for each dimension.
        case max
        /// Return the existing pooled output or the raw hidden states.
        case none
    }

    /// The active strategy used for pooling hidden states.
    public private(set) var strategy: Strategy

    /// The strategies whose results are concatenated, in order; `strategy` is the first.
    private var strategies: [Strategy]

    /// Optional dimension to truncate the resulting embedding to.
    public private(set) var dimension: Int?

    /// Initializes a `Pooling` module with a specific strategy.
    /// - Parameters:
    ///   - strategy: The `Strategy` to use for pooling.
    ///   - dimension: An optional integer to truncate the output vector.
    public init(
        strategy: Strategy, dimension: Int? = nil
    ) {
        self.strategy = strategy
        self.strategies = [strategy]
        self.dimension = dimension
    }

    /// Initializes a `Pooling` module from a `PoolingConfiguration`.
    ///
    /// As in Sentence Transformers, the CLS mode takes the first token's hidden state, and
    /// the results of all enabled modes are concatenated in the order CLS, max, mean, last.
    /// If no mode is enabled, it uses the first token.
    ///
    /// - Parameter config: The configuration object containing pooling flags.
    public init(
        config: PoolingConfiguration
    ) {
        var strategies = [Strategy]()
        if config.poolingModeClsToken { strategies.append(.first) }
        if config.poolingModeMaxTokens { strategies.append(.max) }
        if config.poolingModeMeanTokens { strategies.append(.mean) }
        if config.poolingModeLastToken { strategies.append(.last) }
        if strategies.isEmpty { strategies = [.first] }
        self.strategy = strategies[0]
        self.strategies = strategies
        // `word_embedding_dimension` is the width of each mode's result.
        self.dimension = strategies.count == 1 ? config.dimension : nil
    }

    /// Processes the input hidden states according to the configured strategy.
    ///
    /// - Parameters:
    ///   - inputs: The `EmbeddingModelOutput` containing hidden states and/or pooled output.
    ///   - mask: An optional `MLXArray` mask (usually 1 for tokens, 0 for padding).
    ///   - normalize: If `true`, L2 normalizes the resulting vector.
    ///   - applyLayerNorm: If `true`, applies Layer Normalization before truncation/normalization.
    /// - Returns: An `MLXArray` representing the pooled embedding.
    public func callAsFunction(
        _ inputs: EmbeddingModelOutput,
        mask: MLXArray? = nil,
        normalize: Bool = false,
        applyLayerNorm: Bool = false
    ) -> MLXArray {
        var _mask = mask ?? MLXArray.ones(Array(inputs.hiddenStates?.shape[0 ..< 2] ?? [0]))
        // A model that truncates a long input returns fewer positions than the mask covers.
        if let length = inputs.hiddenStates?.dim(1), _mask.dim(-1) > length {
            _mask = _mask[.ellipsis, ..<length]
        }
        // A row cut to the position table keeps its first tokens; the rest are padding now.
        if let readTokens = inputs.readTokens, readTokens.shape == _mask.shape {
            _mask = which(readTokens, _mask, MLXArray.zeros(like: _mask))
        }

        var pooled =
            strategies.count == 1
            ? pool(inputs, mask: _mask, strategy: strategy)
            : concatenated(strategies.map { pool(inputs, mask: _mask, strategy: $0) }, axis: -1)

        if applyLayerNorm {
            pooled = MLXFast.layerNorm(pooled, eps: 1e-5)
        }

        if let dimension {
            pooled = pooled[0..., 0 ..< dimension]
        }

        if normalize {
            pooled = pooled.l2Normalized()
        }

        return pooled
    }

    private func pool(_ inputs: EmbeddingModelOutput, mask: MLXArray, strategy: Strategy)
        -> MLXArray
    {
        switch strategy {
        case .mean:
            let hiddenStates = inputs.hiddenStates!
            // The weights may be fractional, and are summed in the mask's own type: a count
            // past 256 does not survive bfloat16. A row without tokens averages to zero instead
            // of dividing zero by zero.
            let weights = sum(mask, axis: -1, keepDims: true)
            let counts = which(weights .== 0, MLXArray(1).asType(weights.dtype), weights)
            // An encoder returns NaN for a row it could attend to nothing in, and NaN times a
            // zero weight is still NaN.
            let rowWeights = mask.expandedDimensions(axes: [-1])
            let weighted = which(
                rowWeights .!= 0, hiddenStates * rowWeights,
                MLXArray(0).asType(hiddenStates.dtype))
            return sum(weighted, axis: 1) / counts
        case .max:
            // Padding must not win the maximum, even where every token is negative.
            let hiddenStates = inputs.hiddenStates!
            let padding = MLXArray(-1e9).asType(hiddenStates.dtype)
            let maximum = MLX.max(
                which(mask.expandedDimensions(axes: [-1]) .!= 0, hiddenStates, padding), axis: 1)
            // A row without tokens pools to zero, as mean pooling does.
            let hasTokens = (mask .!= 0).any(axis: -1, keepDims: true)
            return which(hasTokens, maximum, MLXArray(0).asType(hiddenStates.dtype))
        case .first:
            return inputs.hiddenStates![0..., 0, 0...]
        case .last:
            // The last unmasked position, so left padding works as well as right padding.
            let hiddenStates = inputs.hiddenStates!
            let positions = MLXArray(Int32(0) ..< Int32(mask.dim(-1)))
            let lastIndices = MLX.maximum(
                MLX.max(which(mask .!= 0, positions, MLXArray(Int32(-1))), axis: -1),
                MLXArray(Int32(0)))
            let gathered = MLX.takeAlong(
                hiddenStates, lastIndices.expandedDimensions(axes: [1, 2]), axis: 1)
            // A row without tokens pools to zero, as mean and max pooling do.
            let hasTokens = (mask .!= 0).any(axis: -1, keepDims: true)
            return which(
                hasTokens, MLX.squeezed(gathered, axis: 1), MLXArray(0).asType(hiddenStates.dtype))
        case .cls:
            return inputs.pooledOutput ?? inputs.hiddenStates![0..., 0, 0...]
        case .none:
            return inputs.pooledOutput ?? inputs.hiddenStates!
        }
    }
}
