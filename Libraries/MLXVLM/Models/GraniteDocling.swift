// Copyright © 2026 Apple Inc.

// Port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/granite_docling

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Language

private enum Language {

    fileprivate class Attention: Module {
        let heads: Int
        let kvHeads: Int
        let scale: Float
        let rope: RoPELayer

        @ModuleInfo(key: "q_proj") var wq: Linear
        @ModuleInfo(key: "k_proj") var wk: Linear
        @ModuleInfo(key: "v_proj") var wv: Linear
        @ModuleInfo(key: "o_proj") var wo: Linear

        init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
            let dim = config.hiddenSize
            self.heads = config.attentionHeads
            self.kvHeads = config.kvHeads
            let headDim = dim / heads
            // Granite scales attention by attention_multiplier, not 1/sqrt(head_dim).
            self.scale = config.attentionMultiplier

            let bias = config.attentionBias
            self._wq.wrappedValue = Linear(dim, heads * headDim, bias: bias)
            self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: bias)
            self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: bias)
            self._wo.wrappedValue = Linear(heads * headDim, dim, bias: bias)

            self.rope = initializeRope(
                dims: headDim, base: config.ropeTheta, traditional: false,
                scalingConfig: config.ropeScaling,
                maxPositionEmbeddings: config.maxPositionEmbeddings)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
        ) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))

            var queries = wq(x).reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
            var keys = wk(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
            let values = wv(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)

            let output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values,
                cache: cache, scale: scale, mask: mask
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, -1)

            return wo(output)
        }
    }

    fileprivate class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear
        @ModuleInfo(key: "down_proj") var down: Linear

        init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
            let dim = config.hiddenSize
            let hiddenDim = config.intermediateSize
            self._gate.wrappedValue = Linear(dim, hiddenDim, bias: config.mlpBias)
            self._up.wrappedValue = Linear(dim, hiddenDim, bias: config.mlpBias)
            self._down.wrappedValue = Linear(hiddenDim, dim, bias: config.mlpBias)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            down(swiGLU(gate(x), up(x)))
        }
    }

    fileprivate class TransformerBlock: Module {
        @ModuleInfo(key: "self_attn") var attention: Attention
        let mlp: MLP
        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

        let residualMultiplier: Float

        init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
            self._attention.wrappedValue = Attention(config)
            self.mlp = MLP(config)
            self._inputLayerNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
            self._postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
            self.residualMultiplier = config.residualMultiplier
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
        ) -> MLXArray {
            let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache) * residualMultiplier
            let r = mlp(postAttentionLayerNorm(h))
            return h + r * residualMultiplier
        }
    }

    fileprivate class TextModel: Module {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        let layers: [TransformerBlock]
        let norm: RMSNorm
        let embeddingMultiplier: Float

        init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
            precondition(config.vocabularySize > 0)
            self._embedTokens.wrappedValue = Embedding(
                embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
            self.layers = (0 ..< config.hiddenLayers).map { _ in TransformerBlock(config) }
            self.norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            self.embeddingMultiplier = config.embeddingMultiplier
        }

        /// - Parameter deepStack: `[batch, length, layers, hidden]`, zero at text positions.
        func callAsFunction(
            _ inputEmbedding: MLXArray, deepStack: MLXArray? = nil, cache: [KVCache]? = nil
        ) -> MLXArray {
            // The multiplier applies to every input embedding, image tokens included.
            var h = inputEmbedding * embeddingMultiplier
            let mask = createAttentionMask(h: h, cache: cache?.first)
            let deepStackLayers = deepStack?.dim(2) ?? 0

            for (i, layer) in layers.enumerated() {
                h = layer(h, mask: mask, cache: cache?[i])
                if let deepStack, i < deepStackLayers {
                    h = h + deepStack[0..., 0..., i, 0...].asType(h.dtype)
                }
            }

            return norm(h)
        }
    }

    fileprivate class LanguageModel: Module, KVCacheDimensionProvider {
        @ModuleInfo var model: TextModel
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        let kvHeads: [Int]
        var kvCacheStart: KVCacheStart { .deferred }
        let logitsScaling: Float

        init(_ config: GraniteDoclingConfiguration.TextConfiguration) {
            self.model = TextModel(config)
            if !config.tieWordEmbeddings {
                self._lmHead.wrappedValue = Linear(
                    config.hiddenSize, config.vocabularySize, bias: false)
            }
            self.kvHeads = Array(repeating: config.kvHeads, count: config.hiddenLayers)
            self.logitsScaling = config.logitsScaling
        }

        func callAsFunction(
            inputEmbedding: MLXArray, deepStack: MLXArray? = nil, cache: [KVCache]? = nil
        ) -> MLXArray {
            let h = model(inputEmbedding, deepStack: deepStack, cache: cache)
            let logits = lmHead.map { $0(h) } ?? model.embedTokens.asLinear(h)
            return logits / logitsScaling
        }
    }
}

// MARK: - Vision

private enum Vision {

    static func checkArrayShape(_ arr: MLXArray) -> Bool {
        if arr.ndim != 4 { return false }
        let (o, h, w) = (arr.dim(0), arr.dim(1), arr.dim(2))
        return o >= h && o >= w && h == w
    }

    fileprivate class Attention: Module {
        let heads: Int
        let scale: Float

        @ModuleInfo(key: "q_proj") var wq: Linear
        @ModuleInfo(key: "k_proj") var wk: Linear
        @ModuleInfo(key: "v_proj") var wv: Linear
        @ModuleInfo(key: "out_proj") var wo: Linear

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            let dim = config.hiddenSize
            self.heads = config.attentionHeads
            self.scale = pow(Float(dim / heads), -0.5)
            self._wq.wrappedValue = Linear(dim, dim, bias: true)
            self._wk.wrappedValue = Linear(dim, dim, bias: true)
            self._wv.wrappedValue = Linear(dim, dim, bias: true)
            self._wo.wrappedValue = Linear(dim, dim, bias: true)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            let queries = wq(x).reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
            let keys = wk(x).reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
            let values = wv(x).reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)

            let output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: .none
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, -1)

            return wo(output)
        }
    }

    fileprivate class MLP: Module, UnaryLayer {
        @ModuleInfo var fc1: Linear
        @ModuleInfo var fc2: Linear

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self.fc1 = Linear(config.hiddenSize, config.intermediateSize, bias: true)
            self.fc2 = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            // mlx-vlm uses GELU(approx="precise"), which is the tanh approximation.
            fc2(geluApproximate(fc1(x)))
        }
    }

    fileprivate class EncoderLayer: Module, UnaryLayer {
        @ModuleInfo(key: "self_attn") var attention: Attention
        @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
        @ModuleInfo var mlp: MLP
        @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self._attention.wrappedValue = Attention(config)
            self._layerNorm1.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            self.mlp = MLP(config)
            self._layerNorm2.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let h = x + attention(layerNorm1(x))
            return h + mlp(layerNorm2(h))
        }
    }

    fileprivate class Encoder: Module {
        let layers: [EncoderLayer]

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self.layers = (0 ..< config.hiddenLayers).map { _ in EncoderLayer(config) }
        }
    }

    /// Patch embeddings plus learned positions for square tiles of `image_size`.
    fileprivate class VisionEmbeddings: Module, UnaryLayer {
        @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
        @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self._patchEmbedding.wrappedValue = Conv2d(
                inputChannels: config.numChannels,
                outputChannels: config.hiddenSize,
                kernelSize: .init(config.patchSize),
                stride: .init(config.patchSize))
            let side = config.imageSize / config.patchSize
            self._positionEmbedding.wrappedValue = Embedding(
                embeddingCount: side * side, dimensions: config.hiddenSize)
        }

        /// - Parameter x: `[tiles, height, width, channels]`
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let embeddings = patchEmbedding(x).flattened(start: 1, end: 2)
            return embeddings + positionEmbedding.weight[..<embeddings.dim(1)]
        }
    }

    /// Fixed 2D sine-cosine embedding of a `gridSize` x `gridSize` token grid, in row-major
    /// order. Each row is `[sin_w | cos_w | sin_h | cos_h]`, the layout the checkpoints
    /// were trained with.
    static func sinCosPositionEmbedding(dimensions: Int, gridSize: Int) -> [Float] {
        precondition(dimensions % 4 == 0, "dimensions must be divisible by 4")
        let positionDimensions = dimensions / 4
        let omega = (0 ..< positionDimensions).map {
            1.0 / pow(10000.0, Double($0) / Double(positionDimensions))
        }
        var values = [Float]()
        values.reserveCapacity(gridSize * gridSize * dimensions)
        for h in 0 ..< gridSize {
            for w in 0 ..< gridSize {
                values += omega.map { Float(sin(Double(w) * $0)) }
                values += omega.map { Float(cos(Double(w) * $0)) }
                values += omega.map { Float(sin(Double(h) * $0)) }
                values += omega.map { Float(cos(Double(h) * $0)) }
            }
        }
        return values
    }

    /// Merges each `scaleFactor` x `scaleFactor` block of a square token grid into one token.
    static func pixelShuffle(_ x: MLXArray, scaleFactor: Int) -> MLXArray {
        let (batch, sequence, dimensions) = (x.dim(0), x.dim(1), x.dim(2))
        let side = Int(Double(sequence).squareRoot())
        var x = x.reshaped(batch, side, side / scaleFactor, dimensions * scaleFactor)
        x = x.transposed(0, 2, 1, 3)
        x = x.reshaped(
            batch, side / scaleFactor, side / scaleFactor, dimensions * scaleFactor * scaleFactor)
        x = x.transposed(0, 2, 1, 3)
        return x.reshaped(
            batch, sequence / (scaleFactor * scaleFactor), dimensions * scaleFactor * scaleFactor)
    }

    fileprivate class DeepStackMerger: Module, UnaryLayer {
        @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
        @ModuleInfo(key: "linear_1") var linear1: Linear
        @ModuleInfo(key: "linear_2") var linear2: Linear

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration, scaleFactor: Int) {
            let mergedDimensions = config.hiddenSize * scaleFactor * scaleFactor
            self._layerNorm.wrappedValue = LayerNorm(dimensions: mergedDimensions)
            self._linear1.wrappedValue = Linear(mergedDimensions, config.outHiddenSize)
            self._linear2.wrappedValue = Linear(config.outHiddenSize, config.outHiddenSize)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            linear2(gelu(linear1(layerNorm(x))))
        }
    }

    /// Pixel shuffle, projection, fixed 2D positions and DeepStack mergers.
    fileprivate class ConnectorPath: Module {
        let scaleFactor: Int
        let gridSize: Int
        let dimensions: Int
        // A plain array, so that the module does not expect it in the checkpoint.
        let positions: [Float]

        @ModuleInfo var projection: Linear
        @ModuleInfo(key: "deepstack_mergers") var deepStackMergers: [DeepStackMerger]

        var tokensPerTile: Int { gridSize * gridSize }

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration, scaleFactor: Int) {
            self.scaleFactor = scaleFactor
            self.gridSize = (config.imageSize / config.patchSize) / scaleFactor
            self.dimensions = config.outHiddenSize
            self.positions = Vision.sinCosPositionEmbedding(
                dimensions: dimensions, gridSize: gridSize)
            self.projection = Linear(
                config.hiddenSize * scaleFactor * scaleFactor, config.outHiddenSize, bias: false)
            self._deepStackMergers.wrappedValue = config.deepStackVisualIndexes.map { _ in
                DeepStackMerger(config, scaleFactor: scaleFactor)
            }
        }

        func callAsFunction(_ hiddenStates: MLXArray, deepStackHiddenStates: [MLXArray])
            -> (MLXArray, [MLXArray])
        {
            var x = projection(Vision.pixelShuffle(hiddenStates, scaleFactor: scaleFactor))
            x = x + MLXArray(positions, [tokensPerTile, dimensions]).asType(x.dtype)
            let deepStackFeatures = zip(deepStackMergers, deepStackHiddenStates).map { merger, h in
                merger(Vision.pixelShuffle(h, scaleFactor: scaleFactor)).reshaped(-1, dimensions)
            }
            return (x, deepStackFeatures)
        }
    }

    /// Turns per-tile vision features into image tokens.
    ///
    /// The coarse path uses `scale_factor`. The optional fine path uses half of it and gives
    /// four times as many tokens per tile. The layer norms and the output projection are shared.
    fileprivate class Connector: Module {
        @ModuleInfo(key: "ln_in") var inputNorm: LayerNorm
        @ModuleInfo var coarse: ConnectorPath
        @ModuleInfo var fine: ConnectorPath?
        @ModuleInfo(key: "ln_mid") var middleNorm: LayerNorm
        @ModuleInfo(key: "mlp_fc2") var outputProjection: Linear
        @ModuleInfo(key: "ln_out") var outputNorm: LayerNorm

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self._inputNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize)
            self.coarse = ConnectorPath(config, scaleFactor: config.scaleFactor)
            if config.useFineRoute {
                self.fine = ConnectorPath(config, scaleFactor: config.scaleFactor / 2)
            }
            self._middleNorm.wrappedValue = LayerNorm(dimensions: config.outHiddenSize)
            self._outputProjection.wrappedValue = Linear(
                config.outHiddenSize, config.outHiddenSize, bias: false)
            self._outputNorm.wrappedValue = LayerNorm(dimensions: config.outHiddenSize)
        }

        func callAsFunction(
            _ hiddenStates: MLXArray, deepStackHiddenStates: [MLXArray], path: ConnectorPath
        ) -> (MLXArray, [MLXArray]) {
            var (x, deepStackFeatures) = path(
                inputNorm(hiddenStates), deepStackHiddenStates: deepStackHiddenStates)
            x = outputNorm(outputProjection(gelu(middleNorm(x))))
            return (x.reshaped(-1, x.dim(-1)), deepStackFeatures)
        }
    }

    fileprivate class VisionModel: Module {
        @ModuleInfo var embeddings: VisionEmbeddings
        @ModuleInfo var encoder: Encoder
        @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm
        @ModuleInfo var connector: Connector

        let deepStackVisualIndexes: Set<Int>

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self.embeddings = VisionEmbeddings(config)
            self.encoder = Encoder(config)
            self._postLayerNorm.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            self.connector = Connector(config)
            self.deepStackVisualIndexes = Set(config.deepStackVisualIndexes)
        }

        /// Vision tokens and DeepStack taps, before the connector.
        ///
        /// - Parameter pixelValues: `[tiles, height, width, channels]`
        func encode(_ pixelValues: MLXArray) -> (MLXArray, [MLXArray]) {
            var x = embeddings(pixelValues.asType(embeddings.patchEmbedding.weight.dtype))
            var deepStackHiddenStates = [MLXArray]()
            for (i, layer) in encoder.layers.enumerated() {
                x = layer(x)
                if deepStackVisualIndexes.contains(i) {
                    deepStackHiddenStates.append(x)
                }
            }
            return (postLayerNorm(x), deepStackHiddenStates)
        }

        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
            var sanitized = [String: MLXArray]()
            for (key, value) in weights {
                if key.contains("position_ids") {
                    continue
                }
                if key.contains("patch_embedding.weight"), !Vision.checkArrayShape(value) {
                    // PyTorch conv weights are (out, in, kH, kW); MLX uses (out, kH, kW, in).
                    sanitized[key] = value.transposed(0, 2, 3, 1)
                } else {
                    sanitized[key] = value
                }
            }
            return sanitized
        }
    }
}

// MARK: - Density Router

/// Predicts from the vision features of each page's tiles if the page needs the fine path.
private class DensityRouter: Module {
    @ModuleInfo(key: "att") var attention: Linear
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(hiddenSize: Int, routerHiddenSize: Int) {
        self._attention.wrappedValue = Linear(hiddenSize, 1)
        self.norm = LayerNorm(dimensions: hiddenSize)
        self.fc1 = Linear(hiddenSize, routerHiddenSize)
        self.fc2 = Linear(routerHiddenSize, 1)
    }

    /// - Parameters:
    ///   - hiddenStates: `[tiles, patches, hidden]`
    ///   - tilesPerPage: the number of tiles of each page, in order
    /// - Returns: one logit for each page
    func callAsFunction(_ hiddenStates: MLXArray, tilesPerPage: [Int]) -> MLXArray {
        // Attention-pool the patches of every tile, then average the tiles of every page.
        let weights = softmax(attention(hiddenStates), axis: 1)
        let tileFeatures = (hiddenStates * weights).sum(axis: 1)
        var pageFeatures = [MLXArray]()
        var start = 0
        for count in tilesPerPage {
            pageFeatures.append(tileFeatures[start ..< (start + count)].mean(axis: 0))
            start += count
        }
        return fc2(gelu(fc1(norm(stacked(pageFeatures))))).squeezed(axis: -1)
    }
}

// MARK: - Processor

/// Granite Docling `UserInputProcessor`: tiles each page and expands its image placeholder.
///
/// This is meant to be used with ``GraniteDocling`` and is typically created by ``VLMModelFactory``.
public struct GraniteDoclingProcessor: UserInputProcessor {
    public var mediaCapabilities: UserInput.MediaCapabilities { .init(images: .multiple) }

    /// The `UserInput.additionalContext` key that selects the connector path.
    ///
    /// The value is a `Bool` for all pages, or a `[Bool]` with one value for each page:
    /// `true` gives four times as many image tokens for each tile of the page.
    /// Without the key, the processor uses `fine_route` from the processor configuration.
    /// Only checkpoints with a fine connector path accept `true`, and a value of another
    /// type is an error.
    /// See ``GraniteDocling/predictFineRoutes(_:)``.
    public static let fineRouteKey = "fine_route"

    // The checkpoints have row and column markers for positions 1 through 16.
    private static let maximumTilesPerSide = 16

    private let config: GraniteDoclingProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: GraniteDoclingProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private func closestGrid(height: Int, width: Int, minimum: Int, maximum: Int)
        -> (rows: Int, columns: Int)
    {
        let sides = 1 ... max(1, min(Self.maximumTilesPerSide, maximum))
        var grids = [(rows: Int, columns: Int)]()
        for columns in sides {
            for rows in sides where (minimum ... maximum).contains(rows * columns) {
                grids.append((rows, columns))
            }
        }
        // Grids with the same tile count keep the order above, as Python's stable sort does.
        let ordered = grids.enumerated().sorted {
            let (a, b) = (
                $0.element.rows * $0.element.columns, $1.element.rows * $1.element.columns
            )
            return a != b ? a < b : $0.offset < $1.offset
        }

        let aspect = Double(width) / Double(height)
        // Floating point, because the product of a large page's sides can pass Int.max.
        let area = Double(width) * Double(height)
        let size = config.imageProcessor.size
        let tileArea = Double(size.height * size.width)
        var best = (rows: 1, columns: 1)
        var distance = Double.infinity
        for (_, grid) in ordered {
            let delta = abs(aspect - Double(grid.columns) / Double(grid.rows))
            if delta < distance
                || (delta == distance
                    && area > 0.5 * tileArea * Double(grid.rows * grid.columns))
            {
                best = grid
                distance = delta
            }
        }
        return best
    }

    /// `get_tile_grid`: the (rows, columns) grid closest to the page's aspect ratio, within
    /// `max_patches` tiles, or within `dense_max_patches` tiles for a page that meets the
    /// dense scale and aspect conditions.
    func tileGrid(height: Int, width: Int) -> (rows: Int, columns: Int) {
        let settings = config.imageProcessor
        guard settings.cropToPatches, settings.maxPatches > 1 else { return (1, 1) }
        let grid = closestGrid(
            height: height, width: width, minimum: settings.minPatches,
            maximum: settings.maxPatches)

        let aspect = Double(width) / Double(height)
        let (scale, lower, upper) = (
            settings.denseMaxScale, settings.denseMinAspect, settings.denseMaxAspect
        )
        if settings.denseMaxPatches > 0,
            scale > 0 || lower > 0,
            lower <= 0 || aspect > lower,
            upper <= 0 || aspect <= upper,
            scale <= 0 || Double(grid.columns * settings.size.width) / Double(width) < scale
        {
            return closestGrid(
                height: height, width: width, minimum: settings.minPatches,
                maximum: settings.denseMaxPatches)
        }
        return grid
    }

    /// The text that replaces one page's image placeholder.
    func pagePrompt(rows: Int, columns: Int, fineRoute: Bool) -> String {
        let marker = "<fake_token_around_image>"
        let tokens = String(
            repeating: config.imageToken,
            count: config.imageSequenceLength * (fineRoute ? 4 : 1))
        var prompt = ""
        for row in 1 ... rows {
            for column in 1 ... columns {
                prompt += "\(marker)<row_\(row)_col_\(column)>\(tokens)"
            }
            prompt += "\n"
        }
        if rows * columns > 1 {
            prompt += "\n\(marker)<global-img>\(tokens)\(marker)"
        }
        return prompt
    }

    /// The page's tiles in row-major order, then the whole page as one tile when the grid
    /// has more than one tile.
    ///
    /// - Returns: `[tiles, height, width, channels]`, and the grid
    func preprocess(image: CIImage, processing: UserInput.Processing?) throws
        -> (pixels: MLXArray, rows: Int, columns: Int)
    {
        var image = MediaProcessing.apply(image, processing: processing)
        // A generated image can have no bounds, and its extent does not fit in Int.
        guard let height = Int(exactly: image.extent.height.rounded(.down)),
            let width = Int(exactly: image.extent.width.rounded(.down)), height > 0, width > 0
        else {
            throw VLMError.processing(
                "Granite Docling needs a page image with a finite size of at least one pixel, got \(image.extent.size)."
            )
        }
        // Docling uses a white page background.
        image = image.composited(over: CIImage(color: .white).cropped(to: image.extent))
        image = image.toSRGB()

        let (rows, columns) = tileGrid(height: height, width: width)
        let size = config.imageProcessor.size
        let (tileHeight, tileWidth) = (size.height, size.width)

        func pixels(width: Int, height: Int) -> MLXArray {
            image
                .resampled(to: CGSize(width: width, height: height), method: .bicubic)
                .normalized(mean: config.imageMeanTuple, std: config.imageStdTuple)
                .asMLXArray()
                .transposed(0, 2, 3, 1)
        }

        let canvas = pixels(width: columns * tileWidth, height: rows * tileHeight)
        var tiles = [MLXArray]()
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                tiles.append(
                    canvas[
                        0...,
                        (row * tileHeight) ..< ((row + 1) * tileHeight),
                        (column * tileWidth) ..< ((column + 1) * tileWidth),
                        0...])
            }
        }
        if rows * columns > 1 {
            tiles.append(pixels(width: tileWidth, height: tileHeight))
        }
        return (concatenated(tiles, axis: 0), rows, columns)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        guard input.videos.isEmpty else {
            throw VLMError.processing("Granite Docling does not accept video")
        }
        guard input.audios.isEmpty else {
            throw VLMError.processing("Granite Docling does not accept audio")
        }
        let messages = GraniteDoclingMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))

        let promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)

        // Check the layout before the tiles are rendered.
        let imageTokenId = tokenizer.convertTokenToId(config.imageToken)
        guard promptTokens.count(where: { $0 == imageTokenId }) == input.images.count else {
            throw VLMError.processing("Each prompt must have one image placeholder per page.")
        }
        let routes = try fineRoutes(input.additionalContext, pages: input.images.count)

        if input.images.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens))
        }

        let pages = try input.images.map {
            try preprocess(image: try $0.asCIImage(), processing: input.processing)
        }

        var tokens = [Int]()
        var page = 0
        for token in promptTokens {
            if token == imageTokenId {
                tokens += tokenizer.encode(
                    text: pagePrompt(
                        rows: pages[page].rows, columns: pages[page].columns,
                        fineRoute: routes[page]),
                    addSpecialTokens: false)
                page += 1
            } else {
                tokens.append(token)
            }
        }

        // One frame for each page: its tile count and its grid. The router reads the count.
        let frames = pages.map { THW($0.pixels.dim(0), $0.rows, $0.columns) }
        return LMInput(
            text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)),
            image: .init(pixels: concatenated(pages.map(\.pixels), axis: 0), frames: frames))
    }

    /// The route of each page: the `fine_route` context value, or the configured default.
    private func fineRoutes(_ context: [String: any Sendable]?, pages: Int) throws -> [Bool] {
        let routes: [Bool]
        switch context?[Self.fineRouteKey] {
        case nil:
            routes = Array(repeating: config.imageProcessor.fineRoute, count: pages)
        case let route as Bool:
            routes = Array(repeating: route, count: pages)
        case let pageRoutes as [Bool]:
            guard pageRoutes.count == pages else {
                throw VLMError.processing(
                    "'\(Self.fineRouteKey)' has \(pageRoutes.count) values for \(pages) pages.")
            }
            routes = pageRoutes
        default:
            throw VLMError.processing(
                "'\(Self.fineRouteKey)' must be a Bool, or a [Bool] with one value for each page.")
        }
        guard config.useFineRoute || !routes.contains(true) else {
            throw VLMError.processing("This checkpoint has no fine connector path.")
        }
        return routes
    }
}

// MARK: - Model

/// Granite Docling V2: converts page images to DocLang.
///
/// The prompt is `<doclang>`, or a task prompt such as `<doclang> [<table>, <formula>]`.
/// The tags in the output are tokens, so decode with special tokens kept.
public class GraniteDocling: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_model") private var visionModel: Vision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: Language.LanguageModel
    @ModuleInfo(key: "density_router") private var densityRouter: DensityRouter?

    public let config: GraniteDoclingConfiguration

    public var vocabularySize: Int { config.textConfiguration.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }

    public var loraLayers: [Module] {
        languageModel.model.layers
    }

    public init(_ config: GraniteDoclingConfiguration) {
        self.config = config
        self._visionModel.wrappedValue = Vision.VisionModel(config.visionConfiguration)
        self._languageModel.wrappedValue = Language.LanguageModel(config.textConfiguration)
        if let routerHiddenSize = config.densityRouterHiddenSize {
            self._densityRouter.wrappedValue = DensityRouter(
                hiddenSize: config.visionConfiguration.hiddenSize,
                routerHiddenSize: routerHiddenSize)
        }
    }

    /// `true` when the checkpoint has a density router, so ``predictFineRoutes(_:)`` can be
    /// called.
    public var hasDensityRouter: Bool { densityRouter != nil }

    /// Asks the density router which pages in `input` need the fine connector path.
    ///
    /// The route changes the number of image tokens in the prompt, so it must be known
    /// before the processor writes the prompt. To follow the router, prepare the input,
    /// call this method, and, when a page needs the fine path, prepare the input again
    /// with ``GraniteDoclingProcessor/fineRouteKey`` set to the result in
    /// `UserInput.additionalContext`.
    ///
    /// - Parameter input: an input from ``GraniteDoclingProcessor`` with at least one page;
    ///   either route works
    /// - Returns: `true` for each page that needs the fine path, in page order
    /// - Throws: ``VLMError/imageRequired`` when `input` has no image, and
    ///   ``VLMError/processing(_:)`` when the checkpoint has no density router, when the
    ///   tiles do not have the shape that the vision model reads, or when the frames do not
    ///   divide the tiles into pages
    public func predictFineRoutes(_ input: LMInput) throws -> [Bool] {
        guard let densityRouter else {
            throw VLMError.processing("This checkpoint has no density router.")
        }
        guard let image = input.image else {
            throw VLMError.imageRequired
        }
        try validateTiles(image.pixels)
        // Without frames, all tiles are one page.
        let tilesPerPage = image.frames?.map(\.t) ?? [image.pixels.dim(0)]
        var remaining = image.pixels.dim(0)
        for count in tilesPerPage {
            guard count > 0, count <= remaining else {
                throw VLMError.processing("The pages' tile counts do not match the image tiles.")
            }
            remaining -= count
        }
        guard remaining == 0 else {
            throw VLMError.processing("The pages' tile counts do not match the image tiles.")
        }
        let (hiddenStates, _) = visionModel.encode(image.pixels)
        let probabilities = sigmoid(densityRouter(hiddenStates, tilesPerPage: tilesPerPage))
        return probabilities.asArray(Float.self).map { $0 >= config.densityRouterThreshold }
    }

    /// Checks the tiles against the shape that the vision model reads, so a mismatch throws
    /// here instead of failing inside MLX.
    private func validateTiles(_ pixels: MLXArray) throws {
        let vision = config.visionConfiguration
        guard pixels.ndim == 4, pixels.dim(0) > 0,
            pixels.shape.dropFirst() == [vision.imageSize, vision.imageSize, vision.numChannels]
        else {
            throw VLMError.processing(
                "Granite Docling expects tiles of shape (tiles, \(vision.imageSize), \(vision.imageSize), \(vision.numChannels)), got \(pixels.shape)."
            )
        }
    }

    /// The connector path of each tile.
    ///
    /// Each tile has one run of image tokens in the prompt, and the length of the run is
    /// the number of image tokens that the tile's path makes.
    private func connectorPaths(tiles: Int, runs: [Range<Int>]) throws -> [Vision.ConnectorPath] {
        let connector = visionModel.connector
        guard runs.count == tiles else {
            throw VLMError.processing(
                "Image features and image tokens do not match: \(runs.count) runs of image tokens, but \(tiles) tiles."
            )
        }
        return try runs.map { run in
            if run.count == connector.coarse.tokensPerTile {
                return connector.coarse
            }
            if let fine = connector.fine {
                if run.count == fine.tokensPerTile { return fine }
            } else if run.count == 4 * connector.coarse.tokensPerTile {
                throw VLMError.processing("This checkpoint has no fine connector path.")
            }
            throw VLMError.processing(
                "Image features and image tokens do not match: a tile has \(run.count) image tokens."
            )
        }
    }

    /// Token embeddings with the image features written over the image tokens, and the
    /// DeepStack features as `[1, length, layers, hidden]` with zeros at text positions.
    private func inputEmbeddings(inputIds: MLXArray, pixelValues: MLXArray?) throws
        -> (MLXArray, MLXArray?)
    {
        let embeddings = languageModel.model.embedTokens(inputIds)
        guard let pixelValues else {
            return (embeddings, nil)
        }

        // The image positions below are positions in one sequence.
        guard inputIds.dim(0) == 1 else {
            throw VLMError.processing(
                "Granite Docling reads images for one prompt at a time, got a batch of \(inputIds.dim(0))."
            )
        }
        try validateTiles(pixelValues)

        let ids = inputIds.asArray(Int.self)
        var runs = [Range<Int>]()
        var index = 0
        while index < ids.count {
            guard ids[index] == config.imageTokenId else {
                index += 1
                continue
            }
            let start = index
            while index < ids.count, ids[index] == config.imageTokenId { index += 1 }
            runs.append(start ..< index)
        }
        let paths = try connectorPaths(tiles: pixelValues.dim(0), runs: runs)
        let positions = MLXArray(runs.flatMap { Array($0) })

        let (hiddenStates, deepStackHiddenStates) = visionModel.encode(pixelValues)

        // Consecutive tiles on the same path go through the connector together.
        var imageFeatures = [MLXArray]()
        var deepStackFeatures = [MLXArray]()
        var start = 0
        while start < paths.count {
            var end = start + 1
            while end < paths.count, paths[end] === paths[start] { end += 1 }
            let (features, deepStack) = visionModel.connector(
                hiddenStates[start ..< end],
                deepStackHiddenStates: deepStackHiddenStates.map { $0[start ..< end] },
                path: paths[start])
            imageFeatures.append(features)
            deepStackFeatures.append(stacked(deepStack, axis: 1))
            start = end
        }

        embeddings[0..., positions, 0...] = concatenated(imageFeatures).asType(embeddings.dtype)

        let stackedFeatures = concatenated(deepStackFeatures).asType(embeddings.dtype)
        let deepStack = MLXArray.zeros(
            [1, inputIds.dim(1), stackedFeatures.dim(1), stackedFeatures.dim(2)],
            dtype: stackedFeatures.dtype)
        deepStack[0..., positions, 0..., 0...] = stackedFeatures
        eval(deepStack)

        return (embeddings, deepStack)
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        var inputIds = input.text.tokens
        if inputIds.ndim == 1 { inputIds = inputIds.expandedDimensions(axis: 0) }

        let (embeddings, deepStack) = try inputEmbeddings(
            inputIds: inputIds, pixelValues: input.image?.pixels)

        // The DeepStack features belong to prompt positions, so slice them with the embeddings.
        func forward(_ range: Range<Int>) -> MLXArray {
            languageModel(
                inputEmbedding: embeddings[0..., range],
                deepStack: deepStack?[0..., range],
                cache: cache)
        }

        let total = embeddings.dim(1)
        let processed = try prefill.forEachChunk(total: total) { range in
            _ = forward(range)
            eval(cache)
        }
        let logits = forward(processed ..< total)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: logits))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputEmbedding: languageModel.model.embedTokens(inputs), cache: cache)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var rules: [CheckpointNameMapping.Rule] = [
            // The multi-token prediction drafter is not ported.
            .excludePrefix("mtp"),
            .replacePrefix("model.text_model", with: "language_model.model"),
            .replacePrefix("model.vision_model", with: "vision_model"),
            .replacePrefix("model.density_router", with: "density_router"),
            .replacePrefix("lm_head", with: "language_model.lm_head"),
        ]
        if config.textConfiguration.tieWordEmbeddings {
            rules.append(.excludePrefix("language_model.lm_head"))
        }
        var checkpoint = try checkpoint.mapNames(using: CheckpointNameMapping(rules))
        checkpoint.weights = visionModel.sanitize(weights: checkpoint.weights)
        return checkpoint
    }
}

extension GraniteDocling: PreparedInputSplitting {

    /// Keep the tiles whose image tokens fall in the suffix. Each tile is one row of the
    /// pixels, is encoded on its own, and has one run of image tokens, so dropping cached
    /// tiles leaves the rest unchanged. Positions come from the cache offset.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard let image = input.image, image.pixels.ndim == 4,
            let split = ImagePromptSplit.text(
                of: input, droppingFirst: prefixTokenCount, imageCount: image.pixels.dim(0),
                imageTokenId: config.imageTokenId, otherMediaTokenIds: [])
        else { return nil }

        // The frames describe whole pages, and only the router reads them.
        let kept = split.keptImages
        return LMInput(
            text: split.text,
            image: kept.isEmpty
                ? nil : .init(pixels: image.pixels[kept.lowerBound ..< kept.upperBound]))
    }
}

// MARK: - Configuration

/// Configuration for ``GraniteDocling``
///
/// A missing field has the default of mlx-vlm's `granite_docling` configuration. Decoding
/// throws `ModelFactoryError.invalidConfiguration` for sizes that the model cannot use.
public struct GraniteDoclingConfiguration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let hiddenLayers: Int
        public let attentionHeads: Int
        public let kvHeads: Int
        public let vocabularySize: Int
        public let attentionMultiplier: Float
        public let embeddingMultiplier: Float
        public let logitsScaling: Float
        public let residualMultiplier: Float
        public let rmsNormEps: Float
        public let maxPositionEmbeddings: Int
        public let attentionBias: Bool
        public let mlpBias: Bool
        public let tieWordEmbeddings: Bool
        private let _ropeTheta: Float?
        // Transformers 5 stores the RoPE base and scaling in rope_parameters.
        private let ropeParameters: [String: StringOrNumber]?
        private let _ropeScaling: [String: StringOrNumber]?

        public var ropeTheta: Float {
            switch ropeParameters?["rope_theta"] {
            case .float(let theta): theta
            case .int(let theta): Float(theta)
            default: _ropeTheta ?? 10000
            }
        }

        public var ropeScaling: [String: StringOrNumber]? {
            if let ropeParameters, let type = ropeParameters["rope_type"],
                type != .string("default")
            {
                return ropeParameters
            }
            return _ropeScaling
        }

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads"
            case vocabularySize = "vocab_size"
            case attentionMultiplier = "attention_multiplier"
            case embeddingMultiplier = "embedding_multiplier"
            case logitsScaling = "logits_scaling"
            case residualMultiplier = "residual_multiplier"
            case rmsNormEps = "rms_norm_eps"
            case maxPositionEmbeddings = "max_position_embeddings"
            case attentionBias = "attention_bias"
            case mlpBias = "mlp_bias"
            case tieWordEmbeddings = "tie_word_embeddings"
            case _ropeTheta = "rope_theta"
            case ropeParameters = "rope_parameters"
            case _ropeScaling = "rope_scaling"
        }

        /// The defaults of mlx-vlm's configuration.
        init() {
            hiddenSize = 1024
            intermediateSize = 2048
            hiddenLayers = 28
            attentionHeads = 16
            kvHeads = 4
            vocabularySize = 133800
            attentionMultiplier = 0.015625
            embeddingMultiplier = 12
            logitsScaling = 4
            residualMultiplier = 0.263
            rmsNormEps = 1e-5
            maxPositionEmbeddings = 32768
            attentionBias = false
            mlpBias = false
            tieWordEmbeddings = true
            _ropeTheta = nil
            ropeParameters = nil
            _ropeScaling = nil
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let defaults = Self()
            hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? defaults.hiddenSize
            intermediateSize =
                try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
                ?? defaults.intermediateSize
            hiddenLayers =
                try c.decodeIfPresent(Int.self, forKey: .hiddenLayers)
                ?? defaults.hiddenLayers
            attentionHeads =
                try c.decodeIfPresent(Int.self, forKey: .attentionHeads)
                ?? defaults.attentionHeads
            // A missing key is 4, as in mlx-vlm. A null is the attention head count.
            kvHeads =
                c.contains(.kvHeads)
                ? try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
                : defaults.kvHeads
            vocabularySize =
                try c.decodeIfPresent(Int.self, forKey: .vocabularySize)
                ?? defaults.vocabularySize
            attentionMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .attentionMultiplier)
                ?? defaults.attentionMultiplier
            embeddingMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .embeddingMultiplier)
                ?? defaults.embeddingMultiplier
            logitsScaling =
                try c.decodeIfPresent(Float.self, forKey: .logitsScaling)
                ?? defaults.logitsScaling
            residualMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .residualMultiplier)
                ?? defaults.residualMultiplier
            rmsNormEps =
                try c.decodeIfPresent(Float.self, forKey: .rmsNormEps)
                ?? defaults.rmsNormEps
            maxPositionEmbeddings =
                try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
                ?? defaults.maxPositionEmbeddings
            attentionBias =
                try c.decodeIfPresent(Bool.self, forKey: .attentionBias)
                ?? defaults.attentionBias
            mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? defaults.mlpBias
            tieWordEmbeddings =
                try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
                ?? defaults.tieWordEmbeddings
            _ropeTheta = try c.decodeIfPresent(Float.self, forKey: ._ropeTheta)
            ropeParameters = try c.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters)
            _ropeScaling = try c.decodeIfPresent(
                [String: StringOrNumber].self, forKey: ._ropeScaling)

            // The attention reshapes to heads and repeats the key-value heads.
            guard hiddenSize > 0, intermediateSize > 0, hiddenLayers > 0, vocabularySize > 0,
                attentionHeads > 0, kvHeads > 0, hiddenSize.isMultiple(of: attentionHeads),
                attentionHeads.isMultiple(of: kvHeads),
                (hiddenSize / attentionHeads).isMultiple(of: 2)
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Granite Docling text sizes must be positive, the heads must divide hidden_size into even parts, and num_key_value_heads must divide num_attention_heads."
                )
            }
        }
    }

    public struct VisionConfiguration: Codable, Sendable {
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let hiddenLayers: Int
        public let attentionHeads: Int
        public let numChannels: Int
        /// Tile size in pixels.
        public let imageSize: Int
        public let patchSize: Int
        public let layerNormEps: Float
        /// Text hidden size that the connector projects to.
        public let outHiddenSize: Int
        /// Pixel shuffle factor of the coarse connector path.
        public let scaleFactor: Int
        /// Encoder layers (0-based) whose outputs become DeepStack features.
        public let deepStackVisualIndexes: [Int]
        /// Build the fine path, which uses half of `scaleFactor`.
        public let useFineRoute: Bool

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case numChannels = "num_channels"
            case imageSize = "image_size"
            case patchSize = "patch_size"
            case layerNormEps = "layer_norm_eps"
            case outHiddenSize = "out_hidden_size"
            case scaleFactor = "scale_factor"
            case deepStackVisualIndexes = "deepstack_visual_indexes"
            case useFineRoute = "use_fine_route"
        }

        /// The defaults of mlx-vlm's configuration.
        init() {
            hiddenSize = 768
            intermediateSize = 3072
            hiddenLayers = 12
            attentionHeads = 12
            numChannels = 3
            imageSize = 512
            patchSize = 16
            layerNormEps = 1e-6
            outHiddenSize = 1024
            scaleFactor = 4
            deepStackVisualIndexes = [3, 7, 10]
            useFineRoute = true
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let defaults = Self()
            hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? defaults.hiddenSize
            intermediateSize =
                try c.decodeIfPresent(Int.self, forKey: .intermediateSize)
                ?? defaults.intermediateSize
            hiddenLayers =
                try c.decodeIfPresent(Int.self, forKey: .hiddenLayers)
                ?? defaults.hiddenLayers
            attentionHeads =
                try c.decodeIfPresent(Int.self, forKey: .attentionHeads)
                ?? defaults.attentionHeads
            numChannels =
                try c.decodeIfPresent(Int.self, forKey: .numChannels)
                ?? defaults.numChannels
            imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? defaults.imageSize
            patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? defaults.patchSize
            layerNormEps =
                try c.decodeIfPresent(Float.self, forKey: .layerNormEps)
                ?? defaults.layerNormEps
            outHiddenSize =
                try c.decodeIfPresent(Int.self, forKey: .outHiddenSize)
                ?? defaults.outHiddenSize
            scaleFactor =
                try c.decodeIfPresent(Int.self, forKey: .scaleFactor)
                ?? defaults.scaleFactor
            deepStackVisualIndexes =
                try c.decodeIfPresent([Int].self, forKey: .deepStackVisualIndexes)
                ?? defaults.deepStackVisualIndexes
            useFineRoute =
                try c.decodeIfPresent(Bool.self, forKey: .useFineRoute)
                ?? defaults.useFineRoute

            guard hiddenSize > 0, intermediateSize > 0, hiddenLayers > 0, numChannels > 0,
                attentionHeads > 0, hiddenSize.isMultiple(of: attentionHeads)
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Granite Docling vision sizes must be positive, and num_attention_heads must divide hidden_size."
                )
            }
            // The pixel shuffle divides the patch grid by scale_factor, and by half of it
            // on the fine path. The fixed positions need four equal parts of out_hidden_size.
            guard patchSize > 0, imageSize > 0, imageSize.isMultiple(of: patchSize),
                scaleFactor > 0, (imageSize / patchSize).isMultiple(of: scaleFactor),
                !useFineRoute || scaleFactor.isMultiple(of: 2),
                outHiddenSize > 0, outHiddenSize.isMultiple(of: 4)
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Granite Docling needs a patch grid that scale_factor divides, an even scale_factor for the fine path, and an out_hidden_size divisible by 4."
                )
            }
            guard !deepStackVisualIndexes.isEmpty,
                deepStackVisualIndexes.allSatisfy({ (0 ..< hiddenLayers).contains($0) })
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "deepstack_visual_indexes must name at least one of the \(hiddenLayers) vision layers."
                )
            }
        }
    }

    public let textConfiguration: TextConfiguration
    public let visionConfiguration: VisionConfiguration
    public let imageTokenId: Int
    /// `nil` when the checkpoint has no density router.
    public let densityRouterHiddenSize: Int?
    /// Router probability from which a page takes the fine path.
    public let densityRouterThreshold: Float

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case imageTokenId = "image_token_id"
        case densityRouterHiddenSize = "density_router_hidden_size"
        case densityRouterThreshold = "density_router_threshold"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textConfiguration =
            try c.decodeIfPresent(TextConfiguration.self, forKey: .textConfiguration)
            ?? TextConfiguration()
        visionConfiguration =
            try c.decodeIfPresent(VisionConfiguration.self, forKey: .visionConfiguration)
            ?? VisionConfiguration()
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 100337
        densityRouterHiddenSize = try c.decodeIfPresent(
            Int.self, forKey: .densityRouterHiddenSize)
        densityRouterThreshold =
            try c.decodeIfPresent(Float.self, forKey: .densityRouterThreshold) ?? 0.4

        guard visionConfiguration.outHiddenSize == textConfiguration.hiddenSize else {
            throw ModelFactoryError.invalidConfiguration(
                "vision_config.out_hidden_size (\(visionConfiguration.outHiddenSize)) must equal text_config.hidden_size (\(textConfiguration.hiddenSize))."
            )
        }
        if let densityRouterHiddenSize {
            guard densityRouterHiddenSize > 0, visionConfiguration.useFineRoute else {
                throw ModelFactoryError.invalidConfiguration(
                    "The density router selects the fine connector path; it needs a positive density_router_hidden_size and vision_config.use_fine_route=true."
                )
            }
        }
    }
}

/// Configuration for ``GraniteDoclingProcessor``
///
/// A missing field has the default of mlx-vlm's `GraniteDoclingImageProcessor`. Decoding
/// throws `ModelFactoryError.invalidConfiguration` for values that the processor cannot use.
public struct GraniteDoclingProcessorConfiguration: Codable, Sendable {

    public struct Size: Codable, Sendable {
        public let height: Int
        public let width: Int
    }

    public struct ImageProcessor: Codable, Sendable {
        public let imageMean: [CGFloat]
        public let imageStd: [CGFloat]
        public let size: Size
        public let cropToPatches: Bool
        public let minPatches: Int
        public let maxPatches: Int
        public let denseMaxPatches: Int
        public let denseMaxScale: Double
        public let denseMinAspect: Double
        public let denseMaxAspect: Double
        public let fineRoute: Bool

        enum CodingKeys: String, CodingKey {
            case imageMean = "image_mean"
            case imageStd = "image_std"
            case size
            case cropToPatches = "crop_to_patches"
            case minPatches = "min_patches"
            case maxPatches = "max_patches"
            case denseMaxPatches = "dense_max_patches"
            case denseMaxScale = "dense_max_scale"
            case denseMinAspect = "dense_min_aspect"
            case denseMaxAspect = "dense_max_aspect"
            case fineRoute = "fine_route"
        }

        /// The defaults of mlx-vlm's configuration.
        init() {
            // The CLIP mean and standard deviation.
            imageMean = [0.48145466, 0.4578275, 0.40821073]
            imageStd = [0.26862954, 0.26130258, 0.27577711]
            size = Size(height: 512, width: 512)
            cropToPatches = true
            minPatches = 1
            maxPatches = 32
            denseMaxPatches = 0
            denseMaxScale = 0
            denseMinAspect = 0
            denseMaxAspect = 0
            fineRoute = false
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let defaults = Self()
            imageMean =
                try c.decodeIfPresent([CGFloat].self, forKey: .imageMean)
                ?? defaults.imageMean
            imageStd = try c.decodeIfPresent([CGFloat].self, forKey: .imageStd) ?? defaults.imageStd
            size = try c.decodeIfPresent(Size.self, forKey: .size) ?? defaults.size
            cropToPatches =
                try c.decodeIfPresent(Bool.self, forKey: .cropToPatches)
                ?? defaults.cropToPatches
            minPatches = try c.decodeIfPresent(Int.self, forKey: .minPatches) ?? defaults.minPatches
            maxPatches = try c.decodeIfPresent(Int.self, forKey: .maxPatches) ?? defaults.maxPatches
            denseMaxPatches =
                try c.decodeIfPresent(Int.self, forKey: .denseMaxPatches)
                ?? defaults.denseMaxPatches
            denseMaxScale =
                try c.decodeIfPresent(Double.self, forKey: .denseMaxScale)
                ?? defaults.denseMaxScale
            denseMinAspect =
                try c.decodeIfPresent(Double.self, forKey: .denseMinAspect)
                ?? defaults.denseMinAspect
            denseMaxAspect =
                try c.decodeIfPresent(Double.self, forKey: .denseMaxAspect)
                ?? defaults.denseMaxAspect
            fineRoute = try c.decodeIfPresent(Bool.self, forKey: .fineRoute) ?? defaults.fineRoute

            guard imageMean.count == 3, imageStd.count == 3 else {
                throw ModelFactoryError.invalidConfiguration(
                    "image_mean and image_std must have three values.")
            }
            guard size.height > 0, size.width > 0, minPatches >= 1, maxPatches >= minPatches,
                denseMaxPatches <= 0 || denseMaxPatches >= minPatches
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "The tile size must be positive, and max_patches and dense_max_patches must not be less than min_patches."
                )
            }
        }
    }

    public let imageProcessor: ImageProcessor
    /// Image tokens for each tile on the coarse path.
    public let imageSequenceLength: Int
    /// `false` when the checkpoint has no fine connector path. ``VLMModelFactory`` copies
    /// this from `vision_config.use_fine_route` in the model's `config.json`.
    public let useFineRoute: Bool

    public var imageToken: String { "<image>" }

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageProcessor.imageMean[0], imageProcessor.imageMean[1], imageProcessor.imageMean[2])
    }
    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageProcessor.imageStd[0], imageProcessor.imageStd[1], imageProcessor.imageStd[2])
    }

    enum CodingKeys: String, CodingKey {
        case imageProcessor = "image_processor"
        case imageSequenceLength = "image_seq_len"
        case useFineRoute = "use_fine_route"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        imageProcessor =
            try c.decodeIfPresent(ImageProcessor.self, forKey: .imageProcessor)
            ?? ImageProcessor()
        imageSequenceLength = try c.decodeIfPresent(Int.self, forKey: .imageSequenceLength) ?? 64
        useFineRoute = try c.decodeIfPresent(Bool.self, forKey: .useFineRoute) ?? true
        guard imageSequenceLength > 0 else {
            throw ModelFactoryError.invalidConfiguration("image_seq_len must be positive.")
        }
    }

    /// The processor configuration with `use_fine_route` from the model's `config.json`,
    /// so the processor can reject a route that the checkpoint does not have.
    static func resolvedConfiguration(_ data: Data, modelConfiguration: Data) throws -> Data {
        guard
            var settings = try JSONSerialization.jsonObject(with: data, options: .json5Allowed)
                as? [String: Any],
            let model = try JSONSerialization.jsonObject(
                with: modelConfiguration, options: .json5Allowed) as? [String: Any]
        else { return data }
        let vision = model["vision_config"] as? [String: Any]
        settings["use_fine_route"] = vision?["use_fine_route"] as? Bool ?? true
        return try JSONSerialization.data(withJSONObject: settings)
    }
}

// MARK: - Message Generator

/// Message Generator for Granite Docling: the page images come before the prompt text.
public struct GraniteDoclingMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var dictionary: MLXLMCommon.Message = [
            "role": message.role.rawValue,
            "content": contentParts(for: message, layout: .imagesThenText),
        ]
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }
}
