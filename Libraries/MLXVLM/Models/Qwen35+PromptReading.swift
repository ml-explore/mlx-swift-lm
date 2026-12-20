// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// How the full-attention layers of ``Qwen35`` read a prompt.
package enum Qwen35PromptAttention: Sendable, Equatable {
    /// Each position reads itself and the positions before it, as in generation.
    case causal
    /// Each position reads the whole prompt. The linear-attention layers stay causal.
    case bidirectional
}

/// Input embeddings, image features in place, and their M-RoPE positions.
package struct Qwen35Prompt {
    /// `[1, L, hidden]`
    package var embeddings: MLXArray
    /// `[3, 1, L]`
    package var positions: MLXArray

    package var count: Int { embeddings.dim(1) }
}

/// The work a read of a prompt prefix leaves for the reads that continue it.
///
/// A causal read shares every layer. A bidirectional read shares only the layers before
/// the first full-attention layer: from there on, each prefix position reads the suffix.
/// It holds a layer's activations or every layer's keys, so it is never copied: the reads
/// that continue it borrow it, and it is freed with its last owner.
package struct Qwen35PromptState: ~Copyable {
    fileprivate let attention: Qwen35PromptAttention
    /// The layers before this one have read the prefix.
    fileprivate let layer: Int
    /// The residual stream entering `layer`, when `layer` is not past the last layer.
    fileprivate var hidden = [MLXArray]()
    fileprivate var positions = [MLXArray]()
    fileprivate var keys = [Int: (MLXArray, MLXArray)]()
    fileprivate var linear = [Int: (MLXArray?, MLXArray?)]()

    /// The prefix positions read.
    package let count: Int
    /// The M-RoPE position of the first token after the prefix.
    package let nextPosition: Int
}

/// One run over the layers: the last position, the residuals asked for, and the prefix state
/// when one was kept.
private struct Qwen35Run: ~Copyable {
    var last: MLXArray
    var residuals: [MLXArray]
    var kept: Qwen35PromptState?
}

/// What a read keeps of the forward pass, at the last position.
package struct Qwen35PromptReading {
    /// The final-normed hidden state, `[hidden]`.
    package var hidden: MLXArray
    /// The residual stream entering each requested layer, `[layers, hidden]`.
    package var residuals: MLXArray?
}

extension Qwen35 {
    /// The vision tower's features for processed images, one row per merged patch.
    package func imageFeatures(pixels: MLXArray, frames: [THW]) throws -> MLXArray {
        let vision = try vision()
        return vision(pixels.asType(vision.patchEmbed.proj.weight.dtype), gridTHW: frames).0
    }

    /// The prompt for `tokens`, with `imageFeatures` in place of the image pad tokens, in
    /// order. `frames` gives the images' patch grids, for their M-RoPE positions. Tokens that
    /// continue a `prefix` are text, and their positions follow it.
    package func prompt(
        tokens: [Int], imageFeatures: MLXArray? = nil, frames: [THW] = [],
        continuing prefix: borrowing Qwen35PromptState? = nil
    ) throws -> Qwen35Prompt {
        let ids = MLXArray(tokens.map { Int32($0) }).reshaped(1, tokens.count)
        let embeddings = embeddingRows(ids)
        switch prefix {
        case .some(let prefix):
            return Qwen35Prompt(
                embeddings: embeddings,
                positions: Self.positions(tokens.count, from: prefix.nextPosition))
        case .none:
            break
        }
        guard let imageFeatures, !frames.isEmpty else {
            return Qwen35Prompt(embeddings: embeddings, positions: Self.positions(tokens.count))
        }
        let (merged, _) = try Qwen3VL.mergeInputIdsWithImageFeatures(
            imageFeatures: imageFeatures.asType(embeddings.dtype), inputEmbeds: embeddings,
            inputIds: ids, imageTokenIndex: config.imageTokenId,
            videoTokenIndex: config.videoTokenId)
        let positions = Qwen3VLLanguage.getRopeIndex(
            inputIds: ids, imageGridTHW: frames, videoGridTHW: nil,
            spatialMergeSize: config.visionConfiguration.spatialMergeSize,
            imageTokenId: config.imageTokenId, videoTokenId: config.videoTokenId,
            visionStartTokenId: config.visionStartTokenId
        ).0
        return Qwen35Prompt(embeddings: merged, positions: positions)
    }

    /// Read a prompt prefix once, for the reads that continue it.
    package func readPrefix(
        _ prompt: Qwen35Prompt, attention: Qwen35PromptAttention, chunkSize: Int
    ) throws -> Qwen35PromptState {
        let layers = languageModel.model.layers
        let shared =
            attention == .causal
            ? layers.count : layers.firstIndex { !$0.isLinear } ?? layers.count
        let run = try run(
            prompt, attention: attention, chunkSize: chunkSize, residualLayers: [],
            prefix: nil, keepingLayers: shared)
        return run.kept!
    }

    /// Read `prompt` whole, one layer at a time, and keep its last position.
    ///
    /// Each layer runs over chunks of at most `chunkSize` positions, so one chunk's
    /// activations and one layer's keys and values are all a read holds beyond the residual
    /// stream. A bidirectional read needs every position's keys before any query, so it
    /// cannot stream through a cache in chunks the way a causal prefill does.
    ///
    /// - Parameters:
    ///   - residualLayers: Layers whose input, the residual stream entering them, the reading
    ///     keeps at the last position.
    ///   - prefix: A prefix this prompt continues, read with the same attention.
    package func read(
        _ prompt: Qwen35Prompt, attention: Qwen35PromptAttention, chunkSize: Int,
        residualLayers: [Int] = [], continuing prefix: borrowing Qwen35PromptState? = nil
    ) throws -> Qwen35PromptReading {
        switch prefix {
        case .some(let prefix): precondition(prefix.attention == attention)
        case .none: break
        }
        let run = try run(
            prompt, attention: attention, chunkSize: chunkSize, residualLayers: residualLayers,
            prefix: prefix, keepingLayers: nil)
        return Qwen35PromptReading(
            hidden: languageModel.model.norm(run.last.reshaped(1, 1, -1)).reshaped(-1),
            residuals: run.residuals.isEmpty ? nil : stacked(run.residuals))
    }

    /// Logits of the vocabulary entries `ids` for a final hidden state `[hidden]`, in float32.
    ///
    /// The head runs in float32, as vLLM's `head_dtype` override runs it: bfloat16 logits
    /// near 20 are rounded to steps of 1/8.
    package func logits(_ hidden: MLXArray, ids: [Int]) -> MLXArray {
        let indices = MLXArray(ids.map { Int32($0) })
        let rows: MLXArray
        if let lmHead = languageModel.lmHead {
            if let head = lmHead as? QuantizedLinear {
                let selected = QuantizedLinear(
                    weight: head.weight[indices], bias: head.bias?[indices],
                    scales: head.scales[indices], biases: head.biases?[indices],
                    groupSize: head.groupSize, bits: head.bits, mode: head.mode,
                    globalScale: head.globalScale)
                return selected(hidden.asType(.float32).reshaped(1, -1)).reshaped(-1)
            }
            rows = lmHead.weight.take(indices, axis: 0)
        } else {
            // Tied embeddings: only the rows read are scored.
            rows = embeddingRows(indices)
        }
        return matmul(rows.asType(.float32), hidden.asType(.float32))
    }

    private static func positions(_ count: Int, from start: Int = 0) -> MLXArray {
        broadcast(
            MLXArray(Int32(start) ..< Int32(start + count)).reshaped(1, 1, -1), to: [3, 1, count])
    }

    /// The layers of a read, in order. With `keepingLayers`, it runs only those layers and
    /// keeps their work as a prefix state.
    private func run(
        _ prompt: Qwen35Prompt, attention: Qwen35PromptAttention, chunkSize: Int,
        residualLayers: [Int], prefix: borrowing Qwen35PromptState?, keepingLayers: Int?
    ) throws -> Qwen35Run {
        let layers = languageModel.model.layers
        let size = max(1, chunkSize)
        let ranges = stride(from: 0, to: prompt.count, by: size).map {
            $0 ..< min($0 + size, prompt.count)
        }
        var hidden = ranges.map { prompt.embeddings[0..., $0, 0...] }
        var positions = ranges.map { prompt.positions[0..., 0..., $0] }
        var residuals = [MLXArray]()
        var keys = [Int: (MLXArray, MLXArray)]()
        var linear = [Int: (MLXArray?, MLXArray?)]()
        // The prefix's work, borrowed: its arrays are shared, not copied.
        var continuedLayers = 0
        var before = (hidden: [MLXArray](), positions: [MLXArray]())
        var prefixKeys = [Int: (MLXArray, MLXArray)]()
        var prefixLinear = [Int: (MLXArray?, MLXArray?)]()
        switch prefix {
        case .some(let prefix):
            continuedLayers = prefix.layer
            before = (prefix.hidden, prefix.positions)
            prefixKeys = prefix.keys
            prefixLinear = prefix.linear
        case .none:
            break
        }

        for (index, layer) in layers.prefix(keepingLayers ?? layers.count).enumerated() {
            try Task.checkCancellation()
            let continued = index < continuedLayers
            if index == continuedLayers, !before.hidden.isEmpty {
                // Keep a short question and its prefix in one pass through the remaining layers.
                if before.hidden.count == 1, hidden.count == 1,
                    before.hidden[0].dim(1) + hidden[0].dim(1) <= size
                {
                    hidden = [concatenated([before.hidden[0], hidden[0]], axis: 1)]
                    positions = [concatenated([before.positions[0], positions[0]], axis: 2)]
                } else {
                    hidden = before.hidden + hidden
                    positions = before.positions + positions
                }
            }
            // Overlap dispatch with the preceding layer only for small reads.
            let pipeline = hidden.count == 1 && hidden[0].dim(1) <= 512
            let previous = pipeline ? hidden[0] : nil
            if residualLayers.contains(index) {
                // A slice would keep the whole chunk alive until calibration.
                let row = hidden.last![0].take(MLXArray(Int32(-1)), axis: 0)
                asyncEval(row)
                residuals.append(row)
            }
            if layer.isLinear {
                let cache = MambaCache()
                if continued, let saved = prefixLinear[index] {
                    (cache[0], cache[1]) = saved
                }
                for i in hidden.indices {
                    try Task.checkCancellation()
                    let out = layer.forward(
                        hidden[i], attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil,
                        checkpointAfter: nil, allowCompiledDecode: false)
                    if pipeline {
                        asyncEval(out, cache.state)
                    } else {
                        eval(out, cache.state)
                    }
                    hidden[i] = out
                }
                if keepingLayers != nil { linear[index] = (cache[0], cache[1]) }
            } else {
                let (out, layerKeys, layerValues) = try fullAttention(
                    layer, hidden: hidden, positions: positions, attention: attention,
                    prefix: continued ? prefixKeys[index] : nil, pipeline: pipeline,
                    lastOnly: keepingLayers == nil && index == layers.count - 1)
                hidden = out
                if keepingLayers != nil { keys[index] = (layerKeys, layerValues) }
            }
            if let previous { eval(previous) }
        }
        eval(hidden)
        let last = Self.lastRow(hidden)
        guard let keepingLayers else {
            return Qwen35Run(last: last, residuals: residuals, kept: nil)
        }
        let kept = Qwen35PromptState(
            attention: attention, layer: keepingLayers,
            hidden: keepingLayers < layers.count ? hidden : [],
            positions: keepingLayers < layers.count ? positions : [],
            keys: keys, linear: linear, count: prompt.count,
            nextPosition: prompt.positions.max().item(Int.self) + 1)
        return Qwen35Run(last: last, residuals: residuals, kept: kept)
    }

    /// Upper bound for an unfused attention score matrix.
    private static let scoreBudget = 128 << 20

    private static func lastRow(_ chunks: [MLXArray]) -> MLXArray {
        let chunk = chunks[chunks.count - 1]
        return chunk[0, chunk.dim(1) - 1]
    }

    /// One full-attention layer over every chunk: all keys and values first, then each
    /// chunk's queries against them.
    private func fullAttention(
        _ layer: Qwen35Language.DecoderLayer, hidden: [MLXArray], positions: [MLXArray],
        attention: Qwen35PromptAttention, prefix: (MLXArray, MLXArray)?, pipeline: Bool,
        lastOnly: Bool
    ) throws -> (hidden: [MLXArray], keys: MLXArray, values: MLXArray) {
        let attn = layer.selfAttn!
        var keyParts = prefix.map { [$0.0] } ?? []
        var valueParts = prefix.map { [$0.1] } ?? []
        for (chunk, position) in zip(hidden, positions) {
            try Task.checkCancellation()
            let x = layer.inputLayerNorm(chunk)
            let length = x.dim(1)
            let keys = attn.kNorm(attn.kProj(x).reshaped(1, length, attn.numKeyValueHeads, -1))
                .transposed(0, 2, 1, 3)
            let values = attn.vProj(x).reshaped(1, length, attn.numKeyValueHeads, -1)
                .transposed(0, 2, 1, 3)
            let (cos, sin) = attn.rotaryEmbedding(x: values, positionIds: position)
            let rotated = Self.rotated(keys, cos: cos, sin: sin)
            // Overlap two key/value projections. Keep the larger query chunks serial.
            if hidden.count > 1 {
                asyncEval(rotated, values)
                if let previousKeys = keyParts.last, let previousValues = valueParts.last {
                    eval(previousKeys, previousValues)
                }
            }
            keyParts.append(rotated)
            valueParts.append(values)
        }
        let keys = keyParts.count == 1 ? keyParts[0] : concatenated(keyParts, axis: 2)
        let values = valueParts.count == 1 ? valueParts[0] : concatenated(valueParts, axis: 2)

        if keyParts.count > 1 { eval(keys, values) }

        var out = [MLXArray]()
        var end = prefix?.0.dim(2) ?? 0
        for (index, (chunk, position)) in zip(hidden, positions).enumerated() {
            try Task.checkCancellation()
            end += chunk.dim(1)
            if lastOnly && index < hidden.count - 1 { continue }
            let rows = lastOnly ? chunk[0..., (chunk.dim(1) - 1)..., 0...] : chunk
            let rowPositions = lastOnly ? position[0..., 0..., (position.dim(2) - 1)...] : position
            let x = layer.inputLayerNorm(rows)
            let length = x.dim(1)
            let split = attn.qProj(x).reshaped(1, length, attn.numAttentionHeads, -1)
                .split(parts: 2, axis: -1)
            let queries = attn.qNorm(split[0]).transposed(0, 2, 1, 3)
            let gate = split[1].reshaped(1, length, -1)
            let (cos, sin) = attn.rotaryEmbedding(x: queries, positionIds: rowPositions)

            let rotated = Self.rotated(queries, cos: cos, sin: sin)
            let visible = attention == .bidirectional ? keys.dim(2) : end
            let attended = Self.attention(
                rotated, keys: keys, values: values, visible: visible, scale: attn.scale,
                causal: attention == .causal)
            let h = rows + attn.mergeHeadsAndProject(attention: attended, gate: gate)
            let next =
                h + layer.mlpForward(layer.postAttentionLayerNorm(h), allowCompiledDecode: false)
            if pipeline {
                asyncEval(next)
            } else {
                eval(next)
            }
            out.append(next)
        }
        return (out, keys, values)
    }

    /// Attention of `queries` over the first `visible` keys; a causal read aligns the
    /// queries to the last of them.
    ///
    /// Large bfloat16 reads use fused attention. Split other large score matrices by query
    /// rows, keeping the full visible range of keys for each row.
    static func attention(
        _ queries: MLXArray, keys: MLXArray, values: MLXArray, visible: Int, scale: Float,
        causal: Bool, scoreBudget: Int = scoreBudget
    ) -> MLXArray {
        let length = queries.dim(2)
        func attend(_ queries: MLXArray, visible: Int, forceFused: Bool = false) -> MLXArray {
            MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: visible == keys.dim(2) ? keys : keys[0..., 0..., ..<visible, 0...],
                values: visible == values.dim(2) ? values : values[0..., 0..., ..<visible, 0...],
                scale: scale, mask: causal && queries.dim(2) > 1 ? .causal : .none,
                forceFused: forceFused)
        }
        let rows = max(1, scoreBudget / (visible * queries.dim(1) * queries.itemSize))
        guard rows < length, Device.defaultDevice().deviceType == .gpu else {
            return attend(queries, visible: visible)
        }
        let fused = queries.dim(-1) == 256 && queries.dtype == .bfloat16
        if fused || (rows < 128 && [64, 96, 128, 192, 256].contains(queries.dim(-1))) {
            return attend(queries, visible: visible, forceFused: true)
        }
        // Each block is evaluated before the next, so one score matrix exists at a time.
        return concatenated(
            stride(from: 0, to: length, by: rows).map { start in
                let stop = min(start + rows, length)
                let out = attend(
                    queries[0..., 0..., start ..< stop, 0...],
                    visible: causal ? visible - (length - stop) : visible)
                eval(out)
                return out
            }, axis: 2)
    }

    /// Partial M-RoPE on queries or keys, `[B, heads, L, headDim]`, as
    /// `applyMultimodalRotaryPosEmb` applies it.
    private static func rotated(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let cos = expandedDimensions(cos, axis: 1)
        let sin = expandedDimensions(sin, axis: 1)
        let dimensions = cos.dim(-1)
        let head = x[.ellipsis, ..<dimensions]
        let turned = head * cos + QwenVL.rotateHalf(head) * sin
        guard dimensions < x.dim(-1) else { return turned }
        return concatenated([turned, x[.ellipsis, dimensions...]], axis: -1)
    }
}

extension Qwen3VLProcessorConfiguration {
    package func targetSize(of image: OrientedImage, maxPixels: Int) throws -> (Int, Int) {
        try QwenVL.targetSize(
            height: image.height, width: image.width, factor: patchSize * mergeSize,
            minPixels: minPixels, maxPixels: maxPixels)
    }

    /// Hugging Face's `Qwen2VLImageProcessorFast` on one still image: `smart_resize` within
    /// `minPixels...maxPixels`, torchvision's antialiased bicubic resize of the uint8 image,
    /// rescale and normalize, then the patches the vision tower reads.
    package func patches(of image: OrientedImage, maxPixels: Int) throws -> (
        pixels: MLXArray, frames: THW
    ) {
        let (height, width) = try targetSize(of: image, maxPixels: maxPixels)
        let resized = image.resized(width: width, height: height, filter: .bicubic)
        let mean = MLXArray(imageMean.map { Float($0) })
        let std = MLXArray(imageStd.map { Float($0) })
        let pixels =
            (MLXArray(resized.bytes, [height, width, 3]).asType(.float32) / 255 - mean) / std
        return try QwenVL.patchify(
            images: [pixels.transposed(2, 0, 1)[.newAxis]], mergeSize: mergeSize,
            patchSize: patchSize, temporalPatchSize: temporalPatchSize)
    }
}
