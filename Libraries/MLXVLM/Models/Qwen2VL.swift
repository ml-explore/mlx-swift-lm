// Copyright © 2024 Apple Inc.

// port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/qwen2_vl

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// M-RoPE for the Qwen2-VL language model is a direct port of the Qwen2.5-VL
// implementation added in ml-explore/mlx-swift-lm#239 (`Qwen25VL.swift`); the LM
// spatial-position scheme is identical between the two models. Each ported piece
// below carries a `// #239: Qwen25VL <symbol>` marker. Map:
//   positionIdsKey/ropeDeltasKey ............ Qwen25VL.swift:13-14
//   Attention mropeSectionRaw/_invFreq ...... :54,58 ; mropeCosSin :108 ; branch :144
//   DecoderLayer/Qwen2Model positionIds ..... :208 / :240
//   LanguageModel state + decode delta ...... :279-316
//   getRopeIndex ............................ :1027-1182
//   inputEmbeddings/prepare/callAsFunction .. :941 / :982 / :1184
//
// Per-call decoder state is plumbed through `LMOutput.State` rather than stored as
// instance vars, so the model stays a pure function and one instance can serve many
// concurrent sessions without their MROPE state colliding.  // #239: Qwen25VL:13-14
private let positionIdsKey = LMOutput.Key<MLXArray>("qwen2vl.positionIds")
private let ropeDeltasKey = LMOutput.Key<MLXArray>("qwen2vl.ropeDeltas")

// MARK: - Language

private enum Language {

    /// Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors
    static private func applyMultimodalRotaryPositionEmbedding(
        q: MLXArray, k: MLXArray, cos: MLXArray, sin: MLXArray,
        positionIds: MLXArray, mropeSection: [Int]
    ) -> (MLXArray, MLXArray) {
        var cos = cos[positionIds]
        var sin = sin[positionIds]

        cos =
            concatenated(
                // [m[i % 3] for i, m in enumerate(mx.split(cos, mrope_section, axis=-1))]
                split(cos, indices: mropeSection, axis: -1).enumerated().map { i, m in m[i % 3] },
                axis: -1
            )[0..., .newAxis, 0..., 0...]

        sin =
            concatenated(
                split(sin, indices: mropeSection, axis: -1).enumerated().map { i, m in m[i % 3] },
                axis: -1
            )[0..., .newAxis, 0..., 0...]

        // Apply rotary embedding
        let qEmbed = (q * cos) + (QwenVL.rotateHalf(q) * sin)
        let kEmbed = (k * cos) + (QwenVL.rotateHalf(k) * sin)
        return (qEmbed, kEmbed)
    }

    fileprivate class Attention: Module {

        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let scale: Float
        let mropeSection: [Int]  // cumulative section indices (for half-dim split)
        let mropeSectionRaw: [Int]  // raw section sizes [16, 24, 24] (for full-dim split)
        // Leading underscore makes Module's weight loader skip this property —
        // invFreq is computed from ropeTheta+headDim, not a trained weight.
        private let _invFreq: MLXArray

        @ModuleInfo(key: "q_proj") var wq: Linear
        @ModuleInfo(key: "k_proj") var wk: Linear
        @ModuleInfo(key: "v_proj") var wv: Linear
        @ModuleInfo(key: "o_proj") var wo: Linear

        @ModuleInfo(key: "rotary_emb") var rotaryEmbedding: RoPE

        public init(_ args: Qwen2VLConfiguration.TextConfiguration) {
            let dim = args.hiddenSize
            self.heads = args.attentionHeads
            self.kvHeads = args.kvHeads
            self.headDim = dim / heads
            self.scale = pow(Float(headDim), -0.5)

            self._wq.wrappedValue = Linear(dim, heads * headDim, bias: true)
            self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: true)
            self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: true)
            self._wo.wrappedValue = Linear(heads * headDim, dim, bias: false)

            if let v = args.ropeScaling?["mrope_section"], let array = v.asInts() {
                // Raw sections e.g. [16, 24, 24] — used for splitting full-dim cos/sin
                self.mropeSectionRaw = array
                // mrope_section = np.cumsum(mrope_section * 2)[:-1].tolist()
                self.mropeSection = sequence(state: (0, array.makeIterator())) { state in
                    if let v = state.1.next() {
                        // note the *2
                        state.0 += v * 2
                        return state.0
                    } else {
                        return nil
                    }
                }.dropLast()
            } else {
                fatalError("rope_scaling['mrope_section'] must be an array of integers")
            }

            // Compute inv_freq for MROPE (same formula as Python)
            // inv_freq = 1.0 / (theta ^ (arange(0, dim, 2) / dim))
            let freqIndices = MLXArray(stride(from: 0, to: headDim, by: 2)).asType(.float32)
            let base = MLXArray(args.ropeTheta)
            self._invFreq = 1.0 / pow(base, freqIndices / Float(headDim))

            self._rotaryEmbedding.wrappedValue = RoPE(
                dimensions: headDim, traditional: args.ropeTraditional, base: args.ropeTheta)
        }

        /// Compute cos/sin for MROPE from 3D position IDs.
        /// Matches Python apply_mrope: start with temporal, overwrite H/W ranges.
        // #239: Qwen25VL.swift Attention.mropeCosSin (:108)
        private func mropeCosSin(positionIds: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
            // positionIds: [3, batch, seq]
            let invFreqExpanded = _invFreq.reshaped(1, 1, -1, 1)  // [1, 1, dim/2, 1]
            let posExpanded = positionIds[0..., 0..., .newAxis, 0...].asType(.float32)  // [3, batch, 1, seq]
            var freqs = matmul(invFreqExpanded, posExpanded)  // [3, batch, dim/2, seq]
            freqs = freqs.transposed(0, 1, 3, 2)  // [3, batch, seq, dim/2]

            let freqsT = freqs[0]
            var offset = mropeSectionRaw[0]
            for dim in 1 ..< mropeSectionRaw.count {
                let length = mropeSectionRaw[dim]
                freqsT[0..., 0..., offset ..< (offset + length)] =
                    freqs[dim][0..., 0..., offset ..< (offset + length)]
                offset += length
            }

            let emb = concatenated([freqsT, freqsT], axis: -1)
            return (MLX.cos(emb).asType(dtype), MLX.sin(emb).asType(dtype))
        }

        public func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
            positionIds: MLXArray? = nil, ropeOffset: RoPEOffset? = nil
        ) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))

            var queries = wq(x)
            var keys = wk(x)
            var values = wv(x)

            // prepare the queries, keys and values for the attention computation
            queries = queries.reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3)
            keys = keys.reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)
            values = values.reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)

            if let positionIds {
                // MROPE path: compute 3D-aware cos/sin from position IDs
                // #239: Qwen25VL.swift Attention.callAsFunction positionIds branch (:144)
                let (cosValues, sinValues) = mropeCosSin(positionIds: positionIds, dtype: x.dtype)
                let cos = cosValues[0..., .newAxis, 0..., 0...]
                let sin = sinValues[0..., .newAxis, 0..., 0...]
                queries = (queries * cos) + (QwenVL.rotateHalf(queries) * sin)
                keys = (keys * cos) + (QwenVL.rotateHalf(keys) * sin)
            } else {
                // Sequential RoPE: text, and decode steps (see `decodeRopeOffset`)
                let offset = ropeOffset ?? cache?.ropeOffset
                queries = applyRotaryPosition(rotaryEmbedding, to: queries, offset: offset)
                keys = applyRotaryPosition(rotaryEmbedding, to: keys, offset: offset)
            }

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

    fileprivate class MLP: Module, UnaryLayer {

        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "down_proj") var down: Linear
        @ModuleInfo(key: "up_proj") var up: Linear

        public init(dimensions: Int, hiddenDimensions: Int) {
            self._gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
            self._down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
            self._up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        }

        public func callAsFunction(_ x: MLXArray) -> MLXArray {
            down(swiGLU(gate(x), up(x)))
        }
    }

    fileprivate class Qwen2VLDecoderLayer: Module {

        @ModuleInfo(key: "self_attn") var attention: Attention
        let mlp: MLP

        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

        public init(_ args: Qwen2VLConfiguration.TextConfiguration) {
            self._attention.wrappedValue = Attention(args)
            self.mlp = MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
            self._inputLayerNorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
            self._postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
        }

        public func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
            positionIds: MLXArray? = nil, ropeOffset: RoPEOffset? = nil
        ) -> MLXArray {
            // #239: Qwen25VL.swift Qwen25VLDecoderLayer.callAsFunction (:208) — thread positionIds
            var r = attention(
                inputLayerNorm(x), mask: mask, cache: cache, positionIds: positionIds,
                ropeOffset: ropeOffset)
            let h = x + r
            r = mlp(postAttentionLayerNorm(h))
            let out = h + r
            return out
        }
    }

    fileprivate class Qwen2Model: Module {

        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

        fileprivate let layers: [Qwen2VLDecoderLayer]
        fileprivate let norm: RMSNorm

        public init(_ args: Qwen2VLConfiguration.TextConfiguration) {
            precondition(args.vocabularySize > 0)

            self._embedTokens.wrappedValue = Embedding(
                embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

            self.layers = (0 ..< args.hiddenLayers)
                .map { _ in
                    Qwen2VLDecoderLayer(args)
                }
            self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        }

        public func callAsFunction(
            _ inputs: MLXArray?, cache: [KVCache]? = nil, inputEmbedding: MLXArray? = nil,
            positionIds: MLXArray? = nil, ropeOffset: RoPEOffset? = nil
        ) -> MLXArray {
            var h: MLXArray
            if let inputEmbedding {
                h = inputEmbedding
            } else if let inputs {
                h = embedTokens(inputs)
            } else {
                fatalError("one of inputs or inputEmbedding must be non-nil")
            }

            let mask = createAttentionMask(h: h, cache: cache?.first)

            // #239: Qwen25VL.swift Qwen25Model.callAsFunction (:240) — thread positionIds
            for (i, layer) in layers.enumerated() {
                h = layer(
                    h, mask: mask, cache: cache?[i], positionIds: positionIds,
                    ropeOffset: ropeOffset)
            }

            return norm(h)
        }
    }

    fileprivate class LanguageModel: Module, KVCacheDimensionProvider {
        @ModuleInfo var model: Qwen2Model
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        var kvHeads: [Int]
        var kvCacheStart: KVCacheStart { .deferred }
        /// Decode uses the fused `RoPE` layer, which matches `mropeCosSin` only when it
        /// rotates halves. Traditional RoPE stays on the position-id path.
        private let fusedRopeDecode: Bool

        public init(_ args: Qwen2VLConfiguration.TextConfiguration) {
            self.model = Qwen2Model(args)

            if !args.tieWordEmbeddings {
                _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
            }

            self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
            self.fusedRopeDecode = !args.ropeTraditional
        }

        public func callAsFunction(
            _ inputs: MLXArray?, cache: [KVCache]? = nil,
            state: LMOutput.State?,
            inputEmbedding: MLXArray? = nil,
            positionIds: MLXArray? = nil
        ) -> LMOutput {
            // #239: Qwen25VL.swift LanguageModel.callAsFunction state + decode delta (:279-316)
            var state = state ?? .init()
            var effectivePositionIds = positionIds ?? state[positionIdsKey]
            if state[positionIdsKey] != nil {
                state[positionIdsKey] = nil
            }

            // Decode steps: reconstruct positions from ropeDeltas + cache offset.
            var ropeOffset: RoPEOffset?
            if effectivePositionIds == nil, let ropeDeltas = state[ropeDeltasKey],
                let cache, let input = inputs ?? inputEmbedding
            {
                if fusedRopeDecode {
                    ropeOffset = QwenVL.decodeRopeOffset(
                        cache: cache.last, ropeDeltas: ropeDeltas, batch: input.dim(0))
                }
                if ropeOffset == nil {
                    effectivePositionIds = QwenVL.decodePositionIds(
                        cache: cache.last, ropeDeltas: ropeDeltas, batch: input.dim(0),
                        length: input.dim(1))
                }
            }

            var out = model(
                inputs, cache: cache, inputEmbedding: inputEmbedding,
                positionIds: effectivePositionIds, ropeOffset: ropeOffset)
            if let lmHead {
                out = lmHead(out)
            } else {
                out = model.embedTokens.asLinear(out)
            }
            return LMOutput(logits: out, state: state)
        }
    }

    /// Build 3-D MROPE position IDs (temporal, height, width) from input_ids +
    /// image/video grid sizes, plus the rope deltas used to continue positions
    /// during decode. Port of Qwen2-VL's `get_rope_index`.
    // #239: Qwen25VL.swift getRopeIndex (:1027-1182), verbatim
    static func getRopeIndex(
        inputIds: MLXArray,
        imageGridTHW: [THW]?,
        videoGridTHW: [THW]?,
        spatialMergeSize: Int,
        imageTokenId: Int,
        videoTokenId: Int,
        attentionMask: MLXArray? = nil,
        positionOffset: Int = 0
    ) -> (MLXArray, MLXArray) {

        let (batchSize, seqLength) = (inputIds.dim(0), inputIds.dim(1))

        guard inputIds.ndim > 0, imageGridTHW != nil || videoGridTHW != nil else {
            var positionIds = MLXArray(0 ..< seqLength).asType(.int32)
            positionIds = broadcast(positionIds[.newAxis, 0...], to: [batchSize, seqLength])
            var positionIds3D = broadcast(
                positionIds[.newAxis, 0..., 0...], to: [3, batchSize, seqLength])
            if positionOffset != 0 {
                positionIds3D = positionIds3D + MLXArray(Int32(positionOffset))
            }
            let deltas = MLXArray(Array(repeating: Int32(positionOffset), count: batchSize))
            return (positionIds3D, deltas)
        }

        var positionIds = ones(like: inputIds).asType(.int32)
        positionIds = broadcast(positionIds[.newAxis, 0..., 0...], to: [3, batchSize, seqLength])

        var mropePositionDeltas: [Int] = []
        let mask = attentionMask ?? ones(like: inputIds)
        var imageIndex = 0
        var videoIndex = 0

        for batchIdx in 0 ..< batchSize {
            var batchInputIds = inputIds[batchIdx, 0...]
            batchInputIds = `where`(
                mask[batchIdx, 0...] .== 1, batchInputIds, zeros(like: batchInputIds))

            let imageNums = ((batchInputIds .== MLXArray(imageTokenId)).asType(.int32).sum()).item(
                Int.self)
            let videoNums = ((batchInputIds .== MLXArray(videoTokenId)).asType(.int32).sum()).item(
                Int.self)

            let inputTokens = batchInputIds.asArray(Int32.self).map { Int($0) }
            var llmPosIdsList: [MLXArray] = []

            var st = 0
            var remainImages = imageNums
            var remainVideos = videoNums

            for _ in 0 ..< (imageNums + videoNums) {
                let edImage: Int
                if remainImages > 0, let idx = inputTokens[st...].firstIndex(of: imageTokenId) {
                    edImage = idx
                } else {
                    edImage = inputTokens.count + 1
                }

                let edVideo: Int
                if remainVideos > 0, let idx = inputTokens[st...].firstIndex(of: videoTokenId) {
                    edVideo = idx
                } else {
                    edVideo = inputTokens.count + 1
                }

                guard edImage < inputTokens.count || edVideo < inputTokens.count else { break }

                let (t, h, w, ed): (Int, Int, Int, Int)
                if edImage < edVideo {
                    guard let grid = imageGridTHW, imageIndex < grid.count else { break }
                    (t, h, w) = grid[imageIndex].values
                    imageIndex += 1
                    remainImages -= 1
                    ed = edImage
                } else {
                    guard let grid = videoGridTHW, videoIndex < grid.count else { break }
                    (t, h, w) = grid[videoIndex].values
                    videoIndex += 1
                    remainVideos -= 1
                    ed = edVideo
                }

                let llmGridT = t
                let llmGridH = h / spatialMergeSize
                let llmGridW = w / spatialMergeSize

                let stIdx: Int
                if let lastArray = llmPosIdsList.last {
                    stIdx = lastArray.max().item(Int.self) + 1
                } else {
                    stIdx = 0
                }

                // Text tokens before this visual block
                let textLen = ed - st
                if textLen > 0 {
                    var index = MLXArray(0 ..< textLen).reshaped([1, textLen])
                    index = broadcast(index, to: [3, textLen])
                    index = index + MLXArray(stIdx)
                    llmPosIdsList.append(index)
                }

                // 3D position IDs for visual tokens (temporal, height, width)
                var tIndex = MLXArray(0 ..< llmGridT).reshaped([llmGridT, 1])
                tIndex = broadcast(tIndex, to: [llmGridT, llmGridH * llmGridW])
                tIndex = tIndex.flattened()

                var hIndex = MLXArray(0 ..< llmGridH).reshaped([1, llmGridH, 1])
                hIndex = broadcast(hIndex, to: [llmGridT, llmGridH, llmGridW])
                hIndex = hIndex.flattened()

                var wIndex = MLXArray(0 ..< llmGridW).reshaped([1, 1, llmGridW])
                wIndex = broadcast(wIndex, to: [llmGridT, llmGridH, llmGridW])
                wIndex = wIndex.flattened()

                let visualPosIds = stacked([tIndex, hIndex, wIndex]) + MLXArray(textLen + stIdx)
                llmPosIdsList.append(visualPosIds)

                st = ed + llmGridT * llmGridH * llmGridW
            }

            // Remaining text tokens after last visual block
            if st < inputTokens.count {
                let stIdx: Int
                if let lastArray = llmPosIdsList.last {
                    stIdx = lastArray.max().item(Int.self) + 1
                } else {
                    stIdx = 0
                }

                let textLen = inputTokens.count - st
                var tIndex = MLXArray(0 ..< textLen).reshaped([1, textLen])
                tIndex = broadcast(tIndex, to: [3, textLen])
                llmPosIdsList.append(tIndex + MLXArray(stIdx))
            }

            if !llmPosIdsList.isEmpty {
                var llmPositions = concatenated(llmPosIdsList, axis: 1)  // [3, seq]
                if positionOffset != 0 {
                    llmPositions = llmPositions + MLXArray(Int32(positionOffset))
                }

                let expandedMask = broadcast(
                    mask[batchIdx, 0...][.newAxis, .newAxis, 0...], to: [3, 1, seqLength])
                let expandedPositions = llmPositions[0..., .newAxis, 0...]
                let newPositions = `where`(
                    expandedMask, expandedPositions,
                    positionIds[0..., batchIdx ..< batchIdx + 1, 0...])

                positionIds[0..., batchIdx ..< batchIdx + 1, 0...] = newPositions

                let maxPosId = llmPositions.max().item(Int.self)
                mropePositionDeltas.append(maxPosId + 1 - inputTokens.count)
            }
        }

        let deltas: MLXArray
        if mropePositionDeltas.isEmpty {
            deltas = MLXArray.zeros([batchSize], dtype: .int32)
        } else {
            deltas = MLXArray(mropePositionDeltas.map { Int32($0) })
        }
        return (positionIds, deltas)
    }
}

// MARK: - Vision

/// Vision attention inside each block of patch rows. The rows of all blocks are concatenated;
/// `cuSeqlens` are the block boundaries. Returns `[rows, heads * headDim]`.
func qwen2VLSegmentedVisionAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, cuSeqlens: [Int]
) -> MLXArray {
    let rows = queries.dim(0)
    precondition(
        cuSeqlens.first == 0 && cuSeqlens.last == rows,
        "vision cu_seqlens \(cuSeqlens) do not cover \(rows) patch rows")
    var outputs = [MLXArray]()
    outputs.reserveCapacity(cuSeqlens.count - 1)
    var first = 0
    while first < cuSeqlens.count - 1 {
        // Neighbors of one length, such as the frames of a video, run as a batch.
        let start = cuSeqlens[first]
        let length = cuSeqlens[first + 1] - start
        var last = first + 1
        while last < cuSeqlens.count - 1, cuSeqlens[last + 1] - cuSeqlens[last] == length {
            last += 1
        }
        let range = start ..< cuSeqlens[last]
        func blocks(_ x: MLXArray) -> MLXArray {
            x[range].reshaped(last - first, length, x.dim(1), x.dim(2)).transposed(0, 2, 1, 3)
        }
        let o = MLXFast.scaledDotProductAttention(
            queries: blocks(queries), keys: blocks(keys), values: blocks(values),
            scale: scale, mask: .none)
        outputs.append(o.transposed(0, 2, 1, 3).reshaped(range.count, -1))
        first = last
    }
    return concatenated(outputs, axis: 0)
}

private enum Vision {

    static fileprivate func applyMultimodalRotaryPositionEmbedding(
        _ tensor: MLXArray, freqs: MLXArray
    ) -> MLXArray {
        var cos = cos(freqs)
        var sin = sin(freqs)

        cos = expandedDimensions(cos, axis: 1)
        cos = tiled(cos, repetitions: [1, 1, 2])
        cos = expandedDimensions(cos, axis: 0)

        sin = expandedDimensions(sin, axis: 1)
        sin = tiled(sin, repetitions: [1, 1, 2])
        sin = expandedDimensions(sin, axis: 0)

        let output = (tensor * cos) + (QwenVL.rotateHalf(tensor) * sin)
        return output.asType(tensor.dtype)
    }

    fileprivate class PatchMerger: Module, UnaryLayer {
        let hiddenSize: Int
        @ModuleInfo(key: "ln_q") var layerNormQ: LayerNorm
        @ModuleInfo var mlp: (Linear, GELU, Linear)

        init(dimensions: Int, contextDimensions: Int, spatialMergeSize: Int) {
            self.hiddenSize = contextDimensions * (spatialMergeSize * spatialMergeSize)
            self._layerNormQ.wrappedValue = LayerNorm(dimensions: contextDimensions, eps: 1e-6)
            self.mlp = (
                Linear(hiddenSize, hiddenSize),
                GELU(),
                Linear(hiddenSize, dimensions)
            )
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var x = layerNormQ(x).reshaped(-1, hiddenSize)
            x = mlp.0(x)
            x = mlp.1(x)
            x = mlp.2(x)
            return x
        }
    }

    fileprivate class Attention: Module {

        let numHeads: Int
        let scale: Float

        @ModuleInfo(key: "qkv") var qkv: Linear
        @ModuleInfo(key: "proj") var proj: Linear

        public init(dims: Int, numHeads: Int) {
            self.numHeads = numHeads
            let headDim = dims / numHeads
            self.scale = pow(Float(headDim), -0.5)

            self._qkv.wrappedValue = Linear(dims, 3 * dims, bias: true)
            self._proj.wrappedValue = Linear(dims, dims)
        }

        public func callAsFunction(
            _ x: MLXArray, frames: [THW], rotaryPositionEmbedding: MLXArray
        ) -> MLXArray {
            let sequenceLength = x.dim(0)

            let qkv = qkv(x)
            let s = split(qkv, parts: 3, axis: -1)
            var (q, k, v) = (s[0], s[1], s[2])

            q = q.reshaped(sequenceLength, numHeads, -1)
            k = k.reshaped(sequenceLength, numHeads, -1)
            v = v.reshaped(sequenceLength, numHeads, -1)

            q = applyMultimodalRotaryPositionEmbedding(q, freqs: rotaryPositionEmbedding)
            k = applyMultimodalRotaryPositionEmbedding(k, freqs: rotaryPositionEmbedding)
            // Rotary adds a leading batch axis. Segmented attention indexes rows on axis 0.
            q = q.reshaped(sequenceLength, numHeads, -1)
            k = k.reshaped(sequenceLength, numHeads, -1)

            let output = qwen2VLSegmentedVisionAttention(
                queries: q, keys: k, values: v, scale: scale,
                cuSeqlens: visionCuSeqlens(frames))

            return proj(output)
        }
    }

    fileprivate class MLP: Module, UnaryLayer {

        @ModuleInfo var activation: GELU
        @ModuleInfo var fc1: Linear
        @ModuleInfo var fc2: Linear

        public init(dimensions: Int, hiddenDimensions: Int) {
            self.activation = GELU(approximation: .fast)
            self.fc1 = Linear(dimensions, hiddenDimensions)
            self.fc2 = Linear(hiddenDimensions, dimensions)
        }

        public func callAsFunction(_ x: MLXArray) -> MLXArray {
            fc2(activation(fc1(x)))
        }
    }

    fileprivate class Qwen2VLVisionBlock: Module {

        @ModuleInfo var norm1: LayerNorm
        @ModuleInfo var norm2: LayerNorm
        @ModuleInfo(key: "attn") var attention: Attention
        @ModuleInfo var mlp: MLP

        public init(_ config: Qwen2VLConfiguration.VisionConfiguration) {
            self.norm1 = LayerNorm(dimensions: config.embedDimensions, eps: 1e-6)
            self.norm2 = LayerNorm(dimensions: config.embedDimensions, eps: 1e-6)

            self._attention.wrappedValue = Attention(
                dims: config.embedDimensions, numHeads: config.numHeads)

            let mlpHiddenDimensions = Int(Float(config.embedDimensions) * config.mlpRatio)
            self.mlp = MLP(
                dimensions: config.embedDimensions, hiddenDimensions: mlpHiddenDimensions)
        }

        func callAsFunction(
            _ hiddenStates: MLXArray, frames: [THW], rotaryPositionEmbedding: MLXArray
        ) -> MLXArray {
            var hiddenStates =
                hiddenStates
                + attention(
                    norm1(hiddenStates),
                    frames: frames,
                    rotaryPositionEmbedding: rotaryPositionEmbedding
                )
            hiddenStates = hiddenStates + mlp(norm2(hiddenStates))
            return hiddenStates
        }
    }

    fileprivate class VisionModel: Module {

        @ModuleInfo(key: "patch_embed") var patchEmbed: QwenVL.PatchEmbed
        @ModuleInfo(key: "rotary_pos_emb") var rotaryPositionEmbedding: QwenVL.VisionRotaryEmbedding
        @ModuleInfo(key: "blocks") var blocks: [Qwen2VLVisionBlock]
        @ModuleInfo(key: "merger") var patchMerger: PatchMerger

        let spatialMergeSize: Int

        public init(_ config: Qwen2VLConfiguration.VisionConfiguration) {
            self.spatialMergeSize = config.spatialMergeSize

            self._patchEmbed.wrappedValue = QwenVL.PatchEmbed(
                patchSize: config.patchSize,
                temporalPatchSize: config.temporalPatchSize,
                inChannels: config.inChannels,
                embedDimensions: config.embedDimensions)

            let headDimensions = config.embedDimensions / config.numHeads
            self._rotaryPositionEmbedding.wrappedValue = QwenVL.VisionRotaryEmbedding(
                dimensions: headDimensions / 2, theta: 10_000)

            self._blocks.wrappedValue = (0 ..< config.depth).map { _ in
                Qwen2VLVisionBlock(config)
            }
            self._patchMerger.wrappedValue = PatchMerger(
                dimensions: config.hiddenSize, contextDimensions: config.embedDimensions,
                spatialMergeSize: 2)
        }

        func rotaryPositionEmbedding(_ frames: [THW]) -> MLXArray {
            var positionIds = [MLXArray]()

            for row in frames {
                let (t, h, w) = row.values

                var hposIds = expandedDimensions(MLXArray(0 ..< h), axis: 1)
                hposIds = repeated(hposIds, count: w, axis: 1)
                hposIds =
                    hposIds
                    .reshaped(
                        h / spatialMergeSize,
                        spatialMergeSize,
                        w / spatialMergeSize,
                        spatialMergeSize
                    )
                    .transposed(0, 2, 1, 3)
                    .flattened()

                var wposIds = expandedDimensions(MLXArray(0 ..< w), axis: 0)
                wposIds = repeated(wposIds, count: h, axis: 0)
                wposIds =
                    wposIds
                    .reshaped(
                        h / spatialMergeSize,
                        spatialMergeSize,
                        w / spatialMergeSize,
                        spatialMergeSize
                    )
                    .transposed(0, 2, 1, 3)
                    .flattened()

                let stackedPosIds = stacked([hposIds, wposIds], axis: -1)
                positionIds.append(tiled(stackedPosIds, repetitions: [t, 1]))
            }

            let indices = concatenated(positionIds, axis: 0)
            let maxFrameSize = frames.lazy.map { max($0.h, $0.w) }.max() ?? 0
            let rotaryPositionEmbedFull = rotaryPositionEmbedding(sequenceLength: maxFrameSize)[
                indices]

            return rotaryPositionEmbedFull.reshaped(indices.dim(0), -1)
        }

        public func callAsFunction(_ hiddenStates: MLXArray, frames: [THW]) -> MLXArray {
            var hiddenStates = patchEmbed(hiddenStates)
            let rotaryPositionEmbedding = rotaryPositionEmbedding(frames)

            for block in blocks {
                hiddenStates = block(
                    hiddenStates, frames: frames,
                    rotaryPositionEmbedding: rotaryPositionEmbedding)
            }

            return patchMerger(hiddenStates)
        }

        private func isMLXWeight(_ array: MLXArray) -> Bool {
            if array.ndim != 4, array.ndim != 5 {
                return false
            }

            if array.dim(-1) == 3 {
                return true
            }

            let (outChannels, kH, kW) = (array.dim(1), array.dim(2), array.dim(3))
            return outChannels >= kH && outChannels >= kW && kH == kW
        }

        func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
            var sanitizedWeights = [String: MLXArray]()

            for (k, v) in weights {
                if k.contains("position_id") {
                    // Remove unused position_ids
                    continue
                } else if k.contains("patch_embed.proj.weight") {
                    // PyTorch conv2d weight tensors have shape:
                    //   [B, out_channels, in_channels, kH, KW]
                    // MLX conv2d expects the weight be of shape:
                    //   [B, out_channels, kH, KW, in_channels]
                    if isMLXWeight(v) {
                        sanitizedWeights[k] = v
                    } else {
                        sanitizedWeights[k] = v.transposed(0, 2, 3, 4, 1)
                    }
                } else {
                    sanitizedWeights[k] = v
                }
            }

            return sanitizedWeights
        }
    }
}

// MARK: - Processor

/// Qwen2VL VLM `UserInputProcessor`.
///
/// This is meant to be used with ``Qwen2VL`` and is typically created by ``VLMModelFactory``.
public struct Qwen2VLProcessor: UserInputProcessor {
    private let config: Qwen2VLProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: Qwen2VLProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    func preprocess(image: CIImage, resizedSize: CGSize) -> CIImage {
        image
            .toSRGB()
            .resampled(to: resizedSize, method: .bicubic)
            .normalized(mean: config.imageMeanTuple, std: config.imageStdTuple)
    }

    public func preprocess(images: [CIImage], processing: UserInput.Processing?) throws -> (
        MLXArray, THW
    ) {
        // first apply the user requested resizing, etc. if any
        let images = images.map { MediaProcessing.apply($0, processing: processing) }

        // image_processing_qwen2_vl._preprocess
        let size = images[0].extent.size
        let factor = config.patchSize * config.mergeSize
        // Default to the image budget the model card recommends
        // (1280 * 28 * 28), override-able via `processing`.
        let maxPixels = processing?.maxPixels ?? min(config.maxPixels, 1280 * factor * factor)
        let (resizedHeight, resizedWidth) = try QwenVL.targetSize(
            height: Int(size.height), width: Int(size.width),
            factor: factor,
            minPixels: processing?.minPixels ?? config.minPixels,
            maxPixels: maxPixels)
        let resizedSize = CGSize(width: resizedWidth, height: resizedHeight)

        let processedImages = images.map { image in
            preprocess(image: image, resizedSize: resizedSize).asMLXArray()
        }

        return try QwenVL.patchify(
            images: processedImages, mergeSize: config.mergeSize, patchSize: config.patchSize,
            temporalPatchSize: config.temporalPatchSize)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Qwen2VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))

        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)

        // Text-only input
        if input.images.isEmpty, input.videos.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens))
        }

        // Process images if any
        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let imagePixelsAndFrames = try input.images.map {
                try preprocess(images: [$0.asCIImage()], processing: input.processing)
            }
            let imagePixelsConcatenated = concatenated(imagePixelsAndFrames.map { $0.0 })
            processedImage = LMInput.ProcessedImage(
                pixels: imagePixelsConcatenated, frames: imagePixelsAndFrames.map { $0.1 })
            if let imageFrames = processedImage?.frames {
                promptTokens = try QwenVL.replacePaddingTokens(
                    in: promptTokens, frames: imageFrames, paddingToken: "<|image_pad|>",
                    mergeSize: config.mergeSize, tokenizer: tokenizer)
            }
        }

        // Process videos if any
        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            var videosAsImageSequences = [[MLXArray]]()

            for video in input.videos {

                var resizedSize: CGSize = .zero

                let imageSequence = try await MediaProcessing.asProcessedSequence(
                    video,
                    processing: input.processing.video,
                    targetFPS: { _ in Double(2) }
                ) { frame in
                    // first apply the user requested resizing, etc. if any
                    let resizedImage = MediaProcessing.apply(
                        try frame.image.asCIImage(), processing: input.processing)
                    if resizedSize == .zero {
                        let size = resizedImage.extent.size
                        let (resizedHeight, resizedWidth) = try QwenVL.targetSize(
                            height: Int(size.height), width: Int(size.width),
                            factor: config.patchSize * config.mergeSize,
                            minPixels: config.minPixels, maxPixels: config.maxPixels)
                        resizedSize = CGSize(width: resizedWidth, height: resizedHeight)
                    }
                    let processedImage = preprocess(image: resizedImage, resizedSize: resizedSize)
                    return VideoFrame(image: .ciImage(processedImage), timeStamp: frame.timeStamp)
                }

                videosAsImageSequences.append(imageSequence.frames)
            }
            let videoPixelsAndFrames = try videosAsImageSequences.map {
                try QwenVL.patchify(
                    images: $0, mergeSize: config.mergeSize, patchSize: config.patchSize,
                    temporalPatchSize: config.temporalPatchSize)
            }
            let videoPixelsConcatenated = concatenated(videoPixelsAndFrames.map { $0.0 })
            processedVideo = LMInput.ProcessedVideo(
                pixels: videoPixelsConcatenated, frames: videoPixelsAndFrames.map { $0.1 })
            if let videoFrames = processedVideo?.frames {
                promptTokens = try QwenVL.replacePaddingTokens(
                    in: promptTokens, frames: videoFrames, paddingToken: "<|video_pad|>",
                    mergeSize: config.mergeSize, tokenizer: tokenizer)
            }
        }

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        return LMInput(
            text: .init(tokens: promptArray),
            image: processedImage,
            video: processedVideo)
    }
}

// MARK: - Model

/// Qwen2VL VLM
///
/// This is typically created by ``VLMModelFactory``.
public class Qwen2VL: Module, VLMModel, KVCacheDimensionProvider {

    @ModuleInfo(key: "vision_tower") private var visionModel: Vision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: Language.LanguageModel

    public let config: Qwen2VLConfiguration

    public var vocabularySize: Int { config.baseConfiguration.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }

    public var loraLayers: [Module] {
        languageModel.model.layers
    }

    public init(_ config: Qwen2VLConfiguration) {
        self.config = config
        self._visionModel.wrappedValue = Vision.VisionModel(config.visionConfiguration)
        self._languageModel.wrappedValue = Language.LanguageModel(config.textConfiguration)
    }

    private func gatherVisionInputs(_ input: LMInput) -> (pixels: MLXArray?, frames: [THW]?) {
        let dtype = visionModel.patchEmbed.proj.weight.dtype
        var allPixels: MLXArray?
        var allFrames: [THW] = []

        if let imagePixels = input.image?.pixels, let imageFrames = input.image?.frames {
            allPixels = imagePixels.asType(dtype)
            allFrames.append(contentsOf: imageFrames)
        }
        if let videoPixels = input.video?.pixels, let videoFrames = input.video?.frames {
            if allPixels == nil {
                allPixels = videoPixels.asType(dtype)
            } else {
                allPixels = concatenated([allPixels!, videoPixels.asType(dtype)])
            }
            allFrames.append(contentsOf: videoFrames)
        }

        return (allPixels, allFrames.isEmpty ? nil : allFrames)
    }

    private func mergedVisionEmbeds(inputIds: MLXArray, pixelValues: MLXArray, frames: [THW])
        -> MLXArray
    {
        let inputEmbeds = languageModel.model.embedTokens(inputIds)
        var hiddenStates = self.visionModel(pixelValues, frames: frames)
        if hiddenStates.ndim == 2 {
            hiddenStates = hiddenStates[.newAxis, 0..., 0...]
        }
        return QwenVL.mergeInputIdsWithImageFeatures(
            inputIds: inputIds, inputEmbeds: inputEmbeds, imageFeatures: hiddenStates,
            imageTokenId: config.baseConfiguration.imageTokenId,
            videoTokenId: config.baseConfiguration.videoTokenId)
    }

    private func faCacheOffset(_ cache: [any KVCache]) -> Int {
        cache.first?.offset ?? 0
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws
        -> PrepareResult
    {
        let inputIds = input.text.tokens
        // Normalize before routing: a rank-1 prompt on a warm cache must still take
        // the continuation path, which carries the rope delta in `state`.
        let inputIds2D = inputIds.ndim == 1 ? inputIds[.newAxis, 0...] : inputIds

        let window = prefill.resolvedStepSize()
        if inputIds2D.dim(0) == 1, inputIds2D.dim(-1) > 0,
            faCacheOffset(cache) > 0 || inputIds2D.dim(-1) > window
        {
            return try prepareContinuation(
                input, inputIds: inputIds2D, cache: cache, state: state, prefill: prefill)
        }

        let (pixels, frames) = gatherVisionInputs(input)

        var state = LMOutput.State()
        var embeds: MLXArray?
        if let pixels, let frames {
            embeds = mergedVisionEmbeds(inputIds: inputIds2D, pixelValues: pixels, frames: frames)
            let (positionIds, ropeDeltas) = Language.getRopeIndex(
                inputIds: inputIds2D,
                imageGridTHW: frames,
                videoGridTHW: nil,
                spatialMergeSize: config.visionConfiguration.spatialMergeSize,
                imageTokenId: config.baseConfiguration.imageTokenId,
                videoTokenId: config.baseConfiguration.videoTokenId)
            state[positionIdsKey] = positionIds
            state[ropeDeltasKey] = ropeDeltas
        }

        let result = languageModel(
            embeds == nil ? inputIds2D : nil, cache: cache, state: state, inputEmbedding: embeds)

        let total = inputIds2D.dim(-1)
        prefill.progress?(total, total)
        return .logits(result)
    }

    private func prepareContinuation(
        _ input: LMInput, inputIds: MLXArray, cache: [any KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let remainderLength = inputIds.dim(-1)
        precondition(remainderLength > 0, "prepareContinuation needs a non-empty remainder")

        let cacheOffset = faCacheOffset(cache)
        var anchorRopeDelta = 0
        if let seeded = state?[ropeDeltasKey] {
            anchorRopeDelta = seeded.asType(.int32).item(Int.self)
        }
        let positionOffset = cacheOffset + anchorRopeDelta

        let (pixels, frames) = gatherVisionInputs(input)
        var embeds: MLXArray?
        if let pixels, let frames {
            embeds = mergedVisionEmbeds(inputIds: inputIds, pixelValues: pixels, frames: frames)
        }

        let (positionIds, ropeDeltas) = Language.getRopeIndex(
            inputIds: inputIds,
            imageGridTHW: frames,
            videoGridTHW: nil,
            spatialMergeSize: config.visionConfiguration.spatialMergeSize,
            imageTokenId: config.baseConfiguration.imageTokenId,
            videoTokenId: config.baseConfiguration.videoTokenId,
            positionOffset: positionOffset)

        let processed = try prefill.forEachChunk(total: remainderLength) { range in
            let chunkEmbeds = embeds.map { $0[0..., range, 0...] }
            _ = languageModel(
                chunkEmbeds == nil ? inputIds[0..., range] : nil,
                cache: cache, state: nil, inputEmbedding: chunkEmbeds,
                positionIds: positionIds[0..., 0..., range])
            asyncEval(cache)
        }
        if processed > 0 {
            eval(cache)
        }

        let tailRange = processed ..< remainderLength
        let tailEmbeds = embeds.map { $0[0..., tailRange, 0...] }
        let lastLogits = languageModel(
            tailEmbeds == nil ? inputIds[0..., tailRange] : nil,
            cache: cache, state: nil, inputEmbedding: tailEmbeds,
            positionIds: positionIds[0..., 0..., tailRange]
        ).logits
        prefill.progress?(remainderLength, remainderLength)

        var resumeState = LMOutput.State()
        resumeState[ropeDeltasKey] = ropeDeltas - MLXArray(Int32(cacheOffset))

        return .logits(LMOutput(logits: lastLogits, state: resumeState))
    }

    // #239: Qwen25VL.swift Model.callAsFunction(_:LMInput.Text,cache:,state:) (:1184)
    public func callAsFunction(
        _ input: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel(input.tokens, cache: cache, state: state)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let weights = filterLMHeadWeights(
            from: weights,
            tiedWordEmbeddings: config.textConfiguration.tieWordEmbeddings)

        return visionModel.sanitize(
            weights:
                Dictionary(
                    uniqueKeysWithValues: weights.map { key, value in
                        var key = key
                        if !key.contains("vision_tower") {
                            key = key.replacingOccurrences(of: "visual", with: "vision_tower")
                        }
                        if !key.contains("language_model") {
                            key = key.replacingOccurrences(
                                of: "model", with: "language_model.model")
                            key = key.replacingOccurrences(
                                of: "lm_head", with: "language_model.lm_head")
                        }

                        return (key, value)
                    })
        )
    }

}

extension Qwen2VL: ModelStateRewinding {

    public func rewoundState(
        _ state: LMOutput.State, keeping prefix: [Int], dropping dropped: [Int]
    ) -> LMOutput.State? {
        QwenVL.rewoundState(
            state, keeping: prefix, dropping: dropped,
            imageTokenId: config.baseConfiguration.imageTokenId,
            videoTokenId: config.baseConfiguration.videoTokenId,
            key: ropeDeltasKey)
    }
}

// MARK: - Configuration

/// Configuration for ``Qwen2VL``
public struct Qwen2VLConfiguration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public let modelType: String
        public let hiddenSize: Int
        public let hiddenLayers: Int
        public let intermediateSize: Int
        public let attentionHeads: Int
        private let _rmsNormEps: Float?
        public var rmsNormEps: Float { _rmsNormEps ?? 1e-6 }
        public let vocabularySize: Int
        public let kvHeads: Int
        private let _maxPositionEmbeddings: Int?
        public var maxpPositionEmbeddings: Int { _maxPositionEmbeddings ?? 32768 }
        private let _ropeTheta: Float?
        public var ropeTheta: Float { _ropeTheta ?? 1_000_000 }
        private let _ropeTraditional: Bool?
        public var ropeTraditional: Bool { _ropeTraditional ?? false }
        public let ropeScaling: [String: StringOrNumber]?
        private let _tieWordEmbeddings: Bool?
        public var tieWordEmbeddings: Bool { _tieWordEmbeddings ?? true }

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case hiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case attentionHeads = "num_attention_heads"
            case _rmsNormEps = "rms_norm_eps"
            case vocabularySize = "vocab_size"
            case kvHeads = "num_key_value_heads"
            case _maxPositionEmbeddings = "max_position_embeddings"
            case _ropeTheta = "rope_theta"
            case _ropeTraditional = "rope_traditional"
            case ropeScaling = "rope_scaling"
            case _tieWordEmbeddings = "tie_word_embeddings"
        }
    }

    public struct VisionConfiguration: Codable, Sendable {
        public let depth: Int
        public let embedDimensions: Int
        public let hiddenSize: Int
        public let numHeads: Int
        public let patchSize: Int
        public let mlpRatio: Float
        public let _inChannels: Int?
        public var inChannels: Int { _inChannels ?? 3 }
        public let _layerNormEps: Float?
        public var layerNormEps: Float { _layerNormEps ?? 1e-6 }
        public let spatialPatchSize: Int
        public let spatialMergeSize: Int
        public let temporalPatchSize: Int

        enum CodingKeys: String, CodingKey {
            case depth
            case embedDimensions = "embed_dim"
            case hiddenSize = "hidden_size"
            case numHeads = "num_heads"
            case patchSize = "patch_size"
            case mlpRatio = "mlp_ratio"
            case _inChannels = "in_channels"
            case _layerNormEps = "layer_norm_eps"
            case spatialPatchSize = "spatial_patch_size"
            case spatialMergeSize = "spatial_merge_size"
            case temporalPatchSize = "temporal_patch_size"
        }
    }

    public struct BaseConfiguration: Codable, Sendable {
        public let modelType: String
        public let vocabularySize: Int
        public let imageTokenId: Int
        public let videoTokenId: Int
        public let hiddenSize: Int

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case vocabularySize = "vocab_size"
            case imageTokenId = "image_token_id"
            case videoTokenId = "video_token_id"
            case hiddenSize = "hidden_size"
        }
    }

    public let textConfiguration: TextConfiguration
    public let visionConfiguration: VisionConfiguration
    public let baseConfiguration: BaseConfiguration

    enum CodingKeys: String, CodingKey {
        case visionConfiguration = "vision_config"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        // this is a sub-dictionary
        self.visionConfiguration = try container.decode(
            VisionConfiguration.self, forKey: .visionConfiguration)

        // these are overlaid in the top level
        self.textConfiguration = try TextConfiguration(from: decoder)
        self.baseConfiguration = try BaseConfiguration(from: decoder)
    }
}

extension Qwen2VLConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try validateMROPESection(
            textConfiguration.ropeScaling,
            context: "Qwen2VLConfiguration.text_config.rope_scaling")
    }
}

/// Configuration for ``Qwen2VLProcessor``
public struct Qwen2VLProcessorConfiguration: Codable, Sendable {

    public struct Size: Codable, Sendable {
        public let maxPixels: Int
        public let minPixels: Int

        enum CodingKeys: String, CodingKey {
            case maxPixels = "max_pixels"
            case minPixels = "min_pixels"
        }
    }

    public let imageMean: [CGFloat]
    public let imageStd: [CGFloat]
    public let mergeSize: Int
    public let patchSize: Int
    public let temporalPatchSize: Int

    private let _size: Size?
    private let _maxPixels: Int?
    private let _minPixels: Int?

    public var minPixels: Int {
        _minPixels ?? _size?.minPixels ?? 3136
    }
    public var maxPixels: Int {
        _maxPixels ?? _size?.maxPixels ?? 12_845_056
    }

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageMean[0], imageMean[1], imageMean[2])
    }
    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageStd[0], imageStd[1], imageStd[2])
    }

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case mergeSize = "merge_size"
        case patchSize = "patch_size"
        case temporalPatchSize = "temporal_patch_size"
        case _maxPixels = "max_pixels"
        case _minPixels = "min_pixels"
        case _size = "size"
    }
}

/// Message Generator for Qwen2VL
public struct Qwen2VLMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        // Image content MUST come BEFORE text in the content array, matching
        // HuggingFace's apply_chat_template output for Qwen2.5-VL which emits
        // <|vision_start|><|image_pad|><|vision_end|>{text}. Putting text first
        // shifts image-token positions and skews MROPE position IDs, producing
        // a deterministic ~9 px bbox offset vs the Python mlx-vlm reference.
        var dictionary: MLXLMCommon.Message = [
            "role": message.role.rawValue,
            "content": contentParts(for: message, layout: .imagesThenVideosThenText),
        ]
        addReasoning(to: &dictionary, for: message)
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }
}

extension Qwen2VL: PreparedInputSplitting {

    /// Keep the images whose placeholders fall in the suffix. The vision attention stays
    /// inside each image, so dropping cached images leaves the rest unchanged, and the
    /// warm prefill places the suffix from the anchor the cached images left.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.baseConfiguration.imageTokenId,
            videoTokenId: config.baseConfiguration.videoTokenId,
            mergeSize: config.visionConfiguration.spatialMergeSize)
    }
}
