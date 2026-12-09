import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/qwen2_vl

// MARK: - Common Utilities for Qwen 2 VL and Qwen 2.5 VL

private func debug(_ message: @autoclosure () -> String) {
    // print(message())
}

public struct QwenVL {
    /// The position new tokens are placed from when resuming on a warm cache: the cache offset
    /// plus the rope delta the cached images accumulated, carried in `state` under `key`.
    ///
    /// A cold cache (offset zero) needs no anchor and returns zero, so long cold prefills share
    /// the continuation path. A warm one fails closed: anchoring at zero instead would place the
    /// continuation as if the cached prefix held no images, silently changing the output.
    ///
    /// Pair with ``continuationResumeState(ropeDeltas:cacheOffset:key:)`` — one adds the offset
    /// on the way in, the other subtracts it on the way out.
    static func continuationAnchor(
        model: String, key: LMOutput.Key<MLXArray>, cacheOffset: Int, batchSize: Int,
        state: LMOutput.State?
    ) throws -> Int {
        guard cacheOffset > 0 else { return 0 }
        // The anchor is one scalar, so it cannot describe several rows resuming at different
        // positions. Checked before the anchor itself: this covers an anchor that cannot span
        // the batch, the guard below an absent one.
        guard batchSize == 1 else {
            throw ContinuationStateError.unsupportedBatchContinuation(model: model)
        }
        guard let anchor = state?[key] else {
            throw ContinuationStateError.missingState(model: model, key: key.id)
        }
        return cacheOffset + anchor.asType(.int32).item(Int.self)
    }

    /// The state a continuation hands back so the next turn re-anchors correctly.
    ///
    /// `getRopeIndex` returns a delta in the offset frame; the next turn adds its own cache
    /// offset back, which by then includes this remainder. Storing `ropeDeltas - cacheOffset`
    /// keeps the value offset-relative, so it survives extending or trimming the cache.
    static func continuationResumeState(
        ropeDeltas: MLXArray, cacheOffset: Int, key: LMOutput.Key<MLXArray>
    ) -> LMOutput.State {
        var resumeState = LMOutput.State()
        resumeState[key] = ropeDeltas - MLXArray(Int32(cacheOffset))
        return resumeState
    }

    /// The first decode position of each row: its cache offset plus its rope delta.
    private static func decodeStart(cache: KVCache?, ropeDeltas: MLXArray) -> MLXArray {
        let offsets: MLXArray
        switch cache?.ropeOffset {
        case .batch(let rows): offsets = rows.asType(.int32).reshaped(-1)
        case .scalar(let offset): offsets = MLXArray(offset).asType(.int32)
        case nil: offsets = MLXArray(Int32(0))
        }
        return offsets + ropeDeltas.asType(.int32).reshaped(-1)
    }

    /// Decode positions `[3, batch, length]`, using each row's cache offset and rope delta.
    static func decodePositionIds(
        cache: KVCache?, ropeDeltas: MLXArray, batch: Int, length: Int
    ) -> MLXArray {
        let start = decodeStart(cache: cache, ropeDeltas: ropeDeltas)[0..., .newAxis]
        let positions = broadcast(
            MLXArray(0 ..< length).asType(.int32)[.newAxis, 0...] + start,
            to: [batch, length])
        return broadcast(positions[.newAxis, 0..., 0...], to: [3, batch, length])
    }

    /// The same decode positions as a RoPE offset, for a fused `RoPE` layer.
    ///
    /// The three M-RoPE axes of a decode position are equal, so non-traditional M-RoPE
    /// there is ordinary RoPE at this offset. The offset stays an array (a scalar, or one
    /// entry per row), so no value is read back to the CPU. Returns `nil` when the offsets
    /// do not cover `batch` rows; callers then fall back to
    /// ``decodePositionIds(cache:ropeDeltas:batch:length:)``.
    static func decodeRopeOffset(cache: KVCache?, ropeDeltas: MLXArray, batch: Int)
        -> RoPEOffset?
    {
        let start = decodeStart(cache: cache, ropeDeltas: ropeDeltas)
        if start.size == batch { return .batch(start) }
        if start.size == 1 { return .batch(start.squeezed()) }
        return nil
    }

    /// The state a cache rewound to `prefix` resumes from, in the same offset-relative frame as
    /// ``continuationResumeState(ropeDeltas:cacheOffset:key:)``.
    ///
    /// The carried delta is what the cached media shifted M-RoPE positions by; text advances
    /// positions one for one. Dropping only text therefore leaves the delta as it is, and a
    /// media-free prefix resumes at zero whatever was dropped. Media on both sides of the cut
    /// would need its grids to recompute the delta, so that rewind returns `nil` and the cache
    /// is rebuilt.
    static func rewoundState(
        _ state: LMOutput.State, keeping prefix: [Int], dropping dropped: [Int],
        imageTokenId: Int, videoTokenId: Int, key: LMOutput.Key<MLXArray>
    ) -> LMOutput.State? {
        func holdsMedia(_ tokens: [Int]) -> Bool {
            tokens.contains { $0 == imageTokenId || $0 == videoTokenId }
        }
        guard holdsMedia(dropped) else { return state }
        guard !holdsMedia(prefix) else { return nil }
        var rewound = LMOutput.State()
        rewound[key] = MLXArray([Int32(0)])
        return rewound
    }

    /// Rotates half the hidden dims of the input
    static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let index = x.dim(-1) / 2
        let x1 = x[.ellipsis, 0 ..< index]
        let x2 = x[.ellipsis, index...]
        return concatenated([-x2, x1], axis: -1)
    }

    static func mergeInputIdsWithImageFeatures(
        inputIds: MLXArray, inputEmbeds: MLXArray, imageFeatures: MLXArray,
        imageTokenId: Int, videoTokenId: Int
    ) -> MLXArray {
        var imageIndices = [Int]()
        for (i, v) in inputIds.asArray(Int.self).enumerated() {
            if v == imageTokenId || v == videoTokenId {
                imageIndices.append(i)
            }
        }

        // Make sure shapes match before assignment
        var result = inputEmbeds
        if result.ndim == 2 {
            result = result[.newAxis, 0..., 0...]
        }

        if imageFeatures.ndim == 2 {
            let reshapedFeatures = imageFeatures[.newAxis, 0..., 0...]
            result[0..., MLXArray(imageIndices), 0...] = reshapedFeatures
        } else {
            result[0..., MLXArray(imageIndices), 0...] = imageFeatures
        }

        return result
    }

    public class VisionRotaryEmbedding {
        let dimensions: Int
        let theta: Float
        let inverseFreq: MLXArray

        init(dimensions: Int, theta: Float) {
            self.dimensions = dimensions
            self.theta = theta
            let p = MLXArray(stride(from: 0, to: dimensions, by: 2)).asType(.float32) / dimensions
            self.inverseFreq = 1.0 / pow(theta, p)
        }

        func callAsFunction(sequenceLength: Int) -> MLXArray {
            let seq = MLXArray(0 ..< sequenceLength).asType(inverseFreq.dtype)
            let freqs = outer(seq, inverseFreq)
            return freqs
        }
    }

    public class PatchEmbed: Module, UnaryLayer {
        @ModuleInfo var proj: Conv3d

        let patchSize: Int
        let temporalPatchSize: Int
        let inChannels: Int
        let outputDimensions: Int

        // For Qwen 2 VL
        convenience init(
            patchSize: Int, temporalPatchSize: Int, inChannels: Int, embedDimensions: Int
        ) {
            self.init(
                patchSize: patchSize, temporalPatchSize: temporalPatchSize,
                inChannels: inChannels, outputDimensions: embedDimensions)
        }

        // For Qwen 2.5 VL
        convenience init(patchSize: Int, temporalPatchSize: Int, inChannels: Int, hiddenSize: Int) {
            self.init(
                patchSize: patchSize, temporalPatchSize: temporalPatchSize,
                inChannels: inChannels, outputDimensions: hiddenSize)
        }

        // Common initializer
        init(patchSize: Int, temporalPatchSize: Int, inChannels: Int, outputDimensions: Int) {
            self.patchSize = patchSize
            self.temporalPatchSize = temporalPatchSize
            self.inChannels = inChannels
            self.outputDimensions = outputDimensions

            let kernelSize = IntOrTriple([temporalPatchSize, patchSize, patchSize])
            self._proj.wrappedValue = Conv3d(
                inputChannels: inChannels,
                outputChannels: outputDimensions,
                kernelSize: kernelSize,
                stride: kernelSize,
                bias: false
            )
        }

        public func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
            var hiddenStates = hiddenStates.reshaped(
                -1, inChannels, temporalPatchSize, patchSize, patchSize
            ).movedAxis(source: 1, destination: 4)

            hiddenStates = proj(hiddenStates)
            hiddenStates = hiddenStates.reshaped(-1, outputDimensions)
            return hiddenStates
        }
    }

    // image_processing_qwen2_vl.smart_resize
    // `scaleUpSmallSides` follows image_processing_glm46v.smart_resize, which
    // scales a side under `factor` up instead of throwing.
    static func targetSize(
        height: Int, width: Int, factor: Int, minPixels: Int, maxPixels: Int,
        scaleUpSmallSides: Bool = false
    ) throws -> (Int, Int) {
        debug("Original dimensions: \(width) × \(height)")
        var height = height
        var width = width
        if scaleUpSmallSides, height > 0, width > 0, height < factor || width < factor {
            let scale = max(Double(factor) / Double(height), Double(factor) / Double(width))
            height = Int(Double(height) * scale)
            width = Int(Double(width) * scale)
            debug("After scaling up small sides: \(width) × \(height)")
        }
        debug("Factor: \(factor), minPixels: \(minPixels), maxPixels: \(maxPixels)")

        if height < factor {
            throw VLMError.imageProcessingFailure(
                "Height: \(height) must be larger than factor: \(factor)")
        }
        if width < factor {
            throw VLMError.imageProcessingFailure(
                "Width: \(width) must be larger than factor: \(factor)")
        }
        if Double(max(height, width)) / Double(min(height, width)) > 200 {
            throw VLMError.imageProcessingFailure(
                "Absolute aspect ratio must be smaller than 200: \(width) × \(height)")
        }

        // Python's `round` rounds halves to even, so a side that is an odd
        // multiple of `factor / 2` rounds down as often as up.
        func roundToFactor(_ x: Int) -> Int {
            Int((Double(x) / Double(factor)).rounded(.toNearestOrEven)) * factor
        }
        var hBar = max(factor, roundToFactor(height))
        var wBar = max(factor, roundToFactor(width))
        debug("After rounding to factor multiples: \(wBar) × \(hBar)")

        // Scale based on total pixel count
        if hBar * wBar > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            hBar = max(factor, Int(floor(Double(height) / beta / Double(factor))) * factor)
            wBar = max(factor, Int(floor(Double(width) / beta / Double(factor))) * factor)
            debug("After scaling down for maxPixels: \(wBar) × \(hBar)")
        } else if hBar * wBar < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            hBar = Int(ceil(Double(height) * beta / Double(factor))) * factor
            wBar = Int(ceil(Double(width) * beta / Double(factor))) * factor
            debug("After scaling up for minPixels: \(wBar) × \(hBar)")
        }

        // Ensure dimensions are divisible by the factor
        hBar = (hBar / factor) * factor
        wBar = (wBar / factor) * factor
        debug("Final dimensions: \(wBar) × \(hBar)")
        debug("Total pixels: \(wBar * hBar)")

        // Final sanity check
        if hBar <= 0 || wBar <= 0 {
            throw VLMError.imageProcessingFailure(
                "Invalid target dimensions: \(wBar) × \(hBar)")
        }

        return (hBar, wBar)
    }

    static func replacePaddingTokens(
        in promptTokens: [Int], frames: [THW], paddingToken: String, mergeSize: Int,
        tokenizer: any Tokenizer
    ) throws -> [Int] {
        // Replace single padding token with correct number for each image or video frame
        let placeholderTokens = tokenizer.encode(
            text: "<|vision_start|>\(paddingToken)<|vision_end|>", addSpecialTokens: false)
        let placeholderRanges = promptTokens.ranges(of: placeholderTokens)
        guard placeholderRanges.count == frames.count else {
            throw VLMError.processing(
                "Number of placeholder tokens does not match number of frames")
        }
        let mergeLength = mergeSize * mergeSize
        let replacementSequences = frames.map { frame in
            let paddingCount = frame.product / mergeLength
            return tokenizer.encode(
                text:
                    "<|vision_start|>\(Array(repeating: paddingToken, count: paddingCount).joined())<|vision_end|>",
                addSpecialTokens: false
            )
        }
        // Build the final array
        var result: [Int] = []
        var currentIndex = promptTokens.startIndex
        for (range, replacement) in zip(placeholderRanges, replacementSequences) {
            // Add tokens before the placeholder
            result.append(contentsOf: promptTokens[currentIndex ..< range.lowerBound])
            // Add replacement sequence
            result.append(contentsOf: replacement)
            currentIndex = range.upperBound
        }
        // Add any remaining tokens after the last replacement
        if currentIndex < promptTokens.endIndex {
            result.append(contentsOf: promptTokens[currentIndex...])
        }
        return result
    }

    static func patchify(images: [MLXArray], mergeSize: Int, patchSize: Int, temporalPatchSize: Int)
        throws -> (
            MLXArray, THW
        )
    {
        guard let firstImage = images.first else {
            throw VLMError.imageProcessingFailure("No images in video sequence")
        }
        let resizedHeight = firstImage.dim(-2)
        let resizedWidth = firstImage.dim(-1)
        var patches = concatenated(images)

        // Pad to match temporal patch size if needed
        let mod = patches.dim(0) % temporalPatchSize
        if mod != 0 {
            let lastPatch = patches[-1, .ellipsis]
            let lastPatchRepeated = tiled(
                lastPatch, repetitions: [temporalPatchSize - mod, 1, 1, 1])
            patches = concatenated([patches, lastPatchRepeated])
        }
        let channel = patches.dim(1)
        let gridT = patches.dim(0) / temporalPatchSize
        let gridH = resizedHeight / patchSize
        let gridW = resizedWidth / patchSize

        patches = patches.reshaped(
            gridT,
            temporalPatchSize,
            channel,
            gridH / mergeSize,
            mergeSize,
            patchSize,
            gridW / mergeSize,
            mergeSize,
            patchSize
        )
        patches = patches.transposed(0, 3, 6, 4, 7, 2, 1, 5, 8)

        let flattenedPatches = patches.reshaped(
            gridT * gridH * gridW,
            channel * temporalPatchSize * patchSize * patchSize
        )

        return (flattenedPatches, .init(gridT, gridH, gridW))
    }

    // MARK: - Prepared input splitting

    /// Split a prepared input at `prefixTokenCount`, keeping only the media whose
    /// placeholder tokens fall in the suffix.
    ///
    /// Shared by the models whose prepared-input layout is Qwen VL's: `pixels` is the
    /// images' patch rows concatenated along axis 0 in prompt order, and `frames`
    /// carries one `THW` per image, so image *i* owns `frames[i].product` rows and
    /// `frames[i].product / (mergeSize * mergeSize)` placeholder tokens (see
    /// ``patchify(images:mergeSize:patchSize:temporalPatchSize:)`` and
    /// ``replacePaddingTokens(in:frames:paddingToken:mergeSize:tokenizer:)``).
    ///
    /// A suffix past the last image carries no image, as a text turn after an image
    /// turn does. Returns `nil` -- meaning "fall back to a full prefill" -- unless
    /// every assumption above is checked against the input actually handed in.
    ///
    /// - Parameter videoTokenId: the video placeholder, or `nil` for a model without video
    static func splitPreparedInput(
        _ input: LMInput,
        droppingFirst prefixTokenCount: Int,
        imageTokenId: Int,
        videoTokenId: Int?,
        mergeSize: Int
    ) -> LMInput? {
        // Audio is not part of the Qwen VL prepared-input contract.
        guard input.audio == nil else { return nil }

        // Images only. Both models pass `videoGridTHW: nil` to `getRopeIndex`,
        // so video positions are degenerate and a split cannot be verified.
        guard input.video == nil else { return nil }

        // Only the processor's own `[1, seq]` layout. A rank-1 suffix would route
        // back to the cold path in `prepare(_:cache:state:prefill:)`, which
        // computes positions from zero -- silently wrong against a warm cache.
        let tokens = input.text.tokens
        guard tokens.ndim == 2, tokens.dim(0) == 1 else { return nil }

        let ids = tokens.asArray(Int.self)
        guard prefixTokenCount > 0, prefixTokenCount < ids.count else { return nil }

        // A mask that masks nothing can be sliced with the tokens. Anything else is a
        // real padding mask this routine will not reinterpret.
        guard input.text.masksNothing else { return nil }

        var splitImage: LMInput.ProcessedImage?
        if let image = input.image {
            guard
                let split = splitVisionPayload(
                    pixels: image.pixels, positionIds: image.positionIds, frames: image.frames,
                    ids: ids, prefixTokenCount: prefixTokenCount, padTokenId: imageTokenId,
                    mergeSize: mergeSize)
            else { return nil }
            splitImage =
                split.frames.isEmpty
                ? nil : LMInput.ProcessedImage(pixels: split.pixels, frames: split.frames)
        }

        // A video placeholder inside an image-only payload would mean the prompt
        // carries media this routine is not accounting for.
        if let videoTokenId, ids.contains(videoTokenId) { return nil }

        let suffixIds = Array(ids[prefixTokenCount...])
        let suffixTokens = MLXArray(suffixIds).expandedDimensions(axis: 0)
        let suffixMask = input.text.mask.map { mask in
            ones([1, suffixIds.count]).asType(mask.dtype)
        }

        return LMInput(
            text: .init(tokens: suffixTokens, mask: suffixMask),
            image: splitImage)
    }

    /// Drop the leading media items that the cached prefix already covers.
    ///
    /// Returns `nil` when the payload cannot be attributed item-by-item, or when the
    /// cut falls *inside* a media block -- in that case the suffix would carry a
    /// partial set of placeholders and neither the feature merge nor the position
    /// walk would line up. A prefix that covers every item leaves no frames: the
    /// suffix is text.
    private static func splitVisionPayload(
        pixels: MLXArray,
        positionIds: MLXArray?,
        frames: [THW]?,
        ids: [Int],
        prefixTokenCount: Int,
        padTokenId: Int,
        mergeSize: Int
    ) -> (pixels: MLXArray, frames: [THW])? {
        // Precomputed position ids describe the full prompt; slicing them is not
        // attempted here.
        guard positionIds == nil else { return nil }
        guard let frames, !frames.isEmpty else { return nil }

        let mergeLength = mergeSize * mergeSize
        guard mergeLength > 0 else { return nil }

        var prefixPadCount = 0
        var totalPadCount = 0
        for (index, id) in ids.enumerated() where id == padTokenId {
            totalPadCount += 1
            if index < prefixTokenCount { prefixPadCount += 1 }
        }

        var padCounts: [Int] = []
        var rowCounts: [Int] = []
        padCounts.reserveCapacity(frames.count)
        rowCounts.reserveCapacity(frames.count)
        // Still images only. A `t > 1` grid is a temporal stack, and `getRopeIndex`
        // is handed `videoGridTHW: nil` for it too, so its positions are degenerate.
        for frame in frames {
            guard frame.t == 1 else { return nil }
            guard frame.product > 0, frame.product % mergeLength == 0 else { return nil }
            padCounts.append(frame.product / mergeLength)
            rowCounts.append(frame.product)
        }

        // The payload must describe exactly the placeholders in the prompt, and the
        // rows must account for the whole pixel buffer. If either is off, the layout
        // is not the one documented above.
        guard padCounts.reduce(0, +) == totalPadCount else { return nil }
        guard pixels.ndim == 2, pixels.dim(0) == rowCounts.reduce(0, +) else { return nil }

        var consumedPads = 0
        var consumedRows = 0
        var droppedItems = 0
        while droppedItems < frames.count, consumedPads < prefixPadCount {
            consumedPads += padCounts[droppedItems]
            consumedRows += rowCounts[droppedItems]
            droppedItems += 1
        }
        // Overshoot means the boundary landed inside a media block.
        guard consumedPads == prefixPadCount else { return nil }

        let remainingFrames = Array(frames[droppedItems...])
        let remainingPixels = pixels[consumedRows ..< pixels.dim(0), 0...]
        return (remainingPixels, remainingFrames)
    }

}
