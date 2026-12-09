// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Splits a prompt whose images each own one run of placeholder tokens, in prompt order.
///
/// Used by the ``PreparedInputSplitting`` conformances of models that encode each image on
/// its own. The model states which payload layout it has; these helpers check the input
/// against it and return `nil` for anything else.
enum ImagePromptSplit {

    /// The suffix text of an image-only `input` and the images it keeps, or `nil` when the
    /// cut cannot match a cold prefill.
    ///
    /// Each image owns one run of `imageTokenId` placeholders, in order. A cut inside a
    /// run is refused: the cached half of the image could not attend to the other half.
    /// A cut past the last run keeps no images.
    static func text(
        of input: LMInput,
        droppingFirst prefixTokenCount: Int,
        imageCount: Int,
        imageTokenId: Int,
        otherMediaTokenIds: [Int?]
    ) -> (text: LMInput.Text, keptImages: Range<Int>)? {
        guard input.video == nil, input.audio == nil, imageCount > 0 else { return nil }

        let tokens = input.text.tokens
        guard tokens.ndim == 2, tokens.dim(0) == 1 else { return nil }
        let ids = tokens.asArray(Int.self)
        guard prefixTokenCount > 0, prefixTokenCount < ids.count else { return nil }

        // A mask that masks nothing can be sliced with the tokens; anything else is real padding.
        guard input.text.masksNothing else { return nil }
        // Placeholders for media this input carries no payload for.
        for tokenId in otherMediaTokenIds.compactMap({ $0 }) where ids.contains(tokenId) {
            return nil
        }

        var runs: [Range<Int>] = []
        var index = 0
        while index < ids.count {
            guard ids[index] == imageTokenId else {
                index += 1
                continue
            }
            let start = index
            while index < ids.count, ids[index] == imageTokenId { index += 1 }
            runs.append(start ..< index)
        }
        guard runs.count == imageCount else { return nil }
        let cutsAnImage = runs.contains {
            $0.lowerBound < prefixTokenCount && prefixTokenCount < $0.upperBound
        }
        guard !cutsAnImage else { return nil }

        let dropped = runs.prefix { $0.upperBound <= prefixTokenCount }.count
        let suffixIds = Array(ids[prefixTokenCount...])
        let suffixTokens = MLXArray(suffixIds).expandedDimensions(axis: 0)
        let suffixMask = input.text.mask.map { ones([1, suffixIds.count]).asType($0.dtype) }
        return (LMInput.Text(tokens: suffixTokens, mask: suffixMask), dropped ..< imageCount)
    }

    /// `input` split at `prefixTokenCount` when each image is one slice of `pixels` along
    /// axis 0, with one frame each when the payload has frames.
    ///
    /// Returns `nil` for precomputed position ids, which describe the whole prompt, and for
    /// every case ``text(of:droppingFirst:imageCount:imageTokenId:otherMediaTokenIds:)`` refuses.
    static func rows(
        _ input: LMInput,
        droppingFirst prefixTokenCount: Int,
        imageTokenId: Int,
        otherMediaTokenIds: [Int?] = []
    ) -> LMInput? {
        guard let image = input.image, image.positionIds == nil else { return nil }
        let imageCount = image.pixels.dim(0)
        if let frames = image.frames, frames.count != imageCount { return nil }

        guard
            let split = text(
                of: input, droppingFirst: prefixTokenCount, imageCount: imageCount,
                imageTokenId: imageTokenId, otherMediaTokenIds: otherMediaTokenIds)
        else { return nil }

        let kept = split.keptImages
        return LMInput(
            text: split.text,
            image: kept.isEmpty
                ? nil
                : LMInput.ProcessedImage(
                    pixels: image.pixels[kept.lowerBound ..< kept.upperBound],
                    frames: image.frames.map { Array($0[kept]) }))
    }
}
