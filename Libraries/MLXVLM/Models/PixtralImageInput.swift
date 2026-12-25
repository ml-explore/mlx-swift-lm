// Copyright © 2026 Apple Inc.

import CoreImage
import MLX
import MLXLMCommon

/// The image input that Pixtral and Mistral 3 share: the size of the pixels and the tokens
/// that stand for them in the prompt.
struct PixtralImageInput {
    /// Pixels in `[1, C, H, W]` order.
    let pixels: MLXArray
    let frame: THW
    /// The size of the image in tokens.
    let rows: Int
    let columns: Int

    /// - Parameters:
    ///   - longestEdge: larger images are scaled down to it, smaller ones keep their size
    ///   - tokenEdge: the side in pixels of the square that one token covers
    init(
        _ image: CIImage, processing: UserInput.Processing?, longestEdge: Int, tokenEdge: Int,
        mean: (CGFloat, CGFloat, CGFloat), std: (CGFloat, CGFloat, CGFloat)
    ) {
        var image = MediaProcessing.inSRGBToneCurveSpace(image)
        image = MediaProcessing.apply(image, processing: processing)

        (rows, columns) = Self.grid(
            for: image.extent.size, longestEdge: longestEdge, tokenEdge: tokenEdge)
        frame = THW(1, rows * tokenEdge, columns * tokenEdge)

        image = MediaProcessing.resampleBicubic(
            image, to: CGSize(width: frame.w, height: frame.h))
        image = MediaProcessing.normalize(image, mean: mean, std: std)
        pixels = MediaProcessing.asMLXArray(image)
    }

    /// The rows and columns of tokens for an image, rounded up so that no part of it is lost.
    static func grid(
        for size: CGSize, longestEdge: Int, tokenEdge: Int
    ) -> (rows: Int, columns: Int) {
        let ratio = max(1, max(size.width, size.height) / CGFloat(longestEdge))
        func tokens(_ side: CGFloat) -> Int {
            let pixels = max(1, Int((side / ratio).rounded(.down)))
            return (pixels + tokenEdge - 1) / tokenEdge
        }
        return (tokens(size.height), tokens(size.width))
    }

    /// The tokens of the image: `rowBreak` ends every row but the last, `end` ends the last one.
    func tokens(image: Int, rowBreak: Int?, end: Int?) -> [Int] {
        var tokens: [Int] = []
        for row in 1 ... rows {
            tokens.append(contentsOf: repeatElement(image, count: columns))
            if let last = row == rows ? end : rowBreak {
                tokens.append(last)
            }
        }
        return tokens
    }

    /// Puts `imageTokens` in place of the placeholder that the chat template wrote,
    /// or after the BOS token if it wrote none.
    static func expand(
        _ prompt: [Int], placeholder: Int, with imageTokens: [Int], bos: Int?
    ) throws -> [Int] {
        let positions = prompt.indices.filter { prompt[$0] == placeholder }
        guard positions.count <= 1 else {
            throw VLMError.processing(
                "The prompt has \(positions.count) image placeholders for one image.")
        }
        var prompt = prompt
        if let position = positions.first {
            prompt.replaceSubrange(position ... position, with: imageTokens)
        } else {
            let start = prompt.first != nil && prompt.first == bos ? 1 : 0
            prompt.insert(contentsOf: imageTokens, at: start)
        }
        return prompt
    }
}
