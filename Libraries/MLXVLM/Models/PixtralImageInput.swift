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
    ///
    /// A placeholder that a message spells out is text, in any turn of the conversation. The
    /// template's own is the one that `withoutImage`, the same prompt for the conversation
    /// without its image, does not have, and the others are written as `spelling`.
    ///
    /// - Parameters:
    ///   - spelling: tokens of the placeholder's characters that are not the placeholder
    static func expand(
        _ prompt: [Int], placeholder: Int, with imageTokens: [Int], bos: Int?,
        spelling: [Int] = [], withoutImage: (() throws -> [Int])? = nil
    ) throws -> [Int] {
        let positions = prompt.indices.filter { prompt[$0] == placeholder }
        var own = positions.first
        if positions.count > 1 {
            let error = VLMError.processing(
                "The prompt has \(positions.count) image placeholders for one image.")
            guard let withoutImage, !spelling.isEmpty, !spelling.contains(placeholder) else {
                throw error
            }
            let text = try withoutImage()
            let first =
                zip(prompt, text).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                ?? min(prompt.count, text.count)
            guard first < prompt.count, prompt[first] == placeholder,
                text.filter({ $0 == placeholder }).count == positions.count - 1
            else { throw error }
            own = first
        }
        var expanded: [Int] = []
        expanded.reserveCapacity(prompt.count + imageTokens.count)
        if own == nil, let first = prompt.first, first == bos {
            expanded.append(first)
            expanded.append(contentsOf: imageTokens)
            expanded.append(contentsOf: prompt.dropFirst())
            return expanded
        }
        if own == nil {
            return imageTokens + prompt
        }
        for (index, token) in prompt.enumerated() {
            if index == own {
                expanded.append(contentsOf: imageTokens)
            } else if token == placeholder {
                expanded.append(contentsOf: spelling)
            } else {
                expanded.append(token)
            }
        }
        return expanded
    }

    /// Tokens of the characters of `placeholder` that the tokenizer does not read as the
    /// placeholder, or none if it has no such spelling.
    static func spelling(of placeholder: String, id: Int, tokenizer: any Tokenizer) -> [Int] {
        guard placeholder.count > 1 else { return [] }
        let tokens =
            tokenizer.encode(text: String(placeholder.dropLast()), addSpecialTokens: false)
            + tokenizer.encode(text: String(placeholder.suffix(1)), addSpecialTokens: false)
        return tokens.contains(id) ? [] : tokens
    }

    /// `messages` without their image parts.
    static func withoutImages(_ messages: [[String: any Sendable]]) -> [[String: any Sendable]] {
        messages.map { message in
            guard let parts = message["content"] as? [any Sendable] else { return message }
            var message = message
            message["content"] = parts.filter {
                (($0 as? [String: any Sendable])?["type"] as? String) != "image"
            }
            return message
        }
    }
}
