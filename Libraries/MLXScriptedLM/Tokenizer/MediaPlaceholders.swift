// Copyright © 2026 Apple Inc.

import Foundation

/// The text a template writes for each media content part.
///
/// A real input processor finds these strings in the rendered prompt and expands them, for
/// example one `<|image_pad|>` per image patch. So a scenario that runs a real processor
/// needs the placeholders that processor looks for.
public struct MediaPlaceholders: Sendable, Equatable {
    public var image: String?
    public var video: String?
    public var audio: String?
    /// The markers in the placeholders. They must be atomic special tokens, as in the real
    /// tokenizer.
    public var specialTokens: [String]

    public init(
        image: String? = nil, video: String? = nil, audio: String? = nil,
        specialTokens: [String]
    ) {
        self.image = image
        self.video = video
        self.audio = audio
        self.specialTokens = specialTokens
    }

    /// The Qwen2-VL, Qwen2.5-VL, and Qwen3-VL placeholders.
    public static let qwenVL = MediaPlaceholders(
        image: "<|vision_start|><|image_pad|><|vision_end|>",
        video: "<|vision_start|><|video_pad|><|vision_end|>",
        specialTokens: ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"])

    /// The Gemma 4 placeholders: one image or video token per item. The processor
    /// expands each to begin-of-image, the soft tokens, and end-of-image, by the token
    /// ids in its configuration, so the vocabulary also holds `<|image>` and `<image|>`.
    public static let gemma4 = MediaPlaceholders(
        image: "<|image|>", video: "<|video|>",
        specialTokens: ["<|image|>", "<|video|>", "<|image>", "<image|>"])
}
