// Copyright © 2026 Apple Inc.

import Foundation

/// A model that can split its own prepared input at a token boundary, keeping
/// only the media whose placeholders fall in the suffix.
///
/// Conform only if the media encoder computes each item's features independently
/// of the others; otherwise dropping cached items changes the features of the
/// items that remain. `Qwen25VL`, for example, masks each frame to itself and conforms.
public protocol PreparedInputSplitting {

    /// Return the suffix of `input` that begins at `prefixTokenCount`, carrying only
    /// the media whose placeholder tokens lie inside that suffix. A suffix past the
    /// last placeholder carries no media: a text turn after a media turn.
    ///
    /// Returning `nil` means the input cannot be split safely at this boundary and
    /// the caller must fall back to a full prefill. Implementations should return
    /// `nil` rather than guess -- in particular when the boundary falls inside a
    /// media block, when a payload cannot be attributed to individual media items,
    /// or when the input carries state the implementation does not know how to slice.
    ///
    /// - Parameters:
    ///   - input: the prepared input for the full prompt
    ///   - prefixTokenCount: number of leading tokens already represented in the cache
    /// - Returns: an `LMInput` whose tokens are `input`'s tokens after the first
    ///   `prefixTokenCount`, with a media payload consistent with those tokens, or
    ///   `nil` if no such input can be produced.
    func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput?
}

extension LMInput {
    package var carriesMedia: Bool { image != nil || video != nil || audio != nil }

    /// The first `count` tokens with all the media, for a caller that knows the media lie there.
    package func prefix(_ count: Int) -> LMInput {
        LMInput(
            text: text[.ellipsis, ..<count], image: image, video: video, audio: audio,
            multimodalTokenTypes: multimodalTokenTypes?[.ellipsis, ..<count])
    }
}

extension LanguageModel {
    /// Whether all the media in `input` lie before `position`. Only the model's own split can
    /// tell, so a model that cannot split answers `false` for any input that carries media.
    package func allMedia(of input: LMInput, precede position: Int) -> Bool {
        guard input.carriesMedia else { return true }
        guard position > 0,
            let suffix = (self as? PreparedInputSplitting)?.splitPreparedInput(
                input, droppingFirst: position)
        else { return false }
        return !suffix.carriesMedia
    }
}
