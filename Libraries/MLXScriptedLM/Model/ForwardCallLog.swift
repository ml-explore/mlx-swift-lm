// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

/// One call into a ``ScriptedLogitsModel``.
public struct ForwardCall: Sendable, Equatable {

    public enum Kind: Sendable, Equatable {
        /// `prepare(_:cache:state:prefill:)`
        case prepare
        /// `callAsFunction(_:cache:state:)`
        case forward
        /// `nextTokenLogits(_:cache:state:)`
        case nextTokenLogits
    }

    /// Input 0 differed from the token the script called for at that position.
    public struct InputMismatch: Sendable, Equatable {
        public let position: Int
        public let expected: Int
        public let actual: Int
    }

    /// The media a `prepare` call received: shapes and grids, not values, so recording it
    /// never waits on the GPU. A scripted model ignores pixels, so this is how a test sees
    /// which media reached the model.
    public struct Media: Sendable, Equatable {

        /// Images or a video, as `LMInput.ProcessedImage` and `ProcessedVideo` carry them.
        public struct Visual: Sendable, Equatable {
            /// The shape of the pixel array.
            public let pixels: [Int]
            /// Each item's time, height, and width, when the processor reports them. Units
            /// are the processor's: Qwen-VL reports patches, Gemma 4 reports pixels.
            public let frames: [THW]?
        }

        /// Audio, as `LMInput.ProcessedAudio` carries it.
        public struct Audio: Sendable, Equatable {
            /// The shape of the features, or of the samples for raw audio.
            public let features: [Int]
            /// The shape of the mask, if there is one.
            public let mask: [Int]?
        }

        public let image: Visual?
        public let video: Visual?
        public let audio: Audio?

        init?(_ input: LMInput) {
            guard input.image != nil || input.video != nil || input.audio != nil else {
                return nil
            }
            image = input.image.map { Visual(pixels: $0.pixels.shape, frames: $0.frames) }
            video = input.video.map { Visual(pixels: $0.pixels.shape, frames: $0.frames) }
            audio = input.audio.map { Audio(features: $0.features.shape, mask: $0.mask?.shape) }
        }
    }

    public let kind: Kind

    /// The absolute position of input 0: the transcript length before the call.
    public let cacheOffsetBefore: Int
    public let inputTokens: [Int]

    /// Tokens the call added to the cache. Less than `inputTokens.count` when `prepare`
    /// leaves a remainder for the iterator.
    public let processedTokenCount: Int

    /// The boosted token for each returned logits row, or `nil` where the row was left as is.
    public let scriptedTokens: [Int?]

    /// The cursor for the last returned row, if it is inside an assistant turn.
    public let cursor: TurnScripts.Cursor?
    public let inputMismatch: InputMismatch?
    public let maskPresent: Bool
    public let hasInboundState: Bool
    /// The media a `prepare` call received, or `nil` for none and for other calls.
    public let media: Media?
}

/// The calls a ``ScriptedLogitsModel`` has received, safe to read from any thread.
public final class ForwardCallLog: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [ForwardCall] = []

    public init() {}

    public var calls: [ForwardCall] {
        lock.withLock { storage }
    }

    public var inputMismatches: [ForwardCall.InputMismatch] {
        calls.compactMap(\.inputMismatch)
    }

    public func removeAll() {
        lock.withLock { storage.removeAll() }
    }

    func append(_ call: ForwardCall) {
        lock.withLock { storage.append(call) }
    }
}
