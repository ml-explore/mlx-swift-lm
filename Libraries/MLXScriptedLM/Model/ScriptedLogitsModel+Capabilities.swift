// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon

// The library detects these capabilities with `is` and `as?` and changes behavior on them,
// so the scripted model has one exactly when the wrapped model does. Add a conformance
// only when forwarding keeps the script: a capability that produces logits or tokens itself
// needs its own scripted implementation.

/// Splitting picks the media for the suffix. The suffix then goes through `prepare`, which
/// records its tokens and boosts the script.
extension ScriptedLogitsModel: PreparedInputSplitting where Wrapped: PreparedInputSplitting {
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        model.splitPreparedInput(input, droppingFirst: prefixTokenCount)
    }
}

/// The carried state is the wrapped model's, passed through unchanged, so the wrapped model
/// rewinds it. The transcript entry is trimmed with the rest of the cache.
extension ScriptedLogitsModel: ModelStateRewinding where Wrapped: ModelStateRewinding {
    public func rewoundState(
        _ state: LMOutput.State, keeping prefix: [Int], dropping dropped: [Int]
    ) -> LMOutput.State? {
        model.rewoundState(state, keeping: prefix, dropping: dropped)
    }
}
