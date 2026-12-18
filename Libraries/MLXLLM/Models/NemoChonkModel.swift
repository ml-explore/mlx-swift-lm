// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXNemoChonk

public typealias NemoChonkConfiguration = MLXNemoChonk.NemoChonkConfiguration
public typealias NemoChonkModel = MLXNemoChonk.NemoChonkModel

extension NemoChonkModel: LLMModel {
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.image == nil, input.video == nil, input.audio == nil else {
            throw NemoChonkTextInputError.unsupportedMedia
        }
        if let message = promptValidationError(input.text, cache: cache) {
            throw NemoChonkTextInputError(message: message)
        }
        return try prepareTextPrompt(input.text, cache: cache, state: state, prefill: prefill)
    }
}

struct NemoChonkTextInputError: LocalizedError {
    static let unsupportedMedia = Self(message: "The text-only NemoChonk model requires text.")

    let message: String

    var errorDescription: String? { message }
}
