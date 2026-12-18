// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import MLXNemoChonk

public typealias NemoChonkConfiguration = MLXNemoChonk.NemoChonkConfiguration
public typealias NemoChonkModel = MLXNemoChonk.NemoChonkModel

extension NemoChonkModel: LLMModel, LLMInputMediaPolicyProviding {
    var requiresTextOnlyInput: Bool { true }

    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard input.image == nil, input.video == nil, input.audio == nil else {
            throw TextOnlyLLMInputError()
        }
        if let message = promptValidationError(input.text, cache: cache) {
            throw NemoChonkTextInputError(message: message)
        }
        return try prepareTextPrompt(input.text, cache: cache, state: state, prefill: prefill)
    }
}

private struct NemoChonkTextInputError: LocalizedError {
    let message: String

    var errorDescription: String? { message }
}
