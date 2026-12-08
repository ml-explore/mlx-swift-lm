// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXVLM

@Suite struct LFM2VLAudioInputTests {
    let processor = LFM2VLProcessor(
        LFM2VLProcessorConfiguration(settings: .init()), tokenizer: LFM2VLTestTokens.tokenizer)
    let audio = UserInput.Audio.url(URL(fileURLWithPath: "/tmp/audio.wav"))

    @Test func audioThrows() async throws {
        // transformers' `Lfm2VlProcessor` has no audio input.
        let inputs = [
            UserInput(prompt: "Hi", audios: [audio]),
            UserInput(chat: [.user("Hi", audios: [audio])]),
        ]
        for input in inputs {
            await #expect(throws: VLMError.processing("LFM2-VL does not accept audio")) {
                _ = try await processor.prepare(input: input)
            }
        }
    }
}
