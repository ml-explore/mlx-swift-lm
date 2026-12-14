// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// Records the messages the processor hands to the chat template.
private final class RecordingTokenizer: Tokenizer, @unchecked Sendable {
    private(set) var messages: [[String: any Sendable]] = []
    let template: [Int]

    init(template: [Int] = [1, 2, 3]) {
        self.template = template
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        self.messages = messages
        return template
    }
}

struct Inkling2InputTests {

    /// The Inkling 2 chat template replays `reasoning_content` of earlier assistant turns.
    @Test
    func earlierReasoningReachesTheChatTemplate() async throws {
        let tokenizer = RecordingTokenizer()
        let processor = Inkling2Processor(Inkling2ProcessorConfiguration(), tokenizer: tokenizer)
        var answer = Chat.Message.assistant("It is sunny.")
        answer.reasoning = "Check the forecast first."

        _ = try await processor.prepare(
            input: UserInput(prompt: .chat([.user("Weather?"), answer, .user("And tomorrow?")])))

        let assistant = try #require(
            tokenizer.messages.first { $0["role"] as? String == "assistant" })
        #expect(assistant["reasoning_content"] as? String == "Check the forecast first.")
    }

    @Test
    func audioIsRejectedRatherThanDropped() async throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: RecordingTokenizer())
        let audio = UserInput.Audio.url(URL(fileURLWithPath: "/nonexistent/recording.wav"))

        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(
                input: UserInput(prompt: .chat([.user("What is said?", audios: [audio])])))
        }
    }

    /// Messages the caller builds can name an image part without attaching the image.
    @Test
    func anImageTokenWithoutAnImageIsRejected() async throws {
        let configuration = Inkling2ProcessorConfiguration()
        let processor = Inkling2Processor(
            configuration,
            tokenizer: RecordingTokenizer(template: [1, configuration.imageTokenId, 2]))

        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(
                input: UserInput(prompt: .chat([.user("Describe it.")])))
        }
    }

    /// A count mismatch is reported before any image is preprocessed; an empty image would fail
    /// preprocessing with another message.
    @Test
    func imageCountMismatchIsReportedBeforePreprocessing() async throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: RecordingTokenizer(template: [1, 2]))

        do {
            _ = try await processor.prepare(
                input: UserInput(
                    prompt: .chat([.user("Describe it.", images: [.ciImage(.empty())])])))
            Issue.record("expected an error")
        } catch VLMError.processing(let message) {
            #expect(message.contains("image tokens"), "\(message)")
        }
    }

    @Test
    func maximumPixelsHoldsForAOnePixelHighImage() throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: RecordingTokenizer())
        let image = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 4000, height: 1))

        let (_, grid) = try processor.preprocess(
            image: image, processing: UserInput.Processing(maxPixels: 100))

        // 100 x 1 pixels pad to 120 x 40: blocks of 2 x 2 patches of 20 pixels.
        #expect(grid.h == 2)
        #expect(grid.w == 6)
    }

    /// Where an image sits in its coordinate space doesn't change its patches.
    @Test(arguments: [CGPoint(x: 30, y: 0), CGPoint(x: 10000, y: 10000)])
    func translatedImageGivesTheSamePatches(origin: CGPoint) throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: RecordingTokenizer())
        let gradient = CIFilter(
            name: "CILinearGradient",
            parameters: [
                "inputPoint0": CIVector(x: 0, y: 0), "inputPoint1": CIVector(x: 200, y: 100),
                "inputColor0": CIColor(red: 1, green: 0, blue: 0),
                "inputColor1": CIColor(red: 0, green: 0, blue: 1),
            ])!.outputImage!
        let image = gradient.cropped(to: CGRect(x: 0, y: 0, width: 200, height: 100))
        let moved = image.transformed(by: .init(translationX: origin.x, y: origin.y))
        let processing = UserInput.Processing(maxPixels: 2000)

        let (patches, grid) = try processor.preprocess(image: image, processing: processing)
        let (movedPatches, movedGrid) = try processor.preprocess(
            image: moved, processing: processing)

        #expect(movedGrid.h == grid.h && movedGrid.w == grid.w)
        #expect(movedPatches.shape == patches.shape)
        if movedPatches.shape == patches.shape {
            #expect(abs(movedPatches - patches).max().item(Float.self) < 1e-4)
        }
    }
}
