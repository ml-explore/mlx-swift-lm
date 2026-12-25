// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import MLXScriptedLM
import MLXVLM
import Testing

/// Renders `image` to 8-bit RGBA without color management.
private func pixels(_ image: CIImage) -> [UInt8] {
    let width = Int(image.extent.width)
    let height = Int(image.extent.height)
    var data = [UInt8](repeating: 0, count: width * height * 4)
    let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
    context.render(
        image, toBitmap: &data, rowBytes: width * 4, bounds: image.extent, format: .RGBA8,
        colorSpace: nil)
    return data
}

struct ScriptedMediaTests {

    @Test func `a gradient runs from the first color to the second`() throws {
        let image = ScriptedImage.gradient(.red, .blue, width: 8, height: 2)
        let rgba = try image.rgba()
        #expect(rgba.count == 8 * 2 * 4)
        #expect(Array(rgba[0 ..< 4]) == [255, 0, 0, 255])
        #expect(Array(rgba[28 ..< 32]) == [0, 0, 255, 255])
    }

    @Test(arguments: [ScriptedImage.Source.ciImage, .png, .array])
    func `every image source carries the same pixels`(source: ScriptedImage.Source) throws {
        // A horizontal gradient reads the same whichever way the rows are stored.
        let spec = ScriptedImage.gradient(.red, .blue, width: 40, height: 24, source: source)
        let image = try spec.userInputImage().asCIImage()

        #expect(image.extent.size == CGSize(width: 40, height: 24))
        let rendered = pixels(image)
        let expected = try spec.rgba()
        #expect(rendered.count == expected.count)
        let difference = zip(rendered, expected).map { abs(Int($0) - Int($1)) }.max() ?? 0
        #expect(difference <= 1)
    }

    @Test func `the same image reuses one PNG file`() throws {
        let first = try ScriptedImage.solid(.green, source: .png).userInputImage()
        let second = try ScriptedImage.solid(.green, source: .png, label: "x").userInputImage()
        guard case .url(let firstURL) = first.source, case .url(let secondURL) = second.source
        else {
            Issue.record("expected URL images")
            return
        }
        #expect(firstURL == secondURL)
        #expect(second.label == "x")
    }

    @Test func `video frames are timed by the frame rate`() throws {
        let video = try ScriptedVideo.frames(count: 4, framesPerSecond: 2).userInputVideo()
        guard case .frames(let frames) = video.source else {
            Issue.record("expected decoded frames")
            return
        }
        #expect(frames.map { CMTimeGetSeconds($0.timeStamp) } == [0, 0.5, 1, 1.5])
    }

    @Test func `a tone has the requested length and level`() throws {
        let samples = try ScriptedAudio.tone(440, seconds: 0.5, sampleRate: 8_000).samples()
        #expect(samples.count == 4_000)
        #expect(samples[0] == 0)
        #expect(abs((samples.max() ?? 0) - 0.5) < 0.01)
    }

    @Test func `a WAV file decodes back to the samples`() async throws {
        let spec = ScriptedAudio.tone(440, seconds: 0.25, sampleRate: 16_000, source: .wav)
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        let decoded = try await spec.userInputAudio().asMLXArray(processing: processing)
            .asArray(Float.self)

        let expected = try spec.samples()
        #expect(decoded.count == expected.count)
        let difference = zip(decoded, expected).map { abs($0 - $1) }.max() ?? 1
        #expect(difference < 1e-3)
    }

    @Test func `a user turn makes its media`() throws {
        let user = Transcript.User(
            "look", images: [.solid(.red), .solid(.blue)], videos: [.frames(count: 2)],
            audios: [.silence()])
        let message = try user.chatMessage()
        #expect(message.content == "look")
        #expect(message.images.count == 2)
        #expect(message.videos.count == 1)
        #expect(message.audios.count == 1)
    }

    @Test func `media round-trips through JSON`() throws {
        let json = #"""
            {
              "turns": [
                { "user": { "text": "What is this?",
                    "images": [ { "solid": "red", "width": 32, "height": 48, "source": "png" },
                                { "gradient": ["black", { "red": 0.25, "green": 0.5, "blue": 1 }] } ],
                    "videos": [ { "frames": [ { "solid": "green" }, { "solid": "blue" } ], "fps": 4 } ],
                    "audios": [ { "tone": 220, "seconds": 0.5, "source": "wav" }, { "silence": true } ] } },
                { "assistant": "A red square." },
                { "user": "thanks" }
              ]
            }
            """#
        let decoded = try JSONDecoder().decode(Transcript.self, from: Data(json.utf8))
        let expected = Transcript([
            .user(
                "What is this?",
                images: [
                    .solid(.red, width: 32, height: 48, source: .png),
                    .gradient(.black, ScriptedColor(red: 0.25, green: 0.5, blue: 1)),
                ],
                videos: [
                    ScriptedVideo(frames: [.solid(.green), .solid(.blue)], framesPerSecond: 4)
                ],
                audios: [.tone(220, seconds: 0.5, source: .wav), .silence()]),
            .assistant("A red square."),
            .user("thanks"),
        ])
        #expect(decoded == expected)

        let data = try JSONEncoder().encode(expected)
        #expect(try JSONDecoder().decode(Transcript.self, from: data) == expected)
    }

    @Test func `a template writes the media placeholders in content order`() throws {
        let template = MinimalChatTemplate(media: .qwenVL)
        #expect(template.specialTokens.contains("<|image_pad|>"))

        let message = Qwen2VLMessageGenerator().generate(
            message: .user("What?", images: [try ScriptedImage.solid(.red).userInputImage()]))
        let segments = try template.render(
            messages: [message], tools: nil, additionalContext: nil)
        #expect(
            segments == [
                "<|user|>", "<|vision_start|><|image_pad|><|vision_end|>What?", "<|end|>",
                "<|assistant|>",
            ])
    }

    @Test func `a template without media placeholders rejects media`() throws {
        let message = Qwen2VLMessageGenerator().generate(
            message: .user("What?", images: [try ScriptedImage.solid(.red).userInputImage()]))
        #expect(throws: ScriptedTemplateError.unsupported("image content")) {
            try MinimalChatTemplate().render(
                messages: [message], tools: nil, additionalContext: nil)
        }
        #expect(throws: ScriptedTemplateError.unsupported("image content")) {
            try ChatMLTemplate().render(messages: [message], tools: nil, additionalContext: nil)
        }
    }
}
