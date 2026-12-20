// Copyright © 2026 Apple Inc.

import AVFoundation
import CoreImage
import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXNN
import MLXVLM
import Tokenizers
import XCTest

/// `meta-models/Muse-Glimmer-1.5-30B-INT4`, loaded from Meta's packed layout.
///
/// Set MLX_MUSE_GLIMMER_15_CHECKPOINT to the checkpoint directory. The model takes about
/// 17 GB, so run one test at a time.
final class MuseGlimmer15CheckpointTests: XCTestCase {
    private let tokenizerLoader = #huggingFaceTokenizerLoader()

    private func load() async throws -> (URL, ModelContext) {
        guard let path = ProcessInfo.processInfo.environment["MLX_MUSE_GLIMMER_15_CHECKPOINT"]
        else { throw XCTSkip("Set MLX_MUSE_GLIMMER_15_CHECKPOINT to run this test") }
        let checkpoint = URL(filePath: path)
        let start = Date.timeIntervalSinceReferenceDate
        let context = try await VLMModelFactory.shared.load(
            from: checkpoint, using: tokenizerLoader)
        XCTAssertTrue(context.model is MuseGlimmer)
        print(
            "MuseGlimmer15 load_seconds=\(Date.timeIntervalSinceReferenceDate - start), "
                + "active_gib=\(Double(Memory.activeMemory) / Double(1 << 30))")
        return (checkpoint, context)
    }

    /// The loaded quantized layers against Meta's formula on the stored codes,
    /// `(q + offset) * scale` in groups of 256.
    func testQuantizedLayersReproduceTheTrainedWeights() async throws {
        let (checkpoint, context) = try await load()
        let index = try JSONSerialization.jsonObject(
            with: Data(contentsOf: checkpoint.appending(path: "model.safetensors.index.json")))
        let weightMap = try XCTUnwrap(
            (index as? [String: Any])?["weight_map"] as? [String: String])
        let parameters = Dictionary(uniqueKeysWithValues: context.model.parameters().flattened())

        for (source, loaded) in [
            ("model.language_model.embed_tokens", "language_model.model.embed_tokens"),
            (
                "model.language_model.layers.3.self_attn.q_proj",
                "language_model.model.layers.3.self_attn.q_proj"
            ),
            (
                "model.language_model.layers.10.mlp.down_proj",
                "language_model.model.layers.10.mlp.down_proj"
            ),
            ("lm_head", "language_model.lm_head"),
        ] {
            let file = try XCTUnwrap(weightMap["\(source).weight_packed"])
            let tensors = try loadArrays(url: checkpoint.appending(path: file))
            let packed = try XCTUnwrap(tensors["\(source).weight_packed"])
            let scale = try XCTUnwrap(tensors["\(source).weight_scale"]).asType(.float32)
            let offset = try XCTUnwrap(tensors["\(source).weight_offset"]).asType(.float32)
            let rows = packed.dim(0)
            let codes = stacked([packed & 0x0F, packed >> 4], axis: -1).asType(.float32)
                .reshaped(rows, scale.dim(-1), 256)
            let trained = ((codes + offset[.ellipsis, .newAxis]) * scale[.ellipsis, .newAxis])
                .reshaped(rows, -1)

            let groupSize = 128
            let weights = dequantized(
                try XCTUnwrap(parameters["\(loaded).weight"]),
                scales: try XCTUnwrap(parameters["\(loaded).scales"]).asType(.float32),
                biases: try XCTUnwrap(parameters["\(loaded).biases"]).asType(.float32),
                groupSize: groupSize, bits: 4)

            let step = repeated(scale, count: 256, axis: -1)
            let worst = (abs(weights - trained) / step).max().item(Float.self)
            let relative = (sqrt(((weights - trained) ** 2).sum()) / sqrt((trained ** 2).sum()))
                .item(Float.self)
            print("MuseGlimmer15 \(loaded): max_error_steps=\(worst) relative=\(relative)")
            XCTAssertLessThan(worst, 0.11, loaded)
            XCTAssertLessThan(relative, 0.008, loaded)
        }
    }

    private struct Reply {
        var reasoning = ""
        var text = ""
        var calls: [ToolCall] = []
        var rejected: [RejectedToolCall] = []
        var tokensPerSecond = 0.0
    }

    private func reply(
        _ context: ModelContext, _ message: Chat.Message, tools: [ToolSpec]? = nil,
        processing: UserInput.Processing = .init(), maxTokens: Int = 1024
    ) async throws -> Reply {
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [message], processing: processing, tools: tools,
                additionalContext: ["reasoning_effort": "low"]))
        var parameters = GenerateParameters(maxTokens: maxTokens, temperature: 0)
        parameters.prefillStepSize = 512
        var reply = Reply()
        for await event in try generate(
            input: input, parameters: parameters, context: context, tools: tools)
        {
            switch event {
            case .reasoning(let text): reply.reasoning += text
            case .chunk(let text): reply.text += text
            case .toolCall(let call): reply.calls.append(call)
            case .rejectedToolCall(let rejection): reply.rejected.append(rejection)
            case .info(let info): reply.tokensPerSecond = info.tokensPerSecond
            default: break
            }
        }
        print(
            "MuseGlimmer15 reasoning=\(reply.reasoning.debugDescription)\n"
                + "MuseGlimmer15 text=\(reply.text.debugDescription) "
                + "calls=\(reply.calls.map(\.function)) rejected=\(reply.rejected.count) "
                + "tokens_per_second=\(reply.tokensPerSecond)")
        return reply
    }

    func testAnswersAndCallsToolsThroughTheOnyxProtocol() async throws {
        let (_, context) = try await load()

        let answer = try await reply(
            context, .user("What is the capital of France? Answer in one word."))
        XCTAssertTrue(answer.text.contains("Paris"))

        let weather: ToolSpec = [
            "type": "function",
            "function": [
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": [
                    "type": "object",
                    "properties": ["city": ["type": "string"]],
                    "required": ["city"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
        let call = try await reply(
            context, .user("What is the weather in Rome and in Paris right now?"),
            tools: [weather])
        XCTAssertEqual(call.rejected.count, 0)
        XCTAssertFalse(call.calls.isEmpty)
        XCTAssertTrue(call.calls.allSatisfy { $0.function.name == "get_weather" })
    }

    /// A wide image: the 1.5 position order matters only when the grid is not square.
    func testReadsAWideImage() async throws {
        let (_, context) = try await load()
        let size = CGSize(width: 672, height: 224)
        let left = CIImage(color: CIColor(red: 1, green: 0, blue: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: size.width / 2, height: size.height))
        let right = CIImage(color: CIColor(red: 0, green: 0, blue: 1))
            .cropped(
                to: CGRect(x: size.width / 2, y: 0, width: size.width / 2, height: size.height))
        let image = left.composited(over: right)

        let answer = try await reply(
            context,
            .user(
                "Which color fills the left half of this image, and which fills the right "
                    + "half? Answer in one short sentence.",
                images: [.ciImage(image)]))
        let text = answer.text.lowercased()
        let red = try XCTUnwrap(text.range(of: "red"))
        let blue = try XCTUnwrap(text.range(of: "blue"))
        XCTAssertLessThan(red.lowerBound, blue.lowerBound)
    }

    /// Red for three seconds, then blue. The answer needs the frames in order and the
    /// timestamps that label them.
    func testWatchesAVideo() async throws {
        let (_, context) = try await load()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glimmer-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: url) }
        try await writeVideo(to: url, seconds: 6, size: CGSize(width: 640, height: 360)) {
            $0 < 3 ? CIColor(red: 1, green: 0, blue: 0) : CIColor(red: 0, green: 0, blue: 1)
        }

        let answer = try await reply(
            context,
            .user(
                "What color fills the screen at the start of this video, what color at the "
                    + "end, and at which second does it change? Answer in one short sentence.",
                videos: [.url(url)]))
        let text = answer.text.lowercased()
        let red = try XCTUnwrap(text.range(of: "red"))
        let blue = try XCTUnwrap(text.range(of: "blue"))
        XCTAssertLessThan(red.lowerBound, blue.lowerBound)
        XCTAssertTrue(text.contains("3"), text)
    }

    /// A follow-up reuses the prompt cache: the session splits the cached video off the
    /// prompt instead of encoding and prefilling it again.
    func testFollowUpReusesTheVideoCache() async throws {
        let (_, context) = try await load()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glimmer-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: url) }
        try await writeVideo(to: url, seconds: 20, size: CGSize(width: 1280, height: 720)) {
            $0 < 10 ? CIColor(red: 1, green: 0, blue: 0) : CIColor(red: 0, green: 0, blue: 1)
        }
        let session = ChatSession(
            ModelContainer(context: context),
            generateParameters: GenerateParameters(maxTokens: 512, temperature: 0),
            additionalContext: ["reasoning_effort": "low"])

        var start = Date.timeIntervalSinceReferenceDate
        let first = try await session.respond(
            to: "What color fills the screen at the start of this video? One word.",
            images: [], videos: [.url(url)], audios: [])
        let firstSeconds = Date.timeIntervalSinceReferenceDate - start
        start = Date.timeIntervalSinceReferenceDate
        let second = try await session.respond(
            to: "And at the end of the video? One word.", images: [], videos: [], audios: [])
        let secondSeconds = Date.timeIntervalSinceReferenceDate - start
        print(
            "MuseGlimmer15 first=\(first.debugDescription) seconds=\(firstSeconds) "
                + "second=\(second.debugDescription) seconds=\(secondSeconds)")

        XCTAssertTrue(first.lowercased().contains("red"))
        XCTAssertTrue(second.lowercased().contains("blue"))
        XCTAssertLessThan(secondSeconds, firstSeconds / 4)
    }
}

/// Writes an H.264 clip of solid frames, `color(second)` at each frame.
private func writeVideo(
    to url: URL, seconds: Int, size: CGSize, color: (Double) -> CIColor
) async throws {
    let fps: Int32 = 10
    let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
    let input = AVAssetWriterInput(
        mediaType: .video,
        outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: Int(size.width), AVVideoHeightKey: Int(size.height),
        ])
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
        assetWriterInput: input,
        sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Int(size.width),
            kCVPixelBufferHeightKey as String: Int(size.height),
        ])
    writer.add(input)
    XCTAssertTrue(writer.startWriting())
    writer.startSession(atSourceTime: .zero)
    let renderer = CIContext()
    for frame in 0 ..< seconds * Int(fps) {
        while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(
            nil, Int(size.width), Int(size.height), kCVPixelFormatType_32BGRA, nil, &buffer)
        let pixels = try XCTUnwrap(buffer)
        let image = CIImage(color: color(Double(frame) / Double(fps)))
            .cropped(to: CGRect(origin: .zero, size: size))
        renderer.render(image, to: pixels)
        let time = CMTime(value: Int64(frame), timescale: fps)
        XCTAssertTrue(adaptor.append(pixels, withPresentationTime: time))
    }
    input.markAsFinished()
    await writer.finishWriting()
    XCTAssertEqual(writer.status, .completed)
}
