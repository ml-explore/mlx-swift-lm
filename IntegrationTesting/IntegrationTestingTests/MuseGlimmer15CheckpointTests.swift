// Copyright © 2026 Apple Inc.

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
        maxTokens: Int = 1024
    ) async throws -> Reply {
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [message], tools: tools,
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
}
