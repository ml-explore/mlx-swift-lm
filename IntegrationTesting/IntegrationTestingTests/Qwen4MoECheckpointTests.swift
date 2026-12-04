// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers
import XCTest

/// The published Qwen4-35B-A3B-4bit checkpoint against mlx-lm on the same weights.
///
/// Export the reference with tools/qwen4-moe-checkpoint-reference.py, then set
/// MLX_QWEN4_MOE_CHECKPOINT to the checkpoint and MLX_QWEN4_MOE_REFERENCE_FILE to the output.
/// The model takes about 32 GB, so run one test at a time.
///
/// MoE routing amplifies bf16 rounding differences in shared kernels, so the tests compare
/// greedy tokens and top-k membership, and only print the logit drift. The tests that apply
/// the chat template need a Jinja parser that accepts `call` as a variable name.
final class Qwen4MoECheckpointTests: XCTestCase {
    private let tokenizerLoader = #huggingFaceTokenizerLoader()

    private func inputs() throws -> (checkpoint: URL, reference: [String: MLXArray]) {
        let environment = ProcessInfo.processInfo.environment
        guard let checkpoint = environment["MLX_QWEN4_MOE_CHECKPOINT"],
            let reference = environment["MLX_QWEN4_MOE_REFERENCE_FILE"]
        else {
            throw XCTSkip(
                "Set MLX_QWEN4_MOE_CHECKPOINT and MLX_QWEN4_MOE_REFERENCE_FILE to run this test")
        }
        return (URL(filePath: checkpoint), try loadArrays(url: URL(filePath: reference)))
    }

    private func loadLLM(_ checkpoint: URL) async throws -> (ModelContext, Qwen4ExpModel) {
        let start = Date.timeIntervalSinceReferenceDate
        let context = try await LLMModelFactory.shared.load(
            from: checkpoint, using: tokenizerLoader)
        let model = try XCTUnwrap(context.model as? Qwen4ExpModel)
        print(
            "Qwen4MoE load_seconds=\(Date.timeIntervalSinceReferenceDate - start), "
                + "active_gib=\(Double(Memory.activeMemory) / Double(1 << 30))")
        return (context, model)
    }

    /// Last-position logits of a prefill in the reference's 127-token chunks.
    private func prefill(_ model: any LanguageModel, _ tokens: MLXArray, cache: [KVCache]) throws
        -> MLXArray
    {
        let length = tokens.dim(-1)
        var output: MLXArray?
        for offset in stride(from: 0, to: length, by: 127) {
            let chunk = tokens[0..., offset ..< min(offset + 127, length)]
            output = model(LMInput.Text(tokens: chunk), cache: cache, state: nil).logits
            eval(output!)
        }
        return try XCTUnwrap(output)[0..., -1].asType(.float32)
    }

    /// Greedy tokens after `logits`, decoding one token at a time.
    private func greedy(
        _ model: any LanguageModel, from logits: MLXArray, cache: [KVCache], steps: Int
    ) -> [Int] {
        var logits = logits
        var tokens: [Int] = []
        for _ in 0 ..< steps {
            let next = argMax(logits, axis: -1)
            tokens.append(next.item(Int.self))
            logits = model(LMInput.Text(tokens: next.reshaped(1, 1)), cache: cache, state: nil)
                .logits[0..., -1].asType(.float32)
            eval(logits)
        }
        return tokens
    }

    private func printDrift(_ label: String, _ logits: MLXArray, _ expected: MLXArray) {
        let error = abs(logits - expected).max().item(Float.self)
        print("Qwen4MoE \(label): logits_max_abs=\(error)")
    }

    private func assertTop5(_ logits: MLXArray, _ expected: MLXArray) {
        let top5 = argSort(-expected, axis: -1)[0..., ..<5].asArray(Int.self)
        XCTAssertTrue(top5.contains(argMax(logits, axis: -1).item(Int.self)), "\(top5)")
    }

    /// The prefill, then decoding the reference's greedy tokens, step by step.
    func testTextModelMatchesPythonPrefillAndDecode() async throws {
        let (checkpoint, reference) = try inputs()
        let (context, model) = try await loadLLM(checkpoint)
        XCTAssertEqual(context.configuration.toolCallFormat, .xmlFunction)

        let tokens = try XCTUnwrap(reference["tokens_19"]).reshaped(1, -1)
        let cache = try model.newCache(parameters: nil)
        let logits = try prefill(model, tokens, cache: cache)
        printDrift("prefill 19", logits, try XCTUnwrap(reference["logits_19"]))
        XCTAssertEqual(
            argMax(logits, axis: -1).item(Int.self),
            argMax(try XCTUnwrap(reference["logits_19"]), axis: -1).item(Int.self))

        let greedy = try XCTUnwrap(reference["greedy_19"]).asArray(Int.self)
        let decoded = try XCTUnwrap(reference["decode_logits_19"])
        for (step, token) in greedy.enumerated() {
            let logits = model(
                LMInput.Text(tokens: MLXArray([Int32(token)]).reshaped(1, 1)), cache: cache,
                state: nil
            ).logits[0..., -1].asType(.float32)
            let expected = decoded[step ..< (step + 1)]
            printDrift("decode \(step)", logits, expected)
            assertTop5(logits, expected)
        }
    }

    /// The 257-token prompt spans three prefill chunks; the 3000-token prompt is longer than
    /// the indexer budget, so QSA picks blocks, and decoding reads only the picked keys. Flat
    /// logits can swap near-tied tokens, so each step's top-1 must stay among the reference's
    /// top 5, decoding the reference's tokens.
    func testTextModelChunkedAndSparsePrefill() async throws {
        let (checkpoint, reference) = try inputs()
        let (_, model) = try await loadLLM(checkpoint)

        for length in [257, 3000] {
            let tokens = try XCTUnwrap(reference["tokens_\(length)"]).reshaped(1, -1)
            let cache = try model.newCache(parameters: nil)
            let logits = try prefill(model, tokens, cache: cache)
            let expected = try XCTUnwrap(reference["logits_\(length)"])
            printDrift("prefill \(length)", logits, expected)
            assertTop5(logits, expected)

            let greedy = try XCTUnwrap(reference["greedy_\(length)"]).asArray(Int.self)
            let decoded = try XCTUnwrap(reference["decode_logits_\(length)"])
            for (step, token) in greedy.enumerated() {
                let logits = model(
                    LMInput.Text(tokens: MLXArray([Int32(token)]).reshaped(1, 1)), cache: cache,
                    state: nil
                ).logits[0..., -1].asType(.float32)
                let expected = decoded[step ..< (step + 1)]
                printDrift("decode \(length) step \(step)", logits, expected)
                assertTop5(logits, expected)
            }
        }
    }

    func testTextModelAnswersLikePython() async throws {
        let (checkpoint, reference) = try inputs()
        let (context, model) = try await loadLLM(checkpoint)

        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the capital of France? Answer in one short sentence.")],
                additionalContext: ["enable_thinking": false]))
        let prompt = try XCTUnwrap(reference["tokens_chat"]).asArray(Int.self)
        XCTAssertEqual(input.text.tokens.asArray(Int.self), prompt, "chat template")

        let cache = try model.newCache(parameters: nil)
        let logits = try prefill(model, input.text.tokens.reshaped(1, -1), cache: cache)
        printDrift("chat prefill", logits, try XCTUnwrap(reference["logits_chat"]))

        // Generation stops at the end of the turn; what the reference decodes after it is noise.
        let endOfTurn = try XCTUnwrap(context.tokenizer.convertTokenToId("<|im_end|>"))
        let reply = try XCTUnwrap(reference["greedy_chat"]).asArray(Int.self)
        let answer = Array(reply.prefix(through: try XCTUnwrap(reply.firstIndex(of: endOfTurn))))
        let generated = greedy(model, from: logits, cache: cache, steps: answer.count)
        print("Qwen4MoE answer: \(context.tokenizer.decode(tokenIds: generated).debugDescription)")
        XCTAssertEqual(generated, answer)
    }

    // MARK: - Images

    private func loadVLM(_ checkpoint: URL) async throws -> ModelContext {
        let start = Date.timeIntervalSinceReferenceDate
        let context = try await VLMModelFactory.shared.load(
            from: checkpoint, using: tokenizerLoader)
        XCTAssertTrue(context.model is Qwen4MoE)
        print(
            "Qwen4MoE VLM load_seconds=\(Date.timeIntervalSinceReferenceDate - start), "
                + "active_gib=\(Double(Memory.activeMemory) / Double(1 << 30))")
        return context
    }

    /// The reference's pixels `[3, H, W]` as the processor's patch rows, and their grid.
    private func patches(_ pixels: MLXArray) -> (MLXArray, THW) {
        let (c, p, m, t) = (pixels.dim(0), 16, 2, 2)
        let (gh, gw) = (pixels.dim(1) / p, pixels.dim(2) / p)
        var x = pixels.reshaped(c, gh / m, m, p, gw / m, m, p).transposed(1, 4, 2, 5, 0, 3, 6)
        x = broadcast(
            expandedDimensions(x, axis: 5), to: [gh / m, gw / m, m, m, c, t, p, p])
        return (x.reshaped(gh * gw, -1), THW(1, gh, gw))
    }

    private func image(_ pixels: MLXArray) -> CIImage {
        let (h, w) = (pixels.dim(0), pixels.dim(1))
        let rgba = concatenated(
            [pixels.asType(.uint8), MLXArray.full([h, w, 1], values: MLXArray(UInt8(255)))],
            axis: -1)
        return CIImage(
            bitmapData: Data(rgba.asArray(UInt8.self)), bytesPerRow: 4 * w,
            size: CGSize(width: w, height: h), format: .RGBA8,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
    }

    private func answer(_ reference: [String: MLXArray], _ key: String, endOfTurn: Int) throws
        -> [Int]
    {
        let reply = try XCTUnwrap(reference[key]).asArray(Int.self)
        return Array(reply.prefix(through: try XCTUnwrap(reply.firstIndex(of: endOfTurn))))
    }

    /// The model on the reference's own pixels and tokens: the vision tower, the image
    /// positions and the QSA layers, without the image processor. The vision tower rounds
    /// differently in bf16, so the answer must name the shapes, not match token for token.
    func testImagePromptMatchesPythonOnTheSamePixels() async throws {
        let (checkpoint, reference) = try inputs()
        let context = try await loadVLM(checkpoint)
        let model = context.model

        let (pixels, grid) = patches(try XCTUnwrap(reference["pixels_image"]))
        let tokens = try XCTUnwrap(reference["tokens_image"]).reshaped(1, -1)
        let input = LMInput(
            text: .init(tokens: tokens), image: .init(pixels: pixels, frames: [grid]))
        let cache = try model.newCache(parameters: nil)
        guard
            case .logits(let output) = try model.prepare(
                input, cache: cache, state: nil, prefill: .init(stepSize: 127))
        else {
            return XCTFail("Qwen4MoE prepare returned tokens for an image prompt")
        }
        let logits = output.logits[0..., -1].asType(.float32)
        let expected = try XCTUnwrap(reference["logits_image"])
        printDrift("image prefill", logits, expected)
        assertTop5(logits, expected)

        let endOfTurn = try XCTUnwrap(context.tokenizer.convertTokenToId("<|im_end|>"))
        let expectedAnswer = try answer(reference, "greedy_image", endOfTurn: endOfTurn)
        let generated = greedy(model, from: logits, cache: cache, steps: 32)
            .prefix { $0 != endOfTurn }
        let text = context.tokenizer.decode(tokenIds: Array(generated))
        print(
            "Qwen4MoE image answer: \(text.debugDescription), Python: "
                + context.tokenizer.decode(tokenIds: expectedAnswer).debugDescription)
        for word in ["red", "circle", "blue", "square", "green"] {
            XCTAssertTrue(text.lowercased().contains(word), "\(word) in \(text)")
        }
    }

    /// The processor gives the reference's tokens; its pixels resample with CoreImage, so
    /// only their drift is printed.
    func testImagePromptThroughTheProcessor() async throws {
        let (checkpoint, reference) = try inputs()
        let context = try await loadVLM(checkpoint)
        let prompt = "What shapes and colors are in this image? Answer in one short sentence."
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user(prompt, images: [.ciImage(image(try XCTUnwrap(reference["image"])))])],
                additionalContext: ["enable_thinking": false]))
        let expected = try XCTUnwrap(reference["tokens_image"]).asArray(Int.self)
        XCTAssertEqual(
            input.text.tokens.asArray(Int.self), expected, "chat template and image tokens")

        let (pixels, grid) = patches(try XCTUnwrap(reference["pixels_image"]))
        let image = try XCTUnwrap(input.image)
        let frames = try XCTUnwrap(image.frames)
        XCTAssertEqual(frames.map { [$0.t, $0.h, $0.w] }, [[grid.t, grid.h, grid.w]])
        let drift = abs(image.pixels.asType(.float32) - pixels).max().item(Float.self)
        print("Qwen4MoE processor pixels: max_abs=\(drift)")

        let cache = try context.model.newCache(parameters: nil)
        guard
            case .logits(let output) = try context.model.prepare(
                input, cache: cache, state: nil, prefill: .init(stepSize: 127))
        else {
            return XCTFail("Qwen4MoE prepare returned tokens for an image prompt")
        }
        let endOfTurn = try XCTUnwrap(context.tokenizer.convertTokenToId("<|im_end|>"))
        let generated = greedy(
            context.model, from: output.logits[0..., -1].asType(.float32), cache: cache,
            steps: 32
        ).prefix { $0 != endOfTurn }
        let text = context.tokenizer.decode(tokenIds: Array(generated))
        print("Qwen4MoE processor answer: \(text.debugDescription)")
        for word in ["red", "circle", "blue", "square", "green"] {
            XCTAssertTrue(text.lowercased().contains(word), "\(word) in \(text)")
        }
    }

    /// A text prompt through the VLM takes the language model's path.
    func testTextPromptThroughTheVisionModel() async throws {
        let (checkpoint, reference) = try inputs()
        let context = try await loadVLM(checkpoint)
        let input = try await context.processor.prepare(
            input: UserInput(
                chat: [.user("What is the capital of France? Answer in one short sentence.")],
                additionalContext: ["enable_thinking": false]))
        XCTAssertEqual(
            input.text.tokens.asArray(Int.self),
            try XCTUnwrap(reference["tokens_chat"]).asArray(Int.self))
        let cache = try context.model.newCache(parameters: nil)
        let logits = try prefill(context.model, input.text.tokens.reshaped(1, -1), cache: cache)
        let endOfTurn = try XCTUnwrap(context.tokenizer.convertTokenToId("<|im_end|>"))
        let answer = try answer(reference, "greedy_chat", endOfTurn: endOfTurn)
        XCTAssertEqual(
            greedy(context.model, from: logits, cache: cache, steps: answer.count), answer)
    }

    /// A text prefix prefilled cold, then the image and the rest warm, against one cold
    /// prefill: the image positions continue from the cache. The text-only prompt split the
    /// same way sets the bound.
    func testWarmImagePrefillMatchesCold() async throws {
        let (checkpoint, reference) = try inputs()
        let context = try await loadVLM(checkpoint)
        let model = context.model
        let (pixels, grid) = patches(try XCTUnwrap(reference["pixels_image"]))
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [grid])

        /// The last logits of a prefill, with the tokens `prepare` leaves to the caller.
        func last(_ input: LMInput, cache: [KVCache]) throws -> MLXArray {
            let logits =
                switch try model.prepare(
                    input, cache: cache, state: nil, prefill: .init(stepSize: 512))
                {
                case .logits(let output): output.logits
                case .tokens(let rest): model(rest, cache: cache, state: nil).logits
                }
            return logits[0..., -1].asType(.float32)
        }
        func drift(_ tokens: MLXArray, image: LMInput.ProcessedImage?, cut: Int) throws -> Float {
            let cold = try last(
                LMInput(text: .init(tokens: tokens), image: image),
                cache: try model.newCache(parameters: nil))
            let cache = try model.newCache(parameters: nil)
            eval(try last(LMInput(tokens: tokens[0..., ..<cut]), cache: cache))
            let warm = try last(
                LMInput(text: .init(tokens: tokens[0..., cut...]), image: image), cache: cache)
            assertTop5(warm, cold)
            return abs(warm - cold).max().item(Float.self)
        }

        // Up to the user turn, before `<|vision_start|>`.
        let tokens = try XCTUnwrap(reference["tokens_image"]).reshaped(1, -1)
        let visionStart = try XCTUnwrap(context.tokenizer.convertTokenToId("<|vision_start|>"))
        let cut = try XCTUnwrap(tokens.asArray(Int.self).firstIndex(of: visionStart)) - 1
        let imageDrift = try drift(tokens, image: image, cut: cut)
        let text = try XCTUnwrap(reference["tokens_chat"]).reshaped(1, -1)
        let textDrift = try drift(text, image: nil, cut: cut)
        print("Qwen4MoE warm prefill drift: image \(imageDrift), text \(textDrift)")
    }

    // MARK: - Generation

    /// The streamed events of one greedy generation.
    private func generate(_ container: ModelContainer, _ input: UserInput, maxTokens: Int)
        async throws -> (reasoning: String, answer: String, toolCalls: [ToolCall])
    {
        let prepared = try await container.prepare(input: input)
        let stream = try await container.generate(
            input: prepared, parameters: .init(maxTokens: maxTokens, temperature: 0))
        var result = (reasoning: "", answer: "", toolCalls: [ToolCall]())
        for await event in stream {
            switch event {
            case .reasoning(let text): result.reasoning += text
            case .chunk(let text): result.answer += text
            case .toolCall(let call): result.toolCalls.append(call)
            default: break
            }
        }
        return result
    }

    /// Reasoning, tool calls, images and video through `ModelContainer.generate`.
    func testGenerationEndToEnd() async throws {
        guard let path = ProcessInfo.processInfo.environment["MLX_QWEN4_MOE_CHECKPOINT"] else {
            throw XCTSkip("Set MLX_QWEN4_MOE_CHECKPOINT to run this test")
        }
        let container = try await VLMModelFactory.shared.loadContainer(
            from: URL(filePath: path), using: tokenizerLoader)

        let sum = try await generate(
            container,
            UserInput(
                prompt: "What is 17 + 25? Answer with the number only.",
                additionalContext: ["reasoning_effort": "low"]),
            maxTokens: 512)
        print("Qwen4MoE reasoning: \(sum.reasoning.debugDescription)")
        print("Qwen4MoE sum: \(sum.answer.debugDescription)")
        XCTAssertFalse(sum.reasoning.isEmpty)
        XCTAssertTrue(sum.answer.contains("42"))
        XCTAssertFalse(sum.answer.contains("<think>") || sum.answer.contains("</think>"))

        let tools: [ToolSpec] = [
            [
                "type": "function",
                "function": [
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": [
                        "type": "object",
                        "properties": ["city": ["type": "string"]],
                        "required": ["city"],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]
        ]
        let weather = try await generate(
            container,
            UserInput(
                chat: [.user("What is the weather in Paris right now?")], tools: tools,
                additionalContext: ["enable_thinking": false]),
            maxTokens: 64)
        print(
            "Qwen4MoE tool calls: \(weather.toolCalls), answer: \(weather.answer.debugDescription)")
        let call = try XCTUnwrap(weather.toolCalls.first)
        XCTAssertEqual(call.function.name, "get_weather")
        XCTAssertEqual(call.function.arguments["city"], .string("Paris"))

        func square(_ color: CIColor) -> CIImage {
            CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 256, height: 256))
        }
        let (red, blue) = (
            square(CIColor(red: 1, green: 0, blue: 0)), square(CIColor(red: 0, green: 0, blue: 1))
        )
        let frames = (0 ..< 4).map {
            VideoFrame(
                image: .ciImage(red), timeStamp: .init(seconds: Double($0), preferredTimescale: 600)
            )
        }
        var video = UserInput(
            prompt: "What color fills this video? Answer with one word.",
            videos: [.frames(frames)], additionalContext: ["enable_thinking": false])
        video.processing.video = .init(targetFrames: 4)
        for (input, color) in [
            (
                UserInput(
                    prompt: "What color is this image? Answer with one word.",
                    images: [.ciImage(red)], additionalContext: ["enable_thinking": false]),
                "red"
            ),
            (
                UserInput(
                    prompt: "What color is the second image? Answer with one word.",
                    images: [.ciImage(red), .ciImage(blue)],
                    additionalContext: ["enable_thinking": false]),
                "blue"
            ),
            (video, "red"),
        ] {
            let answer = try await generate(container, input, maxTokens: 16).answer
            print("Qwen4MoE \(color): \(answer.debugDescription)")
            XCTAssertTrue(answer.lowercased().contains(color), answer)
        }
    }

    // MARK: - MTP

    /// The checkpoint's MTP head drafting for the text and the vision target: most drafts
    /// accepted, and no fallback to plain decoding. Set MLX_QWEN4_MOE_MTP to a directory with
    /// the head's `mtp.safetensors` and a Qwen4 MoE `config.json`.
    func testMTPHeadDraftsForBothTargets() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let checkpoint = environment["MLX_QWEN4_MOE_CHECKPOINT"],
            let head = environment["MLX_QWEN4_MOE_MTP"]
        else {
            throw XCTSkip("Set MLX_QWEN4_MOE_CHECKPOINT and MLX_QWEN4_MOE_MTP to run this test")
        }
        // One target at a time: each holds the whole checkpoint.
        let checkpointURL = URL(filePath: checkpoint)
        let headURL = URL(filePath: head)
        try await assertDrafts(label: "text") { [tokenizerLoader] in
            (
                try await LLMModelFactory.shared.load(from: checkpointURL, using: tokenizerLoader),
                try await MTPDrafterModelFactory.shared.load(from: headURL, using: tokenizerLoader)
            )
        }
        Memory.clearCache()
        try await assertDrafts(label: "vision") { [tokenizerLoader] in
            (
                try await VLMModelFactory.shared.load(from: checkpointURL, using: tokenizerLoader),
                try await MTPDrafterModelFactory.visionLanguage.load(
                    from: headURL, using: tokenizerLoader)
            )
        }
    }

    private func assertDrafts(
        label: String, load: () async throws -> (ModelContext, MTPDrafterContext)
    ) async throws {
        let (target, drafter) = try await load()
        let prompt = MLXArray(
            target.tokenizer.encode(text: "def merge_sort(values: list[int]) -> list[int]:\n"))
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: prompt), mainModel: target.model, drafter: drafter.model,
            parameters: GenerateParameters(maxTokens: 128, temperature: 0), blockSize: 2)
        let start = Date.timeIntervalSinceReferenceDate
        var tokens = [Int]()
        while let token = iterator.next() { tokens.append(token) }
        let seconds = Date.timeIntervalSinceReferenceDate - start
        let acceptance =
            Double(iterator.acceptedDraftTokens) / Double(max(iterator.proposedDraftTokens, 1))
        print(
            "Qwen4MoE MTP \(label): accepted=\(iterator.acceptedDraftTokens)/"
                + "\(iterator.proposedDraftTokens) tokens_per_second=\(Double(tokens.count) / seconds)"
        )
        XCTAssertEqual(tokens.count, 128, label)
        XCTAssertNil(iterator.passthroughReason, label)
        XCTAssertGreaterThan(acceptance, 0.5, label)
    }
}
