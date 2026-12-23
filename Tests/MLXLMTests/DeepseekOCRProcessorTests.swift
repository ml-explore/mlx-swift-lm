// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@_spi(Testing) @testable import MLXVLM

final class DeepseekOCRProcessorTests: XCTestCase {

    func testMessageGeneratorUsesCheckpointCompatibleStringContent() {
        let input = UserInput(
            chat: [
                .system("You are an OCR assistant."),
                .user(
                    "Parse both pages.",
                    images: [
                        .ciImage(makeSolidImage(width: 8, height: 8, color: .red)),
                        .ciImage(makeSolidImage(width: 8, height: 8, color: .blue)),
                    ]),
            ])

        let messages = DeepseekOCRMessageGenerator().generate(from: input)

        XCTAssertEqual(messages.count, 2)
        XCTAssertEqual(messages[0]["content"] as? String, "You are an OCR assistant.")
        XCTAssertEqual(messages[1]["content"] as? String, "<image>\n<image>\nParse both pages.")
        XCTAssertNil(messages[1]["content"] as? [[String: any Sendable]])
    }

    func testMessageGeneratorPreservesExplicitImagePlaceholders() {
        let input = UserInput(
            prompt: .text("before<image>after"),
            images: [.ciImage(makeSolidImage(width: 8, height: 8, color: .red))])

        let messages = DeepseekOCRMessageGenerator().generate(from: input)

        XCTAssertEqual(messages[0]["content"] as? String, "before<image>after")
    }

    func testGundamModeMatchesExpectedCropMetadataAndTokenMask() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "Describe this page.",
            images: [.ciImage(makeSolidImage(width: 800, height: 400, color: .red))])

        let prepared = try await processor.internalPrepare(input: input)

        XCTAssertEqual(prepared.mode, .gundam)
        XCTAssertEqual(prepared.pixelValues.shape, [1, 3, 1024, 1024])
        XCTAssertEqual(prepared.localCrops.shape, [2, 3, 640, 640])
        XCTAssertEqual(prepared.imagesSpatialCrop.map { [$0.w, $0.h] }, [[2, 1]])
        XCTAssertEqual(prepared.imagesSeqMask.asType(.int32).sum().item(Int.self), 483)
        // Chat-template tokens with its image placeholder expanded to the lattice.
        XCTAssertEqual(prepared.inputIds.shape[0], 1)
        XCTAssertEqual(prepared.inputIds[0, 0].item(Int.self), 0)
        XCTAssertEqual(prepared.imagesSeqMask[0, 0].item(Bool.self), false)
        let firstImageTokenIndex = try XCTUnwrap(
            (0 ..< prepared.inputIds.shape[1]).first {
                prepared.imagesSeqMask[0, $0].item(Bool.self)
            })
        XCTAssertEqual(prepared.inputIds[0, firstImageTokenIndex].item(Int.self), 999)
        XCTAssertEqual(firstImageTokenIndex, 1)
        let lastImageTokenIndex = try XCTUnwrap(
            (0 ..< prepared.inputIds.shape[1]).last {
                prepared.imagesSeqMask[0, $0].item(Bool.self)
            })
        XCTAssertNotEqual(prepared.inputIds[0, lastImageTokenIndex + 1].item(Int.self), 999)
        XCTAssertEqual(prepared.imagesSeqMask[0, lastImageTokenIndex + 1].item(Bool.self), false)
        XCTAssertGreaterThanOrEqual(prepared.inputIds.shape[1], 484)

        let globalPixels = prepared.pixelValues.asType(.float32)
        let localPixels = prepared.localCrops.asType(.float32)
        XCTAssertLessThan(globalPixels.sum().item(Float.self), -100_000)
        XCTAssertLessThan(localPixels.sum().item(Float.self), -500_000)
    }

    func testGundamTilesRunTopToBottomAsPythonCrops() async throws {
        let processor = try makeProcessor()
        // Red top half over a blue bottom half. Core Image puts y = 0 at the bottom.
        let page = makeSolidImage(width: 400, height: 400, color: .red)
            .transformed(by: .init(translationX: 0, y: 400))
            .composited(over: makeSolidImage(width: 400, height: 400, color: .blue))
        let input = UserInput(prompt: "Describe this page.", images: [.ciImage(page)])

        let prepared = try await processor.internalPrepare(input: input)

        XCTAssertEqual(prepared.imagesSpatialCrop.map { [$0.w, $0.h] }, [[1, 2]])
        let tiles = prepared.localCrops.asType(.float32)
        let red = tiles[0..., 0].mean(axes: [1, 2])
        let blue = tiles[0..., 2].mean(axes: [1, 2])
        XCTAssertGreaterThan(red[0].item(Float.self), blue[0].item(Float.self))
        XCTAssertGreaterThan(blue[1].item(Float.self), red[1].item(Float.self))
    }

    /// Byte sums per channel of mlx-vlm 0.8.0's views of a 900x700 pattern, from Pillow:
    /// `ImageOps.pad(image, (1024, 1024), color=(127, 127, 127))`, `dynamic_preprocess`'s six
    /// tiles, and base mode's `ImageOps.pad(image.resize((640, 640)), ...)`.
    func testViewsMatchPillowBytes() async throws {
        let processor = try makeProcessor()
        var bytes = [UInt8]()
        for y in 0 ..< 700 {
            for x in 0 ..< 900 {
                for c in 0 ..< 3 { bytes.append(UInt8((x * 3 + y * 5 + c * 85) % 256)) }
            }
        }
        let page = UserInput.Image.array(MLXArray(bytes, [700, 900, 3]))
        func sums(_ views: MLXArray) -> [[Int]] {
            let restored = round((views.asType(.float32) * 0.5 + 0.5) * 255).asType(.int32)
            let flat = restored.sum(axes: [2, 3]).asArray(Int32.self).map(Int.init)
            return stride(from: 0, to: flat.count, by: 3).map { Array(flat[$0 ..< $0 + 3]) }
        }

        let gundam = try await processor.internalPrepare(
            input: UserInput(prompt: "Free OCR.", images: [page]))
        XCTAssertEqual(gundam.imagesSpatialCrop.map { [$0.w, $0.h] }, [[3, 2]])
        XCTAssertEqual(sums(gundam.pixelValues), [[133_597_542, 133_595_618, 133_537_215]])
        XCTAssertEqual(
            sums(gundam.localCrops),
            [
                [52_279_672, 52_226_212, 52_163_574], [52_159_059, 52_227_013, 52_282_235],
                [52_289_658, 52_214_155, 52_174_318], [52_223_128, 52_286_151, 52_163_690],
                [52_219_561, 52_171_160, 52_286_218], [52_234_753, 52_275_866, 52_155_469],
            ])

        let base = try await processor.internalPrepare(
            input: UserInput(
                prompt: "Free OCR.", images: [page],
                additionalContext: DeepseekOCRProcessor.modeContext(.base)))
        XCTAssertEqual(sums(base.pixelValues), [[52_234_331, 52_233_397, 52_204_267]])
    }

    func testBaseModeIsSelectableAndUsesSingleViewTokenGrid() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "Describe this page.",
            images: [.ciImage(makeSolidImage(width: 800, height: 400, color: .red))],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let prepared = try await processor.internalPrepare(input: input)

        XCTAssertEqual(prepared.mode, .base)
        XCTAssertEqual(prepared.pixelValues.shape, [1, 3, 640, 640])
        XCTAssertEqual(prepared.imagesSpatialCrop.map { [$0.w, $0.h] }, [[1, 1]])
        XCTAssertEqual(prepared.localCrops.shape, [1, 3, 1024, 1024])
        XCTAssertEqual(prepared.imagesSeqMask.asType(.int32).sum().item(Int.self), 111)
        XCTAssertEqual(prepared.inputIds.shape[0], 1)
        XCTAssertEqual(prepared.inputIds[0, 0].item(Int.self), 0)
        XCTAssertGreaterThanOrEqual(prepared.inputIds.shape[1], 112)
    }

    func testPrepareBaseModeOmitsLocalCropsFromLMInput() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "document parsing.",
            images: [.ciImage(makeSolidImage(width: 800, height: 400, color: .red))],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let lmInput = try await processor.prepare(input: input)

        XCTAssertEqual(lmInput.image?.pixels.shape, [1, 3, 640, 640])
        XCTAssertEqual(lmInput.image?.frames?.map { [$0.t, $0.h, $0.w] }, [[1, 1, 1]])
        XCTAssertNil(lmInput.image?.positionIds)
        XCTAssertNil(lmInput.video, "base mode must not pack gundam local crops into video")
    }

    /// Python's crop-off path runs `image.resize((640, 640))` before `ImageOps.pad`, so a
    /// single page fills the square; multipage base (1024) is still letterboxed.
    func testBaseModeStretchesASinglePageAndPadsMultipage() async throws {
        let processor = try makeProcessor()
        let page = makeSolidImage(width: 800, height: 400, color: .red)
        let single = try await processor.internalPrepare(
            input: UserInput(
                prompt: "Free OCR.", images: [.ciImage(page)],
                additionalContext: DeepseekOCRProcessor.modeContext(.base)))
        let multi = try await processor.internalPrepare(
            input: UserInput(
                prompt: "Multi page parsing.", images: [.ciImage(page), .ciImage(page)],
                additionalContext: DeepseekOCRProcessor.modeContext(.base)))

        // Red is +1 after normalization; the pad colour is about 0.
        let singleRed = single.pixelValues.asType(.float32)[0, 0]
        XCTAssertGreaterThan(singleRed[0].mean().item(Float.self), 0.9)
        XCTAssertGreaterThan(singleRed[639].mean().item(Float.self), 0.9)
        let multiRed = multi.pixelValues.asType(.float32)[0, 0]
        XCTAssertLessThan(abs(multiRed[0].mean().item(Float.self)), 0.1)
        XCTAssertGreaterThan(multiRed[512].mean().item(Float.self), 0.9)
    }

    func testPrepareGundamModePacksLocalCropsIntoVideo() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "document parsing.",
            images: [.ciImage(makeSolidImage(width: 800, height: 400, color: .red))])

        let lmInput = try await processor.prepare(input: input)

        XCTAssertEqual(lmInput.image?.pixels.shape, [1, 3, 1024, 1024])
        // One tile grid per page: (tiles, tilesHigh, tilesWide) for the 800×400 page.
        XCTAssertEqual(lmInput.image?.frames?.map { [$0.t, $0.h, $0.w] }, [[2, 1, 2]])
        XCTAssertNil(lmInput.image?.positionIds)
        XCTAssertEqual(lmInput.video?.pixels.shape, [2, 3, 640, 640])
    }

    func testPrepareCarriesOneTileGridPerPageInImageFrames() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "Multi page parsing.",
            images: [
                .ciImage(makeSolidImage(width: 800, height: 400, color: .red)),
                .ciImage(makeSolidImage(width: 400, height: 800, color: .blue)),
            ])

        let lmInput = try await processor.prepare(input: input)

        XCTAssertEqual(lmInput.image?.pixels.shape, [2, 3, 1024, 1024])
        XCTAssertEqual(
            lmInput.image?.frames?.map { [$0.t, $0.h, $0.w] }, [[2, 1, 2], [2, 2, 1]],
            "landscape page tiles 2 wide, portrait page tiles 2 high")
        XCTAssertEqual(
            lmInput.video?.pixels.shape, [4, 3, 640, 640],
            "local tiles of both pages are concatenated in page order")
    }

    /// The model reads each page's tile grid from `image.frames`: a hand-built LMInput
    /// with a 2×1 grid must send the two local tiles through the projector as one batch,
    /// after the global view. The projector probe records the shapes.
    func testPrefillDerivesLocalTileBatchFromImageFrames() throws {
        let model = try makeModel()
        let probe = ProbeLinear(2048, 32)
        model.update(modules: ModuleChildren.unflattened([("projector.layers", probe as Module)]))

        let tokens = MLXArray([Int32(0), Int32(20), Int32(21)]).reshaped(1, 3)
        let lmInput = LMInput(
            text: .init(tokens: tokens, mask: ones(like: tokens).asType(.int8)),
            image: .init(pixels: zeros([1, 3, 256, 256]), frames: [THW(2, 1, 2)]),
            video: .init(pixels: zeros([2, 3, 192, 192])))

        let result = try model.prepare(
            lmInput, cache: try model.newCache(parameters: nil), state: nil, prefill: .init())
        guard case .logits = result else {
            return XCTFail("expected prefill logits, got \(result)")
        }

        // One token per 64² pixels: the 256² global view → 16, the 192² tiles → 9 each.
        XCTAssertEqual(probe.inputShapes, [[1, 16, 2048], [2, 9, 2048]])
    }

    /// Python `get_input_embeddings` assigns `input_embeds[idx, image_indices] = features`:
    /// the k-th image token takes feature k even when text separates the page lattices
    /// (one `<image>` placeholder per page), which a first-index pad would misalign.
    func testMergeAssignsImageFeaturesToImageTokenPositionsInOrder() throws {
        let model = try makeModel(configJSON: Self.mergeModelConfigJSON)
        let image = 999
        let ids = [5, image, image, image, 6, image, image, 7]
        let inputIds = MLXArray(ids.map { Int32($0) }).reshaped(1, ids.count)
        let hiddenSize = 32
        let features = stacked((0 ..< 5).map { MLXArray.ones([hiddenSize]) * Float($0 + 1) })[
            .newAxis]

        let merged = model.mergeInputIdsWithImageFeatures(
            inputIds: inputIds, imageFeatures: features)

        let embedding = try XCTUnwrap(
            model.parameters().flattened().first { $0.0 == "model.embed_tokens.weight" }?.1)
        XCTAssertEqual(merged.shape, [1, ids.count, hiddenSize])
        var featureIndex = 0
        for (position, token) in ids.enumerated() {
            let expected: MLXArray
            if token == image {
                expected = features[0, featureIndex]
                featureIndex += 1
            } else {
                expected = embedding[token]
            }
            XCTAssertTrue(
                allClose(merged[0, position], expected).item(Bool.self),
                "position \(position) (token \(token)) must carry feature/embedding")
        }
    }

    func testPrepareTextOnlyReturnsChatTemplateTokensWithoutAnImage() async throws {
        let processor = try makeProcessor()
        let input = UserInput(prompt: "document parsing.")

        let lmInput = try await processor.prepare(input: input)

        XCTAssertNil(lmInput.image, "a text-only prompt must not fabricate an image")
        XCTAssertNil(lmInput.video)
        // BOS from the processor, then the template's tokens: a synthetic id per word and
        // one per whitespace character. The template's own trailing separator is rendered and
        // then dropped again, as mlx-vlm's `process_one` drops it under `inference_mode`.
        XCTAssertEqual(lmInput.text.tokens.shape, [1, 4])
        XCTAssertEqual(lmInput.text.tokens.asArray(Int32.self), [0, 20, 900, 22])
        XCTAssertEqual(lmInput.text.mask?.asArray(Int8.self), [1, 1, 1, 1])
    }

    /// Both packs drop the template's trailing separator: DeepSeek's `process_one` does under
    /// `inference_mode`, and mlx-vlm and the authors end the Unlimited prompt at the text.
    func testBothPacksDropTheTemplateSeparator() async throws {
        let input = UserInput(prompt: "document parsing.")

        let deepseek = try await makeProcessor().prepare(input: input)
        let unlimited = try await makeUnlimitedProcessor().prepare(input: input)

        let deepseekIds = deepseek.text.tokens.asArray(Int32.self).map(Int.init)
        XCTAssertEqual(deepseekIds, [0, 20, 900, 22])
        XCTAssertEqual(unlimited.text.tokens.asArray(Int32.self).map(Int.init), deepseekIds)
    }

    /// mlx-vlm 0.8.0 ends the Unlimited image prompt at `parsing.` with no separator id.
    func testUnlimitedImagePromptEndsAtThePromptText() async throws {
        let input = UserInput(
            prompt: "document parsing.",
            images: [.ciImage(makeSolidImage(width: 200, height: 200, color: .red))],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let prepared = try await makeUnlimitedProcessor().internalPrepare(input: input)

        // `<image>document parsing.`: the lattice's last image id, then `document`, a space
        // and `parsing.`, as in the probe's `..., 34030, 76466, 16`.
        let ids = prepared.inputIds.asArray(Int32.self).map(Int.init)
        XCTAssertEqual(Array(ids.suffix(4)), [999, 21, DeterministicTokenizer.whitespaceId, 23])
    }

    /// The trim drops only a whitespace separator: a template that renders no trailing space
    /// keeps its last token in both packs.
    func testTemplateWithoutTrailingSpaceKeepsItsLastToken() async throws {
        let tokenizer = DeterministicTokenizer(templateSeparator: "")
        let input = UserInput(prompt: "document parsing.")

        for processor in [
            try makeProcessor(tokenizer: tokenizer),
            try makeUnlimitedProcessor(tokenizer: tokenizer),
        ] {
            let prepared = try await processor.prepare(input: input)
            XCTAssertEqual(prepared.text.tokens.asArray(Int32.self), [0, 20, 900, 22])
        }
    }

    /// `processing_unlimitedocr.py:175` passes `max_num=32`, so an Unlimited caller who names
    /// no cap still gets 32.
    func testUnlimitedTilesAtItsOwnCapWhenTheCallerNamesNone() async throws {
        // A 1:10 strip: capped at 9 tiles it cannot cover the page, at 32 it can.
        let strip = makeSolidImage(width: 640, height: 6400, color: .gray)
        let input = UserInput(prompt: "document parsing.", images: [.ciImage(strip)])

        let deepseek = try await makeProcessor().internalPrepare(input: input)
        let unlimited = try await makeUnlimitedProcessor().internalPrepare(input: input)

        XCTAssertEqual(
            deepseek.localCrops.shape[0], 9,
            "DeepSeek-OCR's own cap is 9")
        XCTAssertEqual(
            unlimited.localCrops.shape[0], 10,
            "Unlimited-OCR covers the 1:10 strip with ten tiles; DeepSeek's cap stops at nine")

        // The caller still wins over the pack default, in both directions.
        let capped = UserInput(
            prompt: "document parsing.", images: [.ciImage(strip)],
            additionalContext: [DeepseekOCRProcessor.maxNumTilesContextKey: 9])
        let unlimitedCapped = try await makeUnlimitedProcessor().internalPrepare(input: capped)
        XCTAssertEqual(unlimitedCapped.localCrops.shape[0], 9)
    }

    func testPrepareRejectsVideoInputInsteadOfDroppingIt() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "document parsing.",
            videos: [.url(URL(fileURLWithPath: "/dev/null"))])

        do {
            _ = try await processor.prepare(input: input)
            XCTFail("expected VLMError.processing for a video input")
        } catch VLMError.processing(let details) {
            XCTAssertTrue(details.contains("video"), details)
        }
    }

    func testInternalPrepareRequiresAnImage() async throws {
        let processor = try makeProcessor()

        do {
            _ = try await processor.internalPrepare(input: UserInput(prompt: "document parsing."))
            XCTFail("expected VLMError.imageRequired for a text-only prompt")
        } catch VLMError.imageRequired {
            // expected
        }
    }

    /// swift-transformers encodes the rendered chat template with `addSpecialTokens: false`,
    /// while Python's `tokenize_with_images` always prepends BOS. Without it both DeepSeek-OCR
    /// and Unlimited-OCR packs ignore the page and emit a degenerate enumeration.
    func testImagePromptStartsWithTheTokenizerBOSFollowedByTheTemplateTokens() async throws {
        let tokenizer = DeterministicTokenizer(bosId: 7)
        let processor = try makeProcessor(tokenizer: tokenizer)
        let input = UserInput(
            prompt: "document parsing.",
            images: [.ciImage(makeSolidImage(width: 200, height: 200, color: .red))],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let prepared = try await processor.internalPrepare(input: input)

        let ids = prepared.inputIds.asArray(Int32.self).map(Int.init)
        let template = try tokenizer.applyChatTemplate(
            messages: DeepseekOCRMessageGenerator().generate(from: input))
        XCTAssertEqual(
            template, [999, 900, 22, 900, 24, 900],
            "the template itself must not carry BOS")
        XCTAssertEqual(ids.first, 7, "BOS comes from the tokenizer, not Python's literal 0")
        XCTAssertEqual(prepared.imagesSeqMask[0, 0].item(Bool.self), false)
        // Template tokens follow, less the trailing separator the DeepSeek pack trims;
        // only the placeholder expands to the lattice.
        XCTAssertEqual(
            ids.filter { $0 != 999 },
            [7] + template.filter { $0 != 999 }.dropLast(),
            "the rendered separator is dropped, every other template token is kept")
        XCTAssertEqual(ids.count(where: { $0 == 999 }), 111)
    }

    func testTextOnlyPromptStartsWithTheTokenizerBOSFollowedByTheTemplateTokens() async throws {
        let tokenizer = DeterministicTokenizer(bosId: 7)
        let processor = try makeProcessor(tokenizer: tokenizer)
        let input = UserInput(prompt: "document parsing.")

        let lmInput = try await processor.prepare(input: input)

        let template = try tokenizer.applyChatTemplate(
            messages: DeepseekOCRMessageGenerator().generate(from: input))
        XCTAssertEqual(
            template, [20, 900, 22, 900],
            "the template itself must not carry BOS")
        XCTAssertEqual(
            lmInput.text.tokens.asArray(Int32.self).map(Int.init), [7] + template.dropLast(),
            "BOS, the template's tokens, and no trailing separator")
    }

    /// mlx-vlm's `deepseekocr` entry is `MessageFormat.IMAGE_TOKEN_NEWLINE`, whose token
    /// is `"<image>\n"`, prefixed once per image: `prefix = token * num_images` then the
    /// prompt. The newline is its own token, so dropping it shifts every position after
    /// the lattice away from the Python reference. This is the generator's default, so
    /// a processor built without naming a pack renders the DeepSeek-OCR shape.
    func testDeepseekPlaceholdersCarryPythonsNewlinePerImage() {
        let generator = DeepseekOCRMessageGenerator()
        XCTAssertEqual(generator.imagePlaceholder, .perImageWithNewline)

        let one = generator.generate(
            from: UserInput(
                prompt: "document parsing.",
                images: [.ciImage(makeSolidImage(width: 8, height: 8, color: .red))]))
        XCTAssertEqual(one[0]["content"] as? String, "<image>\ndocument parsing.")

        let two = generator.generate(
            from: UserInput(
                prompt: "Multi page parsing.",
                images: [
                    .ciImage(makeSolidImage(width: 8, height: 8, color: .red)),
                    .ciImage(makeSolidImage(width: 8, height: 8, color: .green)),
                ]))
        XCTAssertEqual(
            two[0]["content"] as? String, "<image>\n<image>\nMulti page parsing.",
            "prefix is the token repeated per image, then the prompt")

        // An explicit placeholder in the content is still left exactly as written.
        let explicit = generator.generate(
            from: UserInput(
                prompt: "before<image>after",
                images: [.ciImage(makeSolidImage(width: 8, height: 8, color: .red))]))
        XCTAssertEqual(explicit[0]["content"] as? String, "before<image>after")
    }

    /// mlx-vlm's `unlimited-ocr` entry is `MessageFormat.SINGLE_IMAGE_TOKEN`: a bare
    /// `"<image>"` with `repeat_image_token=False`, so the prefix is the token once
    /// whatever the image count, and no newline. Two pages therefore share one
    /// placeholder, which the processor fans out at prepare time.
    func testUnlimitedPlaceholderIsOneBareImageTokenWhateverTheImageCount() {
        let generator = DeepseekOCRMessageGenerator(imagePlaceholder: .single)

        let one = generator.generate(
            from: UserInput(
                prompt: "document parsing.",
                images: [.ciImage(makeSolidImage(width: 8, height: 8, color: .red))]))
        XCTAssertEqual(one[0]["content"] as? String, "<image>document parsing.")

        let two = generator.generate(
            from: UserInput(
                prompt: "Multi page parsing.",
                images: [
                    .ciImage(makeSolidImage(width: 8, height: 8, color: .red)),
                    .ciImage(makeSolidImage(width: 8, height: 8, color: .green)),
                ]))
        XCTAssertEqual(
            two[0]["content"] as? String, "<image>Multi page parsing.",
            "the token is emitted once, not per image")

        let none = generator.generate(from: UserInput(prompt: "document parsing."))
        XCTAssertEqual(
            none[0]["content"] as? String, "document parsing.",
            "no image, no placeholder")

        let explicit = generator.generate(
            from: UserInput(
                prompt: "before<image>after",
                images: [.ciImage(makeSolidImage(width: 8, height: 8, color: .red))]))
        XCTAssertEqual(explicit[0]["content"] as? String, "before<image>after")
    }

    /// The processor the `UnlimitedOCRProcessor` registry key builds carries the single
    /// placeholder; the DeepSeek keys carry the per-image newline. Same config, same
    /// tokenizer — only the key tells them apart, so the key must decide.
    func testProcessorRegistryKeysPickThePackPlaceholder() async throws {
        let config = Data(Self.processorConfigJSON.utf8)
        let unlimited = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: config, processorType: "UnlimitedOCRProcessor",
            tokenizer: DeterministicTokenizer())
        XCTAssertEqual(
            try XCTUnwrap(unlimited as? DeepseekOCRProcessor).imagePlaceholder, .single)
        XCTAssertEqual(
            try XCTUnwrap(unlimited as? DeepseekOCRProcessor).defaultMaxNumTiles, 32,
            "`processing_unlimitedocr.py` hard-codes max_num=32 at its own call site")

        for key in ["DeepseekVLV2Processor", "DeepseekOCRProcessor"] {
            let deepseek = try await VLMProcessorTypeRegistry.shared.createModel(
                configuration: config, processorType: key, tokenizer: DeterministicTokenizer())
            XCTAssertEqual(
                try XCTUnwrap(deepseek as? DeepseekOCRProcessor).imagePlaceholder,
                .perImageWithNewline, key)
            XCTAssertEqual(
                try XCTUnwrap(deepseek as? DeepseekOCRProcessor).defaultMaxNumTiles, 9, key)
        }
    }

    /// The `.unlimited` factory carries Unlimited-OCR's two pack rules and the plain init
    /// carries DeepSeek-OCR's, without going through the registry.
    func testUnlimitedFactoryAndPlainInitCarryTheirPackRules() throws {
        let unlimited = try makeUnlimitedProcessor()
        XCTAssertEqual(unlimited.imagePlaceholder, .single)
        XCTAssertEqual(unlimited.defaultMaxNumTiles, 32)

        let deepseek = try makeProcessor()
        XCTAssertEqual(deepseek.imagePlaceholder, .perImageWithNewline)
        XCTAssertEqual(deepseek.defaultMaxNumTiles, 9)
    }

    /// `chatTemplateTokens` hands the processor's own `imagePlaceholder` to the message
    /// generator, so the pack that built the processor decides the prompt shape. The spy
    /// tokenizer sees the rendered prompt before the lattice fan-out, where a `.single`
    /// processor spells two pages as exactly one `<image>` -- not `<image><image>`, which
    /// the token-count deltas below could not tell apart from it. Those deltas then pin
    /// that the choice survives to the prepared ids: exactly the two newline tokens the
    /// DeepSeek shape carries and Unlimited's does not.
    func testProcessorPassesItsPlaceholderToTheGenerator() async throws {
        let input = UserInput(
            prompt: "Multi page parsing.",
            images: [
                .ciImage(makeSolidImage(width: 800, height: 400, color: .red)),
                .ciImage(makeSolidImage(width: 640, height: 480, color: .blue)),
            ],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let spy = PromptRecordingTokenizer()
        let unlimited = try await makeUnlimitedProcessor(tokenizer: spy).internalPrepare(
            input: input)
        let deepseek = try await makeProcessor().internalPrepare(input: input)

        XCTAssertEqual(
            spy.renderedContents.map { $0.components(separatedBy: "<image>").count - 1 }, [1],
            "one template render, carrying exactly one <image> for two pages")
        XCTAssertEqual(unlimited.pixelValues.shape, [2, 3, 1024, 1024])
        XCTAssertEqual(unlimited.imagesSeqMask.asType(.int32).sum().item(Int.self), 546)
        // The DeepSeek shape adds one newline token per page; both packs drop the separator.
        XCTAssertEqual(
            deepseek.inputIds.shape[1] - unlimited.inputIds.shape[1], 2,
            "the two DeepSeek newline tokens")
        let whitespace = { (ids: MLXArray) in
            ids.asArray(Int32.self).count(where: { $0 == DeterministicTokenizer.whitespaceId })
        }
        XCTAssertEqual(whitespace(deepseek.inputIds) - whitespace(unlimited.inputIds), 2)
    }

    /// The registry default prompt carries no trailing space: the pack template appends
    /// its own separator, so `"document parsing. "` renders a double space. A stub that
    /// collapses whitespace cannot see that; this pins that the stub keeps the two apart.
    func testTrailingSpaceInThePromptChangesTheRenderedTemplate() throws {
        let tokenizer = DeterministicTokenizer(bosId: 7)
        let generator = DeepseekOCRMessageGenerator()

        let clean = try tokenizer.applyChatTemplate(
            messages: generator.generate(from: UserInput(prompt: "document parsing.")))
        let trailing = try tokenizer.applyChatTemplate(
            messages: generator.generate(from: UserInput(prompt: "document parsing. ")))

        XCTAssertNotEqual(
            clean, trailing,
            "a prompt ending in a space must not tokenize the same as one that does not")
        XCTAssertEqual(
            trailing.suffix(2),
            [DeterministicTokenizer.whitespaceId, DeterministicTokenizer.whitespaceId],
            "the prompt's own space and the template's separator are both present")
        XCTAssertEqual(clean.last, DeterministicTokenizer.whitespaceId)
    }

    /// A chat template that renders `bos_token` itself must not get a second BOS.
    func testTemplateThatRendersBOSGetsExactlyOneBOS() async throws {
        let tokenizer = DeterministicTokenizer(bosId: 7, templateEmitsBOS: true)
        let processor = try makeProcessor(tokenizer: tokenizer)
        let input = UserInput(prompt: "document parsing.")

        let lmInput = try await processor.prepare(input: input)

        XCTAssertEqual(
            lmInput.text.tokens.asArray(Int32.self).map(Int.init), [7, 20, 900, 22])
    }

    /// Python hard-codes `bos_id = 0`; that literal is the fallback for a tokenizer that
    /// reports no BOS token.
    func testTokenizerWithoutBOSFallsBackToPythonsLiteralZero() async throws {
        let processor = try makeProcessor(tokenizer: DeterministicTokenizer(bosId: nil))
        let input = UserInput(prompt: "document parsing.")

        let lmInput = try await processor.prepare(input: input)

        XCTAssertEqual(
            lmInput.text.tokens.asArray(Int32.self).map(Int.init), [0, 20, 900, 22])
    }

    /// End to end: a text-only prompt prefilled through the model (R-SWA ring caches, as on
    /// Unlimited-OCR packs) must never reach the projector, and its logits must be the plain
    /// text forward. The probe replaces the projector's `Linear` and counts calls.
    func testTextOnlyPrefillSkipsVisionTower() async throws {
        let processor = try makeProcessor()
        let model = try makeModel()
        let probe = ProbeLinear(2048, 32)
        model.update(modules: ModuleChildren.unflattened([("projector.layers", probe as Module)]))
        eval(model)

        let lmInput = try await processor.prepare(input: UserInput(prompt: "document parsing."))
        let cache = try model.newCache(parameters: nil)
        XCTAssertTrue(cache.allSatisfy { $0 is RingSlidingKVCache })

        let result = try model.prepare(lmInput, cache: cache, state: nil, prefill: .init())
        guard case .logits(let output) = result else {
            return XCTFail("expected prefill logits, got \(result)")
        }
        eval(output.logits)

        XCTAssertEqual(probe.callCount, 0, "text-only prefill must not run the vision tower")
        XCTAssertEqual(output.logits.shape, [1, 1, 1000], "the last prompt position runs alone")
        XCTAssertEqual(cache.first?.offset, 4)

        // The same schedule as `prepare`: all but the last position, then the last alone.
        let tokens = lmInput.text.tokens
        let directCache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: tokens[.ellipsis, ..<3]), cache: directCache, state: nil)
        let direct = model(
            LMInput.Text(tokens: tokens[.ellipsis, 3...]), cache: directCache, state: nil)
        XCTAssertTrue(allClose(output.logits, direct.logits).item(Bool.self))
    }

    /// Callers that skip the processor can hand `prepare` rank-1 tokens. They must give the
    /// rank-2 logits, text-only and with an image.
    func testPrepareTreatsRankOneTokensAsOneBatch() throws {
        let model = try makeModel()
        eval(model)
        let ids = MLXArray([Int32(0), Int32(20), Int32(21)])
        let page = LMInput.ProcessedImage(
            pixels: zeros([1, 3, 256, 256]), frames: [THW(1, 1, 1)])

        for image in [nil, page] {
            func logits(_ tokens: MLXArray) throws -> MLXArray {
                let result = try model.prepare(
                    LMInput(text: .init(tokens: tokens), image: image),
                    cache: try model.newCache(parameters: nil), state: nil, prefill: .init())
                guard case .logits(let output) = result else {
                    struct UnexpectedPrepareResult: Error {}
                    throw UnexpectedPrepareResult()
                }
                return output.logits
            }
            let rank2 = try logits(ids.reshaped(1, 3))
            let rank1 = try logits(ids)
            XCTAssertEqual(rank1.shape, rank2.shape)
            XCTAssertTrue(allClose(rank1, rank2).item(Bool.self), "image: \(image != nil)")
        }
    }

    func testModeContextHelpers() {
        XCTAssertEqual(
            DeepseekOCRProcessor.mode(from: DeepseekOCRProcessor.modeContext(.base)), .base)
        XCTAssertEqual(
            DeepseekOCRProcessor.mode(from: DeepseekOCRProcessor.modeContext(.gundam)), .gundam)
        XCTAssertEqual(DeepseekOCRProcessor.mode(from: nil), .gundam)
        XCTAssertEqual(
            DeepseekOCRProcessor.mode(from: [DeepseekOCRProcessor.modeContextKey: "nope"]),
            .gundam)
        XCTAssertEqual(
            Set(DeepseekOCRProcessor.Mode.allCases.map(\.rawValue)),
            Set(["gundam", "base"]))
        XCTAssertEqual(DeepseekOCRProcessor.maxNumTiles(from: nil), 9)
        XCTAssertEqual(
            DeepseekOCRProcessor.maxNumTiles(from: nil, default: 32), 32,
            "the pack's own cap is the fallback when the caller names none")
        XCTAssertEqual(
            DeepseekOCRProcessor.maxNumTiles(
                from: [DeepseekOCRProcessor.maxNumTilesContextKey: 4], default: 32), 4,
            "a caller who names a cap still wins")
        XCTAssertEqual(
            DeepseekOCRProcessor.maxNumTiles(from: [
                DeepseekOCRProcessor.maxNumTilesContextKey: 32
            ]), 32)
    }

    func testMultipageFusedBasePrepareStacksPagesAndLattices() async throws {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "Multi page parsing.",
            images: [
                .ciImage(makeSolidImage(width: 800, height: 400, color: .red)),
                .ciImage(makeSolidImage(width: 640, height: 480, color: .blue)),
            ],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let prepared = try await processor.internalPrepare(input: input)

        XCTAssertEqual(prepared.mode, .base)
        // Unlimited multipage base = 1024² (273 image tokens / page), not single-page 640.
        XCTAssertEqual(prepared.pixelValues.shape, [2, 3, 1024, 1024])
        XCTAssertEqual(prepared.imagesSpatialCrop.map { [$0.w, $0.h] }, [[1, 1], [1, 1]])
        XCTAssertEqual(prepared.imagesSeqMask.asType(.int32).sum().item(Int.self), 546)
        XCTAssertEqual(prepared.inputIds[0, 0].item(Int.self), 0)
        XCTAssertEqual(prepared.imagesSeqMask[0, 0].item(Bool.self), false)
        XCTAssertGreaterThanOrEqual(prepared.inputIds.shape[1], 547)

        let lmInput = try await processor.prepare(input: input)
        XCTAssertEqual(lmInput.image?.pixels.shape, [2, 3, 1024, 1024])
        XCTAssertEqual(
            lmInput.image?.frames?.map { [$0.t, $0.h, $0.w] }, [[1, 1, 1], [1, 1, 1]])
        XCTAssertNil(lmInput.video, "multipage base must not pack local crops")
    }

    /// A placeholder/page mismatch is a prompt error, not a single-image limit: the
    /// thrown error names both counts so the caller can fix the prompt.
    func testMultipageMismatchedImageTokenCountThrowsProcessingErrorNamingBothCounts()
        async throws
    {
        let processor = try makeProcessor()
        let input = UserInput(
            prompt: "<image>page a<image>page b<image>extra",
            images: [
                .ciImage(makeSolidImage(width: 200, height: 200, color: .red)),
                .ciImage(makeSolidImage(width: 200, height: 200, color: .blue)),
            ],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        do {
            _ = try await processor.internalPrepare(input: input)
            XCTFail("expected VLMError.processing for mismatched <image> count")
        } catch VLMError.processing(let details) {
            XCTAssertTrue(details.contains("3 `<image>` placeholder(s)"), details)
            XCTAssertTrue(details.contains("for 2 image(s)"), details)
        }
    }

    func testGroundingSpecialTokenStringsAndDefaultIds() {
        XCTAssertEqual(
            Set(DeepseekOCRSpecialTokens.allStrings),
            Set([
                "<|grounding|>", "<|ref|>", "<|/ref|>", "<|det|>", "<|/det|>",
            ]))
        XCTAssertEqual(DeepseekOCRSpecialTokens.refOpen.defaultId, 128_816)
        XCTAssertEqual(DeepseekOCRSpecialTokens.refClose.defaultId, 128_817)
        XCTAssertEqual(DeepseekOCRSpecialTokens.detOpen.defaultId, 128_818)
        XCTAssertEqual(DeepseekOCRSpecialTokens.detClose.defaultId, 128_819)
        XCTAssertEqual(DeepseekOCRSpecialTokens.grounding.defaultId, 128_820)
    }

    func testGroundingTokensResolveViaTokenizerPath() {
        let tokenizer = DeterministicTokenizer()
        let ids = DeepseekOCRSpecialTokens.resolveIds(tokenizer: tokenizer)
        XCTAssertEqual(ids[.grounding], 128_820)
        XCTAssertEqual(ids[.refOpen], 128_816)
        XCTAssertEqual(ids[.refClose], 128_817)
        XCTAssertEqual(ids[.detOpen], 128_818)
        XCTAssertEqual(ids[.detClose], 128_819)
        // Tokenizer lookup wins over defaults when present.
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.id(of: .grounding, tokenizer: tokenizer), 128_820)
    }

    func testGroundingPromptBuildersMatchPythonShapes() {
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.groundingPrompt(),
            "<|grounding|>OCR this image.")
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.groundingPrompt("OCR this image"),
            "<|grounding|>OCR this image.")
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.groundingMarkdownPrompt(),
            "<|grounding|>Convert the document to markdown.")
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.locatePrompt("Total assets"),
            "Locate <|ref|>Total assets<|/ref|> in the image.")
    }

    func testPreparePreservesGroundingPromptTokensInInputIds() async throws {
        let processor = try makeProcessor(tokenizer: DeterministicTokenizer())
        let prompt = DeepseekOCRSpecialTokens.groundingPrompt()
        let input = UserInput(
            prompt: prompt,
            images: [.ciImage(makeSolidImage(width: 200, height: 200, color: .blue))],
            additionalContext: DeepseekOCRProcessor.modeContext(.base))

        let prepared = try await processor.internalPrepare(input: input)
        let ids = prepared.inputIds.asArray(Int32.self).map(Int.init)
        // DeterministicTokenizer encodes known special tokens as single IDs.
        XCTAssertTrue(
            ids.contains(DeepseekOCRSpecialTokens.grounding.defaultId),
            "grounding token must survive prepare() encode path; ids=\(ids)")
    }

    func testParseDetectionsExtractsNormalizedBoxes() {
        let sample =
            #"<|/ref|><|det|>[[330, 198, 558, 230]]<|/det|>"#
            + "\n"
            + #"<|ref|>body<|/ref|><|det|>[[10,20,30,40]]<|/det|>"#
        let boxes = DeepseekOCRSpecialTokens.parseDetections(from: sample)
        XCTAssertEqual(
            boxes,
            [
                .init(x1: 330, y1: 198, x2: 558, y2: 230),
                .init(x1: 10, y1: 20, x2: 30, y2: 40, label: "body"),
            ],
            "the grounding form's `<|ref|>` span is the box's label; an orphan close carries none"
        )
    }

    /// Unlimited-OCR's layout names the type inside the det span and uses one bracket:
    /// `<|det|>footer [x1, y1, x2, y2]<|/det|>`.
    func testParseDetectionsReadsUnlimitedLayoutSpans() {
        let sample =
            #"<|det|>header [115, 115, 375, 127]<|/det|>Green Valley"#
            + "\n"
            + #"<|det|>footer [137, 878, 332, 890]<|/det|>Thank you"#

        let boxes = DeepseekOCRSpecialTokens.parseDetections(from: sample)

        XCTAssertEqual(
            boxes,
            [
                .init(x1: 115, y1: 115, x2: 375, y2: 127, label: "header"),
                .init(x1: 137, y1: 878, x2: 332, y2: 890, label: "footer"),
            ])
    }

    /// The authors' extractor reads a det span as a list of boxes, so every box is returned,
    /// each with the span's label.
    func testParseDetectionsReadsEveryBoxInAMultiBoxSpan() {
        let grounding = #"<|ref|>cat<|/ref|><|det|>[[1, 2, 3, 4], [5, 6, 7, 8]]<|/det|>"#
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.parseDetections(from: grounding),
            [
                .init(x1: 1, y1: 2, x2: 3, y2: 4, label: "cat"),
                .init(x1: 5, y1: 6, x2: 7, y2: 8, label: "cat"),
            ])

        let layout = #"<|det|>text [1, 2, 3, 4], [5, 6, 7, 8]<|/det|>"#
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.parseDetections(from: layout),
            [
                .init(x1: 1, y1: 2, x2: 3, y2: 4, label: "text"),
                .init(x1: 5, y1: 6, x2: 7, y2: 8, label: "text"),
            ])
    }

    /// A span cut off at the token cap has no `<|/det|>`; bracketed text after its boxes is
    /// transcription, not boxes.
    func testParseDetectionsStopsAnUnclosedSpanAtItsBoxes() {
        let truncated = #"<|det|>text [10, 20, 30, 40] The matrix [1, 2, 3, 4] follows."#
        XCTAssertEqual(
            DeepseekOCRSpecialTokens.parseDetections(from: truncated),
            [.init(x1: 10, y1: 20, x2: 30, y2: 40, label: "text")])
    }

    /// One document may carry both shapes, and output whose special tokens were stripped
    /// carries neither. Every box is read exactly once, in the order the model emitted it.
    func testParseDetectionsReadsBothShapesInEmissionOrderWithoutDoubleCounting() {
        let sample =
            #"<|det|>title [1, 2, 3, 4]<|/det|>"#
            + #"<|ref|>text<|/ref|><|det|>[[5, 6, 7, 8]]<|/det|>"#
            + #"tail [[9, 10, 11, 12]]"#

        let boxes = DeepseekOCRSpecialTokens.parseDetections(from: sample)

        XCTAssertEqual(
            boxes,
            [
                .init(x1: 1, y1: 2, x2: 3, y2: 4, label: "title"),
                .init(x1: 5, y1: 6, x2: 7, y2: 8, label: "text"),
                .init(x1: 9, y1: 10, x2: 11, y2: 12),
            ])
        XCTAssertEqual(boxes.count, 3, "the double-bracket box must not be counted twice")
    }

    private func makeProcessor(tokenizer: any Tokenizer = DeterministicTokenizer()) throws
        -> DeepseekOCRProcessor
    {
        let config = try JSONDecoder().decode(
            DeepseekOCRProcessorConfiguration.self,
            from: Data(Self.processorConfigJSON.utf8))
        return DeepseekOCRProcessor(config, tokenizer: tokenizer)
    }

    private func makeUnlimitedProcessor(tokenizer: any Tokenizer = DeterministicTokenizer())
        throws -> DeepseekOCRProcessor
    {
        let config = try JSONDecoder().decode(
            UnlimitedOCRProcessorConfiguration.self,
            from: Data(Self.processorConfigJSON.utf8))
        return DeepseekOCRProcessor.unlimited(config, tokenizer: tokenizer)
    }

    private func makeSolidImage(width: CGFloat, height: CGFloat, color: CIColor) -> CIImage {
        CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    private func makeModel(configJSON: String = DeepseekOCRProcessorTests.modelConfigJSON)
        throws -> DeepseekOCR
    {
        let config = try JSONDecoder().decode(
            DeepseekOCRConfiguration.self,
            from: Data(configJSON.utf8))
        let model = DeepseekOCR(config)
        // The CLIP tower's size is fixed (over 1 GB of weights). Zeros broadcast from one
        // scalar keep its shapes without the memory.
        let clip = model.parameters().flattened().filter {
            $0.0.hasPrefix("vision_model.transformer.")
        }
        model.update(
            parameters: ModuleParameters.unflattened(
                clip.map { ($0.0, broadcast(MLXArray(Float(0)), to: $0.1.shape)) }))
        return model
    }

    /// A narrow SAM encoder (one windowed layer, one global) for 256² views, over a one-layer
    /// language model with an R-SWA window as on Unlimited-OCR packs.
    /// The vocabulary covers the test tokenizer's ids, so every embedding lookup is in range.
    private static let modelConfigJSON = #"""
        {
         "model_type": "deepseekocr",
         "sliding_window_size": 8,
         "vision_config": {
          "hidden_size": 32,
          "output_channels": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "image_size": 256,
          "patch_size": 16,
          "global_attn_indexes": [1],
          "mlp_dim": 64
         },
         "language_config": {
          "vocab_size": 1000,
          "hidden_size": 32,
          "intermediate_size": 64,
          "num_hidden_layers": 1,
          "num_attention_heads": 4,
          "num_key_value_heads": 4,
          "max_position_embeddings": 32
         }
        }
        """#

    /// Same geometry with a vocabulary that contains the test tokenizer's `<image>` id.
    private static let mergeModelConfigJSON = #"""
        {
         "model_type": "deepseekocr",
         "image_token_id": 999,
         "vision_config": {
          "hidden_size": 32,
          "output_channels": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "image_size": 256,
          "patch_size": 16,
          "global_attn_indexes": [1],
          "mlp_dim": 64
         },
         "language_config": {
          "vocab_size": 1000,
          "hidden_size": 32,
          "intermediate_size": 64,
          "num_hidden_layers": 1,
          "num_attention_heads": 4,
          "num_key_value_heads": 4,
          "max_position_embeddings": 32
         }
        }
        """#

    private static let processorConfigJSON = #"""
        {
         "candidate_resolutions": [[1024, 1024]],
         "downsample_ratio": 4,
         "image_mean": [0.5, 0.5, 0.5],
         "image_std": [0.5, 0.5, 0.5],
         "image_token": "<image>",
         "patch_size": 16,
         "size": {
          "shortest_edge": 1024,
          "longest_edge": 1024
         }
        }
        """#
}

/// A `Linear` that counts how often it is applied and records its input shapes.
private final class ProbeLinear: Linear {
    var callCount = 0
    var inputShapes = [[Int]]()

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        callCount += 1
        inputShapes.append(x.shape)
        return super.callAsFunction(x)
    }
}

private struct DeterministicTokenizer: Tokenizer {
    /// Id reported for the BOS token; `nil` models a tokenizer without one.
    var bosId: Int? = 0
    /// Whether the chat template renders `bos_token` at its head. Off by default, as
    /// swift-transformers encodes the rendered template with `addSpecialTokens: false`.
    var templateEmitsBOS = false

    /// What the chat template renders after the message content.
    var templateSeparator = " "

    /// Emitted once per whitespace character so assertions can see separators.
    static let whitespaceId = 900

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard !text.isEmpty else { return [] }
        // Split on whitespace but keep DeepSeek special tokens as atomic pieces
        // (mirrors HF tokenizer single-id encoding for <|grounding|> / <|ref|> / …).
        var ids = [Int]()
        var remaining = text[...]
        while !remaining.isEmpty {
            if remaining.first?.isWhitespace == true {
                // One id per whitespace character. The real SentencePiece tokenizer
                // carries whitespace into its pieces; a stub that discards it, or
                // collapses a run to one id, encodes "parsing. " and "parsing.  "
                // identically and so cannot see a doubled separator -- the exact
                // difference this suite has to be able to see.
                let run = remaining.prefix(while: \.isWhitespace)
                ids.append(contentsOf: Array(repeating: Self.whitespaceId, count: run.count))
                remaining = remaining.dropFirst(run.count)
                continue
            }
            if let match = DeepseekOCRSpecialTokens.allCases.first(where: {
                remaining.hasPrefix($0.rawValue)
            }) {
                ids.append(match.defaultId)
                remaining = remaining.dropFirst(match.rawValue.count)
                continue
            }
            if remaining.hasPrefix("<image>") {
                ids.append(999)
                remaining = remaining.dropFirst("<image>".count)
                continue
            }
            // Next whitespace-delimited word → synthetic id.
            let word = remaining.prefix(while: { !$0.isWhitespace && $0 != "<" })
            if word.isEmpty {
                // Unknown '<' fragment — consume one scalar.
                ids.append(20 + ids.count)
                remaining = remaining.dropFirst()
            } else {
                ids.append(20 + ids.count)
                remaining = remaining.dropFirst(word.count)
            }
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { $0 == Self.whitespaceId ? " " : "w" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        if let special = DeepseekOCRSpecialTokens(rawValue: token) {
            return special.defaultId
        }
        switch token {
        case "<image>": return 999
        case "<s>": return bosId
        default: return nil
        }
    }

    func convertIdToToken(_ id: Int) -> String? { nil }

    var bosToken: String? { bosId == nil ? nil : "<s>" }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var ids = [Int]()
        if templateEmitsBOS, let bosId {
            ids.append(bosId)
        }
        for message in messages {
            // The production DeepSeek/Unlimited template renders message.content directly.
            // It does not translate Qwen-style structured image parts into <image>.
            if let content = message["content"] as? String {
                // Both packs' chat_template.jinja is `{{message['content']}} ` -- the
                // separator is part of the template, and is why a prompt that already
                // ends in a space double-spaces the rendered result.
                ids.append(
                    contentsOf: encode(text: content + templateSeparator, addSpecialTokens: false))
            }
        }
        return ids
    }
}

/// `DeterministicTokenizer` that also records the message content each chat-template
/// render was handed, so a test can see the prompt the processor built before the
/// placeholder is fanned out to lattice positions.
private final class PromptRecordingTokenizer: Tokenizer, @unchecked Sendable {
    private let inner = DeterministicTokenizer()
    private let lock = NSLock()
    private var _renderedContents = [String]()

    var renderedContents: [String] { lock.withLock { _renderedContents } }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        inner.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        inner.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }
    func convertTokenToId(_ token: String) -> Int? { inner.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { inner.convertIdToToken(id) }
    var bosToken: String? { inner.bosToken }
    var eosToken: String? { inner.eosToken }
    var unknownToken: String? { inner.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        lock.withLock {
            _renderedContents.append(
                contentsOf: messages.compactMap { $0["content"] as? String })
        }
        return try inner.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext)
    }
}
