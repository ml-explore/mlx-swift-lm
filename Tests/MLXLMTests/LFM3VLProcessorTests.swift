import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class LFM3VLProcessorTests: XCTestCase {
    private struct TestTokenizer: Tokenizer {
        let tokens: [Int]
        var encodeTimestamps = false
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            if encodeTimestamps { return text.utf8.map(Int.init) }
            return Array(repeating: 11, count: text.components(separatedBy: "<|video|>").count - 1)
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { token == "<|image|>" ? 10 : 11 }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { tokens }
    }

    private func processor(_ tokens: [Int], encodeTimestamps: Bool = false) throws
        -> LFM3VLProcessor
    {
        let json = """
            {"image_processor": {"patch_size":16,"temporal_patch_size":2,"merge_size":2,
              "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
              "size":{"shortest_edge":1024,"longest_edge":1024}},
             "video_processor":{"fps":2,"min_frames":4,"max_frames":16,
              "size":{"shortest_edge":1024,"longest_edge":4096}}}
            """
        return LFM3VLProcessor(
            try JSONDecoder().decode(
                LFM3VLProcessorConfiguration.self,
                from: Data(json.utf8)),
            tokenizer: TestTokenizer(tokens: tokens, encodeTimestamps: encodeTimestamps))
    }
    private var image: CIImage {
        CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 32, height: 32))
    }
    func testImagePatchChannelsAndExpansion() async throws {
        let input = try await processor([1, 10, 2]).prepare(
            input: UserInput(prompt: "describe", images: [.ciImage(image)]))
        let pixels = try XCTUnwrap(input.image?.pixels)
        XCTAssertEqual(pixels.shape, [4, 1536])
        XCTAssertEqual(input.text.tokens.asArray(Int.self), [1, 10, 2])
        let channels = pixels.reshaped(4, 3, 2, 16, 16).mean(axes: [0, 2, 3, 4]).asArray(Float.self)
        XCTAssertEqual(channels[0], 1, accuracy: 1e-5)
        XCTAssertEqual(channels[1], -1, accuracy: 1e-5)
        XCTAssertEqual(channels[2], -1, accuracy: 1e-5)
    }
    func testTextOnlyHasNoMedia() async throws {
        let input = try await processor([1, 2]).prepare(input: UserInput(prompt: "hello"))
        XCTAssertEqual(input.text.tokens.shape, [1, 2])
        XCTAssertNil(input.image)
        XCTAssertNil(input.video)
    }
    func testUnusedImageIsRejected() async throws {
        do {
            _ = try await processor([1]).prepare(
                input: UserInput(prompt: "describe", images: [.ciImage(image)]))
            XCTFail("Expected an unused image error")
        } catch { XCTAssertTrue(error is VLMError) }
    }
    func testVideoTemporalGroups() async throws {
        let frames = (0 ..< 4).map {
            VideoFrame(
                image: .ciImage(image),
                timeStamp: .init(seconds: Double($0), preferredTimescale: 600))
        }
        var input = UserInput(prompt: "describe", videos: [.frames(frames)])
        input.processing.video = .init(targetFrames: 4)
        let prepared = try await processor([1, 11, 2]).prepare(input: input)
        XCTAssertEqual(prepared.video?.frames?.first?.t, 2)
        XCTAssertEqual(prepared.video?.pixels.shape, [8, 1536])
        XCTAssertEqual(prepared.text.tokens.asArray(Int.self), [1, 11, 11, 2])
    }

    func testResizedVideoMatchesImagePreprocessingAndPadsLastFrame() async throws {
        let images = (0 ..< 5).map { index in
            CIFilter(
                name: "CILinearGradient",
                parameters: [
                    "inputPoint0": CIVector(x: 0, y: 0),
                    "inputPoint1": CIVector(x: 320, y: 180),
                    "inputColor0": CIColor(red: CGFloat(index) / 4, green: 0, blue: 1),
                    "inputColor1": CIColor(red: 0, green: 1, blue: 0),
                ])!.outputImage!.cropped(to: CGRect(x: 0, y: 0, width: 320, height: 180))
        }
        let frames = images.enumerated().map { index, image in
            VideoFrame(
                image: .ciImage(image),
                timeStamp: CMTime(seconds: Double(index), preferredTimescale: 600))
        }
        var input = UserInput(prompt: "describe", videos: [.frames(frames)])
        input.processing.video = .init(targetFrames: 5)
        let processor = try processor([1, 11, 2], encodeTimestamps: true)
        let prepared = try await processor.prepare(input: input)
        let (height, width) = try LFM3VLProcessor.targetSize(
            height: 180, width: 320, factor: 32, frames: 5, temporalFactor: 2,
            minPixels: 1024, maxPixels: 4096)
        let referenceFrames = images.map { image in
            MediaProcessing.asMLXArray(
                MediaProcessing.normalize(
                    MediaProcessing.resampleBicubic(
                        MediaProcessing.inSRGBToneCurveSpace(image),
                        to: CGSize(width: width, height: height)),
                    mean: (0.5, 0.5, 0.5), std: (0.5, 0.5, 0.5)))
        }
        let (expected, grid) = try QwenVL.patchify(
            images: referenceFrames, mergeSize: 2, patchSize: 16, temporalPatchSize: 2)
        let pixels = try XCTUnwrap(prepared.video?.pixels)
        XCTAssertEqual(pixels.shape, expected.shape)
        XCTAssertEqual(prepared.video?.frames?.first?.t, 3)
        XCTAssertEqual(prepared.video?.frames?.first?.h, grid.h)
        XCTAssertEqual(prepared.video?.frames?.first?.w, grid.w)
        XCTAssertLessThan(abs(pixels - expected).max().item(Float.self), 1e-6)
        let expansion =
            "<0.5 seconds><|vision_start|><|video|><|vision_end|>"
            + "<2.5 seconds><|vision_start|><|video|><|vision_end|>"
            + "<4.0 seconds><|vision_start|><|video|><|vision_end|>"
        XCTAssertEqual(
            prepared.text.tokens.asArray(Int.self), [1] + expansion.utf8.map(Int.init) + [2])
    }

    func testVideoFileUsesReducedFrames() async throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "1080p_30", withExtension: "mov"))
        var input = UserInput(prompt: "describe", videos: [.url(url)])
        input.processing.video = .init(targetFrames: 4)
        let prepared = try await processor([1, 11, 2]).prepare(input: input)
        let pixels = try XCTUnwrap(prepared.video?.pixels)
        let grid = try XCTUnwrap(prepared.video?.frames?.first)
        XCTAssertEqual(grid.t, 2)
        XCTAssertEqual(pixels.shape, [grid.product, 1536])
        XCTAssertLessThanOrEqual(grid.product * 16 * 16 * 2, 4096)
        XCTAssertTrue(isFinite(pixels).all().item(Bool.self))
    }

    func testVideoWithInvalidExtentIsRejected() async throws {
        for invalid in [CIImage(color: .red), CIImage.empty()] {
            for images in [[invalid], [image, invalid]] {
                let frames = images.enumerated().map { index, image in
                    VideoFrame(
                        image: .ciImage(image),
                        timeStamp: CMTime(seconds: Double(index), preferredTimescale: 600))
                }
                var input = UserInput(prompt: "describe", videos: [.frames(frames)])
                input.processing.video = .init(targetFrames: frames.count)
                do {
                    _ = try await processor([11]).prepare(input: input)
                    XCTFail("Expected invalid video dimensions")
                } catch {
                    XCTAssertEqual(
                        error as? VLMError,
                        .processing("LFM3-VL video must have finite positive dimensions"))
                }
            }
        }
    }

    func testEachVideoKeepsItsOwnTargetSizeWhenFrameDimensionsChange() async throws {
        let wide = image.cropped(to: CGRect(x: 0, y: 0, width: 32, height: 16))
        func frames(_ images: [CIImage]) -> UserInput.Video {
            .frames(
                images.enumerated().map { index, image in
                    VideoFrame(
                        image: .ciImage(image),
                        timeStamp: CMTime(seconds: Double(index), preferredTimescale: 600))
                })
        }
        var input = UserInput(
            prompt: "describe", videos: [frames([image, wide]), frames([wide, image])])
        input.processing.video = .init(targetFrames: 2)
        input.processing.minPixels = 4096
        input.processing.maxPixels = 4096
        let prepared = try await processor([11, 11]).prepare(input: input)
        let grids = try XCTUnwrap(prepared.video?.frames)
        XCTAssertEqual(grids.count, 2)
        XCTAssertEqual(grids.map(\.h), [4, 2])
        XCTAssertEqual(grids.map(\.w), [4, 4])
        XCTAssertEqual(prepared.video?.pixels.shape, [24, 1536])
    }

    func testResizeMatchesReferenceRoundingAndSmallImages() throws {
        let rounded = try LFM3VLProcessor.targetSize(
            height: 80, width: 80, factor: 32,
            minPixels: 1024, maxPixels: 16384)
        XCTAssertEqual(rounded.0, 64)
        XCTAssertEqual(rounded.1, 64)
        let tiny = try LFM3VLProcessor.targetSize(
            height: 1, width: 1, factor: 32,
            minPixels: 1024, maxPixels: 16384)
        XCTAssertEqual(tiny.0, 32)
        XCTAssertEqual(tiny.1, 32)
        let oddVideo = try LFM3VLProcessor.targetSize(
            height: 64, width: 64, factor: 32,
            frames: 3, temporalFactor: 2, minPixels: 14000, maxPixels: 20000)
        XCTAssertEqual(oddVideo.0, 64)
        XCTAssertEqual(oddVideo.1, 64)
        XCTAssertThrowsError(
            try LFM3VLProcessor.targetSize(
                height: 0, width: 32, factor: 32,
                minPixels: 1024, maxPixels: 16384))
    }

}
