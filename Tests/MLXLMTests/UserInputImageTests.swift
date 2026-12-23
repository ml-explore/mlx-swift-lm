// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("UserInput.Image label")
struct UserInputImageTests {

    @Test("A URL image defaults to no label")
    func urlImageHasNoLabelByDefault() {
        let image = UserInput.Image.url(URL(fileURLWithPath: "/tmp/example.png"))
        #expect(image.label == nil)
        guard case .url(let url) = image.source else {
            Issue.record("expected a url source")
            return
        }
        #expect(url.path == "/tmp/example.png")
    }

    @Test("A factory carries the label through to the value")
    func factoryCarriesTheLabel() {
        let image = UserInput.Image.url(
            URL(fileURLWithPath: "/tmp/example.png"), label: "Photo_A1B2C3")
        #expect(image.label == "Photo_A1B2C3")
    }

    @Test("A CIImage source round-trips through asCIImage")
    func ciImageSourceRoundTrips() throws {
        let source = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 4, height: 2))
        let image = UserInput.Image.ciImage(source, label: "A")
        let recovered = try image.asCIImage()
        #expect(recovered.extent.width == 4)
        #expect(recovered.extent.height == 2)
        #expect(image.label == "A")
    }

    @Test("An array source becomes an image of the same size")
    func arraySourceBecomesAnImage() throws {
        let array = MLXArray.ones([3, 3, 4]) * 255
        let image = UserInput.Image.array(array.materialized())
        let recovered = try image.asCIImage()
        #expect(recovered.extent.width == 4)
        #expect(recovered.extent.height == 3)
        #expect(image.label == nil)
    }

    /// The RGBA bytes `image` renders to, row by row.
    private func renderedPixels(_ image: UserInput.Image) throws -> [UInt8] {
        let ciImage = try image.asCIImage()
        let width = Int(ciImage.extent.width)
        let height = Int(ciImage.extent.height)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        CIContext().render(
            ciImage, toBitmap: &bytes, rowBytes: width * 4,
            bounds: CGRect(x: 0, y: 0, width: width, height: height), format: .RGBA8,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
        return bytes
    }

    private func expectPixels(
        _ actual: [UInt8], _ expected: [UInt8], sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(actual.count == expected.count, sourceLocation: sourceLocation)
        for (a, e) in zip(actual, expected) {
            #expect(abs(Int(a) - Int(e)) <= 1, sourceLocation: sourceLocation)
        }
    }

    // Pixels of a 2 x 2 image: red, green, blue, gray.
    private let rgb: [[Float]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0.5]]
    private let rgbBytes: [UInt8] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 128, 128, 128, 255,
    ]

    @Test("A float array in 0 ... 1 keeps its colors")
    func unitFloatArrayKeepsItsColors() throws {
        let array = MLXArray(rgb.flatMap { $0 }, [2, 2, 3])
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(pixels, rgbBytes)
    }

    @Test("A float array in 0 ... 255 keeps its colors")
    func byteRangeFloatArrayKeepsItsColors() throws {
        let array = MLXArray(rgb.flatMap { $0 }, [2, 2, 3]) * 255
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(pixels, rgbBytes)
    }

    @Test("A channels-first float array keeps its colors")
    func channelsFirstFloatArrayKeepsItsColors() throws {
        let array = MLXArray(rgb.flatMap { $0 }, [2, 2, 3]).transposed(2, 0, 1)
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(pixels, rgbBytes)
    }

    @Test("A float array with an alpha channel keeps its colors")
    func floatArrayWithAlphaKeepsItsColors() throws {
        let rgba: [Float] = rgb.flatMap { $0 + [Float(1)] }
        let pixels = try renderedPixels(.array(MLXArray(rgba, [2, 2, 4]).materialized()))
        expectPixels(pixels, rgbBytes)
    }

    @Test("A uint8 array keeps its colors")
    func uint8ArrayKeepsItsColors() throws {
        let array = MLXArray(
            rgbBytes.enumerated().filter { $0.offset % 4 != 3 }.map { $0.element }, [2, 2, 3])
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(pixels, rgbBytes)
    }

    // Pixels of a 2 x 2 image that fit in every integer type: red, green, blue, gray.
    private let integerRGB: [Int32] = [127, 0, 0, 0, 127, 0, 0, 0, 127, 64, 64, 64]
    private let integerBytes: [UInt8] = [
        127, 0, 0, 255, 0, 127, 0, 255, 0, 0, 127, 255, 64, 64, 64, 255,
    ]

    @Test(
        "An integer array keeps its colors",
        arguments: [DType.int8, .int16, .int32, .int64, .uint16, .uint32])
    func integerArrayKeepsItsColors(dtype: DType) throws {
        let array = MLXArray(integerRGB, [2, 2, 3]).asType(dtype)
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(pixels, integerBytes)
    }

    @Test(
        "An integer array with a maximum of 1 is scaled to full bytes",
        arguments: [DType.int8, .int16, .int32])
    func unitIntegerArrayIsScaled(dtype: DType) throws {
        let unit: [Int32] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]
        let array = MLXArray(unit, [2, 2, 3]).asType(dtype)
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(
            pixels, [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255])
    }

    @Test(
        "A negative integer is clipped to 0",
        arguments: [DType.int8, .int16, .int32])
    func negativeIntegerIsClipped(dtype: DType) throws {
        let values: [Int32] = [-128, 0, 100, -1, 50, -2, 3, 4, -5, 6, 7, 8]
        let array = MLXArray(values, [2, 2, 3]).asType(dtype)
        let pixels = try renderedPixels(.array(array.materialized()))
        expectPixels(
            pixels, [0, 0, 100, 255, 0, 50, 0, 255, 3, 4, 0, 255, 6, 7, 8, 255])
    }

    @Test("A factory can be passed where a function of one argument is expected")
    func factoryWorksAsAFunctionValue() {
        let urls = [URL(fileURLWithPath: "/tmp/a.png"), URL(fileURLWithPath: "/tmp/b.png")]
        let images = urls.map(UserInput.Image.url)
        #expect(images.count == 2)
        #expect(images.allSatisfy { $0.label == nil })
        let paths = images.compactMap { image -> String? in
            guard case .url(let url) = image.source else { return nil }
            return url.path
        }
        #expect(paths == ["/tmp/a.png", "/tmp/b.png"])
    }

    @Test("A label can be set after construction")
    func labelIsMutable() {
        var image = UserInput.Image.url(URL(fileURLWithPath: "/tmp/example.png"))
        image.label = "B"
        #expect(image.label == "B")
    }
}
