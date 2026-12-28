// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import ImageIO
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

    @Test("A photo stored sideways is read upright")
    func urlImageIsUpright() throws {
        // Orientation 6, as a phone writes a portrait photo: the left edge is the top.
        let stored = CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 32))
        let top = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 32, height: 32))
        let photo = try #require(
            CIContext().createCGImage(top.composited(over: stored), from: stored.extent))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            "\(UUID().uuidString).jpg")
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try #require(
            CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(
            file, photo, [kCGImagePropertyOrientation: 6] as CFDictionary)
        #expect(CGImageDestinationFinalize(file))

        let image = try UserInput.Image.url(url).asCIImage()

        let extent = CGRect(x: 0, y: 0, width: 32, height: 64)
        #expect(image.extent == extent)
        // Rows from the top, four bytes per pixel, red first.
        var bitmap = [UInt8](repeating: 0, count: 64 * 32 * 4)
        CIContext().render(
            image, toBitmap: &bitmap, rowBytes: 32 * 4, bounds: extent, format: .RGBA8,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        #expect(bitmap[8 * 32 * 4] > 200)
        #expect(bitmap[56 * 32 * 4] < 50)
        // Nothing is left for a second rotation.
        let orientation = image.properties[kCGImagePropertyOrientation as String] as? Int
        #expect(orientation == nil || orientation == 1)
    }

    @Test("A label can be set after construction")
    func labelIsMutable() {
        var image = UserInput.Image.url(URL(fileURLWithPath: "/tmp/example.png"))
        image.label = "B"
        #expect(image.label == "B")
    }
}
