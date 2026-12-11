// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import Testing

@testable import MLXVLM

@Suite struct ResampleOriginTests {

    /// A 12 x 8 image whose pixels differ along both axes.
    private func pattern() -> CIImage {
        var bytes = [UInt8]()
        for y in 0 ..< 8 {
            for x in 0 ..< 12 {
                bytes += [UInt8(x * 20), UInt8(y * 30), UInt8((x + y) * 10), 255]
            }
        }
        return CIImage(
            bitmapData: Data(bytes), bytesPerRow: 12 * 4, size: CGSize(width: 12, height: 8),
            format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
    }

    private func check(_ resample: (CIImage, CGSize) -> CIImage) {
        let target = CGSize(width: 18, height: 10)
        let atOrigin = pattern()
        let moved = atOrigin.transformed(by: CGAffineTransform(translationX: 7, y: 5))
        #expect(moved.extent.origin == CGPoint(x: 7, y: 5))

        let expected = resample(atOrigin, target)
        let actual = resample(moved, target)

        #expect(actual.extent == CGRect(origin: .zero, size: target))
        #expect(expected.extent == actual.extent)
        let (a, b) = (MediaProcessing.asMLXArray(actual), MediaProcessing.asMLXArray(expected))
        #expect(a.shape == b.shape)
        guard a.shape == b.shape else { return }
        #expect(abs(a - b).max().item(Float.self) == 0)
    }

    @Test func bicubicIgnoresTheOrigin() {
        check { MediaProcessing.resampleBicubic($0, to: $1) }
    }

    @Test func lanczosIgnoresTheOrigin() {
        check { MediaProcessing.resampleLanczos($0, to: $1) }
    }
}
