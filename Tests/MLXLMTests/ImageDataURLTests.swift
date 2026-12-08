// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXVLM

@Suite struct ImageDataURLTests {
    /// A 2x1 PNG whose base64 holds `+`, `/` and `=`.
    let base64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPgEpFjOJFi1AAABskCGzDccEoAAAAASUVORK5CYII="
    let pixels: [UInt8] = [10, 20, 30, 200, 100, 50]

    @Test func percentEncodedPayloadDecodes() throws {
        let encoded = base64.replacing("+", with: "%2B").replacing("/", with: "%2F")
            .replacing("=", with: "%3D")
        let url = try #require(URL(string: "data:image/png;base64,\(encoded)"))
        #expect(try RGB8Image(.url(url)).bytes == pixels)
    }

    @Test func lineBrokenPayloadDecodes() throws {
        // `URL(string:)` percent-encodes the line breaks.
        var lines: [Substring] = []
        var rest = base64[...]
        while !rest.isEmpty {
            lines.append(rest.prefix(40))
            rest = rest.dropFirst(40)
        }
        let url = try #require(
            URL(string: "data:image/png;base64,\(lines.joined(separator: "\r\n"))"))
        #expect(url.absoluteString.contains("%0D%0A"))
        #expect(try RGB8Image(.url(url)).bytes == pixels)
    }

    @Test func strayPercentSignIsIgnored() throws {
        // `URL(string:)` writes it as "%25"; base64 decoding skips the "%".
        let url = try #require(URL(string: "data:image/png;base64,iVBO%Rw0K\(base64.dropFirst(8))"))
        #expect(url.absoluteString.contains("%25"))
        #expect(try RGB8Image(.url(url)).bytes == pixels)
    }
}
