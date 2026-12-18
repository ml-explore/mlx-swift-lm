// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon

#if canImport(CoreImage)
import CoreImage
import ImageIO
#endif
#if canImport(CoreMedia)
import CoreMedia
#endif

/// An RGB color with components from 0 to 1.
///
/// In JSON it is a name, such as `"red"`, or `{ "red": 1, "green": 0.5, "blue": 0 }`.
public struct ScriptedColor: Sendable, Hashable {
    public var red: Double
    public var green: Double
    public var blue: Double

    public init(red: Double, green: Double, blue: Double) {
        self.red = red
        self.green = green
        self.blue = blue
    }

    public static let red = ScriptedColor(red: 1, green: 0, blue: 0)
    public static let green = ScriptedColor(red: 0, green: 1, blue: 0)
    public static let blue = ScriptedColor(red: 0, green: 0, blue: 1)
    public static let white = ScriptedColor(red: 1, green: 1, blue: 1)
    public static let black = ScriptedColor(red: 0, green: 0, blue: 0)
    public static let gray = ScriptedColor(red: 0.5, green: 0.5, blue: 0.5)

    static let named: [String: ScriptedColor] = [
        "red": .red, "green": .green, "blue": .blue, "white": .white, "black": .black,
        "gray": .gray,
    ]

    /// 8-bit sRGB components.
    var bytes: (UInt8, UInt8, UInt8) {
        func byte(_ value: Double) -> UInt8 { UInt8((min(max(value, 0), 1) * 255).rounded()) }
        return (byte(red), byte(green), byte(blue))
    }

    func mixed(with other: ScriptedColor, _ t: Double) -> ScriptedColor {
        ScriptedColor(
            red: red + (other.red - red) * t, green: green + (other.green - green) * t,
            blue: blue + (other.blue - blue) * t)
    }
}

public enum ScriptedMediaError: Error, Equatable {
    /// The source needs a framework this platform does not have, such as Core Image.
    case unsupportedSource(String)
    /// A size or count is zero or negative.
    case invalidSize(String)
    /// The file could not be written.
    case writeFailed(String)
}

// MARK: - Image

/// A synthetic image for a transcript: a fill, a size, and how it reaches `UserInput`.
///
/// Every source carries the same pixels, so a test can compare them.
public struct ScriptedImage: Sendable, Hashable {

    public enum Fill: Sendable, Hashable {
        case solid(ScriptedColor)
        /// From the first color at the left edge to the second at the right.
        case gradient(ScriptedColor, ScriptedColor)
    }

    /// How the image reaches `UserInput.Image`.
    public enum Source: String, Sendable, Hashable, Codable {
        /// A `CIImage` in memory.
        case ciImage
        /// A PNG file in the temporary directory, passed by URL.
        case png
        /// An 8-bit `[height, width, 3]` array. `UserInput` reads a height of 3 or 4 as
        /// channels first, so use another height.
        case array
    }

    public var fill: Fill
    public var width: Int
    public var height: Int
    public var source: Source
    /// The image's `UserInput.Image.label`.
    public var label: String?

    public init(
        _ fill: Fill, width: Int = 64, height: Int = 64, source: Source = .ciImage,
        label: String? = nil
    ) {
        self.fill = fill
        self.width = width
        self.height = height
        self.source = source
        self.label = label
    }

    public static func solid(
        _ color: ScriptedColor, width: Int = 64, height: Int = 64, source: Source = .ciImage,
        label: String? = nil
    ) -> ScriptedImage {
        ScriptedImage(.solid(color), width: width, height: height, source: source, label: label)
    }

    public static func gradient(
        _ from: ScriptedColor, _ to: ScriptedColor, width: Int = 64, height: Int = 64,
        source: Source = .ciImage, label: String? = nil
    ) -> ScriptedImage {
        ScriptedImage(
            .gradient(from, to), width: width, height: height, source: source, label: label)
    }

    /// The pixels as 8-bit RGBA, row by row from the top.
    public func rgba() throws -> [UInt8] {
        guard width > 0, height > 0 else {
            throw ScriptedMediaError.invalidSize("image \(width)x\(height)")
        }
        let row: [UInt8] = (0 ..< width).flatMap { x -> [UInt8] in
            let color: ScriptedColor =
                switch fill {
                case .solid(let color): color
                case .gradient(let from, let to):
                    from.mixed(with: to, width > 1 ? Double(x) / Double(width - 1) : 0)
                }
            let (r, g, b) = color.bytes
            return [r, g, b, 255]
        }
        return Array([[UInt8]](repeating: row, count: height).joined())
    }

    public func userInputImage() throws -> UserInput.Image {
        switch source {
        case .array:
            let rgb = try rgba().enumerated().compactMap { $0.offset % 4 == 3 ? nil : $0.element }
            let array = MLXArray(rgb, [height, width, 3])
            return .array(array.materialized(), label: label)
        case .ciImage:
            #if canImport(CoreImage)
            return .ciImage(try ciImage(), label: label)
            #else
            throw ScriptedMediaError.unsupportedSource("ciImage")
            #endif
        case .png:
            #if canImport(CoreImage)
            return .url(try writePNG(), label: label)
            #else
            throw ScriptedMediaError.unsupportedSource("png")
            #endif
        }
    }

    #if canImport(CoreImage)
    func ciImage() throws -> CIImage {
        CIImage(
            bitmapData: Data(try rgba()), bytesPerRow: width * 4,
            size: CGSize(width: width, height: height), format: .RGBA8,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
    }

    /// Writes the image to a file named for its contents, so the same image reuses one file.
    ///
    /// An existing file already holds these pixels. A new one is encoded in memory and
    /// written atomically, so a test running at the same time never reads a partial file.
    func writePNG() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("MLXScriptedLM-media", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("image-\(contentKey).png")
        if FileManager.default.fileExists(atPath: url.path) {
            return url
        }

        let pixels = try rgba()
        let png = NSMutableData()
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
            let provider = CGDataProvider(data: Data(pixels) as CFData),
            let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithData(
                png as CFMutableData, "public.png" as CFString, 1, nil)
        else {
            throw ScriptedMediaError.writeFailed(url.path)
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ScriptedMediaError.writeFailed(url.path)
        }
        do {
            try (png as Data).write(to: url, options: .atomic)
        } catch {
            throw ScriptedMediaError.writeFailed(url.path)
        }
        return url
    }
    #endif

    /// A stable name for the pixels, independent of the source and label.
    var contentKey: String {
        let fillKey =
            switch fill {
            case .solid(let color): "s\(color.bytes)"
            case .gradient(let from, let to): "g\(from.bytes)\(to.bytes)"
            }
        return "\(width)x\(height)-\(fnv1a(fillKey))"
    }
}

/// FNV-1a, for stable file names.
private func fnv1a(_ text: String) -> String {
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325
    for byte in text.utf8 {
        hash ^= UInt64(byte)
        hash = hash &* 0x100_0000_01b3
    }
    return String(hash, radix: 16)
}

// MARK: - Video

/// A synthetic video: frames shown at a fixed rate, passed as decoded frames.
public struct ScriptedVideo: Sendable, Hashable {
    public var frames: [ScriptedImage]
    public var framesPerSecond: Double

    public init(frames: [ScriptedImage], framesPerSecond: Double = 2) {
        self.frames = frames
        self.framesPerSecond = framesPerSecond
    }

    /// `count` solid frames that cycle through `colors`.
    public static func frames(
        count: Int, framesPerSecond: Double = 2, width: Int = 64, height: Int = 64,
        colors: [ScriptedColor] = [.red, .green, .blue]
    ) -> ScriptedVideo {
        ScriptedVideo(
            frames: (0 ..< count).map {
                .solid(colors[$0 % max(colors.count, 1)], width: width, height: height)
            },
            framesPerSecond: framesPerSecond)
    }

    public var duration: Double { Double(frames.count) / framesPerSecond }

    /// A `UserInput.Video` of decoded frames, frame `i` at `i / framesPerSecond` seconds.
    public func userInputVideo() throws -> UserInput.Video {
        guard !frames.isEmpty, framesPerSecond > 0 else {
            throw ScriptedMediaError.invalidSize(
                "video of \(frames.count) frames at \(framesPerSecond) fps")
        }
        #if canImport(CoreMedia)
        let timescale: Int32 = 600
        return .frames(
            try frames.enumerated().map { index, frame in
                let seconds = Double(index) / framesPerSecond
                return UserInput.VideoFrame(
                    image: try frame.userInputImage(),
                    timeStamp: CMTime(
                        value: Int64((seconds * Double(timescale)).rounded()),
                        timescale: timescale))
            })
        #else
        throw ScriptedMediaError.unsupportedSource("video frames")
        #endif
    }
}

// MARK: - Audio

/// Synthetic mono audio: a tone or silence.
public struct ScriptedAudio: Sendable, Hashable {

    public enum Signal: Sendable, Hashable {
        /// A sine wave at this frequency in hertz.
        case tone(Double)
        case silence
    }

    /// How the audio reaches `UserInput.Audio`.
    public enum Source: String, Sendable, Hashable, Codable {
        /// Float samples in memory, at ``sampleRate``.
        case array
        /// A 16-bit PCM WAV file in the temporary directory, passed by URL.
        case wav
    }

    public var signal: Signal
    public var seconds: Double
    public var sampleRate: Double
    public var source: Source

    public init(
        _ signal: Signal, seconds: Double = 1, sampleRate: Double = 16_000,
        source: Source = .array
    ) {
        self.signal = signal
        self.seconds = seconds
        self.sampleRate = sampleRate
        self.source = source
    }

    public static func tone(
        _ frequency: Double = 440, seconds: Double = 1, sampleRate: Double = 16_000,
        source: Source = .array
    ) -> ScriptedAudio {
        ScriptedAudio(.tone(frequency), seconds: seconds, sampleRate: sampleRate, source: source)
    }

    public static func silence(
        seconds: Double = 1, sampleRate: Double = 16_000, source: Source = .array
    ) -> ScriptedAudio {
        ScriptedAudio(.silence, seconds: seconds, sampleRate: sampleRate, source: source)
    }

    /// The samples, from -0.5 to 0.5.
    public func samples() throws -> [Float] {
        let count = Int((seconds * sampleRate).rounded())
        guard count > 0 else {
            throw ScriptedMediaError.invalidSize("audio of \(seconds)s at \(sampleRate) Hz")
        }
        switch signal {
        case .silence:
            return [Float](repeating: 0, count: count)
        case .tone(let frequency):
            return (0 ..< count).map {
                Float(0.5 * sin(2 * Double.pi * frequency * Double($0) / sampleRate))
            }
        }
    }

    /// For the `array` source, pass `UserInput.AudioProcessing` with the same sample rate:
    /// samples in memory are used as they are.
    public func userInputAudio() throws -> UserInput.Audio {
        switch source {
        case .array: .array(MLXArray(try samples()).materialized())
        case .wav: .url(try writeWAV())
        }
    }

    func writeWAV() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("MLXScriptedLM-media", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let signalKey =
            switch signal {
            case .tone(let frequency): "tone\(frequency)"
            case .silence: "silence"
            }
        let url = directory.appendingPathComponent(
            "audio-\(fnv1a("\(signalKey)-\(seconds)-\(sampleRate)")).wav")

        let pcm = try samples().map { Int16((max(-1, min(1, $0)) * 32767).rounded()) }
        var data = Data()
        func append<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        let rate = UInt32(sampleRate.rounded())
        let dataSize = UInt32(pcm.count * 2)
        data.append(contentsOf: Array("RIFF".utf8))
        append(UInt32(36) + dataSize)
        data.append(contentsOf: Array("WAVEfmt ".utf8))
        append(UInt32(16))  // fmt chunk size
        append(UInt16(1))  // PCM
        append(UInt16(1))  // mono
        append(rate)
        append(rate * 2)  // byte rate
        append(UInt16(2))  // block align
        append(UInt16(16))  // bits per sample
        data.append(contentsOf: Array("data".utf8))
        append(dataSize)
        for sample in pcm { append(sample) }

        do {
            try data.write(to: url, options: .atomic)
        } catch {
            throw ScriptedMediaError.writeFailed(url.path)
        }
        return url
    }
}
