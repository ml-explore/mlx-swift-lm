// Copyright © 2026 Apple Inc.

#if canImport(AVFoundation)
import AVFoundation
import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing

/// Audio files decode a chunk at a time. The samples must match a conversion of the
/// whole file in one pass.
@Suite(.serialized)
struct AudioDecodeTests {

    private static func writeTone(
        seconds: Double, sampleRate: Double, channels: AVAudioChannelCount
    ) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("audio-decode-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: channels,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings)
        let format = file.processingFormat
        let frames = AVAudioFrameCount(sampleRate)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        var written = 0
        let total = Int(seconds * sampleRate)
        while written < total {
            let count = min(Int(frames), total - written)
            buffer.frameLength = AVAudioFrameCount(count)
            for channel in 0 ..< Int(channels) {
                let data = buffer.floatChannelData![channel]
                let frequency = 440.0 * Double(channel + 1)
                for i in 0 ..< count {
                    data[i] = Float(
                        0.25 * sin(2 * .pi * frequency * Double(written + i) / sampleRate))
                }
            }
            try file.write(from: buffer)
            written += count
        }
        return url
    }

    /// The whole file read into one buffer and converted in one pass.
    private static func convertInOnePass(
        _ url: URL, processing: UserInput.AudioProcessing
    ) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let target = try #require(
            AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: processing.sampleRate,
                channels: AVAudioChannelCount(processing.channels), interleaved: true))
        let input = try #require(
            AVAudioPCMBuffer(
                pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: input)
        let converter = try #require(AVAudioConverter(from: file.processingFormat, to: target))
        converter.downmix = true
        let capacity =
            AVAudioFrameCount(
                (Double(input.frameLength) * target.sampleRate / file.processingFormat.sampleRate)
                    .rounded(.up)) + 1024
        var result: [Float] = []
        var consumed = false
        while true {
            let output = try #require(AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity))
            let status = converter.convert(to: output, error: nil) { _, inputStatus in
                if consumed {
                    inputStatus.pointee = .endOfStream
                    return nil
                }
                consumed = true
                inputStatus.pointee = .haveData
                return input
            }
            let count = Int(output.frameLength) * Int(target.channelCount)
            result += UnsafeBufferPointer(start: output.floatChannelData![0], count: count)
            if status != .haveData { return result }
        }
    }

    private static func decode(_ url: URL, processing: UserInput.AudioProcessing) async throws
        -> [Float]
    {
        try await UserInput.Audio.url(url).asMLXArray(processing: processing).asArray(Float.self)
    }

    @Test
    func resampledStereoMatchesAOnePassConversion() async throws {
        let url = try Self.writeTone(seconds: 3.5, sampleRate: 44_100, channels: 2)
        defer { try? FileManager.default.removeItem(at: url) }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1

        let decoded = try await Self.decode(url, processing: processing)
        let reference = try Self.convertInOnePass(url, processing: processing)

        #expect(decoded.count == reference.count)
        #expect(zip(decoded, reference).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test
    func monoAtTheTargetRateIsReadUnchanged() async throws {
        let url = try Self.writeTone(seconds: 2.5, sampleRate: 16_000, channels: 1)
        defer { try? FileManager.default.removeItem(at: url) }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1

        let decoded = try await Self.decode(url, processing: processing)
        let reference = try Self.convertInOnePass(url, processing: processing)

        #expect(decoded.count == 40_000)
        #expect(decoded == reference)
    }

    private static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.phys_footprint : 0
    }

    /// Opt-in, since it writes a 115 MB file and reads the process footprint:
    ///   AUDIO_DECODE_BENCH=1 xcodebuild test -scheme mlx-swift-lm-Package \
    ///     -destination 'platform=macOS' \
    ///     -only-testing:MLXLMTests/AudioDecodeTests/peakMemoryStaysNearTheDecodedSize
    @Test(.enabled(if: ProcessInfo.processInfo.environment["AUDIO_DECODE_BENCH"] == "1"))
    func peakMemoryStaysNearTheDecodedSize() async throws {
        let url = try Self.writeTone(seconds: 600, sampleRate: 48_000, channels: 2)
        defer { try? FileManager.default.removeItem(at: url) }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1

        let before = Self.footprint()
        let sampler = Task.detached {
            var peak = before
            while !Task.isCancelled {
                peak = max(peak, Self.footprint())
                try? await Task.sleep(nanoseconds: 1_000_000)
            }
            return peak
        }
        let samples = try await UserInput.Audio.url(url).asMLXArray(processing: processing)
        sampler.cancel()
        let growth = Double(max(await sampler.value, Self.footprint()) - before)
        let decodedBytes = Double(samples.size * MemoryLayout<Float>.size)

        print(
            "Audio decode peak growth \(growth / 1_048_576) MB for \(decodedBytes / 1_048_576) MB")
        #expect(growth < 3 * decodedBytes)
    }
}
#endif
