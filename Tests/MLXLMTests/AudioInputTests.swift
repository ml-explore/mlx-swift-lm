import AVFoundation
import Foundation
import MLX
import MLXLMCommon
import XCTest

final class AudioInputTests: XCTestCase {
    func testMonoAndStereoFilesResampleToTheSameMonoSignal() async throws {
        let rate = 48_000.0
        let samples = (0 ..< 4800).map { Float(0.2 * sin(2 * .pi * 440 * Double($0) / rate)) }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1
        var reference: MLXArray?
        for channels in [1, 2] {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString + ".caf")
            defer { try? FileManager.default.removeItem(at: url) }
            do {
                let file = try AVAudioFile(
                    forWriting: url,
                    settings: [
                        AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate,
                        AVNumberOfChannelsKey: channels, AVLinearPCMBitDepthKey: 32,
                        AVLinearPCMIsFloatKey: true,
                    ])
                let buffer = try XCTUnwrap(
                    AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 4800))
                buffer.frameLength = 4800
                let data = try XCTUnwrap(buffer.floatChannelData)
                for channel in 0 ..< channels {
                    for (index, sample) in samples.enumerated() { data[channel][index] = sample }
                }
                try file.write(from: buffer)
            }
            let loaded = try await UserInput.Audio.url(url).asMLXArray(processing: processing)
            XCTAssertEqual(loaded.shape, [1600])
            XCTAssertTrue(all(isFinite(loaded)).item(Bool.self))
            XCTAssertGreaterThan(abs(loaded).max().item(Float.self), 0.1)
            if let reference {
                XCTAssertLessThan(abs(loaded - reference).max().item(Float.self), 1e-5)
            } else {
                reference = loaded
            }
        }
    }

    func testMovieAudioLoadsAsFiniteMonoSamples() async throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "audio_only", withExtension: "mov"))
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = 16_000
        processing.channels = 1
        let loaded = try await UserInput.Audio.url(url).asMLXArray(processing: processing)
        XCTAssertEqual(loaded.ndim, 1)
        XCTAssertGreaterThan(loaded.size, 0)
        XCTAssertTrue(all(isFinite(loaded)).item(Bool.self))
    }

    func testBigEndianAudioLoadsAsNativeFloats() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString + ".aiff")
        defer { try? FileManager.default.removeItem(at: url) }
        let rate = 16_000.0
        let expected = (0 ..< 1600).map { Float(0.2 * sin(2 * .pi * 440 * Double($0) / rate)) }
        do {
            let file = try AVAudioFile(
                forWriting: url,
                settings: [
                    AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate,
                    AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
                    AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: true,
                ])
            let buffer = try XCTUnwrap(
                AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1600))
            buffer.frameLength = 1600
            let channel = try XCTUnwrap(buffer.floatChannelData)[0]
            for (index, sample) in expected.enumerated() { channel[index] = sample }
            try file.write(from: buffer)
        }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = rate
        let loaded = try await UserInput.Audio.url(url).asMLXArray(processing: processing)
        XCTAssertEqual(loaded.shape, [expected.count])
        XCTAssertTrue(all(isFinite(loaded)).item(Bool.self))
        XCTAssertLessThan(abs(loaded - MLXArray(expected)).max().item(Float.self), 1.0 / 32768)
    }
}
