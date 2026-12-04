// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if canImport(AVFoundation)
@preconcurrency import AVFoundation
#endif

#if canImport(AVFoundation)
extension UserInput.AudioFormat {
    public var asAudioFormatID: AudioFormatID {
        switch self {
        case .linearPCM:
            return kAudioFormatLinearPCM
        }
    }
}
#endif

extension UserInput.Audio {

    public func asMLXArray(processing: UserInput.AudioProcessing = .init()) async throws
        -> MaterializedArray
    {
        switch source {
        case .url(let url):
            #if canImport(AVFoundation)
            let samples: [Float]
            if let file = try? AVAudioFile(forReading: url) {
                samples = try Self.decode(file, url: url, processing: processing)
            } else {
                // Containers Core Audio cannot open, such as movies.
                samples = try await Self.decodeWithAssetReader(url, processing: processing)
            }
            return MLXArray(samples).materialized()
            #else
            fatalError("Audio processing is not supported on this platform.")
            #endif
        case .array(let array):
            return array
        }
    }

    #if canImport(AVFoundation)

    /// Decodes with AVAudioFile and AVAudioConverter. Unlike AVAssetReader, these do not
    /// start the CoreAudio HAL, which can block on a microphone TCC check on headless hosts.
    private static func decode(
        _ file: AVAudioFile, url: URL, processing: UserInput.AudioProcessing
    ) throws -> [Float] {
        let channels = AVAudioChannelCount(processing.channels)
        guard
            let target = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: processing.sampleRate,
                channels: channels, interleaved: true)
        else {
            throw UserInputError.unableToLoad(url)
        }

        let source = file.processingFormat
        let frames = AVAudioFrameCount(file.length)
        guard frames > 0 else { return [] }
        guard let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: frames) else {
            throw UserInputError.unableToLoad(url)
        }
        try file.read(into: input)

        if source.sampleRate == target.sampleRate, source.channelCount == 1, channels == 1 {
            return samples(input)
        }

        guard let converter = AVAudioConverter(from: source, to: target) else {
            throw UserInputError.unableToLoad(url)
        }
        converter.downmix = true

        let ratio = target.sampleRate / source.sampleRate
        let capacity = AVAudioFrameCount((Double(input.frameLength) * ratio).rounded(.up)) + 1024
        var result: [Float] = []
        var consumed = false
        while true {
            guard let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else {
                throw UserInputError.unableToLoad(url)
            }
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, inputStatus in
                if consumed {
                    inputStatus.pointee = .endOfStream
                    return nil
                }
                consumed = true
                inputStatus.pointee = .haveData
                return input
            }
            if let error { throw error }
            result.append(contentsOf: samples(output))
            switch status {
            case .haveData:
                continue
            case .endOfStream, .inputRanDry:
                return result
            case .error:
                throw UserInputError.unableToLoad(url)
            @unknown default:
                return result
            }
        }
    }

    /// Interleaved float samples of `buffer`.
    private static func samples(_ buffer: AVAudioPCMBuffer) -> [Float] {
        guard let data = buffer.floatChannelData else { return [] }
        let count = Int(buffer.frameLength) * Int(buffer.format.channelCount)
        return Array(UnsafeBufferPointer(start: data[0], count: count))
    }

    private static func decodeWithAssetReader(
        _ url: URL, processing: UserInput.AudioProcessing
    ) async throws -> [Float] {
        let asset = AVURLAsset(url: url)

        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            throw UserInputError.noAudioData(url)
        }

        let settings: [String: Any] = [
            AVFormatIDKey: processing.audioFormat.asAudioFormatID,
            AVSampleRateKey: processing.sampleRate,
            AVNumberOfChannelsKey: processing.channels,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
        ]

        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        let reader = try AVAssetReader(asset: asset)
        reader.add(output)
        reader.startReading()

        var samples: [Float] = []

        while let sampleBuffer = output.copyNextSampleBuffer() {
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }

            let byteCount = CMBlockBufferGetDataLength(blockBuffer)
            var chunk = [Float](repeating: 0, count: byteCount / MemoryLayout<Float>.size)
            CMBlockBufferCopyDataBytes(
                blockBuffer, atOffset: 0, dataLength: byteCount, destination: &chunk)
            samples.append(contentsOf: chunk)
        }

        guard reader.status == .completed else {
            throw reader.error ?? UserInputError.unableToLoad(url)
        }

        return samples
    }

    #endif
}
