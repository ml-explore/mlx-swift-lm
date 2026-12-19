import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A text fragment or a mono 24 kHz audio fragment from an Omni response.
public enum LFM3OmniEvent: Sendable {
    case text(String)
    case audio([Float])
}

/// A complete Omni response, including the codes needed to replay spoken history.
public struct LFM3OmniResponse: Sendable {
    public let text: String
    public let audio: [Float]
    public let sampleRate: Int
    /// Assistant content with modality markers, suitable for the next chat prompt.
    public let content: String
    /// One row per speech placeholder in `content`, including terminal frames.
    public let audioCodes: [[Int]]
    public let stopReason: GenerateStopReason
}

/// Text and speech generation sharing a container with `ChatSession`.
public final class LFM3OmniSession: Sendable {
    private let container: ModelContainer

    /// Loads the speech component, including LiquidCodec, off the concurrency pool.
    public init(_ container: ModelContainer) async throws {
        try Task.checkCancellation()
        try await container.perform { context in
            let model = try Self.omniModel(context)
            try await model.loadMediaComponents([.speech])
            let codec = try model.speech().codec
            let url = try context.configuration.modelDirectory
                .appending(path: "audio_tokenizer/config.json")
            let configuration: LiquidCodecConfiguration = try await withCheckedThrowingContinuation
            { continuation in
                DispatchQueue.global(qos: .userInitiated).async {
                    continuation.resume(
                        with: Result {
                            try JSONDecoder().decode(
                                LiquidCodecConfiguration.self, from: Data(contentsOf: url))
                        })
                }
            }
            try Task.checkCancellation()
            guard configuration == codec.config else {
                throw VLMError.processing("Unsupported LiquidCodec configuration for LFM3-Omni")
            }
        }
        self.container = container
    }

    private static func omniModel(_ context: ModelContext) throws -> LFM3Omni {
        guard let model = context.model as? LFM3Omni else {
            throw VLMError.processing("LFM3OmniSession requires an LFM3-Omni model")
        }
        return model
    }

    /// Encodes mono 24 kHz samples into speech-history codebook rows.
    public func encodeAudio(_ samples: [Float], sampleRate: Int = 24_000) async throws -> [[Int]] {
        guard sampleRate == 24000 else {
            throw VLMError.processing("LiquidCodec requires 24 kHz audio")
        }
        return try await container.perform { context in
            try Task.checkCancellation()
            let model = try Self.omniModel(context)
            try await model.loadMediaComponents([.speech])
            try Task.checkCancellation()
            let codec = try model.speech().codec
            let codes = try codec.encode(MLXArray(samples).reshaped(1, -1))[0].transposed()
            return (0 ..< codes.dim(0)).map { codes[$0].asArray(Int.self) }
        }
    }

    /// Decodes speech-history rows, omitting terminal frames, into mono 24 kHz samples.
    public func decodeAudio(_ codes: [[Int]]) async throws -> [Float] {
        try await container.perform { context in
            try Task.checkCancellation()
            let model = try Self.omniModel(context)
            let c = model.config
            guard
                codes.allSatisfy({
                    $0.count == c.codebooks && $0.allSatisfy { (0 ..< c.codebookSize).contains($0) }
                })
            else {
                throw VLMError.processing("Invalid Omni audio codebook rows")
            }
            guard
                codes.allSatisfy({
                    !$0.contains(c.audioEndCode) || $0.allSatisfy { $0 == c.audioEndCode }
                })
            else {
                throw VLMError.processing("A terminal Omni speech frame must end every codebook")
            }
            try await model.loadMediaComponents([.speech])
            try Task.checkCancellation()
            let codec = try model.speech().codec
            var samples = [Float]()
            for frames in codes.split(whereSeparator: { $0.allSatisfy { $0 == c.audioEndCode } }) {
                let array = MLXArray(frames.flatMap { $0 }).reshaped(frames.count, c.codebooks)
                    .transposed().expandedDimensions(axis: 0)
                samples.append(
                    contentsOf: try codec.decode(array).reshaped(-1).asArray(Float.self))
            }
            return samples
        }
    }

    /// Generates text and speech, delivering fragments as they become available.
    ///
    /// For spoken history, append earlier responses' `content` as assistant messages and
    /// concatenate their `audioCodes` in message order. Cancellation throws `CancellationError`.
    /// `generateParameters` controls cache and prefill; `parameters` controls sampling.
    public func respond(
        to input: consuming sending UserInput,
        audioOutputCodes: [[Int]] = [], parameters: LFM3OmniGenerationParameters = .init(),
        generateParameters: GenerateParameters = .init(),
        onEvent: @escaping @Sendable (LFM3OmniEvent) -> Void = { _ in }
    ) async throws -> LFM3OmniResponse {
        guard input.tools?.isEmpty != false else {
            throw VLMError.processing(
                "LFM3OmniSession does not support tools; use ChatSession for tool calls")
        }
        return try await container.perform(nonSendable: input) { context, input in
            try Task.checkCancellation()
            let model = try Self.omniModel(context)
            let c = model.config
            guard audioOutputCodes.allSatisfy({ $0.count == c.codebooks }) else {
                throw VLMError.processing("Omni speech history has an invalid codebook count")
            }
            let history =
                audioOutputCodes.isEmpty
                ? nil
                : MLXArray(audioOutputCodes.flatMap { $0 }).reshaped(-1, c.codebooks)
            let prepared = try await context.processor.prepare(input: input)
            var needed: Set<ModelComponent> = [.speech]
            if prepared.image != nil || prepared.video != nil { needed.insert(.vision) }
            if prepared.audio != nil { needed.insert(.audio) }
            try await model.loadMediaComponents(needed)
            try Task.checkCancellation()
            let codec = try model.speech().codec
            var codecState = try codec.newStreamingState()
            var text = ""
            var audio = [Float]()
            var detokenizer = context.tokenizer.makeStreamingDetokenizer()
            var stop = context.configuration.eosTokenIds
            if let eos = context.tokenizer.eosTokenId { stop.insert(eos) }
            let markers = Set([c.audioStartToken, c.mixedStartToken, c.textEndToken]).union(stop)
            func emitAudio(_ values: MLXArray) {
                let samples = values.reshaped(-1).asArray(Float.self)
                if !samples.isEmpty {
                    audio.append(contentsOf: samples)
                    onEvent(.audio(samples))
                }
            }
            var cache = try model.newCache(parameters: generateParameters)
            let result = try model.generateOmni(
                input: prepared, audioOutputCodes: history, cache: &cache,
                parameters: parameters, generateParameters: generateParameters, stopTokens: stop,
                suppressedTokens: Set(
                    context.configuration.generationConfig?.suppressTokens?.values ?? [])
            ) { event in
                switch event {
                case .token(let token):
                    if !markers.contains(token) {
                        detokenizer.append(token: token)
                        if let chunk = detokenizer.next(), !chunk.isEmpty {
                            text += chunk
                            onEvent(.text(chunk))
                        }
                    }
                case .audio(let codes):
                    emitAudio(
                        try codec.decode(
                            codes.reshaped(1, -1, 1), state: codecState, finalize: false))
                case .audioEnd:
                    emitAudio(
                        try codec.decode(
                            MLXArray.zeros([1, c.codebooks, 0], dtype: .int32), state: codecState))
                    codecState = try codec.newStreamingState()
                }
            }
            emitAudio(
                try codec.decode(
                    MLXArray.zeros([1, c.codebooks, 0], dtype: .int32), state: codecState))
            if let tail = detokenizer.finish(), !tail.isEmpty {
                text += tail
                onEvent(.text(tail))
            }
            let codes = (0 ..< result.codes.dim(0)).map { result.codes[$0].asArray(Int.self) }
            return LFM3OmniResponse(
                text: text, audio: audio, sampleRate: codec.config.sampleRate,
                content: context.tokenizer.decode(
                    tokenIds: result.tokens.filter { !stop.contains($0) || $0 == c.textEndToken },
                    skipSpecialTokens: false),
                audioCodes: codes, stopReason: result.stopReason)
        }
    }
}
