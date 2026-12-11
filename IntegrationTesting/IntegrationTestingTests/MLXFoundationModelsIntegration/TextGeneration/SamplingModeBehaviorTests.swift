// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import Testing

@testable import MLXFoundationModels
import MLXLMCommon

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct DestinationArgs {
    @Guide(description: "Any city in the world.")
    var city: String
}

/// The response text followed by any tool calls. The stream is a parameter so
/// it stays alive while it's read; releasing it cancels the response.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private func generatedOutput(_ stream: TestResponseStream) async throws -> String {
    var output = ""
    for try await event in stream {
        switch event {
        case .appendText(let chunk, _, .response):
            output += chunk
        case .toolCall(_, let name, let arguments):
            output += "\(name)(\(arguments))"
        default:
            break
        }
    }
    return output
}

/// On-device behavioral checks: that wired sampling actually changes output.
///
/// Loads real models, so it lives in the IntegrationTesting xcodeproj (runs on a
/// 27 host). The shim *translation* is unit-tested in `SamplingModeShimTests`
/// (package target). The distributional assertion here is *ordinal* (greedy is
/// more deterministic than high-top-k), never an absolute variance band or
/// token-for-token reproducibility, because GPU reduction-order nondeterminism
/// can flip even an argmax decision.
///
/// DEVICE-TUNING NOTE: `sampleCount`, the prompt, and the top-k value below are
/// starting points; confirm on the first run that high-top-k genuinely produces
/// more distinct completions than greedy on the chosen model, and adjust if the
/// prompt is too constrained for sampling to diverge.
extension ModelLoadingSuite {
    @Suite(.serialized, .timeLimit(.minutes(15))) struct SamplingModeBehaviorTests {}
}

extension ModelLoadingSuite.SamplingModeBehaviorTests {

    private static let sampleCount = 12
    private static let creativePrompt =
        "Write one short, imaginative sentence about the sea. Be unpredictable."

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func promptTranscript(_ text: String) -> Transcript {
        Transcript(entries: [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: text))],
                    responseFormat: nil))
        ])
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func responseText(_ stream: TestResponseStream) async throws -> String {
        var response = ""
        for try await event in stream {
            if case .appendText(let chunk, _, .response) = event {
                response += chunk
            }
        }
        return response
    }

    /// Number of distinct completions across `sampleCount` runs of the same prompt.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func distinctCompletions(
        executor: MLXLanguageModel.Executor,
        model: MLXLanguageModel,
        options: GenerationOptions
    ) async throws -> Int {
        var seen = Set<String>()
        for _ in 0 ..< Self.sampleCount {
            let request = makeExecutorRequest(
                transcript: promptTranscript(Self.creativePrompt),
                generationOptions: options)
            let text = try await responseText(
                try await executeResponse(executor, request: request, model: model))
            seen.insert(text)
        }
        return seen.count
    }

    /// Distinct outputs across `sampleCount` runs of `request`. The output is
    /// the response text followed by any tool calls.
    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func distinctOutputs(
        executor: MLXLanguageModel.Executor,
        model: MLXLanguageModel,
        request: () -> LanguageModelExecutorGenerationRequest
    ) async throws -> Set<String> {
        var seen = Set<String>()
        for _ in 0 ..< Self.sampleCount {
            seen.insert(
                try await generatedOutput(
                    try await executeResponse(executor, request: request(), model: model)))
        }
        return seen
    }

    /// Greedy produces fewer distinct completions than high-top-k sampling —
    /// proving `samplingMode` actually reaches the sampler end-to-end, not just
    /// that the shim compiles. Ordinal, not absolute.
    @Test func greedyIsMoreDeterministicThanHighTopK() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = makeTestModel(TestFixtures.defaultModelID)
        let executor = try makeMLXExecutor(for: model)

        let greedyDistinct = try await distinctCompletions(
            executor: executor, model: model,
            options: GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 24))
        let topKDistinct = try await distinctCompletions(
            executor: executor, model: model,
            options: GenerationOptions(
                samplingMode: .random(top: 200), maximumResponseTokens: 24))

        #expect(
            greedyDistinct < topKDistinct,
            "greedy distinct=\(greedyDistinct) should be < high-top-k distinct=\(topKDistinct)")
        await releaseAllGPUMemory()
    }

    /// Guided generation honors `samplingMode`: greedy produces fewer distinct
    /// responses than high-top-k sampling for the same schema.
    @Test func guidedGreedyIsMoreDeterministicThanHighTopK() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = makeTestModel(TestFixtures.defaultModelID)
        let executor = try makeMLXExecutor(for: model)

        func makeRequest(_ mode: GenerationOptions.SamplingMode)
            -> LanguageModelExecutorGenerationRequest
        {
            makeExecutorRequest(
                transcript: promptTranscript(Self.creativePrompt),
                schema: String.generationSchema,
                generationOptions: GenerationOptions(
                    samplingMode: mode, maximumResponseTokens: 48))
        }

        let greedy = try await distinctOutputs(
            executor: executor, model: model, request: { makeRequest(.greedy) })
        let topK = try await distinctOutputs(
            executor: executor, model: model, request: { makeRequest(.random(top: 200)) })

        #expect(
            greedy.count < topK.count,
            "guided greedy \(greedy.sorted()) should have fewer distinct outputs than high-top-k \(topK.sorted())"
        )
        await releaseAllGPUMemory()
    }

    /// Guided generation honors `temperature` without a sampling mode.
    @Test func guidedZeroTemperatureIsMoreDeterministicThanHighTemperature() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = makeTestModel(TestFixtures.defaultModelID)
        let executor = try makeMLXExecutor(for: model)

        func makeRequest(_ temperature: Double) -> LanguageModelExecutorGenerationRequest {
            makeExecutorRequest(
                transcript: promptTranscript(Self.creativePrompt),
                schema: String.generationSchema,
                generationOptions: GenerationOptions(
                    temperature: temperature, maximumResponseTokens: 48))
        }

        let cold = try await distinctOutputs(
            executor: executor, model: model, request: { makeRequest(0) })
        let hot = try await distinctOutputs(
            executor: executor, model: model, request: { makeRequest(1.0) })

        #expect(
            cold.count < hot.count,
            "guided temperature 0 \(cold.sorted()) should have fewer distinct outputs than temperature 1 \(hot.sorted())"
        )
        await releaseAllGPUMemory()
    }

    /// Required tool calls honor `samplingMode`: greedy produces fewer distinct
    /// arguments than high-top-k sampling at temperature 1.
    @Test func requiredToolArgumentsGreedyIsMoreDeterministicThanHighTopK() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = makeTestModel(TestFixtures.defaultModelID)
        let executor = try makeMLXExecutor(for: model)
        let tool = Transcript.ToolDefinition(
            name: "visit_city",
            description: "Plan a visit to a city.",
            parameters: DestinationArgs.generationSchema)

        func makeRequest(_ mode: GenerationOptions.SamplingMode, temperature: Double? = nil)
            -> LanguageModelExecutorGenerationRequest
        {
            makeExecutorRequest(
                transcript: promptTranscript("Pick a city to visit. Be unpredictable."),
                enabledTools: [tool],
                generationOptions: GenerationOptions(
                    samplingMode: mode, temperature: temperature, maximumResponseTokens: 64,
                    toolCallingMode: .required))
        }

        let greedy = try await distinctOutputs(
            executor: executor, model: model, request: { makeRequest(.greedy) })
        let topK = try await distinctOutputs(
            executor: executor, model: model,
            request: { makeRequest(.random(top: 200), temperature: 1.0) })

        #expect(
            greedy.count < topK.count,
            "required-tool greedy \(greedy.sorted()) should have fewer distinct outputs than high-top-k \(topK.sorted())"
        )
        await releaseAllGPUMemory()
    }
}

extension ModelLoadingSuite {
    @Suite(.serialized, .timeLimit(.minutes(10))) struct GuidedSeedReproducibilityTests {}
}

extension ModelLoadingSuite.GuidedSeedReproducibilityTests {

    private static let seeds: [UInt64] = [1, 2, 3, 4]
    private static let prompt =
        "Write one short, imaginative sentence about the sea. Be unpredictable."

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    private func guidedResponse(
        executor: MLXLanguageModel.Executor, model: MLXLanguageModel, seed: UInt64
    ) async throws -> String {
        let request = makeExecutorRequest(
            transcript: Transcript(entries: [
                .prompt(
                    Transcript.Prompt(
                        segments: [.text(Transcript.TextSegment(content: Self.prompt))],
                        responseFormat: nil))
            ]),
            schema: String.generationSchema,
            generationOptions: GenerationOptions(
                samplingMode: .random(top: 200, seed: seed), maximumResponseTokens: 48))
        return try await generatedOutput(
            try await executeResponse(executor, request: request, model: model))
    }

    /// The seed reaches the guided sampler: each seed reproduces its own
    /// output, and different seeds don't all agree.
    @Test func guidedSameSeedReproducesOutput() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = makeTestModel(TestFixtures.defaultModelID)
        let executor = try makeMLXExecutor(for: model)

        var outputs = Set<String>()
        for seed in Self.seeds {
            let first = try await guidedResponse(executor: executor, model: model, seed: seed)
            let second = try await guidedResponse(executor: executor, model: model, seed: seed)
            #expect(first == second, "seed \(seed) gave \(first) then \(second)")
            outputs.insert(first)
        }

        #expect(
            outputs.count > 1,
            "\(Self.seeds.count) seeds gave \(outputs.count) distinct output(s)")
        await releaseAllGPUMemory()
    }
}

#endif  // FoundationModelsIntegration
