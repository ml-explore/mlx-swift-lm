// Copyright © 2025 Apple Inc.

import Foundation
import FoundationModels
import MLXLMCommon
import Testing

@testable import MLXFoundationModels

#if FoundationModelsIntegration
import MLXGuidedGeneration
#endif

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

@Suite("MLXLanguageModel initialization")
struct MLXLanguageModelInitTests {

    @Test("modelID returns configuration.name")
    func identifier() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: "mlx-community/Qwen3-4B-4bit"),
            capabilities: [.reasoning],
            weightsLocation: { _ in URL(fileURLWithPath: "/tmp") },
            load: { configuration, progress in
                try await loadModelContainer(
                    from: StubDownloader(), using: StubTokenizerLoader(),
                    configuration: configuration, progress: progress)
            }
        )
        #expect(model.modelID == "mlx-community/Qwen3-4B-4bit")
    }

    @Test("progress-aware loader initializer remains constructible")
    func progressAwareLoader() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }

        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: "mlx-community/Qwen3-4B-4bit"),
            weightsLocation: { _ in URL(fileURLWithPath: "/tmp") },
            progress: .weights { _ in },
            load: { configuration, progress in
                try await loadModelContainer(
                    from: StubDownloader(), using: StubTokenizerLoader(),
                    configuration: configuration, progress: progress)
            }
        )

        #expect(model.modelID == "mlx-community/Qwen3-4B-4bit")
    }
}

// MARK: - Test Stubs

/// Minimal `Downloader` conformance. The tests in this suite only verify
/// MLXLanguageModel's construction surface; no download is actually invoked.
private struct StubDownloader: Downloader {
    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        URL(fileURLWithPath: "/tmp/\(id)")
    }
}

/// Minimal `TokenizerLoader` conformance. As above, never invoked here.
private struct StubTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        StubTokenizer()
    }
}

/// Empty `Tokenizer` conformance returned by `StubTokenizerLoader.load`.
/// All operations no-op or return empty results -- this exists only so the
/// loader has something to hand back.
private struct StubTokenizer: Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

// MARK: - Temperature plumbing

/// Pure-function tests for the `Double?` (FoundationModels) →
/// `Float?` (MLXLMCommon `GenerateParameters.temperature`) translation
/// done by the unconstrained-generation path. Verifies the clamp
/// semantics that prevent negative sampling temperatures from landing
/// in `CategoricalSampler` and producing inverted distributions.
@Suite("Temperature plumbing")
struct TemperaturePlumbingTests {

    @Test("nil temperature returns nil so the sampler default is used")
    func nilPassesThrough() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(MLXLanguageModel.Executor.clampedTemperature(nil) == nil)
    }

    @Test("zero passes through unchanged — greedy via ArgMaxSampler")
    func zeroPassesThrough() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(MLXLanguageModel.Executor.clampedTemperature(0) == 0)
    }

    @Test("positive value passes through unchanged")
    func positivePassesThrough() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(MLXLanguageModel.Executor.clampedTemperature(0.7) == Float(0.7))
    }

    @Test("negative value clamps to zero")
    func negativeClampsToZero() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(MLXLanguageModel.Executor.clampedTemperature(-0.5) == 0)
    }

    @Test("Double precision narrows to Float without surprise")
    func doubleNarrowsToFloat() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        // Sanity check: 0.1 in Double rounds slightly differently than 0.1 in
        // Float. The helper's contract is `Float(max(0, value))`, so we assert
        // exactly that, not arbitrary equality.
        #expect(MLXLanguageModel.Executor.clampedTemperature(0.1) == Float(0.1))
    }
}

// MARK: - Typed error mapping

/// Pure-function tests for the `GrammarError → Error` translation in
/// `Executor.mapGrammarError(_:)`. Verifies that the one xgrammar case where
/// user-fault is provable (`invalidJSONSchema`) maps to the typed
/// `LanguageModelError.unsupportedGenerationGuide`, and everything else
/// passes through untyped so internal-shim failures don't masquerade as
/// developer mistakes.
@Suite("GrammarError typed mapping")
struct GrammarErrorMappingTests {

    @Test("invalidJSONSchema maps to LanguageModelError.unsupportedGenerationGuide")
    func invalidJSONSchemaMapsToTypedError() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let mapped = MLXLanguageModel.Executor.mapGrammarError(
            .invalidJSONSchema(
                "xgrammar rejected the schema: top-level type must be a string")
        )

        guard case LanguageModelError.unsupportedGenerationGuide(let payload) = mapped
        else {
            Issue.record(
                "Expected LanguageModelError.unsupportedGenerationGuide, got \(type(of: mapped)): \(mapped)"
            )
            return
        }
        #expect(
            payload.schemaName == nil,
            "We can't recover the schema name from the xgrammar error path")
        #expect(
            payload.debugDescription
                == "xgrammar rejected the schema: top-level type must be a string",
            "Provider's raw error message should pass through verbatim into debugDescription"
        )
    }

    @Test("constraintCompilationFailed passes through unchanged (origin is ambiguous)")
    func constraintCompilationFailedPassesThrough() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let original = GrammarError.constraintCompilationFailed("matcher init failed")
        let mapped = MLXLanguageModel.Executor.mapGrammarError(original)

        guard case GrammarError.constraintCompilationFailed(let msg) = mapped else {
            Issue.record(
                "Expected GrammarError.constraintCompilationFailed unchanged, got \(type(of: mapped)): \(mapped)"
            )
            return
        }
        #expect(msg == "matcher init failed")
    }

    @Test("tokenizerCreationFailed passes through unchanged (internal shim failure)")
    func tokenizerCreationFailedPassesThrough() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let original = GrammarError.tokenizerCreationFailed("vocab extraction failed")
        let mapped = MLXLanguageModel.Executor.mapGrammarError(original)

        guard case GrammarError.tokenizerCreationFailed(let msg) = mapped else {
            Issue.record(
                "Expected GrammarError.tokenizerCreationFailed unchanged, got \(type(of: mapped)): \(mapped)"
            )
            return
        }
        #expect(msg == "vocab extraction failed")
    }
}

/// Decodes each id to a fixed piece of text.
private struct PieceTokenizer: Tokenizer {
    let pieces: [Int: String]
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { pieces[$0] ?? "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { pieces[id] }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

@Suite("Required tool reasoning hand-off")
struct ImplicitEndTokenCountTests {
    private let tokenizer = PieceTokenizer(pieces: [
        1: "plan", 2: "</think>", 3: "<tool_call>", 4: "<tool", 5: "_call>",
    ])

    @Test func countsTheTokensThatSpellAnImplicitEnd() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let config = QwenReasoningProtocol.tagged
        let count = { (ids: [Int]) in
            MLXLanguageModel.Executor.implicitEndTokenCount(
                ids, config: config, tokenizer: tokenizer)
        }
        #expect(count([1, 3]) == 1)
        #expect(count([1, 4, 5]) == 2)
        #expect(count([1, 2]) == 0)
        #expect(count([3, 1, 2]) == 0)
        #expect(count([]) == 0)
    }
}

#endif  // FoundationModelsIntegration && canImport(FoundationModels)
