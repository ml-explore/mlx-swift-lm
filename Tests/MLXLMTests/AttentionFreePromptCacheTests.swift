// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// An attention-free model's cache keeps no position of its own, so a saved snapshot has to.
struct AttentionFreePromptCacheTests {
    private func makeContext() throws -> ModelContext {
        let json = """
            {
                "model_type": "mamba2",
                "num_heads": 4,
                "head_dim": 4,
                "vocab_size": 100,
                "hidden_size": 16,
                "state_size": 8,
                "num_hidden_layers": 2,
                "layer_norm_epsilon": 1e-5,
                "conv_kernel": 4,
                "n_groups": 1,
                "use_bias": false,
                "use_conv_bias": true,
                "tie_word_embeddings": false,
                "time_step_limit": [0.0, 100.0]
            }
            """
        let model = Mamba2Model(
            try JSONDecoder().decode(Mamba2Configuration.self, from: Data(json.utf8)))
        eval(model)
        let processor = TestInputProcessor()
        return ModelContext(
            configuration: processor.configuration, model: model, processor: processor,
            tokenizer: processor.tokenizer)
    }

    private func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
    }

    @Test func restoredSessionResumesAtTheSavedPosition() async throws {
        let context = try makeContext()
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
        let session = ChatSession(context, generateParameters: parameters)
        _ = try await session.respond(to: "hello there")
        let processed = try #require(try await session.cacheStatus().processedTokenCount)
        #expect(processed > 0)

        let url = temporaryURL()
        defer { try? FileManager.default.removeItem(at: url) }
        try await session.saveCache(to: url)
        let restored = ChatSession(
            context, promptCache: try loadPromptCacheSnapshot(url: url),
            generateParameters: parameters)
        #expect(try await restored.cacheStatus().processedTokenCount == processed)

        let (prefixes, continuation) = AsyncStream<Int>.makeStream()
        restored.generateParameters.prefill.prefix = { continuation.yield($0) }
        _ = try await restored.respond(to: "and again")
        var iterator = prefixes.makeAsyncIterator()
        #expect(await iterator.next() == processed)
    }

    @Test func positionSurvivesASaveOfALoadedCache() throws {
        let cache = MambaCache()
        cache[0] = MLXArray.ones([1, 3, 4])
        cache[1] = MLXArray.ones([1, 2, 4, 4])
        cache.offset = 7

        let first = temporaryURL()
        let second = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: first)
            try? FileManager.default.removeItem(at: second)
        }
        try savePromptCache(url: first, cache: [cache])
        let (loaded, metadata) = try loadPromptCache(url: first)
        #expect(loaded.map(\.offset) == [7])
        #expect(metadata.isEmpty)

        let tokens = Array(1 ... 7)
        let callerMetadata = ["model": "mamba2"]
        try savePromptCache(url: second, cache: loaded, metadata: callerMetadata, tokens: tokens)
        let snapshot = try loadPromptCacheSnapshot(url: second)
        #expect(snapshot.cache.map(\.offset) == [7])
        #expect(snapshot.tokens == tokens)
        #expect(snapshot.metadata == callerMetadata)
    }
}
