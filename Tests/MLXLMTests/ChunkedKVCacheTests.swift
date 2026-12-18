import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite struct ChunkedKVCacheTests {
    private func append(_ tokens: ClosedRange<Int>, to cache: any KVCache) {
        let keys = MLXArray(tokens.map(Float.init)).reshaped(1, 1, tokens.count, 1)
        _ = cache.update(keys: keys, values: keys + 100)
    }

    private func expectWindow(_ tokens: [Float], in cache: any KVCache) throws {
        let window = try #require(cache.currentKeyValues())
        #expect(window.keys.asArray(Float.self) == tokens)
        #expect(window.values.asArray(Float.self) == tokens.map { $0 + 100 })
    }

    @Test func trimFrontUsesWrittenTokens() throws {
        let cache = ChunkedKVCache(chunkSize: 4)
        cache.step = 8
        append(1 ... 6, to: cache)

        cache.maybeTrimFront()

        #expect(cache.offset == 6)
        try expectWindow([3, 4, 5, 6], in: cache)
    }

    @Test func copyAndRestoreKeepTheSameWritePosition() throws {
        let cache = ChunkedKVCache(chunkSize: 4)
        cache.step = 8
        append(1 ... 8, to: cache)
        cache.maybeTrimFront()

        let copy = cache.copy()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: [cache])
        let (loaded, _) = try loadPromptCache(url: url)
        let restored = try #require(loaded.first as? ChunkedKVCache)

        for candidate in [cache, copy, restored] {
            #expect(candidate.offset == 8)
            append(9 ... 9, to: candidate)
            #expect(candidate.offset == 9)
            try expectWindow([5, 6, 7, 8, 9], in: candidate)
        }

        // The append grows the allocation. Saving must still contain only written tokens.
        #expect(cache.state.map { $0.dim(2) } == [5, 5])
        let continued = try ChunkedKVCache.restore(state: cache.state, metaState: cache.metaState)
        #expect(continued.offset == 9)
        try expectWindow([5, 6, 7, 8, 9], in: continued)
    }

    @Test func rewindRequiresEnoughTokensInEveryLayer() throws {
        let full = KVCacheSimple()
        let chunked = ChunkedKVCache(chunkSize: 4)
        chunked.step = 8
        append(1 ... 8, to: full)
        append(1 ... 8, to: chunked)
        chunked.maybeTrimFront()
        let caches: [any KVCache] = [full, chunked]

        #expect(!canTrimPromptCache(caches, numTokens: 5))
        #expect(trimPromptCache(caches, numTokens: 5) == 0)
        #expect(caches.map(\.offset) == [8, 8])
        #expect(trimPromptCache(caches, numTokens: 4) == 4)
        #expect(caches.map(\.offset) == [4, 4])
        append(5 ... 5, to: chunked)
        #expect(chunked.offset == 5)
        try expectWindow([5], in: chunked)
    }

    @Test func restoreRejectsInvalidAbsolutePositions() {
        let token = MLXArray.ones([1, 1, 1, 1])
        for start in [-1, Int.max] {
            #expect(throws: KVCacheError.self) {
                try ChunkedKVCache.restore(state: [token, token], metaState: ["4", String(start)])
            }
        }
    }
}
