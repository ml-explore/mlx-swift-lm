// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

struct PromptCacheFileTests {
    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    private func cache(holding array: MLXArray) -> ArraysCache {
        let cache = ArraysCache(size: 1)
        cache[0] = array
        return cache
    }

    @Test func metadataKeysKeepTheirDots() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("cache.safetensors")
        let metadata = [
            "release.beta": "1", "release..beta": "2", ".leading": "3", "trailing.": "4", ".": "5",
        ]
        try savePromptCache(
            url: url, cache: [cache(holding: MLXArray.ones([1, 4]))], metadata: metadata)

        let (_, restored) = try loadPromptCache(url: url)
        #expect(restored == metadata)
    }

    @Test func keyThatLooksReservedWithoutItsDotLoads() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("cache.safetensors")
        // Without its leading dot this key falls in the model state's namespace.
        let metadata = [".__mlx_lm_state_count": "1"]
        try savePromptCache(
            url: url, cache: [cache(holding: MLXArray.ones([1, 4]))], metadata: metadata)

        let snapshot = try loadPromptCacheSnapshot(url: url)
        #expect(snapshot.metadata == metadata)
        #expect(snapshot.state == nil)
    }

    /// Slot counts and indices come from the file; each of these stopped the process or asked
    /// for an array of billions of slots.
    @Test(arguments: [
        ["2.0": "MambaCache", "0.0.0": "-1", "0.0.1": "0"],
        ["2.0": "MambaCache", "0.0.0": "999999999999", "0.0.1": "0"],
        ["2.0": "MambaCache", "0.0.0": "2", "0.0.1": "-1"],
        ["2.0": "MambaCache", "0.0.0": "2", "0.0.1": "5"],
        ["2.0": "ArraysCache", "0.0.0": "-1", "0.0.1": "0"],
        ["2.0": "CacheList", "0.0.0": "-1"],
        ["2.0": "CacheList", "0.0.0": "1", "0.0.1": "KVCache", "0.0.2": "-1", "0.0.3": "0"],
        [
            "2.0": "CacheList", "0.0.0": "2",
            "0.0.1": "ArraysCache", "0.0.2": "5", "0.0.3": "2", "0.0.4": "1", "0.0.5": "0",
            "0.0.6": "ArraysCache", "0.0.7": "1", "0.0.8": "2", "0.0.9": "1", "0.0.10": "0",
        ],
    ])
    func slotCountsAndIndicesOutOfRangeAreRefused(metadata: [String: String]) throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("cache.safetensors")
        try MLX.save(arrays: ["0.0": MLXArray.ones([1, 4])], metadata: metadata, url: url)
        #expect(throws: (any Error).self) {
            _ = try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func metadataIndexPastTheKeysIsRefused() throws {
        let folder = try makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("cache.safetensors")
        // A list slot far past the number of keys would grow the list to that size.
        try MLX.save(
            arrays: ["0.0": MLXArray.ones([1, 4])],
            metadata: ["2.100000": "ArraysCache", "0.0.0": ""], url: url)
        do {
            _ = try loadPromptCacheSnapshot(url: url)
            Issue.record("Expected a corrupt metadata error")
        } catch {
            #expect(error.localizedDescription.contains("metadata index"))
        }
    }
}
