import Foundation
import MLX
import Testing

@testable import MLXLMCommon

private let cacheCreators: [@Sendable () -> any KVCache] = [
    { KVCacheSimple() },
    { RotatingKVCache(maxSize: 32) },
    { QuantizedKVCache() },
    { VarianceNormalizedKVCache(tileSize: 32, keyBits: 4, valueBits: 4) },
    { ChunkedKVCache(chunkSize: 16) },
    { DirectAttentionKVCache() },
    { ArraysCache(size: 2) },
    { MambaCache() },
]

@Test func testRewindableConvolutionCacheRoundTripsPromptCacheState() throws {
    let cache = RewindableConvolutionCache(stateLength: 2, rollbackCapacity: 8)
    let initial = MLXArray.zeros([1, 2, 4])
    let input = MLXArray((0 ..< 20).map(Float.init)).reshaped(1, 5, 4)
    cache.record(
        input: input, initialState: initial,
        currentState: input[0..., (-2)..., 0...])

    let url = tempURL()
    defer { try? FileManager.default.removeItem(at: url) }
    try savePromptCache(url: url, cache: [cache], metadata: [:])
    let (loaded, _) = try loadPromptCache(url: url)
    let restored = try #require(loaded.first as? RewindableConvolutionCache)

    #expect(restored.offset == 5)
    #expect(restored.stateLength == 2)
    #expect(restored.rollbackCapacity == 8)
    assertArraysClose(restored.state, cache.state)
    #expect(restored.trim(2) == 2)
    #expect(restored.offset == 3)
}

@Test func testRewindableConvolutionCacheCopyPreservesPreparedBatchMetadata() throws {
    let cache = RewindableConvolutionCache(stateLength: 2, rollbackCapacity: 8)
    cache.prepare(lengths: [5, 3])
    let copy = try #require(cache.copy() as? RewindableConvolutionCache)

    #expect(copy.currentLengths?.asArray(Int.self) == [5, 3])
    #expect(copy.stateLength == 2)
    #expect(copy.rollbackCapacity == 8)
}

@Test func testHybridConvolutionTrimFailsWithoutPartiallyTrimmingAttention() {
    for convolutionFirst in [false, true] {
        let convolution = RewindableConvolutionCache(stateLength: 2, rollbackCapacity: 8)
        let input = MLXArray.ones([1, 12, 4])
        convolution.record(
            input: input, initialState: MLXArray.zeros([1, 2, 4]),
            currentState: input[0..., (-2)..., 0...])
        let attention = KVCacheSimple()
        let kv = MLXArray.ones([1, 1, 12, 4])
        _ = attention.update(keys: kv, values: kv)
        let caches: [KVCache] =
            convolutionFirst
            ? [convolution, attention] : [attention, convolution]
        #expect(trimPromptCache(caches, numTokens: 9) == 0)
        #expect(convolution.offset == 12)
        #expect(attention.offset == 12)
        #expect(CacheList(caches[0], caches[1]).trim(9) == 0)
        #expect(convolution.offset == 12)
        #expect(attention.offset == 12)
        #expect(trimPromptCache(caches, numTokens: 8) == 8)
        #expect(convolution.offset == 4)
        #expect(attention.offset == 4)
        #expect(trimPromptCache(caches, numTokens: 1) == 0)
        #expect(convolution.offset == 4)
        #expect(attention.offset == 4)
    }
}

@Test(arguments: [7, 8, 12], [false, true])
func testNativeHybridRewindChecksTheWrittenWindow(length: Int, convolutionFirst: Bool) {
    let convolution = RewindableConvolutionCache(stateLength: 2, rollbackCapacity: 8)
    let input = MLXArray((0 ..< length).map(Float.init)).reshaped(1, length, 1)
    convolution.record(
        input: input, initialState: MLXArray.zeros([1, 2, 1]),
        currentState: input[0..., (-2)..., 0...])
    let attention = RotatingKVCache(maxSize: 8, keep: 0)
    let kv = input.reshaped(1, 1, length, 1)
    _ = attention.update(keys: kv, values: kv)
    let caches: [KVCache] =
        convolutionFirst ? [convolution, attention] : [attention, convolution]
    #expect(!attention.isTrimmable(after: 3))

    let expectedTrim = length == 7 ? 3 : 0
    #expect(rewindSpeculativePromptCache(caches, numTokens: 3) == expectedTrim)
    #expect(convolution.offset == length - expectedTrim)
    #expect(attention.offset == length - expectedTrim)
    if expectedTrim > 0 {
        #expect(convolution[0]?.asArray(Float.self) == [2, 3])
        #expect(attention.state[0].asArray(Float.self) == [0, 1, 2, 3])
    }
}

@Test func testGatedDeltaCacheStatusIncludesReplayBuffers() throws {
    let cache = RewindableGatedDeltaCache(rollbackCapacity: 1)
    let convolution = MLXArray.zeros([1, 2, 3])
    let recurrent = MLXArray.zeros([1, 1, 1, 1])
    cache[0] = convolution
    cache[1] = recurrent

    let input = MLXArray.ones([1, 1, 1])
    let newConvolution = MLXArray.ones(like: convolution)
    let newRecurrent = MLXArray.ones(like: recurrent)
    cache.update(
        convolutionState: newConvolution, recurrentState: newRecurrent,
        convolutionInputs: [input, input, input],
        q: input, k: input, v: input, g: input, beta: input)

    let status = try #require(kvCacheLayerStatuses(cache: [cache], configuration: nil).first)
    let stateBytes = convolution.nbytes + recurrent.nbytes
    #expect(status.memoryBytes == 2 * stateBytes + 8 * input.nbytes)

    #expect(cache.trim(1) == 1)
    let trimmed = try #require(kvCacheLayerStatuses(cache: [cache], configuration: nil).first)
    #expect(trimmed.memoryBytes == stateBytes)
}

// MARK: - Helper

private func tempURL() -> URL {
    FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString)
        .appendingPathExtension("safetensors")
}

private func deterministicTensor(shape: [Int], salt: Int) -> MLXArray {
    let count = shape.reduce(1, *)
    let values = (0 ..< count).map { index in
        Float((index * 37 + salt * 17) % 101 - 50) / 23
    }
    return MLXArray(values).reshaped(shape).asType(.float16)
}

private struct SerializedCacheFixture {
    let className: String
    let arrayCount: Int
    let metadata: [String]
    var arrayShape = [1, 1, 1, 1]
}

private func writePromptCacheFixture(_ fixture: SerializedCacheFixture) throws -> URL {
    let url = tempURL()
    let arrays: [String: MLXArray] = Dictionary(
        uniqueKeysWithValues: (0 ..< fixture.arrayCount).map { index in
            (
                "0.\(index)",
                MLXArray.zeros(fixture.arrayShape, dtype: .float32, stream: .cpu)
            )
        })
    var metadata: [String: String] = Dictionary(
        uniqueKeysWithValues: fixture.metadata.enumerated().map {
            ("0.0.\($0.offset)", $0.element)
        })
    metadata["2.0"] = fixture.className
    try save(arrays: arrays, metadata: metadata, url: url, stream: .cpu)
    return url
}

private func expectPromptCacheLoadToFail(_ fixtures: [SerializedCacheFixture]) throws {
    for fixture in fixtures {
        let url = try writePromptCacheFixture(fixture)
        defer { try? FileManager.default.removeItem(at: url) }

        #expect(throws: KVCacheError.self) {
            _ = try loadPromptCache(url: url)
        }
    }
}

/// Assert two arrays of MLXArray are element-wise close
private func assertArraysClose(_ lhs: [MLXArray], _ rhs: [MLXArray], label: String = "") {
    #expect(lhs.count == rhs.count, "state count mismatch \(label)")
    for (i, (a, b)) in zip(lhs, rhs).enumerated() {
        #expect(a.shape == b.shape, "shape mismatch at index \(i) \(label)")
        let close = allClose(a, b).item(Bool.self)
        #expect(close, "values not close at index \(i) \(label)")
    }
}

private func relativeRMSError(_ actual: MLXArray, _ expected: MLXArray) -> Float {
    let actual = actual.asType(.float32)
    let expected = expected.asType(.float32)
    let diff = actual - expected
    let mse = mean(diff * diff).item(Float.self)
    let ref = max(mean(expected * expected).item(Float.self), 1e-6)
    return sqrt(mse / ref)
}

private final class LifecycleRecordingCache: BaseKVCache {
    private(set) var preparedLengths: [Int]?
    private(set) var finalizeCallCount = 0

    override func prepare(lengths: [Int]?) {
        preparedLengths = lengths
    }

    override func finalize() {
        finalizeCallCount += 1
    }

    override func copy() -> any KVCache {
        let new = LifecycleRecordingCache()
        new.preparedLengths = preparedLengths
        new.finalizeCallCount = finalizeCallCount
        return new
    }
}

/// A direct protocol conformer that deliberately relies on the
/// `KVCache.isTrimmable(after:)` extension default.
private final class ProtocolDefaultTrimmabilityCache: KVCache {
    var offset = 0
    var maxSize: Int? { nil }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    var state: [MLXArray] {
        get { [] }
        set {}
    }

    var metaState: [String] {
        get { [] }
        set {}
    }

    var isTrimmable: Bool { true }

    @discardableResult
    func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        offset -= trimmed
        return trimmed
    }

    func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    func copy() -> any KVCache {
        let copy = ProtocolDefaultTrimmabilityCache()
        copy.offset = offset
        return copy
    }

    func innerState() -> [MLXArray] { [] }
}

@Suite(.serialized) struct KVCacheTests {
    // MARK: - Predictive trimmability

    @Test func testRotatingKVCachePredictsStrictTrimBoundary() {
        let cache = RotatingKVCache(maxSize: 8)
        cache.offset = 3

        #expect(cache.isTrimmable(after: 4))
        #expect(!cache.isTrimmable(after: 5))
    }

    @Test func testRotatingKVCacheIsNotTrimmableAtOrPastWindow() {
        // `isTrimmable` is the *exact rewind* predicate. Past the window a trim is
        // merely consistent (the window loses its oldest rows), so this must stay
        // false to keep the staged-round and prompt-cache-reuse machinery exact.
        let cache = RotatingKVCache(maxSize: 8)

        cache.offset = 8
        #expect(!cache.isTrimmable)
        #expect(!cache.isTrimmable(after: 0))

        cache.offset = 9
        #expect(!cache.isTrimmable)
        #expect(!cache.isTrimmable(after: 0))
    }

    @Test func testRotatingPredictiveTrimOverrideDispatchesThroughKVCache() {
        let rotating = RotatingKVCache(maxSize: 8)
        rotating.offset = 3
        let cache: any KVCache = rotating

        #expect(cache.isTrimmable(after: 4))
        #expect(!cache.isTrimmable(after: 5))
    }

    @Test func testUnboundedCacheRemainsTrimmableAfterPositiveLookAhead() {
        let cache: any KVCache = KVCacheSimple()

        #expect(cache.isTrimmable(after: 1_000))
    }

    @Test func testCacheListDelegatesPredictiveTrimmabilityToChildren() {
        let rotating = RotatingKVCache(maxSize: 8)
        rotating.offset = 3
        let cache: any KVCache = CacheList(KVCacheSimple(), rotating)

        #expect(cache.isTrimmable(after: 4))
        #expect(!cache.isTrimmable(after: 5))
    }

    @Test func testDirectKVCacheConformerUsesPredictiveTrimDefault() {
        let cache: any KVCache = ProtocolDefaultTrimmabilityCache()

        #expect(cache.isTrimmable(after: 1_000))
    }

    // MARK: - Original parameterized test (updated with value assertions)

    @Test(
        .serialized,
        arguments: cacheCreators)
    func testCacheSerialization(creator: (() -> any KVCache)) async throws {
        let cache = (0 ..< 10).map { _ in creator() }
        let keys = MLXArray.ones([1, 8, 32, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 32, 64], dtype: .bfloat16)
        for item in cache {
            switch item {
            case let arrays as ArraysCache:
                arrays[0] = keys
                arrays[1] = values
            case let quantized as QuantizedKVCache:
                _ = quantized.updateQuantized(keys: keys, values: values)
            default:
                _ = item.update(keys: keys, values: values)
            }
        }

        let url = tempURL()

        try savePromptCache(url: url, cache: cache, metadata: [:])
        let (loadedCache, _) = try loadPromptCache(url: url)

        #expect(cache.count == loadedCache.count)
        for (lhs, rhs) in zip(cache, loadedCache) {
            #expect(type(of: lhs) == type(of: rhs))
            #expect(lhs.metaState == rhs.metaState)
            assertArraysClose(lhs.state, rhs.state)
        }
    }

    @Test func testPromptCacheStateDropsRequestOptions() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let anchorKey = LMOutput.Key<MLXArray>("test.anchor")
        let effortOnly = LMOutput.State?.none.applying(.off, logitsAccuracy: .allowApproximate)
        var withAnchor = try #require(effortOnly)
        withAnchor[anchorKey] = MLXArray([Int32(4)])
        let effortURL = tempURL()
        let anchorURL = tempURL()
        defer {
            try? FileManager.default.removeItem(at: effortURL)
            try? FileManager.default.removeItem(at: anchorURL)
        }

        try savePromptCache(url: effortURL, cache: [cache], state: effortOnly)
        try savePromptCache(url: anchorURL, cache: [cache], state: withAnchor)
        let effortSnapshot = try loadPromptCacheSnapshot(url: effortURL)
        let anchorSnapshot = try loadPromptCacheSnapshot(url: anchorURL)

        #expect(effortOnly?[reasoningEffortKey] == .off)
        #expect(effortSnapshot.state == nil)
        #expect(anchorSnapshot.state?[anchorKey] != nil)
        #expect(anchorSnapshot.state?[reasoningEffortKey] == nil)
        #expect(anchorSnapshot.state?[logitsAccuracyKey] == nil)
        #expect(effortOnly.applying(nil) == nil)
    }

    @Test func testPromptCacheStateRoundTrip() throws {
        let cache = KVCacheSimple()
        let keys = MLXArray.ones([1, 2, 4, 8], dtype: .bfloat16)
        let values = MLXArray.zeros([1, 2, 4, 8], dtype: .bfloat16)
        _ = cache.update(keys: keys, values: values)

        let ropeDeltasKey = LMOutput.Key<MLXArray>("test.ropeDeltas")
        let positionsKey = LMOutput.Key<MLXArray>("test.positionIds")
        let ropeDeltas = MLXArray([Int32(3), 5, 7]).reshaped([1, 3])
        let positions = MLXArray([Int32(11), 13, 17, 19]).reshaped([2, 2])
        var state = LMOutput.State()
        state[ropeDeltasKey] = ropeDeltas
        state[positionsKey] = positions

        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(
            url: url, cache: [cache], metadata: ["source": "test"], state: state)

        let snapshot = try loadPromptCacheSnapshot(url: url)
        let restoredRopeDeltas = try #require(snapshot.state?[ropeDeltasKey])
        let restoredPositions = try #require(snapshot.state?[positionsKey])

        #expect(snapshot.metadata == ["source": "test"])
        #expect(restoredRopeDeltas.dtype == ropeDeltas.dtype)
        #expect(restoredRopeDeltas.shape == ropeDeltas.shape)
        #expect(allClose(restoredRopeDeltas, ropeDeltas, rtol: 0, atol: 0).item(Bool.self))
        #expect(restoredPositions.dtype == positions.dtype)
        #expect(restoredPositions.shape == positions.shape)
        #expect(allClose(restoredPositions, positions, rtol: 0, atol: 0).item(Bool.self))

        let (storedArrays, storedMetadata) = try loadArraysAndMetadata(url: url)
        #expect(storedArrays["__mlx_lm_state_tensor_0"] != nil)
        #expect(storedArrays["__mlx_lm_state_tensor_1"] != nil)
        #expect(
            storedArrays.keys.allSatisfy {
                Int($0.split(separator: ".")[0]) != nil
                    || $0.hasPrefix("__mlx_lm_state_tensor_")
            })
        #expect(storedMetadata["1.__mlx_lm_state_0_key"] == "test.positionIds")
        #expect(storedMetadata["1.__mlx_lm_state_1_key"] == "test.ropeDeltas")
        #expect(storedMetadata["2.0"] == "__mlx_lm_state_v1__:KVCache")
        #expect(throws: KVCacheError.self) {
            try loadPromptCache(url: url)
        }
    }

    @Test func testLegacyPromptCacheLoadsWithNilState() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache])
        let snapshot = try loadPromptCacheSnapshot(url: url)
        let (legacyCache, legacyMetadata) = try loadPromptCache(url: url)
        let (arrays, metadata) = try loadArraysAndMetadata(url: url)

        #expect(snapshot.cache.count == 1)
        #expect(snapshot.state == nil)
        #expect(snapshot.tokens == nil)
        #expect(legacyCache.count == 1)
        #expect(legacyMetadata.isEmpty)
        #expect(arrays.keys.allSatisfy { Int($0.split(separator: ".")[0]) != nil })
        #expect(!metadata.keys.contains { $0.contains("__mlx_lm_state_") })
        #expect(metadata["2.0"] == "KVCache")
    }

    @Test func testLoadedPromptCacheNoLongerReadsItsFile() throws {
        let cache = KVCacheSimple()
        let keys = MLXArray(0 ..< 32).reshaped([1, 2, 4, 4]).asType(.float32)
        let values = -keys
        _ = cache.update(keys: keys, values: values)
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: [cache])

        // Saving truncates the file before it evaluates what it writes.
        let snapshot = try loadPromptCacheSnapshot(url: url)
        try savePromptCache(url: url, cache: snapshot.cache)

        let restored = try loadPromptCacheSnapshot(url: url)
        assertArraysClose(restored.cache[0].state, [keys, values])
    }

    @Test func testEmptyPromptCacheStateUsesTheLegacyFormat() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let legacyURL = tempURL()
        let emptyStateURL = tempURL()
        defer {
            try? FileManager.default.removeItem(at: legacyURL)
            try? FileManager.default.removeItem(at: emptyStateURL)
        }

        try savePromptCache(url: legacyURL, cache: [cache])
        try savePromptCache(url: emptyStateURL, cache: [cache], state: LMOutput.State())
        let snapshot = try loadPromptCacheSnapshot(url: emptyStateURL)
        let (legacyCache, _) = try loadPromptCache(url: emptyStateURL)
        let (legacyArrays, legacyMetadata) = try loadArraysAndMetadata(url: legacyURL)
        let (emptyStateArrays, emptyStateMetadata) = try loadArraysAndMetadata(url: emptyStateURL)

        #expect(snapshot.state == nil)
        #expect(legacyCache.count == 1)
        #expect(Set(emptyStateArrays.keys) == Set(legacyArrays.keys))
        #expect(emptyStateMetadata == legacyMetadata)
    }

    @Test func testPromptCacheTokensRoundTrip() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 4, 4]),
            values: MLXArray.zeros([1, 1, 4, 4]))
        let tokens = [5, 0, 7, 151_643, Int(Int32.max)]
        let url = tempURL()
        let emptyURL = tempURL()
        defer {
            try? FileManager.default.removeItem(at: url)
            try? FileManager.default.removeItem(at: emptyURL)
        }

        try savePromptCache(
            url: url,
            snapshot: PromptCacheSnapshot(
                cache: [cache], metadata: ["source": "test"], tokens: tokens))
        try savePromptCache(url: emptyURL, cache: [cache], tokens: [])
        let snapshot = try loadPromptCacheSnapshot(url: url)
        let (_, legacyMetadata) = try loadPromptCache(url: url)
        let (arrays, _) = try loadArraysAndMetadata(url: url)

        #expect(snapshot.tokens == tokens)
        #expect(snapshot.metadata == ["source": "test"])
        #expect(legacyMetadata == ["source": "test"])
        #expect(try loadPromptCacheSnapshot(url: emptyURL).tokens == [])
        // Tokens travel as metadata, so the tensors stay those of a cache without them.
        #expect(arrays.keys.allSatisfy { Int($0.split(separator: ".")[0]) != nil })
    }

    @Test func testPromptCacheTokensRejectReservedUserMetadataAndWideTokens() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        #expect(throws: KVCacheError.self) {
            try savePromptCache(
                url: url, cache: [cache], metadata: ["__mlx_lm_prompt_tokens": "AQAAAA=="])
        }
        #expect(throws: KVCacheError.self) {
            try savePromptCache(url: url, cache: [cache], tokens: [Int(Int32.max) + 1])
        }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func testPromptCacheRejectsMalformedTokens() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], tokens: [1])
        let (arrays, storedMetadata) = try loadArraysAndMetadata(url: url)
        eval(arrays)
        for malformed in ["not base64!", "AQAA"] {
            var malformedMetadata = storedMetadata
            malformedMetadata["1.__mlx_lm_prompt_tokens"] = malformed
            try save(arrays: arrays, metadata: malformedMetadata, url: url)

            #expect(throws: KVCacheError.self) {
                try loadPromptCacheSnapshot(url: url)
            }
        }
    }

    @Test func testPromptCacheStateRejectsReservedUserMetadata() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        #expect(throws: KVCacheError.self) {
            try savePromptCache(
                url: url, cache: [cache],
                metadata: ["__mlx_lm_state_version": "caller-owned"])
        }
    }

    @Test func testPromptCacheStateRejectsUnsupportedValues() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let unsupportedKey = LMOutput.Key<Bool>("test.unsupported")
        var state = LMOutput.State()
        state[unsupportedKey] = true
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        #expect(throws: LMOutput.State.SerializationError.self) {
            try savePromptCache(url: url, cache: [cache], state: state)
        }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func testPromptCacheStateRejectsMalformedEntries() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let key = LMOutput.Key<MLXArray>("test.state")
        var state = LMOutput.State()
        state[key] = MLXArray([Int32(1)])
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], state: state)
        let (arrays, savedMetadata) = try loadArraysAndMetadata(url: url)

        // eval before overwriting file -- otherwise the lazy read picks
        // up the corruption
        eval(arrays)

        var malformedMetadata = savedMetadata
        malformedMetadata["1.__mlx_lm_state_count"] = "2"
        try save(arrays: arrays, metadata: malformedMetadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testPromptCacheStateRejectsUnknownVersions() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let key = LMOutput.Key<MLXArray>("test.state")
        var state = LMOutput.State()
        state[key] = MLXArray([Int32(1)])
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], state: state)
        let (arrays, savedMetadata) = try loadArraysAndMetadata(url: url)
        eval(arrays)
        var malformedMetadata = savedMetadata
        malformedMetadata["1.__mlx_lm_state_version"] = "999"
        try save(arrays: arrays, metadata: malformedMetadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testPromptCacheStateRejectsDuplicateKeys() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let firstKey = LMOutput.Key<MLXArray>("test.first")
        let secondKey = LMOutput.Key<MLXArray>("test.second")
        var state = LMOutput.State()
        state[firstKey] = MLXArray([Int32(1)])
        state[secondKey] = MLXArray([Int32(2)])
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], state: state)
        let (arrays, savedMetadata) = try loadArraysAndMetadata(url: url)
        eval(arrays)
        var malformedMetadata = savedMetadata
        malformedMetadata["1.__mlx_lm_state_1_key"] = "test.first"
        try save(arrays: arrays, metadata: malformedMetadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testPromptCacheStateRejectsUnexpectedTensors() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let key = LMOutput.Key<MLXArray>("test.state")
        var state = LMOutput.State()
        state[key] = MLXArray([Int32(1)])
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], state: state)
        let (storedArrays, metadata) = try loadArraysAndMetadata(url: url)
        eval(storedArrays)

        var malformedArrays = storedArrays
        malformedArrays["__mlx_lm_state_tensor_99"] = MLXArray([Int32(99)])
        try save(arrays: malformedArrays, metadata: metadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testPromptCacheStateRequiresCompatibilityMarker() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let key = LMOutput.Key<MLXArray>("test.state")
        var state = LMOutput.State()
        state[key] = MLXArray([Int32(1)])
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache], state: state)
        let (arrays, storedMetadata) = try loadArraysAndMetadata(url: url)
        eval(arrays)
        var malformedMetadata = storedMetadata
        malformedMetadata["2.0"] = "KVCache"
        try save(arrays: arrays, metadata: malformedMetadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testPromptCacheCompatibilityMarkerRequiresState() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 1, 4]),
            values: MLXArray.zeros([1, 1, 1, 4]))
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: [cache])
        let (arrays, storedMetadata) = try loadArraysAndMetadata(url: url)
        eval(arrays)

        var malformedMetadata = storedMetadata
        malformedMetadata["2.0"] = "__mlx_lm_state_v1__:KVCache"
        try save(arrays: arrays, metadata: malformedMetadata, url: url)

        #expect(throws: KVCacheError.self) {
            try loadPromptCacheSnapshot(url: url)
        }
    }

    @Test func testQuantizedKVCacheRestoresNonDefaultQuantizationMetadata() throws {
        let cache = QuantizedKVCache(groupSize: 64, bits: 4)
        let keys = MLXArray.ones([1, 1, 4, 32], dtype: .bfloat16)
        let values = MLXArray.ones([1, 1, 4, 32], dtype: .bfloat16)
        _ = cache.updateQuantized(keys: keys, values: values)

        #expect(cache.groupSize == 32)
        #expect(cache.bits == 4)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        let restored = try #require(loaded[0] as? QuantizedKVCache)
        #expect(restored.groupSize == 32)
        #expect(restored.bits == 4)
        #expect(restored.metaState == cache.metaState)

        let moreKeys = MLXArray.zeros([1, 1, 1, 32], dtype: .bfloat16)
        let moreValues = MLXArray.zeros([1, 1, 1, 32], dtype: .bfloat16)
        _ = restored.updateQuantized(keys: moreKeys, values: moreValues)

        #expect(restored.groupSize == 32)
        #expect(restored.bits == 4)
    }

    @Test func testQuantizedKVCacheMetaStateRestoresQuantizationMetadataWithoutState() {
        let cache = QuantizedKVCache()

        cache.metaState = ["256", "11", "32", "4"]

        #expect(cache.offset == 11)
        #expect(cache.groupSize == 32)
        #expect(cache.bits == 4)
        #expect(cache.metaState == ["256", "11", "32", "4"])
    }

    @Test func testQuantizedKVCacheCopyPreservesRestoredQuantizationMetadata() throws {
        let cache = QuantizedKVCache()
        cache.metaState = ["256", "5", "32", "4"]

        let copied = try #require(cache.copy() as? QuantizedKVCache)

        #expect(copied.offset == 5)
        #expect(copied.groupSize == 32)
        #expect(copied.bits == 4)
        #expect(copied.metaState == cache.metaState)
    }

    @Test func testEmptyKVCacheSimpleToQuantizedPreservesRequestedQuantizationMetadata() throws {
        let cache = KVCacheSimple()
        cache.offset = 7

        let quantized = try cache.toQuantized(groupSize: 128, bits: 4)

        #expect(quantized.offset == 7)
        #expect(quantized.groupSize == 128)
        #expect(quantized.bits == 4)
        #expect(quantized.metaState == ["256", "7", "128", "4"])
    }

    @Test func testDirectKVCacheQuantizationFailuresAreRecoverable() throws {
        let incompatible = KVCacheSimple()
        incompatible.state = [
            MLXArray.zeros([1, 2, 4, 5], dtype: .float32, stream: .cpu),
            MLXArray.zeros([1, 2, 4, 5], dtype: .float32, stream: .cpu),
        ]

        #expect(throws: KVCacheError.self) {
            _ = try incompatible.toQuantized(groupSize: 64, bits: 4)
        }
        #expect(throws: KVCacheError.self) {
            _ = try RotatingKVCache(maxSize: 32).toQuantized()
        }
    }

    @Test func testPromptCacheRestorationRejectsIncompleteState() throws {
        try expectPromptCacheLoadToFail([
            .init(className: "KVCacheSimple", arrayCount: 1, metadata: [""]),
            .init(
                className: "RotatingKVCache", arrayCount: 1,
                metadata: ["0", "32", "256", "0", "0", "modelNative"]),
            .init(
                className: "QuantizedKVCache", arrayCount: 3,
                metadata: ["256", "0", "64", "4"]),
            .init(
                className: "VarianceNormalizedKVCache", arrayCount: 7,
                metadata: ["32", "32", "4", "4", "2", "1", "0"]),
            .init(className: "ChunkedKVCache", arrayCount: 1, metadata: ["None", "0"]),
        ])
    }

    @Test func testPromptCacheRestorationRejectsInvalidMetadata() throws {
        try expectPromptCacheLoadToFail([
            .init(className: "KVCacheSimple", arrayCount: 0, metadata: ["unexpected"]),
            .init(
                className: "RotatingKVCache", arrayCount: 0,
                metadata: ["0", "32", "invalid", "0", "0", "modelNative"]),
            .init(
                className: "RotatingKVCache", arrayCount: 0,
                metadata: ["0", "32", "256", "0", "0", "invalid-origin"]),
            .init(
                className: "QuantizedKVCache", arrayCount: 0,
                metadata: ["256", "invalid", "64", "4"]),
            .init(
                className: "VarianceNormalizedKVCache", arrayCount: 0,
                metadata: ["24", "0", "4", "4", "2", "0", "0"]),
            .init(
                className: "VarianceNormalizedKVCache", arrayCount: 8,
                metadata: ["32", "31", "4", "4", "2", "1", "0"]),
            .init(className: "ChunkedKVCache", arrayCount: 0, metadata: ["invalid", "0"]),
        ])
    }

    @Test func testPromptCacheRestorationRejectsInvalidStateRank() throws {
        try expectPromptCacheLoadToFail([
            .init(
                className: "KVCacheSimple", arrayCount: 2, metadata: [""],
                arrayShape: [1, 1]),
            .init(
                className: "VarianceNormalizedKVCache", arrayCount: 8,
                metadata: ["32", "32", "4", "4", "2", "1", "0"],
                arrayShape: [1, 1]),
        ])
    }

    @Test func testPromptCacheRestorationAcceptsLegacyRotatingMetadata() throws {
        let fixture = SerializedCacheFixture(
            className: "RotatingKVCache",
            arrayCount: 2,
            metadata: ["0", "32", "256", "1", "1"])
        let url = try writePromptCacheFixture(fixture)
        defer { try? FileManager.default.removeItem(at: url) }

        let (restored, _) = try loadPromptCache(url: url)
        let rotating = try #require(restored.first as? RotatingKVCache)

        #expect(rotating.capacityOrigin == .modelNative)
        // Legacy metadata has no wrapped flag; the restored cache derives it (an
        // unwrapped layout here) and re-serializes with the flag appended.
        #expect(rotating.metaState == ["0", "32", "256", "1", "1", "modelNative", "false"])
    }

    @Test func testPromptCacheRoundTripPreservesEmptyCaches() throws {
        let populated = KVCacheSimple()
        populated.state = [
            MLXArray.ones([1, 1, 1, 32], stream: .cpu),
            MLXArray.ones([1, 1, 1, 32], stream: .cpu),
        ]
        let caches: [KVCache] = [
            KVCacheSimple(),
            populated,
            RotatingKVCache(maxSize: 32),
            QuantizedKVCache(),
            ChunkedKVCache(chunkSize: 16),
        ]
        let url = tempURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try savePromptCache(url: url, cache: caches)
        let (restored, _) = try loadPromptCache(url: url)

        #expect(restored.count == caches.count)
        #expect(restored[0] is KVCacheSimple)
        #expect(restored[0].state.isEmpty)
        #expect(restored[1].state.count == 2)
        #expect(restored[2] is RotatingKVCache)
        #expect(restored[2].state.isEmpty)
        #expect(restored[3] is QuantizedKVCache)
        #expect(restored[3].state.isEmpty)
        #expect(restored[4] is ChunkedKVCache)
        #expect(restored[4].state.isEmpty)
    }

    @Test func testRotatingKVCacheStatePreservesRingStorageAfterWrap() {
        let cache = RotatingKVCache(maxSize: 3)

        for value in 0 ..< 5 {
            let keys = MLXArray([Float(value)]).reshaped([1, 1, 1, 1])
            let values = MLXArray([Float(value + 10)]).reshaped([1, 1, 1, 1])
            _ = cache.update(keys: keys, values: values)
        }

        let state = cache.state
        #expect(state.count == 2)
        #expect(state[0].flattened().asArray(Float.self) == [3, 4, 2])
        #expect(state[1].flattened().asArray(Float.self) == [13, 14, 12])
    }

    @Test func testRotatingKVCacheTemporalStatePreservesLogicalOrderAfterWrap() {
        let cache = RotatingKVCache(maxSize: 3)

        for value in 0 ..< 5 {
            let keys = MLXArray([Float(value)]).reshaped([1, 1, 1, 1])
            let values = MLXArray([Float(value + 10)]).reshaped([1, 1, 1, 1])
            _ = cache.update(keys: keys, values: values)
        }

        let state = cache.temporalState
        #expect(state.count == 2)
        #expect(state[0].flattened().asArray(Float.self) == [2, 3, 4])
        #expect(state[1].flattened().asArray(Float.self) == [12, 13, 14])
    }

    // MARK: - ArraysCache sparse slot round-trip

    @Test func testArraysCacheSparseSlots() throws {
        let cache = ArraysCache(size: 3)
        let a = MLXArray.ones([2, 4], dtype: .float32) * 3.0
        let b = MLXArray.ones([2, 4], dtype: .float32) * 7.0
        cache[0] = a
        // slot 1 stays nil
        cache[2] = b

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        #expect(loaded.count == 1)
        let restored = try #require(loaded[0] as? ArraysCache)
        #expect(restored.slotCount == 3)
        #expect(restored[0] != nil)
        #expect(restored[1] == nil)
        #expect(restored[2] != nil)
        #expect(allClose(restored[0]!, a).item(Bool.self))
        #expect(allClose(restored[2]!, b).item(Bool.self))
    }

    // MARK: - ArraysCache leftPadding round-trip

    @Test func testArraysCacheLeftPadding() throws {
        let cache = ArraysCache(size: 2, leftPadding: [0, 5])
        let a = MLXArray.ones([2, 4], dtype: .float32)
        let b = MLXArray.ones([2, 4], dtype: .float32) * 2.0
        cache[0] = a
        cache[1] = b

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        let restored = try #require(loaded[0] as? ArraysCache)
        #expect(restored.leftPaddingValues == [0, 5])
        assertArraysClose(restored.state, cache.state)
    }

    @Test func testArraysCacheMaskUsesLeftPaddingAfterStateUpdate() throws {
        let cache = ArraysCache(size: 2, leftPadding: [1, 3])
        cache[0] = MLXArray.ones([2, 4], dtype: .float32)

        let mask = try #require(cache.makeMask(N: 4))
        #expect(
            mask.asArray(Bool.self) == [
                false, true, true, true,
                false, false, false, true,
            ])
    }

    @Test func testArraysCacheAdvanceUpdatesSequenceMetadataOnly() throws {
        let cache = ArraysCache(size: 2, leftPadding: [3, 5])
        cache.offset = 7
        cache.prepare(lengths: [4, 6])

        cache.advance(2)

        #expect(cache.offset == 7)
        #expect(cache.leftPaddingValues == [1, 3])
        #expect(cache.lengthsValues == [2, 4])
    }

    @Test func testArraysCacheMaskUsesLengthsWhenLeftPaddingIsAbsent() throws {
        let cache = ArraysCache(size: 2)
        cache.prepare(lengths: [1, 3])

        let mask = try #require(cache.makeMask(N: 4))
        #expect(
            mask.asArray(Bool.self) == [
                true, false, false, false,
                true, true, true, false,
            ])
    }

    @Test func testTextSequenceLengthsComeFromAttentionMask() throws {
        let tokens = MLXArray(0 ..< 8).reshaped(2, 4)
        let mask = MLXArray([1, 1, 0, 0, 1, 1, 1, 0]).reshaped(2, 4)
        let text = LMInput.Text(tokens: tokens, mask: mask)

        #expect(text.sequenceLengths == [2, 3])
    }

    @Test func testTextSequenceLengthsInferUniformBatches() throws {
        let text = LMInput.Text(tokens: MLXArray(0 ..< 8).reshaped(2, 4))

        #expect(text.sequenceLengths == [4, 4])
    }

    @Test func testCacheListForwardsPrepareAndFinalize() throws {
        let arrays = ArraysCache(size: 2)
        let cache = CacheList(arrays, KVCacheSimple())

        cache.prepare(lengths: [2, 4])
        #expect(arrays.lengthsValues == [2, 4])

        cache.finalize()
        #expect(arrays.lengthsValues == nil)
    }

    @Test func testCacheListForwardsLifecycleThroughKVCacheProtocol() throws {
        let lifecycle = LifecycleRecordingCache()
        let cache = CacheList(KVCacheSimple(), lifecycle)

        cache.prepare(lengths: [2, 4])
        #expect(lifecycle.preparedLengths == [2, 4])

        cache.finalize()
        #expect(lifecycle.finalizeCallCount == 1)
    }

    @Test func testWithPreparedCacheScopesSequenceMetadata() throws {
        let cache = ArraysCache(size: 2)

        withPreparedCache([cache], lengths: [2, 4]) {
            #expect(cache.lengthsValues == [2, 4])
        }

        #expect(cache.lengthsValues == nil)
    }

    @Test func testArraysCacheLengthsRoundTrip() throws {
        let cache = ArraysCache(size: 2)
        cache.prepare(lengths: [4, 2])
        cache[0] = MLXArray.ones([2, 4], dtype: .float32)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        let restored = try #require(loaded[0] as? ArraysCache)
        #expect(restored.currentLengths?.asArray(Int.self) == [4, 2])
        #expect(restored.lengthsValues == [4, 2])
        assertArraysClose(restored.state, cache.state)
    }

    @Test func testArraysCacheAdvanceUpdatesLengthsAndLeftPaddingMasks() throws {
        let cache = ArraysCache(size: 2, leftPadding: [1, 3])
        cache.prepare(lengths: [4, 2])
        cache.advance(2)

        #expect(cache.leftPaddingValues == [-1, 1])
        #expect(cache.currentLengths?.asArray(Int.self) == [2, 0])

        let mask = try #require(cache.makeMask(N: 3))
        #expect(mask.asArray(Bool.self) == [true, true, true, false, true, true])

        let lengthOnly = ArraysCache(size: 1)
        lengthOnly.prepare(lengths: [2, 0])
        let lengthMask = try #require(lengthOnly.makeMask(N: 3))
        #expect(lengthMask.asArray(Bool.self) == [true, true, false, false, false, false])

        cache.finalize()
        #expect(cache.leftPaddingValues == nil)
        #expect(cache.currentLengths == nil)
    }

    @Test func testArraysCacheFilterAndExtendPreserveBatchMetadata() throws {
        let first = ArraysCache(size: 1, leftPadding: [0, 2])
        first.prepare(lengths: [5, 3])
        first[0] = MLXArray.ones([2, 2], dtype: .float32)

        first.filter(batchIndices: MLXArray([1]))
        #expect(first.leftPaddingValues == [2])
        #expect(first.currentLengths?.asArray(Int.self) == [3])
        #expect(first[0]?.shape == [1, 2])

        let second = ArraysCache(size: 1, leftPadding: [1, 4])
        second.prepare(lengths: [6, 2])
        second[0] = MLXArray.ones([2, 2], dtype: .float32) * 2

        first.extend(other: second)
        #expect(first.leftPaddingValues == [2, 1, 4])
        #expect(first.currentLengths?.asArray(Int.self) == [3, 6, 2])
        #expect(first[0]?.shape == [3, 2])
    }

    @Test func testAttentionMaskUsesSharedCausalCachePath() throws {
        let cache = KVCacheSimple()
        let prefillInput = MLXArray.ones([1, 3, 8], dtype: .float32)

        let prefillMask = createAttentionMask(h: prefillInput, cache: cache)
        if case .causal = prefillMask {
            // Expected for multi-token prefill: Falcon H1 uses the shared symbolic causal mask path.
        } else {
            Issue.record("Expected symbolic causal attention mask for prefill")
        }

        let tokenInput = MLXArray.ones([1, 1, 8], dtype: .float32)
        let tokenMask = createAttentionMask(h: tokenInput, cache: cache)
        if case .none = tokenMask {
            // Expected for one-token decode: no materialized mask is needed.
        } else {
            Issue.record("Expected no attention mask for one-token decode")
        }

        cache.offset = 2
        let forcedMask = createAttentionMask(h: prefillInput, cache: cache, returnArray: true)
        guard case .array(let mask) = forcedMask else {
            Issue.record("Expected forced attention mask array")
            return
        }
        #expect(mask.shape == [3, 5])
        #expect(
            mask.asArray(Bool.self) == [
                true, true, true, false, false,
                true, true, true, true, false,
                true, true, true, true, true,
            ])
    }

    @Test func testArrayMaskSpansTheRetainedCacheWindow() throws {
        let cache = RotatingKVCache(maxSize: 8)
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 20, 2], dtype: .float32),
            values: MLXArray.ones([1, 1, 20, 2], dtype: .float32))

        let pending = MLXArray.ones([1, 5, 2], dtype: .float32)
        let arrayMask: MLXArray? = createAttentionMask(h: pending, cache: [cache])
        // 7 retained rows plus the 5 pending: the absolute offset (20) must
        // not leak into the width.
        #expect(arrayMask?.shape == [5, 12])

        let (presentedKeys, _) = cache.update(
            keys: MLXArray.ones([1, 1, 5, 2], dtype: .float32),
            values: MLXArray.ones([1, 1, 5, 2], dtype: .float32))
        #expect(arrayMask?.dim(-1) == presentedKeys.dim(2))
    }

    @Test func testArrayMaskKeepsOffsetWidthForUnboundedCaches() throws {
        let cache = KVCacheSimple()
        _ = cache.update(
            keys: MLXArray.ones([1, 1, 3, 2], dtype: .float32),
            values: MLXArray.ones([1, 1, 3, 2], dtype: .float32))

        let arrayMask: MLXArray? = createAttentionMask(
            h: MLXArray.ones([1, 5, 2], dtype: .float32), cache: [cache])
        // A cache that never evicts keeps every token: width stays offset + n.
        #expect(arrayMask?.shape == [5, 8])
    }

    @Test func testSSMMaskUsesSharedMambaMetadataPath() throws {
        let leftPadded = MambaCache(leftPadding: [1, 3])
        let input = MLXArray.ones([2, 4, 8], dtype: .float32)

        let leftPaddingMask = try #require(createSSMMask(h: input, cache: leftPadded))
        #expect(
            leftPaddingMask.asArray(Bool.self) == [
                false, true, true, true,
                false, false, false, true,
            ])

        let lengthMasked = MambaCache()
        lengthMasked.prepare(lengths: [3, 1])
        let lengthsMask = try #require(createSSMMask(h: input, cache: lengthMasked))
        #expect(
            lengthsMask.asArray(Bool.self) == [
                true, true, true, false,
                true, false, false, false,
            ])
    }

    @Test func testCacheListPrepareFinalizePropagatesThroughNestedHybridCaches() throws {
        let mamba = MambaCache(leftPadding: [0, 2])
        let arrays = ArraysCache(size: 1)
        let nested = CacheList(CacheList(mamba), arrays)

        nested.prepare(lengths: [4, 1])

        #expect(mamba.currentLengths?.asArray(Int.self) == [4, 1])
        #expect(arrays.currentLengths?.asArray(Int.self) == [4, 1])

        nested.finalize()

        #expect(mamba.currentLengths == nil)
        #expect(mamba.leftPaddingValues == nil)
        #expect(arrays.currentLengths == nil)
    }

    @Test func testMambaCacheCopyPreservesBatchMaskMetadata() throws {
        let cache = MambaCache(leftPadding: [2, 0])
        cache.prepare(lengths: [5, 3])
        cache[0] = MLXArray.ones([2, 3, 4], dtype: .float32)
        cache[1] = MLXArray.ones([2, 1, 4, 4], dtype: .float32)

        let copied = try #require(cache.copy() as? MambaCache)

        #expect(copied.leftPaddingValues == [2, 0])
        #expect(copied.currentLengths?.asArray(Int.self) == [5, 3])
        #expect(copied[0]?.shape == [2, 3, 4])
        #expect(copied[1]?.shape == [2, 1, 4, 4])
    }

    @Test func testArraysCacheFilterKeepsSequenceMetadata() throws {
        let cache = ArraysCache(size: 2, leftPadding: [1, 3])
        cache.prepare(lengths: [2, 4])
        cache[0] = MLXArray.ones([2, 4], dtype: .float32)

        cache.filter(batchIndices: MLXArray([1]))

        #expect(cache.leftPaddingValues == [3])
        #expect(cache.lengthsValues == [4])
    }

    @Test func testArraysCacheExtendPadsMissingSlotsAndMetadata() throws {
        let first = ArraysCache(size: 2, leftPadding: [1, 3])
        first.prepare(lengths: [2, 4])
        first[0] = MLXArray.ones([2, 4], dtype: .float32)

        let second = ArraysCache(size: 2)
        second[1] = MLXArray.ones([1, 4], dtype: .float32) * 2

        first.extend(other: second)

        #expect(first[0]?.shape == [3, 4])
        #expect(first[1]?.shape == [3, 4])
        #expect(first.leftPaddingValues == [1, 3, 0])
        #expect(first.lengthsValues == [2, 4, 0])
    }

    @Test func testArraysCacheCopyPreservesSparseSlotsAndMetadata() throws {
        let cache = ArraysCache(size: 3, leftPadding: [2])
        cache.prepare(lengths: [5])
        cache[2] = MLXArray.ones([1, 4], dtype: .float32)

        let copied = try #require(cache.copy() as? ArraysCache)

        #expect(copied.slotCount == 3)
        #expect(copied[0] == nil)
        #expect(copied[1] == nil)
        #expect(copied[2] != nil)
        #expect(copied.leftPaddingValues == [2])
        #expect(copied.lengthsValues == [5])
    }

    // MARK: - MambaCache type preservation

    @Test func testMambaCacheRoundTrip() throws {
        let cache = MambaCache()
        let a = MLXArray.ones([2, 4], dtype: .float32) * 5.0
        let b = MLXArray.ones([2, 4], dtype: .float32) * 9.0
        cache[0] = a
        cache[1] = b

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        #expect(loaded.count == 1)
        let restored = try #require(loaded[0] as? MambaCache)
        #expect(restored.slotCount == 2)
        assertArraysClose(restored.state, cache.state)
    }

    // MARK: - CacheList with KV caches

    @Test func testCacheListKVCaches() throws {
        let simple = KVCacheSimple()
        let rotating = RotatingKVCache(maxSize: 32)

        let keys = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        _ = simple.update(keys: keys, values: values)
        _ = rotating.update(keys: keys * 2.0, values: values * 2.0)

        let cacheList = CacheList(simple, rotating)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cacheList], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        #expect(loaded.count == 1)
        let restored = try #require(loaded[0] as? CacheList)
        let child0 = try #require(restored[0] as? KVCacheSimple)
        let child1 = try #require(restored[1] as? RotatingKVCache)

        assertArraysClose(child0.state, simple.state, label: "child0")
        assertArraysClose(child1.state, rotating.state, label: "child1")
        #expect(child1.metaState == rotating.metaState)
    }

    // MARK: - CacheList with hybrid (MambaCache + KVCacheSimple)

    @Test func testCacheListHybrid() throws {
        let mamba = MambaCache()
        mamba[0] = MLXArray.ones([2, 4], dtype: .float32) * 3.0
        mamba[1] = MLXArray.ones([2, 4], dtype: .float32) * 4.0

        let simple = KVCacheSimple()
        let keys = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        _ = simple.update(keys: keys, values: values)

        let cacheList = CacheList(mamba, simple)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cacheList], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        #expect(loaded.count == 1)
        let restored = try #require(loaded[0] as? CacheList)
        let restoredMamba = try #require(restored[0] as? MambaCache)
        let restoredSimple = try #require(restored[1] as? KVCacheSimple)

        assertArraysClose(restoredMamba.state, mamba.state, label: "mamba")
        assertArraysClose(restoredSimple.state, simple.state, label: "simple")
    }

    // MARK: - Simple cache round-trip with value assertions

    @Test func testSimpleCacheRoundTrip() throws {
        let cache = KVCacheSimple()
        let keys = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 16, 64], dtype: .bfloat16)
        _ = cache.update(keys: keys, values: values)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)
        #expect(loaded.count == 1)
        assertArraysClose(loaded[0].state, cache.state)
    }

    // MARK: - ArraysCache fully populated round-trip

    @Test func testArraysCacheFullyPopulated() throws {
        let cache = ArraysCache(size: 2)
        cache[0] = MLXArray.ones([2, 4], dtype: .float32)
        cache[1] = MLXArray.ones([2, 4], dtype: .float32) * 2.0

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        #expect(loaded.count == 1)
        let restored = try #require(loaded[0] as? ArraysCache)
        #expect(restored.slotCount == 2)
        assertArraysClose(restored.state, cache.state)
    }

    /// Verify that copy() produces an independent cache: same type, same state,
    /// but mutating the copy does not affect the original.
    @Test(
        .serialized,
        arguments: cacheCreators)
    func testCacheCopyIsIndependent(creator: (() -> any KVCache)) async throws {
        let original = creator()

        let keys = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)

        // populate the original
        switch original {
        case let arrays as ArraysCache:
            arrays[0] = keys
            arrays[1] = values
        case let quantized as QuantizedKVCache:
            _ = quantized.updateQuantized(keys: keys, values: values)
        default:
            _ = original.update(keys: keys, values: values)
        }

        let originalOffset = original.offset
        let originalState = original.state
        eval(originalState)
        let originalMeta = original.metaState

        // copy
        let copied = original.copy()

        // same type
        #expect(type(of: original) == type(of: copied))

        // same offset and metadata
        #expect(copied.offset == originalOffset)
        #expect(copied.metaState == originalMeta)

        // same state values
        let copiedState = copied.state
        eval(copiedState)
        #expect(copiedState.count == originalState.count)
        for (origArr, copyArr) in zip(originalState, copiedState) {
            #expect(origArr.shape == copyArr.shape)
            #expect(allClose(origArr, copyArr).item(Bool.self))
        }

        // mutate the copy — push more tokens through it
        let moreKeys = MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)
        let moreValues = MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)

        switch copied {
        case let arrays as ArraysCache:
            // overwrite slot 0 with a different array
            arrays[0] = moreKeys
        case let quantized as QuantizedKVCache:
            _ = quantized.updateQuantized(keys: moreKeys, values: moreValues)
        default:
            _ = copied.update(keys: moreKeys, values: moreValues)
        }

        // original must be unchanged
        #expect(original.offset == originalOffset)
        #expect(original.metaState == originalMeta)
        let currentState = original.state
        eval(currentState)
        #expect(currentState.count == originalState.count)
        for (origArr, savedArr) in zip(currentState, originalState) {
            #expect(origArr.shape == savedArr.shape)
            #expect(allClose(origArr, savedArr).item(Bool.self))
        }
    }

    /// copy() on an empty (unpopulated) cache must not crash.
    @Test(
        .serialized,
        arguments: cacheCreators)
    func testCacheCopyOnEmptyCache(creator: (() -> any KVCache)) async throws {
        let empty = creator()
        let copied = empty.copy()

        #expect(type(of: empty) == type(of: copied))
        #expect(copied.offset == 0)
        #expect(copied.state.count == empty.state.count)
    }

    /// CacheList.copy() produces independent sub-caches.
    @Test
    func testCacheListCopyIsIndependent() async throws {
        let sub1 = KVCacheSimple()
        let sub2 = RotatingKVCache(maxSize: 32)
        let composite = CacheList(sub1, sub2)

        let keys = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
        let values = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
        _ = sub1.update(keys: keys, values: values)
        _ = sub2.update(keys: keys, values: values)

        // snapshot original state — eval to materialize before copy
        let originalState = composite.state
        eval(originalState)
        let originalOffset0 = sub1.offset
        let originalOffset1 = sub2.offset

        let copied = composite.copy()

        #expect(copied is CacheList)
        let copiedState = copied.state
        eval(copiedState)
        #expect(copiedState.count == originalState.count)
        for (orig, copy) in zip(originalState, copiedState) {
            #expect(orig.shape == copy.shape)
            #expect(allClose(orig, copy).item(Bool.self))
        }

        // mutate inside the copy
        let copiedList = copied as! CacheList
        _ = copiedList[0].update(
            keys: MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16),
            values: MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)
        )

        // originals unchanged
        #expect(sub1.offset == originalOffset0)
        #expect(sub2.offset == originalOffset1)
        let currentState = composite.state
        eval(currentState)
        #expect(currentState.count == originalState.count)
        for (orig, saved) in zip(currentState, originalState) {
            #expect(orig.shape == saved.shape)
            #expect(allClose(orig, saved).item(Bool.self))
        }
    }

    // MARK: - Quantized attention causal masking
    // Regression for the finfo.min mistranslation (masked fill was Float.leastNormalMagnitude ≈ 0).

    @Test
    func testQuantizedAttentionCausalMaskMatchesFullPrecision() throws {
        withRandomState(MLXRandom.RandomState(seed: 0)) {
            let (B, nKVHeads, L, D) = (1, 2, 4, 64)
            let scale = 1.0 / Float(D).squareRoot()

            // nRepeats 1 = MHA, 2 = GQA (exercises the 5-D reshape + .causal path that silently corrupts).
            for nRepeats in [1, 2] {
                let nQHeads = nKVHeads * nRepeats
                let q = MLXRandom.normal([B, nQHeads, L, D])
                let k = MLXRandom.normal([B, nKVHeads, L, D])
                let v = MLXRandom.normal([B, nKVHeads, L, D])

                // Reference: full-precision causal attention.
                let reference = MLXFast.scaledDotProductAttention(
                    queries: q, keys: k, values: v, scale: scale, mask: .causal)

                // Path under test: quantized cache + .causal.
                let cache = QuantizedKVCache(groupSize: 64, bits: 8)
                let (qK, qV) = cache.updateQuantized(keys: k, values: v)
                let out = quantizedScaledDotProductAttention(
                    queries: q, quantizedKeys: qK, quantizedValues: qV,
                    scale: scale, mask: .causal,
                    groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode)

                #expect(out.shape == reference.shape)
                // 8-bit quant error is << 0.1; the bug diverges by O(1).
                let close = allClose(out, reference, rtol: 0.05, atol: 0.1).item(Bool.self)
                #expect(
                    close,
                    "quantized causal attention diverges from full precision (nRepeats=\(nRepeats))"
                )
            }
        }
    }

    @Test("quantizedScaledDotProductAttention preserves the score dtype")
    func preservesScoreDtype() {
        withRandomState(MLXRandom.RandomState(seed: 0)) {
            let (B, H, L, D) = (1, 2, 4, 64)
            let scale = 1.0 / Float(D).squareRoot()

            // f32 passes even with a mis-typed fill; f16/bf16 are exactly what a
            // float32 fill silently promotes — so assert the output keeps its dtype.
            for dtype in [DType.float16, .bfloat16, .float32] {
                let q = MLXRandom.normal([B, H, L, D]).asType(dtype)
                let k = MLXRandom.normal([B, H, L, D]).asType(dtype)
                let v = MLXRandom.normal([B, H, L, D]).asType(dtype)

                let cache = QuantizedKVCache(groupSize: 64, bits: 8)
                let (qK, qV) = cache.updateQuantized(keys: k, values: v)
                let out = quantizedScaledDotProductAttention(
                    queries: q, quantizedKeys: qK, quantizedValues: qV,
                    scale: scale, mask: .causal,
                    groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode)

                #expect(out.dtype == dtype, "output promoted to \(out.dtype) for input \(dtype)")
                #expect(out.asType(.float32).sum().item(Float.self).isFinite)  // no -inf → NaN
            }
        }
    }

    // MARK: - Quantized attention head dims
    // Regression for #652: MLA caches store [kvLatent, kPe] as keys and only kvLatent as
    // values, so the GQA output reshape must follow the value head dim, not the query one.

    @Test("quantizedScaledDotProductAttention supports values narrower than keys")
    func quantizedAttentionSupportsMLAStyleHeadDims() throws {
        withRandomState(MLXRandom.RandomState(seed: 0)) {
            let (B, nKVHeads, nRepeats, L) = (1, 1, 4, 3)
            let (kHeadDim, vHeadDim) = (192, 128)
            let scale = 1.0 / Float(kHeadDim).squareRoot()

            let q = MLXRandom.normal([B, nKVHeads * nRepeats, L, kHeadDim])
            let k = MLXRandom.normal([B, nKVHeads, L, kHeadDim])
            let v = MLXRandom.normal([B, nKVHeads, L, vHeadDim])

            let reference = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .causal)

            let cache = QuantizedKVCache(groupSize: 64, bits: 8)
            let (qK, qV) = cache.updateQuantized(keys: k, values: v)
            let out = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qK, quantizedValues: qV,
                scale: scale, mask: .causal,
                groupSize: cache.groupSize, bits: cache.bits, mode: cache.mode)

            #expect(out.shape == reference.shape)
            #expect(
                allClose(out, reference, rtol: 0.05, atol: 0.1).item(Bool.self),
                "quantized MLA attention diverges from full precision")
        }
    }

    // MARK: - ropeOffset overridability

    /// A `BaseKVCache` subclass reporting a per-row RoPE offset, as a batched cache does.
    private final class BatchOffsetProbeCache: BaseKVCache {
        override var ropeOffset: RoPEOffset { .batch(MLXArray([10, 20])) }

        override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            (keys, values)
        }
    }

    /// Models read `ropeOffset` through a `KVCache` reference, so a subclass override has to
    /// survive that dispatch. When `BaseKVCache` did not declare `ropeOffset`, the extension
    /// default was the witness and this resolved to `.scalar(0)`, silently ignoring the subclass.
    @Test func testSubclassRopeOffsetOverrideIsHonoredThroughKVCacheReference() {
        let cache: any KVCache = BatchOffsetProbeCache()

        guard case .batch(let offsets) = cache.ropeOffset else {
            Issue.record(
                "subclass ropeOffset override ignored — resolved to the .scalar extension default")
            return
        }
        #expect(offsets.asArray(Int32.self) == [10, 20])
    }

    // MARK: - RotatingKVCache.logicalView
    //
    // `logicalView(tail:)` is the read-only counterpart to `update(keys:values:)`: it exposes the
    // ring's contents in chronological order without writing. Speculative decoding needs it to
    // present committed history alongside K/V it has not committed yet.
    //
    // Nothing in this repo drove a `RotatingKVCache` ring past its wrap before these tests, so the
    // rotation in `updateInPlace`, the linearization in `temporalOrder`, and the windowed mask that
    // `makeMask` builds over the multi-token presentation were all uncovered. They are the
    // foundation the view rests on, so they are pinned here too.

    /// K/V whose every element encodes its own sequence position: keys hold `+p`, values `-p`.
    /// Any reordering, duplication, or K/V mix-up changes the numbers.
    private func positionedKV(
        _ positions: Range<Int>, headDim: Int = 2
    ) -> (MLXArray, MLXArray) {
        let count = positions.count
        let keys = MLXArray(
            positions.flatMap { Array(repeating: Float($0), count: headDim) },
            [1, 1, count, headDim])
        let values = MLXArray(
            positions.flatMap { Array(repeating: Float(-$0), count: headDim) },
            [1, 1, count, headDim])
        return (keys, values)
    }

    /// Recover the sequence positions encoded by `positionedKV` from a `[B, H, S, D]` key array.
    private func encodedPositions(_ keys: MLXArray) -> [Int] {
        keys[0, 0, 0..., 0].asArray(Float.self).map { Int($0) }
    }

    /// Drive `cache` through `count` single-token writes, so the ring actually rotates.
    private func fillOneAtATime(_ cache: RotatingKVCache, positions: Range<Int>) {
        for p in positions {
            let (k, v) = positionedKV(p ..< (p + 1))
            _ = cache.update(keys: k, values: v)
        }
    }

    @Test func testRotatingLogicalViewIsNilBeforeFirstWrite() {
        #expect(RotatingKVCache(maxSize: 8, keep: 0).logicalView(tail: 8) == nil)
    }

    @Test func testRotatingLogicalViewReturnsChronologicalTailPastWrap() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        // The ring has wrapped twice; physical order is rotated, chronological order is not.
        #expect(cache.offset == 20)

        let full = try #require(cache.logicalView(tail: 8))
        #expect(
            encodedPositions(full.0) == Array(12 ..< 20),
            "logicalView did not linearize the rotated ring")
        #expect(
            encodedPositions(full.1).map { -$0 } == Array(12 ..< 20), "values diverged from keys")

        let short = try #require(cache.logicalView(tail: 3))
        #expect(encodedPositions(short.0) == [17, 18, 19], "a short tail took the wrong end")
    }

    @Test func testRotatingKVCacheReportsEvictedTokensThroughKVCache() {
        let rotating = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(rotating, positions: 0 ..< 20)

        let cache: any KVCache = rotating
        #expect(cache.evictedTokenCount == 12)
    }

    @Test func testRotatingLogicalViewClampsTailToWhatTheCacheHolds() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 5)

        #expect(encodedPositions(try #require(cache.logicalView(tail: 99)).0) == Array(0 ..< 5))
        #expect(encodedPositions(try #require(cache.logicalView(tail: 5)).0) == Array(0 ..< 5))
        #expect(try #require(cache.logicalView(tail: 0)).0.dim(2) == 0)
        #expect(try #require(cache.logicalView(tail: -1)).0.dim(2) == 0, "negative tail must clamp")
    }

    @Test func testRotatingLogicalViewLeavesTheRingUntouched() {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        let beforeState = cache.innerState().map { MLXArray($0.asArray(Float.self), $0.shape) }
        let beforeOffset = cache.offset
        let beforeMeta = cache.metaState

        _ = cache.logicalView(tail: 7)
        _ = cache.logicalView(tail: 3)

        let afterState = cache.innerState()
        #expect(afterState.count == beforeState.count)
        for (index, (before, after)) in zip(beforeState, afterState).enumerated() {
            #expect(before.shape == after.shape, "innerState[\(index)] was reshaped by a read")
            #expect(
                allClose(before, after, rtol: 0, atol: 0).item(Bool.self),
                "innerState[\(index)] was mutated by a read")
        }
        #expect(cache.offset == beforeOffset, "logicalView moved the offset")
        #expect(cache.metaState == beforeMeta, "logicalView disturbed idx/offset bookkeeping")
    }

    @Test func testRotatingLogicalViewPreservesPinnedPrefix() throws {
        // `keep` pins the oldest entries; the write path front-trims *after* them, so a view must
        // splice around the prefix rather than take a flat tail.
        let cache = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(cache, positions: 0 ..< 20)

        let view = try #require(cache.logicalView(tail: 5))
        let positions = encodedPositions(view.0)
        #expect(positions.count == 5)
        #expect(Array(positions.prefix(2)) == [0, 1], "pinned prefix was evicted by the view")
        #expect(positions == [0, 1] + Array(positions.suffix(3)))
        #expect(positions.suffix(3).sorted() == Array(positions.suffix(3)), "tail out of order")
    }

    @Test func testRotatingLogicalViewFloorsAtThePinnedPrefix() throws {
        // A pinned entry is never evictable, so `keep` is a floor on the view and not just a
        // splice point: a `tail` below it still returns the prefix. The alternative -- honouring
        // `tail` exactly -- would hand back a context the ring itself can never present.
        let cache = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(cache, positions: 0 ..< 20)

        for tail in 0 ... 2 {
            let view = try #require(cache.logicalView(tail: tail))
            #expect(
                encodedPositions(view.0) == [0, 1],
                "tail \(tail) below `keep` dropped the pinned prefix")
            #expect(encodedPositions(view.1).map { -$0 } == [0, 1], "values diverged from keys")
        }

        // One past the floor is the first tail that actually selects anything.
        let positions = encodedPositions(try #require(cache.logicalView(tail: 3)).0)
        #expect(positions.count == 3)
        #expect(Array(positions.prefix(2)) == [0, 1], "the prefix moved once the tail cleared it")
    }

    @Test func testRotatingLogicalViewFloorIsBoundedByWhatTheCacheHolds() throws {
        // Fewer entries written than `keep` pins: the floor is what exists, not what is reserved.
        let cache = RotatingKVCache(maxSize: 8, keep: 4)
        fillOneAtATime(cache, positions: 0 ..< 2)

        #expect(encodedPositions(try #require(cache.logicalView(tail: 0)).0) == [0, 1])
        #expect(encodedPositions(try #require(cache.logicalView(tail: 9)).0) == [0, 1])
    }

    /// The property the speculative overlay rests on: for a multi-token write, the presentation the
    /// cache *would* return equals `logicalView(tail: maxSize - 1)` followed by the new rows. An
    /// adapter can therefore stage beside the ring and hand the model an identical view.
    @Test func testRotatingLogicalViewPlusNewRowsEqualsTheWritePresentation() throws {
        let window = 8
        let staged = 4

        let cache = RotatingKVCache(maxSize: window, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        // Read the view and the mask *before* the write, exactly as an adapter would.
        let view = try #require(cache.logicalView(tail: window - 1))
        let mask = cache.makeMask(n: staged, windowSize: window, returnArray: false)

        let (newKeys, newValues) = positionedKV(20 ..< (20 + staged))
        let presented = cache.update(keys: newKeys, values: newValues)

        let composedKeys = concatenated([view.0, newKeys], axis: 2)
        let composedValues = concatenated([view.1, newValues], axis: 2)

        #expect(
            encodedPositions(presented.0) == encodedPositions(composedKeys),
            "staged presentation diverged from the live write path")
        #expect(
            allClose(presented.0, composedKeys, rtol: 0, atol: 0).item(Bool.self),
            "keys diverged from the live write path")
        #expect(
            allClose(presented.1, composedValues, rtol: 0, atol: 0).item(Bool.self),
            "values diverged from the live write path")

        // The mask the cache built before the write has to span exactly that presentation, or an
        // adapter could not delegate mask construction to the live cache.
        guard case .array(let maskArray) = mask else {
            Issue.record("expected an array mask once offset + n exceeds the window, got \(mask)")
            return
        }
        #expect(
            maskArray.dim(-1) == composedKeys.dim(2),
            "mask key axis \(maskArray.dim(-1)) != presented length \(composedKeys.dim(2))")
        #expect(maskArray.dim(-2) == staged)
    }

    /// Attention through the rotating cache's own presentation and mask, past a wrap, must equal a
    /// reference that never rotated: every position kept in a plain array under an explicit
    /// causal-intersect-window mask over absolute positions.
    @Test func testRotatingCacheAttentionPastWrapMatchesLogicalOrderReference() {
        withRandomState(MLXRandom.RandomState(seed: 0)) {
            let window = 8
            let history = 20
            let queries = 4
            let heads = 2
            let headDim = 4
            let scale = 1.0 / Float(headDim).squareRoot()

            let allKeys = MLXRandom.normal([1, heads, history + queries, headDim])
            let allValues = MLXRandom.normal([1, heads, history + queries, headDim])
            let q = MLXRandom.normal([1, heads, queries, headDim])

            let cache = RotatingKVCache(maxSize: window, keep: 0)
            for p in 0 ..< history {
                _ = cache.update(
                    keys: allKeys[0..., 0..., p ..< (p + 1), 0...],
                    values: allValues[0..., 0..., p ..< (p + 1), 0...])
            }

            let mask = cache.makeMask(n: queries, windowSize: window, returnArray: false)
            let (cachedKeys, cachedValues) = cache.update(
                keys: allKeys[0..., 0..., history ..< (history + queries), 0...],
                values: allValues[0..., 0..., history ..< (history + queries), 0...])
            let out = MLXFast.scaledDotProductAttention(
                queries: q, keys: cachedKeys, values: cachedValues, scale: scale, mask: mask)

            // Reference: all history retained, masked by absolute position.
            let queryPositions = MLXArray(Int32(history) ..< Int32(history + queries))[
                0..., .newAxis]
            let keyPositions = MLXArray(Int32(0) ..< Int32(history + queries))[.newAxis]
            let referenceMask =
                (queryPositions .>= keyPositions) & (queryPositions .< keyPositions + Int32(window))
            let reference = MLXFast.scaledDotProductAttention(
                queries: q, keys: allKeys, values: allValues, scale: scale,
                mask: .array(referenceMask))

            #expect(out.shape == reference.shape)
            #expect(
                allClose(out, reference, rtol: 1e-5, atol: 1e-5).item(Bool.self),
                "post-wrap attention diverged from the logical-order reference")
        }
    }

    // MARK: - Variance-normalized KV cache

    @Test func testVarianceNormalizedKVCacheStoresCompletedTilesAndTail() throws {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 40, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 40, 32]).asType(.float16)

        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        eval(cachedKeys, cachedValues)

        #expect(cache.offset == 40)
        #expect(cachedKeys.shape == keys.shape)
        #expect(cachedValues.shape == values.shape)
        #expect(
            cache.metaState == ["32", "40", "4", "4", "2", "1", "8", "1", "float16", "float16"])
        #expect(cache.state.count == 10)
        #expect(relativeRMSError(cachedKeys, keys) < 0.5)
        #expect(relativeRMSError(cachedValues, values) < 0.5)
    }

    @Test func testVarianceNormalizedKVCacheExposesLiveKeyValues() throws {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        #expect(cache.currentKeyValues() == nil)

        let keys = MLXRandom.normal([1, 1, 40, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 40, 32]).asType(.float16)
        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        let live = try #require(cache.currentKeyValues())
        eval(cachedKeys, cachedValues, live.keys, live.values)

        #expect(live.keys.shape == keys.shape)
        #expect(live.values.shape == values.shape)
        #expect(allClose(live.keys, cachedKeys, rtol: 0, atol: 0).item(Bool.self))
        #expect(allClose(live.values, cachedValues, rtol: 0, atol: 0).item(Bool.self))
        #expect(relativeRMSError(live.keys, keys) < 0.5)
        #expect(relativeRMSError(live.values, values) < 0.5)

        cache.trim(10)
        let trimmed = try #require(cache.currentKeyValues())
        #expect(trimmed.keys.dim(2) == 30)
        #expect(trimmed.values.dim(2) == 30)
    }

    @Test func testVarianceNormalizedKVCacheInnerStateHoldsTheStoredSlabs() throws {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 8 * 32 + 5, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 8 * 32 + 5, 32]).asType(.float16)
        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        eval(cachedKeys, cachedValues)

        let stateBytes = cache.state.reduce(0) { $0 + $1.nbytes }
        #expect(KVCacheStatus(cache: [cache]).memoryBytes == stateBytes)
        #expect(cache.innerState().count < cache.state.count)
    }

    @Test func testVarianceNormalizedKVCacheSerializationRoundTrip() throws {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 68, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 68, 32]).asType(.float16)
        let (originalKeys, originalValues) = cache.update(keys: keys, values: values)
        eval(originalKeys, originalValues)

        let url = tempURL()
        try savePromptCache(url: url, cache: [cache], metadata: ["kind": "variance-normalized"])
        let (loaded, metadata) = try loadPromptCache(url: url)

        #expect(metadata["kind"] == "variance-normalized")
        let restored = try #require(loaded[0] as? VarianceNormalizedKVCache)
        #expect(restored.metaState == cache.metaState)

        let moreKeys = MLXRandom.normal([1, 1, 1, 32]).asType(.float16)
        let moreValues = MLXRandom.normal([1, 1, 1, 32]).asType(.float16)
        let (restoredKeys, restoredValues) = restored.update(keys: moreKeys, values: moreValues)
        eval(restoredKeys, restoredValues)

        #expect(restored.offset == 69)
        #expect(restoredKeys.shape == [1, 1, 69, 32])
        #expect(restoredValues.shape == [1, 1, 69, 32])
    }

    @Test func testVarianceNormalizedKVCachePreservesDTypeAtExactTileBoundary() throws {
        for dtype in [DType.float32, .bfloat16] {
            let cache = VarianceNormalizedKVCache(
                tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
            let keys = deterministicTensor(shape: [1, 1, 64, 32], salt: 21).asType(dtype)
            let values = deterministicTensor(shape: [1, 1, 64, 32], salt: 22).asType(dtype)
            _ = cache.update(keys: keys, values: values)
            eval(cache.state)

            let url = tempURL()
            try savePromptCache(url: url, cache: [cache])
            let (loaded, _) = try loadPromptCache(url: url)
            let restored = try #require(loaded[0] as? VarianceNormalizedKVCache)
            let copied = try #require(cache.copy() as? VarianceNormalizedKVCache)
            let emptyKeys = MLXArray.zeros([1, 1, 0, 32], dtype: dtype)
            let emptyValues = MLXArray.zeros([1, 1, 0, 32], dtype: dtype)

            for candidate in [restored, copied] {
                let (materializedKeys, materializedValues) = candidate.update(
                    keys: emptyKeys, values: emptyValues)
                eval(materializedKeys, materializedValues)
                #expect(materializedKeys.dtype == dtype)
                #expect(materializedValues.dtype == dtype)
            }
        }
    }

    @Test func testVarianceNormalizedKVCacheTrimOnlyReconstructsTheAffectedTile() throws {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 70, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 70, 32]).asType(.float16)
        let (beforeKeys, beforeValues) = cache.update(keys: keys, values: values)
        eval(beforeKeys, beforeValues)

        #expect(cache.trim(10) == 10)
        let emptyKeys = MLXArray.zeros([1, 1, 0, 32], dtype: .float16)
        let emptyValues = MLXArray.zeros([1, 1, 0, 32], dtype: .float16)
        let (afterKeys, afterValues) = cache.update(keys: emptyKeys, values: emptyValues)
        eval(afterKeys, afterValues)

        #expect(cache.offset == 60)
        #expect(
            cache.metaState == ["32", "60", "4", "4", "2", "1", "28", "1", "float16", "float16"])
        #expect(cache.state.count == 10)
        #expect(relativeRMSError(afterKeys, beforeKeys[.ellipsis, ..<60, 0...]) < 1e-3)
        #expect(relativeRMSError(afterValues, beforeValues[.ellipsis, ..<60, 0...]) < 1e-3)
    }

    @Test func testVarianceNormalizedKVCacheSupportsAsymmetricKeyValueBits() {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)

        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        eval(cachedKeys, cachedValues)

        #expect(cache.offset == 32)
        #expect(
            cache.metaState == ["32", "32", "4", "2", "2", "1", "0", "1", "float16", "float16"])
        #expect(cachedKeys.shape == keys.shape)
        #expect(cachedValues.shape == values.shape)
    }

    @Test func testVarianceNormalizedKVCacheSupportsPaperTargetTwoBitKV() {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 2, valueBits: 2, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)

        let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
        eval(cachedKeys, cachedValues)

        #expect(cache.offset == 32)
        #expect(
            cache.metaState == ["32", "32", "2", "2", "2", "1", "0", "1", "float16", "float16"])
        #expect(cache.state.count == 8)
        #expect(cachedKeys.shape == keys.shape)
        #expect(cachedValues.shape == values.shape)
    }

    @Test func testVarianceNormalizedKVCacheMaterializationPreservesWideInputDTypes() {
        for dtype in [DType.float32, .bfloat16] {
            let cache = VarianceNormalizedKVCache(
                tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
            let magnitude = MLXArray(Float(100_000), dtype: dtype)
            let keys =
                deterministicTensor(shape: [1, 1, 32, 32], salt: 11).asType(dtype) * magnitude
            let values =
                deterministicTensor(shape: [1, 1, 32, 32], salt: 12).asType(dtype) * magnitude

            let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
            eval(cachedKeys, cachedValues)

            #expect(cachedKeys.dtype == dtype)
            #expect(cachedValues.dtype == dtype)
            #expect(isFinite(cachedKeys).all().item(Bool.self))
            #expect(isFinite(cachedValues).all().item(Bool.self))
        }
    }

    @Test func testVarianceNormalizedKVCacheQuantizedTileAttentionMatchesMaterializedAttention() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let queries = deterministicTensor(shape: [1, 1, 4, 32], salt: 31)
        let keys = deterministicTensor(shape: [1, 1, 36, 32], salt: 32)
        let values = deterministicTensor(shape: [1, 1, 36, 32], salt: 33)
        let scale = 1 / sqrt(Float(32))

        let native = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nativeCache,
            scale: scale)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            cache: nil,
            scale: scale)
        eval(native, materialized)

        #expect(relativeRMSError(native, materialized) < 1.5e-3)
        #expect(nativeCache.offset == 36)
        #expect(
            nativeCache.metaState == [
                "32", "36", "4", "4", "2", "1", "4", "1", "float16", "float16",
            ])
    }

    @Test(arguments: [
        (headDim: 64, bits: 4, dtype: DType.float16),
        (headDim: 64, bits: 8, dtype: DType.bfloat16),
        (headDim: 128, bits: 4, dtype: DType.bfloat16),
        (headDim: 128, bits: 8, dtype: DType.float16),
    ])
    func testQuantizedKVCachePrefillAttentionMatchesQuantizedMatmulPath(
        headDim: Int, bits: Int, dtype: DType
    ) {
        // 64 queries over a 100-token quantized history take the dequantized fused route;
        // it must agree with the quantized-matmul attention over the same cache contents
        // and stay close to full-precision attention over the unquantized history.
        let fusedCache = QuantizedKVCache(groupSize: 64, bits: bits)
        let matmulCache = QuantizedKVCache(groupSize: 64, bits: bits)
        let plainCache = KVCacheSimple()
        let history = (
            keys: deterministicTensor(shape: [1, 2, 100, headDim], salt: 40).asType(dtype),
            values: deterministicTensor(shape: [1, 2, 100, headDim], salt: 41).asType(dtype)
        )
        for cache in [fusedCache, matmulCache] {
            _ = cache.updateQuantized(keys: history.keys, values: history.values)
        }
        _ = plainCache.update(keys: history.keys, values: history.values)

        let queries = deterministicTensor(shape: [1, 4, 64, headDim], salt: 42).asType(dtype)
        let keys = deterministicTensor(shape: [1, 2, 64, headDim], salt: 43).asType(dtype)
        let values = deterministicTensor(shape: [1, 2, 64, headDim], salt: 44).asType(dtype)
        let scale = 1 / sqrt(Float(headDim))
        #expect(usesDequantizedPrefillAttention(queries: queries, valueHeadDim: headDim))

        let fused = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: fusedCache,
            scale: scale, mask: .causal)
        let (quantizedKeys, quantizedValues) = matmulCache.updateQuantized(
            keys: keys, values: values)
        let viaMatmul = quantizedScaledDotProductAttention(
            queries: queries, quantizedKeys: quantizedKeys, quantizedValues: quantizedValues,
            scale: scale, mask: .causal, groupSize: 64, bits: bits)
        let fullPrecision = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: plainCache,
            scale: scale, mask: .causal)
        eval(fused, viaMatmul, fullPrecision)

        #expect(fused.shape == [1, 4, 64, headDim])
        #expect(fused.dtype == dtype)
        #expect(relativeRMSError(fused, viaMatmul) < 1e-2)
        #expect(relativeRMSError(fused, fullPrecision) < (bits == 4 ? 5e-2 : 1e-2))
        #expect(fusedCache.offset == 164)
    }

    @Test func testAttentionKVStateQuantizedRouteSharesPrefillDispatch() {
        // The state-based route (shared-KV layers) must make the same fused-versus-quantized
        // decision as `attentionWithCacheUpdate`.
        let stateCache = QuantizedKVCache(groupSize: 64, bits: 4)
        let directCache = QuantizedKVCache(groupSize: 64, bits: 4)
        let queries = deterministicTensor(shape: [1, 4, 64, 64], salt: 52)
        let keys = deterministicTensor(shape: [1, 2, 64, 64], salt: 53)
        let values = deterministicTensor(shape: [1, 2, 64, 64], salt: 54)
        let scale = 1 / sqrt(Float(64))

        let state = AttentionKVState.update(keys: keys, values: values, cache: stateCache)
        guard case .quantized = state else {
            Issue.record("expected a quantized attention state")
            return
        }
        let viaState = state.attend(queries: queries, scale: scale, mask: .causal)
        let direct = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: directCache,
            scale: scale, mask: .causal)
        eval(viaState, direct)

        #expect(state.sequenceLength == 64)
        #expect(allClose(viaState, direct).item(Bool.self))
    }

    @Test func testDequantizedPrefillAttentionRouteGates() {
        #expect(
            !usesDequantizedPrefillAttention(
                queries: deterministicTensor(shape: [1, 4, 1, 64], salt: 46), valueHeadDim: 64))
        #expect(
            !usesDequantizedPrefillAttention(
                queries: deterministicTensor(shape: [1, 4, 63, 64], salt: 47), valueHeadDim: 64))
        #expect(
            usesDequantizedPrefillAttention(
                queries: deterministicTensor(shape: [1, 4, 64, 64], salt: 48), valueHeadDim: 64))
        // MLX runs head dim 256 unfused on most GPUs, so it keeps the quantized route.
        #expect(
            !usesDequantizedPrefillAttention(
                queries: deterministicTensor(shape: [1, 4, 64, 256], salt: 49),
                valueHeadDim: 256))
        // MLA-style caches with narrower values than queries stay on the quantized route.
        #expect(
            !usesDequantizedPrefillAttention(
                queries: deterministicTensor(shape: [1, 4, 64, 128], salt: 51), valueHeadDim: 64))
    }

    @Test func testVarianceNormalizedKVCacheQuantizedTileAttentionSupportsGQA() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let queries = deterministicTensor(shape: [1, 4, 3, 32], salt: 34)
        let keys = deterministicTensor(shape: [1, 2, 33, 32], salt: 35)
        let values = deterministicTensor(shape: [1, 2, 33, 32], salt: 36)
        let scale = 1 / sqrt(Float(32))

        let native = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nativeCache,
            scale: scale)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            cache: nil,
            scale: scale)
        eval(native, materialized)

        #expect(relativeRMSError(native, materialized) < 1.5e-3)
        #expect(native.shape == [1, 4, 3, 32])
        #expect(
            nativeCache.metaState == [
                "32", "33", "4", "4", "2", "1", "1", "1", "float16", "float16",
            ])
    }

    @Test func testVarianceNormalizedKVCacheStackedTileAttentionMatchesMaterializedAttention() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let queries = deterministicTensor(shape: [1, 1, 2, 32], salt: 1)
        // Thirty-three tiles exercises one immutable slab plus one pending tile.
        let keys = deterministicTensor(shape: [1, 1, 1_056, 32], salt: 2)
        let values = deterministicTensor(shape: [1, 1, 1_056, 32], salt: 3)
        let scale = 1 / sqrt(Float(32))

        let native = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nativeCache,
            scale: scale)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            cache: nil,
            scale: scale)
        eval(native, materialized)

        #expect(relativeRMSError(native, materialized) < 1e-3)
        #expect(
            nativeCache.metaState == [
                "32", "1056", "4", "4", "2", "33", "0", "1", "float16", "float16",
            ])
    }

    @Test func testVarianceNormalizedKVCacheStackedTileAttentionSupportsGQA() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let queries = deterministicTensor(shape: [1, 4, 2, 32], salt: 4)
        let keys = deterministicTensor(shape: [1, 2, 1_056, 32], salt: 5)
        let values = deterministicTensor(shape: [1, 2, 1_056, 32], salt: 6)
        let scale = 1 / sqrt(Float(32))

        let native = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nativeCache,
            scale: scale)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            cache: nil,
            scale: scale)
        eval(native, materialized)

        #expect(relativeRMSError(native, materialized) < 1e-3)
        #expect(native.shape == [1, 4, 2, 32])
        #expect(
            nativeCache.metaState == [
                "32", "1056", "4", "4", "2", "33", "0", "1", "float16", "float16",
            ])
    }

    @Test func testVarianceNormalizedKVCachePrefillAttentionMatchesMaterializedAttention() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        // 64 causal queries take the fused route over a slab, pending tiles and a raw tail.
        let queries = deterministicTensor(shape: [1, 4, 64, 64], salt: 7)
        let keys = deterministicTensor(shape: [1, 2, 1_090, 64], salt: 8)
        let values = deterministicTensor(shape: [1, 2, 1_090, 64], salt: 9)
        let scale = 1 / sqrt(Float(64))

        let native = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: nativeCache,
            scale: scale, mask: .causal)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries, keys: cachedKeys, values: cachedValues, cache: nil,
            scale: scale, mask: .causal)
        eval(native, materialized)

        #expect(native.shape == [1, 4, 64, 64])
        #expect(relativeRMSError(native, materialized) < 1e-3)
    }

    @Test func testApplyAttentionMaskSuppressesBoolMaskedLogits() {
        let scores = MLXArray([Float(-10), Float(-20), Float(-30)]).reshaped(1, 1, 1, 3)
        let mask = MLXArray([true, false, false]).reshaped(1, 1, 1, 3)

        let weights = softmax(applyAttentionMask(scores: scores, mask: .array(mask)), axis: -1)
        eval(weights)

        let values = weights.asArray(Float.self)
        #expect(values[0] > 0.999)
        #expect(values[1] < 1e-6)
        #expect(values[2] < 1e-6)
    }

    @Test func testVarianceNormalizedKVCacheMaskedAttentionMatchesMaterializedAttention() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let queries = MLXArray.ones([1, 1, 4, 32], dtype: .float16) * -1
        let keys = MLXArray.ones([1, 1, 36, 32], dtype: .float16)
        let values = concatenated(
            [
                MLXArray.zeros([1, 1, 32, 32], dtype: .float16),
                MLXArray.ones([1, 1, 4, 32], dtype: .float16) * 10,
            ], axis: 2)
        let scale = 1 / sqrt(Float(32))
        let mask = MLXFast.ScaledDotProductAttentionMaskMode.causal

        let native = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: nativeCache,
            scale: scale,
            mask: mask)
        let (cachedKeys, cachedValues) = materializedCache.update(keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            cache: nil,
            scale: scale,
            mask: mask)
        eval(native, materialized)

        #expect(relativeRMSError(native, materialized) < 1e-3)
    }

    @Test func testVarianceNormalizedKVCacheAttentionTracksFP16OverLongDecode() {
        let fp16Cache = KVCacheSimple()
        let varianceNormalizedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let randomState = MLXRandom.RandomState(seed: 7)
        let scale = 1 / sqrt(Float(32))
        var totalError: Float = 0
        var maxError: Float = 0
        let tokenCount = 96

        for _ in 0 ..< tokenCount {
            let queries = MLXRandom.normal([1, 1, 1, 32], key: randomState).asType(.float16)
            let keys = MLXRandom.normal([1, 1, 1, 32], key: randomState).asType(.float16)
            let values = MLXRandom.normal([1, 1, 1, 32], key: randomState).asType(.float16)

            let fp16 = attentionWithCacheUpdate(
                queries: queries,
                keys: keys,
                values: values,
                cache: fp16Cache,
                scale: scale)
            let compressed = attentionWithCacheUpdate(
                queries: queries,
                keys: keys,
                values: values,
                cache: varianceNormalizedCache,
                scale: scale)
            eval(fp16, compressed)

            let error = relativeRMSError(compressed, fp16)
            totalError += error
            maxError = max(maxError, error)
        }

        #expect(
            varianceNormalizedCache.metaState == [
                "32", "96", "4", "4", "2", "3", "0", "1", "float16", "float16",
            ])
        #expect(totalError / Float(tokenCount) < 0.15)
        #expect(maxError < 0.45)
    }

    @Test func testVarianceNormalizedKVCacheMemoryAccountingIncludesScaleOverhead() {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 64, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 64, 32]).asType(.float16)

        _ = cache.update(keys: keys, values: values)
        eval(cache.state)

        let state = cache.state
        let compressedBytes = state.reduce(0) { $0 + $1.nbytes }
        let quantizedPayloadBytes = stride(from: 0, to: state.count, by: 8).reduce(0) {
            $0 + state[$1].nbytes + state[$1 + 4].nbytes
        }
        let fp16Bytes = keys.nbytes + values.nbytes

        #expect(
            cache.metaState == ["32", "64", "4", "4", "2", "2", "0", "1", "float16", "float16"])
        #expect(cache.compactStorageByteCount == compressedBytes)
        #expect(compressedBytes > quantizedPayloadBytes)
        #expect(compressedBytes < fp16Bytes)
    }

    @Test func testVarianceNormalizedKVCacheCoalescesTieredSlabs() {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 4, sinkhornIterations: 1)
        let tokenCount = 32 * 32 * 8
        let queries = deterministicTensor(shape: [1, 1, 1, 32], salt: 41)
        let keys = deterministicTensor(shape: [1, 1, tokenCount, 32], salt: 42)
        let values = deterministicTensor(shape: [1, 1, tokenCount, 32], salt: 43)

        let output = cache.updateAndAttend(
            queries: queries,
            keys: keys,
            values: values,
            scale: 1 / sqrt(Float(32)))
        eval(output)

        #expect(cache.offset == tokenCount)
        #expect(cache.attentionPartitionCount == 1)
        #expect(cache.compactStorageByteCount == cache.state.reduce(0) { $0 + $1.nbytes })
    }

    @Test func testVarianceNormalizedKVCacheBoundsPartitionsBeforeLargeSlabBoundary() {
        let nativeCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        let materializedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        let tokenCount = 31 * 32
        let queries = deterministicTensor(shape: [1, 4, 1, 32], salt: 51)
        let keys = deterministicTensor(shape: [1, 2, tokenCount, 32], salt: 52)
        let values = deterministicTensor(shape: [1, 2, tokenCount, 32], salt: 53)
        let scale = 1 / sqrt(Float(32))

        let native = nativeCache.updateAndAttend(
            queries: queries, keys: keys, values: values, scale: scale)
        let (materializedKeys, materializedValues) = materializedCache.update(
            keys: keys, values: values)
        let materialized = attentionWithCacheUpdate(
            queries: queries,
            keys: materializedKeys,
            values: materializedValues,
            cache: nil,
            scale: scale)
        eval(native, materialized)

        // Four-tile base slabs cap the old 31-dispatch cliff at ten partitions while preserving
        // the quantized attention result. The next tile still coalesces to one 32-tile slab.
        #expect(nativeCache.attentionPartitionCount == 10)
        #expect(relativeRMSError(native, materialized) < 1.5e-3)
    }

    @Test func testVarianceNormalizedKVCacheHeadBatchesMatchIndependentHeads() {
        let keys = deterministicTensor(shape: [1, 8, 128, 32], salt: 54)
        let values = deterministicTensor(shape: [1, 8, 128, 32], salt: 55)
        let batchedCache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
        let (batchedKeys, batchedValues) = batchedCache.update(keys: keys, values: values)

        var independentKeys: [MLXArray] = []
        var independentValues: [MLXArray] = []
        for head in 0 ..< 8 {
            let cache = VarianceNormalizedKVCache(
                tileSize: 32, keyBits: 4, valueBits: 2, sinkhornIterations: 2)
            let (headKeys, headValues) = cache.update(
                keys: keys[0..., head ..< head + 1, 0..., 0...],
                values: values[0..., head ..< head + 1, 0..., 0...])
            independentKeys.append(headKeys)
            independentValues.append(headValues)
        }

        let referenceKeys = concatenated(independentKeys, axis: 1)
        let referenceValues = concatenated(independentValues, axis: 1)
        eval(batchedKeys, batchedValues, referenceKeys, referenceValues)

        #expect(relativeRMSError(batchedKeys, referenceKeys) < 1e-6)
        #expect(relativeRMSError(batchedValues, referenceValues) < 1e-6)
    }

    @Test func testVarianceNormalizedKVCacheTwoBitMemoryAccountingIsPaperRelevant() {
        let cache = VarianceNormalizedKVCache(
            tileSize: 32, keyBits: 2, valueBits: 2, sinkhornIterations: 2)
        let keys = MLXRandom.normal([1, 1, 64, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 64, 32]).asType(.float16)

        _ = cache.update(keys: keys, values: values)
        eval(cache.state)

        let compressedBytes = cache.state.reduce(0) { $0 + $1.nbytes }
        let fp16Bytes = keys.nbytes + values.nbytes

        #expect(
            cache.metaState == ["32", "64", "2", "2", "2", "2", "0", "1", "float16", "float16"])
        #expect(compressedBytes < fp16Bytes)
    }

    @Test func testMaybeQuantizeKVCacheCanUseVarianceNormalizedStrategy() throws {
        let simple = KVCacheSimple()
        let keys = MLXRandom.normal([1, 1, 33, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 33, 32]).asType(.float16)
        _ = simple.update(keys: keys, values: values)

        var cache: [KVCache] = [simple]
        let configuration = try KVCacheConfiguration(
            strategy: .varianceNormalized(
                .init(keyBits: 4, valueBits: 4, tileSize: 32, sinkhornIterations: 4)),
            compatibility: .allowPartial)
        _ = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)

        let converted = cache[0] as? VarianceNormalizedKVCache
        #expect(converted != nil)
        #expect(converted?.offset == 33)
        #expect(
            converted?.metaState == [
                "32", "33", "4", "4", "4", "1", "1", "1", "float16", "float16",
            ])
    }

    @Test func testMaybeQuantizeKVCacheDefersVarianceNormalizedStrategyUntilThreshold() throws {
        let simple = KVCacheSimple()
        let keys = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 32, 32]).asType(.float16)
        _ = simple.update(keys: keys, values: values)

        var cache: [KVCache] = [simple]
        let configuration = try KVCacheConfiguration(
            strategy: .varianceNormalized(
                .init(
                    keyBits: 4, valueBits: 4, tileSize: 32, sinkhornIterations: 4,
                    compressionStart: 64)),
            compatibility: .allowPartial)
        _ = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)

        #expect(cache[0] is KVCacheSimple)

        let moreKeys = MLXRandom.normal([1, 1, 33, 32]).asType(.float16)
        let moreValues = MLXRandom.normal([1, 1, 33, 32]).asType(.float16)
        _ = cache[0].update(keys: moreKeys, values: moreValues)
        _ = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)

        #expect(cache[0] is VarianceNormalizedKVCache)
        #expect(cache[0].offset == 65)
    }

    @Test func testMaybeQuantizeKVCacheSkipsUnsupportedVarianceNormalizedDimensions() throws {
        let simple = KVCacheSimple()
        let keys = MLXRandom.normal([1, 1, 33, 24]).asType(.float16)
        let values = MLXRandom.normal([1, 1, 33, 24]).asType(.float16)
        _ = simple.update(keys: keys, values: values)

        var cache: [KVCache] = [simple]
        let configuration = try KVCacheConfiguration(
            strategy: .varianceNormalized(
                .init(keyBits: 4, valueBits: 4, tileSize: 32, sinkhornIterations: 4)),
            compatibility: .allowPartial)
        _ = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)

        #expect(cache[0] is KVCacheSimple)
        #expect(cache[0].offset == 33)
        #expect(
            !supportsVarianceNormalizedKVCache(
                keyHeadDim: 96, valueHeadDim: 96, tileSize: 32))
    }

    @Test func testLegacyVarianceNormalizedSchemeResolvesToTypedConfiguration() throws {
        let parameters = GenerateParameters(quantizedKVStart: 8, kvScheme: "varn4v2t32")
        let resolved = try #require(try parameters.resolvedKVCacheConfiguration())
        #expect(resolved.strategy.identifier == KVCacheStrategyIdentifier.varianceNormalized)
        guard case .varianceNormalized(let varn) = resolved.strategy.storage else {
            Issue.record("Expected a variance-normalized strategy")
            return
        }
        #expect(varn.keyBits == 4)
        #expect(varn.valueBits == 2)
        #expect(varn.tileSize == 32)
        #expect(varn.sinkhornIterations == 8)
        #expect(varn.compressionStart == 8)
    }

    // MARK: - RotatingKVCache wrap-aware trim
    //
    // Trimming a wrapped ring used to silently corrupt it (the ring invariants cannot
    // express a hole in the timeline). A wrapped trim now linearizes the ring to temporal
    // order and cuts the newest rows: consistent and clamped, though not exact -- rows the
    // rewound writes overwrote at the old edge of the window cannot come back, which is why
    // `isTrimmable` stays false past the window for the exact-rewind machinery. Every
    // consumer of the buffer (writes, masks, state) now bounds live rows by `idx` instead
    // of assuming the logical `offset` still equals the fill.

    @Test func testRotatingTrimAfterWrapCutsNewestAndKeepsChronology() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)  // wrapped ring holding 12 ..< 20

        let trimmed = cache.trim(3)  // rewind 17, 18, 19

        #expect(trimmed == 3)
        #expect(cache.offset == 17)
        let view = try #require(cache.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(12 ..< 17), "trim did not cut the newest rows")
        #expect(
            encodedPositions(view.1).map { -$0 } == Array(12 ..< 17), "values diverged from keys")
    }

    @Test func testRotatingTrimAfterWrapClampsToNonPinnedSpan() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(cache, positions: 0 ..< 13)  // pinned [0, 1], ring holds 7 ..< 13

        let trimmed = cache.trim(100)

        #expect(trimmed == 6, "the pinned prefix must bound the cut")
        #expect(cache.offset == 7)
        let view = try #require(cache.logicalView(tail: 8))
        #expect(
            encodedPositions(view.0) == [0, 1], "the pinned prefix must survive a maximal trim")
    }

    @Test func testRotatingSingleTokenRegrowthAfterWrapTrimPresentsOnlyLiveRows() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)
        cache.trim(3)  // holds 12 ..< 17

        // The buffer regrows from 5 rows; the presentation must never include the
        // freshly allocated (dead) rows.
        let (k, v) = positionedKV(17 ..< 18)
        let presented = cache.update(keys: k, values: v)
        #expect(encodedPositions(presented.0) == Array(12 ..< 18))
        #expect(cache.offset == 18)

        // Refill through the rotation boundary and verify chronology survives re-wrapping.
        fillOneAtATime(cache, positions: 18 ..< 25)
        #expect(cache.offset == 25)
        let view = try #require(cache.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(17 ..< 25))
    }

    @Test func testRotatingMultiTokenWriteAfterWrapTrimStaysChronological() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)
        cache.trim(3)  // holds 12 ..< 17

        // The speculative verify shape: a multi-token write straight after a rewind.
        let (k, v) = positionedKV(17 ..< 21)
        let presented = cache.update(keys: k, values: v)
        #expect(encodedPositions(presented.0) == Array(12 ..< 21))
        #expect(cache.offset == 21)

        fillOneAtATime(cache, positions: 21 ..< 24)
        let view = try #require(cache.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(16 ..< 24))
    }

    @Test func testRotatingRepeatedTrimAfterWrapTakesTemporalPath() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        #expect(cache.trim(2) == 2)  // ring path: holds 12 ..< 18
        #expect(cache.trim(2) == 2)  // temporal path: holds 12 ..< 16

        #expect(cache.offset == 16)
        let view = try #require(cache.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(12 ..< 16))
    }

    @Test func testRotatingWrapTrimSurvivesCopyAndMetaStateRoundTrip() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        let copied = try #require(cache.copy() as? RotatingKVCache)
        #expect(copied.trim(3) == 3)
        let view = try #require(copied.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(12 ..< 17))
        #expect(cache.offset == 20, "trimming the copy must not touch the original")
    }

    @Test func testRotatingLegacyMetaStateDerivesRingLayout() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)

        // A cache saved before the wrapped flag existed has 6 metaState values; the
        // ring layout must be derived, not assumed away.
        let legacyMetaState = Array(cache.metaState.dropLast())
        #expect(legacyMetaState.count == 6)

        let restored = RotatingKVCache(maxSize: 8, keep: 0)
        restored.state = cache.state.map { $0[.ellipsis] }
        restored.metaState = legacyMetaState

        let view = try #require(restored.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(12 ..< 20), "legacy restore lost the ring layout")
        #expect(restored.trim(3) == 3)
        let trimmedView = try #require(restored.logicalView(tail: 8))
        #expect(encodedPositions(trimmedView.0) == Array(12 ..< 17))
    }

    @Test(arguments: [5, 6, 7])
    func testRotatingRestoredTrimAtRingBoundary(metadataCount: Int) throws {
        let source = RotatingKVCache(maxSize: 8)
        fillOneAtATime(source, positions: 0 ..< 16)

        let restored = RotatingKVCache(maxSize: 8)
        restored.state = source.state.map { $0[.ellipsis] }
        restored.metaState = Array(source.metaState.prefix(metadataCount))

        #expect(restored.trim(3) == 3)
        #expect(restored.offset == 13)
        let view = try #require(restored.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(8 ..< 13))
        #expect(encodedPositions(view.1) == Array(8 ..< 13).map { -$0 })
        #expect(restored.state.allSatisfy { $0.dim(2) == 5 })
    }

    @Test(arguments: [5, 6, 7])
    func testRotatingRestoredTrimKeepsKeysAndValuesAligned(metadataCount: Int) throws {
        let source = RotatingKVCache(maxSize: 8)
        fillOneAtATime(source, positions: 0 ..< 20)

        let restored = RotatingKVCache(maxSize: 8)
        restored.state = source.state.map { $0[.ellipsis] }
        restored.metaState = Array(source.metaState.prefix(metadataCount))

        // The shortened key buffer ends before the old write index. Its new shape
        // must not change how the value buffer is ordered during the same trim.
        #expect(restored.trim(5) == 5)
        #expect(restored.offset == 15)
        let view = try #require(restored.logicalView(tail: 8))
        #expect(encodedPositions(view.0) == Array(12 ..< 15))
        #expect(encodedPositions(view.1) == Array(12 ..< 15).map { -$0 })
    }

    private func expectRotatingContents(
        _ cache: RotatingKVCache, _ positions: [Int],
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let view = try #require(cache.logicalView(tail: Int.max), sourceLocation: sourceLocation)
        #expect(view.0.dim(2) == positions.count, sourceLocation: sourceLocation)
        #expect(view.1.dim(2) == positions.count, sourceLocation: sourceLocation)
        #expect(
            cache.state.allSatisfy { $0.dim(2) == positions.count }, sourceLocation: sourceLocation)
        // Empty MLX arrays need no host readback.
        if !positions.isEmpty {
            #expect(encodedPositions(view.0) == positions, sourceLocation: sourceLocation)
            #expect(
                encodedPositions(view.1) == positions.map { -$0 }, sourceLocation: sourceLocation)
        }
    }

    @Test(arguments: [5, 6, 7], [false, true])
    func testRotatingRestorationAcceptsEitherSetterOrder(
        metadataCount: Int, metadataFirst: Bool
    ) throws {
        for count in [3, 8, 9, 16, 20] {
            for prefill in [false, true] {
                let source = RotatingKVCache(maxSize: 8, step: 4)
                if prefill {
                    let (k, v) = positionedKV(0 ..< count)
                    _ = source.update(keys: k, values: v)
                } else {
                    fillOneAtATime(source, positions: 0 ..< count)
                }
                let metadata = Array(source.metaState.prefix(metadataCount))
                let arrays = source.state.map { $0[.ellipsis] }
                // The saved capacity must replace the constructor's capacity before inference.
                let restored = RotatingKVCache(maxSize: 1)
                if metadataFirst {
                    restored.metaState = metadata
                    restored.state = arrays
                } else {
                    restored.state = arrays
                    restored.metaState = metadata
                }

                let start = prefill ? 0 : max(0, count - 8)
                try expectRotatingContents(restored, Array(start ..< count))
                #expect(restored.trim(2) == 2)
                #expect(restored.offset == count - 2)
                try expectRotatingContents(restored, Array(start ..< (count - 2)))
            }
        }
    }

    @Test(arguments: [5, 6, 7], [false, true])
    func testRotatingRestoredShortChronologicalBufferCanGrow(
        metadataCount: Int, metadataFirst: Bool
    ) throws {
        let source = RotatingKVCache(maxSize: 8)
        fillOneAtATime(source, positions: 0 ..< 20)
        // Legacy updateConcat could leave maxSize - 1 chronological rows when given
        // an empty append. idx < maxSize && offset > idx cannot identify its layout.
        let empty = positionedKV(20 ..< 20)
        _ = source.update(keys: empty.0, values: empty.1)
        try expectRotatingContents(source, Array(13 ..< 20))

        let restored = RotatingKVCache(maxSize: 8)
        let metadata = Array(source.metaState.prefix(metadataCount))
        let arrays = source.state.map { $0[.ellipsis] }
        if metadataFirst {
            restored.metaState = metadata
            restored.state = arrays
        } else {
            restored.state = arrays
            restored.metaState = metadata
        }
        #expect(restored.metaState.last == "false")
        fillOneAtATime(restored, positions: 20 ..< 21)
        try expectRotatingContents(restored, Array(13 ..< 21))
        #expect(restored.trim(3) == 3)
        try expectRotatingContents(restored, Array(13 ..< 18))
    }

    @Test(arguments: [5, 6, 7], [13, 14, 20])
    func testRotatingRestoredTrimPreservesPinnedPrefix(metadataCount: Int, count: Int) throws {
        let source = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(source, positions: 0 ..< count)

        for firstTrim in [3, 100] {
            let restored = RotatingKVCache(maxSize: 8)
            restored.state = source.state.map { $0[.ellipsis] }
            restored.metaState = Array(source.metaState.prefix(metadataCount))
            let removed = min(firstTrim, 6)
            #expect(restored.trim(firstTrim) == removed)
            try expectRotatingContents(
                restored, [0, 1] + Array((count - 6) ..< (count - removed)))
            // The second trim operates on temporal storage, even if the first used a ring.
            #expect(restored.trim(100) == 6 - removed)
            #expect(restored.trim(1) == 0)
            #expect(restored.offset == count - 6)
            try expectRotatingContents(restored, [0, 1])

            let next = restored.offset
            fillOneAtATime(restored, positions: next ..< (next + 8))
            try expectRotatingContents(restored, [0, 1] + Array((next + 2) ..< (next + 8)))
        }
        try expectRotatingContents(source, [0, 1] + Array((count - 6) ..< count))
    }

    @Test(arguments: [1, 2, 5, 8])
    func testRotatingTrimBeforeEvictionCanRewindThroughPrefix(count: Int) throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 2)
        fillOneAtATime(cache, positions: 0 ..< count)
        let metadata = cache.metaState
        #expect(cache.trim(0) == 0)
        #expect(cache.trim(-1) == 0)
        #expect(cache.metaState == metadata)
        #expect(cache.trim(100) == count)
        #expect(cache.offset == 0)
        try expectRotatingContents(cache, [])
        fillOneAtATime(cache, positions: 0 ..< 3)
        try expectRotatingContents(cache, [0, 1, 2])
    }

    @Test(arguments: [0, 2], [1, 3])
    func testRotatingTrimOversizedPrefillThenResume(keep: Int, nextCount: Int) throws {
        let cache = RotatingKVCache(maxSize: 8, keep: keep, step: 4)
        fillOneAtATime(cache, positions: 0 ..< 20)
        let (k, v) = positionedKV(20 ..< 23)
        _ = cache.update(keys: k, values: v)  // ten chronological rows
        #expect(cache.trim(5) == 5)
        #expect(cache.offset == 18)
        let prefix = Array(0 ..< keep)
        try expectRotatingContents(cache, prefix + Array((13 + keep) ..< 18))

        let mask = cache.makeMask(n: nextCount, windowSize: 8, returnArray: true)
        let next = positionedKV(18 ..< (18 + nextCount))
        let presented = cache.update(keys: next.0, values: next.1)
        let expected = prefix + Array((13 + keep) ..< (18 + nextCount))
        #expect(encodedPositions(presented.0) == expected)
        #expect(encodedPositions(presented.1) == expected.map { -$0 })
        if case .array(let array) = mask {
            #expect(array.dim(-1) == presented.0.dim(2))
        }
        fillOneAtATime(cache, positions: (18 + nextCount) ..< 30)
        try expectRotatingContents(cache, prefix + Array((22 + keep) ..< 30))
    }

    @Test(arguments: [5, 6, 7])
    func testRotatingTrimSurvivesPromptCachePersistenceAndCopy(metadataCount: Int) throws {
        let source = RotatingKVCache(maxSize: 8)
        fillOneAtATime(source, positions: 0 ..< 16)
        let url = tempURL()
        let legacyURL = tempURL()
        let roundTripURL = tempURL()
        defer {
            for file in [url, legacyURL, roundTripURL] {
                try? FileManager.default.removeItem(at: file)
            }
        }
        try savePromptCache(url: url, cache: [source])
        // Exercise the real file loader with each historical metadata format.
        let (arrays, savedMetadata) = try loadArraysAndMetadata(url: url)
        var metadata = savedMetadata
        for index in metadataCount ..< 7 {
            metadata.removeValue(forKey: "0.0.\(index)")
        }
        // MLX loads lazily, so keep the source files intact while their arrays are live.
        try save(arrays: arrays, metadata: metadata, url: legacyURL)
        let (loaded, _) = try loadPromptCache(url: legacyURL)
        let restored = try #require(loaded.first as? RotatingKVCache)
        #expect(restored.trim(3) == 3)
        try expectRotatingContents(restored, Array(8 ..< 13))

        // A post-trim cache has more history than live rows; its explicit false flag
        // must survive serialization instead of being inferred from those counters.
        try savePromptCache(url: roundTripURL, cache: [restored])
        let (reloaded, _) = try loadPromptCache(url: roundTripURL)
        let roundTrip = try #require(reloaded.first as? RotatingKVCache)
        let copied = try #require(roundTrip.copy() as? RotatingKVCache)
        #expect(copied.trim(2) == 2)
        fillOneAtATime(copied, positions: 11 ..< 20)
        try expectRotatingContents(copied, Array(12 ..< 20))
        try expectRotatingContents(roundTrip, Array(8 ..< 13))
        try expectRotatingContents(restored, Array(8 ..< 13))
        try expectRotatingContents(source, Array(8 ..< 16))
        #expect(roundTrip.offset == 13)
        #expect(source.offset == 16)
    }

    @Test(arguments: [5, 6, 7], [1, 3])
    func testRotatingRestoredTrimAttentionMatchesSurvivingContext(
        metadataCount: Int, queryCount: Int
    ) throws {
        let keys = deterministicTensor(shape: [1, 2, 20, 4], salt: 1).asType(.float32)
        let values = deterministicTensor(shape: [1, 2, 20, 4], salt: 2).asType(.float32)
        let queries = deterministicTensor(shape: [1, 2, queryCount, 4], salt: 3).asType(.float32)
        let source = RotatingKVCache(maxSize: 8)
        for p in 0 ..< 20 {
            _ = source.update(
                keys: keys[.ellipsis, p ..< (p + 1), 0...],
                values: values[.ellipsis, p ..< (p + 1), 0...])
        }
        let restored = RotatingKVCache(maxSize: 8)
        restored.state = source.state.map { $0[.ellipsis] }
        restored.metaState = Array(source.metaState.prefix(metadataCount))
        #expect(restored.trim(5) == 5)  // only positions 12, 13, 14 survive
        let mask = restored.makeMask(n: queryCount, windowSize: 4, returnArray: false)
        let (cachedKeys, cachedValues) = restored.update(
            keys: keys[.ellipsis, 15 ..< (15 + queryCount), 0...],
            values: values[.ellipsis, 15 ..< (15 + queryCount), 0...])
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedKeys, values: cachedValues, scale: 0.5, mask: mask)
        let reference = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys[.ellipsis, 12 ..< (15 + queryCount), 0...],
            values: values[.ellipsis, 12 ..< (15 + queryCount), 0...],
            scale: 0.5,
            mask: .array(createCausalMask(n: queryCount, offset: 3, windowSize: 4)))
        #expect(allClose(output, reference, rtol: 1e-5, atol: 1e-5).item(Bool.self))
    }

    @Test func testRotatingSingleTokenMaskAfterWrapTrimMatchesEquivalentFreshCache() throws {
        // After a wrapped trim the cache holds 5 live rows; the sliding-window mask for
        // the next single-token step must match a fresh cache holding the same rows.
        let windowSize = 4

        let trimmedCache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(trimmedCache, positions: 0 ..< 20)
        trimmedCache.trim(3)  // 5 live rows

        let freshCache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(freshCache, positions: 0 ..< 5)  // 5 live rows

        let trimmedMask = trimmedCache.makeMask(n: 1, windowSize: windowSize, returnArray: false)
        let freshMask = freshCache.makeMask(n: 1, windowSize: windowSize, returnArray: false)

        guard case .array(let trimmedArray) = trimmedMask, case .array(let freshArray) = freshMask
        else {
            Issue.record("expected array masks, got \(trimmedMask) and \(freshMask)")
            return
        }
        #expect(trimmedArray.shape == freshArray.shape)
        #expect((trimmedArray .== freshArray).all().item(Bool.self))
    }

    @Test func testRotatingMultiTokenMaskWidthMatchesPresentationAfterWrapTrim() throws {
        let cache = RotatingKVCache(maxSize: 8, keep: 0)
        fillOneAtATime(cache, positions: 0 ..< 20)
        cache.trim(3)  // 5 live rows

        // Models build the mask before the write; its key width must equal the rows the
        // write presents, or attention shapes diverge.
        let mask = cache.makeMask(n: 3, windowSize: 4, returnArray: true)
        let (k, v) = positionedKV(17 ..< 20)
        let presented = cache.update(keys: k, values: v)

        guard case .array(let maskArray) = mask else {
            Issue.record("expected an array mask, got \(mask)")
            return
        }
        #expect(maskArray.dim(-1) == presented.0.dim(2))
    }
}
