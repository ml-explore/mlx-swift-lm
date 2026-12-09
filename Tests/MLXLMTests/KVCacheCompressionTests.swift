// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import Testing

@testable import MLXLMCommon

@Suite struct PrefillCacheCompressionTests {

    private func qwen3() throws -> Qwen3Model {
        Qwen3Model(
            try JSONDecoder().decode(
                Qwen3Configuration.self,
                from: Data(
                    """
                    {
                        "hidden_size": 64, "num_hidden_layers": 6, "intermediate_size": 64,
                        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                        "rms_norm_eps": 1e-6, "vocab_size": 32, "rope_theta": 10000.0,
                        "tie_word_embeddings": true
                    }
                    """.utf8)))
    }

    private let prompt = MLXArray((0 ..< 300).map { Int32($0 * 7 % 32) })

    private func parameters(
        _ strategy: KVCacheConfiguration.Strategy,
        _ compression: PrefillParameters.CacheCompression
    ) -> GenerateParameters {
        var parameters = GenerateParameters(
            kvCache: KVCacheConfiguration(strategy: strategy), temperature: 0)
        parameters.prefill.cacheCompression = compression
        return parameters
    }

    private func same(_ a: [KVCache], _ b: [KVCache]) -> Bool {
        let (a, b) = (a.flatMap { $0.innerState() }, b.flatMap { $0.innerState() })
        return a.count == b.count && zip(a, b).allSatisfy { arrayEqual($0, $1).item(Bool.self) }
    }

    private func isCompressed(_ cache: [KVCache]) -> Bool {
        KVCacheTree.leaves(in: cache).allSatisfy { $0.isCompressed }
    }

    @Test func whilePrefillingCompressesRightAfterTheStart() throws {
        let model = try qwen3()
        let strategy = KVCacheConfiguration.Strategy.affine(
            try .init(bits: 4, compressionStart: 100))

        let iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model,
            parameters: parameters(strategy, .whilePrefilling))

        // The same prompt in two generations, the first ending right after the start.
        let after = parameters(strategy, .afterPrefill)
        let head = try TokenIterator(
            input: LMInput(tokens: prompt[..<101]), model: model, parameters: after)
        let rest = try TokenIterator(
            input: LMInput(tokens: prompt[101...]), model: model, cache: head.cache,
            parameters: after)

        let whole = try TokenIterator(
            input: LMInput(tokens: prompt), model: model, parameters: after)

        #expect(isCompressed(iterator.cache))
        #expect(same(iterator.cache, rest.cache))
        #expect(!same(iterator.cache, whole.cache))
    }

    @Test func promptsThatCannotStopCompressAfterThePrefill() throws {
        let model = try qwen3()
        let strategy = KVCacheConfiguration.Strategy.affine(
            try .init(bits: 4, compressionStart: 100))
        func cache(_ compression: PrefillParameters.CacheCompression) throws -> [KVCache] {
            var parameters = parameters(strategy, compression)
            parameters.prefill.chunking = .remainder
            return try TokenIterator(
                input: LMInput(tokens: prompt), model: model, parameters: parameters
            ).cache
        }
        #expect(same(try cache(.whilePrefilling), try cache(.afterPrefill)))

        let whilePrefilling = parameters(strategy, .whilePrefilling)
        let plan = try whilePrefilling.kvCachePlan()
        let empty = try model.newCache(parameters: whilePrefilling)
        func split(_ input: LMInput, after processed: Int) -> Int? {
            plan.compressionSplit(of: input, after: processed, cache: empty, prefill: .init())
        }
        #expect(split(LMInput(tokens: prompt), after: 0) == 101)
        #expect(split(LMInput(tokens: prompt), after: 101) == nil)
        #expect(split(LMInput(tokens: prompt[..<101]), after: 0) == nil)
        #expect(split(LMInput(tokens: prompt, mask: MLXArray.ones([300])), after: 0) == nil)
    }

    @Test func cachesThatStartCompressedDoNotStop() throws {
        let model = try qwen3()
        let parameters = parameters(.affine(try .init(bits: 4)), .whilePrefilling)
        let cache = try model.newCache(parameters: parameters)
        #expect(isCompressed(cache))
        #expect(
            try parameters.kvCachePlan().compressionSplit(
                of: LMInput(tokens: prompt), after: 0, cache: cache, prefill: .init()) == nil)
    }

    @Test func anUnreachableStartDoesNotStop() throws {
        let model = try qwen3()
        for start in [Int.max, Int.max - 1] {
            let parameters = parameters(
                .affine(try .init(bits: 4, compressionStart: start)), .whilePrefilling)
            #expect(
                try parameters.kvCachePlan().compressionSplit(
                    of: LMInput(tokens: prompt), after: 0,
                    cache: try model.newCache(parameters: parameters), prefill: .init()) == nil)
            _ = try TokenIterator(
                input: LMInput(tokens: prompt), model: model, parameters: parameters)
        }
    }

    @Test func onlyAffineCachesCompressWhilePrefilling() throws {
        let strategies: [KVCacheConfiguration.Strategy] = [
            .turboQuant(.qualityFirst), .varianceNormalized(.balanced), .fullPrecision,
        ]
        for strategy in strategies {
            let parameters = parameters(strategy, .whilePrefilling)
            #expect(
                try parameters.kvCachePlan().compressionSplit(
                    of: LMInput(tokens: prompt), after: 0,
                    cache: try qwen3().newCache(parameters: parameters), prefill: .init()) == nil)
        }
    }

    @Test func speculativeDecodingCompressesBothModelsWhilePrefilling() throws {
        let main = try qwen3()
        let draft = try qwen3()
        let strategy = KVCacheConfiguration.Strategy.affine(
            try .init(bits: 4, compressionStart: 100))
        // A short prompt reaches the main model in the first verify pass.
        func caches(_ compression: PrefillParameters.CacheCompression) throws
            -> SpeculativeTokenIterator
        {
            var iterator = try SpeculativeTokenIterator(
                input: LMInput(tokens: prompt), mainModel: main, draftModel: draft,
                parameters: parameters(strategy, compression), numDraftTokens: 2)
            _ = iterator.next()
            return iterator
        }
        let whilePrefilling = try caches(.whilePrefilling)
        let after = try caches(.afterPrefill)
        #expect(isCompressed(whilePrefilling.mainCache))
        #expect(isCompressed(whilePrefilling.draftCache))
        #expect(!same(whilePrefilling.mainCache, after.mainCache))
        #expect(!same(whilePrefilling.draftCache, after.draftCache))
    }
}

@Suite struct KVCacheConversionTests {

    /// Records whether the layer before it was freed when it converts.
    private final class ObservedLayer: KVCacheSimple {
        weak var previous: KVCacheSimple?
        var previousWasFreed: Bool?

        override func toQuantized(groupSize: Int = 64, bits: Int = 4) throws -> QuantizedKVCache {
            previousWasFreed = previous == nil
            return try super.toQuantized(groupSize: groupSize, bits: bits)
        }
    }

    private func layer() -> ObservedLayer {
        let layer = ObservedLayer()
        _ = layer.update(
            keys: MLXRandom.normal([1, 2, 16, 64]), values: MLXRandom.normal([1, 2, 16, 64]))
        eval(layer.innerState())
        return layer
    }

    // With two layers TurboQuant protects both, so both convert through `toQuantized`.
    @Test(arguments: [
        KVCacheConfiguration.Strategy.affine(try! .init(bits: 4)),
        .turboQuant(try! .init(keyPrecision: .fourBit, valuePrecision: .twoBit)),
    ])
    func eachLayerIsFreedBeforeTheNextConverts(_ strategy: KVCacheConfiguration.Strategy)
        throws
    {
        let second = layer()
        let storage = KVCacheStorage(
            [layer(), second],
            plan: KVCachePlan(configuration: KVCacheConfiguration(strategy: strategy)))
        second.previous = storage.cache[0] as? KVCacheSimple
        try storage.plan.applyAndValidate(to: storage)
        #expect(second.previousWasFreed == true)
        #expect(KVCacheTree.leaves(in: storage.cache).allSatisfy { $0.isCompressed })
    }
}
