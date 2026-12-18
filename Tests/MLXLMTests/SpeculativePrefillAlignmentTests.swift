// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// The draft must propose from the position the main model verifies first, whichever of the two
/// samples a token while it reads the prompt.
@Suite(.serialized)
struct SpeculativePrefillAlignmentTests {

    @Test
    func `Draft reads the token the main model sampled during prefill`() throws {
        try expectAligned(main: TransitionModel(prefill: .logits), draft: TransitionModel())
    }

    @Test
    func `Draft reads the main model's first token, not its own guess`() throws {
        try expectAligned(
            main: TransitionModel(prefill: .logits),
            draft: TransitionModel(prefill: .logits, missesFirstToken: true))
    }

    @Test
    func `Draft reads the rest of its prompt when generation stops on the first token`() throws {
        let main = TransitionModel(prefill: .logits)
        let draft = TransitionModel()
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([7, 3, 5])),
            mainModel: main,
            draftModel: draft,
            mainCache: try main.newCache(parameters: nil),
            draftCache: try draft.newCache(parameters: nil),
            parameters: GenerateParameters(maxTokens: 1, temperature: 0),
            numDraftTokens: 3
        )
        while iterator.next() != nil {}
        iterator.finalizeGeneration()

        #expect(
            iterator.draftCacheStorage.processedTokenCount
                == iterator.mainCacheStorage.processedTokenCount)
    }

    @Test
    func `Draft that sampled during prefill steps back to the main model's position`() throws {
        try expectAligned(main: TransitionModel(), draft: TransitionModel(prefill: .logits))
    }

    @Test
    func `Draft reads the sampled token after a prompt with a batch axis`() throws {
        try expectAligned(
            main: TransitionModel(prefill: .logits), draft: TransitionModel(), batched: true)
    }

    @Test
    func `Draft without a cache that sampled during prefill keeps speculating`() throws {
        try expectAligned(
            main: TransitionModel(), draft: TransitionModel(prefill: .logits, keepsCache: false))
    }

    @Test
    func `Draft that cannot step back to the main model's position stops speculating`() throws {
        // The draft's window is narrower than the prompt, so its cache cannot rewind after prefill.
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([7, 3, 5])),
            mainModel: TransitionModel(),
            draftModel: TransitionModel(prefill: .logits),
            mainCache: [KVCacheSimple()],
            draftCache: [RotatingKVCache(maxSize: 2)],
            parameters: GenerateParameters(maxTokens: 6, temperature: 0),
            numDraftTokens: 3
        )

        var generated = [Int]()
        while let token = iterator.next() {
            generated.append(token)
        }

        #expect(generated == TransitionModel.tokens(after: 5, count: 6))
        #expect(iterator.passthroughReason != nil)
    }

    @Test
    func `Draft is not run when no draft tokens are asked for`() throws {
        let draftCache = [KVCacheSimple()]
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([7, 3, 5])),
            mainModel: TransitionModel(),
            draftModel: TransitionModel(prefill: .logits),
            mainCache: [KVCacheSimple()],
            draftCache: draftCache,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0),
            numDraftTokens: 0
        )

        var generated = [Int]()
        while let token = iterator.next() {
            generated.append(token)
        }

        #expect(generated == TransitionModel.tokens(after: 5, count: 4))
        #expect(draftCache.first?.offset == 0)
    }

    @Test
    func `A warm main cache decodes without draft tokens beside a cold draft cache`() throws {
        let mainCache = [KVCacheSimple()]
        var first = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([7, 3, 5])),
            mainModel: TransitionModel(),
            draftModel: TransitionModel(prefill: .logits),
            mainCache: mainCache,
            draftCache: [KVCacheSimple()],
            parameters: GenerateParameters(maxTokens: 2, temperature: 0),
            numDraftTokens: 0
        )
        while first.next() != nil {}
        #expect(mainCache.first?.offset ?? 0 > 0)

        var second = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([9])),
            mainModel: TransitionModel(),
            draftModel: TransitionModel(prefill: .logits),
            mainCache: mainCache,
            draftCache: [KVCacheSimple()],
            parameters: GenerateParameters(maxTokens: 3, temperature: 0),
            numDraftTokens: 0
        )
        var generated = [Int]()
        while let token = second.next() {
            generated.append(token)
        }

        #expect(generated == TransitionModel.tokens(after: 9, count: 3))
    }

    @Test
    func `Plain decoding reads only the last position's logits`() throws {
        let main = TransitionModel()
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray([7, 3, 5])),
            mainModel: main,
            draftModel: TransitionModel(),
            mainCache: [KVCacheSimple()],
            draftCache: [KVCacheSimple()],
            parameters: GenerateParameters(maxTokens: 3, temperature: 0),
            numDraftTokens: 0
        )
        while iterator.next() != nil {}
        #expect(main.nextTokenLogitsCalls == 3)
    }

    @Test
    func `Plain decoding keeps a prompt's batch axis`() throws {
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(text: .init(tokens: MLXArray([7, 3, 5]).reshaped(1, 3))),
            mainModel: TransitionModel(),
            draftModel: TransitionModel(),
            mainCache: [KVCacheSimple()],
            draftCache: [KVCacheSimple()],
            parameters: GenerateParameters(maxTokens: 3, temperature: 0),
            numDraftTokens: 0
        )
        var generated = [Int]()
        while let token = iterator.next() {
            generated.append(token)
        }
        #expect(generated == TransitionModel.tokens(after: 5, count: 3))
    }

    @Test
    func `Draft keeps the prompt's mask when it reads the sampled token`() throws {
        let draft = TransitionModel()
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(
                text: .init(
                    tokens: MLXArray([1, 3, 5]).reshaped(1, 3),
                    mask: MLXArray([0, 1, 1]).reshaped(1, 3))),
            mainModel: TransitionModel(prefill: .logits),
            draftModel: draft,
            mainCache: [KVCacheSimple()],
            draftCache: [KVCacheSimple()],
            parameters: GenerateParameters(maxTokens: 2, temperature: 0),
            numDraftTokens: 2
        )
        while iterator.next() != nil {}
        let mask = try #require(draft.masks.first ?? nil)
        #expect(mask.asArray(Int32.self) == [1, 1])
    }

    /// Runs a generation where both models compute the same transitions, so every draft must be
    /// accepted and, when the draft keeps a cache, both caches must end at the same position.
    private func expectAligned(
        main: TransitionModel, draft: TransitionModel, batched: Bool = false
    ) throws {
        let prompt = [7, 3, 5]
        let maxTokens = 10
        let mainCache = try main.newCache(parameters: nil)
        let draftCache = try draft.newCache(parameters: nil)
        let tokens = MLXArray(prompt)
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: batched ? tokens[.newAxis] : tokens),
            mainModel: main,
            draftModel: draft,
            mainCache: mainCache,
            draftCache: draftCache,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
            numDraftTokens: 3
        )

        var generated = [Int]()
        while let token = iterator.next() {
            generated.append(token)
        }
        iterator.finalizeGeneration()

        #expect(
            generated == TransitionModel.tokens(after: prompt[prompt.count - 1], count: maxTokens))
        #expect(iterator.passthroughReason == nil)

        let telemetry = try #require(iterator.speculativeDecodingTelemetry)
        #expect(telemetry.draftTokenCount > 0)
        #expect(telemetry.acceptedDraftTokenCount == telemetry.draftTokenCount)

        if !draftCache.isEmpty {
            #expect(
                iterator.draftCacheStorage.processedTokenCount
                    == iterator.mainCacheStorage.processedTokenCount)
            #expect(draftCache.first?.offset == mainCache.first?.offset)
        }
    }
}

/// A causal model whose next token depends only on the current one. It keeps one row per token
/// in its cache, so a test can see how far it has read.
private final class TransitionModel: Module, LanguageModel, KVCacheDimensionProvider {
    enum Prefill {
        /// Reads all but the last prompt token, as text models do.
        case tokens
        /// Reads the whole prompt and returns the logits of the next token, as vision models do.
        case logits
    }

    static let vocabularySize = 100

    static func next(after token: Int) -> Int {
        (token * 31 + 7) % vocabularySize
    }

    /// The `count` tokens greedy decoding produces after `token`.
    static func tokens(after token: Int, count: Int) -> [Int] {
        var tokens = [Int]()
        var last = token
        for _ in 0 ..< count {
            last = next(after: last)
            tokens.append(last)
        }
        return tokens
    }

    let prefill: Prefill
    let missesFirstToken: Bool
    let keepsCache: Bool
    var kvHeads: [Int] { keepsCache ? [1] : [] }
    var kvCacheStart: KVCacheStart { .deferred }

    /// How often the iterator asked for the last position's logits only.
    private(set) var nextTokenLogitsCalls = 0
    /// The mask of each call that read tokens, in order.
    private(set) var masks: [MLXArray?] = []

    init(prefill: Prefill = .tokens, missesFirstToken: Bool = false, keepsCache: Bool = true) {
        self.prefill = prefill
        self.missesFirstToken = missesFirstToken
        self.keepsCache = keepsCache
        super.init()
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill _: PrefillParameters
    ) throws -> PrepareResult {
        let text = input.text
        let count = text.tokens.dim(-1)
        let rows = text.tokens.ndim == 1 ? text.tokens[.newAxis] : text.tokens
        switch prefill {
        case .tokens:
            if count > 1 {
                _ = self(rows[0..., ..<(count - 1)], cache: cache)
            }
            // Keeps the prompt's shape, as text models do.
            return .tokens(text[.ellipsis, (count - 1)...])
        case .logits:
            // One token at a time, so a narrow rotating cache wraps as it does while decoding.
            var logits = MLXArray.zeros([1, 1, Self.vocabularySize])
            for position in 0 ..< count {
                logits = self(rows[0..., position ..< (position + 1)], cache: cache)
            }
            if missesFirstToken {
                logits = roll(logits, shift: 1, axis: -1)
            }
            return .logits(LMOutput(logits: logits))
        }
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        masks.append(input.mask)
        return LMOutput(logits: self(input.tokens, cache: cache))
    }

    func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        nextTokenLogitsCalls += 1
        return self(input, cache: cache, state: state)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        precondition(inputs.ndim == 2, "Expected tokens shaped [batch, length]")
        let tokens = inputs.asArray(Int.self)
        if let cache, let first = cache.first {
            let rows = MLXArray.zeros([1, 1, tokens.count, 1])
            _ = first.update(keys: rows, values: rows)
        }
        let vocabularySize = Self.vocabularySize
        var logits = [Float](repeating: -100, count: tokens.count * vocabularySize)
        for (position, token) in tokens.enumerated() {
            logits[position * vocabularySize + Self.next(after: token)] = 100
        }
        return MLXArray(logits, [1, tokens.count, vocabularySize])
    }
}
