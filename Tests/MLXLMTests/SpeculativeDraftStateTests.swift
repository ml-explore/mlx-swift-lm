// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// A draft whose positions depend on its own state, as the Qwen vision models' M-RoPE anchor
/// does, must get that state back on every call once its cache is warm.
@Suite(.serialized)
struct SpeculativeDraftStateTests {

    @Test
    func `Draft state is carried across rounds`() throws {
        let main = StatefulTransitionModel()
        let draft = StatefulTransitionModel()
        let prompt = [7, 3, 5]
        let maxTokens = 12
        var iterator = try SpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)[.newAxis]),
            mainModel: main,
            draftModel: draft,
            mainCache: try main.newCache(parameters: nil),
            draftCache: try draft.newCache(parameters: nil),
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
            numDraftTokens: 3
        )

        var generated = [Int]()
        while let token = iterator.next() {
            generated.append(token)
        }
        iterator.finalizeGeneration()

        var expected = [Int]()
        var last = prompt[prompt.count - 1]
        for _ in 0 ..< maxTokens {
            last = StatefulTransitionModel.next(after: last)
            expected.append(last)
        }
        #expect(generated == expected)
        #expect(draft.callsWithoutState == 0)
        #expect(main.callsWithoutState == 0)
    }
}

/// A causal model whose next token depends only on the current one. It reads the whole prompt in
/// `prepare` and returns its state with every output; a call on a warm cache without that state
/// is counted, where a vision model would place its tokens at the wrong positions.
private final class StatefulTransitionModel: Module, LanguageModel, KVCacheDimensionProvider {
    static let vocabularySize = 100
    static let anchor = LMOutput.Key<Int>("test.anchor")

    static func next(after token: Int) -> Int {
        (token * 31 + 7) % vocabularySize
    }

    var callsWithoutState = 0
    var kvHeads: [Int] { [1] }
    var kvCacheStart: KVCacheStart { .deferred }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill _: PrefillParameters
    ) throws -> PrepareResult {
        let output = self(input.text, cache: cache, state: state)
        return .logits(LMOutput(logits: output.logits[0..., (-1)..., 0...], state: output.state))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        if (cache?.first?.offset ?? 0) > 0, state?[Self.anchor] == nil {
            callsWithoutState += 1
        }
        var state = state ?? LMOutput.State()
        state[Self.anchor] = 0
        return LMOutput(logits: self(input.tokens, cache: cache), state: state)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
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
