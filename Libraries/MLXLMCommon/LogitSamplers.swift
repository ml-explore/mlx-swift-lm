// Copyright © 2026 Apple Inc.

import Foundation
import MLX

// Logit bias, DRY, XTC and top-n-sigma as logit processors, added through `GenerationComponents`.

/// Adds a bias to the logits of chosen tokens.
///
/// A positive bias makes a token more likely and `-.infinity` bans it. Biases of `+inf` and NaN
/// are ignored. The processor returns Float32 logits, so a large bias doesn't overflow float16.
public struct LogitBiasProcessor: LogitProcessor {
    let tokenIDs: [Int32]
    let tokenIndices: MLXArray
    let biases: MLXArray

    /// Creates a processor from a map of token ids to biases.
    ///
    /// Returns `nil` if `bias` has no valid token id.
    public init?(_ bias: [Int: Float]) {
        let entries = Self.validEntries(bias)
        guard !entries.isEmpty else { return nil }
        self.init(entries: entries)
    }

    init(entries: [(id: Int32, bias: Float)]) {
        tokenIDs = entries.map(\.id)
        tokenIndices = MLXArray(tokenIDs)
        biases = MLXArray(entries.map(\.bias))
    }

    /// The entries with a valid token id and bias, sorted by id.
    static func validEntries(_ bias: [Int: Float]) -> [(id: Int32, bias: Float)] {
        bias.compactMap { id, value in
            guard let id = Int32(exactly: id), id >= 0, value.isFinite || value == -.infinity
            else { return nil }
            return (id, value)
        }
        .sorted { $0.id < $1.id }
    }

    public mutating func prompt(_ prompt: MLXArray) {}
    public mutating func didSample(token: MLXArray) {}

    public func process(logits: MLXArray) -> MLXArray {
        let logits = logits.asType(.float32)
        let vocabularySize = Int32(logits.dim(-1))
        if let largestID = tokenIDs.last, largestID < vocabularySize {
            return logits.at[.ellipsis, tokenIndices].add(biases)
        }
        let inVocabulary = tokenIDs.indices.filter { tokenIDs[$0] < vocabularySize }
        guard !inVocabulary.isEmpty else { return logits }
        let kept = MLXArray(inVocabulary.map(Int32.init))
        return logits.at[.ellipsis, tokenIndices[kept]].add(biases[kept])
    }
}

/// Keeps the tokens whose logit is within `n` standard deviations of the largest one.
///
/// The cutoff follows the spread of the logits, so it stays useful at high temperatures.
public struct TopNSigmaProcessor: LogitProcessor, Sendable {
    let n: Float

    /// Creates a processor with the number of standard deviations to keep.
    ///
    /// Returns `nil` if `n` isn't positive.
    public init?(_ n: Float) {
        guard n > 0 else { return nil }
        self.n = n
    }

    public mutating func prompt(_ prompt: MLXArray) {}
    public mutating func didSample(token: MLXArray) {}

    public func process(logits: MLXArray) -> MLXArray {
        topNSigmaFilter([logits, MLXArray(n)])[0]
    }
}

/// An error in sampler settings.
public enum LogitSamplerError: Error, Equatable {
    /// The XTC probability isn't in `0 ... 1`.
    case invalidXTCProbability(Float)
    /// The XTC threshold isn't in `0 ... 0.5`.
    case invalidXTCThreshold(Float)
}

/// Removes the most likely tokens at random steps, making text less predictable.
///
/// With chance `probability`, the processor removes every token more likely than `threshold`
/// except the least likely of them, so one good choice always remains. Special tokens, such as
/// the end of text, are never removed. This matches `apply_xtc` in mlx-lm.
///
/// The chance is drawn on the CPU from a seeded generator, so a step that doesn't apply XTC
/// skips its work on the GPU. The processor runs before the sampler: without top-p and min-p it
/// sees the same probabilities as the mlx-lm sampler chain. Unlike mlx-lm, which skips XTC at
/// temperature 0, it also runs before greedy sampling.
public struct XTCProcessor: LogitProcessor, Sendable {
    let probability: Float
    let threshold: Float
    let specialTokens: [Int32]
    var random: RandomNumbers

    /// Creates a processor that removes the top choices at random steps.
    ///
    /// - Parameters:
    ///   - probability: The chance that a step removes the top choices, in `0 ... 1`.
    ///   - threshold: The probability a token must exceed to be a top choice, in `0 ... 0.5`.
    ///   - specialTokens: Tokens that are never removed, usually from
    ///     ``specialTokens(of:)-(ModelContext)``.
    ///   - seed: A seed for repeatable results.
    public init(
        probability: Float, threshold: Float = 0.1, specialTokens: [Int] = [], seed: UInt64? = nil
    ) throws {
        try Self.validate(probability: probability, threshold: threshold)
        self.probability = probability
        self.threshold = threshold
        self.specialTokens = specialTokens.compactMap { Int32(exactly: $0) }.filter { $0 >= 0 }
        random = RandomNumbers(seed: seed ?? UInt64.random(in: 0 ... UInt64.max))
    }

    static func validate(probability: Float, threshold: Float) throws {
        guard (0 ... 1).contains(probability) else {
            throw LogitSamplerError.invalidXTCProbability(probability)
        }
        guard (0 ... 0.5).contains(threshold) else {
            throw LogitSamplerError.invalidXTCThreshold(threshold)
        }
    }

    /// Returns the newline and end-of-text tokens, which XTC shouldn't remove.
    ///
    /// Only the tokenizer's own end-of-text token is known here. Models that stop on several
    /// tokens, such as an end-of-turn token, need the ``ModelContext`` overload.
    public static func specialTokens(of tokenizer: any Tokenizer) -> [Int] {
        tokenizer.encode(text: "\n", addSpecialTokens: false)
            + [tokenizer.eosTokenId].compactMap { $0 }
    }

    /// Returns the newline token and every token that ends generation for the model, which
    /// XTC shouldn't remove. This matches `apply_xtc`, which keeps all of the tokenizer's
    /// `eos_token_ids`.
    public static func specialTokens(of context: ModelContext) -> [Int] {
        specialTokens(of: context.tokenizer, configuration: context.configuration)
    }

    /// Returns the newline token and the tokens that end generation under `configuration`:
    /// the tokenizer's end-of-text token, `eosTokenIds` and `extraEOSTokens`.
    public static func specialTokens(
        of tokenizer: any Tokenizer, configuration: ModelConfiguration
    ) -> [Int] {
        var stopTokens = configuration.eosTokenIds
        for token in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) {
                stopTokens.insert(id)
            }
        }
        return specialTokens(of: tokenizer) + stopTokens.sorted()
    }

    public mutating func prompt(_ prompt: MLXArray) {}

    public mutating func didSample(token: MLXArray) {
        // `process(logits:)` can't mutate, so draw for the next step here.
        random.next()
    }

    public func process(logits: MLXArray) -> MLXArray {
        let rows = logits.size / Swift.max(logits.dim(-1), 1)
        let applies = random.draws(rows).map { $0 < probability }
        guard applies.contains(true) else { return logits }
        let removed = xtcMask([logits, MLXArray(threshold)])[0]
        // Image placeholders and padded vocabularies can put ids past the logits.
        let protected = specialTokens.filter { Int($0) < logits.dim(-1) }
        if !protected.isEmpty {
            removed[.ellipsis, MLXArray(protected)] = MLXArray(false)
        }
        let rowApplies = MLXArray(applies).reshaped(Array(logits.shape.dropLast()) + [1])
        return which(removed .&& rowApplies, -Float.infinity, logits)
    }

    /// A SplitMix64 generator.
    struct RandomNumbers: Sendable {
        var state: UInt64

        init(seed: UInt64) { state = seed }

        mutating func next() { state &+= 0x9E37_79B9_7F4A_7C15 }

        /// Uniform values in `0 ..< 1` for the current step, one per row.
        func draws(_ count: Int) -> [Float] {
            (0 ..< count).map { row in
                var z = state &+ UInt64(row) &* 0xD1B5_4A32_D192_ED03
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                z ^= z >> 31
                return Float(z >> 40) / Float(1 << 24)
            }
        }
    }
}

/// Penalizes tokens that would continue a repeated sequence.
///
/// When the context ends with a run of at least ``Settings/allowedLength`` tokens that also
/// appears earlier, the token that followed it there loses `multiplier * base^(length -
/// allowedLength)` from its logit, where `length` is the run so far. Sequence breakers, such as
/// a newline, end a run. With an allowed length above zero, single words are left alone.
///
/// ### Pipelining
///
/// The processor reads each sampled token back in the next call to ``process(logits:)``, when
/// the GPU has finished it, so decoding doesn't wait on a sync at every step.
public struct DRYProcessor: LogitProcessor {
    /// The settings for a DRY processor.
    public struct Settings: Sendable, Hashable, Codable {
        /// The penalty for the first token past ``allowedLength``. Zero or less turns DRY off.
        public var multiplier: Float
        /// The growth of the penalty per extra token. Values below 1 turn DRY off.
        public var base: Float
        /// The longest repeat without a penalty. Negative values count as zero.
        public var allowedLength: Int
        /// The number of recent tokens to search; a negative value searches the whole context.
        public var window: Int
        /// The strings that end a repeat.
        public var breakers: [String]

        /// Creates settings with the given penalty and defaults for the rest.
        public init(
            multiplier: Float, base: Float = 1.75, allowedLength: Int = 2, window: Int = 64,
            breakers: [String] = ["\n", ":", "\"", "*"]
        ) {
            self.multiplier = multiplier
            self.base = base
            self.allowedLength = allowedLength
            self.window = window
            self.breakers = breakers
        }

        /// Whether these settings penalize anything.
        public var isOn: Bool { multiplier > 0 && base >= 1 && window != 0 }

        private enum CodingKeys: String, CodingKey {
            case multiplier, base, allowedLength, window, breakers
        }

        /// Decodes settings, using defaults for missing values other than `multiplier`.
        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            let defaults = Settings(multiplier: 0)
            self.init(
                multiplier: try container.decode(Float.self, forKey: .multiplier),
                base: try container.decodeIfPresent(Float.self, forKey: .base) ?? defaults.base,
                allowedLength: try container.decodeIfPresent(Int.self, forKey: .allowedLength)
                    ?? defaults.allowedLength,
                window: try container.decodeIfPresent(Int.self, forKey: .window)
                    ?? defaults.window,
                breakers: try container.decodeIfPresent([String].self, forKey: .breakers)
                    ?? defaults.breakers)
        }
    }

    let settings: Settings
    let window: Int
    let breakers: BreakerLookup
    private(set) var history = History()

    /// The tokens seen so far and the sampled tokens not yet read back.
    final class History {
        var tokens: [Int]
        var unread: [MLXArray]

        init(tokens: [Int] = [], unread: [MLXArray] = []) {
            self.tokens = tokens
            self.unread = unread
        }

        /// Reads back the sampled tokens and keeps the last `window` tokens.
        func read(window: Int) {
            for token in unread where token.size > 0 {
                tokens.append(Int(token.asType(.int32).reshaped(-1)[0].item(Int32.self)))
            }
            unread = []
            if tokens.count > window {
                tokens.removeFirst(tokens.count - window)
            }
        }
    }

    /// Whether a token ends a repeat, decided from its text the first time the token is seen.
    final class BreakerLookup {
        let breakers: [String]
        let tokenizer: (any Tokenizer)?
        var known: [Int: Bool]

        init(breakers: [String], tokenizer: any Tokenizer) {
            self.breakers = breakers.filter { !$0.isEmpty }
            self.tokenizer = tokenizer
            known = [:]
            // No single token holds a breaker spread over several tokens, so its last token
            // stands for it, as in text-generation-webui. The leading "a" encodes that token
            // as it appears after other text.
            for breaker in self.breakers
            where tokenizer.encode(text: breaker, addSpecialTokens: false).count > 1 {
                if let last = tokenizer.encode(text: "a" + breaker, addSpecialTokens: false).last {
                    known[last] = true
                }
            }
        }

        init(tokens: Set<Int>) {
            breakers = []
            tokenizer = nil
            known = Dictionary(uniqueKeysWithValues: tokens.map { ($0, true) })
        }

        func contains(_ token: Int) -> Bool {
            if let isBreaker = known[token] { return isBreaker }
            guard let tokenizer, !breakers.isEmpty else { return false }
            let text = tokenizer.decode(tokenIds: [token], skipSpecialTokens: false)
            // Compared by scalar: "\r\n" is one Character, so a Character search misses "\n".
            let scalars = Array(text.unicodeScalars)
            let isBreaker = breakers.contains { breaker in
                let pattern = Array(breaker.unicodeScalars)
                guard !pattern.isEmpty, pattern.count <= scalars.count else { return false }
                return (0 ... scalars.count - pattern.count).contains {
                    scalars[$0 ..< $0 + pattern.count].elementsEqual(pattern)
                }
            }
            known[token] = isBreaker
            return isBreaker
        }
    }

    let knowsPrompt: Bool

    /// Creates a processor with the given settings.
    ///
    /// - Parameters:
    ///   - settings: The DRY settings.
    ///   - tokenizer: The model's tokenizer, used to find the tokens that hold a breaker.
    ///   - contextSize: The model's context length.
    ///   - prompt: The full prompt, when the generation continues a prompt cache and
    ///     ``prompt(_:)`` receives only the uncached part.
    ///
    /// Returns `nil` if `settings` turn DRY off.
    public init?(
        _ settings: Settings, tokenizer: any Tokenizer, contextSize: Int = .max,
        prompt: [Int]? = nil
    ) {
        guard settings.isOn else { return nil }
        self.init(
            checked: settings, contextSize: contextSize,
            breakers: BreakerLookup(breakers: settings.breakers, tokenizer: tokenizer),
            prompt: prompt)
    }

    init?(_ settings: Settings, contextSize: Int, breakerTokens: Set<Int>, prompt: [Int]? = nil) {
        guard settings.isOn else { return nil }
        self.init(
            checked: settings, contextSize: contextSize,
            breakers: BreakerLookup(tokens: breakerTokens), prompt: prompt)
    }

    init(checked settings: Settings, contextSize: Int, breakers: BreakerLookup, prompt: [Int]?) {
        self.settings = settings
        window = max(0, settings.window < 0 ? contextSize : min(settings.window, contextSize))
        self.breakers = breakers
        knowsPrompt = prompt != nil
        if let prompt { history.tokens = Array(prompt.suffix(window)) }
    }

    public func copy() -> Self {
        // Speculative decoding only processes copies, so read the tokens here; otherwise
        // every copy would read every token sampled so far again.
        history.read(window: window)
        var copy = self
        copy.history = History(tokens: history.tokens)
        return copy
    }

    /// Gives this value its own history before it changes, so a plain copy doesn't share it.
    private mutating func ownHistory() {
        if !isKnownUniquelyReferenced(&history) {
            history = History(tokens: history.tokens, unread: history.unread)
        }
    }

    public mutating func prompt(_ prompt: MLXArray) {
        ownHistory()
        history.unread = []
        guard !knowsPrompt else { return }
        history.tokens = Array(
            prompt.asType(.int32).reshaped(-1).asArray(Int32.self).suffix(window).map(Int.init))
    }

    public mutating func didSample(token: MLXArray) {
        ownHistory()
        history.unread.append(token)
    }

    public func process(logits: MLXArray) -> MLXArray {
        history.read(window: window)
        // Image placeholders can have ids past the vocabulary.
        let vocabularySize = logits.dim(-1)
        let penalties = Self.penalties(
            tokens: history.tokens, settings: settings, isBreaker: breakers.contains
        )
        .filter { (0 ..< vocabularySize).contains($0.key) }
        .sorted { $0.key < $1.key }
        guard !penalties.isEmpty else { return logits }
        let tokenIndices = MLXArray(penalties.map { Int32($0.key) })
        return logits.asType(.float32).at[.ellipsis, tokenIndices]
            .subtract(MLXArray(penalties.map(\.value)))
    }

    /// The penalty for each token that would extend a repeat in `tokens`.
    static func penalties(tokens: [Int], settings: Settings, breakers: Set<Int>) -> [Int: Float] {
        penalties(tokens: tokens, settings: settings, isBreaker: breakers.contains)
    }

    static func penalties(tokens: [Int], settings: Settings, isBreaker: (Int) -> Bool)
        -> [Int: Float]
    {
        let n = tokens.count
        let allowedLength = max(0, settings.allowedLength)
        guard n > allowedLength else { return [:] }
        let fromEnd = { (i: Int) in tokens[n - 1 - i] }

        // A repeat never reaches past the newest breaker.
        let maxLength = (0 ..< n).first { isBreaker(fromEnd($0)) } ?? n
        guard maxLength >= allowedLength else { return [:] }

        // Z-algorithm from the end: repeats[i] is the match length ending at position i.
        var repeats = [Int](repeating: 0, count: n)
        var left = 0
        var right = 0
        let last = n - 1
        for k in 1 ..< n {
            if k > right {
                var length = 0
                while length + k < n, fromEnd(length) == fromEnd(length + k) { length += 1 }
                repeats[last - k] = min(length, maxLength)
                if length > 0 {
                    left = k
                    right = k + length - 1
                }
            } else {
                let pair = k - left
                let rest = right - k + 1
                if repeats[last - pair] < rest {
                    repeats[last - k] = min(repeats[last - pair], maxLength)
                } else {
                    var i = right + 1
                    while i < n, fromEnd(i) == fromEnd(i - k) { i += 1 }
                    repeats[last - k] = min(i - k, maxLength)
                    left = k
                    right = i - 1
                }
            }
        }

        // The token after each match would extend the repeat.
        var longest: [Int: Int] = [:]
        for i in 0 ..< (n - 1) where repeats[i] >= allowedLength {
            let next = fromEnd(n - 2 - i)
            longest[next] = max(longest[next] ?? 0, repeats[i])
        }
        // With nothing allowed, the empty match before the first token counts too.
        if allowedLength == 0 {
            longest[tokens[0]] = longest[tokens[0]] ?? 0
        }

        // Computed in Double and capped, so a long repeat gets the largest finite penalty.
        var penalties: [Int: Float] = [:]
        for (token, length) in longest where !isBreaker(token) {
            let penalty =
                Double(settings.multiplier)
                * pow(Double(settings.base), Double(length - allowedLength))
            penalties[token] = Float(min(penalty, Double(Float.greatestFiniteMagnitude)))
        }
        return penalties
    }
}

// Compiled once so each step runs as a single fused kernel.
private let topNSigmaFilter = compile { (inputs: [MLXArray]) -> [MLXArray] in
    let (logits, n) = (inputs[0].asType(.float32), inputs[1])
    let allowed = logits .!= -Float.infinity
    let allowedCount = maximum(allowed.sum(axis: -1, keepDims: true), 1)
    let mean = which(allowed, logits, 0).sum(axis: -1, keepDims: true) / allowedCount
    let variance =
        which(allowed, square(logits - mean), 0).sum(axis: -1, keepDims: true) / allowedCount
    let cutoff = logits.max(axis: -1, keepDims: true) - n * sqrt(variance)
    return [which(logits .< cutoff, -Float.infinity, logits)]
}

// The tokens XTC removes: those above the threshold, except the least likely of them.
private let xtcMask = compile { (inputs: [MLXArray]) -> [MLXArray] in
    let (logits, threshold) = (inputs[0].asType(.float32), inputs[1])
    let probabilities = softmax(logits, axis: -1)
    let leastLikelyTop = which(probabilities .> threshold, probabilities, Float.infinity)
        .min(axis: -1, keepDims: true)
    return [probabilities .> leastLikelyTop]
}

extension DRYProcessor: SequentialLogitProcessor {}
extension XTCProcessor: SequentialLogitProcessor {}

/// Samplers that run after the built-in penalties, in the order you add them.
///
/// Each method returns `self` if its settings turn the sampler off.
///
/// ```swift
/// let tokenizer = await container.tokenizer
/// let specialTokens = await container.perform { XTCProcessor.specialTokens(of: $0) }
/// let components = try GenerationComponents()
///     .appendingDRY(.init(multiplier: 0.8), tokenizer: tokenizer)
///     .appendingXTC(probability: 0.5, specialTokens: specialTokens)
///     .appendingLogitBias(["\n\n": -2], tokenizer: tokenizer)
/// let session = ChatSession(container, components: components)
/// ```
extension GenerationComponents {
    /// Returns a copy that adds a bias to the given tokens.
    ///
    /// - Parameter bias: A map of token ids to biases. `-.infinity` bans a token.
    public func appendingLogitBias(_ bias: [Int: Float]) -> Self {
        let entries = LogitBiasProcessor.validEntries(bias)
        guard !entries.isEmpty else { return self }
        return appendingLogitProcessor { LogitBiasProcessor(entries: entries) }
    }

    /// Returns a copy that adds a bias to every token of the given strings.
    ///
    /// Biases for the same token add up. A leading space is often part of a token, so `" the"`
    /// and `"the"` can be different tokens.
    ///
    /// - Parameters:
    ///   - bias: A map of strings to biases.
    ///   - tokenizer: The model's tokenizer.
    public func appendingLogitBias(_ bias: [String: Float], tokenizer: any Tokenizer) -> Self {
        var ids: [Int: Float] = [:]
        // Values the id form ignores are dropped first: added to a ban they would make NaN.
        for (text, value) in bias where value.isFinite || value == -.infinity {
            for id in Set(tokenizer.encode(text: text, addSpecialTokens: false)) {
                ids[id, default: 0] += value
            }
        }
        return appendingLogitBias(ids)
    }

    /// Returns a copy with a ``DRYProcessor``, or `self` if `settings` turn DRY off.
    ///
    /// - Parameters:
    ///   - settings: The DRY settings.
    ///   - tokenizer: The model's tokenizer, used to find the tokens that hold a breaker.
    ///   - prompt: The full prompt, when the generation continues a prompt cache.
    ///   - contextSize: The model's context length.
    public func appendingDRY(
        _ settings: DRYProcessor.Settings, tokenizer: any Tokenizer, prompt: [Int]? = nil,
        contextSize: Int = .max
    ) -> Self {
        guard settings.isOn else { return self }
        return appendingLogitProcessor {
            DRYProcessor(
                checked: settings, contextSize: contextSize,
                breakers: DRYProcessor.BreakerLookup(
                    breakers: settings.breakers, tokenizer: tokenizer),
                prompt: prompt)
        }
    }

    /// Returns a copy with an ``XTCProcessor``, or `self` if `probability` is zero.
    ///
    /// - Parameters:
    ///   - probability: The chance that a step removes the top choices, in `0 ... 1`.
    ///   - threshold: The probability a token must exceed to be a top choice, in `0 ... 0.5`.
    ///   - specialTokens: Tokens that are never removed, usually from
    ///     ``XTCProcessor/specialTokens(of:)-(ModelContext)``.
    ///   - seed: A seed for repeatable results. Without one, each generation draws a new seed.
    public func appendingXTC(
        probability: Float, threshold: Float = 0.1, specialTokens: [Int] = [], seed: UInt64? = nil
    ) throws -> Self {
        let xtc = try XTCProcessor(
            probability: probability, threshold: threshold, specialTokens: specialTokens,
            seed: seed)
        guard probability > 0 else { return self }
        guard seed == nil else { return appendingLogitProcessor { xtc } }
        // Each generation draws its own chances, as a new processor would.
        return appendingLogitProcessor {
            var fresh = xtc
            fresh.random = XTCProcessor.RandomNumbers(seed: UInt64.random(in: 0 ... UInt64.max))
            return fresh
        }
    }

    /// Returns a copy with a ``TopNSigmaProcessor``.
    ///
    /// - Parameter n: The number of standard deviations to keep.
    public func appendingTopNSigma(_ n: Float) -> Self {
        guard let sigma = TopNSigmaProcessor(n) else { return self }
        return appendingLogitProcessor { sigma }
    }
}
