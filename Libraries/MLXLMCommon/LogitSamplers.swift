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
    ///     ``specialTokens(of:)``.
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
        let rows = logits.ndim > 1 ? logits.dim(0) : 1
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

    /// Returns a copy with an ``XTCProcessor``, or `self` if `probability` is zero.
    ///
    /// - Parameters:
    ///   - probability: The chance that a step removes the top choices, in `0 ... 1`.
    ///   - threshold: The probability a token must exceed to be a top choice, in `0 ... 0.5`.
    ///   - specialTokens: Tokens that are never removed, usually from
    ///     ``XTCProcessor/specialTokens(of:)``.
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
