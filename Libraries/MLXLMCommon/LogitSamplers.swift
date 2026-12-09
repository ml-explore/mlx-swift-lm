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

    /// Returns a copy with a ``TopNSigmaProcessor``.
    ///
    /// - Parameter n: The number of standard deviations to keep.
    public func appendingTopNSigma(_ n: Float) -> Self {
        guard let sigma = TopNSigmaProcessor(n) else { return self }
        return appendingLogitProcessor { sigma }
    }
}
