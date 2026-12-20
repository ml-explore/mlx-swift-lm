// Copyright © 2026 Apple Inc.

import MLX

/// Adds a bias to the logits of chosen tokens.
///
/// A positive bias makes a token more likely and `-.infinity` bans it, as `logit_bias` does in
/// mlx-lm. Biases of `+.infinity` and NaN are ignored, and so are ids outside the vocabulary. The
/// processor returns Float32 logits, so a large bias doesn't overflow float16.
public struct LogitBiasProcessor: LogitProcessor {
    public var supportsDraftReplay: Bool { true }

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

extension GenerationComponents {
    /// Returns a copy that adds a bias to the logits of the given tokens.
    ///
    /// The bias applies after the built-in penalties and any processor added before it. It returns
    /// `self` if `bias` has no valid token id.
    ///
    /// ```swift
    /// let components = GenerationComponents().appendingLogitBias([banned: -.infinity, wanted: 2])
    /// let session = ChatSession(container, components: components)
    /// ```
    ///
    /// - Parameter bias: A map of token ids to biases. `-.infinity` bans a token.
    public func appendingLogitBias(_ bias: [Int: Float]) -> Self {
        let entries = LogitBiasProcessor.validEntries(bias)
        guard !entries.isEmpty else { return self }
        return appendingLogitProcessor { LogitBiasProcessor(entries: entries) }
    }
}
