// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

extension ModernBertModel: EmbeddingModel {
    /// The size of the vocabulary.
    public var vocabularySize: Int { configuration.vocabularySize }

    /// CLS pooling, used when the checkpoint has no `1_Pooling/config.json`.
    public var poolingStrategy: Pooling.Strategy? { .cls }

    /// Encodes the inputs.
    ///
    /// - Parameters:
    ///   - inputs: Token ids of shape `[Batch, Length]` or `[Length]`.
    ///   - positionIds: Ignored: RoPE positions start at 0.
    ///   - tokenTypeIds: Ignored.
    ///   - attentionMask: Optional padding mask with the shape of `inputs`, nonzero for real
    ///     tokens. Padded keys are hidden on every layer; padded batches require it.
    /// - Returns: The final hidden states `[Batch, Length, Hidden]` and no pooled output.
    public func callAsFunction(
        _ inputs: MLXArray,
        positionIds: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        attentionMask: MLXArray? = nil
    ) -> EmbeddingModelOutput {
        EmbeddingModelOutput(
            hiddenStates: encode(inputs, attentionMask: attentionMask) { _ in }, pooledOutput: nil)
    }
}
