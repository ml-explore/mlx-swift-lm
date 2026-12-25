import MLX

/// Per-layer key/value state threaded between Gemma 4 decoder layers when KV sharing
/// is enabled.
///
/// `public` rather than `package` because `Gemma4DecoderLayer.callAsFunction` is exposed
/// at `@_spi(GemmaEncoder)` scope for encoder-style client taps, and it appears in that
/// signature — an SPI method cannot be called from outside the package if a type in its
/// signature is package-scoped. Clients that do not use KV sharing pass `nil` and ignore
/// the returned value.
public struct Gemma4SharedKVState {
    /// Covers every cache kind, including the caches that attend over compressed storage.
    package let attention: AttentionKVState

    package init(_ attention: AttentionKVState) {
        self.attention = attention
    }

    public var sequenceLength: Int { attention.sequenceLength }
}
