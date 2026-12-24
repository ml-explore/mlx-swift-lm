// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// A `LogitSampler` is responsible for sampling `logits` produced by
/// a ``LanguageModel`` to produce a token.
///
/// See also: ``LogitProcessor``
public protocol LogitSampler {

    /// Given `logits` produce a new `MLXArray` with the token.
    func sample(logits: MLXArray) -> MLXArray
}

/// A ``LogitSampler`` that reports the distribution it draws from.
///
/// Speculative decoding needs the distribution, not only the draw, to keep draft tokens with the
/// probability-ratio rule and to keep the target's output distribution unchanged.
public protocol LogitDistributionSampler: LogitSampler {
    /// The float32 log probabilities `[..., V]` of the tokens
    /// ``LogitSampler/sample(logits:)`` draws for `logits`, and `-inf` for the tokens it never
    /// draws.
    func logProbabilities(logits: MLXArray) -> MLXArray
}

/// A `LogitProcessor` is an optional visitor of `logits`.
///
/// The ``LogitProcessor`` is called with the input (prompt) before generating tokens:
///
/// ```swift
/// processor?.prompt(input.text.tokens)
/// ```
///
/// Then for each token generated it has a chance to adjust the logits:
///
/// ```swift
/// logits = processor?.process(logits: logits) ?? logits
/// let y = sampler.sample(logits: logits)
/// processor?.didSample(token: y)
/// ```
///
/// See also: ``LogitSampler``
public protocol LogitProcessor {

    /// Called before token generation starts with the text tokens of the prompt
    mutating func prompt(_ prompt: MLXArray)

    /// Called to visit and possibly modify the logits
    func process(logits: MLXArray) -> MLXArray

    /// Called to provide the sampled token
    mutating func didSample(token: MLXArray)

    /// Called when a sampled token is emitted by the generation stream.
    mutating func didEmit(token: Int)

    /// Called after the generation stream has emitted its last token.
    mutating func finalizeGeneration()

    /// Returns this processor without the processors that `shouldBeRemoved` selects, or `nil`
    /// when no processor is left.
    ///
    /// A processor that contains other processors applies `shouldBeRemoved` to each of them.
    /// Other processors apply it to themselves.
    func removingAll(where shouldBeRemoved: (any LogitProcessor) -> Bool) -> (any LogitProcessor)?

    /// Whether greedy MTP verification can try the drafts on a copy of this processor.
    ///
    /// The copy must accept ``didSample(token:)`` for any draft, even one the processor
    /// masked out. The verifier discards the copy after the round. The original receives
    /// only the kept drafts and the correction or bonus through ``didSample(token:)``,
    /// without intervening calls to ``process(logits:)``. This must leave it in the same
    /// state as processing those tokens one at a time.
    ///
    /// Defaults to `false`.
    var supportsDraftReplay: Bool { get }

    /// Returns an independent copy of this processor.
    ///
    /// Value types (structs) obtain an independent copy via standard value semantics
    /// by default. Reference types (classes) must explicitly implement this method to
    /// produce a distinct instance; classes that do not provide an implementation trap.
    func copy() -> Self
}

extension LogitProcessor {
    public var supportsDraftReplay: Bool { false }

    public func copy() -> Self {
        self
    }

    public mutating func didEmit(token: Int) {}

    public mutating func finalizeGeneration() {}

    public func removingAll(
        where shouldBeRemoved: (any LogitProcessor) -> Bool
    ) -> (any LogitProcessor)? {
        shouldBeRemoved(self) ? nil : self
    }
}

extension LogitProcessor {
    /// Applies ``process(logits:)``. With `keepingInput`, the processor gets its own handle to
    /// `logits`, so a processor that writes into its input leaves `logits` as the model returned
    /// them. `stopGradient` adds a graph node that shares the buffer and copies nothing.
    func process(logits: MLXArray, keepingInput: Bool) -> MLXArray {
        process(logits: keepingInput ? stopGradient(logits) : logits)
    }
}

/// A ``LogitProcessor`` that steers generation one token at a time.
///
/// Block-diffusion generation samples all the positions of a canvas together, so it
/// generates without these processors.
public protocol SequentialLogitProcessor: LogitProcessor {}

extension LogitProcessor where Self: AnyObject {
    public func copy() -> Self {
        fatalError(
            """
            \(Self.self) is a reference type conforming to LogitProcessor but does not implement copy(). \
            Reference-type processors must explicitly implement copy() to support isolated state scoping \
            in speculative decoding and verification passes.
            """
        )
    }
}

/// The log probability assigned to one vocabulary token.
public struct GenerateTokenLogProbability: Sendable, Equatable {
    /// The vocabulary token ID.
    public let token: Int

    /// The token's log probability before temperature and sampler filters, from the
    /// logits that ``GenerateParameters/logProbabilitySource`` selects.
    public let logProbability: Float

    public init(token: Int, logProbability: Float) {
        self.token = token
        self.logProbability = logProbability
    }
}

/// Log-probability details for one generated token.
///
/// These values normalize the logits that ``GenerateParameters/logProbabilitySource``
/// selects, before temperature or sampler filters are applied. The default,
/// ``LogProbabilitySource/processed``, matches Python MLX-LM's `GenerationResponse.logprobs`.
public struct GenerateTokenLogProbabilities: Sendable, Equatable {
    /// The token selected by the sampler and its log probability.
    public let chosen: GenerateTokenLogProbability

    /// The most likely vocabulary tokens in descending log-probability order.
    ///
    /// This can include ``chosen`` when the selected token is among the requested
    /// top candidates.
    public let topLogProbabilities: [GenerateTokenLogProbability]

    /// The Shannon entropy, in nats, of the distribution over the whole vocabulary.
    ///
    /// The top candidates alone cannot give this value: the probability outside them can
    /// spread over many tokens. Iterators always report it; `nil` means the value was
    /// built without it.
    public let entropy: Float?

    public init(
        chosen: GenerateTokenLogProbability,
        topLogProbabilities: [GenerateTokenLogProbability] = [],
        entropy: Float? = nil
    ) {
        self.chosen = chosen
        self.topLogProbabilities = topLogProbabilities
        self.entropy = entropy
    }
}

/// The logits that reported log probabilities normalize.
public enum LogProbabilitySource: Sendable, Hashable {
    /// The logits after the logit processors, such as penalties and suppressed tokens.
    case processed

    /// The model's logits, before any logit processor. Penalties change what is
    /// sampled, not what is reported, so the values show the model's own confidence.
    case model

    /// The logits to report, of the logits before and after the processors.
    func logits<Logits>(model: Logits, processed: Logits) -> Logits {
        self == .model ? model : processed
    }
}

/// Parameters for text generation, see ``TokenIterator``.
///
/// This produces:
///
/// - ``LogitSampler``
/// - ``LogitProcessor``
///
/// for the `TokenIterator`.
public struct GenerateParameters: Sendable {

    /// How the prompt is prefilled into the cache: step size, chunking strategy,
    /// and progress observation. See ``PrefillParameters``.
    public var prefill: PrefillParameters

    /// See ``PrefillParameters/stepSize``.
    @available(*, deprecated, renamed: "prefill.stepSize")
    public var prefillStepSize: Int? {
        get { prefill.stepSize }
        set { prefill.stepSize = newValue }
    }

    /// Maximum tokens to generate
    public var maxTokens: Int?

    /// Maximum size of the key-value cache. Old entries are overwritten while retaining
    /// up to the first 4 tokens when the requested size permits.
    /// The value must be greater than zero; generation and cache construction throw
    /// ``KVCacheConfigurationError/invalidCapacity(_:)`` for an invalid value.
    ///
    /// When set, full-attention layers that would otherwise use ``KVCacheSimple`` use
    /// ``RotatingKVCache`` instead. Architecture sliding-window layers use the smaller
    /// of their model-defined window and this limit. State-space / Mamba / GDN layers
    /// are not token-windowed and therefore do not consume this budget.
    ///
    /// Inspect the effective policy with ``LanguageModel/cacheStatus(parameters:)``
    /// (also on ``ModelContainer`` / ``ChatSession``). This is a cache policy, not a
    /// generation stop reason — output token limits still surface as ``GenerateStopReason/length``.
    public var maxKVSize: Int?

    /// Typed key-value cache configuration.
    ///
    /// When set, this is the canonical cache configuration. Do not combine it
    /// with `maxKVSize`, `kvBits`, `kvGroupSize`, `quantizedKVStart`, or
    /// `kvScheme`.
    public var kvCache: KVCacheConfiguration?

    /// Number of bits to use for KV cache quantization. nil implies no cache quantization.
    public var kvBits: Int?

    /// Group size for KV cache quantization (default: 64)
    public var kvGroupSize: Int

    /// Step to begin using a quantized KV cache when kvBits is non-nil (default: 0)
    public var quantizedKVStart: Int

    /// KV cache compression scheme. Overrides kvBits when set.
    ///
    /// Built-in affine: "affine4", "affine8" (equivalent to kvBits 4/8).
    ///
    /// TurboQuant schemes (`turbo<K>v<V>`, keys × values). Start light,
    /// verify quality on your model, then ratchet V:
    /// - "turbo0v4"  FP16 K + 4-bit V, the safest start
    /// - "turbo0v3"/"turbo0v2"  FP16 K, more aggressive V
    /// - "turbo8v4"  8-bit affine K + 4-bit V, conservative asymmetric
    /// - "turbo8v3"  recommended default (near-lossless K, compressed V)
    /// - "turbo8v2"  aggressive V (boundary-layer protection auto-engages)
    /// - "turbo4"/"turbo4v2"/"turbo3"/"turbo2"  turbo-quantized keys:
    ///   maximum compression; K sensitivity varies by model family, so
    ///   validate on your model (asym is the recommended starting point).
    ///
    /// Variance-normalized (KVarN-inspired) schemes for memory-bound long context:
    /// - "varn" / "varn4v2"  4-bit K + 2-bit V, 128-token tiles
    /// - "varn4" / "varn4v4"  4-bit K/V
    /// - "varn2" / "varn2v2"  2-bit K/V
    /// - "varn4v2t32" / "varn4v2t64"  explicit tile size variants
    ///
    /// Unrecognized schemes are rejected when generation starts. Prefer
    /// ``kvCache`` for compile-time-safe configuration.
    public var kvScheme: String?

    /// Sampling temperature
    public var temperature: Float

    /// Top-p sampling
    public var topP: Float

    /// Top-k sampling (0 disables)
    public var topK: Int

    /// Min-p sampling threshold relative to the highest probability token (0 disables)
    public var minP: Float

    /// Per-token log-probability reporting. `nil` disables reporting; `0` reports
    /// the selected token only, and a positive value also reports that many top tokens.
    /// Use ``LogProbabilityTokenLoopHandler`` to emit these values through a custom generation loop.
    /// Speculative iterators report the verifier's values for each emitted token.
    public var logProbabilities: Int?

    /// The logits that ``logProbabilities`` reports. See ``LogProbabilitySource``.
    public var logProbabilitySource: LogProbabilitySource = .processed

    /// Optional seed for reproducible sampling. When set, the sampler's RNG
    /// (`TopPSampler` / `CategoricalSampler`) is seeded deterministically, so
    /// the same `(seed, prompt, parameters)` produces the same sampled
    /// tokens. `nil` ⇒ the sampler is seeded from system entropy (the prior
    /// default). Inert for autoregressive generation at `temperature == 0`;
    /// block diffusion still uses it to initialize denoising canvases.
    public var seed: UInt64?

    /// Penalty factor for repeating tokens
    public var repetitionPenalty: Float?

    /// Number of tokens to consider for repetition penalty
    public var repetitionContextSize: Int

    /// additive penalty for tokens that appear in recent context
    public var presencePenalty: Float?

    /// number of tokens to consider for presence penalty
    public var presenceContextSize: Int

    /// additive penalty that scales with token frequency in recent context
    public var frequencyPenalty: Float?

    /// number of tokens to consider for frequency penalty
    public var frequencyContextSize: Int

    /// Recovery and validation rules for generated tool calls.
    public var toolCallPolicy: ToolCallPolicy

    /// Request-level controls for block-diffusion generation.
    public var diffusion: BlockDiffusionParameters = .init()

    /// Optional model-free speculation for streaming generation and ``ChatSession``.
    /// An explicitly supplied iterator or auxiliary draft model takes precedence.
    public var promptLookup: PromptLookupConfiguration?

    public init(
        maxTokens: Int? = nil,
        maxKVSize: Int? = nil,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        kvScheme: String? = nil,
        temperature: Float = 0.6,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        logProbabilities: Int? = nil,
        logProbabilitySource: LogProbabilitySource = .processed,
        repetitionPenalty: Float? = nil,
        repetitionContextSize: Int = 20,
        presencePenalty: Float? = nil,
        presenceContextSize: Int = 20,
        frequencyPenalty: Float? = nil,
        frequencyContextSize: Int = 20,
        prefill: PrefillParameters = .init(),
        seed: UInt64? = nil,
        toolCallPolicy: ToolCallPolicy = .init(),
        promptLookup: PromptLookupConfiguration? = nil
    ) {
        self.maxTokens = maxTokens
        self.maxKVSize = maxKVSize
        self.kvCache = kvCache
        self.kvBits = kvBits
        self.kvGroupSize = kvGroupSize
        self.quantizedKVStart = quantizedKVStart
        self.kvScheme = kvScheme
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.logProbabilities = logProbabilities
        self.logProbabilitySource = logProbabilitySource
        self.repetitionPenalty = repetitionPenalty
        self.repetitionContextSize = repetitionContextSize
        self.presencePenalty = presencePenalty
        self.presenceContextSize = presenceContextSize
        self.frequencyPenalty = frequencyPenalty
        self.frequencyContextSize = frequencyContextSize
        self.prefill = prefill
        self.seed = seed
        self.toolCallPolicy = toolCallPolicy
        self.promptLookup = promptLookup
    }

    /// Creates generation parameters with request-level block-diffusion controls.
    ///
    /// The overload without `diffusion` retains its original public signature
    /// for existing clients and initializes these controls to their defaults.
    public init(
        diffusion: BlockDiffusionParameters,
        maxTokens: Int? = nil,
        maxKVSize: Int? = nil,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        kvScheme: String? = nil,
        temperature: Float = 0.6,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        repetitionPenalty: Float? = nil,
        repetitionContextSize: Int = 20,
        presencePenalty: Float? = nil,
        presenceContextSize: Int = 20,
        frequencyPenalty: Float? = nil,
        frequencyContextSize: Int = 20,
        prefill: PrefillParameters = .init(),
        seed: UInt64? = nil
    ) {
        self.init(
            maxTokens: maxTokens,
            maxKVSize: maxKVSize,
            kvCache: kvCache,
            kvBits: kvBits,
            kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart,
            kvScheme: kvScheme,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP,
            repetitionPenalty: repetitionPenalty,
            repetitionContextSize: repetitionContextSize,
            presencePenalty: presencePenalty,
            presenceContextSize: presenceContextSize,
            frequencyPenalty: frequencyPenalty,
            frequencyContextSize: frequencyContextSize,
            prefill: prefill,
            seed: seed)
        self.diffusion = diffusion
    }

    @available(
        *, deprecated,
        renamed:
            "init(maxTokens:maxKVSize:kvBits:kvGroupSize:quantizedKVStart:kvScheme:temperature:topP:topK:minP:repetitionPenalty:repetitionContextSize:presencePenalty:presenceContextSize:frequencyPenalty:frequencyContextSize:prefill:seed:)",
        message:
            "prefill now defaults to balanced chunking; use prefill.chunking = .remainder for the legacy chunk boundaries"
    )
    public init(
        maxTokens: Int? = nil,
        maxKVSize: Int? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        kvScheme: String? = nil,
        temperature: Float = 0.6,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        repetitionPenalty: Float? = nil,
        repetitionContextSize: Int = 20,
        presencePenalty: Float? = nil,
        presenceContextSize: Int = 20,
        frequencyPenalty: Float? = nil,
        frequencyContextSize: Int = 20,
        prefillStepSize: Int?,
        seed: UInt64? = nil
    ) {
        self.init(
            maxTokens: maxTokens, maxKVSize: maxKVSize, kvBits: kvBits,
            kvGroupSize: kvGroupSize, quantizedKVStart: quantizedKVStart, kvScheme: kvScheme,
            temperature: temperature, topP: topP, topK: topK, minP: minP,
            repetitionPenalty: repetitionPenalty, repetitionContextSize: repetitionContextSize,
            presencePenalty: presencePenalty, presenceContextSize: presenceContextSize,
            frequencyPenalty: frequencyPenalty, frequencyContextSize: frequencyContextSize,
            prefill: .init(stepSize: prefillStepSize), seed: seed)
    }

    public func sampler() -> LogitSampler {
        let usesTopP = topP > 0 && topP < 1
        let usesTopK = topK > 0
        let usesMinP = minP > 0

        if temperature == 0 {
            return ArgMaxSampler()
        } else if usesTopP || usesTopK || usesMinP {
            return TopPSampler(
                temperature: temperature, topP: topP, topK: topK, minP: minP, seed: seed)
        } else {
            return CategoricalSampler(temperature: temperature, seed: seed)
        }
    }

    public func processor() -> LogitProcessor? {
        let repetitionContext: RepetitionContext?
        if let repetitionPenalty, repetitionPenalty != 0, repetitionContextSize > 0 {
            repetitionContext = RepetitionContext(
                repetitionPenalty: repetitionPenalty,
                repetitionContextSize: repetitionContextSize
            )
        } else {
            repetitionContext = nil
        }

        let presenceContext: PresencePenaltyContext?
        if let presencePenalty, presencePenalty != 0, presenceContextSize > 0 {
            presenceContext = PresencePenaltyContext(
                presencePenalty: presencePenalty,
                presenceContextSize: presenceContextSize
            )
        } else {
            presenceContext = nil
        }

        let frequencyContext: FrequencyPenaltyContext?
        if let frequencyPenalty, frequencyPenalty != 0, frequencyContextSize > 0 {
            frequencyContext = FrequencyPenaltyContext(
                frequencyPenalty: frequencyPenalty,
                frequencyContextSize: frequencyContextSize
            )
        } else {
            frequencyContext = nil
        }

        if repetitionContext == nil && presenceContext == nil && frequencyContext == nil {
            return nil
        }

        return PenaltyProcessor(
            repetitionContext: repetitionContext,
            presenceContext: presenceContext,
            frequencyContext: frequencyContext
        )
    }
}

/// Errors raised by generation helpers before starting an invalid decode mode.
public enum GenerateError: LocalizedError {
    case unsupportedAutoregressiveGeneration(String)
    case unsupportedSpeculativeDecoding(String)
    case unsupportedMultimodalGeneration(String)
    case unsupportedBatchSize(modelName: String, batchSize: Int)
    case invalidAttentionMask(String)
    case invalidDiffusionConfiguration(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedAutoregressiveGeneration(let modelName):
            return
                "\(modelName) is a block-diffusion model and cannot be decoded with autoregressive next-token generation."
        case .unsupportedSpeculativeDecoding(let modelName):
            return
                "Speculative decoding is only supported for autoregressive language models; \(modelName) generates tokens with block diffusion."
        case .unsupportedMultimodalGeneration(let modelName):
            return
                "\(modelName) is the shared DiffusionGemma language core. Use the VLM implementation for image, video, or audio inputs."
        case .unsupportedBatchSize(let modelName, let batchSize):
            return
                "\(modelName) block-diffusion streaming supports batch size 1, but received batch size \(batchSize)."
        case .invalidAttentionMask(let reason):
            return "Invalid block-diffusion attention mask: \(reason)"
        case .invalidDiffusionConfiguration(let reason):
            return "Invalid block-diffusion configuration: \(reason)"
        }
    }
}

/// Sampler that uses `argMax` (most likely) to sample the logits.
public struct ArgMaxSampler: LogitSampler {
    public init() {}

    public func sample(logits: MLXArray) -> MLXArray {
        argMax(logits, axis: -1)
    }
}

/// Sampler that uses probability filters (`topP`, `topK`, `minP`) and `temperature`
/// to sample the logits.
///
/// Filters are applied in the same order as Python mlx-lm: top_p → min_p → top_k.
/// Each filter operates on the full vocabulary in original token order, masking
/// rejected tokens with `-inf`. This matches the composable filter chain in
/// `mlx_lm.sample_utils.make_sampler`.
public struct TopPSampler: LogitDistributionSampler {
    let temp: MLXArray
    let topP: MLXArray?
    let topK: Int?
    let minP: MLXArray?
    let negInf: MLXArray
    let randomState: MLXRandom.RandomState

    public init(
        temperature: Float, topP: Float = 1.0, topK: Int = 0, minP: Float = 0.0,
        seed: UInt64? = nil
    ) {
        self.temp = MLXArray(temperature)
        if topP > 0 && topP < 1 {
            self.topP = MLXArray(topP)
        } else {
            self.topP = nil
        }
        self.topK = topK > 0 ? topK : nil
        self.minP = minP > 0 ? MLXArray(minP) : nil
        self.negInf = MLXArray(-Float.infinity)
        // A seed makes sampling reproducible; nil keeps the prior
        // entropy-seeded behavior.
        self.randomState = seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    }

    public func sample(logits: MLXArray) -> MLXArray {
        var logits = logits
        if logits.dtype == .bfloat16 || logits.dtype == .float16 {
            logits = logits.asType(.float32)
        }

        return sample(logProbabilities: logSoftmax(logits))
    }

    fileprivate func sample(logProbabilities: MLXArray) -> MLXArray {
        withRandomState(randomState) {
            categorical(filtered(logProbabilities) * (1 / temp))
        }
    }

    public func logProbabilities(logits: MLXArray) -> MLXArray {
        logSoftmax(filtered(logSoftmax(logits.asType(.float32))) * (1 / temp))
    }

    /// The log probabilities with the filtered tokens at `-inf`.
    private func filtered(_ logProbabilities: MLXArray) -> MLXArray {
        var logprobs = logProbabilities

        // Apply filters in Python mlx-lm order: top_p → min_p → top_k.
        if let topP {
            logprobs = applyTopP(logprobs, topP: topP)
        }
        if let minP {
            logprobs = applyMinP(logprobs, minP: minP)
        }
        if let topK {
            logprobs = applyTopK(logprobs, topK: topK)
        }
        return logprobs
    }

    /// Keep tokens whose cumulative probability exceeds `1 - topP` (nucleus sampling).
    /// Matches `apply_top_p` from `mlx_lm/sample_utils.py`.
    private func applyTopP(_ logprobs: MLXArray, topP: MLXArray) -> MLXArray {
        let sortedIndices = argSort(logprobs, axis: -1)
        let sortedLogprobs = takeAlong(logprobs, sortedIndices, axis: -1)
        let sortedProbs = exp(sortedLogprobs)
        let cumulativeProbs = cumsum(sortedProbs, axis: -1)

        // Mask low-probability tail in sorted order, scatter back to original vocab order.
        let filtered = MLX.where(cumulativeProbs .> (1 - topP), sortedLogprobs, negInf)
        return putAlong(logprobs, sortedIndices, values: filtered, axis: -1)
    }

    /// Keep tokens with probability >= maxProb * minP.
    /// Matches `apply_min_p` from `mlx_lm/sample_utils.py`.
    private func applyMinP(_ logprobs: MLXArray, minP: MLXArray) -> MLXArray {
        // threshold in log-space: log(maxProb * minP) = maxLogprob + log(minP)
        let maxLogprob = logprobs.max(axis: -1, keepDims: true)
        let threshold = maxLogprob + log(minP)
        return MLX.where(logprobs .>= threshold, logprobs, negInf)
    }

    /// Keep only the top-k highest-probability tokens.
    /// Mirrors `apply_top_k` from `mlx_lm/sample_utils.py`.
    private func applyTopK(_ logprobs: MLXArray, topK: Int) -> MLXArray {
        let vocabularySize = logprobs.dim(-1)
        guard topK < vocabularySize else { return logprobs }
        // O(V) partition on negated logprobs so top-k land at [0, topK).
        // Indices at [topK, V) are the tokens to mask out.
        let maskIndices = argPartition(-logprobs, kth: topK - 1, axis: -1)[0..., topK...]
        return putAlong(logprobs, maskIndices, values: negInf, axis: -1)
    }
}

/// Sampler that uses `temperature` to sample the logits.
public struct CategoricalSampler: LogitDistributionSampler {
    let temp: MLXArray
    let randomState: MLXRandom.RandomState

    public init(temperature: Float, seed: UInt64? = nil) {
        self.temp = MLXArray(temperature)
        // A seed makes sampling reproducible; nil keeps the prior
        // entropy-seeded behavior.
        self.randomState = seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    }

    public func sample(logits: MLXArray) -> MLXArray {
        return withRandomState(randomState) {
            categorical(logits * (1 / temp))
        }
    }

    public func logProbabilities(logits: MLXArray) -> MLXArray {
        logSoftmax(logits.asType(.float32) * (1 / temp))
    }
}

/// GPU-resident ring buffer of recent token IDs.
///
/// Shared by penalty processors to avoid duplicating ring buffer logic.
/// Uses `MLX.where` mask operations for GPU-only updates (no CPU←GPU sync),
/// preserving `asyncEval()` pipelining in `TokenIterator`.
struct TokenRing {
    private(set) var buffer: MLXArray
    private(set) var count = 0
    private var writeIndex = 0
    let capacity: Int
    private let positions: MLXArray

    init(capacity: Int) {
        precondition(capacity > 0)
        self.capacity = capacity
        self.buffer = MLXArray.zeros([capacity], type: Int32.self)
        self.positions = MLXArray.arange(capacity)
    }

    /// The valid portion of the ring (all of it once full), or `nil` if empty.
    var validTokens: MLXArray? {
        guard count > 0 else { return nil }
        return count < capacity ? buffer[..<count] : buffer
    }

    /// Bulk-load from a prompt. Keeps the last `capacity` tokens.
    ///
    /// Image sentinels (such as FastVLM's -200) are not vocabulary IDs, so they are
    /// skipped. The prompt is read back to front, only as far as it takes to find
    /// `capacity` tokens.
    mutating func loadPrompt(_ prompt: MLXArray) {
        let prompt = prompt.flattened()
        var tokens = [Int32]()
        var end = prompt.size
        var length = capacity
        while tokens.count < capacity, end > 0 {
            let start = max(0, end - length)
            // Converting on the CPU skips a GPU round trip for a handful of tokens.
            let chunk = prompt[start ..< end].asType(.int32, stream: .cpu)
            tokens = chunk.asArray(Int32.self).filter { $0 >= 0 } + tokens
            end = start
            length *= 2
        }
        let kept = tokens.suffix(capacity)
        buffer = MLXArray(Array(kept) + [Int32](repeating: 0, count: capacity - kept.count))
        count = kept.count
        writeIndex = count % capacity
    }

    /// Append a single token using GPU-only mask write (no CPU←GPU sync).
    mutating func append(_ token: MLXArray) {
        let mask = positions .== Int32(writeIndex)
        buffer = MLX.where(mask, token.asType(.int32), buffer)
        writeIndex = (writeIndex + 1) % capacity
        count = min(count + 1, capacity)
    }
}

/// Processor that implements a `repetitionPenalty`.
public struct RepetitionContext: LogitProcessor {
    public var supportsDraftReplay: Bool { true }

    private var ring: TokenRing
    let repetitionPenalty: Float

    public init(repetitionPenalty: Float, repetitionContextSize: Int) {
        self.repetitionPenalty = repetitionPenalty
        self.ring = TokenRing(capacity: repetitionContextSize)
    }

    mutating public func prompt(_ prompt: MLXArray) {
        ring.loadPrompt(prompt)
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard let indices = ring.validTokens?.asType(.uint32) else { return logits }
        let broadcastIndices = indices[.newAxis, 0...]
        var selectedLogits = takeAlong(logits, broadcastIndices, axis: -1)

        selectedLogits = MLX.where(
            selectedLogits .< 0, selectedLogits * repetitionPenalty,
            selectedLogits / repetitionPenalty)

        return putAlong(logits, broadcastIndices, values: selectedLogits, axis: -1)
    }

    mutating public func didSample(token: MLXArray) {
        ring.append(token)
    }
}

/// Processor that applies an additive presence penalty to tokens in a recent context window.
///
/// The penalty is applied once per unique token via scatter-write (writing the
/// same value to the same index multiple times is idempotent).
public struct PresencePenaltyContext: LogitProcessor {
    public var supportsDraftReplay: Bool { true }

    private var ring: TokenRing
    let presencePenalty: Float

    public init(presencePenalty: Float, presenceContextSize: Int) {
        self.presencePenalty = presencePenalty
        self.ring = TokenRing(capacity: presenceContextSize)
    }

    mutating public func prompt(_ prompt: MLXArray) {
        ring.loadPrompt(prompt)
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard let indices = ring.validTokens?.asType(.uint32) else { return logits }
        let broadcastIndices = indices[.newAxis, 0...]
        let selectedLogits = takeAlong(logits, broadcastIndices, axis: -1) - presencePenalty
        return putAlong(logits, broadcastIndices, values: selectedLogits, axis: -1)
    }

    mutating public func didSample(token: MLXArray) {
        ring.append(token)
    }
}

/// Processor that applies an additive frequency penalty to tokens in a recent context window.
///
/// Frequency counting is performed on GPU via `scatter_add` to build a histogram
/// of token occurrences, avoiding CPU←GPU synchronization.
public struct FrequencyPenaltyContext: LogitProcessor {
    public var supportsDraftReplay: Bool { true }

    private var ring: TokenRing
    let frequencyPenalty: Float

    public init(frequencyPenalty: Float, frequencyContextSize: Int) {
        self.frequencyPenalty = frequencyPenalty
        self.ring = TokenRing(capacity: frequencyContextSize)
    }

    mutating public func prompt(_ prompt: MLXArray) {
        ring.loadPrompt(prompt)
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard let validTokens = ring.validTokens else { return logits }

        let vocabSize = logits.dim(-1)
        let ones = MLXArray.ones([validTokens.dim(0)], type: Float32.self)
        let histogram = MLXArray.zeros([vocabSize], type: Float32.self)
            .at[validTokens.asType(.int32)].add(ones)

        return logits - (histogram * frequencyPenalty).reshaped(1, -1)
    }

    mutating public func didSample(token: MLXArray) {
        ring.append(token)
    }
}

/// Processor that composes penalty processors in Python mlx-lm order.
public struct PenaltyProcessor: LogitProcessor {
    public var supportsDraftReplay: Bool { true }

    var repetitionContext: RepetitionContext?
    var presenceContext: PresencePenaltyContext?
    var frequencyContext: FrequencyPenaltyContext?

    public init(
        repetitionContext: RepetitionContext?,
        presenceContext: PresencePenaltyContext?,
        frequencyContext: FrequencyPenaltyContext?
    ) {
        self.repetitionContext = repetitionContext
        self.presenceContext = presenceContext
        self.frequencyContext = frequencyContext
    }

    mutating public func prompt(_ prompt: MLXArray) {
        repetitionContext?.prompt(prompt)
        presenceContext?.prompt(prompt)
        frequencyContext?.prompt(prompt)
    }

    public func process(logits: MLXArray) -> MLXArray {
        var logits = logits
        logits = repetitionContext?.process(logits: logits) ?? logits
        logits = presenceContext?.process(logits: logits) ?? logits
        logits = frequencyContext?.process(logits: logits) ?? logits
        return logits
    }

    mutating public func didSample(token: MLXArray) {
        repetitionContext?.didSample(token: token)
        presenceContext?.didSample(token: token)
        frequencyContext?.didSample(token: token)
    }
}

/// Processor that applies multiple ``LogitProcessor`` instances in order.
///
/// ``GenerationComponents/logitProcessor(parameters:)`` uses this to compose the
/// built-in ``PenaltyProcessor`` with a processor from
/// ``GenerationComponents/logitProcessorFactory``. It can also be used directly
/// to combine several custom processors into one.
public struct ChainedLogitProcessor: LogitProcessor {
    var processors: [any LogitProcessor]

    public init(processors: [any LogitProcessor]) {
        self.processors = processors
    }

    public var supportsDraftReplay: Bool {
        processors.allSatisfy(\.supportsDraftReplay)
    }

    public func copy() -> Self {
        Self(processors: processors.map { $0.copy() })
    }

    mutating public func prompt(_ prompt: MLXArray) {
        for index in processors.indices {
            processors[index].prompt(prompt)
        }
    }

    public func process(logits: MLXArray) -> MLXArray {
        processors.reduce(logits) { $1.process(logits: $0) }
    }

    mutating public func didSample(token: MLXArray) {
        for index in processors.indices {
            processors[index].didSample(token: token)
        }
    }

    mutating public func didEmit(token: Int) {
        for index in processors.indices {
            processors[index].didEmit(token: token)
        }
    }

    mutating public func finalizeGeneration() {
        for index in processors.indices {
            processors[index].finalizeGeneration()
        }
    }

    public func removingAll(
        where shouldBeRemoved: (any LogitProcessor) -> Bool
    ) -> (any LogitProcessor)? {
        let processors = processors.compactMap { $0.removingAll(where: shouldBeRemoved) }
        return processors.isEmpty ? nil : Self(processors: processors)
    }
}

package protocol GenerationReasoningTokenCounting {
    var generationReasoningTokenCount: Int? { get }
}

extension ChainedLogitProcessor: GenerationReasoningTokenCounting {
    package var generationReasoningTokenCount: Int? {
        processors.lazy.compactMap {
            ($0 as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
        }
        .first
    }
}

/// Common properties shared by token-generating iterators.
public protocol TokenIteratorProtocol: Sequence, IteratorProtocol where Element == Int {
    var maxTokens: Int? { get }
    var tokenCount: Int { get }
    var promptPrefillTime: TimeInterval { get }
    var state: LMOutput.State? { get }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { get }
    var lastLogProbabilities: DeferredTokenLogProbabilities? { get }
    var evictedTokenCount: Int { get }
    var reasoningTokenCount: Int? { get }

    /// Records a token included in the generated completion.
    mutating func recordEmittedToken(_ token: Int)
    mutating func discardGeneratedToken()
}

/// Internal lifecycle capability for iterators that retain generation work
/// which must be reconciled after the token loop stops.
protocol GenerationFinalizingTokenIterator: TokenIteratorProtocol {
    mutating func finalizeGeneration()
}

extension TokenIteratorProtocol {
    public var state: LMOutput.State? { nil }
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { nil }
    public var lastLogProbabilities: DeferredTokenLogProbabilities? { nil }
    public var evictedTokenCount: Int { 0 }
    public var reasoningTokenCount: Int? { nil }
    public mutating func recordEmittedToken(_ token: Int) {}
    public mutating func discardGeneratedToken() {}
}

/// Normalized logits shared by reporting and filtered sampling.
private struct LogProbabilityDistribution {
    let values: MLXArray

    init(logits: MLXArray) {
        var logits = logits
        if logits.dtype == .bfloat16 || logits.dtype == .float16 {
            logits = logits.asType(.float32)
        }
        self.values = logSoftmax(logits)
    }

    func recording(token: MLXArray, topK: Int) -> DeferredTokenLogProbabilities {
        DeferredTokenLogProbabilities(logProbabilities: values, token: token, topK: topK)
    }
}

/// Log probabilities for one generated token that are still on the GPU.
///
/// ``TokenIterator`` evaluates them with the decode step that samples the token.
/// Handlers that ignore them skip the GPU-to-host copy. MLX arrays are not
/// `Sendable`, so call ``materialize()`` on the generation worker and send the result.
public struct DeferredTokenLogProbabilities {
    let token: MLXArray
    let chosenLogProbability: MLXArray
    let topTokenIDs: MLXArray?
    let topLogProbabilities: MLXArray?
    let entropy: MLXArray

    init(logProbabilities: MLXArray, token: MLXArray, topK: Int) {
        self.token = token
        // Cast to the read types in the graph: a cast at read time is new GPU
        // work that waits behind the decode step already in flight.
        let tokenIndices = token[0..., .newAxis]
        self.chosenLogProbability = takeAlong(logProbabilities, tokenIndices, axis: -1)
            .asType(.float32)
        self.entropy = Self.entropy(of: logProbabilities)

        let count = Swift.min(Swift.max(topK, 0), logProbabilities.dim(-1))
        guard count > 0 else {
            self.topTokenIDs = nil
            self.topLogProbabilities = nil
            return
        }

        let unorderedTokenIDs: MLXArray
        if count == logProbabilities.dim(-1) {
            unorderedTokenIDs = argSort(-logProbabilities, axis: -1)
        } else {
            unorderedTokenIDs =
                argPartition(
                    -logProbabilities, kth: count - 1, axis: -1)[.ellipsis, ..<count]
        }
        let unorderedLogProbabilities = takeAlong(
            logProbabilities, unorderedTokenIDs, axis: -1)
        let order = argSort(-unorderedLogProbabilities, axis: -1)
        self.topTokenIDs = takeAlong(unorderedTokenIDs, order, axis: -1).asType(.int32)
        self.topLogProbabilities = takeAlong(unorderedLogProbabilities, order, axis: -1)
            .asType(.float32)
    }

    private init(
        token: MLXArray, chosenLogProbability: MLXArray,
        topTokenIDs: MLXArray?, topLogProbabilities: MLXArray?, entropy: MLXArray
    ) {
        self.token = token
        self.chosenLogProbability = chosenLogProbability
        self.topTokenIDs = topTokenIDs
        self.topLogProbabilities = topLogProbabilities
        self.entropy = entropy
    }

    /// The entropy of each row of normalized log probabilities, in nats.
    ///
    /// Sums in `float32`: a `float16` sum over a large vocabulary loses precision. A token
    /// with probability zero adds nothing, so a masked logit cannot give `0 * -inf = NaN`.
    private static func entropy(of logProbabilities: MLXArray) -> MLXArray {
        let logProbabilities = logProbabilities.asType(.float32)
        let probabilities = exp(logProbabilities)
        let terms = MLX.where(probabilities .> 0, probabilities * logProbabilities, 0)
        return -terms.sum(axis: -1)
    }

    /// Records the log probabilities of tokens, one row of logits per token.
    ///
    /// One batch serves every row and evaluates in the background, so a speculative round
    /// pays one normalization for the tokens it emits, outside its accept loop.
    ///
    /// - Parameters:
    ///   - tokens: The sampled tokens, in emission order, one or more per array.
    ///   - logits: The logits to report for each token, one row per token.
    ///   - topK: The candidates to report per token; `nil` records nothing.
    /// - Returns: One value per token, or none when `topK` is `nil`.
    static func recording(
        _ tokens: [MLXArray], from logits: [MLXArray], topK: Int?
    ) -> [DeferredTokenLogProbabilities] {
        guard let topK, !tokens.isEmpty else { return [] }
        let tokens = concatenated(tokens.map { $0.flattened() })
        let batch = LogProbabilityDistribution(
            logits: concatenated(logits.map { $0.reshaped(-1, $0.dim(-1)) })
        ).recording(token: tokens, topK: topK)
        let rows = (0 ..< tokens.dim(0)).map { row in
            DeferredTokenLogProbabilities(
                token: batch.token[row ..< row + 1],
                chosenLogProbability: batch.chosenLogProbability[row ..< row + 1],
                topTokenIDs: batch.topTokenIDs?[row ..< row + 1],
                topLogProbabilities: batch.topLogProbabilities?[row ..< row + 1],
                entropy: batch.entropy[row ..< row + 1])
        }
        // Evaluate the row views too: each unevaluated view read later is a GPU sync.
        asyncEval(rows.flatMap { [$0.token] + $0.arrays })
        return rows
    }

    var arrays: [MLXArray] {
        [chosenLogProbability, topTokenIDs, topLogProbabilities, entropy].compactMap { $0 }
    }

    /// Copies the values from the GPU into a `Sendable` value.
    public func materialize() -> GenerateTokenLogProbabilities {
        let materializedTopLogProbabilities: [GenerateTokenLogProbability]
        if let topTokenIDs, let topLogProbabilityValues = topLogProbabilities {
            materializedTopLogProbabilities = zip(
                topTokenIDs.asArray(Int32.self),
                topLogProbabilityValues.asArray(Float.self)
            )
            .map { token, logProbability in
                GenerateTokenLogProbability(token: Int(token), logProbability: logProbability)
            }
        } else {
            materializedTopLogProbabilities = []
        }

        return GenerateTokenLogProbabilities(
            chosen: .init(
                token: token.item(Int.self),
                logProbability: chosenLogProbability.item(Float.self)),
            topLogProbabilities: materializedTopLogProbabilities,
            entropy: entropy.item(Float.self))
    }
}

/// The cache and model state a prefill passed through, for a caller that returns to them later.
package struct PrefillCheckpoint {
    package let cache: KVCacheStorage.Checkpoint
    package let state: LMOutput.State?
}

extension LanguageModel {
    /// Evaluates `input` into `cache` without sampling, so the cache ends at its last position.
    ///
    /// - Returns: the model state to continue from, as a ``TokenIterator`` carries it.
    package func prefill(
        _ input: LMInput, into cache: KVCacheStorage, state: LMOutput.State?,
        parameters: PrefillParameters
    ) throws -> LMOutput.State? {
        let length = input.text.cacheSequenceLength
        switch try prepare(input, cache: cache.cache, state: state, prefill: parameters) {
        case .tokens(let remaining):
            cache.commitProcessedTokens(length - remaining.cacheSequenceLength)
            var state = state
            if remaining.cacheSequenceLength > 0 {
                // Only the cache writes are evaluated; the logits are never read.
                let nextState = withPreparedCache(cache.cache, lengths: remaining.sequenceLengths) {
                    if let pipelined = self as? any PipelineParallelModel,
                        pipelined.pipelineStage != nil
                    {
                        return pipelined.prefillStep(
                            remaining[text: .newAxis],
                            cache: cache.cache.isEmpty ? nil : cache.cache,
                            state: state)
                    }
                    return nextTokenLogits(
                        remaining[text: .newAxis], cache: cache.cache.isEmpty ? nil : cache.cache,
                        state: state
                    ).state
                }
                cache.commitProcessedTokens(remaining.cacheSequenceLength)
                state = nextState
            }
            parameters.progress?(input.text.tokens.size, input.text.tokens.size)
            return state
        case .logits(let output):
            cache.commitProcessedTokens(length)
            return output.state
        }
    }
}

/// Generator of tokens.
///
/// This is typically used via a call to ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>`.
///
/// To use it directly:
///
/// ```swift
/// let generateParameters: GenerateParameters
/// let input: LMInput
/// let model: LanguageModel
///
/// let iterator = try TokenIterator(input: input, model: model, parameters: generateParameters)
///
/// for token in iterator {
///     ...
/// }
/// ```
///
/// Tokens are integers that can be passed through a `Tokenizer` or ``StreamingDetokenizer`` to produce Strings.
///
/// Port of `generate_step()` from https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/utils.py
///
/// Note: this uses `asyncEval()` and there may be an async evaluation running after a call to `next()`.
public struct TokenIterator: TokenIteratorProtocol {
    let model: any LanguageModel

    /// Per-call model state (e.g. M-RoPE rope deltas), seeded from the
    /// initializer's `state`, replaced by prefill, then threaded through
    /// every decode step. A caller continuing this cache later (as
    /// ``ChatSession`` does across turns) reads it back after generation
    /// and seeds the next iterator with it.
    public internal(set) var state: LMOutput.State?

    var y: LMInput.Text
    let cacheStorage: KVCacheStorage
    var cache: [KVCache] {
        get { cacheStorage.cache }
        set { cacheStorage.replace(with: newValue) }
    }
    var processor: LogitProcessor?
    let sampler: LogitSampler
    let logProbabilityTopK: Int?
    let logProbabilitySource: LogProbabilitySource

    /// Whether reported log probabilities read the logits before the processor.
    private var reportsModelLogits: Bool {
        logProbabilityTopK != nil && logProbabilitySource == .model
    }

    var deferredLogProbabilities: DeferredTokenLogProbabilities?

    /// Log probabilities for the token returned by the most recent ``next()`` call.
    public private(set) var lastLogProbabilities: DeferredTokenLogProbabilities?

    public var tokenCount = 0
    public let maxTokens: Int?

    public var evictedTokenCount: Int {
        KVCacheTree.leaves(in: cache).map(\.cache.evictedTokenCount).max() ?? 0
    }

    public var reasoningTokenCount: Int? {
        (processor as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
    }

    var kvCachePlan: KVCachePlan { cacheStorage.plan }

    // Internal metrics
    public var promptPrefillTime: TimeInterval = 0.0

    /// The cache and model state at each position prefill was asked to stop at, in order.
    package private(set) var prefillCheckpoints: [PrefillCheckpoint] = []

    /// Initialize a `TokenIterator` with the given tokens. Note: this has been
    /// replaced with ``init(input:model:cache:state:parameters:components:)``.
    ///
    /// - Parameters:
    ///   - prompt: the prompt tokens
    ///   - model: the ``LanguageModel``
    ///   - cache: optional ``KVCache``
    ///   - parameters: the generation parameters
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    @available(*, deprecated, message: "please use init(input:model:cache:parameters:)")
    public init(
        prompt: MLXArray, model: any LanguageModel, cache: [KVCache]? = nil,
        parameters: GenerateParameters, components: GenerationComponents = .init()
    ) throws {
        let plan = try parameters.kvCachePlan()
        try self.init(
            input: .init(text: .init(tokens: prompt)), model: model,
            cacheStorage: KVCacheStorage(
                cache ?? (try model.newCache(parameters: parameters)), plan: plan),
            parameters: parameters, components: components)
    }

    /// Initialize a `TokenIterator` with the given input.
    ///
    /// If more control is needed over the generation,
    /// ``init(input:model:cache:state:processor:sampler:prefill:maxTokens:)``
    /// allows a caller to specify ``LogitProcessor`` and ``LogitSampler``
    /// directly.
    ///
    /// - Parameters:
    ///   - input: language model input
    ///   - model: the ``LanguageModel``
    ///   - cache: optional ``KVCache``
    ///   - state: optional per-call model state carried over from earlier
    ///     evaluation against `cache` (e.g. by a caller resuming a session)
    ///   - parameters: the generation parameters
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    public init(
        input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
        state: LMOutput.State? = nil,
        parameters: GenerateParameters, components: GenerationComponents = .init()
    ) throws {
        let plan = try parameters.kvCachePlan()
        try self.init(
            input: input, model: model,
            cacheStorage: KVCacheStorage(
                cache ?? (try model.newCache(parameters: parameters)), plan: plan),
            state: state, parameters: parameters, components: components)
    }

    package init(
        input: LMInput, model: any LanguageModel,
        cacheStorage: KVCacheStorage,
        state: LMOutput.State? = nil,
        parameters: GenerateParameters,
        components: GenerationComponents = .init(),
        checkpointsAt checkpointPositions: [Int] = [],
        checkpointsBeforeRemainder: Bool = false
    ) throws {
        let kvCachePlan = cacheStorage.plan
        let cacheStorage = try kvCachePlan.validated(cacheStorage)

        self.model = model
        self.state = state
        self.y = input.text
        self.cacheStorage = cacheStorage

        try components.validate(parameters: parameters)
        self.processor = components.logitProcessor(parameters: parameters, model: model)
        var samplingParameters = parameters
        if let stage = (model as? any PipelineParallelModel)?.pipelineStage,
            stage.size > 1,
            samplingParameters.temperature > 0,
            samplingParameters.seed == nil
        {
            samplingParameters.seed = stage.broadcastSeed()
        }
        self.sampler = samplingParameters.sampler()
        self.logProbabilityTopK = parameters.logProbabilities.map { Swift.max($0, 0) }
        self.logProbabilitySource = parameters.logProbabilitySource
        self.maxTokens = parameters.maxTokens

        self.promptPrefillTime = try measure {
            try prepare(
                input: input, prefill: parameters.prefill, checkpointsAt: checkpointPositions,
                checkpointsBeforeRemainder: checkpointsBeforeRemainder)
        }
    }

    /// Initialize a `TokenIterator` with the given input and logit handling.
    ///
    /// - Parameters:
    ///   - input: language model input
    ///   - model: the ``LanguageModel``
    ///   - cache: optional ``KVCache``
    ///   - state: optional per-call model state carried over from earlier
    ///     evaluation against `cache` (e.g. by a caller resuming a session)
    ///   - processor: the logit processor
    ///   - sampler: the logit sampler
    ///   - prefill: prefill parameters (step size, chunking, progress)
    ///   - maxTokens: maximum number of tokens to generate
    public init(
        input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
        state: LMOutput.State? = nil,
        processor: LogitProcessor?, sampler: LogitSampler,
        prefill: PrefillParameters = .init(),
        maxTokens: Int? = nil
    ) throws {
        self.model = model
        self.state = state
        self.y = input.text
        self.cacheStorage = KVCacheStorage(
            try cache ?? model.newCache(parameters: nil), plan: .disabled)

        self.processor = processor
        self.sampler = sampler
        self.logProbabilityTopK = nil
        self.logProbabilitySource = .processed
        self.maxTokens = maxTokens

        self.promptPrefillTime = try measure {
            try prepare(input: input, prefill: prefill)
        }
    }

    @available(
        *, deprecated,
        renamed: "init(input:model:cache:state:processor:sampler:prefill:maxTokens:)",
        message:
            "prefill now defaults to balanced chunking; use prefill.chunking = .remainder for the legacy chunk boundaries"
    )
    public init(
        input: LMInput, model: any LanguageModel, cache: [KVCache]? = nil,
        state: LMOutput.State? = nil,
        processor: LogitProcessor?, sampler: LogitSampler, prefillStepSize: Int?,
        maxTokens: Int? = nil
    ) throws {
        try self.init(
            input: input, model: model, cache: cache, state: state,
            processor: processor, sampler: sampler,
            prefill: .init(stepSize: prefillStepSize), maxTokens: maxTokens)
    }

    /// - Parameters:
    ///   - checkpointPositions: ascending positions in `input` where prefill stops to
    ///     record ``prefillCheckpoints``. The input must then be text only.
    ///   - checkpointsBeforeRemainder: also record a checkpoint where the model's prefill
    ///     leaves the tokens the first step evaluates. The prefill already stops there, so
    ///     its chunks stay the same.
    mutating func prepare(
        input: LMInput, prefill: PrefillParameters = .init(),
        checkpointsAt checkpointPositions: [Int] = [],
        checkpointsBeforeRemainder: Bool = false
    ) throws {
        processor?.prompt(input.text.tokens)
        prefill.prefix?(cacheStorage.processedTokenCount)
        var input = input
        var prefill = prefill
        if !checkpointPositions.isEmpty, prefill.chunking == .balanced {
            (input, prefill) = try prefillToCheckpoints(
                input, at: checkpointPositions, prefill: prefill)
        }
        let inputLength = input.text.cacheSequenceLength

        switch try model.prepare(input, cache: cache, state: state, prefill: prefill) {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "LanguageModel.prepare returned more tokens than it received")
            cacheStorage.commitProcessedTokens(inputLength - remainingLength)
            if checkpointsBeforeRemainder, remainingLength > 0, remainingLength < inputLength {
                try recordPrefillCheckpoint()
            }
            y = tokens

            // evaluate the remainder of the prompt -- this primes the pump
            let token = step(previous: y)
            y = .init(tokens: token)
            evaluateTokenAndLogProbabilities(y.tokens)

            // the model reported per-chunk progress; the remainder it left to us
            // completes the prompt (models returning .logits report their own terminal)
            let total = input.text.tokens.size
            prefill.progress?(total, total)

        case .logits(let result):
            cacheStorage.commitProcessedTokens(inputLength)
            // carry the prefill state into decode, as step(previous:) does for later steps
            self.state = result.state
            y = .init(tokens: convertToToken(logits: result.logits))
            evaluateTokenAndLogProbabilities(y.tokens)

            break
        }

        try kvCachePlan.applyAndValidate(to: cacheStorage)
    }

    /// Prefills `input` up to each of `positions`, records ``prefillCheckpoints`` there, and
    /// returns the rest of the input with the parameters to prefill it as the remainder of one
    /// prefill.
    private mutating func prefillToCheckpoints(
        _ input: LMInput, at positions: [Int], prefill: PrefillParameters
    ) throws -> (LMInput, PrefillParameters) {
        precondition(
            input.image == nil && input.video == nil && input.audio == nil
                && input.text.mask == nil,
            "a prefill checkpoint splits text-only input")
        let total = input.text.cacheSequenceLength
        precondition(
            positions.allSatisfy { (0 ..< total).contains($0) },
            "a prefill checkpoint leaves at least the last input token to sample from")
        precondition(
            zip(positions, positions.dropFirst()).allSatisfy { $0 < $1 },
            "prefill checkpoints are ascending")

        var start = 0
        for position in positions {
            if position > start {
                state = try model.prefill(
                    LMInput(text: input.text[.ellipsis, start ..< position]), into: cacheStorage,
                    state: state, parameters: prefill.pass(after: start, of: total))
            }
            try recordPrefillCheckpoint()
            start = position
        }
        return (
            LMInput(text: input.text[.ellipsis, start...]),
            prefill.pass(after: start, of: total)
        )
    }

    private mutating func recordPrefillCheckpoint() throws {
        if kvCachePlan.requiresRealizedCheckpoint {
            try kvCachePlan.applyAndValidate(to: cacheStorage)
        }
        if let checkpoint = cacheStorage.checkpoint() {
            prefillCheckpoints.append(PrefillCheckpoint(cache: checkpoint, state: state))
        }
    }

    mutating func convertToToken(logits: MLXArray) -> MLXArray {
        // process the logits (one hot array of possible tokens)
        let modelLogits = logits[0..., -1, 0...]
        let logits =
            processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
            ?? modelLogits

        // Filtered sampling already normalizes logits, so reuse that distribution.
        let y: MLXArray
        if let logProbabilityTopK {
            let distribution = LogProbabilityDistribution(logits: logits)
            if let sampler = sampler as? TopPSampler {
                y = sampler.sample(logProbabilities: distribution.values)
            } else {
                y = sampler.sample(logits: logits)
            }
            let reported =
                processor == nil || logProbabilitySource == .processed
                ? distribution : LogProbabilityDistribution(logits: modelLogits)
            self.deferredLogProbabilities = reported.recording(
                token: y, topK: logProbabilityTopK)
        } else {
            self.deferredLogProbabilities = nil
            y = sampler.sample(logits: logits)
        }

        processor?.didSample(token: y)

        return y
    }

    private func evaluateTokenAndLogProbabilities(_ token: MLXArray) {
        if let deferredLogProbabilities {
            asyncEval([token] + deferredLogProbabilities.arrays)
        } else {
            asyncEval(token)
        }
    }

    /// Evaluate the next token and return the new token (y), updating cache state
    mutating func step(previous: LMInput.Text) -> MLXArray {
        let result = withPreparedCache(cache, lengths: previous.sequenceLengths) {
            model.nextTokenLogits(
                previous[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: state)
        }
        cacheStorage.commitProcessedTokens(previous.cacheSequenceLength)
        self.state = result.state

        // Apply dynamic cache quantization after each step
        kvCachePlan.apply(to: cacheStorage)

        return convertToToken(logits: result.logits)
    }

    mutating public func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }

        // Drain autoreleased MLX temporaries every step: a full model forward
        // produces hundreds of autoreleased wrapper objects, and the token
        // loop never returns to a pool boundary on its own; without this,
        // long generations grow host memory without bound.
        return autoreleasepool {
            // save current value -- this will be returned
            let previousY = y
            let previousLogProbabilities = deferredLogProbabilities

            // compute the next state and async eval the next token
            let token = step(previous: previousY)
            y = .init(tokens: token)
            // A step's cache update feeds the next token, so evaluating the token
            // settles it. Caches can also hold state outside that graph, so the
            // whole cache state is evaluated with the token on settling steps.
            // Evaluating it on every step costs up to 3% of decode throughput.
            let settles = tokenCount % 256 == 0
            var arrays = [token]
            if settles { arrays += cache.flatMap { $0.state } }
            if let deferredLogProbabilities { arrays += deferredLogProbabilities.arrays }
            asyncEval(arrays)

            // Periodically return freed buffers that cannot be reused (odd or
            // monotonically growing sizes accumulate in the pool otherwise).
            // Matches mlx-lm, which also clears on the first token, after prefill.
            if settles {
                MLX.Memory.clearCache()
            }

            tokenCount += 1

            lastLogProbabilities = previousLogProbabilities
            return previousY.tokens.item(Int.self)
        }
    }

    public mutating func recordEmittedToken(_ token: Int) {
        processor?.didEmit(token: token)
    }
}

extension TokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        processor?.finalizeGeneration()
    }
}

/// Generator of tokens using speculative decoding.
///
/// This is typically used via a call to ``generate(input:cache:state:parameters:context:draftModel:draftCache:numDraftTokens:components:wiredMemoryTicket:tools:)``
/// returning `AsyncStream<Generation>`.
///
/// To use it directly:
///
/// ```swift
/// let generateParameters: GenerateParameters
/// let input: LMInput
/// let mainModel: LanguageModel
/// let draftModel: LanguageModel
///
/// let iterator = try SpeculativeTokenIterator(
///     input: input, mainModel: mainModel, draftModel: draftModel,
///     parameters: generateParameters, numDraftTokens: 2)
///
/// for token in iterator {
///     ...
/// }
/// ```
///
/// Tokens are integers that can be passed through a `Tokenizer` or ``StreamingDetokenizer`` to produce Strings.
///
/// Port of `speculative_generate_step()` from https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py
public struct SpeculativeTokenIterator: TokenIteratorProtocol {

    var y: LMInput.Text
    var draftY: LMInput.Text

    let mainModel: any LanguageModel
    let draftModel: any LanguageModel

    /// Model state carried by the main model, as ``TokenIterator/state``.
    ///
    /// Seeded from `mainState` and updated by prefill and each verification pass. Read it from
    /// the same iterator value you generate with: this is a struct, so a copy would not observe
    /// later mutations.
    ///
    /// > Note: a rejected proposal trims KV rows, so only state a decode step does not rewrite
    /// > survives speculation. The vision models' M-RoPE anchors qualify — they position from the
    /// > cache offset, which the same trim rewinds.
    public internal(set) var state: LMOutput.State?
    /// Model state carried by the draft model across rounds, as ``state`` is for the main model.
    var draftState: LMOutput.State?
    let mainCacheStorage: KVCacheStorage
    let draftCacheStorage: KVCacheStorage
    var mainCache: [KVCache] {
        get { mainCacheStorage.cache }
        set { mainCacheStorage.replace(with: newValue) }
    }
    var draftCache: [KVCache] {
        get { draftCacheStorage.cache }
        set { draftCacheStorage.replace(with: newValue) }
    }
    var kvCachePlan: KVCachePlan { mainCacheStorage.plan }

    var processor: LogitProcessor?
    let sampler: LogitSampler
    let logProbabilityTopK: Int?
    let logProbabilitySource: LogProbabilitySource

    /// Whether reported log probabilities read the logits before the processor.
    private var reportsModelLogits: Bool {
        logProbabilityTopK != nil && logProbabilitySource == .model
    }

    /// Log probabilities for the token returned by the most recent ``next()`` call.
    public private(set) var lastLogProbabilities: DeferredTokenLogProbabilities?

    public var tokenCount: Int { telemetry.emittedTokenCount }
    public let maxTokens: Int?
    let numDraftTokens: Int

    // Buffer of accepted tokens from the current speculation round
    private var pendingTokens = [Int]()
    /// The verifier's log probabilities for `pendingTokens`, when requested.
    private var pendingLogProbabilities = [DeferredTokenLogProbabilities]()
    private var pendingIndex = 0
    /// Pending tokens already represented by each cache. The final token in a
    /// speculative round is sampled from the verifier logits but is not fed
    /// back into either model yet, so it is deliberately excluded.
    private var mainCommittedPendingTokenCount = 0
    private var draftCommittedPendingTokenCount = 0
    /// Prompt tokens at the front of `draftY` that the draft has not read yet. The first round
    /// reads them with the token the main model sampled during prefill.
    private var draftPromptTokensPending = 0

    /// Why speculation stopped and the rest of the stream decodes one token at a time, or `nil`
    /// while rounds are still speculative. Engaged when a cache can neither stage nor trim a
    /// round: generation stays correct, it just stops speculating.
    private(set) var passthroughReason: String?

    // Internal metrics
    public var promptPrefillTime: TimeInterval = 0.0
    private var telemetry = SpeculativeDecodingTelemetry()
    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        telemetry.roundCount > 0 ? telemetry : nil
    }

    public var evictedTokenCount: Int {
        KVCacheTree.leaves(in: mainCache).map(\.cache.evictedTokenCount).max() ?? 0
    }

    public var reasoningTokenCount: Int? {
        (processor as? any GenerationReasoningTokenCounting)?.generationReasoningTokenCount
    }

    public mutating func recordEmittedToken(_ token: Int) {
        processor?.didEmit(token: token)
    }

    public mutating func discardGeneratedToken() {
        telemetry.discardGeneratedToken()
    }

    /// Initialize a `SpeculativeTokenIterator` with the given input.
    ///
    /// - Parameters:
    ///   - input: language model input
    ///   - mainModel: the main (verifier) ``LanguageModel``
    ///   - draftModel: the draft ``LanguageModel`` (must share the same tokenizer)
    ///   - mainCache: optional ``KVCache`` for the main model
    ///   - draftCache: optional ``KVCache`` for the draft model
    ///   - mainState: optional model state that belongs with `mainCache`
    ///   - parameters: the generation parameters
    ///   - numDraftTokens: number of tokens the draft model proposes per round
    ///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        draftModel: any LanguageModel,
        mainCache: [KVCache]? = nil,
        draftCache: [KVCache]? = nil,
        mainState: LMOutput.State? = nil,
        parameters: GenerateParameters,
        numDraftTokens: Int,
        components: GenerationComponents = .init()
    ) throws {
        guard !mainModel.capabilities.contains(.blockDiffusion) else {
            throw GenerateError.unsupportedSpeculativeDecoding(
                String(describing: type(of: mainModel)))
        }
        guard !draftModel.capabilities.contains(.blockDiffusion) else {
            throw GenerateError.unsupportedSpeculativeDecoding(
                String(describing: type(of: draftModel)))
        }

        let plan = try parameters.kvCachePlan()
        try self.init(
            input: input, mainModel: mainModel, draftModel: draftModel,
            mainCacheStorage: KVCacheStorage(
                mainCache ?? (try mainModel.newCache(parameters: parameters)), plan: plan),
            draftCacheStorage: KVCacheStorage(
                draftCache ?? (try draftModel.newCache(parameters: parameters)), plan: plan),
            mainState: mainState,
            parameters: parameters, numDraftTokens: numDraftTokens,
            components: components)
    }

    package init(
        input: LMInput,
        mainModel: any LanguageModel,
        draftModel: any LanguageModel,
        mainCacheStorage: KVCacheStorage,
        draftCacheStorage: KVCacheStorage,
        mainState: LMOutput.State? = nil,
        parameters: GenerateParameters,
        numDraftTokens: Int,
        components: GenerationComponents = .init()
    ) throws {
        if (mainModel as? any PipelineParallelModel)?.pipelineStage != nil
            || (draftModel as? any PipelineParallelModel)?.pipelineStage != nil
        {
            throw PipelineError.unsupportedOperation(
                "Speculative decoding is not supported on a pipeline-parallel model.")
        }
        let kvCachePlan = mainCacheStorage.plan
        precondition(
            draftCacheStorage.plan == kvCachePlan,
            "Speculative caches must use the same KV-cache plan")
        let mainCacheStorage = try kvCachePlan.validated(mainCacheStorage)
        let draftCacheStorage = try kvCachePlan.validated(draftCacheStorage)
        // Without draft tokens the draft cache is never read, and no round rewinds.
        if numDraftTokens > 0 {
            guard mainCacheStorage.processedTokenCount == draftCacheStorage.processedTokenCount
            else {
                throw KVCacheError(
                    message:
                        "Speculative caches must represent the same processed-token position.")
            }
            guard canTrimPromptCache(draftCacheStorage.cache) else {
                throw KVCacheError(
                    message: "Speculative decoding requires a trimmable draft KV cache.")
            }
        }
        // The main cache rewinds rejected drafts by trimming, or through a staged round once a
        // rotating cache has wrapped and stopped being trimmable. Probe with a round at the
        // width rounds will use, as `MTPSpeculativeTokenIterator` does, so this check cannot
        // drift from the leaf classification.
        if numDraftTokens > 0, !canTrimPromptCache(mainCacheStorage.cache) {
            guard
                let probe = mainCacheStorage.beginRound(
                    maximumPositions: numDraftTokens + 1)
            else {
                throw KVCacheError(
                    message:
                        "Speculative decoding requires a trimmable or stageable main KV cache.")
            }
            mainCacheStorage.rollback(probe)
        }

        self.y = input.text
        self.draftY = input.text
        self.mainModel = mainModel
        self.draftModel = draftModel

        self.mainCacheStorage = mainCacheStorage
        self.draftCacheStorage = draftCacheStorage
        self.state = mainState

        self.sampler = parameters.sampler()
        self.logProbabilityTopK = parameters.logProbabilities.map { Swift.max($0, 0) }
        self.logProbabilitySource = parameters.logProbabilitySource
        try components.validate(parameters: parameters)
        self.processor = components.logitProcessor(parameters: parameters, model: mainModel)

        self.maxTokens = parameters.maxTokens
        self.numDraftTokens = numDraftTokens

        self.promptPrefillTime = try measure {
            try prepare(input: input, prefill: parameters.prefill)
        }
    }

    /// Prefill both main and draft models with the prompt, priming caches for generation
    mutating func prepare(input: LMInput, prefill: PrefillParameters = .init()) throws {
        processor?.prompt(input.text.tokens)
        prefill.prefix?(mainCacheStorage.processedTokenCount)
        let inputLength = input.text.cacheSequenceLength

        // Prefill main model
        let mainSampledFirstToken: Bool
        switch try mainModel.prepare(
            input, cache: mainCache, state: state, prefill: prefill)
        {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "Main model prepare returned more tokens than it received")
            mainCacheStorage.commitProcessedTokens(inputLength - remainingLength)
            y = tokens
            mainSampledFirstToken = false
            // the remaining tokens are consumed by the first verify pass; the
            // prompt is as processed as prefill will make it
            let total = input.text.tokens.size
            prefill.progress?(total, total)
        case .logits(let result):
            mainCacheStorage.commitProcessedTokens(inputLength)
            let modelLogits = result.logits[0..., -1, 0...]
            let logits =
                processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
                ?? modelLogits
            let token = sampler.sample(logits: logits)
            processor?.didSample(token: token)
            y = .init(tokens: token)
            state = result.state
            // The verify pass only emits tokens *after* `y`, so the
            // prefill-sampled token must be queued here or the stream would
            // silently start at the second generated token.
            pendingTokens.append(token.item(Int.self))
            recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])
            mainSampledFirstToken = true
        }

        // Without draft tokens the draft is never asked for a proposal.
        guard numDraftTokens > 0 else {
            try kvCachePlan.applyAndValidate(to: mainCacheStorage)
            return
        }

        // Prefill draft model, don't call didSample here -- processor tracks main model's accepted sequence only
        // The draft prefill gets no progress callback: the main model's prefill
        // already reported the prompt, and a second pass would double-count it.
        var draftPrefill = prefill
        draftPrefill.progress = nil
        switch try draftModel.prepare(input, cache: draftCache, state: nil, prefill: draftPrefill)
        {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "Draft model prepare returned more tokens than it received")
            draftCacheStorage.commitProcessedTokens(inputLength - remainingLength)
            // When the main model sampled the first token, the draft reads it too: its first
            // proposal must be for the token after `y`. A vision processor's prompt has a batch
            // axis, the sampled token does not. The sampled token is visible in the mask.
            if mainSampledFirstToken {
                draftPromptTokensPending = remainingLength
                draftY = .init(
                    tokens: concatenated([tokens.tokens.reshaped(-1), y.tokens]),
                    mask: tokens.mask.map { mask in
                        concatenated(
                            [mask.reshaped(1, -1), MLXArray.ones([1, 1], dtype: mask.dtype)],
                            axis: 1)
                    })
            } else {
                draftY = tokens
            }
        case .logits(let result):
            // The draft read the whole prompt and its own next token is not used. It reads the
            // token the main model sampled, or, when the main model left the end of the prompt
            // for the first verify pass, steps back one token so that its first proposal is for
            // the token after the prompt.
            draftCacheStorage.commitProcessedTokens(inputLength)
            draftState = result.state
            if mainSampledFirstToken {
                draftY = y
            } else if draftCache.isEmpty || draftCacheStorage.trim(1) == 1 {
                draftY = .init(tokens: y.tokens.reshaped(-1)[(-1)...])
            } else {
                passthroughReason = "draft KV cache could not rewind to the main model's position"
            }
        }

        try kvCachePlan.applyAndValidate(to: mainCacheStorage)
        try kvCachePlan.applyAndValidate(to: draftCacheStorage)
    }

    /// Run one round of speculative decoding: draft, verify, accept/reject
    mutating func speculateRound() {
        let remaining = maxTokens.map { $0 - tokenCount } ?? Swift.max(numDraftTokens, 1)
        guard remaining > 0 else {
            return
        }
        // Without draft tokens to propose, a round is one plain decode step.
        guard numDraftTokens > 0, passthroughReason == nil else {
            plainRound()
            return
        }
        let numDraft = Swift.min(remaining, numDraftTokens)

        // Rewinding must be possible *before* anything is written. A staged round commits only
        // the accepted rows, so it stays exact after a rotating cache wraps and can no longer
        // trim; with no round available, fall back to trim only while every leaf can still take
        // back the width. After a `.tokens`-returning `prepare`, `y` is the whole remaining
        // prompt, so the width comes from `y` rather than from `numDraft` alone.
        let ySize = y.cacheSequenceLength
        let roundWidth = ySize + numDraft
        // A cache-less model has nothing to stage or rewind: an empty round
        // would report zero written positions and refuse any commit.
        let round =
            mainCache.isEmpty
            ? nil : mainCacheStorage.beginRound(maximumPositions: roundWidth)
        if round == nil,
            !mainCache.allSatisfy({ $0.isTrimmable(after: roundWidth) })
        {
            passthroughReason = "main KV cache can neither stage nor trim a speculative round"
            plainRound()
            return
        }

        // Draft generation: autoregressive loop with draft model
        var draftProcessor = processor?.copy()  // Copy to discard later
        var draftTokens = [MLXArray]()
        for _ in 0 ..< numDraft {
            let draftResult = draftModel(
                draftY[text: .newAxis], cache: draftCache, state: draftState)
            draftCacheStorage.commitProcessedTokens(draftY.cacheSequenceLength)
            draftPromptTokensPending = 0
            draftState = draftResult.state
            var draftLogits = draftResult.logits[0..., -1, 0...]
            draftLogits = draftProcessor?.process(logits: draftLogits) ?? draftLogits
            let draftToken = sampler.sample(logits: draftLogits)
            draftProcessor?.didSample(token: draftToken)
            asyncEval(draftToken)
            draftTokens.append(draftToken)
            draftY = .init(tokens: draftToken)
        }

        // Verification: main model processes proposals in one pass. With a
        // staged round the model runs against the round's presented caches;
        // the live entries stay untouched until the commit below.
        let verifyTokens = [y.tokens] + draftTokens
        let verifyInput = LMInput.Text(tokens: concatenated(verifyTokens))
        let verifyStart = verifyInput.tokens.dim(0) - (numDraft + 1)
        let mainResult = mainModel(
            verifyInput[text: .newAxis], cache: round?.caches ?? mainCache, state: state)
        if round == nil {
            mainCacheStorage.commitProcessedTokens(verifyInput.cacheSequenceLength)
        }
        let mainLogits = mainResult.logits
        let modelLogits = mainLogits[0..., verifyStart..., 0...].squeezed(axis: 0)
        state = mainResult.state

        let mainTokens: MLXArray
        let verifyLogits: MLXArray
        if var verifyProcessor = processor?.copy() {
            // Process each position sequentially so that the processor sees tokens sampled at earlier positions
            var sampled = [MLXArray]()
            var processed = [MLXArray]()
            for i in 0 ..< (numDraft + 1) {
                var logits = mainLogits[0..., verifyStart + i, 0...]
                logits = verifyProcessor.process(logits: logits)
                let token = sampler.sample(logits: logits)
                verifyProcessor.didSample(token: token)
                sampled.append(token)
                processed.append(logits)
            }
            mainTokens = concatenated(sampled)
            verifyLogits = concatenated(processed)
        } else {
            // Batch-sample all verify tokens from main model in one operation
            verifyLogits = modelLogits
            mainTokens = sampler.sample(logits: verifyLogits)
        }

        // Compare and accept proposed tokens
        eval(mainTokens, draftTokens)
        let mainTokensList = mainTokens.asArray(Int.self)
        let draftTokensList = concatenated(draftTokens).asArray(Int.self)
        var accepted = 0
        for i in 0 ..< numDraft {
            guard mainTokensList[i] == draftTokensList[i] else {
                break
            }

            processor?.didSample(token: draftTokens[i])
            pendingTokens.append(mainTokensList[i])
            accepted += 1
        }

        // Always emit the main model's token at position `accepted`
        // (either the correction token or the bonus token if all drafts matched)
        let finalToken = mainTokens[accepted ... accepted]
        processor?.didSample(token: finalToken)
        pendingTokens.append(mainTokensList[accepted])
        recordLogProbabilities(
            of: [mainTokens[0 ... accepted]], model: [modelLogits[0 ... accepted]],
            processed: [verifyLogits[0 ... accepted]])
        mainCommittedPendingTokenCount = accepted
        // When every draft is accepted the draft cache still trails the main
        // cache by one accepted token; `draftY` carries that token into the
        // next round. Otherwise both caches contain the accepted prefix.
        draftCommittedPendingTokenCount =
            accepted == numDraft ? Swift.max(accepted - 1, 0) : accepted

        telemetry.recordRound(
            drafted: numDraft,
            accepted: accepted,
            targetVerified: numDraft + 1
        )

        // Rewind caches for rejected tokens. Committing a staged round keeps what `y` carried
        // plus the accepted prefix and the correction token, drops the rejected tail without the
        // live caches ever holding it, and advances the processed-token timeline to match.
        if let round {
            mainCacheStorage.commit(round, retaining: ySize + accepted)
        } else {
            mainCacheStorage.trim(numDraft - accepted)
        }
        let draftTrimRequest = Swift.max(numDraft - accepted - 1, 0)
        if draftCacheStorage.trim(draftTrimRequest) < draftTrimRequest,
            !draftCache.isEmpty
        {
            // A draft cache that cannot rewind (its own window wrapped) would desynchronize
            // future proposals: stop speculating rather than draft from a corrupted history.
            passthroughReason = "draft KV cache could not rewind rejected drafts"
        }

        // Apply dynamic cache quantization after rewind
        kvCachePlan.apply(to: mainCacheStorage)
        kvCachePlan.apply(to: draftCacheStorage)

        // Set y/draftY for the next round
        y = .init(tokens: finalToken)
        draftY = .init(tokens: finalToken)

        // If all draft tokens were accepted, the draft model hasn't processed
        // the last accepted draft token yet. Feed it through to keep caches in sync.
        if accepted == numDraft {
            draftY = .init(
                tokens: concatenated([
                    draftTokens[numDraft - 1].reshaped([1]),
                    finalToken,
                ])
            )
        }
    }

    /// One non-speculative decode step for the sticky fallback: feed the last
    /// sampled token, sample the next, and commit exactly one position — no
    /// rewind is ever needed, so no rewindability is required.
    private mutating func plainRound() {
        // A prompt that `prepare` left with its batch axis is fed as it is. Only the last
        // position's logits are read, so the model may skip the others.
        let input = y.tokens.ndim == 1 ? y[text: .newAxis] : y
        let result = withPreparedCache(mainCache, lengths: y.sequenceLengths) {
            mainModel.nextTokenLogits(input, cache: mainCache, state: state)
        }
        mainCacheStorage.commitProcessedTokens(y.cacheSequenceLength)
        state = result.state
        telemetry.recordPlainStep()
        let modelLogits = result.logits[0..., -1, 0...]
        let logits =
            processor?.process(logits: modelLogits, keepingInput: reportsModelLogits)
            ?? modelLogits
        let token = sampler.sample(logits: logits)
        processor?.didSample(token: token)
        eval(token)
        pendingTokens.append(token.item(Int.self))
        recordLogProbabilities(of: [token], model: [modelLogits], processed: [logits])
        mainCommittedPendingTokenCount = 0
        draftCommittedPendingTokenCount = 0
        y = .init(tokens: token)
        kvCachePlan.apply(to: mainCacheStorage)
    }

    /// Records the verifier's log probabilities for tokens just queued in `pendingTokens`.
    private mutating func recordLogProbabilities(
        of tokens: [MLXArray], model: [MLXArray], processed: [MLXArray]
    ) {
        pendingLogProbabilities += DeferredTokenLogProbabilities.recording(
            tokens, from: logProbabilitySource.logits(model: model, processed: processed),
            topK: logProbabilityTopK)
    }

    /// Returns the next queued token and makes its log probabilities current.
    private mutating func dequeuePendingToken() -> Int {
        lastLogProbabilities =
            logProbabilityTopK == nil ? nil : pendingLogProbabilities[pendingIndex]
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        telemetry.recordGeneratedToken()
        return token
    }

    mutating public func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens {
            return nil
        }

        // Drain the pending buffer first
        if pendingIndex < pendingTokens.count {
            return dequeuePendingToken()
        }

        // Run a new speculation round. Pooled: a round runs draft + verify
        // forwards whose autoreleased MLX temporaries otherwise accumulate
        // across the whole generation.
        pendingTokens.removeAll(keepingCapacity: true)
        pendingLogProbabilities.removeAll(keepingCapacity: true)
        pendingIndex = 0
        mainCommittedPendingTokenCount = 0
        draftCommittedPendingTokenCount = 0
        autoreleasepool { speculateRound() }

        if pendingTokens.isEmpty {
            return nil
        }

        return dequeuePendingToken()
    }

}

extension SpeculativeTokenIterator: GenerationFinalizingTokenIterator {
    mutating func finalizeGeneration() {
        defer { processor?.finalizeGeneration() }
        // Stopping on the token the main model sampled during prefill leaves the rest of the
        // draft's prompt unread. Read it, so both caches hold the prompt.
        if draftPromptTokensPending > 0, passthroughReason == nil, !Task.isCancelled {
            let count = draftPromptTokensPending
            let prompt = LMInput.Text(
                tokens: draftY.tokens[0 ..< count], mask: draftY.mask?[0..., 0 ..< count])
            draftState =
                draftModel(prompt[text: .newAxis], cache: draftCache, state: draftState).state
            eval(draftCache)
            draftCacheStorage.commitProcessedTokens(count)
            draftPromptTokensPending = 0
        }

        // A round that accepted every draft left the last one for the next round to feed
        // (`draftY` carries it). Feed it now if it was returned, so both caches end together.
        if draftCommittedPendingTokenCount < mainCommittedPendingTokenCount,
            pendingIndex >= mainCommittedPendingTokenCount,
            passthroughReason == nil, !Task.isCancelled
        {
            let lastDraft = LMInput.Text(tokens: draftY.tokens[0 ..< 1])
            draftState =
                draftModel(lastDraft[text: .newAxis], cache: draftCache, state: draftState)
                .state
            eval(draftCache)
            draftCacheStorage.commitProcessedTokens(1)
            draftCommittedPendingTokenCount += 1
        }

        // Trim through the storages so the model-wide processed-token timeline
        // rewinds with the caches; `ChatSession` reconciles its ledger against
        // that timeline, not against per-entry offsets.
        let mainConsumed = Swift.min(pendingIndex, mainCommittedPendingTokenCount)
        let mainLookahead = mainCommittedPendingTokenCount - mainConsumed
        if mainLookahead > 0 {
            // The staged-round commit recorded how to take back positions a
            // trim cannot (a wrapped sliding-window ring); `rewindLastRound`
            // uses that record and falls back to a plain trim otherwise.
            mainCacheStorage.rewindLastRound(mainLookahead)
        }

        let draftConsumed = Swift.min(pendingIndex, draftCommittedPendingTokenCount)
        let draftLookahead = draftCommittedPendingTokenCount - draftConsumed
        if draftLookahead > 0 {
            draftCacheStorage.trim(draftLookahead)
        }
    }
}

/// Result of a call to a deprecated callback-based generate function.
public struct GenerateResult {

    /// Initializes a new `GenerateResult` instance.
    ///
    /// - Parameters:
    ///   - inputText: The input text used for generation.
    ///   - tokenIds: The array of generated token IDs.
    ///   - output: The generated output string.
    ///   - promptTime: The time taken to prompt the input.
    ///   - generateTime: The time taken to generate the output.
    public init(
        inputText: LMInput.Text, tokenIds: [Int], output: String, promptTime: TimeInterval,
        generateTime: TimeInterval
    ) {
        self.inputText = inputText
        self.tokenIds = tokenIds
        self.output = output
        self.promptTime = promptTime
        self.generateTime = generateTime
    }

    @available(*, deprecated, renamed: "init(inputText:tokenIds:output:promptTime:generateTime:)")
    public init(
        inputText: LMInput.Text, tokens: [Int], output: String, promptTime: TimeInterval,
        generateTime: TimeInterval
    ) {
        self.init(
            inputText: inputText, tokenIds: tokens, output: output, promptTime: promptTime,
            generateTime: generateTime)
    }

    /// input (prompt, images, etc.)
    public let inputText: LMInput.Text

    /// The token IDs of the input prompt.
    public var promptTokenIds: [Int] {
        inputText.tokens.asArray(Int.self)
    }

    @available(*, deprecated, renamed: "promptTokenIds")
    public var promptTokens: [Int] { promptTokenIds }

    /// Generated token IDs
    public let tokenIds: [Int]

    @available(*, deprecated, renamed: "tokenIds")
    public var tokens: [Int] { tokenIds }

    /// Output text
    public let output: String

    /// The number of tokens included in the input prompt.
    public var promptTokenCount: Int { inputText.tokens.size }

    /// The number of tokens generated by the language model.
    public var generationTokenCount: Int { tokenIds.count }

    /// Time to process the prompt (generate the first token)
    public let promptTime: TimeInterval

    /// Time to generate the remaining tokens
    public let generateTime: TimeInterval

    /// The number of tokens processed per second during the prompt phase.
    public var promptTokensPerSecond: Double {
        Double(inputText.tokens.size) / promptTime
    }

    /// The number of tokens generated per second during the generation phase.
    public var tokensPerSecond: Double {
        Double(tokenIds.count) / generateTime
    }

    public func summary() -> String {
        """
        Prompt:     \(promptTokenCount) tokens, \(promptTokensPerSecond.formatted()) tokens/s, \(promptTime.formatted())s
        Generation: \(generationTokenCount) tokens, \(tokensPerSecond.formatted()) tokens/s, \(generateTime.formatted())s
        """
    }
}

/// Action from token visitor callback in deprecated callback-based generate functions.
public enum GenerateDisposition: Sendable {
    /// Keep producing tokens until an EOS token is produced
    case more

    /// Stop producing tokens, e.g. a token limit has been hit
    case stop
}

private struct SynchronousGenerationLoopResult {
    let generatedTokenIds: [Int]
    let promptTime: TimeInterval
    let generateTime: TimeInterval
    let promptPrefillTime: TimeInterval
    let stopReason: GenerateStopReason
    let evictedTokenCount: Int
    let reasoningTokenCount: Int?
}

private func buildStopTokenIds(
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer
) -> Set<Int> {
    // Build complete EOS token set from all sources.
    var stopTokenIds = modelConfiguration.eosTokenIds
    if let tokenizerEOS = tokenizer.eosTokenId {
        stopTokenIds.insert(tokenizerEOS)
    }
    for token in modelConfiguration.extraEOSTokens {
        if let id = tokenizer.convertTokenToId(token) {
            stopTokenIds.insert(id)
        }
    }
    return stopTokenIds
}

private func runSynchronousGenerationLoop(
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: TokenIterator,
    didGenerate: (_ token: Int, _ generatedTokenIds: [Int]) -> GenerateDisposition
) -> SynchronousGenerationLoopResult {
    var start = Date.timeIntervalSinceReferenceDate
    var promptTime: TimeInterval = 0

    let stopTokenIds = buildStopTokenIds(
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer
    )

    var generatedTokenIds = [Int]()
    var iterator = iterator
    let tracksReasoningTokenCount = iterator.reasoningTokenCount != nil
    var stopReason: GenerateStopReason?

    while let token = autoreleasepool(invoking: { iterator.next() }) {
        // Compute the timing for the prompt.
        if promptTime == 0 {
            let now = Date.timeIntervalSinceReferenceDate
            promptTime = now - start
            start = now
        }

        // Check for end-of-sequence tokens.
        if token == tokenizer.unknownTokenId || stopTokenIds.contains(token) {
            stopReason = .stop
            break
        }

        generatedTokenIds.append(token)
        if tracksReasoningTokenCount {
            iterator.recordEmittedToken(token)
        }

        if didGenerate(token, generatedTokenIds) == .stop {
            stopReason = .cancelled
            break
        }
    }

    // If the iterator ends naturally, the max-token limit was reached.
    if stopReason == nil {
        if let maxTokens = iterator.maxTokens, iterator.tokenCount >= maxTokens {
            stopReason = .length
        } else {
            stopReason = .cancelled
        }
    }

    let now = Date.timeIntervalSinceReferenceDate
    let generateTime = now - start

    iterator.finalizeGeneration()
    let reasoningTokenCount = iterator.reasoningTokenCount.map {
        Swift.min(Swift.max($0, 0), generatedTokenIds.count)
    }

    // TokenIterator uses `asyncEval()` to keep the pipeline full. If the caller
    // exits the program right away, those tasks will still be executing and will
    // hit assertions as the mlx scheduler is torn down. Synchronize with the stream
    // to make sure it is complete.
    Stream.defaultStream.synchronize()

    return SynchronousGenerationLoopResult(
        generatedTokenIds: generatedTokenIds,
        promptTime: promptTime,
        generateTime: generateTime,
        promptPrefillTime: iterator.promptPrefillTime,
        stopReason: stopReason ?? .cancelled,
        evictedTokenCount: iterator.evictedTokenCount,
        reasoningTokenCount: reasoningTokenCount
    )
}

/// Given prompt tokens generate text using the given model and parameters.
///
/// ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>` is the preferred call.
///
/// - Parameters:
///   - promptTokens: tokenized prompt
///   - parameters: generation parameters
///   - model: model to evaluate
///   - tokenizer: tokenizer to convert tokens back into strings and recognize special tokens
///   - extraEOSTokens: any additional stop tokens
///   - didGenerate: visitor for the tokens as they are generated
@available(
    *, deprecated,
    message:
        "Use the AsyncStream-based generate(input:cache:state:parameters:context:) instead for better Swift concurrency support"
)
public func generate(
    promptTokens: [Int], parameters: GenerateParameters, model: any LanguageModel,
    tokenizer: Tokenizer,
    extraEOSTokens: Set<String>? = nil,
    didGenerate: ([Int]) -> GenerateDisposition
) throws -> GenerateResult {
    let tokens = MLXArray(promptTokens)
    let iterator = try TokenIterator(
        prompt: tokens, model: model, parameters: parameters)

    // this is a compatibility cover -- create the required values
    // for the iteration
    let input = LMInput(tokens: tokens)
    let configuration = ModelConfiguration(id: "stand-in", extraEOSTokens: extraEOSTokens ?? [])
    let context = ModelContext(
        configuration: configuration, model: model, processor: StandInUserInputProcessor(),
        tokenizer: tokenizer)

    return generate(
        input: input, context: context, iterator: iterator,
        didGenerate: didGenerate)
}

/// Generate tokens from an ``LMInput`` and a ``ModelContext``.
///
/// Prefer using ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>` instead.
///
/// - Parameters:
///   - input: prepared language model input
///   - parameters: parameters controlling the token generation
///   - context: model context (model and tokenizer)
///   - didGenerate: token visitor that can output tokens as they are generated and indicate early stop
/// - Returns: the generated output
@available(
    *, deprecated,
    message:
        "Use the AsyncStream-based generate(input:cache:state:parameters:context:) instead for better Swift concurrency support"
)
public func generate(
    input: LMInput, parameters: GenerateParameters, context: ModelContext,
    didGenerate: ([Int]) -> GenerateDisposition
) throws -> GenerateResult {
    let iterator = try TokenIterator(
        input: input, model: context.model, parameters: parameters)
    return generate(
        input: input, context: context, iterator: iterator,
        didGenerate: didGenerate)
}

/// Low-level token generation using a ``TokenIterator``.
///
/// ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>` is the preferred call.
///
/// - Parameters:
///   - input: prepared language model input
///   - context: model context (model and tokenizer)
///   - iterator: token iterator
///   - didGenerate: token visitor that can output tokens as they are generated and indicate early stop
/// - Returns: the generated output
@available(
    *, deprecated,
    message:
        "Use the AsyncStream-based generate(input:cache:state:parameters:context:) instead for better Swift concurrency support"
)
public func generate(
    input: LMInput, context: ModelContext,
    iterator: TokenIterator,
    didGenerate: ([Int]) -> GenerateDisposition
) -> GenerateResult {
    let result = runSynchronousGenerationLoop(
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator
    ) { _, generatedTokens in
        didGenerate(generatedTokens)
    }

    return GenerateResult(
        inputText: input.text, tokenIds: result.generatedTokenIds,
        output: context.tokenizer.decode(tokenIds: result.generatedTokenIds),
        promptTime: result.promptTime + result.promptPrefillTime,
        generateTime: result.generateTime
    )
}

/// Generate tokens from an ``LMInput`` and a ``ModelContext``.
///
/// Prefer using ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>` instead.
///
/// - Parameters:
///   - input: prepared language model input
///   - parameters: parameters controlling the token generation
///   - context: model context (model and tokenizer)
///   - didGenerate: token visitor that can output tokens as they are generated and indicate early stop
/// - Returns: Information about the generation
@available(
    *, deprecated,
    message:
        "Use the AsyncStream-based generate(input:cache:state:parameters:context:) instead for better Swift concurrency support"
)
public func generate(
    input: LMInput, parameters: GenerateParameters, context: ModelContext,
    didGenerate: (Int) -> GenerateDisposition
) throws -> GenerateCompletionInfo {
    let iterator = try TokenIterator(
        input: input, model: context.model, parameters: parameters)
    return generate(
        input: input, context: context, iterator: iterator,
        didGenerate: didGenerate)
}

/// Low-level token generation using a ``TokenIterator``.
///
/// ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)`` returning `AsyncStream<Generation>` is the preferred call.
///
/// - Parameters:
///   - input: prepared language model input
///   - context: model context (model and tokenizer)
///   - iterator: token iterator
///   - didGenerate: token visitor that can output tokens as they are generated and indicate early stop
/// - Returns: Information about the generation
@available(
    *, deprecated,
    message:
        "Use the AsyncStream-based generate(input:cache:state:parameters:context:) instead for better Swift concurrency support"
)
public func generate(
    input: LMInput, context: ModelContext,
    iterator: TokenIterator,
    didGenerate: (Int) -> GenerateDisposition
) -> GenerateCompletionInfo {
    let result = runSynchronousGenerationLoop(
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator
    ) { token, _ in
        didGenerate(token)
    }

    return GenerateCompletionInfo(
        promptTokenCount: input.text.tokens.size,
        generationTokenCount: result.generatedTokenIds.count,
        evictedTokenCount: result.evictedTokenCount,
        reasoningTokenCount: result.reasoningTokenCount,
        answerTokenCount: result.reasoningTokenCount.map {
            result.generatedTokenIds.count - $0
        },
        promptTime: result.promptTime + result.promptPrefillTime,
        generationTime: result.generateTime,
        stopReason: result.stopReason
    )
}

/// Generates tokens asynchronously using the provided language model input, parameters, and context.
///
/// This function initializes a `TokenIterator` with the given input, model, and generation parameters,
/// and then streams the token generation process via an `AsyncStream`. The resulting stream yields
/// instances of the `Generation` enum, which can represent text chunks, tool calls,
/// or summary completion information.
///
/// * Important: if the stream is terminated early (e.g. break from the loop) computation will continue
/// using the model, parameters, KVCache, etc. for some time (typically a few ms).  This is typically OK for
/// one-shot calls, but for "chat session" type calls consider using
/// ``generateTask(promptTokenCount:modelConfiguration:tokenizer:iterator:wiredMemoryTicket:tools:toolCallPolicy:reasoningPrimedInside:)``
/// so that the end of the generation task can be observed.
///
/// - Parameters:
///   - input: The input for the language model.
///   - cache: optional ``KVCache``
///   - state: optional model state saved with `cache`, as
///     ``PromptCacheSnapshot/state``. Pass it whenever `cache` came from a
///     snapshot: models that position from a carried anchor need it to place
///     later tokens correctly.
///   - parameters: The configuration options for token generation.
///   - context: The model context, including the model itself and associated tokenizer.
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination across
///     concurrent tasks. This is opt-in and only applied on GPU devices that support wired
///     memory control (macOS 15 / iOS 18 / tvOS 18 or newer).
///   - tools: Optional tool schemas used to parse tool-call arguments and authorize function names.
/// - Returns: An `AsyncStream` that emits `Generation` values, including generated text chunks (`.chunk`),
///   accepted tool calls (`.toolCall`), rejected tool-call attempts (`.rejectedToolCall`), and
///   completion information (`.info`).
/// - Throws: An error if the `TokenIterator` initialization fails due to invalid input or model configuration.
///
/// ### Example Usage:
/// ```swift
/// // Define the input, parameters, and context for token generation.
/// let generateParameters: GenerateParameters
/// let input: UserInput
/// let context: ModelContext
///
/// let lmInput = try context.processor.prepare(input: input)
///
/// // Call the generate function to get an AsyncStream.
/// let stream = try generate(input: lmInput, parameters: generateParameters, context: context)
///
/// // Process the stream asynchronously to handle text chunks and completion info.
/// for await generation in stream {
///     switch generation {
///     case .chunk(let text):
///         print("Generated text: \(text)")
///     case .reasoning(let text):
///         print("Thinking: \(text)")
///     case .info(let info):
///         print("Finished: \(info.tokensPerSecond) tokens/s.")
///     case .toolCall(let call):
///         print("Tool call: \(call.function.name)")
///     case .rejectedToolCall(let rejection):
///         print("Rejected tool call: \(rejection.reason)")
///     case .steering:
///         break
///     }
/// }
/// ```
public func generate(
    input: LMInput, cache: [KVCache]? = nil, state: LMOutput.State? = nil,
    parameters: GenerateParameters, context: ModelContext,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil
) throws -> AsyncStream<Generation> {
    // Read the prompt before the iterator queues its prefill, which this would wait for.
    let reasoningPrimedInside = promptPrimesReasoning(
        input: input, modelConfiguration: context.configuration, tokenizer: context.tokenizer)
    if let diffusionModel = context.model as? any BlockDiffusionLanguageModel {
        let iterator = try BlockDiffusionTokenIterator(
            input: input, model: diffusionModel, cache: cache, parameters: parameters,
            components: components)
        let (stream, _) = generateTask(
            promptTokenCount: input.text.tokens.size,
            modelConfiguration: context.configuration,
            tokenizer: context.tokenizer,
            iterator: iterator,
            wiredMemoryTicket: wiredMemoryTicket,
            tools: tools,
            toolCallPolicy: parameters.toolCallPolicy,
            reasoningPrimedInside: reasoningPrimedInside)
        return stream
    }

    let iterator = try makeTokenIterator(
        input: input, model: context.model, cache: cache, state: state,
        parameters: parameters, components: components)
    let (stream, _) = generateTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        tools: tools,
        toolCallPolicy: parameters.toolCallPolicy,
        reasoningPrimedInside: reasoningPrimedInside)
    return stream
}

/// Generates text and tool calls asynchronously using speculative decoding with a draft model.
///
/// This function uses a smaller draft model to propose tokens that are verified in batch
/// by the main model, potentially accelerating generation. The resulting stream yields
/// decoded text chunks, tool calls, and completion information. It has the same output as the
/// non-speculative ``generate(input:cache:state:parameters:context:components:wiredMemoryTicket:tools:)``.
///
/// Both models must share the same tokenizer.
///
/// ### Example Usage:
/// ```swift
/// let generateParameters: GenerateParameters
/// let input: UserInput
/// let mainContext: ModelContext
/// let draftModel: LanguageModel
///
/// let lmInput = try mainContext.processor.prepare(input: input)
///
/// let stream = try generate(
///     input: lmInput, parameters: generateParameters,
///     context: mainContext, draftModel: draftModel)
///
/// for await generation in stream {
///     switch generation {
///     case .chunk(let text):
///         print("Generated text: \(text)")
///     case .reasoning(let text):
///         print("Thinking: \(text)")
///     case .info(let info):
///         print("Finished: \(info.tokensPerSecond) tokens/s.")
///     case .toolCall(let call):
///         print("Tool call: \(call.function.name)")
///     case .rejectedToolCall(let rejection):
///         print("Rejected tool call: \(rejection.reason)")
///     case .steering:
///         break
///     }
/// }
/// ```
///
/// - Parameters:
///   - input: The input for the language model.
///   - cache: optional ``KVCache`` for the main model.
///   - state: optional model state saved with `cache`, as
///     ``PromptCacheSnapshot/state``. Pass it whenever `cache` came from a
///     snapshot: models that position from a carried anchor need it to place
///     later tokens correctly.
///   - parameters: The configuration options for token generation.
///   - context: The model context for the main (verifier) model.
///   - draftModel: The draft ``LanguageModel`` for speculative token proposals.
///   - draftCache: optional ``KVCache`` for the draft model.
///   - numDraftTokens: Number of tokens the draft model proposes per round (default: 2).
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination.
///   - tools: Optional tool schemas used to parse arguments and authorize function names.
/// - Returns: An `AsyncStream` that emits text, accepted or rejected tool calls, and completion
///   information as `Generation` values.
/// - Throws: An error if the iterator initialization fails.
public func generate(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    draftModel: any LanguageModel,
    draftCache: [KVCache]? = nil,
    numDraftTokens: Int = 2,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil
) throws -> AsyncStream<Generation> {
    // Read the prompt before the iterator queues its prefill, which this would wait for.
    let reasoningPrimedInside = promptPrimesReasoning(
        input: input, modelConfiguration: context.configuration, tokenizer: context.tokenizer)
    if context.model.capabilities.contains(.blockDiffusion)
        || draftModel.capabilities.contains(.blockDiffusion)
    {
        throw GenerateError.unsupportedSpeculativeDecoding(
            String(describing: type(of: context.model)))
    }

    let iterator = try SpeculativeTokenIterator(
        input: input,
        mainModel: context.model,
        draftModel: draftModel,
        mainCache: cache,
        draftCache: draftCache,
        mainState: state,
        parameters: parameters,
        numDraftTokens: numDraftTokens,
        components: components
    )
    let (stream, _) = generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: TextToolTokenLoopHandler(
            tokenizer: context.tokenizer,
            stopStrings: context.configuration.effectiveStopStrings,
            format: context.configuration.toolCallFormat ?? .json,
            tools: tools,
            toolCallPolicy: parameters.toolCallPolicy,
            reasoning: context.configuration.reasoningConfig.map {
                (config: $0, primedInside: reasoningPrimedInside)
            }
        )
    )
    return stream
}

@available(
    *, deprecated,
    message: "use a higher level generate() call or use generateTask() for fine grained control"
)
public func generate(
    input: LMInput, context: ModelContext,
    iterator: TokenIterator,
    wiredMemoryTicket: WiredMemoryTicket? = nil
) -> AsyncStream<Generation> {
    let (stream, _) = generateTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        reasoningPrimedInside: promptPrimesReasoning(
            input: input, modelConfiguration: context.configuration,
            tokenizer: context.tokenizer))
    return stream
}

/// Low-level token generation returning an `AsyncStream<Generation>` and a `Task`.
///
/// Accepts any ``TokenIteratorProtocol`` conformer, including ``TokenIterator`` and
/// ``SpeculativeTokenIterator``. Swift infers the concrete type at the call site.
///
/// * Important: if the stream is terminated early (e.g. break from the loop) computation will continue
/// using the model, parameters, KVCache, etc. for some time (typically a few ms).  Callers can await
/// the `task` to observe when the use of the parameters is complete.
///
/// - Parameters:
///   - promptTokenCount: number of tokens in the prompt
///   - modelConfiguration: model configuration (for EOS/extra EOS tokens and tool-call format)
///   - tokenizer: tokenizer (for EOS id, unknown token id, and detokenization)
///   - iterator: a token iterator conforming to ``TokenIteratorProtocol``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination.
///   - tools: Optional tool schemas used to parse tool-call arguments into their declared types.
///   - toolCallPolicy: Recovery and validation rules for generated tool calls.
///   - reasoningPrimedInside: whether the rendered prompt ends inside an open reasoning
///     block, which some families prefill (e.g. DeepSeek-R1's trailing `<think>`). Callers
///     holding the prompt should pass
///     ``ReasoningEventEmitter/promptEndsInsideReasoning(promptTokens:config:tokenizer:)``;
///     leaving it `false` would misroute a primed model's whole thought block into `.chunk`.
///     Check the whole rendered prompt, not only the part a prompt cache left to prefill.
/// - Returns: An `AsyncStream` that emits `Generation` values and a `Task`
public func generateTask<TOKEN: TokenIteratorProtocol>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming TOKEN,
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil,
    toolCallPolicy: ToolCallPolicy = .init(),
    reasoningPrimedInside: Bool = false
) -> (AsyncStream<Generation>, Task<Void, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: TextToolTokenLoopHandler(
            tokenizer: tokenizer,
            stopStrings: modelConfiguration.effectiveStopStrings,
            format: modelConfiguration.toolCallFormat ?? .json,
            tools: tools,
            toolCallPolicy: toolCallPolicy,
            reasoning: modelConfiguration.reasoningConfig.map {
                (config: $0, primedInside: reasoningPrimedInside)
            }
        )
    )
}

/// Internal variant used by `ChatSession` to keep its token-prefix record in
/// lockstep with the KV cache and receive the iterator's finalized
/// continuation state.
struct RecordedGenerationResult {
    let generatedTokens: [Int]
    let state: LMOutput.State?
    let mtpDrafterContinuation: MTPDrafterContinuation?
}

func generateTaskRecordingTokens<TOKEN: TokenIteratorProtocol>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming TOKEN,
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil,
    toolCallPolicy: ToolCallPolicy = .init(),
    reasoningPrimedInside: Bool = false,
    steering: SteeringControl? = nil
) -> (AsyncStream<Generation>, Task<SendableBox<RecordedGenerationResult>, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        tokenCollector: RecordingGeneratedTokens(),
        steering: steering,
        handler: TextToolTokenLoopHandler(
            tokenizer: tokenizer,
            stopStrings: modelConfiguration.effectiveStopStrings,
            format: modelConfiguration.toolCallFormat ?? .json,
            tools: tools,
            toolCallPolicy: toolCallPolicy,
            reasoning: modelConfiguration.reasoningConfig.map {
                (config: $0, primedInside: reasoningPrimedInside)
            }
        )
    )
}

/// Whether the rendered prompt ends inside an open reasoning block, for seeding the
/// token loop's reasoning scanner.
///
/// The prompt is decoded only when the model resolves a
/// ``ModelConfiguration/reasoningConfig``, and then only its tail: a prefilled
/// delimiter is the last thing a generation prompt writes, so copying a long prompt
/// out of its `MLXArray` to read the final few tokens would cost more than it saves.
func promptPrimesReasoning(
    input: LMInput, modelConfiguration: ModelConfiguration, tokenizer: Tokenizer
) -> Bool {
    guard let config = modelConfiguration.reasoningConfig else { return false }
    // Flatten first. VLM processors emit `[1, N]`, and a range subscript slices axis 0,
    // so slicing the unflattened array would take the batch axis, not the tokens.
    let tokens = input.text.tokens.flattened()
    guard tokens.size > 0 else { return false }
    var count = min(ReasoningEventEmitter.promptTailTokenCount, tokens.size)
    while true {
        let primed = ReasoningEventEmitter.promptEndsInsideReasoning(
            tailTokens: tokens[(tokens.size - count)...].asArray(Int.self),
            isWholePrompt: count == tokens.size,
            config: config, tokenizer: tokenizer)
        if let primed { return primed }
        count = min(tokens.size, count * 2)
    }
}

/// Records the same token ledger with a composed output handler.
func generateTaskRecordingTokens<Handler: TokenLoopHandler>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming any TokenIteratorProtocol,
    steering: SteeringControl? = nil,
    handler: consuming Handler
) -> (AsyncStream<Handler.Output>, Task<SendableBox<RecordedGenerationResult>, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        tokenCollector: RecordingGeneratedTokens(),
        steering: steering,
        handler: handler)
}

/// Generates raw token IDs asynchronously using the provided language model input, parameters, and context.
///
/// This is similar to `generate(input:cache:state:parameters:context:)`, but yields raw token IDs instead of decoded text/tool calls.
/// This is useful for downstream parsers that need access to token IDs directly.
///
/// - Parameters:
///   - input: The input for the language model.
///   - cache: optional ``KVCache``
///   - state: optional model state saved with `cache`, as
///     ``PromptCacheSnapshot/state``. Pass it whenever `cache` came from a
///     snapshot: models that position from a carried anchor need it to place
///     later tokens correctly.
///   - parameters: The configuration options for token generation.
///   - context: The model context, including the model itself and associated tokenizer.
///   - includeStopToken: when true, the terminating EOS/unknown token is yielded before finishing
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination across
///     concurrent tasks. This is opt-in and only applied on GPU devices that support wired
///     memory control (macOS 15 / iOS 18 / tvOS 18 or newer).
/// - Returns: An `AsyncStream` that emits `TokenGeneration` values.
public func generateTokens(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    includeStopToken: Bool = false,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> AsyncStream<TokenGeneration> {
    if let diffusionModel = context.model as? any BlockDiffusionLanguageModel {
        let iterator = try BlockDiffusionTokenIterator(
            input: input, model: diffusionModel, cache: cache, parameters: parameters,
            components: components)
        let (stream, _) = generateTokenTask(
            promptTokenCount: input.text.tokens.size,
            modelConfiguration: context.configuration,
            tokenizer: context.tokenizer,
            iterator: iterator,
            includeStopToken: includeStopToken,
            wiredMemoryTicket: wiredMemoryTicket
        )
        return stream
    }

    let iterator = try makeTokenIterator(
        input: input, model: context.model, cache: cache, state: state,
        parameters: parameters, components: components)
    let (stream, _) = generateTokenTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        includeStopToken: includeStopToken,
        wiredMemoryTicket: wiredMemoryTicket
    )
    return stream
}

/// Generates raw token IDs asynchronously using speculative decoding with a draft model.
///
/// This is similar to `generate(input:cache:state:parameters:context:draftModel:draftCache:numDraftTokens:components:wiredMemoryTicket:)`,
/// but yields raw token IDs instead of decoded text/tool calls.
///
/// Both models must share the same tokenizer.
///
/// - Parameters:
///   - input: The input for the language model.
///   - cache: optional ``KVCache`` for the main model.
///   - state: optional model state saved with `cache`, as
///     ``PromptCacheSnapshot/state``. Pass it whenever `cache` came from a
///     snapshot: models that position from a carried anchor need it to place
///     later tokens correctly.
///   - parameters: The configuration options for token generation.
///   - context: The model context for the main (verifier) model.
///   - draftModel: The draft ``LanguageModel`` for speculative token proposals.
///   - draftCache: optional ``KVCache`` for the draft model.
///   - numDraftTokens: Number of tokens the draft model proposes per round (default: 2).
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination.
/// - Returns: An `AsyncStream` that emits `TokenGeneration` values.
/// - Throws: An error if the iterator initialization fails.
public func generateTokens(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    draftModel: any LanguageModel,
    draftCache: [KVCache]? = nil,
    numDraftTokens: Int = 2,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> AsyncStream<TokenGeneration> {
    if context.model.capabilities.contains(.blockDiffusion)
        || draftModel.capabilities.contains(.blockDiffusion)
    {
        throw GenerateError.unsupportedSpeculativeDecoding(
            String(describing: type(of: context.model)))
    }

    let iterator = try SpeculativeTokenIterator(
        input: input,
        mainModel: context.model,
        draftModel: draftModel,
        mainCache: cache,
        draftCache: draftCache,
        mainState: state,
        parameters: parameters,
        numDraftTokens: numDraftTokens,
        components: components
    )
    let (stream, _) = generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: RawTokenLoopHandler()
    )
    return stream
}

/// Generates tokens asynchronously using MTP speculative decoding.
///
/// Parallel to ``generate(input:cache:state:parameters:context:draftModel:draftCache:numDraftTokens:components:wiredMemoryTicket:tools:)``
/// but for MTP drafters: the drafter shares K/V with the target model and
/// produces a block of `blockSize - 1` candidate tokens per round in a
/// single `draftBlock(...)` call. The drafter shares the target's
/// tokenizer (via `context.tokenizer`).
///
/// - Parameters:
///   - input: language model input for the main (verifier) model.
///   - cache: optional ``KVCache`` for the main model.
///   - parameters: generation parameters (sampling, max tokens, KV
///     quantization, etc.).
///   - context: model context for the main (verifier) model.
///   - mtpDrafter: the ``MTPDrafterModel``. The target is threaded through
///     ``MTPDrafterModel/draftBlock(target:lastToken:lastHidden:sharedKV:positionDeltas:queryOffset:blockSize:sampler:)``
///     per round; drafter instances hold no target-derived state and are safe
///     to share across iterators. Speculative rounds are staged and committed
///     rather than written and rewound, so a sliding-window model speculates
///     for the whole stream rather than only while total context stays inside
///     the window. If the target ever stops emitting drafter state — a KV
///     cache that quantizes mid-stream, say — the iterator logs once, reports
///     ``GenerateCompletionInfo/passthroughReason``, and finishes the stream
///     with ordinary single-token generation.
///   - blockSize: total tokens per round (`blockSize - 1` drafted plus the
///     bonus from the previous verify). Mirrors mlx-vlm's
///     `draft_block_size`. Default 4 matches mlx-vlm's example configs.
///   - blockSizing: whether every round verifies `blockSize` tokens, or the block expected to
///     emit tokens fastest, up to `blockSize`.
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: optional wired memory ticket.
///   - tools: Optional tool schemas used to parse arguments and authorize function names.
/// - Returns: an `AsyncStream<Generation>` yielding chunks and tool calls.
/// - Throws: an error if the iterator initialization fails.
public func generate(
    input: LMInput,
    cache: [KVCache]? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    mtpDrafter: any MTPDrafterModel,
    blockSize: Int = 4,
    blockSizing: MTPBlockSizing = .fixed,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    tools: [[String: any Sendable]]? = nil
) throws -> AsyncStream<Generation> {
    // Read the prompt before the iterator queues its prefill, which this would wait for.
    let reasoningPrimedInside = promptPrimesReasoning(
        input: input, modelConfiguration: context.configuration, tokenizer: context.tokenizer)
    let iterator = try MTPSpeculativeTokenIterator(
        input: input,
        mainModel: context.model,
        drafter: mtpDrafter,
        mainCache: cache,
        parameters: parameters,
        blockSize: blockSize,
        blockSizing: blockSizing,
        components: components
    )
    let (stream, _) = generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: TextToolTokenLoopHandler(
            tokenizer: context.tokenizer,
            stopStrings: context.configuration.effectiveStopStrings,
            format: context.configuration.toolCallFormat ?? .json,
            tools: tools,
            toolCallPolicy: parameters.toolCallPolicy,
            reasoning: context.configuration.reasoningConfig.map {
                (config: $0, primedInside: reasoningPrimedInside)
            }
        )
    )
    return stream
}

/// Generates raw token IDs asynchronously using MTP speculative decoding.
///
/// Parallels
/// ``generateTokens(input:cache:state:parameters:context:draftModel:draftCache:numDraftTokens:components:wiredMemoryTicket:)``
/// but for MTP drafters. Yields raw token IDs instead of decoded text or
/// tool calls.
///
/// Speculative rounds are staged and committed rather than written and rewound,
/// so a sliding-window model speculates for the whole stream rather than only
/// while total context stays inside the window. If the target ever stops
/// emitting drafter state — a KV cache that quantizes mid-stream, say — the
/// iterator logs once, reports
/// ``GenerateCompletionInfo/passthroughReason`` on the emitted `.info` event,
/// and finishes the stream with ordinary single-token generation.
public func generateTokens(
    input: LMInput,
    cache: [KVCache]? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    mtpDrafter: any MTPDrafterModel,
    blockSize: Int = 4,
    blockSizing: MTPBlockSizing = .fixed,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> AsyncStream<TokenGeneration> {
    let iterator = try MTPSpeculativeTokenIterator(
        input: input,
        mainModel: context.model,
        drafter: mtpDrafter,
        mainCache: cache,
        parameters: parameters,
        blockSize: blockSize,
        blockSizing: blockSizing,
        components: components
    )
    let (stream, _) = generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: RawTokenLoopHandler()
    )
    return stream
}

/// Generates raw token IDs asynchronously and returns the stream plus a `Task`.
///
/// Prefer this overload if you want to be able to observe when the underlying generation work is finished
/// (especially if the consumer terminates the stream early).
///
/// - Returns: An `AsyncStream` that emits `TokenGeneration` values and a `Task`.
///
/// - Parameters:
///   - input: The input for the language model.
///   - cache: optional ``KVCache``
///   - state: optional model state saved with `cache`, as
///     ``PromptCacheSnapshot/state``. Pass it whenever `cache` came from a
///     snapshot: models that position from a carried anchor need it to place
///     later tokens correctly.
///   - parameters: The configuration options for token generation.
///   - context: The model context, including the model itself and associated tokenizer.
///   - includeStopToken: when true, the terminating EOS/unknown token is yielded before finishing
///   - components: optional behavioral components, e.g. a custom ``LogitProcessor``
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination across
///     concurrent tasks. This is opt-in and only applied on GPU devices that support wired
///     memory control (macOS 15 / iOS 18 / tvOS 18 or newer).
public func generateTokensTask(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    includeStopToken: Bool = false,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> (AsyncStream<TokenGeneration>, Task<Void, Never>) {
    if let diffusionModel = context.model as? any BlockDiffusionLanguageModel {
        let iterator = try BlockDiffusionTokenIterator(
            input: input, model: diffusionModel, cache: cache, parameters: parameters,
            components: components)
        return generateTokenTask(
            promptTokenCount: input.text.tokens.size,
            modelConfiguration: context.configuration,
            tokenizer: context.tokenizer,
            iterator: iterator,
            includeStopToken: includeStopToken,
            wiredMemoryTicket: wiredMemoryTicket
        )
    }

    let iterator = try makeTokenIterator(
        input: input, model: context.model, cache: cache, state: state,
        parameters: parameters, components: components)
    return generateTokenTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        includeStopToken: includeStopToken,
        wiredMemoryTicket: wiredMemoryTicket
    )
}

/// Package-only raw generation for framed response protocols.
///
/// The decoder remains owned by the caller; this function only applies its
/// semantic stop-token policy to the generic generation loop.
package func generateProtocolTokensTask(
    input: LMInput,
    cache: [KVCache]? = nil,
    state: LMOutput.State? = nil,
    parameters: GenerateParameters,
    context: ModelContext,
    decoder: (any TokenStreamDecoder)?,
    components: GenerationComponents = .init(),
    wiredMemoryTicket: WiredMemoryTicket? = nil
) throws -> (AsyncStream<TokenGeneration>, Task<Void, Never>) {
    let iterator = try makeTokenIterator(
        input: input, model: context.model, cache: cache, state: state,
        parameters: parameters, components: components)
    return generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        handler: RawTokenLoopHandler(
            additionalStopTokenIDs: decoder?.additionalStopTokenIDs ?? [],
            receivesStopTokens: decoder?.receivesStopTokens ?? false)
    )
}

/// Low-level raw token generation using a `TokenIterator`, returning an
/// `AsyncStream<TokenGeneration>` and a `Task`.
///
/// This is useful for parsers that need access to token IDs directly, without
/// detokenization or tool-call parsing.
///
/// - Parameters:
///   - promptTokenCount: number of tokens in the prompt
///   - modelConfiguration: model configuration (for EOS/extra EOS tokens)
///   - tokenizer: tokenizer (for EOS id and unknown token id)
///   - iterator: token iterator
///   - includeStopToken: when true, the terminating EOS/unknown token is yielded before finishing
///   - wiredMemoryTicket: Optional wired memory ticket for policy-based coordination across
///     concurrent tasks. This is opt-in and only applied on GPU devices that support wired
///     memory control (macOS 15 / iOS 18 / tvOS 18 or newer).
/// - Returns: An `AsyncStream` that emits token IDs and a final `.info`, plus a `Task`.
public func generateTokenTask<TOKEN: TokenIteratorProtocol>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming TOKEN,
    includeStopToken: Bool = false,
    wiredMemoryTicket: WiredMemoryTicket? = nil
) -> (AsyncStream<TokenGeneration>, Task<Void, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        includeStopToken: includeStopToken,
        handler: RawTokenLoopHandler()
    )
}

/// Low-level raw token generation using any token iterator implementation.
public func generateTokenTask(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming any TokenIteratorProtocol,
    includeStopToken: Bool = false,
    wiredMemoryTicket: WiredMemoryTicket? = nil
) -> (AsyncStream<TokenGeneration>, Task<Void, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        includeStopToken: includeStopToken,
        handler: RawTokenLoopHandler()
    )
}

private protocol GeneratedTokenCollector: Sendable {
    associatedtype Result: Sendable

    mutating func record(_ token: Int)
    consuming func result(iterator: any TokenIteratorProtocol) -> Result
}

private struct IgnoringGeneratedTokens: GeneratedTokenCollector {
    mutating func record(_ token: Int) {}
    consuming func result(iterator _: any TokenIteratorProtocol) {}
}

private struct RecordingGeneratedTokens: GeneratedTokenCollector {
    private var tokens: [Int] = []

    mutating func record(_ token: Int) {
        tokens.append(token)
    }

    consuming func result(
        iterator: any TokenIteratorProtocol
    ) -> SendableBox<RecordedGenerationResult> {
        let mtpContinuation =
            (iterator as? any MTPDrafterContinuationProviding)?
            .mtpDrafterContinuation
        return SendableBox(
            RecordedGenerationResult(
                generatedTokens: tokens,
                state: iterator.state,
                mtpDrafterContinuation: mtpContinuation))
    }
}

/// Runs a token iterator with a custom output handler.
///
/// The task owns the iterator and handler until generation finishes. Await its
/// value after cancelling or stopping consumption to wait for MLX cleanup.
public func generateLoopTask<Handler: TokenLoopHandler>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming any TokenIteratorProtocol,
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    includeStopToken: Bool = false,
    handler: consuming Handler
) -> (AsyncStream<Handler.Output>, Task<Void, Never>) {
    generateLoopTask(
        promptTokenCount: promptTokenCount,
        modelConfiguration: modelConfiguration,
        tokenizer: tokenizer,
        iterator: iterator,
        wiredMemoryTicket: wiredMemoryTicket,
        includeStopToken: includeStopToken,
        tokenCollector: IgnoringGeneratedTokens(),
        handler: handler)
}

private func generateLoopTask<
    Handler: TokenLoopHandler, Collector: GeneratedTokenCollector
>(
    promptTokenCount: Int,
    modelConfiguration: ModelConfiguration,
    tokenizer: Tokenizer,
    iterator: consuming any TokenIteratorProtocol,
    wiredMemoryTicket: WiredMemoryTicket? = nil,
    includeStopToken: Bool = false,
    tokenCollector: consuming Collector,
    steering: SteeringControl? = nil,
    handler: consuming Handler
) -> (AsyncStream<Handler.Output>, Task<Collector.Result, Never>) {
    let (stream, continuation) = AsyncStream<Handler.Output>.makeStream()

    let executionStream = StreamOrDevice.default.stream
    let iterator = SendableBox(iterator)
    let handler = SendableBox(handler)
    let tokenCollector = consume tokenCollector

    // Keep task cancellation and task-local values while moving blocking MLX work
    // onto a separate queue for each generation.
    let task = Task {
        let worker = GenerationWorker()
        let performIteration = { @Sendable in
            var iterator = iterator.consume()
            var handler = handler.consume()
            var tokenCollector = tokenCollector

            var start = Date.timeIntervalSinceReferenceDate
            var promptTime: TimeInterval = 0
            var tokenCount = 0
            var stopReason: GenerateStopReason?
            let emit: (sending Handler.Output) -> Bool = {
                if case .terminated = continuation.yield($0) { return false }
                return true
            }
            let tracksReasoningTokenCount = iterator.reasoningTokenCount != nil

            var stopTokenIds = buildStopTokenIds(
                modelConfiguration: modelConfiguration,
                tokenizer: tokenizer
            )
            stopTokenIds.formUnion(handler.additionalStopTokenIDs)

            // Check cancellation BEFORE iterator.next(): next() calls asyncEval() to
            // pipeline the next GPU evaluation, so checking after it (the previous
            // `while let token = iterator.next()` form) allowed one extra asyncEval to be
            // submitted post-cancellation, which faults if the app has backgrounded
            // (kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted). The
            // post-loop block below assigns `.cancelled`; the captured execution stream still
            // settles any in-flight evaluation at the end of the task body.
            tokenLoop: while !Task.isCancelled {
                if let steering, handler.canEndForSteering, steering.requestsEarlyBoundary {
                    stopReason = steering.isInterrupted ? .interrupted : .steered
                    break
                }
                guard let token = autoreleasepool(invoking: { iterator.next() }) else { break }
                tokenCollector.record(token)

                if promptTime == 0 {
                    let now = Date.timeIntervalSinceReferenceDate
                    promptTime = now - start
                    start = now
                }

                // Check for end-of-sequence tokens
                if token == tokenizer.unknownTokenId || stopTokenIds.contains(token) {
                    let deliverToHandler =
                        includeStopToken
                        || (handler.receivesStopTokens && stopTokenIds.contains(token))
                    if deliverToHandler {
                        if includeStopToken {
                            tokenCount += 1
                            if tracksReasoningTokenCount {
                                iterator.recordEmittedToken(token)
                            }
                        } else {
                            iterator.discardGeneratedToken()
                        }
                        switch handler.onStopToken(
                            token,
                            logProbabilities: includeStopToken
                                ? iterator.lastLogProbabilities : nil,
                            emit: emit)
                        {
                        case .more:
                            break
                        case .stop:
                            stopReason = .stop
                            break tokenLoop
                        case .cancelled:
                            stopReason = .cancelled
                            break tokenLoop
                        }
                    } else {
                        iterator.discardGeneratedToken()
                    }
                    stopReason = .stop
                    break
                }

                tokenCount += 1
                if tracksReasoningTokenCount {
                    iterator.recordEmittedToken(token)
                }
                switch handler.onToken(
                    token,
                    logProbabilities: iterator.lastLogProbabilities,
                    emit: emit)
                {
                case .more:
                    break
                case .stop:
                    stopReason = .stop
                    break tokenLoop
                case .cancelled:
                    stopReason = .cancelled
                    break tokenLoop
                }
            }

            if stopReason == nil {
                if Task.isCancelled {
                    stopReason = .cancelled
                } else if let maxTokens = iterator.maxTokens, iterator.tokenCount >= maxTokens {
                    stopReason = .length
                } else {
                    stopReason = .cancelled
                }
            }

            // Speculative iterators verify several candidates at once and
            // block-diffusion iterators denoise a whole canvas ahead of the
            // emitted tokens. A stop token, consumer termination, or token
            // limit can leave deferred work (verified candidates, uncommitted
            // canvas tokens) that must be reconciled with what the loop
            // actually emitted before ChatSession reconciles its token ledger.
            if var finalizing = iterator as? any GenerationFinalizingTokenIterator {
                finalizing.finalizeGeneration()
                // Write back: the cast copies the iterator, and the trim also
                // updates state held inline by the iterator (not just the
                // reference-typed caches) that later reads still observe.
                iterator = finalizing
            }

            switch handler.onGenerationEnd(emit: emit) {
            case .more:
                break
            case .stop:
                if stopReason != .cancelled { stopReason = .stop }
            case .cancelled:
                stopReason = .cancelled
            }

            let now = Date.timeIntervalSinceReferenceDate
            let generateTime = now - start

            let mtpStats = iterator as? MTPStatsCollecting
            let reasoningTokenCount = iterator.reasoningTokenCount.map {
                Swift.min(Swift.max($0, 0), tokenCount)
            }
            let info = GenerateCompletionInfo(
                promptTokenCount: promptTokenCount,
                generationTokenCount: tokenCount,
                evictedTokenCount: iterator.evictedTokenCount,
                reasoningTokenCount: reasoningTokenCount,
                answerTokenCount: reasoningTokenCount.map { tokenCount - $0 },
                promptTime: promptTime + iterator.promptPrefillTime,
                generationTime: generateTime,
                stopReason: stopReason ?? .cancelled,
                proposedDraftTokens: mtpStats?.proposedDraftTokens,
                acceptedDraftTokens: mtpStats?.acceptedDraftTokens,
                passthroughReason: mtpStats?.passthroughReason,
                speculativeDecodingTelemetry: iterator.speculativeDecodingTelemetry
            )
            _ = continuation.yield(handler.infoEvent(info))

            // Synchronize with the stream to ensure tasks are completed
            executionStream.synchronize()

            let result = tokenCollector.result(iterator: iterator)

            // Finalize the stream
            continuation.finish()

            return result
        }

        if let ticket = wiredMemoryTicket {
            return await WiredMemoryTicket.withWiredLimit(ticket) {
                await worker.run(performIteration)
            }
        } else {
            return await worker.run(performIteration)
        }
    }

    // When the consumer cancels (or ends) the stream, cancel our underlying task.
    continuation.onTermination = { termination in
        if case .cancelled = termination {
            task.cancel()
        }
    }

    return (stream, task)
}

/// Measures the execution time of a closure.
private func measure(_ closure: () throws -> Void) rethrows -> TimeInterval {
    let start = Date.timeIntervalSinceReferenceDate
    try closure()
    return Date.timeIntervalSinceReferenceDate - start
}

// MARK: - Generation structs

/// Reason why token generation stopped.
public enum GenerateStopReason: Sendable {
    /// Generation stopped because an EOS/unknown stop token was encountered.
    case stop

    /// Generation stopped because the configured max token limit was reached.
    case length

    /// This model step ended at a supported boundary to apply pending steering.
    /// The owning chat turn continues with the additional user input.
    case steered

    /// This model step ended at a supported boundary because its chat response was
    /// interrupted. The response keeps its output and ends.
    case interrupted

    /// Generation stopped due to explicit task cancellation or early stream termination.
    case cancelled
}

/// Represents metadata and statistics related to token generation.
///
/// Provides information about the number of tokens processed during both the prompt and generation phases, as well as the time taken for each phase.
public struct GenerateCompletionInfo: Sendable {
    /// The number of prompt tokens actually prefilled during this generation.
    ///
    /// When a session reuses a KV-cache prefix only the remaining suffix is fed
    /// to the model, so this counts fewer tokens than the rendered prompt. See
    /// ``cachedPromptTokenCount`` and ``totalPromptTokenCount``.
    public let promptTokenCount: Int

    /// The number of prompt tokens served by a reused KV-cache prefix instead
    /// of being prefilled, or `0` when the whole prompt was prefilled.
    ///
    /// Only a cache-owning caller can know this: the generation loop receives
    /// an already narrowed prompt and has no notion of a prompt cache.
    /// ``ChatSession`` attributes it from its cache reuse decision.
    public internal(set) var cachedPromptTokenCount: Int

    /// The number of tokens generated by the language model.
    public let generationTokenCount: Int

    /// Context tokens no longer retained by at least one rotating attention cache.
    public let evictedTokenCount: Int

    /// Tokens emitted inside the reasoning span when a thinking budget was configured.
    public let reasoningTokenCount: Int?

    /// Generated tokens outside the reasoning span when a thinking budget was configured.
    public let answerTokenCount: Int?

    /// The time interval (in seconds) taken to process the input prompt.
    public let promptTime: TimeInterval

    /// The time interval (in seconds) taken to generate the output tokens.
    public let generateTime: TimeInterval

    /// Reason generation stopped.
    public let stopReason: GenerateStopReason

    /// Total tokens proposed by the MTP drafter across all speculation rounds
    /// in this stream, or nil for non-MTP iterators. Sourced from the
    /// iterator's ``MTPStatsCollecting`` conformance when present.
    public let proposedDraftTokens: Int?

    /// Total tokens accepted by the target across all speculation rounds in
    /// this stream, or nil for non-MTP iterators. The acceptance rate is
    /// `Double(acceptedDraftTokens) / Double(proposedDraftTokens)` when both
    /// are non-nil and proposed > 0.
    public let acceptedDraftTokens: Int?

    /// Non-nil when the MTP iterator transitioned into sticky passthrough or
    /// could not export a resumable stateful boundary. Carries the first
    /// failure reason. Nil when speculation completed with a resumable
    /// boundary, or for non-MTP streams.
    public let passthroughReason: String?

    /// Speculative decoding telemetry, when generation used speculative decoding.
    public let speculativeDecodingTelemetry: SpeculativeDecodingTelemetry?

    /// Why ``ChatSession`` selected ordinary generation despite configured speculation.
    ///
    /// Nil means no session fallback was recorded; it does not prove speculative rounds occurred.
    /// Lower-level generation APIs leave this nil; MTP iterator diagnostics use ``passthroughReason``.
    public internal(set) var speculativeDecodingFallbackReason: SpeculativeDecodingFallbackReason?

    /// Number of tool-call-shaped outputs rejected during this generation.
    public let rejectedToolCallCount: Int

    /// Number of accepted calls produced by bounded cross-dialect recovery.
    /// Native-format calls are intentionally excluded.
    public let recoveredToolCallCount: Int

    /// The rendered prompt length: the reused cache prefix plus the prefilled tokens.
    public var totalPromptTokenCount: Int {
        cachedPromptTokenCount + promptTokenCount
    }

    /// Fraction of the prompt served from cache, in `0...1`.
    public var cacheEfficiency: Double {
        let total = totalPromptTokenCount
        return total > 0 ? Double(cachedPromptTokenCount) / Double(total) : 0
    }

    /// The number of tokens processed per second during the prompt phase.
    public var promptTokensPerSecond: Double {
        Double(promptTokenCount) / promptTime
    }

    /// The number of tokens generated per second during the generation phase.
    public var tokensPerSecond: Double {
        Double(generationTokenCount) / generateTime
    }

    public init(
        promptTokenCount: Int,
        cachedPromptTokenCount: Int = 0,
        generationTokenCount: Int,
        evictedTokenCount: Int = 0,
        reasoningTokenCount: Int? = nil,
        answerTokenCount: Int? = nil,
        promptTime: TimeInterval,
        generationTime: TimeInterval,
        stopReason: GenerateStopReason = .stop,
        proposedDraftTokens: Int? = nil,
        acceptedDraftTokens: Int? = nil,
        passthroughReason: String? = nil,
        speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? = nil,
        rejectedToolCallCount: Int = 0,
        recoveredToolCallCount: Int = 0,
        speculativeDecodingFallbackReason: SpeculativeDecodingFallbackReason? = nil
    ) {
        self.promptTokenCount = promptTokenCount
        self.cachedPromptTokenCount = cachedPromptTokenCount
        self.generationTokenCount = generationTokenCount
        self.evictedTokenCount = evictedTokenCount
        self.reasoningTokenCount = reasoningTokenCount
        self.answerTokenCount = answerTokenCount
        self.promptTime = promptTime
        self.generateTime = generationTime
        self.stopReason = stopReason
        self.proposedDraftTokens = proposedDraftTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.passthroughReason = passthroughReason
        self.speculativeDecodingTelemetry = speculativeDecodingTelemetry
        self.rejectedToolCallCount = rejectedToolCallCount
        self.recoveredToolCallCount = recoveredToolCallCount
        self.speculativeDecodingFallbackReason = speculativeDecodingFallbackReason
    }

    public func summary() -> String {
        var lines = [
            "Prompt:     \(promptTokenCount) tokens, \(promptTokensPerSecond.formatted()) tokens/s, \(promptTime.formatted())s",
            "Generation: \(generationTokenCount) tokens, \(tokensPerSecond.formatted()) tokens/s, \(generateTime.formatted())s",
        ]
        if cachedPromptTokenCount > 0 {
            lines.append(
                "Cache:      \(cachedPromptTokenCount)/\(totalPromptTokenCount) prompt tokens reused, \(cacheEfficiency.formatted(.percent.precision(.fractionLength(0)))) efficiency"
            )
        }
        if evictedTokenCount > 0 {
            lines.append("Cache:      \(evictedTokenCount) context tokens dropped")
        }
        if let reasoningTokenCount, let answerTokenCount {
            lines.append(
                "Reasoning:  \(reasoningTokenCount) tokens, answer: \(answerTokenCount) tokens")
        }
        return lines.joined(separator: "\n")
    }

    func withToolCallCounts(rejected: Int, recovered: Int) -> Self {
        Self(
            promptTokenCount: promptTokenCount,
            cachedPromptTokenCount: cachedPromptTokenCount,
            generationTokenCount: generationTokenCount,
            evictedTokenCount: evictedTokenCount,
            reasoningTokenCount: reasoningTokenCount,
            answerTokenCount: answerTokenCount,
            promptTime: promptTime,
            generationTime: generateTime,
            stopReason: stopReason,
            proposedDraftTokens: proposedDraftTokens,
            acceptedDraftTokens: acceptedDraftTokens,
            passthroughReason: passthroughReason,
            speculativeDecodingTelemetry: speculativeDecodingTelemetry,
            rejectedToolCallCount: rejected,
            recoveredToolCallCount: recovered,
            speculativeDecodingFallbackReason: speculativeDecodingFallbackReason)
    }
}

/// Represents the different stages or outputs of the token generation process.
///
/// This enum distinguishes between the following:
/// - `.chunk`: A decoded string from one or more tokens generated by the language model.
/// - `.reasoning`: Thinking text the model framed as private to itself.
/// - `.toolCall`: A tool call parsed from the generated output.
/// - `.rejectedToolCall`: Tool-call-shaped output that was not executable.
/// - `.info`: Metadata and performance statistics about the generation process.
/// - `.steering`: The outcome of accepted steering instructions.
public enum Generation: Sendable {
    /// A generated text chunk as a String.
    case chunk(String)

    /// Thinking text, delivered separately from the answer and with the
    /// protocol's delimiters already removed.
    ///
    /// Only produced for models whose response protocol frames reasoning: a
    /// resolved ``ModelConfiguration/reasoningConfig`` (`<think>` families,
    /// Gemma 4's labeled channels) or a framed token protocol that carries its
    /// own reasoning channel (GPT-OSS Harmony, Onyx).
    ///
    /// Reasoning is *not* part of ``chunk``, so a caller recording the assistant
    /// turn should record ``chunk`` alone as its content. Most of these families'
    /// chat templates drop reasoning from replayed history. ``ChatSession`` keeps a
    /// finished thought beside the message for the templates that replay it.
    case reasoning(String)

    /// Completion information summarizing token counts and performance metrics.
    case info(GenerateCompletionInfo)

    /// A tool call from the language model.
    case toolCall(ToolCall)

    /// A tool-call-shaped model output rejected by parsing or authorization.
    case rejectedToolCall(RejectedToolCall)

    /// The outcome of steering instructions submitted to a chat session.
    case steering(SteeringEvent)

    /// Generated text or nil
    public var chunk: String? {
        switch self {
        case .chunk(let string): string
        case .reasoning: nil
        case .info: nil
        case .toolCall: nil
        case .rejectedToolCall: nil
        case .steering: nil
        }
    }

    /// Reasoning text or nil
    public var reasoning: String? {
        switch self {
        case .chunk: nil
        case .reasoning(let string): string
        case .info: nil
        case .toolCall: nil
        case .rejectedToolCall: nil
        case .steering: nil
        }
    }

    /// Completion info or nil
    public var info: GenerateCompletionInfo? {
        switch self {
        case .chunk: nil
        case .reasoning: nil
        case .info(let info): info
        case .toolCall: nil
        case .rejectedToolCall: nil
        case .steering: nil
        }
    }

    /// Tool call or nil
    public var toolCall: ToolCall? {
        switch self {
        case .chunk: nil
        case .reasoning: nil
        case .info: nil
        case .toolCall(let toolCall): toolCall
        case .rejectedToolCall: nil
        case .steering: nil
        }
    }

    /// Rejected tool call or nil.
    public var rejectedToolCall: RejectedToolCall? {
        switch self {
        case .chunk: nil
        case .reasoning: nil
        case .info: nil
        case .toolCall: nil
        case .rejectedToolCall(let rejection): rejection
        case .steering: nil
        }
    }

    /// Steering event or nil.
    public var steering: SteeringEvent? {
        switch self {
        case .chunk: nil
        case .reasoning: nil
        case .info: nil
        case .toolCall: nil
        case .rejectedToolCall: nil
        case .steering(let event): event
        }
    }

    /// Reducer that can be used with `throttle()` to gather elements into a batch
    @Sendable
    public static func collect(_ batch: [Generation]?, _ element: Generation) -> [Generation] {
        (batch ?? []) + [element]
    }

    /// Adds session-owned cache and fallback metadata to `.info`; other events pass through.
    func attributingSessionMetadata(
        cachedPromptTokenCount: Int,
        speculativeDecodingFallbackReason: SpeculativeDecodingFallbackReason?
    ) -> Generation {
        guard case .info(var info) = self else { return self }
        info.cachedPromptTokenCount = cachedPromptTokenCount
        info.speculativeDecodingFallbackReason = speculativeDecodingFallbackReason
        return .info(info)
    }
}

/// Represents the different stages or outputs of raw-token generation.
///
/// This mirrors `Generation`, but yields raw token IDs instead of decoded text/tool calls.
public enum TokenGeneration: Sendable {
    /// A generated token ID.
    case token(Int)

    /// Completion information summarizing token counts and performance metrics.
    case info(GenerateCompletionInfo)

    /// Token ID or nil
    public var token: Int? {
        switch self {
        case .token(let token): token
        case .info: nil
        }
    }

    /// Completion info or nil
    public var info: GenerateCompletionInfo? {
        switch self {
        case .token: nil
        case .info(let info): info
        }
    }

    /// Reducer that can be used with `throttle()` to gather elements into a batch
    @Sendable
    public static func collect(_ batch: [TokenGeneration]?, _ element: TokenGeneration)
        -> [TokenGeneration]
    {
        (batch ?? []) + [element]
    }
}
