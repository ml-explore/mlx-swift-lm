// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Materializes a bounded state view. A contiguous slice can still pin its source's allocation.
func materializedCacheState(_ array: MLXArray) -> MLXArray {
    let input = array.ndim == 0 ? array.reshaped(1) : array
    return take(input, MLXArray(0 ..< input.dim(0)), axis: 0).reshaped(array.shape)
}

/// Offset to use with ``applyRotaryPosition(_:to:offset:)``.
///
/// See ``KVCache/ropeOffset``.
public enum RoPEOffset {
    case scalar(Int)
    case batch(MLXArray)
}

/// Implementation of KV cache functionality for MLX Swift
///
///
/// ## Quantized Cache Usage
///
/// **Standard caches:**
/// ```swift
/// let cache = KVCacheSimple()
/// let (keys, values) = cache.update(keys: keys, values: values)
/// let output = MLXFast.scaledDotProductAttention(queries: q, keys: keys, values: values, ...)
/// ```
///
/// **Quantized cache:**
/// ```swift
/// let quantizedCache = QuantizedKVCache(groupSize: 64, bits: 4)
/// let (qKeys, qValues) = quantizedCache.updateQuantized(keys: keys, values: values)
///
/// let output = quantizedScaledDotProductAttention(
///     queries: queries,
///     quantizedKeys: qKeys,
///     quantizedValues: qValues,
///     scale: scale,
///     mask: mask,
///     groupSize: quantizedCache.groupSize,
///     bits: quantizedCache.bits
/// )
/// ```
///
/// Interface for Key/Value cache for LLMs.
///
/// See ``LanguageModel/newCache(parameters:)``
public protocol KVCache: Evaluatable {
    /// get the current offset
    var offset: Int { get }

    /// Offset to use with ``applyRotaryPosition(_:to:offset:)``.
    var ropeOffset: RoPEOffset { get }

    /// get the maximum size (if any)
    var maxSize: Int? { get }

    /// Number of historical positions this cache no longer retains.
    var evictedTokenCount: Int { get }

    /// update the cache with new keys and values and return all keys/values
    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray)

    /// get the current state for serialization
    var state: [MLXArray] { get set }

    /// Read the live attention keys and values without updating the cache.
    ///
    /// Unlike ``KVCache/state``, which is an implementation-defined serialization
    /// representation, this returns dense K/V in chronological order, trimmed
    /// to the entries currently visible to attention. Caches that do not store
    /// attention K/V return `nil`.
    func currentKeyValues() -> (keys: MLXArray, values: MLXArray)?

    /// get/set metadata state as string array for serialization
    var metaState: [String] { get set }

    /// The class name written to prompt cache files, or `nil` if this cache cannot be saved.
    ///
    /// Use a unique name, for example with a module prefix. A subclass that does not override
    /// it saves under its parent's name and restores as the parent.
    static var serializedClassName: String? { get }

    /// Rebuild a cache from the `state` and `metaState` it saved.
    static func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache

    /// whether this cache can be trimmed
    var isTrimmable: Bool { get }

    /// Maximum number of newest positions that can be removed with an exact rewind.
    ///
    /// Unlike ``/MLXLMCommon/KVCache/isTrimmable``, this can describe a bounded rewind into retained history.
    var maxTrimCount: Int { get }

    /// Predict whether this cache can still be trimmed after appending `positions`.
    ///
    /// - Parameter positions: The nonnegative number of sequence positions that
    ///   would be appended.
    /// - Returns: `true` when a subsequent rewind would remain valid.
    func isTrimmable(after positions: Int) -> Bool

    /// trim n tokens from the cache, returning actual number trimmed
    @discardableResult
    func trim(_ n: Int) -> Int

    /// Create an attention mask for this cache
    ///
    /// This method encapsulates cache-specific mask creation logic. Implementations should handle offset capping, window size logic,
    /// and optimization decisions (symbolic vs array masks).
    ///
    /// - Parameters:
    ///   - n: The sequence length for the new tokens
    ///   - windowSize: Optional sliding window size
    ///   - returnArray: Force return of array mask instead of symbolic
    /// - Returns: Attention mask mode for scaled dot product attention
    func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode

    /// Create an independent deep copy of this cache.
    func copy() -> any KVCache

    /// Prepare cache metadata for a batched sequence.
    func prepare(lengths: [Int]?)

    /// Prepare cache metadata for a batched sequence.
    func prepare(lengths: MLXArray?)

    /// Clear transient cache metadata after generation.
    func finalize()
}

extension KVCache {
    public static var serializedClassName: String? { nil }

    public static func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        throw KVCacheError(message: "\(Self.self) cannot be restored from a prompt cache file")
    }

    public var ropeOffset: RoPEOffset {
        .scalar(offset)
    }

    public var evictedTokenCount: Int { 0 }

    public func isTrimmable(after positions: Int) -> Bool {
        isTrimmable
    }

    public var maxTrimCount: Int { isTrimmable ? offset : 0 }

    public func prepare(lengths: [Int]?) {}

    public func prepare(lengths: MLXArray?) {}

    public func finalize() {}

    public func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? { nil }
}

public func withPreparedCache<Result>(
    _ cache: [any KVCache],
    lengths: [Int]?,
    _ body: () throws -> Result
) rethrows -> Result {
    guard let lengths else {
        return try body()
    }
    for cache in cache {
        cache.prepare(lengths: lengths)
    }
    defer {
        for cache in cache {
            cache.finalize()
        }
    }
    return try body()
}

/// Protocol for caches that support efficient quantized operations
///
/// **Usage Example:**
/// ```swift
/// // Efficient quantized path
/// if let quantizedCache = cache as? QuantizedKVCacheProtocol {
///     let (qKeys, qValues) = quantizedCache.updateQuantized(keys: k, values: v)
///     // Use native quantized operations
///     let scores = quantizedMM(queries, w: qKeys.0, scales: qKeys.1, biases: qKeys.2, ...)
/// } else {
///     // Regular path
///     let (k, v) = cache.update(keys: k, values: v)
///     let output = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, ...)
/// }
/// ```
public protocol QuantizedKVCacheProtocol: KVCache {
    /// The quantization group size used
    var groupSize: Int { get }

    /// The number of quantization bits used
    var bits: Int { get }

    /// Quantization mode
    var mode: QuantizationMode { get }

    /// Update cache and return quantized tuples for maximum efficiency
    ///
    /// - Parameters:
    ///   - keys: New key data to add to cache
    ///   - values: New value data to add to cache
    /// - Returns: Quantized tuples (keys, values) as ((weight, scales, biases), (weight, scales, biases))
    func updateQuantized(keys: MLXArray, values: MLXArray) -> (
        (MLXArray, MLXArray, MLXArray?), (MLXArray, MLXArray, MLXArray?)
    )

    /// Get current quantized state without updating
    ///
    /// Useful for accessing cached data without adding new tokens.
    /// - Returns: Current quantized state, or nil if cache is empty
    func getQuantizedState() -> ((MLXArray, MLXArray, MLXArray?), (MLXArray, MLXArray, MLXArray?))?
}

/// Protocol for caches that can update and compute attention from their own storage layout.
///
/// Used by compressed caches such as ``VarianceNormalizedKVCache`` that keep completed
/// tiles in a non-materialized representation and compute scores/values via cache-native
/// kernels (e.g. `quantizedMM` in a rotated domain).
public protocol KVCacheAttentionProtocol: KVCache {
    /// Update the cache with new K/V tensors and compute attention without first returning a
    /// fully materialized cache tensor pair.
    func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray
}

/// A cache entry that holds no attention state, such as a record of the tokens processed so far.
///
/// Cache policy skips these entries: capacity and compression settings, offset alignment
/// checks, and ``KVCacheStatus`` layers ignore them. ``KVCacheStatus/memoryBytes`` counts
/// them. Generation still trims, copies, and saves them with the other entries, so an
/// auxiliary cache must be trimmable to keep pace, and it needs a
/// ``KVCache/serializedClassName`` to be saved to a prompt cache file.
///
/// Staged speculative rounds (MTP) write through an auxiliary entry and trim it back to the
/// accepted positions, so it must stay trimmable after the round's width.
public protocol AuxiliaryKVCache: KVCache {}

/// An ``AuxiliaryKVCache`` that grows with the context, such as keys kept for a sparse
/// attention indexer. ``GenerationEstimator`` adds its growth to the cache estimate.
package protocol GrowingAuxiliaryKVCache: AuxiliaryKVCache {
    /// Bytes the cache adds for each token of context, and the bytes its allocation steps can
    /// hold beyond that, once a forward pass has written it. Together they bound what it holds.
    var estimatedGrowth: (bytesPerToken: Int, fixedBytes: Int) { get }
}

/// Base cache implementation providing default behaviors
open class BaseKVCache: KVCache {
    public var offset: Int = 0

    public init() {}

    open class var serializedClassName: String? { nil }

    open class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        throw KVCacheError(message: "\(Self.self) cannot be restored from a prompt cache file")
    }

    public var maxSize: Int? { nil }
    open var evictedTokenCount: Int { 0 }

    /// RoPE offset for this cache. `open` so subclasses can return a non-scalar
    /// offset (e.g. a batched cache's per-row `.batch(...)`).
    open var ropeOffset: RoPEOffset { .scalar(offset) }

    open func innerState() -> [MLXArray] { [] }

    open func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError("update(keys:values:) must be implemented by subclass")
    }

    open var state: [MLXArray] {
        get { [] }
        set {
            if !newValue.isEmpty {
                fatalError("This cache has no state but a state was set.")
            }
        }
    }

    open func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? { nil }

    open var metaState: [String] {
        get { [""] }
        set {
            guard newValue.count == 1 && newValue[0].isEmpty else {
                fatalError("This cache has no meta_state but a meta_state was set.")
            }
        }
    }

    open var isTrimmable: Bool { false }

    open var maxTrimCount: Int { isTrimmable ? offset : 0 }

    open func isTrimmable(after positions: Int) -> Bool {
        isTrimmable
    }

    @discardableResult
    open func trim(_ n: Int) -> Int { 0 }

    open func copy() -> any KVCache {
        fatalError("copy() must be implemented by subclass")
    }

    open func prepare(lengths: [Int]?) {}

    open func prepare(lengths: MLXArray?) {}

    open func finalize() {}

    /// Default implementation for caches without special mask requirements
    open func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        // For single token, no mask needed
        if n == 1 {
            return .none
        }

        // For multi-token sequences
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }

        return .causal
    }
}

public func createCausalMask(
    n: Int,
    offset: Int,
    windowSize: Int? = nil,
    lengths: MLXArray? = nil
) -> MLXArray {
    var rinds = MLXArray(Int32(0) ..< Int32(offset + n))
    var linds = offset != 0 ? MLXArray(Int32(offset) ..< Int32(offset + n)) : rinds
    linds = linds[0..., .newAxis]
    rinds = rinds[.newAxis]
    var mask = linds .>= rinds

    if let windowSize {
        mask = mask & (linds .< rinds + windowSize)
    }

    if var lengths {
        lengths = lengths[0..., .newAxis, .newAxis, .newAxis]
        mask = mask & (rinds .< lengths)
    }

    return mask
}

/// Create an attention mask matching mlx-lm's create_attention_mask helper.
///
/// This returns `.causal` when a symbolic mask is sufficient, avoiding
/// materializing a full mask array.
public func makeAttentionMask(
    n: Int,
    cache: KVCache?,
    windowSize: Int? = nil,
    returnArray: Bool = false
) -> MLXFast.ScaledDotProductAttentionMaskMode {
    if let cache {
        return cache.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    if n == 1 {
        return .none
    }

    if returnArray || (windowSize != nil && n > windowSize!) {
        return .array(createCausalMask(n: n, offset: 0, windowSize: windowSize))
    }

    return .causal
}

/// Create an attention mask using the parameters from the KVCache.
///
/// The mask is sized by the cache, so it spans the keys the cache still
/// presents: an evicting cache drops rows the absolute offset would include.
///
/// See also `MultiHeadAttention.createAdditiveCausalMask(_:dtype:)` -- same idea
/// but doesn't honor the cache offset.
@_disfavoredOverload
public func createAttentionMask(h: MLXArray, cache: [KVCache]?) -> MLXArray? {
    let t = h.dim(1)
    if t > 1 {
        if case .array(let mask) = createAttentionMask(
            h: h, cache: cache?.first, returnArray: true)
        {
            return mask
        }
        return createCausalMask(n: t, offset: 0)
    }
    return nil
}

@available(
    *, deprecated,
    message: "Use createAttentionMask(h:cache:windowSize:returnArray:) with a single cache instead"
)
public func createAttentionMask(h: MLXArray, cache: [KVCache]?, returnArray: Bool = false)
    -> MLXFast.ScaledDotProductAttentionMaskMode
{
    createAttentionMask(h: h, cache: cache?.first, returnArray: returnArray)
}

/// Create an attention mask with explicit window size parameter.
///
/// - Parameters:
///   - h: The input array (used to determine sequence length)
///   - cache: Optional single KV cache
///   - windowSize: Optional sliding window size (if provided, creates windowed attention)
///   - returnArray: Force return of array mask instead of symbolic "causal"
/// - Returns: Attention mask mode for scaled dot product attention
public func createAttentionMask(
    h: MLXArray,
    cache: KVCache?,
    windowSize: Int? = nil,
    returnArray: Bool = false
) -> MLXFast.ScaledDotProductAttentionMaskMode {
    let n = h.dim(1)

    // Delegate to cache's makeMask if available
    if let cache = cache {
        return cache.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    // Fallback for no cache
    if n == 1 {
        return .none
    }
    if returnArray || (windowSize != nil && n > windowSize!) {
        return .array(createCausalMask(n: n, offset: 0, windowSize: windowSize))
    }
    return .causal
}

public func createSSMMask(h: MLXArray, cache: MambaCache?) -> MLXArray? {
    if let cache {
        return cache.makeMask(N: h.dim(1))
    }
    return nil
}

/// Standard KV cache implementation based on Python's KVCache
/// See https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/models/base.py#L11
public class KVCacheSimple: BaseKVCache, CustomDebugStringConvertible {
    public override class var serializedClassName: String? { "KVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "KVCacheSimple", state: state, stateCounts: [0, 2],
            metadata: metaState, metadataCounts: [1])
        guard metaState == [""] else {
            throw KVCacheError(
                message:
                    "Corrupt prompt cache: KVCacheSimple metadata must contain its single empty placeholder."
            )
        }
        let cache = KVCacheSimple()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    internal var keys: MLXArray?
    internal var values: MLXArray?
    public var step = 256

    public override init() {
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        [self.keys, self.values].compactMap { $0 }
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let previous = self.offset

        let reset =
            if let currentKeys = self.keys, (previous + keys.dim(2)) > currentKeys.dim(2) {
                true
            } else {
                self.keys == nil
            }
        if reset {
            let B = keys.dim(0)
            let kvHeads = keys.dim(1)
            let kHeadDim = keys.dim(3)
            let vHeadDim = values.dim(3)

            let nSteps = (step + keys.dim(2) - 1) / step
            let kShape = [B, kvHeads, nSteps * step, kHeadDim]
            let vShape = [B, kvHeads, nSteps * step, vHeadDim]
            let newK = MLXArray.zeros(kShape, dtype: keys.dtype)
            let newV = MLXArray.zeros(vShape, dtype: values.dtype)

            if var currentKeys = self.keys, var currentValues = self.values {
                if previous % step != 0 {
                    currentKeys = currentKeys[.ellipsis, ..<previous, 0...]
                    currentValues = currentValues[.ellipsis, ..<previous, 0...]
                }
                self.keys = concatenated([currentKeys, newK], axis: 2)
                self.values = concatenated([currentValues, newV], axis: 2)
            } else {
                self.keys = newK
                self.values = newV
            }
        }

        self.offset += keys.dim(2)

        self.keys?[.ellipsis, previous ..< self.offset, 0...] = keys
        self.values?[.ellipsis, previous ..< self.offset, 0...] = values

        let returnedKeys = self.keys![.ellipsis, ..<self.offset, 0...]
        let returnedValues = self.values![.ellipsis, ..<self.offset, 0...]

        return (returnedKeys, returnedValues)
    }

    public override var state: [MLXArray] {
        get {
            guard let keys = self.keys, let values = self.values else { return [] }
            if offset == keys.dim(2) {
                return [keys, values]
            } else {
                return [
                    keys[.ellipsis, ..<offset, 0...],
                    values[.ellipsis, ..<offset, 0...],
                ]
            }
        }
        set {
            guard newValue.count == 2 else {
                fatalError("KVCacheSimple state must have exactly 2 arrays (keys, values)")
            }
            self.keys = newValue[0]
            self.values = newValue[1]
            self.offset = self.keys!.dim(2)
        }
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard let keys, let values else { return nil }
        let count = Swift.min(offset, keys.dim(2))
        return (
            keys[.ellipsis, ..<count, 0...],
            values[.ellipsis, ..<count, 0...]
        )
    }

    public override var isTrimmable: Bool { true }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        offset -= trimmed
        return trimmed
    }

    /// Convert to a quantized cache for maximum efficiency.
    ///
    /// Use `updateQuantized()` and `quantizedScaledDotProductAttention()` for zero-overhead operation.
    ///
    /// - Throws: If neither the requested group size nor another supported group size can
    ///   represent both the key and value head dimensions.
    public func toQuantized(groupSize: Int = 64, bits: Int = 4) throws -> QuantizedKVCache {
        if let keys = self.keys, let values = self.values {
            // Quantize the current keys and values
            let currentKeys = keys[.ellipsis, ..<offset, 0...]
            let currentValues = values[.ellipsis, ..<offset, 0...]
            guard
                let effectiveGroupSize = resolvedKVQuantizationGroupSize(
                    requested: groupSize,
                    keyHeadDim: currentKeys.dim(3),
                    valueHeadDim: currentValues.dim(3)
                )
            else {
                throw KVCacheError(
                    message:
                        "KV cache quantization requires head dimensions divisible by one of the supported group sizes (32, 64, 128). Requested group size: \(groupSize). Key head dim: \(currentKeys.dim(3)). Value head dim: \(currentValues.dim(3))."
                )
            }
            let quantizedCache = QuantizedKVCache(groupSize: effectiveGroupSize, bits: bits)
            quantizedCache.offset = self.offset

            let quantizedKeys = quantized(
                currentKeys, groupSize: effectiveGroupSize, bits: bits)
            let quantizedValues = quantized(
                currentValues, groupSize: effectiveGroupSize, bits: bits)

            // Set the quantized state
            quantizedCache.state = [
                quantizedKeys.wq, quantizedKeys.scales, quantizedKeys.biases,
                quantizedValues.wq, quantizedValues.scales, quantizedValues.biases,
            ].compactMap { $0 }

            return quantizedCache
        }

        let quantizedCache = QuantizedKVCache(groupSize: groupSize, bits: bits)
        quantizedCache.offset = self.offset
        return quantizedCache
    }

    public override func copy() -> any KVCache {
        let new = KVCacheSimple()
        new.step = self.step
        let s = self.state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        return new
    }

    public var debugDescription: String {
        "\(String(describing: Self.self)) \(Unmanaged.passUnretained(self).toOpaque()), offset: \(offset), step: \(step), keys: \(keys?.shape.description ?? "-"), values: \(values?.shape.description ?? "-")"
    }
}

/// A full-precision KV cache that the model's own attention kernels read directly.
///
/// It can become an affine ``QuantizedKVCache``. TurboQuant and variance-normalized strategies
/// leave it in full precision, because those caches compute attention themselves.
public final class DirectAttentionKVCache: KVCacheSimple {
    public override class var serializedClassName: String? { "DirectAttentionKVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "DirectAttentionKVCache", state: state, stateCounts: [0, 2],
            metadata: metaState, metadataCounts: [1])
        let cache = DirectAttentionKVCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    public override func copy() -> any KVCache {
        let new = DirectAttentionKVCache()
        new.step = step
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        return new
    }
}

/// The layout of the keys that a rotating cache gives from `update(keys:values:)`.
///
/// Models with relative position biases use it to find the distance of each key.
package protocol RotatingKVCacheLayout: KVCache {
    /// The pinned keys at the front, which the cache never evicts.
    var preservedPrefixTokens: Int { get }

    /// The slot after the newest key when the last update gave the ring out of temporal order,
    /// or `nil` when it gave the keys oldest first. The ring holds the slots after the pinned keys.
    var ringWriteIndex: Int? { get }
}

extension RotatingKVCache: RotatingKVCacheLayout {}

/// Rotating KV cache for sliding window attention
public class RotatingKVCache: BaseKVCache, KVCacheAttentionProtocol, CustomDebugStringConvertible {
    public override class var serializedClassName: String? { "RotatingKVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "RotatingKVCache", state: state, stateCounts: [0, 2],
            metadata: metaState, metadataCounts: [5, 6, 7, 8])
        let values = try promptCacheIntegers(metaState.prefix(5), className: "RotatingKVCache")
        if metaState.count >= 6,
            RotatingKVCache.CapacityOrigin(rawValue: metaState[5]) == nil
        {
            throw KVCacheError(
                message:
                    "Corrupt prompt cache: invalid RotatingKVCache capacity origin '\(metaState[5])'."
            )
        }
        if metaState.count >= 7, Bool(metaState[6]) == nil {
            throw KVCacheError(
                message:
                    "Corrupt prompt cache: invalid RotatingKVCache wrapped flag '\(metaState[6])'."
            )
        }

        if metaState.count == 8 {
            guard let reserve = Int(metaState[7]), reserve >= 0,
                values[1] <= Int.max - reserve
            else {
                throw KVCacheError(message: "Corrupt prompt cache: invalid rewind capacity.")
            }
        }

        let cache = RotatingKVCache(maxSize: values[1])
        if !state.isEmpty {
            cache.state = state
        }
        cache.metaState = metaState
        return cache
    }

    package enum CapacityOrigin: String {
        case modelNative
        case requested
    }

    private var keep: Int
    private var keys: MLXArray?
    private var values: MLXArray?
    private var maxCacheSize: Int
    private var step: Int
    private var idx: Int = 0

    /// Additional historical rows retained for exact prefix rewinds.
    /// The attention window remains ``maxSize``. Zero preserves the usual memory bound.
    public private(set) var rewindCapacity: Int

    private var storageCapacity: Int { maxCacheSize + rewindCapacity }

    /// In ring layout all rows are live, with `idx...` preceding `keep ..< idx`.
    /// At the end of the buffer the ring is already in temporal order. Otherwise,
    /// temporal layout holds only the first `idx` rows, even when `offset` is larger.
    /// `nil` defers legacy inference until arrays and metadata have both been restored.
    /// Every write or trim resolves it before changing either buffers or counters.
    private var wrappedFlag: Bool? = false

    private var wrapped: Bool {
        wrappedFlag ?? (idx < (keys?.dim(2) ?? 0) && offset > idx)
    }

    /// Model-native sliding-window caches deliberately keep their architectural
    /// window and do not participate in requested-capacity validation.
    package var capacityOrigin = CapacityOrigin.modelNative

    /// A checkpoint of this cache taken before it evicted anything.
    ///
    /// A trim restores it until the cache evicts. The write that first evicts copies the
    /// checkpoint's prefix here first, so the checkpoint holds no copy unless it needs one.
    package final class DeferredCheckpointCopy {
        package let offset: Int
        package fileprivate(set) var copy: RotatingKVCache?

        fileprivate init(offset: Int) {
            self.offset = offset
        }
    }

    private struct PendingCheckpointCopy {
        weak var checkpoint: DeferredCheckpointCopy?
    }

    /// Checkpoints whose prefix this cache still holds.
    private var pendingCheckpointCopies = [PendingCheckpointCopy]()

    /// Records a checkpoint at the current offset. The cache must not have evicted.
    package func deferCheckpointCopy() -> DeferredCheckpointCopy {
        precondition(evictedTokenCount == 0, "an evicting cache must copy its checkpoint now")
        let checkpoint = DeferredCheckpointCopy(offset: offset)
        pendingCheckpointCopies.removeAll { $0.checkpoint == nil }
        pendingCheckpointCopies.append(PendingCheckpointCopy(checkpoint: checkpoint))
        return checkpoint
    }

    /// Registers an independent checkpoint on a copy of this cache.
    package static func copyCheckpoint(
        _ checkpoint: DeferredCheckpointCopy, from source: RotatingKVCache?,
        to destination: RotatingKVCache?
    ) -> DeferredCheckpointCopy {
        let independent = DeferredCheckpointCopy(offset: checkpoint.offset)
        independent.copy = checkpoint.copy
        if independent.copy == nil, let source, let destination,
            source.pendingCheckpointCopies.contains(where: { $0.checkpoint === checkpoint })
        {
            destination.pendingCheckpointCopies.append(
                PendingCheckpointCopy(checkpoint: independent))
        }
        return independent
    }

    /// Copies the prefix of each pending checkpoint, before a write evicts it.
    private func copyPendingCheckpoints() {
        let pending = pendingCheckpointCopies.compactMap(\.checkpoint)
        pendingCheckpointCopies.removeAll()
        guard evictedTokenCount == 0 else { return }
        for checkpoint in pending where checkpoint.copy == nil {
            let prefix = copy() as! RotatingKVCache
            prefix.trim(offset - checkpoint.offset)
            let copy = prefix.copyForCheckpoint() as! RotatingKVCache
            asyncEval(copy.innerState())
            checkpoint.copy = copy
        }
    }

    /// Copies the pending checkpoints when the ring is full, since every write from then on
    /// evicts.
    private func copyPendingCheckpointsBeforeEviction() {
        let live = wrapped ? (keys?.dim(2) ?? 0) : idx
        if live >= storageCapacity, !pendingCheckpointCopies.isEmpty {
            copyPendingCheckpoints()
        }
    }

    /// A later write would replace rows that checkpoints past `offset` still describe.
    private func dropPendingCheckpointCopies(above offset: Int) {
        pendingCheckpointCopies.removeAll { ($0.checkpoint?.offset ?? .max) > offset }
    }

    package var preservedPrefixTokens: Int { keep }

    public override var maxSize: Int? { maxCacheSize }

    public override var evictedTokenCount: Int {
        let retained = wrapped ? (keys?.dim(2) ?? 0) : idx
        return Swift.max(0, offset - retained)
    }

    /// Number of leading tokens that are never rotated out of the window.
    var keepCount: Int { keep }

    public init(maxSize: Int, keep: Int = 0, step: Int = 256, rewindCapacity: Int = 0) {
        precondition(rewindCapacity >= 0 && maxSize <= Int.max - rewindCapacity)
        self.maxCacheSize = maxSize
        self.keep = keep
        self.step = step
        self.rewindCapacity = rewindCapacity
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        [self.keys, self.values].compactMap { $0 }
    }

    private func trim(trimSize: Int, _ array: MLXArray, append: MLXArray? = nil) -> MLXArray {
        var toCat: [MLXArray] = []
        if trimSize > 0 {
            toCat = [
                array[.ellipsis, ..<keep, 0...],
                array[.ellipsis, (trimSize + keep)..., 0...],
            ]
        } else {
            toCat = [array]
        }
        if let append {
            toCat.append(append)
        }
        return concatenated(toCat, axis: 2)
    }

    private func temporalOrder(_ array: MLXArray) -> MLXArray {
        // Rearrange the cache into temporal order, slicing off the end if unused.
        // `idx` bounds the live rows: after a post-wrap trim the logical `offset`
        // exceeds the rows actually held, so the layout question is `wrapped`,
        // never an `idx`/`offset` comparison.
        if idx == array.dim(2) {
            return array
        } else if wrapped {
            return concatenated(
                [
                    array[.ellipsis, ..<keep, 0...],
                    array[.ellipsis, idx..., 0...],
                    array[.ellipsis, keep ..< idx, 0...],
                ], axis: 2)
        } else {
            return array[.ellipsis, ..<idx, 0...]
        }
    }

    /// The trailing `tail` cache entries in chronological order, without mutating the cache.
    ///
    /// `update(keys:values:)` is the only other way to read a rotating cache's contents, and it
    /// necessarily writes. This is the read-only counterpart: `keys`, `values`, `idx` and
    /// `offset` are all left exactly as they were, so a caller can present the ring's history
    /// alongside K/V it has not committed yet.
    ///
    /// The view slices only the requested rows, preserving the pinned `keep` prefix.
    /// Contiguous views need no copy; views crossing the ring boundary concatenate only
    /// the selected segments. Historical reserve rows are never linearized for attention.
    ///
    /// The pinned `keep` prefix is a floor, not just a splice point: a `tail` below it still
    /// comes back, because those entries are not evictable and a view that dropped them would be
    /// a context this ring can never present. With `keep == 0` -- every sliding-window model --
    /// the floor is zero and the length is exactly `min(tail, count)`.
    ///
    /// - Parameter tail: Requested number of trailing entries. Clamped to what the cache holds;
    ///   a negative value is read as zero.
    /// A configured rewind reserve is excluded from this attention view.
    ///
    /// - Returns: `(keys, values)` shaped `[B, kvHeads, n, headDim]`, or `nil` before the
    ///   first write. The length is clamped to available attention history and floored
    ///   at the retained pinned prefix length.
    package func logicalView(tail: Int) -> (MLXArray, MLXArray)? {
        retainedView(tail: rewindCapacity > 0 ? Swift.min(tail, maxCacheSize) : tail)
    }

    private func retainedView(tail: Int) -> (MLXArray, MLXArray)? {
        guard let keys, let values, let ranges = retainedRanges(tail: tail) else { return nil }
        func view(_ array: MLXArray) -> MLXArray {
            let parts = ranges.map { array[.ellipsis, $0, 0...] }
            return parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
        }
        return (view(keys), view(values))
    }

    /// Storage rows holding the trailing `tail` entries, in chronological order.
    private func retainedRanges(tail: Int) -> [Range<Int>]? {
        guard let keys else { return nil }

        let available = wrapped ? keys.dim(2) : idx
        let prefix = Swift.min(keep, available)
        let requested = Swift.min(Swift.max(tail, 0), available)
        let bound = Swift.max(requested, prefix)

        if !wrapped || idx == available {
            if prefix == 0 || bound == available {
                return [(available - bound) ..< available]
            }
        } else if prefix == 0 && bound <= idx {
            return [(idx - bound) ..< idx]
        }

        let recent = Swift.min(bound - prefix, idx - prefix)
        let older = bound - prefix - recent
        return [0 ..< prefix, (available - older) ..< available, (idx - recent) ..< idx]
            .filter { !$0.isEmpty }
    }

    /// Marks the storage rows inside the attention window, so a decode step can attend the
    /// ring in place and leave the rewind reserve out.
    private func attentionWindowMask(rows: Int) -> MLXArray? {
        guard rows > maxCacheSize, let ranges = retainedRanges(tail: maxCacheSize) else {
            return nil
        }
        var inWindow = [Bool](repeating: false, count: rows)
        for range in ranges {
            inWindow.replaceSubrange(range, with: repeatElement(true, count: range.count))
        }
        return MLXArray(inWindow)
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        logicalView(tail: .max)
    }

    /// The slot after the newest key when the last ``update(keys:values:)`` returned the
    /// whole ring out of temporal order, or `nil` when it returned the keys oldest first.
    /// The ring holds the slots after the pinned `keep` prefix.
    ///
    /// Models with relative position biases use it to find the distance of each key.
    package var ringWriteIndex: Int? {
        guard rewindCapacity == 0, wrapped, let keys, idx < keys.dim(2) else {
            return nil
        }
        return idx
    }

    private func updateConcat(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if self.keys == nil {
            self.keys = keys
            self.values = values
        } else {
            // Put the keys/values in temporal order to preserve context
            self.keys = temporalOrder(self.keys!)
            self.values = temporalOrder(self.values!)
            idx = self.keys!.dim(2)

            // Prefill temporarily retains storageCapacity + S - 1 rows so each
            // query has its attention window and the rewind reserve survives.
            let trimSize = idx - storageCapacity + 1
            self.keys = trim(trimSize: trimSize, self.keys!, append: keys)
            self.values = trim(trimSize: trimSize, self.values!, append: values)
        }

        offset += keys.dim(2)
        idx = self.keys!.dim(2)
        wrappedFlag = false

        return (self.keys!, self.values!)
    }

    private func updateInPlace(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let B = keys.dim(0)
        let nKVHeads = keys.dim(1)
        let S = keys.dim(2)
        let kHeadDim = keys.dim(3)
        let vHeadDim = values.dim(3)

        // May not have hit the max size yet, so potentially keep growing the cache.
        // Fill is tracked by `idx`, not `offset`: after a post-wrap trim the logical
        // offset exceeds the rows actually held, and growth must resume from the rows.
        let filled = self.keys?.dim(2) ?? 0
        if self.keys == nil || (!wrapped && idx >= filled && filled < storageCapacity) {
            let newSize = min(step, storageCapacity - filled)

            let kShape = [B, nKVHeads, newSize, kHeadDim]
            let vShape = [B, nKVHeads, newSize, vHeadDim]
            let newK = MLXArray.zeros(kShape, dtype: keys.dtype)
            let newV = MLXArray.zeros(vShape, dtype: values.dtype)

            if let currentKeys = self.keys, let currentValues = self.values {
                self.keys = concatenated([currentKeys, newK], axis: 2)
                self.values = concatenated([currentValues, newV], axis: 2)
            } else {
                self.keys = newK
                self.values = newV
            }
        }

        // Trim if needed
        let trimSize = self.keys!.dim(2) - storageCapacity
        if trimSize > 0 {
            self.keys = trim(trimSize: trimSize, self.keys!)
            self.values = trim(trimSize: trimSize, self.values!)
            idx = storageCapacity
        }

        // Rotate if we've hit the end
        if idx == storageCapacity {
            idx = keep
            wrappedFlag = true
        }

        // Assign
        self.keys![.ellipsis, idx ..< (idx + S), 0...] = keys
        self.values![.ellipsis, idx ..< (idx + S), 0...] = values
        offset += S
        idx += S

        // Return the appropriate cache slice: live rows are bounded by `idx` in
        // temporal layout, while a wrapped ring is fully live.
        if !wrapped, idx < self.keys!.dim(2) {
            return (
                self.keys![.ellipsis, ..<idx, 0...],
                self.values![.ellipsis, ..<idx, 0...]
            )
        }
        return (self.keys!, self.values!)
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        wrappedFlag = wrapped
        let count = keys.dim(2)
        if rewindCapacity > 0, count == 0 {
            return logicalView(tail: maxCacheSize) ?? (keys, values)
        }
        let live = wrapped ? (self.keys?.dim(2) ?? 0) : idx
        copyPendingCheckpointsBeforeEviction()
        let result =
            if count == 1 {
                updateInPlace(keys: keys, values: values)
            } else {
                updateConcat(keys: keys, values: values)
            }
        if rewindCapacity > 0 {
            // Historical reserve rows never participate in attention.
            return retainedView(tail: Swift.min(live, maxCacheSize - 1) + count)!
        }
        return result
    }

    /// Attends a single decode token to the ring in place when a rewind reserve is configured.
    ///
    /// ``update(keys:values:)`` returns a copy of the window without the reserve rows. This
    /// masks the reserve rows instead, so a reserve costs no copy per token. Other writes and
    /// caller-supplied masks take the ``update(keys:values:)`` path unchanged.
    public func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard rewindCapacity > 0, keys.dim(2) == 1, case .none = mask else {
            let (cachedKeys, cachedValues) = update(keys: keys, values: values)
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: cachedKeys, values: cachedValues, scale: scale,
                mask: mask)
        }
        wrappedFlag = wrapped
        copyPendingCheckpointsBeforeEviction()
        let (ringKeys, ringValues) = updateInPlace(keys: keys, values: values)
        let windowMask = attentionWindowMask(rows: ringKeys.dim(2))
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: ringKeys, values: ringValues, scale: scale,
            mask: windowMask.map { .array($0) } ?? .none)
    }

    public override var state: [MLXArray] {
        get {
            guard let keys = self.keys, let values = self.values else { return [] }
            if !wrapped, idx < keys.dim(2) {
                return [
                    keys[.ellipsis, ..<idx, 0...],
                    values[.ellipsis, ..<idx, 0...],
                ]
            } else {
                return [keys, values]
            }
        }
        set {
            guard newValue.count == 2 else {
                fatalError("RotatingKVCache state must have exactly 2 arrays")
            }
            self.keys = newValue[0]
            self.values = newValue[1]
            // Note: RotatingKVCache doesn't set offset from keys like KVCache does
            // The offset is managed through meta_state
        }
    }

    var temporalState: [MLXArray] {
        guard let keys = self.keys, let values = self.values else { return [] }
        return [temporalOrder(keys), temporalOrder(values)]
    }

    public override var metaState: [String] {
        get {
            var metadata = [
                String(keep), String(maxCacheSize), String(step), String(offset), String(idx),
                capacityOrigin.rawValue, String(wrapped),
            ]
            if rewindCapacity > 0 { metadata.append(String(rewindCapacity)) }
            return metadata
        }
        set {
            guard (5 ... 8).contains(newValue.count) else {
                fatalError("RotatingKVCache metaState must have 5 to 8 values")
            }
            guard let keepVal = Int(newValue[0]),
                let stepVal = Int(newValue[2]),
                let offsetVal = Int(newValue[3]),
                let idxVal = Int(newValue[4])
            else {
                fatalError("Failed to convert metaState values to integers")
            }
            if newValue[1] == "None" {
                fatalError(
                    "RotatingKVCache requires a non-nil maxSize. Cannot load cache with maxSize=None."
                )
            }
            guard let maxSizeVal = Int(newValue[1]) else {
                fatalError("Failed to convert maxCacheSize '\(newValue[1])' to integer")
            }
            self.keep = keepVal
            self.maxCacheSize = maxSizeVal
            if newValue.count == 8 {
                guard let reserve = Int(newValue[7]), reserve >= 0,
                    maxSizeVal <= Int.max - reserve
                else { fatalError("Invalid RotatingKVCache rewind capacity") }
                self.rewindCapacity = reserve
            } else {
                self.rewindCapacity = 0
            }
            self.step = stepVal
            self.offset = offsetVal
            self.idx = idxVal
            if newValue.count >= 6 {
                guard let origin = CapacityOrigin(rawValue: newValue[5]) else {
                    fatalError("Invalid RotatingKVCache capacity origin '\(newValue[5])'")
                }
                self.capacityOrigin = origin
            } else {
                self.capacityOrigin = .modelNative
            }
            if newValue.count >= 7 {
                guard let wrappedValue = Bool(newValue[6]) else {
                    fatalError("Invalid RotatingKVCache wrapped flag '\(newValue[6])'")
                }
                self.wrappedFlag = wrappedValue
            } else {
                // Either setter may run first. Defer inference until the restored
                // arrays are available, then freeze the layout before any mutation.
                self.wrappedFlag = nil
            }
            dropPendingCheckpointCopies(above: offsetVal)
        }
    }

    public override var isTrimmable: Bool {
        isTrimmable(after: 0)
    }

    public override var maxTrimCount: Int {
        let live = wrapped ? (keys?.dim(2) ?? 0) : idx
        guard live <= offset else { return 0 }
        return live == offset ? offset : Swift.max(0, live - maxCacheSize)
    }

    public override func isTrimmable(after positions: Int) -> Bool {
        // This conservative predicate requires the whole prefix. Counted rewinds
        // can also use the limited history described by `maxTrimCount`.
        let live = wrapped ? (keys?.dim(2) ?? 0) : idx
        guard keys == nil || live == offset else { return false }
        return positions >= 0 && offset >= 0 && offset < storageCapacity
            && positions < storageCapacity - offset
    }

    /// Rewind the newest `n` positions.
    ///
    /// Before the ring wraps this is exact bookkeeping. After it wraps, the ring is
    /// linearized and the newest rows are cut: the cache stays consistent and the
    /// logical offset rewinds, but rows the rewound writes overwrote at the old edge
    /// of the window cannot come back, so the window is up to `n` rows short until
    /// it refills. An exact rewind requires `n <= maxTrimCount`; a configured
    /// reserve extends that limit beyond rotation.
    /// Once older rows have been evicted, trimming stops at the pinned `keep` prefix.
    @discardableResult
    public override func trim(_ n: Int) -> Int {
        guard n > 0, let keys, let values else { return 0 }
        wrappedFlag = wrapped
        let live = wrapped ? keys.dim(2) : idx
        // A gap between history and live rows means eviction has occurred. Preserve
        // the pinned prefix regardless of layout, including after repeated trims.
        // Without a gap, an exact rewind can still remove any of the original rows.
        let minimum = offset > live ? Swift.min(keep, live) : 0
        let trimmed = Swift.min(n, live - minimum)
        guard trimmed > 0 else { return 0 }
        let bound = live - trimmed

        if wrapped || keys.dim(2) > storageCapacity {
            // Linearize a ring before cutting its newest rows. Also shrink oversized
            // prefill buffers: the next single-token write compacts those buffers to
            // storageCapacity and must not treat a discarded suffix as live history.
            self.keys = temporalOrder(keys)[.ellipsis, ..<bound, 0...]
            self.values = temporalOrder(values)[.ellipsis, ..<bound, 0...]
        }
        idx = bound
        offset -= trimmed
        wrappedFlag = false
        dropPendingCheckpointCopies(above: offset)
        return trimmed
    }

    /// Optimized mask creation for rotating cache with offset capping
    public override func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n > 1 {
            // Multi-token case. The mask must span the rows the write will present:
            // in temporal layout that is the live rows (`idx`), which fall below the
            // logical offset after a post-wrap trim.
            let actualWindowSize = windowSize ?? maxCacheSize
            let liveRows = wrapped ? maxCacheSize : idx
            let cappedOffset = min(maxCacheSize - 1, liveRows)

            // A narrower window measures the pinned prefix by position. Once the cache has
            // evicted, the rows after the prefix sit `offset - cappedOffset` positions later
            // than their row.
            if keep > 0, actualWindowSize < maxCacheSize {
                guard offset + n > actualWindowSize || returnArray else { return .causal }
                let rinds = MLXArray(Int32(0) ..< Int32(cappedOffset + n))[.newAxis]
                let keys = which(rinds .< keep, rinds, rinds + (offset - cappedOffset))
                let queries = MLXArray(Int32(offset) ..< Int32(offset + n))[0..., .newAxis]
                return .array((queries .>= keys) & (queries .< keys + actualWindowSize))
            }

            // Decide if we need an array mask
            if cappedOffset + n > actualWindowSize || returnArray {
                // A different attention window must not force the pinned prefix visible.
                guard keep > 0, actualWindowSize == maxCacheSize else {
                    return .array(
                        createCausalMask(n: n, offset: cappedOffset, windowSize: actualWindowSize))
                }
                // The pinned prefix uses `keep` slots of the window; recent rows use the rest.
                let rinds = MLXArray(Int32(0) ..< Int32(cappedOffset + n))[.newAxis]
                let linds = MLXArray(Int32(cappedOffset) ..< Int32(cappedOffset + n))[
                    0..., .newAxis]
                let causal = linds .>= rinds
                let pinned = rinds .< keep
                let recent = linds .< rinds + (actualWindowSize - keep)
                return .array(causal & (pinned | recent))
            }
            return .causal
        } else {
            // Single token case (n == 1)
            guard let windowSize = windowSize else {
                return .none
            }

            if rewindCapacity > 0 {
                let live = wrapped ? storageCapacity : idx
                let count = Swift.min(maxCacheSize - 1, live) + 1
                let pinsNarrowerWindow = keep > 0 && windowSize < maxCacheSize
                guard count > windowSize || (pinsNarrowerWindow && offset >= windowSize) else {
                    return .none
                }
                // The write returns the window oldest first, so the new token is the last row.
                return .array(windowMask(rows: count, newest: count - 1, windowSize: windowSize))
            }

            // May need a mask when window_size < max_size and cache has wrapped
            if offset >= windowSize, maxCacheSize > windowSize {
                let maskSize = (!wrapped && idx < maxCacheSize) ? idx + 1 : maxCacheSize
                // A full ring writes the new token just after the pinned prefix.
                let newest = idx >= maxCacheSize ? keep : idx
                return .array(windowMask(rows: maskSize, newest: newest, windowSize: windowSize))
            }
            return .none
        }
    }

    /// The rows a single new token sees through a window narrower than the cache. A pinned row
    /// is as old as its position; the others count back from the new token around the ring.
    private func windowMask(rows: Int, newest: Int, windowSize: Int) -> MLXArray {
        let row = MLXArray(Int32(0) ..< Int32(rows))
        let ring = Int32(Swift.max(maxCacheSize - keep, 1))
        let age = which(
            row .< Int32(keep), Int32(offset) - row, (Int32(newest) + ring - row) % ring)
        return age .< Int32(windowSize)
    }

    public var debugDescription: String {
        "\(String(describing: Self.self)) offset: \(offset), maxSize: \(maxCacheSize.description), keep: \(keep), idx: \(idx), wrapped: \(wrapped)"
    }

    public override func copy() -> any KVCache {
        let new = RotatingKVCache(maxSize: maxCacheSize, keep: keep, step: step)
        let s = self.state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        new.metaState = self.metaState
        return new
    }

    /// Excludes a multi-token prefill's temporary rows beyond the configured history.
    package func copyForCheckpoint() -> any KVCache {
        let new = copy() as! RotatingKVCache
        if (keys?.dim(2) ?? 0) > storageCapacity,
            let (keys, values) = retainedView(tail: storageCapacity)
        {
            new.keys = keys
            new.values = values
            new.idx = keys.dim(2)
            new.wrappedFlag = false
        }
        new.keys = new.keys.map(materializedCacheState)
        new.values = new.values.map(materializedCacheState)
        return new
    }

    /// Convert to a quantized cache.
    ///
    /// Rotating-cache quantization needs a representation that preserves temporal ordering and
    /// rotation metadata. Until that representation exists, callers can recover by retaining the
    /// full-precision rotating cache.
    ///
    /// - Throws: Always, because rotating-cache quantization is not implemented.
    public func toQuantized(groupSize: Int = 64, bits: Int = 4) throws -> QuantizedKVCache {
        throw KVCacheError(
            message:
                "RotatingKVCache quantization is not implemented because its temporal ordering requires dedicated handling."
        )
    }
}

/// Unlimited-OCR Reference Sliding Window Attention (R-SWA) cache.
///
/// Keeps the full prompt/prefill KV, then appends decode tokens until a ring of
/// ``windowSize`` is full. Afterwards new decode keys/values overwrite that ring
/// while `offset` (and therefore RoPE absolute positions) keeps increasing.
///
/// Extends ``BaseKVCache`` directly (like ``RotatingKVCache``) rather than
/// ``KVCacheSimple`` so KV quantization never treats it as a plain growable
/// cache — quantizing would freeze the ring slots and break in-place overwrite.
///
/// The model fixes the prefix with ``beginPrefill(promptLength:)`` before a
/// chunked prefill. Otherwise the first update marks it at `offset + length`,
/// as mlx-vlm's language model does on a fresh cache.
///
/// Do **not** substitute ``RotatingKVCache`` — that cache keeps leading tokens and
/// rotates from the start, which is a different sliding-window semantics.
///
/// Port of Python `mlx_vlm.models.unlimited_ocr.language.RingSlidingKVCache`.
public class RingSlidingKVCache: BaseKVCache, CustomDebugStringConvertible {
    public override class var serializedClassName: String? { "RingSlidingKVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "RingSlidingKVCache", state: state, stateCounts: [0, 2],
            metadata: metaState, metadataCounts: [4])
        let values = try promptCacheIntegers(metaState, className: "RingSlidingKVCache")
        let cache = RingSlidingKVCache(windowSize: max(values[0], 1))
        if !state.isEmpty {
            cache.state = state
        }
        cache.metaState = metaState
        return cache
    }

    public private(set) var windowSize: Int
    public private(set) var prefillLength: Int?
    public var step = 256

    private var keys: MLXArray?
    private var values: MLXArray?
    private var ringPos: Int = 0

    /// Logical retained length once the decode ring is active: `prefill + window`.
    public override var maxSize: Int? {
        guard let prefillLength else { return nil }
        return prefillLength + windowSize
    }

    public init(windowSize: Int) {
        precondition(windowSize > 0, "RingSlidingKVCache windowSize must be > 0")
        self.windowSize = windowSize
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        [self.keys, self.values].compactMap { $0 }
    }

    /// The ring has overwritten at least one token since the prefix was marked.
    package var hasLostHistory: Bool {
        guard let capacity = maxSize else { return false }
        return offset > capacity
    }

    /// Protects all cached tokens and the incoming prompt before a chunked prefill.
    /// A cache that has overwritten history must be rebuilt from the full prompt first.
    public func beginPrefill(promptLength: Int) {
        guard !hasLostHistory else { return }
        prefillLength = offset + promptLength
    }

    /// Append to the growing (pre-ring) region with ``KVCacheSimple``-style
    /// step-quantized allocation.
    private func appendGrowing(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let previous = self.offset

        let reset =
            if let currentKeys = self.keys, (previous + keys.dim(2)) > currentKeys.dim(2) {
                true
            } else {
                self.keys == nil
            }
        if reset {
            let batch = keys.dim(0)
            let kvHeads = keys.dim(1)
            let kHeadDim = keys.dim(3)
            let vHeadDim = values.dim(3)

            let nSteps = (step + keys.dim(2) - 1) / step
            let kShape = [batch, kvHeads, nSteps * step, kHeadDim]
            let vShape = [batch, kvHeads, nSteps * step, vHeadDim]
            let newK = MLXArray.zeros(kShape, dtype: keys.dtype)
            let newV = MLXArray.zeros(vShape, dtype: values.dtype)

            if var currentKeys = self.keys, var currentValues = self.values {
                if previous % step != 0 {
                    currentKeys = currentKeys[.ellipsis, ..<previous, 0...]
                    currentValues = currentValues[.ellipsis, ..<previous, 0...]
                }
                self.keys = concatenated([currentKeys, newK], axis: 2)
                self.values = concatenated([currentValues, newV], axis: 2)
            } else {
                self.keys = newK
                self.values = newV
            }
        }

        self.offset += keys.dim(2)

        self.keys?[.ellipsis, previous ..< self.offset, 0...] = keys
        self.values?[.ellipsis, previous ..< self.offset, 0...] = values

        return (
            self.keys![.ellipsis, ..<self.offset, 0...],
            self.values![.ellipsis, ..<self.offset, 0...]
        )
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let seqLen = keys.dim(2)

        if prefillLength == nil {
            prefillLength = offset + seqLen
        }

        let prefill = prefillLength!
        let capacity = prefill + windowSize

        // Still filling the window and this step fits: plain growth.
        if offset + seqLen <= capacity {
            let result = appendGrowing(keys: keys, values: values)
            if offset == capacity {
                ringPos = 0
            }
            return result
        }

        // Steady-state single-token decode: overwrite the ring in place.
        if seqLen == 1 {
            let slot = prefill + ringPos
            self.keys![.ellipsis, slot ..< (slot + 1), 0...] = keys
            self.values![.ellipsis, slot ..< (slot + 1), 0...] = values
            ringPos = (ringPos + 1) % windowSize
            offset += 1
            return (
                self.keys![.ellipsis, ..<capacity, 0...],
                self.values![.ellipsis, ..<capacity, 0...]
            )
        }

        // Multi-token step overlapping the ring: like ``RotatingKVCache``'s
        // concat path, temporarily exceed the bound so every new token sees its
        // full window. Returns [prefix | last (windowSize - 1) decode tokens |
        // new tokens] in temporal order, then retains only the last
        // `windowSize` decode tokens for subsequent steps.
        return updateConcatRing(keys: keys, values: values, prefill: prefill, capacity: capacity)
    }

    private func updateConcatRing(
        keys: MLXArray, values: MLXArray, prefill: Int, capacity: Int
    ) -> (MLXArray, MLXArray) {
        let seqLen = keys.dim(2)
        let decodeLen = min(offset - prefill, windowSize)
        let keep = min(decodeLen, windowSize - 1)

        // Retained decode region in temporal order, trimmed to the last `keep`.
        func orderedDecode(_ buffer: MLXArray) -> MLXArray? {
            guard keep > 0 else { return nil }
            let ordered: MLXArray
            if offset >= capacity, ringPos > 0 {
                ordered = concatenated(
                    [
                        buffer[.ellipsis, (prefill + ringPos) ..< capacity, 0...],
                        buffer[.ellipsis, prefill ..< (prefill + ringPos), 0...],
                    ], axis: 2)
            } else {
                ordered = buffer[.ellipsis, prefill ..< (prefill + decodeLen), 0...]
            }
            return ordered[.ellipsis, (decodeLen - keep)..., 0...]
        }

        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if prefill > 0 {
            kParts.append(self.keys![.ellipsis, ..<prefill, 0...])
            vParts.append(self.values![.ellipsis, ..<prefill, 0...])
        }
        if let orderedKeys = orderedDecode(self.keys!),
            let orderedValues = orderedDecode(self.values!)
        {
            kParts.append(orderedKeys)
            vParts.append(orderedValues)
        }
        kParts.append(keys)
        vParts.append(values)
        let wideKeys = concatenated(kParts, axis: 2)
        let wideValues = concatenated(vParts, axis: 2)

        // Retain [prefix | last windowSize decode tokens] in temporal order;
        // `keep + seqLen >= windowSize` whenever this path is reached, so the
        // tail never reaches back into the prefix.
        let wideLength = wideKeys.dim(2)
        let tailKeys = wideKeys[.ellipsis, (wideLength - windowSize)..., 0...]
        let tailValues = wideValues[.ellipsis, (wideLength - windowSize)..., 0...]
        if prefill > 0 {
            self.keys = concatenated(
                [wideKeys[.ellipsis, ..<prefill, 0...], tailKeys], axis: 2)
            self.values = concatenated(
                [wideValues[.ellipsis, ..<prefill, 0...], tailValues], axis: 2)
        } else {
            self.keys = tailKeys
            self.values = tailValues
        }
        ringPos = 0
        offset += seqLen
        return (wideKeys, wideValues)
    }

    public override func makeMask(
        n: Int, windowSize maskWindowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        // Prefill / warmup (cache purely growing): standard causal.
        guard let prefill = prefillLength, offset + n > prefill + self.windowSize else {
            return super.makeMask(n: n, windowSize: nil, returnArray: returnArray)
        }

        // Steady-state decode (q_len=1) attends over retained prompt + every
        // ring slot with no extra window mask.
        if n == 1 {
            return .none
        }

        // Multi-token step overlapping the ring: `update` returns
        // [prefix | last keep decode tokens | n new tokens] in temporal order.
        // Each query attends the full prefix plus decode positions within its
        // trailing window of `windowSize` (its own position included).
        let window = self.windowSize
        let keep = min(min(offset - prefill, window), window - 1)

        var columnPositions = [Int32]()
        columnPositions.reserveCapacity(prefill + keep + n)
        for position in 0 ..< prefill {
            columnPositions.append(Int32(position))
        }
        for position in (offset - keep) ..< (offset + n) {
            columnPositions.append(Int32(position))
        }

        let rows = MLXArray(Int32(offset) ..< Int32(offset + n))[0..., .newAxis]
        let cols = MLXArray(columnPositions)[.newAxis]
        let causal = rows .>= cols
        let inWindow = cols .>= (rows - Int32(window - 1))
        let isPrefix = cols .< Int32(prefill)
        return .array(causal & (inWindow | isPrefix))
    }

    public override var state: [MLXArray] {
        get {
            guard let keys = self.keys, let values = self.values else { return [] }
            let end: Int
            if let prefillLength {
                end = min(offset, prefillLength + windowSize)
            } else {
                end = offset
            }
            return [
                keys[.ellipsis, ..<end, 0...],
                values[.ellipsis, ..<end, 0...],
            ]
        }
        set {
            guard newValue.count == 2 else {
                fatalError("RingSlidingKVCache state must have exactly 2 arrays")
            }
            self.keys = newValue[0]
            self.values = newValue[1]
            self.offset = self.keys?.dim(2) ?? 0
            self.prefillLength = nil
            self.ringPos = 0
        }
    }

    public override var metaState: [String] {
        get {
            [
                String(windowSize),
                String(prefillLength ?? -1),
                String(offset),
                String(ringPos),
            ]
        }
        set {
            guard newValue.count == 4 else {
                fatalError("RingSlidingKVCache metaState must have exactly 4 values")
            }
            guard let window = Int(newValue[0]),
                let prefill = Int(newValue[1]),
                let offsetVal = Int(newValue[2]),
                let ring = Int(newValue[3])
            else {
                fatalError("Failed to convert RingSlidingKVCache metaState to integers")
            }
            self.windowSize = max(window, 1)
            self.prefillLength = prefill < 0 ? nil : prefill
            self.offset = offsetVal
            self.ringPos = ring
        }
    }

    public override var isTrimmable: Bool {
        isTrimmable(after: 0)
    }

    public override func isTrimmable(after positions: Int) -> Bool {
        // Once the ring is active, trimming would desync ring slots.
        guard let prefillLength else { return true }
        return offset + positions < prefillLength + windowSize
    }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        guard isTrimmable else { return 0 }
        let trimmed = min(offset, n)
        offset -= trimmed
        if let prefill = prefillLength, offset < prefill {
            // Trimmed into the prefix: unmark it, so the next update marks it again.
            // Trimming back to the boundary keeps it, so retried tokens stay out of the prefix.
            prefillLength = nil
            ringPos = 0
        }
        return trimmed
    }

    public override func copy() -> any KVCache {
        let new = RingSlidingKVCache(windowSize: windowSize)
        new.step = self.step
        let s = self.state
        if !s.isEmpty {
            // Assigning state resets ring metadata; restore meta afterward.
            new.state = s.map { $0[.ellipsis] }
        }
        new.metaState = self.metaState
        return new
    }

    public var debugDescription: String {
        "RingSlidingKVCache offset: \(offset), window: \(windowSize), prefill: \(prefillLength.map(String.init) ?? "nil"), ringPos: \(ringPos)"
    }
}

func resolvedKVQuantizationGroupSize(
    requested: Int,
    keyHeadDim: Int,
    valueHeadDim: Int
) -> Int? {
    let requested = max(1, requested)
    let compatible = [32, 64, 128].filter {
        keyHeadDim.isMultiple(of: $0) && valueHeadDim.isMultiple(of: $0)
    }
    guard !compatible.isEmpty else { return nil }
    return compatible.min { lhs, rhs in
        let lhsDistance = abs(lhs - requested)
        let rhsDistance = abs(rhs - requested)
        if lhsDistance == rhsDistance {
            return lhs < rhs
        }
        return lhsDistance < rhsDistance
    }
}

/// Quantized KV cache for memory efficiency using MLX quantization
public class QuantizedKVCache: BaseKVCache, QuantizedKVCacheProtocol {
    public override class var serializedClassName: String? { "QuantizedKVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "QuantizedKVCache", state: state, stateCounts: [0, 4, 6],
            metadata: metaState, metadataCounts: [4])
        let values = try promptCacheIntegers(metaState, className: "QuantizedKVCache")
        let cache = QuantizedKVCache(groupSize: values[2], bits: values[3])
        if !state.isEmpty {
            cache.state = state
        }
        cache.metaState = metaState
        return cache
    }

    private var keys: (MLXArray, MLXArray, MLXArray?)?
    private var values: (MLXArray, MLXArray, MLXArray?)?
    private let step: Int
    public private(set) var groupSize: Int
    public private(set) var bits: Int
    public let mode: QuantizationMode

    public init(groupSize: Int = 64, bits: Int = 8, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.step = 256
        self.mode = mode
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        var arrays: [MLXArray] = []
        if let keys = keys {
            arrays.append(contentsOf: [keys.0, keys.1, keys.2].compactMap { $0 })
        }
        if let values = values {
            arrays.append(contentsOf: [values.0, values.1, values.2].compactMap { $0 })
        }
        return arrays
    }

    /// Tree map equivalent for applying function to tuple elements
    private func treeMap<T>(_ transform: (MLXArray) -> T, _ tuple: (MLXArray, MLXArray, MLXArray?))
        -> (T, T, T?)
    {
        if let biases = tuple.2 {
            return (transform(tuple.0), transform(tuple.1), transform(biases))

        } else {
            return (transform(tuple.0), transform(tuple.1), nil)
        }
    }

    /// Tree map for two tuples (like Python's tree_map over (keys, values))
    private func treeMapPair<T>(
        _ transform: (MLXArray) -> T, _ tuple1: (MLXArray, MLXArray, MLXArray?),
        _ tuple2: (MLXArray, MLXArray, MLXArray?)
    ) -> ((T, T, T?), (T, T, T?)) {
        return (treeMap(transform, tuple1), treeMap(transform, tuple2))
    }

    /// Create initial quantized tuples (like Python's init_quant)
    private func initQuant(dim: Int, shape: [Int], dtype: DType) -> (MLXArray, MLXArray, MLXArray?)
    {
        // Create temporary zero arrays and quantize them using native MLX Swift
        let tempArray = MLXArray.zeros(shape + [dim], dtype: dtype)
        let quantized = quantized(tempArray, groupSize: groupSize, bits: bits)

        return (quantized.wq, quantized.scales, quantized.biases)
    }

    /// Expand quantized tuple
    private func expandQuant(_ quantTuple: (MLXArray, MLXArray, MLXArray?), newShape: [Int]) -> (
        MLXArray, MLXArray, MLXArray?
    ) {
        return treeMap(
            { array in
                let newArray = MLXArray.zeros(newShape + [array.dim(-1)], dtype: array.dtype)
                return concatenated([array, newArray], axis: -2)
            }, quantTuple)
    }

    /// Get current quantized keys and values as tuples (efficient access)
    /// - Returns: Tuple of ((keyWeight, keyScales, keyBiases), (valueWeight, valueScales, valueBiases))
    public func getQuantizedState() -> (
        (MLXArray, MLXArray, MLXArray?), (MLXArray, MLXArray, MLXArray?)
    )? {
        guard let keys = keys, let values = values else { return nil }

        let trimmedKeys = treeMap({ $0[.ellipsis, ..<offset, 0...] }, keys)
        let trimmedValues = treeMap({ $0[.ellipsis, ..<offset, 0...] }, values)

        return (trimmedKeys, trimmedValues)
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard let (keys, values) = getQuantizedState() else { return nil }
        return (
            dequantized(
                keys.0, scales: keys.1, biases: keys.2,
                groupSize: groupSize, bits: bits, mode: mode),
            dequantized(
                values.0, scales: values.1, biases: values.2,
                groupSize: groupSize, bits: bits, mode: mode)
        )
    }

    /// Update cache and return quantized tuples (Python's update_and_fetch)
    /// This is needed because `update` in Swift must return `(MLXArray, MLXArray)`
    ///
    /// - Parameters:
    ///   - keys: New key data to add to cache
    ///   - values: New value data to add to cache
    /// - Returns: Quantized tuples (keys, values) as ((weight, scales, biases), (weight, scales, biases))
    public func updateQuantized(keys: MLXArray, values: MLXArray) -> (
        (MLXArray, MLXArray, MLXArray?), (MLXArray, MLXArray, MLXArray?)
    ) {
        let B = keys.dim(0)
        let nKVHeads = keys.dim(1)
        let numSteps = keys.dim(2)
        let kHeadDim = keys.dim(3)
        let vHeadDim = values.dim(3)
        let prev = offset
        let effectiveGroupSize = resolvedKVQuantizationGroupSize(
            requested: groupSize,
            keyHeadDim: kHeadDim,
            valueHeadDim: vHeadDim
        )
        if let effectiveGroupSize,
            effectiveGroupSize != groupSize,
            self.keys == nil,
            self.values == nil,
            offset == 0
        {
            self.groupSize = effectiveGroupSize
        }
        guard effectiveGroupSize != nil else {
            fatalError(
                "KV cache quantization requires head dimensions divisible by one of the supported group sizes (32, 64, 128). Requested group size: \(groupSize). Key head dim: \(kHeadDim). Value head dim: \(vHeadDim)."
            )
        }

        // Check if we need to expand the cache
        if self.keys == nil || (prev + numSteps) > self.keys!.0.dim(-2) {
            let newSteps = ((step + numSteps - 1) / step) * step
            let shape = [B, nKVHeads, newSteps]

            if let existingKeys = self.keys, let existingValues = self.values {
                // Trim if needed
                if prev % step != 0 {
                    // Use tree_map equivalent to trim both keys and values
                    let (trimmedKeys, trimmedValues) = treeMapPair(
                        { array in
                            array[.ellipsis, ..<prev, 0...]
                        }, existingKeys, existingValues)

                    self.keys = trimmedKeys
                    self.values = trimmedValues
                }

                // Expand using tree_map equivalent (Python's tree_map(expand_quant, ...))
                self.keys = expandQuant(self.keys!, newShape: shape)
                self.values = expandQuant(self.values!, newShape: shape)
            } else {
                // Initialize new quantized cache
                self.keys = initQuant(dim: kHeadDim, shape: shape, dtype: keys.dtype)
                self.values = initQuant(dim: vHeadDim, shape: shape, dtype: keys.dtype)
            }
        }

        offset += numSteps

        let quantizedKeys = quantized(keys, groupSize: groupSize, bits: bits)
        let quantizedValues = quantized(values, groupSize: groupSize, bits: bits)

        // Convert named tuples to positional tuples
        let qKeys = (quantizedKeys.wq, quantizedKeys.scales, quantizedKeys.biases)
        let qValues = (quantizedValues.wq, quantizedValues.scales, quantizedValues.biases)

        // Assign to storage
        guard let currentKeys = self.keys, let currentValues = self.values else {
            fatalError("Quantized cache not properly initialized")
        }

        // Update each component of the quantized tuples
        currentKeys.0[.ellipsis, prev ..< offset, 0...] = qKeys.0
        currentKeys.1[.ellipsis, prev ..< offset, 0...] = qKeys.1
        if let qKeysBiases = qKeys.2 {
            currentKeys.2![.ellipsis, prev ..< offset, 0...] = qKeysBiases
        }

        currentValues.0[.ellipsis, prev ..< offset, 0...] = qValues.0
        currentValues.1[.ellipsis, prev ..< offset, 0...] = qValues.1
        if let qValuesBiases = qValues.2 {
            currentValues.2![.ellipsis, prev ..< offset, 0...] = qValuesBiases
        }

        self.keys = currentKeys
        self.values = currentValues

        // Return quantized tuples
        let trimmedKeys = treeMap({ $0[.ellipsis, ..<offset, 0...] }, currentKeys)
        let trimmedValues = treeMap({ $0[.ellipsis, ..<offset, 0...] }, currentValues)

        return (trimmedKeys, trimmedValues)
    }

    /// This method is required by the KVCache protocol, but it is not intended to be used with QuantizedKVCache.
    /// Use `updateQuantized` instead.
    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError(
            "`update` was called on `QuantizedKVCache`. Use `updateQuantized` instead."
        )
    }

    /// Array of keys and values -- this will have either 6 elements or 4 elements (if biases are nil).
    public override var state: [MLXArray] {
        get {
            guard let keys = keys, let values = values else { return [] }

            if offset < keys.0.dim(2) {
                // Trim to current offset using tree_map
                let trimmedKeys = treeMap({ $0[.ellipsis, ..<offset, 0...] }, keys)
                let trimmedValues = treeMap({ $0[.ellipsis, ..<offset, 0...] }, values)
                // Flatten tuples to array for serialization
                return [
                    trimmedKeys.0, trimmedKeys.1, trimmedKeys.2, trimmedValues.0, trimmedValues.1,
                    trimmedValues.2,
                ].compactMap { $0 }
            } else {
                // Flatten tuples to array for serialization
                return [keys.0, keys.1, keys.2, values.0, values.1, values.2].compactMap { $0 }
            }
        }
        set {
            switch newValue.count {
            case 4:
                // nil biases case
                keys = (newValue[0], newValue[1], nil)
                values = (newValue[2], newValue[3], nil)
            case 6:
                keys = (newValue[0], newValue[1], newValue[2])
                values = (newValue[3], newValue[4], newValue[5])
            default:
                fatalError(
                    "QuantizedKVCache state must have exactly 6 or 4 arrays (3/2 for keys, 3/2 for values)"
                )
            }
        }
    }

    public override var metaState: [String] {
        get { [String(step), String(offset), String(groupSize), String(bits)] }
        set {
            guard newValue.count == 4 else {
                fatalError("QuantizedKVCache metaState must have exactly 4 values")
            }
            guard
                let offset = Int(newValue[1]),
                let groupSize = Int(newValue[2]),
                let bits = Int(newValue[3])
            else {
                fatalError("Failed to convert QuantizedKVCache metaState values to integers")
            }

            self.offset = offset
            self.groupSize = groupSize
            self.bits = bits
        }
    }

    public override var isTrimmable: Bool { true }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        offset -= trimmed
        return trimmed
    }

    public override func copy() -> any KVCache {
        let new = QuantizedKVCache(groupSize: groupSize, bits: bits, mode: mode)
        let s = self.state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        new.metaState = self.metaState
        return new
    }

    /// Convert to unquantized cache
    public func toUnquantized() -> KVCacheSimple {
        let simpleCache = KVCacheSimple()
        simpleCache.offset = self.offset

        if let keys = keys, let values = values {
            // Dequantize the current state using tree_map approach
            let currentKeys = treeMap({ $0[.ellipsis, ..<offset, 0...] }, keys)
            let currentValues = treeMap({ $0[.ellipsis, ..<offset, 0...] }, values)

            let dequantizedKeys = dequantized(
                currentKeys.0, scales: currentKeys.1, biases: currentKeys.2,
                groupSize: groupSize, bits: bits, mode: mode)
            let dequantizedValues = dequantized(
                currentValues.0, scales: currentValues.1, biases: currentValues.2,
                groupSize: groupSize, bits: bits, mode: mode)

            // Set the unquantized state
            simpleCache.state = [dequantizedKeys, dequantizedValues]
        }

        return simpleCache
    }
}

/// Chunked KV cache for processing large contexts in chunks
public class ChunkedKVCache: KVCacheSimple {
    public override class var serializedClassName: String? { "ChunkedKVCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        try validatePromptCache(
            className: "ChunkedKVCache", state: state, stateCounts: [0, 2],
            metadata: metaState, metadataCounts: [2])

        let chunkSize: Int? =
            if metaState[0] == "None" {
                nil
            } else {
                try promptCacheInteger(metaState[0], className: "ChunkedKVCache")
            }
        let startPosition = try promptCacheInteger(metaState[1], className: "ChunkedKVCache")
        let tokenCount = state.first?.dim(2) ?? 0
        guard startPosition >= 0, tokenCount <= Int.max - startPosition else {
            throw KVCacheError(message: "Corrupt prompt cache: invalid ChunkedKVCache position.")
        }

        let cache = ChunkedKVCache(chunkSize: chunkSize)
        if !state.isEmpty {
            cache.state = state
        }
        cache.metaState = metaState
        return cache
    }

    private var chunkSize: Int?
    private var startPosition: Int = 0

    public init(chunkSize: Int? = nil) {
        self.chunkSize = chunkSize
        super.init()
    }

    public func maybeTrimFront() {
        let count = maxTrimCount
        guard let keys, let values, let chunkSize, chunkSize >= 0, count > chunkSize
        else { return }

        let first = count - chunkSize
        self.keys = keys[.ellipsis, first ..< count, 0...]
        self.values = values[.ellipsis, first ..< count, 0...]
        startPosition += first
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset - startPosition

        if self.keys == nil || (prev + keys.dim(2)) > self.keys!.dim(2) {
            let B = keys.dim(0)
            let kvHeads = keys.dim(1)
            let kHeadDim = keys.dim(3)
            let vHeadDim = values.dim(3)

            let nSteps = (step + keys.dim(2) - 1) / step
            let kShape = [B, kvHeads, nSteps * step, kHeadDim]
            let vShape = [B, kvHeads, nSteps * step, vHeadDim]
            let newK = MLXArray.zeros(kShape, dtype: keys.dtype)
            let newV = MLXArray.zeros(vShape, dtype: values.dtype)

            if var currentKeys = self.keys, var currentValues = self.values {
                if prev % step != 0 {
                    currentKeys = currentKeys[.ellipsis, ..<prev, 0...]
                    currentValues = currentValues[.ellipsis, ..<prev, 0...]
                }
                self.keys = concatenated([currentKeys, newK], axis: 2)
                self.values = concatenated([currentValues, newV], axis: 2)
            } else {
                self.keys = newK
                self.values = newV
            }
        }

        offset += keys.dim(2)
        let end = offset - startPosition
        self.keys![.ellipsis, prev ..< end, 0...] = keys
        self.values![.ellipsis, prev ..< end, 0...] = values

        return (self.keys![.ellipsis, ..<end, 0...], self.values![.ellipsis, ..<end, 0...])
    }

    public override func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
        guard let keys, let values else { return nil }
        let count = Swift.min(offset - startPosition, keys.dim(2))
        return (
            keys[.ellipsis, ..<count, 0...],
            values[.ellipsis, ..<count, 0...]
        )
    }

    public override var state: [MLXArray] {
        get {
            guard let window = currentKeyValues() else { return [] }
            return [window.keys, window.values]
        }
        set {
            super.state = newValue
            offset += startPosition
        }
    }

    public override var maxTrimCount: Int { offset - startPosition }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        let trimmed = min(maxTrimCount, n)
        offset -= trimmed
        return trimmed
    }

    public override func copy() -> any KVCache {
        let new = ChunkedKVCache(chunkSize: chunkSize)
        new.step = self.step
        let s = self.state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        new.metaState = self.metaState
        return new
    }

    public override var metaState: [String] {
        get {
            let chunkSizeStr = chunkSize?.description ?? "None"
            return [chunkSizeStr, String(startPosition)]
        }
        set {
            guard newValue.count == 2 else {
                fatalError("ChunkedKVCache metaState must have exactly 2 values")
            }
            if newValue[0] == "None" {
                self.chunkSize = nil
            } else {
                self.chunkSize = Int(newValue[0])
            }
            let tokenCount = maxTrimCount
            self.startPosition = Int(newValue[1]) ?? 0
            offset = startPosition + tokenCount
        }
    }
}

/// Base cache for array-based state storage
public class ArraysCache: BaseKVCache {
    public override class var serializedClassName: String? { "ArraysCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        let cache = ArraysCache(size: 0)
        cache.restoreFromMetaState(state: state, savedMetaState: metaState)
        return cache
    }

    fileprivate var cache: [MLXArray?]
    internal var leftPadding: MLXArray?
    internal var lengths: MLXArray?

    public init(size: Int, leftPadding: [Int]? = nil) {
        self.cache = Array(repeating: nil, count: size)
        self.leftPadding = leftPadding.map { MLXArray($0) }
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        (cache + [leftPadding, lengths]).compactMap { $0 }
    }

    public subscript(index: Int) -> MLXArray? {
        get { cache[index] }
        set { cache[index] = newValue }
    }

    public override var state: [MLXArray] {
        get {
            return cache.compactMap { $0 }
        }
        set {
            cache = newValue.map { $0 as MLXArray? }
        }
    }

    public override func copy() -> any KVCache {
        let new = ArraysCache(size: cache.count)
        copyContents(to: new)
        return new
    }

    internal func copyContents(to new: ArraysCache) {
        new.cache = cache.map { $0?[.ellipsis] }
        new.offset = self.offset
        new.leftPadding = self.leftPadding
        new.lengths = self.lengths
    }

    package func copyForCheckpoint() -> any KVCache {
        let new = copy() as! ArraysCache
        new.cache = cache.map { $0.map(materializedCacheState) }
        new.leftPadding = leftPadding.map(materializedCacheState)
        new.lengths = lengths.map(materializedCacheState)
        return new
    }

    internal var batchSize: Int {
        cache.lazy.compactMap { $0?.dim(0) }.first ?? leftPadding?.size ?? lengths?.size ?? 1
    }

    /// In-place filter to keep just the given indices in the cache
    public func filter(batchIndices: MLXArray) {
        cache = cache.map { c in
            c?[batchIndices]
        }
        leftPadding = leftPadding?[batchIndices]
        lengths = lengths?[batchIndices]
    }

    /// In-place extend this cache with the other cache
    public func extend(other: ArraysCache) {
        let aBatch = batchSize
        let bBatch = other.batchSize

        func concatenate(_ a: MLXArray?, _ b: MLXArray?) -> MLXArray? {
            guard let example = a ?? b else {
                return nil
            }

            let suffixShape = Array(example.shape.dropFirst())
            let dtype = example.dtype
            let lhs = a ?? MLXArray.zeros([aBatch] + suffixShape, dtype: dtype)
            let rhs = b ?? MLXArray.zeros([bBatch] + suffixShape, dtype: dtype)
            return MLX.concatenated([lhs, rhs])
        }

        cache = zip(cache, other.cache).map { c, o in
            concatenate(c, o)
        }
        leftPadding = concatenate(leftPadding, other.leftPadding)
        lengths = concatenate(lengths, other.lengths)
    }

    public override func prepare(lengths: [Int]?) {
        self.lengths = lengths.map { MLXArray($0) }
    }

    public override func prepare(lengths: MLXArray?) {
        self.lengths = lengths
    }

    public override func finalize() {
        lengths = nil
        leftPadding = nil
    }

    public func advance(_ N: Int) {
        if let currentLengths = lengths {
            lengths = currentLengths - N
        }
        if let currentLeftPadding = leftPadding {
            leftPadding = currentLeftPadding - N
        }
    }

    public var currentLengths: MLXArray? {
        lengths
    }

    internal var leftPaddingValues: [Int]? {
        guard let leftPadding else { return nil }
        return leftPadding.asArray(Int.self)
    }

    internal var lengthsValues: [Int]? {
        guard let lengths else { return nil }
        return lengths.asArray(Int.self)
    }

    internal var presentSlotIndices: [Int] {
        cache.enumerated().compactMap { (i, v) in v != nil ? i : nil }
    }

    internal var slotCount: Int { cache.count }

    /// Create attention mask based on left padding or prepared sequence lengths
    public func makeMask(N: Int) -> MLXArray? {
        let positions = MLXArray(0 ..< N)
        if let leftPadding {
            return positions .>= leftPadding[0..., .newAxis]
        } else if let lengths {
            return positions .< lengths[0..., .newAxis]
        } else {
            return nil
        }
    }

    // MARK: - Serialization

    /// metaState format: [slotCount, presentSlots, leftPadding?, lengths?]
    /// Legacy format (BaseKVCache default): [""]
    public override var metaState: [String] {
        get {
            let leftPaddingState = Self.serializeMetadata(leftPadding)
            let lengthsState = Self.serializeMetadata(lengths)
            var result = [
                "\(cache.count)",
                presentSlotIndices.map(String.init).joined(separator: ","),
            ]
            if let leftPaddingState {
                result.append(leftPaddingState)
            } else if lengthsState != nil {
                result.append("")
            }
            if let lengthsState {
                result.append(lengthsState)
            }
            return result
        }
        set {
            assertionFailure(
                "ArraysCache.metaState should not be set directly. Use restoreFromMetaState() instead"
            )
        }
    }

    /// Restore from saved metaState + state arrays. Handles both new (slot-aware) and legacy formats.
    internal func restoreFromMetaState(state: [MLXArray], savedMetaState: [String]) {
        // Detect new format: first element parses as int (slotCount), second element is present slots
        if savedMetaState.count >= 2, let slotCount = Int(savedMetaState[0]) {
            let presentSlots =
                savedMetaState[1].isEmpty
                ? [] : savedMetaState[1].split(separator: ",").compactMap { Int($0) }

            self.cache = Array(repeating: nil, count: slotCount)
            for (arrayIdx, slotIdx) in presentSlots.enumerated()
            where slotIdx < slotCount && arrayIdx < state.count {
                self.cache[slotIdx] = state[arrayIdx]
            }
            self.leftPadding = Self.metadataArray(savedMetaState, at: 2)
            self.lengths = Self.metadataArray(savedMetaState, at: 3)
        } else {
            // Legacy: best-effort, state is compacted
            self.cache = state.map { $0 as MLXArray? }
        }
    }

    private static func serializeMetadata(_ array: MLXArray?) -> String? {
        array?.asArray(Int.self).map(String.init).joined(separator: ",")
    }

    private static func metadataArray(_ state: [String], at index: Int) -> MLXArray? {
        guard state.indices.contains(index), !state[index].isEmpty else { return nil }
        return MLXArray(state[index].split(separator: ",").compactMap { Int($0) })
    }
}

/// Simple cache for Mamba-style state space models
public class MambaCache: ArraysCache {
    public override class var serializedClassName: String? { "MambaCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        let cache = MambaCache()
        cache.restoreFromMetaState(state: state, savedMetaState: metaState)
        return cache
    }

    private struct SpeculativeCheckpoint {
        var state: [MLXArray?]
        var offset: Int
        var leftPadding: MLXArray?
        var lengths: MLXArray?
    }

    private var speculativeCheckpoint: SpeculativeCheckpoint?

    public init(leftPadding: [Int]? = nil) {
        super.init(size: 2, leftPadding: leftPadding)
    }

    /// A recurrent cache of `size` slots, every one rewound with the checkpoint.
    package init(size: Int) {
        super.init(size: size)
    }

    /// Save the recurrent state at the last unconditionally committed token
    /// inside a speculative verification pass.
    package func saveSpeculativeCheckpoint(
        convState: MLXArray,
        recurrentState: MLXArray,
        advancedBy tokenCount: Int
    ) {
        saveSpeculativeCheckpoint(states: [convState, recurrentState], advancedBy: tokenCount)
    }

    /// Save every slot at the last unconditionally committed token inside a
    /// speculative verification pass.
    package func saveSpeculativeCheckpoint(states: [MLXArray], advancedBy tokenCount: Int) {
        speculativeCheckpoint = SpeculativeCheckpoint(
            state: states,
            offset: offset,
            leftPadding: leftPadding.map { $0 - tokenCount },
            lengths: lengths.map { $0 - tokenCount })
    }

    package var hasSpeculativeCheckpoint: Bool {
        speculativeCheckpoint != nil
    }

    @discardableResult
    package func restoreSpeculativeCheckpoint() -> Bool {
        guard let checkpoint = speculativeCheckpoint else { return false }
        cache = checkpoint.state
        offset = checkpoint.offset
        leftPadding = checkpoint.leftPadding
        lengths = checkpoint.lengths
        speculativeCheckpoint = nil
        return true
    }

    package func discardSpeculativeCheckpoint() {
        speculativeCheckpoint = nil
    }

    public override func copy() -> any KVCache {
        let new = MambaCache()
        copyContents(to: new)
        return new
    }
}

/// Compact convolution cache with a bounded token history for safe rewinds.
///
/// Hybrid models normally need only the final `stateLength` projected inputs,
/// but retaining a small rolling history makes speculative rejection and short
/// chat-template rewinds possible without keeping the full prompt activation
/// history. Trims larger than the retained window fail atomically and callers
/// can rebuild from the common prefix.
public final class RewindableConvolutionCache: MambaCache {
    public override class var serializedClassName: String? { "RewindableConvolutionCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        guard metaState.count == 5,
            let offset = Int(metaState[0]),
            let stateLength = Int(metaState[1]),
            let rollbackCapacity = Int(metaState[2]),
            let slotCount = Int(metaState[3]),
            slotCount == 2,
            offset >= 0,
            stateLength > 0,
            rollbackCapacity > 0,
            state.allSatisfy({ $0.ndim == 3 })
        else {
            throw KVCacheError(
                message:
                    "Corrupt prompt cache: invalid RewindableConvolutionCache state or metadata.")
        }
        let presentSlots =
            metaState[4].isEmpty
            ? [] : metaState[4].split(separator: ",").compactMap { Int($0) }
        guard presentSlots.count == state.count,
            presentSlots.allSatisfy({ (0 ..< slotCount).contains($0) })
        else {
            throw KVCacheError(
                message: "Corrupt prompt cache: invalid RewindableConvolutionCache slots.")
        }
        let cache = RewindableConvolutionCache(
            stateLength: stateLength, rollbackCapacity: rollbackCapacity)
        for (arrayIndex, slotIndex) in presentSlots.enumerated() {
            cache[slotIndex] = state[arrayIndex]
        }
        cache.offset = offset
        return cache

    }

    public let stateLength: Int
    public let rollbackCapacity: Int

    public init(stateLength: Int, rollbackCapacity: Int = 64) {
        precondition(stateLength > 0)
        precondition(rollbackCapacity > 0)
        self.stateLength = stateLength
        self.rollbackCapacity = rollbackCapacity
        super.init()
    }

    /// Commits one convolution call and retains only the bounded rewind window.
    public func record(
        input: MLXArray,
        initialState: MLXArray,
        currentState: MLXArray
    ) {
        let timeline: MLXArray
        if let history = self[1] {
            timeline = concatenated([history, input], axis: 1)
        } else {
            timeline = concatenated([initialState, input], axis: 1)
        }

        let retainedLength = min(timeline.dim(1), stateLength + rollbackCapacity)
        self[0] = currentState
        self[1] = contiguous(timeline[0..., (timeline.dim(1) - retainedLength)..., 0...])
        offset += input.dim(1)
        advance(input.dim(1))
    }

    public override var isTrimmable: Bool { true }

    public override func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= rollbackCapacity
    }

    public override var maxTrimCount: Int {
        guard let history = self[1] else { return 0 }
        return max(0, min(offset, history.dim(1) - stateLength))
    }

    fileprivate func canRewind(_ positions: Int) -> Bool {
        guard positions >= 0 else { return false }
        if positions == 0 { return true }
        guard let history = self[1] else { return false }
        return positions <= min(offset, history.dim(1) - stateLength)
    }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        guard n > 0, canRewind(n), let history = self[1] else { return 0 }

        let retained = history[0..., ..<(history.dim(1) - n), 0...]
        self[0] = contiguous(retained[0..., (retained.dim(1) - stateLength)..., 0...])
        self[1] = contiguous(retained)
        offset -= n
        return n
    }

    public override func copy() -> any KVCache {
        let copy = RewindableConvolutionCache(
            stateLength: stateLength, rollbackCapacity: rollbackCapacity)
        copyContents(to: copy)
        return copy
    }

    /// Stable prompt-cache metadata. Transient batch lengths are finalized
    /// before serialization and intentionally excluded.
    public override var metaState: [String] {
        get {
            [
                "\(offset)", "\(stateLength)", "\(rollbackCapacity)",
                "\(slotCount)", presentSlotIndices.map(String.init).joined(separator: ","),
            ]
        }
        set {
            assertionFailure(
                """
                RewindableConvolutionCache.metaState cannot be set directly; \
                restore through prompt-cache loading.
                """)
        }
    }
}

/// A cache that holds arrays besides its ``KVCache/innerState()``, such as copies kept to rewind
/// a write. ``KVCacheStatus`` counts these arrays too.
package protocol KVCacheRetainedArrays: KVCache {
    /// Every array the cache keeps alive, its inner state included.
    var retainedArrays: [MLXArray] { get }
}

/// The states of several short convolutions, rewindable inside their last write.
///
/// Each slot holds the last `stateLength` inputs of one convolution. A write of at most
/// ``maximumRewind`` positions passes the windows it convolved, so a rejected speculative suffix
/// rewinds exactly. Decode and prefill writes pass only the next states and keep nothing else.
///
/// The windows are transient: a copy keeps them, a saved prompt cache restores without them, so
/// the first write after a load is the first that can rewind.
public final class ConvolutionStatesCache: ArraysCache, KVCacheRetainedArrays {
    public override class var serializedClassName: String? { "ConvolutionStatesCache" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        guard metaState.count == 5,
            let offset = Int(metaState[0]),
            let stateLength = Int(metaState[1]),
            let maximumRewind = Int(metaState[2]),
            let slotCount = Int(metaState[3]),
            offset >= 0, stateLength > 0, maximumRewind > 0, slotCount > 0,
            state.allSatisfy({ $0.ndim == 3 && $0.dim(1) == stateLength })
        else {
            throw KVCacheError(
                message: "Corrupt prompt cache: invalid ConvolutionStatesCache state or metadata.")
        }
        let presentSlots =
            metaState[4].isEmpty ? [] : metaState[4].split(separator: ",").compactMap { Int($0) }
        guard presentSlots.count == state.count,
            presentSlots.allSatisfy({ (0 ..< slotCount).contains($0) })
        else {
            throw KVCacheError(
                message: "Corrupt prompt cache: invalid ConvolutionStatesCache slots.")
        }
        let cache = ConvolutionStatesCache(
            slots: slotCount, stateLength: stateLength, maximumRewind: maximumRewind)
        for (arrayIndex, slotIndex) in presentSlots.enumerated() {
            cache[slotIndex] = state[arrayIndex]
        }
        cache.offset = offset
        return cache
    }

    public let stateLength: Int
    public let maximumRewind: Int

    /// Per slot, the previous state followed by the inputs of the last write.
    private var windows: [MLXArray]?
    /// Positions of the last write that are still kept.
    private var rewindable = 0

    /// - Parameters:
    ///   - slots: the number of convolutions, one state per slot.
    ///   - stateLength: the inputs each slot keeps, the convolution's state width.
    ///   - maximumRewind: the widest write that keeps its windows. Make it the widest
    ///     speculative round the model takes part in: a wider round cannot open on this cache.
    public init(slots: Int, stateLength: Int, maximumRewind: Int) {
        precondition(stateLength > 0 && maximumRewind > 0)
        self.stateLength = stateLength
        self.maximumRewind = maximumRewind
        super.init(size: slots)
    }

    /// Whether a write of `count` positions keeps its windows. Ragged batches never do.
    public func keepsWindows(count: Int) -> Bool {
        count <= maximumRewind && leftPadding == nil && lengths == nil
    }

    /// Commits a write of `count` positions.
    ///
    /// - Parameters:
    ///   - states: the next state of each slot, `[B, stateLength, C]`.
    ///   - windows: when ``keepsWindows(count:)``, each slot's previous state followed by the
    ///     write's inputs, `[B, stateLength + count, C]`.
    ///   - count: the positions the write adds.
    public func commit(states: [MLXArray], windows: [MLXArray]?, count: Int) {
        precondition(states.count == slotCount, "one state per convolution")
        if let windows, keepsWindows(count: count) {
            precondition(
                windows.count == slotCount
                    && windows.allSatisfy { $0.dim(1) == stateLength + count },
                "each window holds the previous state and the write")
            self.windows = windows
            rewindable = count
        } else {
            self.windows = nil
            rewindable = 0
        }
        for (slot, state) in states.enumerated() { self[slot] = state }
        offset += count
        advance(count)
    }

    public override var isTrimmable: Bool { true }

    public override func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && keepsWindows(count: positions)
    }

    public override var maxTrimCount: Int { rewindable }

    /// The states and the windows kept to rewind the last write. A state sliced from its window
    /// shares the window's buffer, as Inkling 2's are after a write of at most `stateLength`
    /// positions, and is then counted twice.
    package var retainedArrays: [MLXArray] { innerState() + (windows ?? []) }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        guard n > 0, n <= rewindable, let windows else { return 0 }
        rewindable -= n
        for (slot, window) in windows.enumerated() {
            self[slot] = contiguous(window[0..., rewindable ..< (rewindable + stateLength), 0...])
        }
        offset -= n
        return n
    }

    public override func copy() -> any KVCache {
        let copy = ConvolutionStatesCache(
            slots: slotCount, stateLength: stateLength, maximumRewind: maximumRewind)
        copyContents(to: copy)
        copy.windows = windows
        copy.rewindable = rewindable
        return copy
    }

    /// Stable prompt-cache metadata. Transient batch lengths are finalized
    /// before serialization and intentionally excluded.
    public override var metaState: [String] {
        get {
            [
                "\(offset)", "\(stateLength)", "\(maximumRewind)",
                "\(slotCount)", presentSlotIndices.map(String.init).joined(separator: ","),
            ]
        }
        set {
            assertionFailure(
                """
                ConvolutionStatesCache.metaState cannot be set directly; \
                restore through prompt-cache loading.
                """)
        }
    }
}

/// Composite cache that manages multiple sub-caches
public class CacheList: BaseKVCache {
    public override class var serializedClassName: String? { "CacheList" }

    public override class func restore(
        state: [MLXArray], metaState: [String]
    ) throws -> any KVCache {
        return try CacheList.fromState(state: state, metaState: metaState)
    }

    private var caches: [KVCache]

    public init(_ caches: KVCache...) {
        self.caches = caches
        super.init()
    }

    /// Internal initializer for reconstruction from deserialized children.
    internal init(caches: [KVCache]) {
        self.caches = caches
        super.init()
    }

    public override func innerState() -> [MLXArray] {
        caches.flatMap { $0.innerState() }
    }

    public override var evictedTokenCount: Int {
        caches.map(\.evictedTokenCount).max() ?? 0
    }

    public subscript(index: Int) -> KVCache {
        return caches[index]
    }

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError("CacheList should not use update(keys:values:) - use subscript access instead")
    }

    public override var state: [MLXArray] {
        get { caches.flatMap { $0.state } }
        set {
            let stateLengths = caches.map { $0.state.count }
            var start = 0
            for i in 0 ..< caches.count {
                let length = stateLengths[i]
                caches[i].state = Array(newValue[start ..< (start + length)])
                start += length
            }
        }
    }

    public override func copy() -> any KVCache {
        let copiedCaches = caches.map { $0.copy() }
        let new = CacheList(caches: copiedCaches)
        return new
    }

    /// Recursively apply a transformation to every non-composite child cache.
    ///
    /// `CacheList` children are descended into; any other cache is passed to
    /// `transform` and replaced by the returned value. This is the primitive
    /// used by dynamic cache quantization and other cache-wide rewrites for
    /// models with hybrid attention/recurrent caches (e.g. Falcon-H1).
    public func mapChildren(_ transform: (KVCache) -> KVCache) {
        caches = caches.map { child in
            if let list = child as? CacheList {
                list.mapChildren(transform)
                return list
            }
            return transform(child)
        }
    }

    /// Rewrite every non-composite child while preserving its stable tree path.
    func rewriteLeaves(
        path: [Int],
        includingAuxiliary: Bool = false,
        using transform: (KVCacheLeaf) -> KVCache
    ) {
        caches = caches.enumerated().map { index, child in
            let childPath = path + [index]
            if let list = child as? CacheList {
                list.rewriteLeaves(
                    path: childPath, includingAuxiliary: includingAuxiliary, using: transform)
                return list
            }
            if !includingAuxiliary && child is any AuxiliaryKVCache {
                return child
            }
            let leaf = KVCacheLeaf(path: childPath, cache: child)
            return transform(leaf)
        }
    }

    public override func prepare(lengths: [Int]?) {
        caches.forEach { $0.prepare(lengths: lengths) }
    }

    public override func prepare(lengths: MLXArray?) {
        caches.forEach { $0.prepare(lengths: lengths) }
    }

    public override func finalize() {
        caches.forEach { $0.finalize() }
    }

    public override var isTrimmable: Bool {
        isTrimmable(after: 0)
    }

    public override func isTrimmable(after positions: Int) -> Bool {
        caches.allSatisfy { $0.isTrimmable(after: positions) }
    }

    public override var maxTrimCount: Int {
        caches.map(\.maxTrimCount).min() ?? 0
    }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        guard caches.allSatisfy({ canRewindConvolutionCache($0, positions: n) }) else { return 0 }
        var result = 0
        for cache in caches {
            result = cache.trim(n)
        }
        return result
    }

    /// Internal accessor for child caches (used by serialization and policy reporting).
    internal var children: [KVCache] { caches }

    // MARK: - Serialization

    /// metaState format: [childCount, (className, stateCount, metaStateCount, ...metaState)*]
    ///
    /// Like Python's CacheList.meta_state which returns [child_class_names, child_meta_states],
    /// but flattened for Swift's [String] format.
    public override var metaState: [String] {
        get {
            var result = ["\(caches.count)"]
            for cache in caches {
                let className =
                    type(of: cache).serializedClassName ?? String(describing: type(of: cache))
                let meta = cache.metaState
                result.append(className)
                result.append("\(cache.state.count)")
                result.append("\(meta.count)")
                result.append(contentsOf: meta)
            }
            return result
        }
        set {
            assertionFailure(
                "CacheList.metaState should not be set directly. Use CacheList.fromState() instead")
        }
    }

    /// Reconstruct a CacheList from flattened state + metaState, like Python's from_state()
    internal static func fromState(state: [MLXArray], metaState: [String]) throws -> CacheList {
        guard let childCount = metaState.first.flatMap({ Int($0) }) else {
            throw KVCacheError(message: "CacheList metaState missing child count")
        }

        var children: [KVCache] = []
        var metaIdx = 1  // skip childCount
        var stateIdx = 0

        for _ in 0 ..< childCount {
            guard metaIdx + 2 < metaState.count else {
                throw KVCacheError(message: "CacheList metaState truncated")
            }
            let className = metaState[metaIdx]
            guard let stateCount = Int(metaState[metaIdx + 1]) else {
                throw KVCacheError(message: "CacheList: invalid stateCount for child")
            }
            guard let metaCount = Int(metaState[metaIdx + 2]) else {
                throw KVCacheError(message: "CacheList: invalid metaStateCount for child")
            }
            metaIdx += 3

            let childMeta = Array(metaState[metaIdx ..< min(metaIdx + metaCount, metaState.count)])
            metaIdx += metaCount

            let childState = Array(state[stateIdx ..< min(stateIdx + stateCount, state.count)])
            stateIdx += stateCount

            let child = try restoreCacheFromMetaState(
                className: className, state: childState, metaState: childMeta)
            children.append(child)
        }

        return CacheList(caches: children)
    }
}

// MARK: - Error Types

struct KVCacheError: Error, LocalizedError {
    let message: String

    var errorDescription: String? { message }
}

// MARK: - Utility Functions

/// A prompt cache and the model state that belongs with it.
///
/// Keeping the two together is the point: a KV cache restored without its model state positions
/// later tokens as if the cached prefix contained no images, which changes the output silently.
/// Pass a snapshot to a `ChatSession` initializer that accepts a `promptCache` rather than
/// unpacking it into the `cache:` initializer.
///
/// A snapshot does not carry the chat transcript. A `ChatSession` restored from one appends each
/// new message rather than re-rendering the conversation, so a later image-bearing turn builds a
/// different prompt than it would in a session that still holds its history. Positions stay
/// correct either way. On vision encoders that attend across image boundaries the new image's
/// features differ too, since it is encoded alone rather than beside the cached one; Qwen2-VL,
/// Qwen2.5-VL, Qwen3-VL, and GLM-OCR isolate each image and are unaffected.
///
/// A snapshot can also carry the tokens its cache represents. Attached with
/// ``ChatSession/attachCache(_:)`` to a session that holds the transcript, they let the
/// session re-render the conversation and reuse the cache up to the first token that differs.
///
/// The cache instances are mutable reference types. Transfer a snapshot to one session or copy the
/// caches before constructing multiple sessions from it.
public struct PromptCacheSnapshot {
    public let cache: [KVCache]
    public let metadata: [String: String]
    public let state: LMOutput.State?

    /// The tokens the cache represents, in order, or `nil` when they are unknown.
    ///
    /// A prompt reuses the cache only as far as it reproduces these tokens, so without them a
    /// cache can continue only as a fragment.
    public let tokens: [Int]?

    /// Pair a cache with the model state that belongs with it.
    ///
    /// Use this when the cache was built in process — ``loadPromptCacheSnapshot(url:)`` returns a
    /// snapshot for caches read from disk.
    ///
    /// - Parameters:
    ///   - cache: the KV cache
    ///   - metadata: optional caller metadata to carry alongside it
    ///   - state: the model state captured with the cache, if the model produced any
    ///   - tokens: the tokens the cache represents, if known
    public init(
        cache: [KVCache],
        metadata: [String: String] = [:],
        state: LMOutput.State? = nil,
        tokens: [Int]? = nil
    ) {
        self.cache = cache
        self.metadata = metadata
        self.state = state
        self.tokens = tokens
    }
}

/// Save a pre-computed prompt cache to a file.
///
/// - Parameters:
///   - url: The URL to the `.safetensors` file
///   - cache: The model cache state
///   - metadata: Optional metadata to save along with cache state
///   - state: Optional model state associated with the cache
///   - tokens: Optional tokens the cache represents, restored as ``PromptCacheSnapshot/tokens``
public func savePromptCache(
    url: URL,
    cache: [KVCache],
    metadata: [String: String] = [:],
    state: LMOutput.State? = nil,
    tokens: [Int]? = nil
) throws {
    guard metadata[promptCacheTokensKey] == nil else {
        throw KVCacheError(message: "User metadata uses the reserved prompt cache tokens key")
    }
    let stateArrays = try promptCacheStateArrays(state, userMetadata: metadata)
    guard stateArrays.isEmpty || !cache.isEmpty else {
        throw KVCacheError(message: "Model state requires at least one prompt cache")
    }

    let cacheClasses = try cache.map {
        promptCacheClassName(
            try KVCacheTypeRegistry.shared.serializedClassName(for: $0),
            hasState: !stateArrays.isEmpty)
    }
    let cacheData = cache.map { $0.state }
    let cacheInfo = cache.map { $0.metaState }

    // Flatten cache data using tree_flatten compatible structure: "i.j" format
    var flattenedData: [String: MLXArray] = [:]
    for (i, arrays) in cacheData.enumerated() {
        for (j, array) in arrays.enumerated() {
            flattenedData["\(i).\(j)"] = array
        }
    }

    // Create cache_metadata structure compatible with Python: [cache_info, metadata, cache_classes]
    var flattenedMetadata: [String: String] = [:]

    // Flatten cache_info as "0.i.j" (first element of cache_metadata)
    for (i, info) in cacheInfo.enumerated() {
        for (j, metaValue) in info.enumerated() {
            flattenedMetadata["0.\(i).\(j)"] = metaValue
        }
    }

    // Flatten user metadata as "1.key" (second element of cache_metadata)
    for (key, value) in metadata {
        flattenedMetadata["1.\(key)"] = value
    }
    if let tokens {
        flattenedMetadata["1.\(promptCacheTokensKey)"] = try promptCacheTokensValue(tokens)
    }

    // Flatten cache_classes as "2.i" (third element of cache_metadata)
    for (i, className) in cacheClasses.enumerated() {
        flattenedMetadata["2.\(i)"] = className
    }

    addPromptCacheState(
        stateArrays, flattenedData: &flattenedData, flattenedMetadata: &flattenedMetadata)

    try save(arrays: flattenedData, metadata: flattenedMetadata, url: url)
}

/// Save a prompt cache snapshot to a file, the inverse of ``loadPromptCacheSnapshot(url:)``.
///
/// - Parameters:
///   - url: The URL to the `.safetensors` file
///   - snapshot: The cache, metadata, model state and tokens to save
public func savePromptCache(url: URL, snapshot: PromptCacheSnapshot) throws {
    try savePromptCache(
        url: url, cache: snapshot.cache, metadata: snapshot.metadata, state: snapshot.state,
        tokens: snapshot.tokens)
}

/// Load a prompt cache from a file, without model state.
///
/// Prefer ``loadPromptCacheSnapshot(url:)``, which also restores the model state a cache needs to
/// be continued correctly. This tuple form has no slot for that state, so it rejects files that
/// carry any rather than dropping it. Models that position from a carried anchor refuse a warm
/// cache that arrives without one, so a cache saved through this API cannot warm them.
///
/// - Parameters:
///   - url: The URL to the `.safetensors` file
/// - Returns: The prompt cache and the metadata
/// - Throws: If the file contains model state that this tuple return value cannot represent
public func loadPromptCache(
    url: URL
) throws -> ([KVCache], [String: String]) {
    let promptCache = try loadPromptCacheSnapshot(url: url)
    guard promptCache.state == nil else {
        throw KVCacheError(
            message:
                "Prompt cache contains model state; use loadPromptCacheSnapshot(url:) to restore it"
        )
    }
    return (promptCache.cache, promptCache.metadata)
}

/// Load a prompt cache and its associated model state from a file.
///
/// The arrays are read before this returns, so the file can be overwritten or removed afterwards.
public func loadPromptCacheSnapshot(url: URL) throws -> PromptCacheSnapshot {
    var (arrays, metadata) = try loadArraysAndMetadata(url: url)
    // A loaded array reads the file only when it is evaluated.
    eval(arrays.values)

    // Unflatten metadata using tree_unflatten compatible logic
    let unflattenedMetadata = unflattenMetadata(metadata)

    // Extract cache_info, user_metadata, and cache_classes from unflattened structure
    // Structure: [cache_info, user_metadata, cache_classes]
    guard unflattenedMetadata.count >= 3 else {
        throw KVCacheError(message: "Invalid cache metadata format")
    }

    let cacheInfo = unflattenedMetadata[0] as? [[String]] ?? []
    let storedUserMetadata = unflattenedMetadata[1] as? [String: String] ?? [:]
    let (state, userMetadata) = try loadPromptCacheState(
        arrays: &arrays, metadata: storedUserMetadata)
    let (tokens, callerMetadata) = try loadPromptCacheTokens(metadata: userMetadata)
    let storedCacheClasses = unflattenedMetadata[2] as? [String] ?? []
    let cacheClasses = try loadPromptCacheClasses(storedCacheClasses, hasState: state != nil)

    guard cacheInfo.count == cacheClasses.count else {
        throw KVCacheError(message: "Mismatch in cache counts")
    }

    // Metadata carries the cache count even when one or more valid caches have no arrays.
    // State tensors were removed from `arrays` above, so only cache arrays remain here.
    let cacheData = try unflattenArrays(arrays, cacheCount: cacheClasses.count)

    // Reconstruct cache instances
    var caches: [KVCache] = []
    for i in 0 ..< cacheData.count {
        let className = cacheClasses[i]
        let info = i < cacheInfo.count ? cacheInfo[i] : []

        let cache = try restoreCacheFromMetaState(
            className: className, state: cacheData[i], metaState: info)
        caches.append(cache)
    }

    return PromptCacheSnapshot(
        cache: caches, metadata: callerMetadata, state: state, tokens: tokens)
}

private func promptCacheStateArrays(
    _ state: LMOutput.State?, userMetadata: [String: String]
) throws -> [(key: String, value: MLXArray)] {
    guard !userMetadata.keys.contains(where: { $0.hasPrefix(promptCacheStateMetadataPrefix) })
    else {
        throw KVCacheError(message: "User metadata uses the reserved prompt cache state namespace")
    }
    guard let state else { return [] }
    return try state.serializedArrays().sorted { $0.key < $1.key }
}

private func addPromptCacheState(
    _ stateArrays: [(key: String, value: MLXArray)],
    flattenedData: inout [String: MLXArray], flattenedMetadata: inout [String: String]
) {
    guard !stateArrays.isEmpty else { return }

    flattenedMetadata["1.\(promptCacheStateVersionKey)"] = promptCacheStateFormatVersion
    flattenedMetadata["1.\(promptCacheStateCountKey)"] = String(stateArrays.count)
    for (index, entry) in stateArrays.enumerated() {
        flattenedData[promptCacheStateTensorKey(index)] = entry.value
        flattenedMetadata["1.\(promptCacheStateEntryKey(index))"] = entry.key
    }
}

private func loadPromptCacheState(
    arrays: inout [String: MLXArray], metadata: [String: String]
) throws -> (LMOutput.State?, [String: String]) {
    let stateMetadata = metadata.filter { $0.key.hasPrefix(promptCacheStateMetadataPrefix) }
    let stateTensorKeys = arrays.keys.filter { $0.hasPrefix(promptCacheStateTensorPrefix) }
    guard !stateMetadata.isEmpty || !stateTensorKeys.isEmpty else { return (nil, metadata) }

    guard metadata[promptCacheStateVersionKey] == promptCacheStateFormatVersion else {
        throw KVCacheError(message: "Unsupported prompt cache state format")
    }
    guard let countValue = metadata[promptCacheStateCountKey],
        let count = Int(countValue), count > 0
    else {
        throw KVCacheError(message: "Invalid prompt cache state count")
    }

    var serializedArrays: [String: MLXArray] = [:]
    for index in 0 ..< count {
        let tensorKey = promptCacheStateTensorKey(index)
        guard let key = metadata[promptCacheStateEntryKey(index)],
            let array = arrays.removeValue(forKey: tensorKey)
        else {
            throw KVCacheError(message: "Invalid prompt cache state entry at index \(index)")
        }
        guard serializedArrays.updateValue(array, forKey: key) == nil else {
            throw KVCacheError(message: "Duplicate prompt cache state key: \(key)")
        }
    }

    // The loop proved every expected entry is present; counting rejects the leftovers — a
    // reserved-namespace key this reader does not know about means the file was written by
    // something else, so refuse it rather than silently dropping part of the state.
    guard stateMetadata.count == count + 2 else {
        throw KVCacheError(message: "Unexpected prompt cache state metadata")
    }
    guard stateTensorKeys.count == count else {
        throw KVCacheError(message: "Unexpected prompt cache state tensors")
    }

    let userMetadata = metadata.filter { !$0.key.hasPrefix(promptCacheStateMetadataPrefix) }
    return (LMOutput.State(serializedArrays: serializedArrays), userMetadata)
}

/// Prefixes the stored cache class name when the file carries model state.
///
/// The marker is redundant for this reader — the state metadata already says whether state is
/// present — and exists for older ones. A reader predating model state would ignore the
/// `__mlx_lm_state_` metadata entirely and restore the cache without its continuation anchor,
/// which positions new tokens as if the cached prefix held no images. Poisoning the class name
/// makes that reader fail with "Unknown cache class" instead of continuing at the wrong offsets.
private func promptCacheClassName(_ className: String, hasState: Bool) -> String {
    hasState ? "\(promptCacheStateClassPrefix)\(className)" : className
}

private func loadPromptCacheClasses(_ classNames: [String], hasState: Bool) throws -> [String] {
    if hasState {
        guard !classNames.isEmpty,
            classNames.allSatisfy({ $0.hasPrefix(promptCacheStateClassPrefix) })
        else {
            throw KVCacheError(
                message: "Prompt cache model state is missing its compatibility marker")
        }
        return classNames.map { String($0.dropFirst(promptCacheStateClassPrefix.count)) }
    }

    guard !classNames.contains(where: { $0.hasPrefix(promptCacheStateClassPrefix) }) else {
        throw KVCacheError(message: "Prompt cache compatibility marker has no model state")
    }
    return classNames
}

private func promptCacheStateEntryKey(_ index: Int) -> String {
    "\(promptCacheStateMetadataPrefix)\(index)_key"
}

private func promptCacheStateTensorKey(_ index: Int) -> String {
    "\(promptCacheStateTensorPrefix)\(index)"
}

private let promptCacheStateFormatVersion = "1"
private let promptCacheStateMetadataPrefix = "__mlx_lm_state_"
private let promptCacheStateVersionKey = "__mlx_lm_state_version"
private let promptCacheStateCountKey = "__mlx_lm_state_count"
private let promptCacheStateTensorPrefix = "__mlx_lm_state_tensor_"
// Derived so the format version lives in exactly one place.
private let promptCacheStateClassPrefix =
    "__mlx_lm_state_v\(promptCacheStateFormatVersion)__:"

/// Encodes prompt cache tokens as base64 of little-endian `Int32`s, which decode far faster
/// than JSON.
///
/// Metadata rather than a tensor keeps the file readable by Python `mlx_lm`, which builds its
/// cache list from every tensor in the file but passes unknown metadata through to the caller.
private func promptCacheTokensValue(_ tokens: [Int]) throws -> String {
    let values = try tokens.map { token in
        guard let value = Int32(exactly: token) else {
            throw KVCacheError(message: "Prompt cache token \(token) does not fit in 32 bits")
        }
        return value.littleEndian
    }
    return values.withUnsafeBytes { Data($0) }.base64EncodedString()
}

private func loadPromptCacheTokens(
    metadata: [String: String]
) throws -> ([Int]?, [String: String]) {
    var metadata = metadata
    guard let value = metadata.removeValue(forKey: promptCacheTokensKey) else {
        return (nil, metadata)
    }
    let width = MemoryLayout<Int32>.size
    guard let data = Data(base64Encoded: value), data.count.isMultiple(of: width) else {
        throw KVCacheError(message: "Invalid prompt cache tokens")
    }
    let tokens = data.withUnsafeBytes { bytes in
        stride(from: 0, to: bytes.count, by: width).map {
            Int(Int32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: Int32.self)))
        }
    }
    return (tokens, metadata)
}

private let promptCacheTokensKey = "__mlx_lm_prompt_tokens"

/// Reconstruct a single cache from its class name, state arrays, and metaState.
///
/// Like Python's `globals()[className].from_state(state, meta_state)`, each cache type
/// encodes enough info in `metaState` to reconstruct itself.
private func restoreCacheFromMetaState(
    className: String,
    state: [MLXArray],
    metaState: [String]
) throws -> KVCache {
    guard let type = KVCacheTypeRegistry.shared.type(named: className) else {
        throw KVCacheError(
            message:
                "Unknown cache class: \(className). Register custom cache types with registerKVCacheType(_:)."
        )
    }
    return try type.restore(state: state, metaState: metaState)
}

func validatePromptCache(
    className: String,
    state: [MLXArray],
    stateCounts: Set<Int>,
    metadata: [String],
    metadataCounts: Set<Int>
) throws {
    guard stateCounts.contains(state.count), metadataCounts.contains(metadata.count),
        state.allSatisfy({ $0.ndim == 4 })
    else {
        throw KVCacheError(
            message: "Corrupt prompt cache: invalid \(className) state or metadata shape."
        )
    }
}

func promptCacheInteger(_ value: String, className: String) throws -> Int {
    guard let value = Int(value) else {
        throw KVCacheError(
            message: "Corrupt prompt cache: \(className) metadata must contain integers."
        )
    }
    return value
}

func promptCacheIntegers(
    _ metadata: some Collection<String>, className: String
) throws -> [Int] {
    try metadata.map { try promptCacheInteger($0, className: className) }
}

/// Unflatten arrays from tree_flatten format (e.g., "0.1", "1.0") to nested structure
private func unflattenArrays(
    _ flatArrays: [String: MLXArray],
    cacheCount: Int
) throws -> [[MLXArray]] {
    var arrayMap: [Int: [Int: MLXArray]] = [:]

    // Parse all keys and organize by indices
    for (key, array) in flatArrays {
        let components = key.split(separator: ".")
        guard components.count == 2,
            let i = Int(components[0]),
            let j = Int(components[1]),
            (0 ..< cacheCount).contains(i),
            j >= 0
        else {
            throw KVCacheError(
                message: "Corrupt prompt cache: invalid array key '\(key)'.")
        }
        arrayMap[i, default: [:]][j] = array
    }

    return try (0 ..< cacheCount).map { cacheIndex in
        guard let arrays = arrayMap[cacheIndex], !arrays.isEmpty else { return [] }
        var result: [MLXArray] = []
        result.reserveCapacity(arrays.count)
        for arrayIndex in 0 ..< arrays.count {
            guard let array = arrays[arrayIndex] else {
                throw KVCacheError(
                    message:
                        "Corrupt prompt cache: cache \(cacheIndex) has non-contiguous array indices."
                )
            }
            result.append(array)
        }
        return result
    }
}

/// Unflatten metadata from tree_flatten format to nested structure
private func unflattenMetadata(_ flatMetadata: [String: String]) -> [Any] {
    var cacheInfo: [[String]] = []
    var userMetadata: [String: String] = [:]
    var cacheClasses: [String] = []

    for (key, value) in flatMetadata {
        let components = key.split(separator: ".")

        if components.count >= 3 && components[0] == "0" {
            // Cache info: "0.i.j" format
            if let i = Int(components[1]), let j = Int(components[2]) {
                // Ensure cacheInfo is large enough
                while cacheInfo.count <= i {
                    cacheInfo.append([])
                }
                // Ensure inner array is large enough
                while cacheInfo[i].count <= j {
                    cacheInfo[i].append("")
                }
                cacheInfo[i][j] = value
            }
        } else if components.count >= 2 && components[0] == "1" {
            // User metadata: "1.key" format
            let metaKey = components.dropFirst().joined(separator: ".")
            userMetadata[metaKey] = value
        } else if components.count >= 2 && components[0] == "2" {
            // Cache classes: "2.i" format
            if let i = Int(components[1]) {
                // Ensure cacheClasses is large enough
                while cacheClasses.count <= i {
                    cacheClasses.append("")
                }
                cacheClasses[i] = value
            }
        }
    }

    return [cacheInfo, userMetadata, cacheClasses]
}

/// Construct the model's cache for use when generating.
///
/// This function will defer the cache construction to the model if it has a
/// `newCache` method, otherwise it will make a default KV cache.
///
/// - Throws: ``KVCacheConfigurationError`` when the request or a model-defined
///   cache size is invalid.
public func makePromptCache(
    model: any LanguageModel,
    parameters: GenerateParameters? = nil
) throws -> [KVCache] {
    // The model already conforms to LanguageModel which has newCache
    // If it also conforms to KVCacheDimensionProvider, the extension will provide the implementation
    return try model.newCache(parameters: parameters)
}

/// Legacy function for backwards compatibility
public func makePromptCache(
    model: any LanguageModel,
    maxKVSize: Int? = nil
) throws -> [KVCache] {
    let parameters = maxKVSize.map { GenerateParameters(maxKVSize: $0) }
    return try makePromptCache(model: model, parameters: parameters)
}

/// Fallback function to create cache when layer count is known
///
/// This function creates a default cache structure when the number of layers is known.
/// Use this when `makePromptCache` cannot determine the layer count automatically.
///
/// - Throws: ``KVCacheConfigurationError`` when `maxKVSize` is invalid.
public func makePromptCacheWithLayerCount(
    numLayers: Int,
    maxKVSize: Int? = nil
) throws -> [KVCache] {
    let parameters = maxKVSize.map { GenerateParameters(maxKVSize: $0) }
    return try (0 ..< numLayers).map { _ in
        try makeAttentionKVCache(parameters: parameters, start: .deferred)
    }
}

/// Check if model's cache can be trimmed.
public func canTrimPromptCache(_ cache: [KVCache]) -> Bool {
    return cache.allSatisfy { $0.isTrimmable }
}

/// Whether every layer retains enough history to rewind exactly by `numTokens`.
public func canTrimPromptCache(_ cache: [KVCache], numTokens: Int) -> Bool {
    numTokens >= 0 && cache.allSatisfy { $0.maxTrimCount >= numTokens }
}

/// Trim the model's cache by the given number of tokens.
///
/// This function will trim the cache if possible (in-place) and return the
/// number of tokens that were trimmed.
@discardableResult
public func trimPromptCache(_ cache: [KVCache], numTokens: Int) -> Int {
    guard numTokens > 0, !cache.isEmpty else { return 0 }
    var count = numTokens
    if !canTrimPromptCache(cache, numTokens: count) {
        // Composite offsets are not token positions. Clamp to their leaves only
        // when the caller requested more than the available prefix.
        let offset = KVCacheTree.leaves(in: cache).map { $0.cache.offset }.min() ?? 0
        count = Swift.min(count, offset)
        guard count > 0, canTrimPromptCache(cache, numTokens: count) else { return 0 }
    }
    for entry in cache.dropFirst() { entry.trim(count) }
    return cache.first?.trim(count) ?? 0
}

private func canRewindConvolutionCache(_ cache: KVCache, positions: Int) -> Bool {
    if let cache = cache as? RewindableConvolutionCache {
        return cache.canRewind(positions)
    }
    if let cache = cache as? ConvolutionStatesCache {
        return positions <= cache.maxTrimCount
    }
    if let cache = cache as? CacheList {
        return cache.children.allSatisfy { canRewindConvolutionCache($0, positions: positions) }
    }
    return true
}

/// Rewind a speculative tail in a hybrid attention/recurrent cache.
/// Attention entries trim normally; Mamba entries restore the checkpoint the
/// model captured after the round's committed bonus token.
@discardableResult
package func rewindSpeculativePromptCache(
    _ cache: [KVCache], numTokens: Int
) -> Int {
    guard numTokens > 0,
        cache.allSatisfy({ entry in
            if entry.isTrimmable {
                // A cache list holds its offsets in its children.
                return entry.maxTrimCount >= numTokens
                    && canRewindConvolutionCache(entry, positions: numTokens)
            }
            // A recurrent checkpoint records one atomic verify step. Models
            // that support wider rollback use bounded trimmable recurrent
            // caches (for example LFM's RewindableConvolutionCache).
            return numTokens == 1
                && (entry as? MambaCache)?.hasSpeculativeCheckpoint == true
        })
    else { return 0 }

    for entry in cache {
        if entry.isTrimmable {
            guard entry.trim(numTokens) == numTokens else {
                preconditionFailure("Speculative cache validation and rewind diverged")
            }
        } else {
            guard (entry as? MambaCache)?.restoreSpeculativeCheckpoint() == true else {
                preconditionFailure("Missing recurrent speculative checkpoint")
            }
        }
    }
    return numTokens
}

package func discardSpeculativePromptCacheCheckpoints(_ cache: [KVCache]) {
    for case let entry as MambaCache in cache {
        entry.discardSpeculativeCheckpoint()
    }
}

// MARK: - Type Aliases

/// Standard KV cache - alias to KVCacheSimple for compatibility
public typealias StandardKVCache = KVCacheSimple

// MARK: - Quantized Attention Operations

public func quantizedScaledDotProductAttention(
    queries: MLXArray,
    quantizedKeys: (MLXArray, MLXArray, MLXArray?),
    quantizedValues: (MLXArray, MLXArray, MLXArray?),
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
    groupSize: Int = 64,
    bits: Int = 8,
    mode: QuantizationMode = .affine,
    sinks: MLXArray? = nil
) -> MLXArray {

    let (B, nQHeads, L, D) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
    let nKVHeads = quantizedKeys.0.dim(-3)
    let nRepeats = nQHeads / nKVHeads

    // Scale queries
    var scaledQueries = queries * scale

    // Handle GQA (Grouped Query Attention)
    var qKeys = quantizedKeys
    var qValues = quantizedValues
    if nRepeats > 1 {
        scaledQueries = scaledQueries.reshaped([B, nKVHeads, nRepeats, L, D])
        qKeys = (
            expandedDimensions(qKeys.0, axis: -3),
            expandedDimensions(qKeys.1, axis: -3),
            qKeys.2 == nil ? nil : expandedDimensions(qKeys.2!, axis: -3)
        )
        qValues = (
            expandedDimensions(qValues.0, axis: -3),
            expandedDimensions(qValues.1, axis: -3),
            qValues.2 == nil ? nil : expandedDimensions(qValues.2!, axis: -3)
        )
    }

    // Compute attention scores using quantized matmul
    var scores = quantizedMM(
        scaledQueries, qKeys.0, scales: qKeys.1, biases: qKeys.2,
        transpose: true, groupSize: groupSize, bits: bits,
        mode: mode
    )

    // Apply mask
    switch mask {
    case .causal:
        let (qL, kL) = (scores.dim(-2), scores.dim(-1))
        let qIndices = MLXArray(0 ..< qL) + MLXArray(kL - qL)
        let kIndices = MLXArray(0 ..< kL)
        let causalMask = greaterEqual(
            expandedDimensions(qIndices, axis: -1), expandedDimensions(kIndices, axis: -2))
        scores = MLX.where(causalMask, scores, MLXArray.maskFill(for: scores.dtype))

    case .array(let maskArray):
        scores = applyMask(maskArray, to: scores)

    case .arrays(let maskArrays):
        // Handle multiple mask arrays - just use the first one for simplicity
        if let maskArray = maskArrays.first {
            scores = applyMask(maskArray, to: scores)
        }

    case .none:
        break
    }

    var attentionWeights: MLXArray
    if let sinks {
        precondition(
            sinks.ndim == 1 && sinks.dim(0) == nQHeads,
            "sinks must have one value per query head")
        // Each head's sink is an extra logit that takes softmax mass but has no
        // value row, as in `MLXFast.scaledDotProductAttention(sinks:)`.
        let headShape = nRepeats > 1 ? [1, nKVHeads, nRepeats, 1, 1] : [1, nQHeads, 1, 1]
        var sinkScores = sinks.asType(scores.dtype).reshaped(headShape)
        sinkScores = broadcast(sinkScores, to: Array(scores.shape.dropLast()) + [1])
        attentionWeights = softmax(concatenated([sinkScores, scores], axis: -1), axis: -1)
        attentionWeights = attentionWeights[.ellipsis, 1...]
    } else {
        attentionWeights = softmax(scores, axis: -1)
    }

    // Compute output using quantized matmul
    var output = quantizedMM(
        attentionWeights, qValues.0, scales: qValues.1, biases: qValues.2,
        transpose: false, groupSize: groupSize, bits: bits,
        mode: mode
    )

    // Reshape output for GQA. The head dim follows the values, which MLA-style
    // caches keep narrower than the keys and queries.
    if nRepeats > 1 {
        let vHeadDim = output.dim(-1)
        output = output.reshaped([B, nQHeads, L, vHeadDim])
    }

    return output

    // Apply a boolean/additive mask, broadcasting batched masks over the GQA
    // head-group axis: per-sequence masks are `[B, 1, L, S]`, but with
    // `nRepeats > 1` the scores are 5-D `[B, nKVHeads, nRepeats, L, S]`, so a
    // 4-D mask needs an extra axis to line up `B` with the batch dimension.
    func applyMask(_ maskArray: MLXArray, to scores: MLXArray) -> MLXArray {
        var maskArray = maskArray
        if nRepeats > 1 && maskArray.ndim == 4 {
            maskArray = expandedDimensions(maskArray, axis: -3)
        }
        if maskArray.dtype == .bool {
            return MLX.where(maskArray, scores, MLXArray.maskFill(for: scores.dtype))
        } else {
            return scores + maskArray
        }
    }
}

// MARK: - Dynamic Cache Quantization

/// Dynamically quantize KV caches during generation if conditions are met
///
/// Resolve a kvScheme string to (bits, groupSize) for affine quantization.
/// Returns nil for unrecognized schemes (custom schemes handle their own caches).
public func resolveAffineScheme(_ scheme: String?) -> (bits: Int, groupSize: Int)? {
    switch scheme {
    case "affine4": return (4, 64)
    case "affine8": return (8, 64)
    default: return nil
    }
}

/// Converts regular caches to quantized caches when:
/// - kvBits is specified (or kvScheme resolves to a built-in affine scheme)
/// - The cache is not already quantized
/// - The cache offset is greater than quantizedKVStart
///
/// - Parameters:
///   - cache: Array of KV caches to potentially quantize
///   - kvBits: Number of bits for quantization (nil = no quantization)
///   - kvGroupSize: Group size for quantization
///   - quantizedKVStart: Token count threshold to begin quantizing
///   - kvScheme: Scheme selector; overrides kvBits when it names a built-in
///     affine scheme ("affine4", "affine8") or a TurboQuant scheme
///     ("turbo4", "turbo4v2", ...). Unrecognized schemes are left to custom
///     cache implementations and do not quantize here.
public func maybeQuantizeKVCache(
    cache: inout [KVCache],
    kvBits: Int?,
    kvGroupSize: Int = 64,
    quantizedKVStart: Int = 0,
    kvScheme: String? = nil
) {
    if let kvScheme,
        resolveAffineScheme(kvScheme) == nil,
        resolveTurboScheme(kvScheme) == nil,
        resolveVarianceNormalizedScheme(kvScheme) == nil
    {
        return
    }
    let parameters = GenerateParameters(
        kvBits: kvBits,
        kvGroupSize: kvGroupSize,
        quantizedKVStart: quantizedKVStart,
        kvScheme: kvScheme)
    guard let plan = try? parameters.kvCachePlan() else { return }
    plan.apply(to: &cache)
}

@discardableResult
func maybeAffineQuantizeKVCache(
    cache: inout [KVCache],
    bits: Int,
    groupSize: Int,
    compressionStart: Int
) -> Bool {
    var awaitsCompressionStart = false
    KVCacheTree.rewrite(&cache) { leaf in
        guard case .simple(let simple) = leaf.kind else { return leaf.cache }
        guard simple.offset > compressionStart else {
            awaitsCompressionStart = true
            return simple
        }

        guard let quantized = try? simple.toQuantized(groupSize: groupSize, bits: bits) else {
            return simple
        }
        return quantized
    }
    return !awaitsCompressionStart
}

@discardableResult
func maybeVarianceNormalizeKVCache(
    cache: inout [KVCache],
    keyBits: Int,
    valueBits: Int,
    tileSize: Int,
    sinkhornIterations: Int,
    compressionStart: Int
) -> Bool {
    var awaitsCompressionStart = false
    KVCacheTree.rewrite(&cache) { leaf in
        guard case .simple(let simple) = leaf.kind, !(simple is DirectAttentionKVCache) else {
            return leaf.cache
        }
        guard simple.offset > compressionStart else {
            awaitsCompressionStart = true
            return simple
        }

        let state = simple.innerState()
        if state.count >= 2 {
            guard
                supportsVarianceNormalizedKVCache(
                    keyHeadDim: state[0].dim(3),
                    valueHeadDim: state[1].dim(3),
                    tileSize: tileSize)
            else {
                return simple
            }
        }

        return simple.toVarianceNormalized(
            tileSize: tileSize,
            keyBits: keyBits,
            valueBits: valueBits,
            sinkhornIterations: sinkhornIterations)
    }
    return !awaitsCompressionStart
}

// MARK: - Attention Helpers

/// Apply a symbolic or array attention mask to score logits.
package func applyAttentionMask(
    scores: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
) -> MLXArray {
    switch mask {
    case .causal:
        let (qL, kL) = (scores.dim(-2), scores.dim(-1))
        let qIndices = MLXArray(0 ..< qL) + MLXArray(kL - qL)
        let kIndices = MLXArray(0 ..< kL)
        let causalMask = greaterEqual(
            expandedDimensions(qIndices, axis: -1), expandedDimensions(kIndices, axis: -2))
        return MLX.where(causalMask, scores, MLXArray.maskFill(for: scores.dtype))

    case .array(let maskArray):
        if maskArray.dtype == .bool {
            return MLX.where(maskArray, scores, MLXArray.maskFill(for: scores.dtype))
        } else {
            return scores + maskArray
        }

    case .arrays(let maskArrays):
        if let maskArray = maskArrays.first {
            if maskArray.dtype == .bool {
                return MLX.where(maskArray, scores, MLXArray.maskFill(for: scores.dtype))
            } else {
                return scores + maskArray
            }
        }
        return scores

    case .none:
        return scores
    }
}

func attentionScores(
    queries: MLXArray,
    keys: MLXArray,
    scale: Float
) -> MLXArray {
    let (batchSize, queryHeadCount, queryLength, headDim) = (
        queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3)
    )
    let kvHeadCount = keys.dim(1)
    let repeats = queryHeadCount / kvHeadCount
    let scaledQueries = queries * scale

    if repeats > 1 {
        let groupedQueries = scaledQueries.reshaped([
            batchSize, kvHeadCount, repeats, queryLength, headDim,
        ])
        let groupedKeys = expandedDimensions(keys, axis: -3)
        return matmul(groupedQueries, groupedKeys.transposed(0, 1, 2, 4, 3))
            .reshaped(batchSize, queryHeadCount, queryLength, keys.dim(2))
    } else {
        return matmul(scaledQueries, keys.transposed(0, 1, 3, 2))
    }
}

func attentionValues(
    weights: MLXArray,
    values: MLXArray,
    queryHeadCount: Int
) -> MLXArray {
    let (batchSize, _, queryLength, keyLength) = (
        weights.dim(0), weights.dim(1), weights.dim(2), weights.dim(3)
    )
    let kvHeadCount = values.dim(1)
    let repeats = queryHeadCount / kvHeadCount

    if repeats > 1 {
        let groupedWeights = weights.reshaped([
            batchSize, kvHeadCount, repeats, queryLength, keyLength,
        ])
        let groupedValues = expandedDimensions(values, axis: -3)
        return matmul(groupedWeights, groupedValues)
            .reshaped(batchSize, queryHeadCount, queryLength, values.dim(3))
    } else {
        return matmul(weights, values)
    }
}
