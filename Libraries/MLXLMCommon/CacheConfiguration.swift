// Copyright © 2026 Apple Inc.

import Foundation

// MARK: - Layer kinds

/// How a single model layer retains state across generation steps.
///
/// This is the stable, descriptive counterpart to concrete ``KVCache`` instances.
/// Obtain it through ``KVCacheStatus`` rather than inspecting or
/// casting runtime cache objects.
public enum CacheLayerKind: Sendable, Hashable {
    /// Standard or implementation-defined attention KV.
    ///
    /// A `nil` `maxSize` is unbounded. A non-nil value describes a bounded
    /// custom cache that is not a ``RotatingKVCache``.
    case attention(maxSize: Int?)

    /// Sliding / rotating attention window (``RotatingKVCache``).
    ///
    /// Used both for architecture-imposed sliding-window attention and for
    /// caller-requested capacity limits on full-attention layers.
    case rotatingAttention(maxSize: Int, keep: Int)

    /// Fixed-size state-space / Mamba / GDN recurrent state (``MambaCache``).
    ///
    /// These caches are not token-windowed; a ``GenerateParameters/maxKVSize``
    /// policy does not apply to them.
    case stateSpace

    /// Composite per-layer cache (``CacheList``), e.g. Mamba + attention.
    case composite([CacheLayerKind])

    /// Whether this kind stores attention keys/values that can be size-limited.
    public var isAttention: Bool {
        switch self {
        case .attention, .rotatingAttention:
            return true
        case .composite(let children):
            return children.contains(where: \.isAttention)
        case .stateSpace:
            return false
        }
    }

    /// Whether this kind is a bounded attention window.
    public var isBoundedAttention: Bool {
        switch self {
        case .attention(let maxSize):
            return maxSize != nil
        case .rotatingAttention:
            return true
        case .composite(let children):
            return children.contains(where: \.isBoundedAttention)
        case .stateSpace:
            return false
        }
    }

    /// Effective attention token budget, if any.
    public var attentionMaxSize: Int? {
        switch self {
        case .attention(let maxSize):
            return maxSize
        case .rotatingAttention(let maxSize, _):
            return maxSize
        case .composite(let children):
            return children.compactMap(\.attentionMaxSize).max()
        case .stateSpace:
            return nil
        }
    }

    fileprivate var containsStateSpace: Bool {
        switch self {
        case .stateSpace:
            return true
        case .composite(let children):
            return children.contains(where: \.containsStateSpace)
        case .attention, .rotatingAttention:
            return false
        }
    }
}

// MARK: - Unified status

/// Authoritative planned or realized state of a model's KV / recurrent cache.
///
/// Obtain this through ``LanguageModel/cacheStatus(parameters:)``,
/// ``ModelContainer/cacheStatus(parameters:)``, or ``ChatSession/cacheStatus()``.
/// The same value describes topology, capacity, strategy application, and
/// model-wide progress for both legacy and typed configuration entry points.
public struct KVCacheStatus: Sendable, Hashable {
    public enum Phase: Sendable, Hashable {
        /// The cache layout has been constructed for inspection but has not run generation.
        case planned
        /// The status describes cache storage owned by an active session.
        case realized
    }

    public enum RequestSource: Sendable, Hashable {
        case legacy
        case typed
    }

    /// Relationship between requested capacity and the attention layers to
    /// which that request applies.
    public enum CapacityDisposition: Sendable, Hashable {
        case notRequested
        case fullyApplied
        case partiallyApplied
        case unsupported
        case ignored
    }

    /// Status of a session's prompt recovery checkpoints.
    public struct Checkpoint: Sendable, Hashable {
        /// Number of prompt tokens represented by the longest checkpoint.
        /// Restoring it returns the cache to the end of this prefix.
        public let tokens: Int
        /// Bytes of cache tensors retained by every checkpoint.
        /// These tensors can share storage with a restored cache or forked session.
        public let memory: Int

        package init(tokens: Int, memory: Int) {
            self.tokens = tokens
            self.memory = memory
        }
    }

    public let phase: Phase
    /// `nil` when no capacity or compression behavior was requested.
    public let requestedConfiguration: KVCacheConfiguration?
    public let requestSource: RequestSource?
    /// Flattened leaf layers. ``KVCacheLayerStatus/path`` preserves composite topology.
    public let layers: [KVCacheLayerStatus]
    /// Authoritative model-wide position for realized session storage.
    public let processedTokenCount: Int?
    /// The prompt recovery checkpoints, or `nil` when none is retained.
    public let checkpoint: Checkpoint?
    public let capacityDisposition: CapacityDisposition
    public let capacityAppliedLayerCount: Int
    public let capacityUnappliedLayerCount: Int

    /// `true` when the topology contains both attention and recurrent state.
    public var isHybrid: Bool {
        layers.contains { $0.kind.isAttention }
            && layers.contains { $0.kind.containsStateSpace }
    }

    /// Per-leaf attention token bounds (`nil` for unbounded or non-attention state).
    public var attentionMaxSizes: [Int?] {
        layers.map { $0.kind.attentionMaxSize }
    }

    public var requestedStrategy: KVCacheStrategyIdentifier? {
        requestedConfiguration?.strategy.identifier
    }

    public var compressedLayerCount: Int {
        layers.count {
            $0.state == .active && $0.resolvedStrategy != .fullPrecision
        }
    }

    public var pendingLayerCount: Int {
        layers.count { $0.state == .pending }
    }

    public var skippedLayerCount: Int {
        layers.count { $0.state == .skipped }
    }

    /// Bytes allocated across the live cache, including auxiliary entries such as indexer keys,
    /// which ``layers`` leaves out. Checkpoint storage is reported separately.
    public var memoryBytes: Int {
        layers.reduce(auxiliaryMemoryBytes) { $0 + $1.memoryBytes }
    }

    /// Bytes held by ``AuxiliaryKVCache`` entries.
    private let auxiliaryMemoryBytes: Int

    /// Inspect a raw cache array using a typed request.
    public init(
        cache: [KVCache],
        configuration: KVCacheConfiguration? = nil,
        phase: Phase = .realized,
        processedTokenCount: Int? = nil
    ) {
        self.init(
            cache: cache,
            configuration: configuration,
            requestSource: configuration == nil ? nil : .typed,
            phase: phase,
            processedTokenCount: processedTokenCount)
    }

    package init(
        cache: [KVCache],
        plan: KVCachePlan,
        phase: Phase,
        processedTokenCount: Int? = nil,
        checkpoint: Checkpoint? = nil
    ) {
        self.init(
            cache: cache,
            configuration: plan.configuration,
            requestSource: plan.requestSource,
            phase: phase,
            processedTokenCount: processedTokenCount,
            checkpoint: checkpoint)
    }

    private init(
        cache: [KVCache],
        configuration: KVCacheConfiguration?,
        requestSource: RequestSource?,
        phase: Phase,
        processedTokenCount: Int?,
        checkpoint: Checkpoint? = nil
    ) {
        let layers = kvCacheLayerStatuses(cache: cache, configuration: configuration)
        let capacity = Self.capacityOutcome(
            layers: layers,
            capacity: configuration?.capacity,
            requestSource: requestSource)

        self.phase = phase
        self.requestedConfiguration = configuration
        self.requestSource = requestSource
        self.layers = layers
        self.processedTokenCount = processedTokenCount
        self.checkpoint = checkpoint
        self.capacityDisposition = capacity.disposition
        self.capacityAppliedLayerCount = capacity.applied
        self.capacityUnappliedLayerCount = capacity.unapplied
        self.auxiliaryMemoryBytes = KVCacheTree.leaves(in: cache, includingAuxiliary: true)
            .filter { $0.cache is any AuxiliaryKVCache }
            .reduce(0) { total, leaf in
                leaf.cache.innerState().reduce(total) { $0 + $1.nbytes }
            }
    }

    private static func capacityOutcome(
        layers: [KVCacheLayerStatus],
        capacity: KVCacheConfiguration.Capacity?,
        requestSource: RequestSource?
    ) -> (disposition: CapacityDisposition, applied: Int, unapplied: Int) {
        guard let capacity else { return (.notRequested, 0, 0) }

        var applied = 0
        var unapplied = 0
        for layer in layers where layer.kind.isAttention {
            switch requestSource {
            case .typed:
                if layer.capacitySource == .modelDefined {
                    continue
                }
                if case .rotatingAttention(let maxSize, let keep) = layer.kind,
                    layer.capacitySource == .requested,
                    maxSize == capacity.maxTokens,
                    keep == capacity.preservedPrefixTokens
                {
                    applied += 1
                } else {
                    unapplied += 1
                }
            case .legacy, nil:
                if let maxSize = layer.kind.attentionMaxSize, maxSize <= capacity.maxTokens {
                    applied += 1
                } else {
                    unapplied += 1
                }
            }
        }

        if applied + unapplied == 0 { return (.unsupported, 0, 0) }
        if unapplied == 0 { return (.fullyApplied, applied, 0) }
        if applied == 0 { return (.ignored, 0, unapplied) }
        return (.partiallyApplied, applied, unapplied)
    }
}

// MARK: - Kind inference from concrete caches

extension CacheLayerKind {
    /// Best-effort classification of a concrete cache instance.
    init(cache: KVCache) {
        switch cache {
        case let rotating as RotatingKVCache:
            self = .rotatingAttention(maxSize: rotating.maxSize ?? 0, keep: rotating.keepCount)
        case is RingSlidingKVCache:
            // The complete prompt can grow between turns. The ring owns its decode window.
            self = .attention(maxSize: nil)
        case is MambaCache:
            self = .stateSpace
        case let list as CacheList:
            self = .composite(list.children.map { CacheLayerKind(cache: $0) })
        case let arrays as ArraysCache where !(arrays is MambaCache):
            // Generic slot cache used by some SSM variants.
            self = .stateSpace
        default:
            self = .attention(maxSize: cache.maxSize)
        }
    }
}

// MARK: - Construction helpers

/// Build a standard full-attention cache kind that honors the requested capacity.
///
/// The capacity is the unified view of ``GenerateParameters/maxKVSize`` and the
/// capacity carried by ``GenerateParameters/kvCache``.
///
/// - Throws: ``KVCacheConfigurationError`` when the request is invalid.
public func attentionCacheKind(parameters: GenerateParameters?) throws -> CacheLayerKind {
    guard let capacity = try parameters?.effectiveKVCacheCapacity() else {
        return .attention(maxSize: nil)
    }
    return .rotatingAttention(
        maxSize: capacity.maxTokens,
        keep: capacity.preservedPrefixTokens)
}

/// How a full-attention cache starts when the cache strategy compresses.
public enum KVCacheStart: Sendable, Hashable {
    /// The layer attends through a compressed-cache-aware route from its first forward
    /// call, including prefill.
    ///
    /// A strategy that compresses from token 0 and supports `headDim` then starts
    /// compressed, so the first prefill never holds a full-precision cache. Any other
    /// request starts at full precision, as ``deferred`` does.
    case compressed(headDim: Int)

    /// The cache starts at full precision. Dynamic conversion compresses it after the
    /// first prefill.
    case deferred
}

/// Build a standard full-attention ``KVCache`` that honors the requested capacity.
///
/// `start` states whether the layer can attend over a compressed cache from token 0.
/// Compressed caches reject plain `KVCache.update` with a fatal error, so pass
/// ``KVCacheStart/deferred`` unless every forward call goes through a route such as
/// ``attentionWithCacheUpdate(queries:keys:values:cache:scale:mask:)``.
///
/// - Throws: ``KVCacheConfigurationError`` when the request is invalid.
public func makeAttentionKVCache(
    parameters: GenerateParameters?, start: KVCacheStart
) throws -> KVCache {
    let configuration = try parameters?.resolvedKVCacheConfiguration()
    if let capacity = configuration?.capacity {
        return capacity.makeRotatingCache(
            rewindCapacity: configuration?.rewind?.maxTokens ?? 0)
    }
    if case .compressed(let headDim) = start,
        let compressed = configuration?.strategy.makeEmptyCache(headDim: headDim)
    {
        return compressed
    }
    return KVCacheSimple()
}

@available(*, deprecated, message: "Pass start: explicitly")
public func makeAttentionKVCache(parameters: GenerateParameters?) throws -> KVCache {
    try makeAttentionKVCache(parameters: parameters, start: .deferred)
}

/// Architecture-imposed sliding-window attention kind, capped by legacy `maxKVSize`.
///
/// - Throws: ``KVCacheConfigurationError`` when the request or window is invalid.
public func slidingWindowCacheKind(
    parameters: GenerateParameters?,
    window: Int
) throws -> CacheLayerKind {
    .rotatingAttention(
        maxSize: try effectiveSlidingWindow(parameters: parameters, window: window),
        keep: 0)
}

/// Architecture-imposed sliding-window attention cache, capped by legacy `maxKVSize`.
///
/// - Throws: ``KVCacheConfigurationError`` when the request or window is invalid.
public func makeSlidingWindowKVCache(parameters: GenerateParameters?, window: Int) throws
    -> KVCache
{
    let window = try effectiveSlidingWindow(parameters: parameters, window: window)
    return RotatingKVCache(
        maxSize: window,
        rewindCapacity: parameters?.kvCache?.rewind?.maxTokens ?? 0)
}

/// Full-attention kind if the layer is not sliding-window; otherwise the
/// architecture sliding window capped by legacy `maxKVSize`.
///
/// - Throws: ``KVCacheConfigurationError`` when the request or window is invalid.
public func hybridAttentionCacheKind(
    parameters: GenerateParameters?,
    slidingWindow: Int?,
    usesSlidingWindow: Bool
) throws -> CacheLayerKind {
    if usesSlidingWindow, let slidingWindow {
        return try slidingWindowCacheKind(parameters: parameters, window: slidingWindow)
    }
    return try attentionCacheKind(parameters: parameters)
}

/// Full-attention cache if the layer is not sliding-window; otherwise the
/// architecture sliding window capped by legacy `maxKVSize`.
///
/// `start` applies to full-attention layers as in ``makeAttentionKVCache(parameters:start:)``.
///
/// - Throws: ``KVCacheConfigurationError`` when the request or window is invalid.
public func makeHybridAttentionKVCache(
    parameters: GenerateParameters?,
    slidingWindow: Int?,
    usesSlidingWindow: Bool,
    start: KVCacheStart
) throws -> KVCache {
    if usesSlidingWindow, let slidingWindow {
        return try makeSlidingWindowKVCache(parameters: parameters, window: slidingWindow)
    }
    return try makeAttentionKVCache(parameters: parameters, start: start)
}

@available(*, deprecated, message: "Pass start: explicitly")
public func makeHybridAttentionKVCache(
    parameters: GenerateParameters?,
    slidingWindow: Int?,
    usesSlidingWindow: Bool
) throws -> KVCache {
    try makeHybridAttentionKVCache(
        parameters: parameters, slidingWindow: slidingWindow,
        usesSlidingWindow: usesSlidingWindow, start: .deferred)
}

/// The smaller of the architecture window and legacy `maxKVSize`.
///
/// Typed cache capacity deliberately does not participate: model-native sliding
/// windows retain their architecture-defined window under `KVCacheConfiguration`.
private func effectiveSlidingWindow(parameters: GenerateParameters?, window: Int) throws -> Int {
    guard window > 0 else {
        throw KVCacheConfigurationError.invalidSlidingWindow(window)
    }
    // Validate the whole request, including conflicts and compression fields,
    // before a cache constructor can observe unchecked legacy values.
    _ = try parameters?.kvCachePlan()
    let effectiveWindow = parameters?.maxKVSize.map { min(window, $0) } ?? window
    try parameters?.kvCache?.rewind?.validate(window: effectiveWindow)
    return effectiveWindow
}
