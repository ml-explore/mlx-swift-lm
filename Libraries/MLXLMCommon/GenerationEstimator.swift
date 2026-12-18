// Copyright © 2026 Apple Inc.

import MLX

/// Estimates of what generation with a model will need, computed before it runs.
///
/// Obtain one through ``LanguageModel/estimator(parameters:)`` or
/// ``ModelContainer/estimator(parameters:)``. It follows the caches the model
/// builds for the given parameters and describes one sequence. Nothing comes from
/// a running conversation; for what a cache holds now, use ``KVCacheStatus``.
///
/// ```swift
/// let estimator = try await container.estimator(parameters: parameters)
/// let bytes = estimator.cache.bytes(tokens: 32_768)
/// let maxTokens = estimator.cache.maxTokens(fittingIn: budget)
/// let perToken = estimator.decode.bytes(tokens: 32_768, weightBytes: weights)
/// ```
public struct GenerationEstimator: Sendable, Hashable {
    /// The memory the cache will hold as the context grows.
    public let cache: Cache

    /// What one decoded token reads.
    public let decode: Decode

    /// Estimate from the layers a model would use.
    ///
    /// Combine the layers of a target model and its drafter to estimate both.
    public init(cache: Cache) {
        self.cache = cache
        self.decode = Decode(layers: cache.layers.filter { !$0.isAuxiliary })
    }
}

extension GenerationEstimator {
    /// What one decoded token reads.
    ///
    /// A decode step reads the model's weights and the cache it attends to. The
    /// weights belong to the model: their bytes come from the caller, because a
    /// mixture-of-experts model reads only the experts it routes to, and a
    /// vision tower is not read while decoding text. The cache it attends to
    /// leaves out a rotating layer's rewind reserve, which is stored but not
    /// read, and auxiliary caches such as indexer keys, which a step reads only
    /// in part.
    public struct Decode: Sendable, Hashable {
        /// The layers the step reads from.
        let layers: [Cache.Layer]

        /// Bytes read for one decoded token, weights included.
        ///
        /// - Parameters:
        ///   - tokens: The context length the step runs at.
        ///   - weightBytes: Bytes the model's weights contribute to one decoded
        ///     token.
        public func bytes(tokens: Int, weightBytes: Int) -> Int {
            weightBytes + layers.reduce(0) { $0 + $1.readBytes(tokens: tokens) }
        }
    }
}

extension GenerationEstimator {
    /// The memory a cache will hold as the context grows.
    ///
    /// Sliding windows, recurrent state, the requested capacity and rewind reserve,
    /// the ``KVCacheConfiguration`` strategy and its compression start, and auxiliary
    /// caches that grow with the context are accounted for. Only the cache is
    /// estimated: the activations of a prefill step and the model's weights are not.
    ///
    /// A compressed cache stores tokens in full precision until it holds more than
    /// its compression start. Generation compresses it after a prefill or a decode
    /// step, so a prompt that crosses the start is first written in full precision,
    /// and while it converts the cache holds both copies.
    /// ``peakBytes(tokens:promptTokens:)`` includes that moment.
    public struct Cache: Sendable, Hashable {
        /// The memory one cache layer will hold.
        public struct Layer: Sendable, Hashable {
            /// The layer's position, as in ``KVCacheLayerStatus/path``.
            public let path: [Int]

            public let kind: CacheLayerKind

            /// How the layer stores keys and values. `nil` for recurrent state, custom
            /// caches, and layers that store nothing.
            public let strategy: KVCacheStrategyIdentifier?

            /// Bytes each retained token adds, once a compressed layer has compressed.
            public let bytesPerToken: Int

            /// Bytes each retained token adds before the layer compresses. Equal to
            /// ``bytesPerToken`` for a layer that does not compress.
            public let uncompressedBytesPerToken: Int

            /// The layer compresses once it holds more than this many tokens. `nil`
            /// when the layer does not compress or starts compressed.
            public let compressionStart: Int?

            /// Bytes that do not grow with the context, such as recurrent state.
            /// A compressed layer holds them once it has compressed.
            public let fixedBytes: Int

            /// The most tokens the layer retains, including any rewind reserve.
            /// `nil` when the layer is unbounded.
            public let capacity: Int?

            /// Whether the layer is an ``AuxiliaryKVCache``, which ``Decode`` leaves out.
            var isAuxiliary = false

            public init(
                path: [Int],
                kind: CacheLayerKind,
                strategy: KVCacheStrategyIdentifier?,
                bytesPerToken: Int,
                fixedBytes: Int,
                capacity: Int?,
                uncompressedBytesPerToken: Int? = nil,
                compressionStart: Int? = nil
            ) {
                self.path = path
                self.kind = kind
                self.strategy = strategy
                self.bytesPerToken = bytesPerToken
                self.uncompressedBytesPerToken = uncompressedBytesPerToken ?? bytesPerToken
                self.compressionStart = compressionStart
                self.fixedBytes = fixedBytes
                self.capacity = capacity
            }

            /// Bytes the layer holds after `tokens` tokens, once generation has
            /// compressed it.
            public func bytes(tokens: Int) -> Int {
                heldBytes(tokens: tokens, converting: false) ?? .max
            }

            /// Bytes the layer reads for one decoded token.
            ///
            /// A rotating layer keeps a rewind reserve that a decode step does not
            /// attend to.
            func readBytes(tokens: Int) -> Int {
                let attended =
                    if case .rotatingAttention(let maxSize, _) = kind {
                        min(tokens, maxSize)
                    } else {
                        tokens
                    }
                return heldBytes(tokens: attended, converting: false) ?? .max
            }

            /// Bytes held after `tokens` tokens, or `nil` when they overflow `Int`.
            ///
            /// With `converting`, a layer past its compression start also holds the
            /// full-precision copy it is compressing.
            fileprivate func heldBytes(tokens: Int, converting: Bool) -> Int? {
                let retained = min(max(tokens, 0), capacity ?? .max)
                func bytes(_ perToken: Int, _ fixed: Int) -> Int? {
                    let (product, overflow) = perToken.multipliedReportingOverflow(by: retained)
                    guard !overflow, product <= .max - fixed else { return nil }
                    return product + fixed
                }
                guard let start = compressionStart, tokens > start else {
                    return compressionStart == nil
                        ? bytes(bytesPerToken, fixedBytes) : bytes(uncompressedBytesPerToken, 0)
                }
                guard let compressed = bytes(bytesPerToken, fixedBytes) else { return nil }
                guard converting else { return compressed }
                guard let uncompressed = bytes(uncompressedBytesPerToken, 0),
                    compressed <= .max - uncompressed
                else { return nil }
                return compressed + uncompressed
            }
        }

        public let layers: [Layer]

        /// Combine layers, for example a target model's and its drafter's.
        public init(layers: [Layer]) {
            self.layers = layers
        }

        /// Bytes the cache holds after `tokens` tokens, once generation has compressed it.
        ///
        /// Caches allocate in steps, usually of 256 tokens, so a layer can hold up to one
        /// step more than this.
        public func bytes(tokens: Int) -> Int {
            exactBytes(tokens: tokens) ?? .max
        }

        /// The most bytes the cache holds while it grows to `tokens` tokens.
        ///
        /// Generation compresses a layer at the end of the prefill or decode step that
        /// takes it past its compression start, so the layer converts at most
        /// `promptTokens` past the start. While it converts, it holds its tokens both in
        /// full precision and compressed. Working memory of the conversion itself is not
        /// included: variance normalization computes in float32 and needs more.
        ///
        /// - Parameters:
        ///   - tokens: The context length.
        ///   - promptTokens: The longest prompt prefilled in one generation. `nil`
        ///     assumes the whole context arrives as one prompt.
        public func peakBytes(tokens: Int, promptTokens: Int? = nil) -> Int {
            exactPeakBytes(tokens: tokens, promptTokens: promptTokens) ?? .max
        }

        /// Bytes the cache grows by for each token of context, once compressed.
        ///
        /// Layers that cap the context stop growing at their capacity.
        public var bytesPerToken: Int {
            layers.reduce(0) { $0 + $1.bytesPerToken }
        }

        /// The longest context whose cache fits in `bytes` while it grows, as
        /// ``peakBytes(tokens:promptTokens:)`` describes.
        ///
        /// Returns `nil` when every context fits because no layer grows without bound,
        /// and `0` when not even an empty cache fits.
        ///
        /// - Parameters:
        ///   - bytes: The memory budget for the cache.
        ///   - promptTokens: The longest prompt prefilled in one generation. `nil`
        ///     assumes the whole context arrives as one prompt.
        public func maxTokens(fittingIn bytes: Int, promptTokens: Int? = nil) -> Int? {
            func fits(_ tokens: Int) -> Bool {
                exactPeakBytes(tokens: tokens, promptTokens: promptTokens).map { $0 <= bytes }
                    ?? false
            }
            // Before and after compressing, an unbounded layer grows at least this fast.
            let growth = layers.filter { $0.capacity == nil }.reduce(0) {
                $0 + min($1.bytesPerToken, $1.uncompressedBytesPerToken)
            }
            var high: Int
            if growth > 0 {
                // Unbounded layers alone exceed `bytes` past this length.
                high = max(bytes, 0) / growth
            } else {
                // Past every capacity and compression start, the peak stops growing.
                let saturation =
                    layers.map {
                        max(
                            $0.capacity ?? 0, $0.compressionStart.map { min($0, .max - 1) + 1 } ?? 0
                        )
                    }
                    .max() ?? 0
                if fits(saturation) { return nil }
                high = saturation
            }

            var low = 0
            while low < high {
                let middle = low + (high - low) / 2 + (high - low) % 2
                if fits(middle) {
                    low = middle
                } else {
                    high = middle - 1
                }
            }
            return low
        }

        /// The cache after `tokens` tokens, or `nil` when it overflows `Int`. The layers
        /// for which `converting` is true also hold their full-precision copy.
        private func exactBytes(tokens: Int, converting: (Layer) -> Bool = { _ in false }) -> Int? {
            var total = 0
            for layer in layers {
                guard let bytes = layer.heldBytes(tokens: tokens, converting: converting(layer)),
                    total <= .max - bytes
                else { return nil }
                total += bytes
            }
            return total
        }

        /// ``peakBytes(tokens:promptTokens:)``, or `nil` when it overflows `Int`.
        ///
        /// Before a layer converts it holds no more than at its conversion, and after
        /// that it only grows, so the peak is at a conversion or at `tokens`. A layer
        /// past its start may still be converting until its latest conversion, so it
        /// counts both copies until then, as when one prompt crosses several starts.
        private func exactPeakBytes(tokens: Int, promptTokens: Int?) -> Int? {
            let tokens = max(tokens, 0)
            let prompt = max(promptTokens ?? tokens, 1)
            func conversion(_ start: Int) -> Int {
                start > tokens - prompt ? tokens : start + prompt
            }
            let lengths = Set(
                layers.compactMap(\.compressionStart).filter { tokens > $0 }.map(conversion)
                    + [tokens])
            var peak = 0
            for length in lengths {
                let bytes = exactBytes(tokens: length) { layer in
                    layer.compressionStart.map { $0 < length && length <= conversion($0) }
                        ?? false
                }
                guard let bytes else { return nil }
                peak = max(peak, bytes)
            }
            return peak
        }
    }
}

extension GenerationEstimator.Cache {
    /// Measure a drafter's private caches after synthetic writes have set their shapes.
    ///
    /// Drafter caches stay full precision: they do not follow the target's KV cache policy.
    /// `transientTokens` reserves the entries a draft block appends and trims each round.
    public init(probed cache: [KVCache], transientTokens: Int = 0) {
        self.init(
            layers: KVCacheTree.leaves(in: cache).map { leaf in
                let layer = leaf.estimatedLayer(compressed: nil)
                guard transientTokens > 0 else { return layer }
                return Layer(
                    path: layer.path, kind: layer.kind, strategy: layer.strategy,
                    bytesPerToken: layer.bytesPerToken,
                    fixedBytes: layer.fixedBytes + transientTokens * layer.bytesPerToken,
                    capacity: layer.capacity,
                    uncompressedBytesPerToken: layer.uncompressedBytesPerToken,
                    compressionStart: layer.compressionStart)
            })
    }

    /// Measure `cache` after a probe forward pass has written its shapes.
    ///
    /// Compressed layers are measured on synthetic keys and values written into
    /// `makeCache()`, so the model's own forward pass is never evaluated.
    init(
        probed cache: [KVCache],
        configuration: KVCacheConfiguration?,
        makeCache: () throws -> [KVCache]
    ) throws {
        let leaves = KVCacheTree.leaves(in: cache)
        let compressed =
            if let configuration, configuration.strategy.identifier != .fullPrecision {
                try Self.measureCompression(
                    leaves: leaves, configuration: configuration, makeCache: makeCache)
            } else {
                [[Int]: Measurement]()
            }
        // Cache policy skips auxiliary caches, but the ones that grow hold memory per token.
        let growing = KVCacheTree.leaves(in: cache, includingAuxiliary: true).compactMap {
            leaf -> Layer? in
            guard let growing = leaf.cache as? any GrowingAuxiliaryKVCache else { return nil }
            let growth = growing.estimatedGrowth
            var layer = Layer(
                path: leaf.path, kind: CacheLayerKind(cache: leaf.cache), strategy: nil,
                bytesPerToken: growth.bytesPerToken, fixedBytes: growth.fixedBytes,
                capacity: nil)
            layer.isAuxiliary = true
            return layer
        }
        self.init(
            layers: leaves.map { $0.estimatedLayer(compressed: compressed[$0.path]) } + growing)
    }

    struct Measurement {
        let strategy: KVCacheStrategyIdentifier?
        let bytesPerToken: Int
        let fixedBytes: Int
        let compressionStart: Int?
    }

    private struct Geometry: Hashable {
        let keyShape: [Int]
        let valueShape: [Int]
        let keyType: DType
        let valueType: DType
        let isProtected: Bool

        func keys(tokens: Int) -> MLXArray {
            sample(keyShape, keyType, tokens: tokens)
        }

        func values(tokens: Int) -> MLXArray {
            sample(valueShape, valueType, tokens: tokens)
        }

        private func sample(_ shape: [Int], _ type: DType, tokens: Int) -> MLXArray {
            var shape = shape
            shape[2] = tokens
            return MLXRandom.normal(shape, dtype: type, key: MLXRandom.key(0))
        }
    }

    /// Two token counts that are multiples of every allocation step and tile size.
    private static let sampleTokens = (256, 512)

    /// Write each distinct layer geometry at two lengths, apply the strategy as the
    /// decode loop does, and fit bytes per token from the difference.
    private static func measureCompression(
        leaves: [KVCacheLeaf],
        configuration: KVCacheConfiguration,
        makeCache: () throws -> [KVCache]
    ) throws -> [[Int]: Measurement] {
        let protectedPaths: Set<[Int]> =
            if case .turboQuant(let turbo) = configuration.strategy.storage {
                KVCacheTree.turboQuantProtectedPaths(
                    in: leaves,
                    keyBits: turbo.keyPrecision.bitWidth,
                    valueBits: turbo.valuePrecision.bitWidth)
            } else {
                []
            }

        var geometries = [[Int]: Geometry]()
        var representatives = [Geometry: [Int]]()
        for leaf in leaves {
            guard case .simple = leaf.kind else { continue }
            let state = leaf.cache.innerState()
            guard state.count == 2, state.allSatisfy({ $0.ndim == 4 }) else { continue }
            let geometry = Geometry(
                keyShape: state[0].shape, valueShape: state[1].shape,
                keyType: state[0].dtype, valueType: state[1].dtype,
                isProtected: protectedPaths.contains(leaf.path))
            geometries[leaf.path] = geometry
            if representatives[geometry] == nil {
                representatives[geometry] = leaf.path
            }
        }
        guard !representatives.isEmpty else { return [:] }

        struct Sample {
            let strategy: KVCacheStrategyIdentifier?
            let tokens: Int
            let bytes: Int
        }

        // Layers that start compressed never hold a full-precision copy.
        var startsCompressed = Set<[Int]>()

        func sample(tokens: Int) throws -> [[Int]: Sample] {
            var cache = try makeCache()
            for leaf in KVCacheTree.leaves(in: cache) {
                guard let geometry = geometries[leaf.path],
                    representatives[geometry] == leaf.path
                else { continue }
                let isFullPrecision = if case .simple = leaf.kind { true } else { false }
                if !isFullPrecision {
                    startsCompressed.insert(leaf.path)
                }
                _ = AttentionKVState.update(
                    keys: geometry.keys(tokens: tokens - 1),
                    values: geometry.values(tokens: tokens - 1), cache: leaf.cache)
            }
            applyKVCacheConfigurationFast(
                cache: &cache, configuration: configuration, compressionStart: 0)

            var samples = [[Int]: Sample]()
            for leaf in KVCacheTree.leaves(in: cache) {
                guard let geometry = geometries[leaf.path],
                    representatives[geometry] == leaf.path
                else { continue }
                var sampledTokens = tokens - 1
                // These caches compress on their first decode write. A cache that started
                // compressed takes it too, so its step-sized allocation is exactly full.
                if leaf.cache is any SharedAttentionKVCache
                    || startsCompressed.contains(leaf.path)
                {
                    _ = AttentionKVState.update(
                        keys: geometry.keys(tokens: 1), values: geometry.values(tokens: 1),
                        cache: leaf.cache)
                    sampledTokens += 1
                }
                samples[leaf.path] = Sample(
                    strategy: leaf.strategy, tokens: sampledTokens,
                    bytes: leaf.cache.innerState().reduce(0) { $0 + $1.nbytes })
            }
            return samples
        }

        let (shortTokens, longTokens) = sampleTokens
        let short = try sample(tokens: shortTokens)
        let long = try sample(tokens: longTokens)

        var measurements = [[Int]: Measurement]()
        for (path, geometry) in geometries {
            guard let representative = representatives[geometry],
                let short = short[representative], let long = long[representative],
                short.strategy != .fullPrecision
            else { continue }
            let span = long.tokens - short.tokens
            let bytesPerToken = (long.bytes - short.bytes + span - 1) / span
            measurements[path] = Measurement(
                strategy: short.strategy,
                bytesPerToken: bytesPerToken,
                fixedBytes: max(0, short.bytes - bytesPerToken * short.tokens),
                compressionStart: startsCompressed.contains(representative)
                    ? nil : configuration.strategy.compressionStart)
        }
        return measurements
    }
}

extension KVCacheLeaf {
    fileprivate var strategy: KVCacheStrategyIdentifier? {
        switch kind {
        case .simple, .rotating: .fullPrecision
        case .affine: .affine
        case .turboQuant: .turboQuant
        case .varianceNormalized: .varianceNormalized
        case .recurrent, .unsupported: nil
        }
    }

    fileprivate func estimatedLayer(compressed: GenerationEstimator.Cache.Measurement?)
        -> GenerationEstimator.Cache.Layer
    {
        let state = cache.innerState()
        let kind = CacheLayerKind(cache: cache)
        guard isAttentionCache else {
            return .init(
                path: path, kind: kind, strategy: nil, bytesPerToken: 0,
                fixedBytes: state.reduce(0) { $0 + $1.nbytes }, capacity: nil)
        }

        let capacity =
            if case .rotating(let rotating) = self.kind {
                rotating.maxSize.map { $0 + rotating.rewindCapacity }
            } else {
                cache.maxSize
            }
        // Attention caches store tokens on axis 2 of `[batch, heads, tokens, dim]`.
        let bytesPerToken = state.reduce(0) { total, array in
            array.ndim == 4 && array.dim(2) > 0 ? total + array.nbytes / array.dim(2) : total
        }
        if let compressed {
            return .init(
                path: path, kind: kind, strategy: compressed.strategy,
                bytesPerToken: compressed.bytesPerToken, fixedBytes: compressed.fixedBytes,
                capacity: capacity,
                uncompressedBytesPerToken: compressed.compressionStart == nil ? nil : bytesPerToken,
                compressionStart: compressed.compressionStart)
        }
        return .init(
            path: path, kind: kind, strategy: state.isEmpty ? nil : strategy,
            bytesPerToken: bytesPerToken, fixedBytes: 0, capacity: capacity)
    }
}
