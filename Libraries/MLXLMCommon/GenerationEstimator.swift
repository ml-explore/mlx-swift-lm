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
        self.decode = Decode(layers: cache.layers)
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
    /// read.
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
    /// and the ``KVCacheConfiguration`` strategy and its compression start are
    /// accounted for. Only the cache is estimated: the activations of a prefill step
    /// and the model's weights are not.
    ///
    /// A compressed cache stores tokens in full precision until it holds more than
    /// its compression start. Generation compresses it after the prefill or decode
    /// step that crosses the start. With
    /// ``PrefillParameters/CacheCompression/whilePrefilling``, an affine cache instead
    /// stops a text prompt right after the start to compress. While a layer converts
    /// it holds both copies; ``peakBytes(tokens:promptTokens:)`` includes that moment.
    ///
    /// A ``ChatSession`` also keeps copies of some layers at prompt checkpoints;
    /// ``checkpointBytes(tokens:)`` estimates one of them.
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

            /// Bytes each retained token adds in full precision: before the layer compresses,
            /// and past the last complete tile of a variance-normalized layer. Equal to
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

            /// What a prompt checkpoint copies from the layer.
            public let checkpoint: Checkpoint

            /// What a prompt checkpoint copies from a layer.
            ///
            /// A ``ChatSession`` checkpoints a conversation's prompt, so a later prompt that
            /// rewrites what followed resumes there instead of prefilling from the start.
            /// A layer that can trim back to the checkpoint copies nothing.
            public enum Checkpoint: Sendable, Hashable {
                /// Nothing: the layer trims back to the checkpoint.
                case trims
                /// The tokens the layer retains and its fixed bytes, as a sliding window,
                /// recurrent state, or a requested capacity once the live cache evicts.
                case copiesRetained
                /// The tokens past the last complete tile, which the layer has not
                /// compressed yet, as a variance-normalized layer.
                case copiesIncompleteTile(tileSize: Int)
            }

            public init(
                path: [Int],
                kind: CacheLayerKind,
                strategy: KVCacheStrategyIdentifier?,
                bytesPerToken: Int,
                fixedBytes: Int,
                capacity: Int?,
                uncompressedBytesPerToken: Int? = nil,
                compressionStart: Int? = nil,
                checkpoint: Checkpoint = .trims
            ) {
                self.path = path
                self.kind = kind
                self.strategy = strategy
                self.bytesPerToken = bytesPerToken
                self.uncompressedBytesPerToken = uncompressedBytesPerToken ?? bytesPerToken
                self.compressionStart = compressionStart
                self.fixedBytes = fixedBytes
                self.capacity = capacity
                self.checkpoint = checkpoint
            }

            /// Bytes the layer holds after `tokens` tokens, once generation has
            /// compressed it.
            public func bytes(tokens: Int) -> Int {
                heldBytes(tokens: tokens) ?? .max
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
                return heldBytes(tokens: attended) ?? .max
            }

            /// The most bytes a prompt checkpoint taken at up to `tokens` tokens copies
            /// from the layer.
            ///
            /// A requested capacity copies a checkpoint once the live cache evicts, which
            /// this counts from the start.
            public func checkpointBytes(tokens: Int) -> Int {
                exactCheckpointBytes(tokens: tokens) ?? .max
            }

            fileprivate func exactCheckpointBytes(tokens: Int) -> Int? {
                switch checkpoint {
                case .trims:
                    return 0
                case .copiesRetained:
                    return heldBytes(tokens: tokens)
                case .copiesIncompleteTile(let tileSize):
                    // A layer that started compressed has no start to cross.
                    if let compressionStart, tokens <= compressionStart { return 0 }
                    return uncompressedBytes(tokens: min(tokens, tileSize - 1))
                }
            }

            /// Bytes held after `tokens` tokens, or `nil` when they overflow `Int`.
            fileprivate func heldBytes(tokens: Int) -> Int? {
                if let compressionStart, tokens <= compressionStart {
                    return uncompressedBytes(tokens: tokens)
                }
                return compressedBytes(tokens: tokens)
            }

            /// Bytes of `tokens` tokens once compressed, or `nil` when they overflow `Int`.
            fileprivate func compressedBytes(tokens: Int) -> Int? {
                bytes(tokens: tokens, perToken: bytesPerToken, fixed: fixedBytes)
            }

            /// Bytes of `tokens` tokens in full precision, or `nil` when they overflow `Int`.
            fileprivate func uncompressedBytes(tokens: Int) -> Int? {
                bytes(tokens: tokens, perToken: uncompressedBytesPerToken, fixed: 0)
            }

            private func bytes(tokens: Int, perToken: Int, fixed: Int) -> Int? {
                let retained = min(max(tokens, 0), capacity ?? .max)
                let (product, overflow) = perToken.multipliedReportingOverflow(by: retained)
                guard !overflow, product <= .max - fixed else { return nil }
                return product + fixed
            }
        }

        public let layers: [Layer]

        /// When a prompt that crosses a compression start compresses. Only an affine cache
        /// compresses while prefilling.
        public let prefillCompression: PrefillParameters.CacheCompression

        /// Combine layers, for example a target model's and its drafter's.
        public init(
            layers: [Layer],
            prefillCompression: PrefillParameters.CacheCompression = .afterPrefill
        ) {
            self.layers = layers
            self.prefillCompression = prefillCompression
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
        /// `promptTokens` past the start. Layers convert one at a time: the converting
        /// layer holds its tokens both in full precision and compressed, the layers
        /// before it hold them compressed, and the layers after it in full precision.
        /// The working memory of converting one layer is not included: variance
        /// normalization computes in float32 and needs more.
        ///
        /// - Parameters:
        ///   - tokens: The context length.
        ///   - promptTokens: The most tokens written in one prefill before the cache
        ///     can compress. `nil` assumes one token when the cache compresses
        ///     ``PrefillParameters/CacheCompression/whilePrefilling``, because a text
        ///     prompt stops right after the start, and the whole context otherwise. A
        ///     prompt with media is written whole, so pass its length.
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
        ///   - promptTokens: The most tokens written in one prefill before the cache
        ///     can compress, as in ``peakBytes(tokens:promptTokens:)``.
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

        /// The most bytes one prompt checkpoint taken at up to `tokens` tokens copies.
        ///
        /// A ``ChatSession`` keeps up to three checkpoints: after the instructions and
        /// tools, before the reply to the last user message, and before the reply to the
        /// last tool results. Each is taken within the conversation, so three times this
        /// at the conversation's length bounds them. A cache whose layers all trim keeps
        /// none.
        public func checkpointBytes(tokens: Int) -> Int {
            var total = 0
            for layer in layers {
                guard let bytes = layer.exactCheckpointBytes(tokens: tokens),
                    let sum = adding(total, bytes)
                else { return .max }
                total = sum
            }
            return total
        }

        /// The cache after `tokens` tokens, or `nil` when it overflows `Int`.
        ///
        /// The layers for which `converting` is true are past their compression start
        /// and may still be converting. They convert one at a time, in order.
        private func exactBytes(tokens: Int, converting: (Layer) -> Bool = { _ in false }) -> Int? {
            var held = 0
            var conversions = [(compressed: Int, uncompressed: Int)]()
            for layer in layers {
                if converting(layer) {
                    guard let compressed = layer.compressedBytes(tokens: tokens),
                        let uncompressed = layer.uncompressedBytes(tokens: tokens)
                    else { return nil }
                    conversions.append((compressed, uncompressed))
                } else {
                    guard let bytes = layer.heldBytes(tokens: tokens),
                        let sum = adding(held, bytes)
                    else { return nil }
                    held = sum
                }
            }
            // Each converting layer adds its compressed copy, then frees its full-precision one.
            for conversion in conversions {
                guard let sum = adding(held, conversion.uncompressed) else { return nil }
                held = sum
            }
            var peak = held
            for conversion in conversions {
                guard let converting = adding(held, conversion.compressed) else { return nil }
                peak = max(peak, converting)
                held = converting - conversion.uncompressed
            }
            return peak
        }

        private func adding(_ a: Int, _ b: Int) -> Int? {
            let (sum, overflow) = a.addingReportingOverflow(b)
            return overflow ? nil : sum
        }

        /// ``peakBytes(tokens:promptTokens:)``, or `nil` when it overflows `Int`.
        ///
        /// Before a layer converts it holds no more than at its conversion, and after
        /// that it only grows, so the peak is at a conversion or at `tokens`. A layer
        /// past its start may still be converting until its latest conversion, as when
        /// one prompt crosses several starts.
        private func exactPeakBytes(tokens: Int, promptTokens: Int?) -> Int? {
            let tokens = max(tokens, 0)
            let prompt = max(
                promptTokens ?? (prefillCompression == .whilePrefilling ? 1 : tokens), 1)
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
    /// Measure `cache` after a probe forward pass has written its shapes.
    ///
    /// Compressed layers are measured on synthetic keys and values written into
    /// `makeCache()`, so the model's own forward pass is never evaluated.
    init(
        probed cache: [KVCache],
        configuration: KVCacheConfiguration?,
        prefillCompression: PrefillParameters.CacheCompression,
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
        let tileSize: Int? =
            if case .varianceNormalized(let varn) = configuration?.strategy.storage {
                varn.tileSize
            } else {
                nil
            }
        self.init(
            layers: leaves.map {
                $0.estimatedLayer(compressed: compressed[$0.path], tileSize: tileSize)
            },
            prefillCompression: configuration?.strategy.identifier == .affine
                ? prefillCompression : .afterPrefill)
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

    fileprivate func estimatedLayer(
        compressed: GenerationEstimator.Cache.Measurement?, tileSize: Int?
    ) -> GenerationEstimator.Cache.Layer {
        let state = cache.innerState()
        let kind = CacheLayerKind(cache: cache)
        guard isAttentionCache else {
            return .init(
                path: path, kind: kind, strategy: nil, bytesPerToken: 0,
                fixedBytes: state.reduce(0) { $0 + $1.nbytes }, capacity: nil,
                checkpoint: .copiesRetained)
        }
        let checkpoint: GenerationEstimator.Cache.Layer.Checkpoint =
            if let tileSize, compressed?.strategy == .varianceNormalized {
                .copiesIncompleteTile(tileSize: tileSize)
            } else {
                switch checkpointStrategy {
                case .copy, .deferredCopy: .copiesRetained
                // A cache that cannot checkpoint keeps none, so counting the rest overestimates.
                case .trim, .varianceNormalized, .unsupported: .trims
                }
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
                capacity: capacity, uncompressedBytesPerToken: bytesPerToken,
                compressionStart: compressed.compressionStart, checkpoint: checkpoint)
        }
        return .init(
            path: path, kind: kind, strategy: state.isEmpty ? nil : strategy,
            bytesPerToken: bytesPerToken, fixedBytes: 0, capacity: capacity,
            checkpoint: checkpoint)
    }
}
