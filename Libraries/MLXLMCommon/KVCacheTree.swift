// Copyright © 2026 Apple Inc.

/// A classified leaf in a potentially nested cache topology.
struct KVCacheLeaf {
    enum CheckpointStrategy: Equatable {
        case trim, copy, deferredCopy, varianceNormalized, unsupported
    }

    enum Kind {
        case recurrent
        case rotating(RotatingKVCache)
        /// Reference sliding window (``RingSlidingKVCache``): an architecture-defined
        /// window like a model-native rotating cache, but with the prefix retained.
        case ringSliding
        case simple(KVCacheSimple)
        case affine(QuantizedKVCache)
        case turboQuant(TurboQuantKVCache)
        case varianceNormalized(VarianceNormalizedKVCache)
        case unsupported
    }

    let path: [Int]
    let cache: KVCache

    var kind: Kind {
        switch cache {
        case is MambaCache, is ArraysCache: .recurrent
        case let cache as RotatingKVCache: .rotating(cache)
        case is RingSlidingKVCache: .ringSliding
        case let cache as TurboQuantKVCache: .turboQuant(cache)
        case let cache as VarianceNormalizedKVCache: .varianceNormalized(cache)
        case let cache as QuantizedKVCache: .affine(cache)
        case let cache as KVCacheSimple: .simple(cache)
        default: .unsupported
        }
    }

    var isAttentionCache: Bool {
        if case .recurrent = kind { return false }
        return true
    }

    var checkpointStrategy: CheckpointStrategy {
        switch kind {
        case .recurrent: .copy
        // A requested capacity can hold the whole context, so it is copied only when it evicts.
        case .rotating(let cache):
            cache.capacityOrigin == .requested && cache.evictedTokenCount == 0
                ? .deferredCopy : .copy
        // Once its ring wraps it cannot trim, so it is copied.
        case .ringSliding: .copy
        case .varianceNormalized: .varianceNormalized
        case .simple where cache is ChunkedKVCache: .unsupported
        case .simple, .affine, .turboQuant: .trim
        case .unsupported:
            cache is any AuxiliaryKVCache && cache.isTrimmable ? .trim : .unsupported
        }
    }

    var isCompressed: Bool {
        switch kind {
        case .affine, .turboQuant, .varianceNormalized: true
        default: false
        }
    }

    /// Whether this leaf participates in TurboQuant boundary protection.
    ///
    /// The ranking must remain stable as simple caches are replaced by their
    /// affine or TurboQuant representations. Rotating, ring-sliding, and
    /// unsupported caches are excluded because TurboQuant cannot rewrite them;
    /// including them would shift protection away from the first and last
    /// eligible layers in mixed cache topologies.
    var participatesInTurboQuantBoundaryProtection: Bool {
        switch kind {
        case .simple(let simple): !(simple is DirectAttentionKVCache)
        case .affine, .turboQuant: true
        case .recurrent, .rotating, .ringSliding, .varianceNormalized, .unsupported: false
        }
    }

    /// Whether this leaf can satisfy a compression strategy. `nil` identifies
    /// state that is not an attention cache and does not participate.
    func supports(
        _ configuration: KVCacheConfiguration,
        protectedPaths: Set<[Int]>
    ) -> Bool? {
        let strategy = configuration.strategy.identifier
        switch kind {
        case .recurrent:
            return nil
        case .rotating, .ringSliding, .unsupported:
            return strategy == .fullPrecision
        case .simple(let simple):
            let state = simple.innerState()
            switch configuration.strategy.storage {
            case .fullPrecision:
                return true
            case .affine(let affine):
                guard state.count >= 2 else { return true }
                return resolvedKVQuantizationGroupSize(
                    requested: affine.groupSize,
                    keyHeadDim: state[0].dim(3),
                    valueHeadDim: state[1].dim(3)) != nil
            case .turboQuant where simple is DirectAttentionKVCache,
                .varianceNormalized where simple is DirectAttentionKVCache:
                return false
            case .turboQuant(let turbo):
                guard protectedPaths.contains(path) || turbo.keyPrecision == .affineEightBit
                else { return true }
                guard state.count >= 2 else { return true }
                return resolvedKVQuantizationGroupSize(
                    requested: 64,
                    keyHeadDim: state[0].dim(3),
                    valueHeadDim: state[1].dim(3)) != nil
            case .varianceNormalized(let varn):
                guard state.count >= 2 else { return true }
                return supportsVarianceNormalizedKVCache(
                    keyHeadDim: state[0].dim(3),
                    valueHeadDim: state[1].dim(3),
                    tileSize: varn.tileSize)
            }
        case .affine:
            return strategy == .affine
                || (strategy == .turboQuant && protectedPaths.contains(path))
        case .turboQuant:
            return strategy == .turboQuant
        case .varianceNormalized:
            return strategy == .varianceNormalized
        }
    }
}

/// The sole traversal and mutation boundary for nested cache topologies.
enum KVCacheTree {
    static func leaves(in cache: [KVCache], includingAuxiliary: Bool = false) -> [KVCacheLeaf] {
        var leaves = [KVCacheLeaf]()
        for (index, entry) in cache.enumerated() {
            appendLeaves(
                from: entry, path: [index], includingAuxiliary: includingAuxiliary, to: &leaves)
        }
        return leaves
    }

    static func rewrite(
        _ cache: inout [KVCache],
        includingAuxiliary: Bool = false,
        using transform: (KVCacheLeaf) -> KVCache
    ) {
        for index in cache.indices {
            if let list = cache[index] as? CacheList {
                list.rewriteLeaves(
                    path: [index], includingAuxiliary: includingAuxiliary, using: transform)
            } else if includingAuxiliary || !(cache[index] is any AuxiliaryKVCache) {
                let leaf = KVCacheLeaf(path: [index], cache: cache[index])
                cache[index] = transform(leaf)
            }
        }
    }

    static func turboQuantProtectedPaths(
        in leaves: [KVCacheLeaf],
        keyBits: Int,
        valueBits: Int
    ) -> Set<[Int]> {
        let fragile = (keyBits > 0 && keyBits < 8) || valueBits <= 2
        guard fragile else { return [] }

        let eligiblePaths =
            leaves
            .filter(\.participatesInTurboQuantBoundaryProtection)
            .map(\.path)
        let boundaryCount = min(2, eligiblePaths.count / 2)
        guard boundaryCount > 0 else { return [] }
        return Set(eligiblePaths.prefix(boundaryCount))
            .union(eligiblePaths.suffix(boundaryCount))
    }

    private static func appendLeaves(
        from cache: KVCache,
        path: [Int],
        includingAuxiliary: Bool,
        to leaves: inout [KVCacheLeaf]
    ) {
        if let list = cache as? CacheList {
            for (index, child) in list.children.enumerated() {
                appendLeaves(
                    from: child, path: path + [index], includingAuxiliary: includingAuxiliary,
                    to: &leaves)
            }
        } else if includingAuxiliary || !(cache is any AuxiliaryKVCache) {
            leaves.append(KVCacheLeaf(path: path, cache: cache))
        }
    }
}
