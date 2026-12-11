import Foundation
import MLX
import MLXNN

/// One static-shaped piece of a hybrid model's single-token decode graph.
///
/// Full-attention cache writes split segments because the cache grows at every
/// token and cannot be mutated inside an MLX compiled function. Linear-layer
/// state is passed explicitly through the compiled function instead.
///
/// Routed experts that cannot be traced (see ``UntraceableModule``) split segments
/// the same way: a segment closes after the layer's router, the experts run
/// eagerly, and the next segment opens by finishing that layer's MoE block.
package struct CompiledDecodeSegment: Sendable, Equatable {
    /// Opens by finishing this layer's MoE block after its eager routed experts.
    package var expertsTailLayer: Int?
    package var attentionPostLayer: Int?
    /// When this layer closes the segment, its mixer runs here and the segment
    /// stops after its router.
    package var linearLayers: [Int]
    package var attentionPreLayer: Int?
    /// Closes after this layer's router; its routed experts run eagerly next.
    /// Either the last linear layer or `attentionPostLayer`.
    package var expertsHeadLayer: Int?

    package init(
        expertsTailLayer: Int? = nil,
        attentionPostLayer: Int? = nil,
        linearLayers: [Int] = [],
        attentionPreLayer: Int? = nil,
        expertsHeadLayer: Int? = nil
    ) {
        self.expertsTailLayer = expertsTailLayer
        self.attentionPostLayer = attentionPostLayer
        self.linearLayers = linearLayers
        self.attentionPreLayer = attentionPreLayer
        self.expertsHeadLayer = expertsHeadLayer
    }

    /// First linear-state input, after the hidden state and an optional
    /// `[attention, gate]` or `[expertsInput, routedOutput]` pair.
    package var stateInputOffset: Int {
        attentionPostLayer == nil && expertsTailLayer == nil ? 1 : 3
    }

    /// First closing output after the hidden state and two updated state
    /// tensors per linear layer: `[queries, gate, keys, values]` before a KV
    /// write, or `[expertsInput, indices, scores]` before eager routed experts.
    package var attentionOutputOffset: Int { 1 + 2 * linearLayers.count }

    /// Every decoder layer this segment runs, in order. The weights of these
    /// layers are the compile state of the segment's trace.
    package var layerIndices: [Int] {
        (expertsTailLayer.map { [$0] } ?? []) + (attentionPostLayer.map { [$0] } ?? [])
            + linearLayers + (attentionPreLayer.map { [$0] } ?? [])
    }

    /// Build the maximal segments separated by full-attention cache writes and,
    /// where `eagerExperts` is true, by that layer's eager routed experts.
    package static func schedule(linearLayers: [Bool], eagerExperts: [Bool]? = nil) -> [Self] {
        let eagerExperts = eagerExperts ?? Array(repeating: false, count: linearLayers.count)
        precondition(eagerExperts.count == linearLayers.count)
        var segments: [Self] = []
        var current = Self()
        func closeAtExperts(of index: Int) {
            current.expertsHeadLayer = index
            segments.append(current)
            current = Self(expertsTailLayer: index)
        }
        for (index, isLinear) in linearLayers.enumerated() {
            if isLinear {
                current.linearLayers.append(index)
            } else {
                current.attentionPreLayer = index
                segments.append(current)
                current = Self(attentionPostLayer: index)
            }
            if eagerExperts[index] { closeAtExperts(of: index) }
        }
        segments.append(current)
        return segments
    }
}

/// Lazily compiles and retains one `CompiledTrace` per decode segment.
///
/// Models create this with their schedule; compilation stays lazy because
/// weights load after initialization. Each segment declares the modules its
/// body reads, so the trace sees current weights rather than the ones it was
/// first traced with.
package final class CompiledDecodeSegmentCache<Owner: Module>: CompiledTraceInvalidating {

    /// Runs segment `index` over the flat argument list.
    package typealias Body = @Sendable (Owner, Int, [MLXArray]) -> [MLXArray]

    /// Returns the modules whose weights segment `index` reads: the layers in
    /// `layerIndices`, plus anything else the body touches such as the
    /// embedding or the final norm.
    package typealias StateProvider = @Sendable (Owner, Int) -> [Module]

    private let state: StateProvider
    private let body: Body
    private let lock = NSLock()
    private var traces: [CompiledTrace<Owner>]

    package init(count: Int, state: @escaping StateProvider, body: @escaping Body) {
        self.state = state
        self.body = body
        self.traces = Self.makeTraces(count: count, state: state, body: body)
    }

    private static func makeTraces(
        count: Int, state: @escaping StateProvider, body: @escaping Body
    ) -> [CompiledTrace<Owner>] {
        precondition(count > 0, "compiled decode requires at least one segment")
        return (0 ..< count).map { index in
            CompiledTrace<Owner>(
                state: { state($0, index) },
                body: { owner, arguments in body(owner, index, arguments) })
        }
    }

    /// Replaces every trace with `count` fresh ones for a rebuilt schedule.
    /// The cache object stays the same, so `invalidateCompiledTraces()`, which
    /// finds it by reflection, keeps reaching it.
    package func reset(count: Int) {
        let traces = Self.makeTraces(count: count, state: state, body: body)
        lock.withLock { self.traces = traces }
    }

    package var compiledCount: Int {
        lock.withLock { traces }.filter(\.isCompiled).count
    }

    package func callAsFunction(
        _ owner: Owner, at index: Int, _ arguments: [MLXArray]
    ) -> [MLXArray] {
        lock.withLock { traces[index] }(owner, arguments)
    }

    /// Drops every segment trace. See `CompiledTrace.invalidate()`.
    package func invalidate() {
        lock.withLock { traces }.forEach { $0.invalidate() }
    }
}

/// Compiled segments for a short multi-token step that also returns a
/// recurrent checkpoint (MTP verification): one `CompiledDecodeSegmentCache`
/// per checkpoint column, because the column is a constant of the traced
/// body. MLX retraces each one per input shape.
package final class CompiledVerifySegmentCaches<Owner: Module>: CompiledTraceInvalidating {

    /// Runs segment `index` with the checkpoint after `checkpointAfter`
    /// columns over the flat argument list.
    package typealias Body = @Sendable (Owner, Int, Int, [MLXArray]) -> [MLXArray]

    private var count: Int
    private let state: CompiledDecodeSegmentCache<Owner>.StateProvider
    private let body: Body
    private let lock = NSLock()
    private var caches: [Int: CompiledDecodeSegmentCache<Owner>] = [:]

    package init(
        count: Int, state: @escaping CompiledDecodeSegmentCache<Owner>.StateProvider,
        body: @escaping Body
    ) {
        self.count = count
        self.state = state
        self.body = body
    }

    package var compiledCount: Int {
        lock.withLock { caches.values.reduce(0) { $0 + $1.compiledCount } }
    }

    package func callAsFunction(
        _ owner: Owner, at index: Int, checkpointAfter: Int, _ arguments: [MLXArray]
    ) -> [MLXArray] {
        let cache = lock.withLock {
            if let existing = caches[checkpointAfter] { return existing }
            let body = self.body
            let created = CompiledDecodeSegmentCache<Owner>(
                count: count, state: state,
                body: { owner, index, arguments in
                    body(owner, index, checkpointAfter, arguments)
                })
            caches[checkpointAfter] = created
            return created
        }
        return cache(owner, at: index, arguments)
    }

    /// Drops every cache for a rebuilt schedule of `count` segments.
    package func reset(count: Int) {
        lock.withLock {
            self.count = count
            caches = [:]
        }
    }

    /// Drops every segment trace. See `CompiledTrace.invalidate()`.
    package func invalidate() {
        lock.withLock { caches.values.forEach { $0.invalidate() } }
    }
}
