// Copyright © 2026 Apple Inc.

import Foundation
import MLX

// MARK: - Stage

/// This process's part of a model whose layers are split across the processes of a
/// distributed group.
///
/// Pipeline parallelism runs a model that is too large for one machine across several. It
/// follows `pipeline(group, split)` in Python mlx-lm:
///
/// - Every rank holds the token embedding, the final norm and the output head, and a
///   contiguous range of the layers. The last rank runs the first layers and rank 0 runs the
///   last ones.
/// - In each forward pass rank `r` receives the hidden states from rank `r + 1`, runs its
///   layers and sends the result to rank `r - 1`. Every rank then receives the output of
///   rank 0, so every rank computes the same logits.
///
/// Every rank runs the same generation with the same input and parameters.
public struct PipelineStage: Sendable {
    /// This process's rank in the group.
    public let rank: Int

    /// The number of processes in the group.
    public let size: Int

    /// The number of layers in the whole model.
    public let layerCount: Int

    /// The layers this rank runs, numbered as in the whole model.
    public let layers: Range<Int>

    let transport: (any PipelineTransport)?

    /// This process's stage in `group`.
    ///
    /// - Parameters:
    ///   - group: the processes that share the model
    ///   - layerCount: the number of layers in the model
    ///   - split: the number of layers of each rank, in rank order. `nil` splits the layers
    ///     evenly.
    public init(group: MLXDistributed.Group, layerCount: Int, split: [Int]? = nil) throws {
        try self.init(
            rank: group.rank, size: group.size, layerCount: layerCount, split: split,
            transport: group)
    }

    init(
        rank: Int, size: Int, layerCount: Int, split: [Int]? = nil,
        transport: (any PipelineTransport)?
    ) throws {
        self.layers = try Self.layers(
            rank: rank, size: size, layerCount: layerCount, split: split)
        self.rank = rank
        self.size = size
        self.layerCount = layerCount
        self.transport = transport
    }

    /// The layers of `rank` when `layerCount` layers are split across `size` ranks.
    ///
    /// Rank `r` runs `split[r]` layers, which follow the layers of ranks `r + 1 ..< size`.
    /// Without `split` the layers are split evenly, and the lower ranks run one more layer when
    /// the count does not divide evenly.
    public static func layers(rank: Int, size: Int, layerCount: Int, split: [Int]? = nil) throws
        -> Range<Int>
    {
        guard (0 ..< size).contains(rank) else {
            throw PipelineError.invalidSplit("Rank \(rank) is not in a group of \(size).")
        }
        let split =
            split
            ?? (0 ..< size).map { layerCount / size + ($0 < layerCount % size ? 1 : 0) }
        guard split.count == size else {
            throw PipelineError.invalidSplit(
                "The split has \(split.count) entries for a group of \(size).")
        }
        guard split.allSatisfy({ $0 > 0 }), split.reduce(0, +) == layerCount else {
            throw PipelineError.invalidSplit(
                "The split \(split) must be positive and sum to \(layerCount) layers.")
        }
        let start = split[(rank + 1)...].reduce(0, +)
        return start ..< start + split[rank]
    }

    /// The input of this rank's layers: the hidden states from rank + 1, or `h` on the last
    /// rank, which runs the first layers.
    ///
    /// The hidden states are received and evaluated on the CPU before this returns so GPU
    /// command buffers never wait on another process past the Metal timeout. Because of that
    /// evaluation, `compile` and `grad` do not work across a pipelined forward pass.
    /// See ``send(_:gather:)``.
    ///
    /// - Parameter h: the output of the token embedding, which gives the shape and type
    public func receive(like h: MLXArray) -> MLXArray {
        guard let transport, rank < size - 1 else { return h }
        return received(transport.receive(like: h, from: rank + 1))
    }

    /// Sends the output of this rank's layers to rank - 1, and when `gather` is true returns
    /// rank 0's output on every rank.
    ///
    /// Pass `gather: false` when logits are discarded (such as prompt prefill chunks) or
    /// before trimming hidden states and calling ``gather(_:)``.
    public func send(_ h: MLXArray, gather: Bool = true) -> MLXArray {
        guard let transport, size > 1 else { return h }
        let h = rank > 0 ? transport.send(h, to: rank - 1) : h
        guard gather else {
            if rank > 0 { eval(h) }
            return h
        }
        return self.gather(h)
    }

    /// Gathers rank 0's hidden states to every rank and evaluates the result on the CPU.
    public func gather(_ h: MLXArray) -> MLXArray {
        guard let transport, size > 1 else { return h }
        // rank 0's rows come first
        return received(transport.allGather(h)[0 ..< h.dim(0)])
    }

    /// Shares rank 0's random seed across all ranks when sampling with no explicit seed.
    package func broadcastSeed() -> UInt64 {
        let local = UInt64.random(in: .min ... .max)
        guard let transport, size > 1 else { return local }
        let parts = MLXArray([
            Int32(bitPattern: UInt32(truncatingIfNeeded: local)),
            Int32(bitPattern: UInt32(truncatingIfNeeded: local >> 32)),
        ])
        let gathered = received(transport.allGather(parts)).asArray(Int32.self)
        let low = UInt64(UInt32(bitPattern: gathered[0]))
        let high = UInt64(UInt32(bitPattern: gathered[1]))
        return low | (high << 32)
    }

    /// Element-wise minimum of `values` across every rank.
    package func allMin(_ values: [Int32]) -> [Int32] {
        guard let transport, size > 1, !values.isEmpty else { return values }
        return received(transport.allMin(MLXArray(values))).asArray(Int32.self)
    }

    /// Element-wise maximum of `values` across every rank.
    package func allMax(_ values: [Int32]) -> [Int32] {
        guard let transport, size > 1, !values.isEmpty else { return values }
        return received(transport.allMax(MLXArray(values))).asArray(Int32.self)
    }

    /// True only when `value` is true on every rank.
    package func allTrue(_ value: Bool) -> Bool {
        allMin([value ? 1 : 0])[0] != 0
    }

    /// True when `value` is true on any rank.
    package func allAny(_ value: Bool) -> Bool {
        allMax([value ? 1 : 0])[0] != 0
    }

    private func received(_ x: MLXArray) -> MLXArray {
        eval(x)
        return x
    }
}

/// How the stages of a pipeline pass hidden states and small coordination scalars.
protocol PipelineTransport: Sendable {
    func receive(like x: MLXArray, from rank: Int) -> MLXArray
    func send(_ x: MLXArray, to rank: Int) -> MLXArray
    func allGather(_ x: MLXArray) -> MLXArray
    func allMin(_ x: MLXArray) -> MLXArray
    func allMax(_ x: MLXArray) -> MLXArray
}

extension MLXDistributed.Group: PipelineTransport {
    func receive(like x: MLXArray, from rank: Int) -> MLXArray {
        MLXDistributed.recvLike(x, from: rank, group: self)
    }

    func send(_ x: MLXArray, to rank: Int) -> MLXArray {
        MLXDistributed.send(x, to: rank, group: self)
    }

    func allGather(_ x: MLXArray) -> MLXArray {
        MLXDistributed.allGather(x, group: self)
    }

    func allMin(_ x: MLXArray) -> MLXArray {
        MLXDistributed.allMin(x, group: self)
    }

    func allMax(_ x: MLXArray) -> MLXArray {
        MLXDistributed.allMax(x, group: self)
    }
}

// MARK: - Errors

/// An error splitting or running a model across the processes of a group.
public enum PipelineError: LocalizedError, Equatable {
    /// The model type does not support pipeline parallelism.
    case unsupportedModel(String)

    /// The layers cannot be split as requested.
    case invalidSplit(String)

    /// The requested operation is not supported on a pipeline-parallel model.
    case unsupportedOperation(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedModel(let modelType):
            "The model type '\(modelType)' does not support pipeline parallelism."
        case .invalidSplit(let message):
            message
        case .unsupportedOperation(let message):
            message
        }
    }
}

// MARK: - Checkpoints

extension PipelineStage {

    /// The checkpoint namespaces of the layers that other ranks run, for a model whose layers
    /// are under `layerNamespace`, e.g. `model.layers`.
    public func excludedNamespaces(layerNamespace: String) -> [String] {
        (0 ..< layerCount)
            .filter { !layers.contains($0) }
            .map { "\(layerNamespace).\($0)" }
    }

    /// Numbers this rank's layers under `layerNamespace` from 0, as this part of the model
    /// holds them, and drops the layers of other ranks.
    public func localLayers(_ checkpoint: ModelCheckpoint, layerNamespace: String) throws
        -> ModelCheckpoint
    {
        try checkpoint.mapNames { name in
            guard let relative = CheckpointNameMapping.relativeName(name, in: layerNamespace),
                let dot = relative.firstIndex(of: "."),
                let index = Int(relative[..<dot])
            else {
                return name
            }
            guard layers.contains(index) else { return nil }
            return "\(layerNamespace).\(index - layers.lowerBound)\(relative[dot...])"
        }
    }
}

// MARK: - Models

/// A language model that may hold one stage of a distributed pipeline.
///
/// Stages are injected at construction time (see ``ModelPipeliner``) so models are never
/// mutated after loading.
public protocol PipelineParallelModel: LanguageModel {
    /// This process's stage, or `nil` when the model runs whole.
    var pipelineStage: PipelineStage? { get }

    /// Populates `cache` for `input` without gathering hidden states or projecting logits.
    func prefillStep(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput.State?

    /// Populates `cache` shapes locally without communicating with other ranks.
    ///
    /// Used by ``LanguageModel/estimator(parameters:)`` so a single rank can measure its own
    /// cache memory without stalling on peers.
    func probeCache(_ input: LMInput.Text, cache: [KVCache]?)
}

extension PipelineParallelModel {
    public func prefillStep(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput.State? {
        callAsFunction(input, cache: cache, state: state).state
    }

    public func probeCache(_ input: LMInput.Text, cache: [KVCache]?) {
        _ = callAsFunction(input, cache: cache, state: nil)
    }
}

/// Builds one stage of a model for pipeline parallelism from its configuration.
///
/// Registering a pipeliner alongside a model's creator keeps pipeline construction separate
/// from the model type, so the model is built directly with an immutable ``PipelineStage``
/// during loading rather than mutated afterward.
public struct ModelPipeliner<T>: Sendable {
    private let create: @Sendable (Data, PipelineConfiguration) throws -> T

    public init(create: @escaping @Sendable (Data, PipelineConfiguration) throws -> T) {
        self.create = create
    }

    /// Decodes `configuration`, splits its layers according to `pipeline`, and returns this
    /// rank's stage of the model.
    public func createModel(configuration: Data, pipeline: PipelineConfiguration) throws -> T {
        try create(configuration, pipeline)
    }
}

// MARK: - Loading

/// Configuration for loading a model split across the processes of a distributed group.
public struct PipelineConfiguration: Sendable {
    /// This process's rank in the group.
    public let rank: Int

    /// The number of processes in the group.
    public let size: Int

    /// The number of layers of each rank in rank order, or `nil` for an even split.
    public let split: [Int]?

    let transport: (any PipelineTransport)?
    package let group: MLXDistributed.Group?

    /// Creates a pipeline configuration from a distributed group and optional layer split.
    public init(group: MLXDistributed.Group, split: [Int]? = nil) throws {
        self.rank = try group.rank
        self.size = try group.size
        self.split = split
        self.transport = group
        self.group = group
    }

    init(rank: Int, size: Int, split: [Int]? = nil, transport: (any PipelineTransport)? = nil) {
        self.rank = rank
        self.size = size
        self.split = split
        self.transport = transport
        self.group = nil
    }

    /// Computes this rank's stage for a model with `layerCount` layers.
    public func stage(layerCount: Int) throws -> PipelineStage {
        try PipelineStage(
            rank: rank, size: size, layerCount: layerCount, split: split, transport: transport)
    }

    /// Waits until every rank gets here, like mlx-lm after a sharded load.
    package func synchronize() throws {
        guard let group, size > 1 else { return }
        try withError {
            try checkedEval(MLXDistributed.allSum(MLXArray(Int32(1)), group: group))
        }
    }
}

/// The weight files of `modelDirectory` that hold tensors outside `excludedNamespaces`,
/// or `nil` when the directory has no `model.safetensors.index.json`.
package func pipelineWeightFiles(in modelDirectory: URL, excludedNamespaces: [String]) throws
    -> [String]?
{
    let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
    guard FileManager.default.fileExists(atPath: indexURL.path) else { return nil }
    let index = try JSONDecoder().decode(
        SafetensorsIndex.self, from: Data(contentsOf: indexURL))
    let exclusions = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
    let files = index.weightMap.compactMap { name, file in
        exclusions.mapName(name) == nil ? nil : file
    }
    return Set(files).sorted()
}
