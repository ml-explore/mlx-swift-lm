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
/// Every rank must run the same generation, with the same input, parameters and random seed,
/// so that all ranks sample the same tokens.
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
    /// The hidden states are received before this returns. See ``send(_:)``.
    ///
    /// - Parameter h: the output of the token embedding, which gives the shape and type
    public func receive(like h: MLXArray) -> MLXArray {
        guard let transport, rank < size - 1 else { return h }
        return received(transport.receive(like: h, from: rank + 1))
    }

    /// Sends the output of this rank's layers to rank - 1 and returns the output of rank 0's
    /// layers, which every rank receives.
    ///
    /// This evaluates the layers of this forward pass and waits for the other ranks. A GPU
    /// command buffer that waited for another process could run past the Metal timeout, so
    /// what other ranks send is received before the GPU uses it.
    public func send(_ h: MLXArray) -> MLXArray {
        guard let transport, size > 1 else { return h }
        let h = rank > 0 ? transport.send(h, to: rank - 1) : h
        // rank 0's rows come first
        return received(transport.allGather(h)[0 ..< h.dim(0)])
    }

    private func received(_ x: MLXArray) -> MLXArray {
        eval(x)
        return x
    }
}

/// How the stages of a pipeline pass hidden states.
protocol PipelineTransport: Sendable {
    func receive(like x: MLXArray, from rank: Int) -> MLXArray
    func send(_ x: MLXArray, to rank: Int) -> MLXArray
    func allGather(_ x: MLXArray) -> MLXArray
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
}

// MARK: - Errors

/// An error splitting a model across the processes of a group.
public enum PipelineError: LocalizedError, Equatable {
    /// The model type does not support pipeline parallelism.
    case unsupportedModel(String)

    /// The layers cannot be split as requested.
    case invalidSplit(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedModel(let modelType):
            "The model type '\(modelType)' does not support pipeline parallelism."
        case .invalidSplit(let message):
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

/// A language model whose layers can be split across the processes of a distributed group.
///
/// See ``PipelineStage``.
public protocol PipelineParallelModel: LanguageModel {
    /// The number of layers that a pipeline splits.
    var pipelineLayerCount: Int { get }

    /// This process's stage, or `nil` when the model runs whole.
    var pipelineStage: PipelineStage? { get }

    /// Keeps only the layers of `stage`.
    ///
    /// Call it before loading the weights, so that only the weights of this stage are read.
    func pipeline(_ stage: PipelineStage)
}

extension PipelineParallelModel {

    /// Splits the layers across `group`, like `model.model.pipeline(group, split)` in Python
    /// mlx-lm.
    ///
    /// - Parameters:
    ///   - group: the processes that share the model
    ///   - split: the number of layers of each rank, in rank order. `nil` splits the layers
    ///     evenly.
    public func pipeline(group: MLXDistributed.Group, split: [Int]? = nil) throws {
        pipeline(try PipelineStage(group: group, layerCount: pipelineLayerCount, split: split))
    }
}

// MARK: - Loading

/// How a model load splits the model across a group.
package struct PipelinePlacement: Sendable {
    let rank: Int
    let size: Int
    let split: [Int]?
    let transport: (any PipelineTransport)?
    package let group: MLXDistributed.Group?

    package init(group: MLXDistributed.Group, split: [Int]?) throws {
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

    package func stage(layerCount: Int) throws -> PipelineStage {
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

/// The pipeline placement of the model load running in this task.
package enum PipelineLoadScope {
    @TaskLocal package static var placement: PipelinePlacement?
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
