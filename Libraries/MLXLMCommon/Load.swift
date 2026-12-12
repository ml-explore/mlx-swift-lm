// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - Concurrent weight loading

// MLX's safetensors loader is lazy: `loadArraysAndMetadata` reads only the header, and a
// tensor's bytes are read when its array is evaluated. A single `eval` of everything
// serializes that I/O and the copies into unified memory no matter how fast the disk is.
// Splitting each file into contiguous byte-balanced ranges and evaluating the ranges from
// concurrent `eval` calls overlaps read, copy, and allocation. Measured on an M4 Pro
// (14 cores, 5 GB shards, NVMe at ~6.1 GB/s sequential): the serial loader moves ~3-4.5 GB/s
// while the concurrent one reaches the disk ceiling cold (~5.9 GB/s) and >10 GB/s from the
// page cache -- a 30-45% faster cold load, about 2x warm. `F_RDADVISE`/read-ahead variants
// measured *slower* than the serial baseline because the advised I/O competes with the
// loader's own reads.

/// One tensor's byte range in a safetensors file, from the file's own header.
struct SafetensorSpan: Sendable {
    let name: String
    let byteCount: Int64
    let byteOffset: Int64
}

/// The tensors of the safetensors file at `url`, ordered by their position in the file.
///
/// Reads the 8-byte header length and the JSON header only. Throws when the file is not a
/// well-formed safetensors file; callers fall back to loading the file whole.
func safetensorSpansInFileOrder(url: URL) throws -> [SafetensorSpan] {
    struct Malformed: Error {}

    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }

    guard let lengthData = try handle.read(upToCount: 8), lengthData.count == 8 else {
        throw Malformed()
    }
    let headerLength = lengthData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        .littleEndian
    // a header bigger than this is not a header
    guard headerLength > 0, headerLength <= 512 * 1024 * 1024 else { throw Malformed() }
    guard let headerData = try handle.read(upToCount: Int(headerLength)),
        headerData.count == headerLength,
        let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
    else {
        throw Malformed()
    }

    var spans = [(name: String, begin: Int64, byteCount: Int64)]()
    for (name, value) in header {
        guard name != "__metadata__" else { continue }
        guard let entry = value as? [String: Any],
            let offsets = entry["data_offsets"] as? [Any], offsets.count == 2,
            let begin = (offsets[0] as? NSNumber)?.int64Value,
            let end = (offsets[1] as? NSNumber)?.int64Value,
            begin >= 0, end >= begin,
            end <= Int64.max - Int64(headerLength) - 8
        else {
            throw Malformed()
        }
        spans.append((name, begin, end - begin))
    }
    spans.sort { $0.begin < $1.begin }
    return spans.map {
        SafetensorSpan(
            name: $0.name, byteCount: $0.byteCount,
            byteOffset: Int64(headerLength) + 8 + $0.begin)
    }
}

/// Contiguous index ranges of `byteCounts` whose byte totals are balanced around
/// `total / groupCount`, preserving order.
func contiguousLoadGroups(byteCounts: [Int64], groupCount: Int) -> [Range<Int>] {
    guard !byteCounts.isEmpty else { return [] }
    let total = byteCounts.reduce(0, +)
    guard groupCount > 1, total > 0 else { return [0 ..< byteCounts.count] }

    let groups = Int64(groupCount)
    var ranges = [Range<Int>]()
    var start = 0
    var cumulative: Int64 = 0
    var boundary: Int64 = 1
    for (index, byteCount) in byteCounts.enumerated() {
        cumulative += byteCount
        if boundary < groups, cumulative >= total * boundary / groups {
            ranges.append(start ..< index + 1)
            start = index + 1
            boundary += 1
        }
    }
    if start < byteCounts.count {
        ranges.append(start ..< byteCounts.count)
    }
    return ranges
}

/// How many concurrent evaluations to spread a model's weight loading across.
///
/// Throughput rises with concurrent readers until the disk (cold) or the memory system (warm)
/// saturates -- around 8-16 in-flight readers on Apple silicon. More workers than cores only
/// adds contention.
func weightLoadConcurrency(processorCount: Int = ProcessInfo.processInfo.activeProcessorCount)
    -> Int
{
    max(4, min(16, processorCount))
}

/// Below this size a file is loaded whole: splitting cannot beat a single sequential read.
private let minimumBytesPerLoadGroup: Int64 = 256 * 1024 * 1024

/// Lock-guarded shared state for the concurrent load.
private final class ConcurrentLoadState: @unchecked Sendable {
    private let lock = NSLock()
    private var perFile: [[String: MLXArray]]
    private var perFileMetadata: [[String: String]]
    private var firstError: Error?

    init(fileCount: Int) {
        perFile = Array(repeating: [:], count: fileCount)
        perFileMetadata = Array(repeating: [:], count: fileCount)
    }

    func merge(file: Int, weights: [String: MLXArray], metadata: [String: String]) {
        lock.lock()
        defer { lock.unlock() }
        perFile[file].merge(weights) { _, new in new }
        perFileMetadata[file] = metadata
    }

    func record(error: Error) {
        lock.lock()
        defer { lock.unlock() }
        if firstError == nil { firstError = error }
    }

    /// Preserve file order and tensor metadata, including later-file-wins duplicates.
    func result() throws -> ModelCheckpoint {
        lock.lock()
        defer { lock.unlock() }
        if let firstError { throw firstError }
        var weights = [String: MLXArray]()
        var weightMetadata = [String: [String: String]]()
        for (index, fileWeights) in perFile.enumerated() {
            weights.merge(fileWeights) { _, new in new }
            for name in fileWeights.keys {
                weightMetadata[name] = perFileMetadata[index]
            }
        }
        let metadata = perFileMetadata.first { !$0.isEmpty } ?? [:]
        return ModelCheckpoint(weights: weights, metadata: metadata, weightMetadata: weightMetadata)
    }
}

/// Load and materialize the weights of every file in `urls`, evaluating contiguous byte
/// ranges of each file concurrently.
///
/// Each work item lazily opens its file, evaluates only its assigned tensors (forcing that
/// range's I/O inside the work item), and the results are merged in file order. A file whose
/// header cannot be parsed is loaded whole by one work item, which is exactly the serial
/// loader's behavior for that file.
func loadWeightArrays(urls: [URL]) throws -> (
    weights: [String: MLXArray], metadata: [String: String]
) {
    let checkpoint = try loadModelCheckpoint(urls: urls)
    return (checkpoint.weights, checkpoint.metadata)
}

/// Tensors under `excludedNamespaces` are never read. A file that holds only excluded tensors
/// still supplies its metadata.
func loadModelCheckpoint(
    urls: [URL], excludedNamespaces: [String] = [],
    leavesUnread: @escaping @Sendable (MLXArray) -> Bool = { _ in false }
) throws
    -> ModelCheckpoint
{
    let exclusions = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
    return try loadModelCheckpoint(urls: urls, leavesUnread: leavesUnread) {
        exclusions.mapName($0) != nil
    }
}

/// Only tensors whose names pass `isRead` are read. Tensors that pass `leavesUnread` are
/// returned unevaluated, so they are read only if they are used.
func loadModelCheckpoint(
    urls: [URL], leavesUnread: @escaping @Sendable (MLXArray) -> Bool = { _ in false },
    isRead: @escaping @Sendable (String) -> Bool
) throws
    -> ModelCheckpoint
{
    struct WorkItem {
        let file: Int
        let url: URL
        /// tensors this item evaluates; nil evaluates every tensor in the file that is read
        let names: [String]?
    }

    let items: [WorkItem] = {
        var spansPerFile = [[SafetensorSpan]?]()
        var totalBytes: Int64 = 0
        for url in urls {
            let spans = (try? safetensorSpansInFileOrder(url: url))?.filter { isRead($0.name) }
            spansPerFile.append(spans)
            totalBytes += spans?.reduce(0) { $0 + $1.byteCount } ?? 0
        }

        let concurrency = weightLoadConcurrency()
        let groupBytes = max(minimumBytesPerLoadGroup, totalBytes / Int64(concurrency))
        var items = [WorkItem]()
        for (file, url) in urls.enumerated() {
            if let spans = spansPerFile[file], !spans.isEmpty {
                let bytes = spans.reduce(0) { $0 + $1.byteCount }
                let groupCount = max(1, Int(bytes / groupBytes))
                for range in contiguousLoadGroups(
                    byteCounts: spans.map(\.byteCount), groupCount: groupCount)
                {
                    items.append(
                        WorkItem(file: file, url: url, names: spans[range].map(\.name)))
                }
            } else {
                // An empty list reads only the metadata of a file with nothing to read.
                let names: [String]? = spansPerFile[file] == nil ? nil : []
                items.append(WorkItem(file: file, url: url, names: names))
            }
        }
        return items
    }()

    let state = ConcurrentLoadState(fileCount: urls.count)
    let progress = ModelLoadProgressScope.reporter
    let cancellation = ModelLoadCancellation.current
    DispatchQueue.concurrentPerform(iterations: items.count) { index in
        let item = items[index]
        do {
            try cancellation?.check()
            // A caller's withError does not reach this worker thread.
            try withLoaderThreadError {
                // Explicitly the CPU stream: `Load` has no GPU implementation and the arrays
                // land in unified memory either way. The concurrency comes from evaluating
                // disjoint groups from many threads, not from the stream itself.
                let all: [String: MLXArray]
                let metadata: [String: String]
                if let progress {
                    let worker = UUID()
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu) {
                        progress.update($0, worker: worker)
                    }
                } else {
                    (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu)
                }

                var selected = [String: MLXArray]()
                if let names = item.names {
                    for name in names {
                        if let array = all[name] { selected[name] = array }
                    }
                } else {
                    selected = all.filter { isRead($0.key) }
                }

                // force this range's I/O here, on this stream, in file-offset order
                let read = selected.values.filter { !leavesUnread($0) }
                if !read.isEmpty { eval(read) }
                state.merge(file: item.file, weights: selected, metadata: metadata)
            }
        } catch {
            state.record(error: error)
        }
    }
    return try state.result()
}

private struct SafetensorsIndex: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
    }
}

/// How the safetensors files holding a model's weights are chosen.
///
/// ## See Also
/// - ``ModelConfiguration/weightFileSelection``
public enum WeightFileSelection: Sendable, Equatable {
    /// Use `model.safetensors.index.json` when it names files that exist, otherwise the
    /// conventional `model*.safetensors` (then `weight*.safetensors`) names.
    ///
    /// This is what a well-packaged checkpoint wants and it is the default.
    case automatic

    /// Load every safetensors file in the model directory.
    ///
    /// This is an escape hatch for a checkpoint whose index is known to be wrong in a way
    /// ``automatic`` cannot detect -- an index that names files that all exist but omits
    /// weights the model needs. It loads files that may not belong to this model, and a
    /// stray tensor whose name collides with one the model's `sanitize(weights:)` rewrites
    /// is loaded silently rather than reported, so prefer a model that declares its own
    /// extra files (see ``AdditionalWeightFilesProviding``) where that is possible.
    case allFilesPresent
}

/// The safetensors files in `modelDirectory` that hold the model's weights.
///
/// Only the top level of the directory is considered. Checkpoints keep auxiliary weights that
/// belong to a different module in subdirectories (for example `mlx-community/Qwen3.5-4B-OptiQ-4bit`
/// and its `optiq/mtp.safetensors`), and a nested Hugging Face snapshot cache under a local
/// checkpoint directory would otherwise be pulled in as well.
///
/// With ``WeightFileSelection/automatic`` the files are chosen in this order:
///
/// 1. The files named by `model.safetensors.index.json`, when it exists and every file it names
///    exists. The index is precise about which of several weight files belong to the model, which
///    matters for a repo that ships both a consolidated file and shards.
/// 2. The conventional `model*.safetensors` names, matching `mlx_lm.utils.load_model`. Uploads
///    regularly ship an index carried over from an unquantized source repo that names shards the
///    repo does not contain, and the convention is what those repos actually follow.
/// 3. `weight*.safetensors`, then every safetensors file present, so a directory that follows no
///    convention at all still loads.
///
/// `additionalFiles` names files the model requires that no rule above selects, for example the
/// Jina reranker's `projector.safetensors`. They are appended, so a file the index already names
/// is not loaded twice, and names that are not present are ignored.
///
/// - Parameters:
///   - modelDirectory: directory holding the weight files
///   - selection: how to choose the files, see ``WeightFileSelection``
///   - additionalFiles: file names, relative to `modelDirectory`, to load in addition to the
///     selected ones. See ``AdditionalWeightFilesProviding/additionalWeightFiles``.
package func safetensorWeightURLs(
    in modelDirectory: URL,
    selection: WeightFileSelection = .automatic,
    additionalFiles: [String] = []
) throws -> [URL] {
    let present = try topLevelSafetensorURLs(in: modelDirectory)

    let selected: [URL]
    switch selection {
    case .allFilesPresent:
        selected = present
    case .automatic:
        selected = try indexedWeightURLs(in: modelDirectory) ?? conventionalWeightURLs(in: present)
    }

    var seen = Set(selected.map(\.standardizedFileURL.path))
    var urls = selected
    for name in additionalFiles {
        let url = modelDirectory.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path),
            seen.insert(url.standardizedFileURL.path).inserted
        else {
            continue
        }
        urls.append(url)
    }
    return urls
}

/// The files named by `model.safetensors.index.json`, or `nil` when there is no index or it
/// names a file the directory does not contain.
///
/// Existence is checked against the file system rather than the top-level listing: an index may
/// legitimately map weights into a subdirectory, and that is a deliberate statement about where
/// this model's weights live rather than an unrelated file that happens to be nearby.
private func indexedWeightURLs(in modelDirectory: URL) throws -> [URL]? {
    let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
    guard FileManager.default.fileExists(atPath: indexURL.path) else {
        return nil
    }

    let data = try Data(contentsOf: indexURL)
    let index = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
    let urls = Set(index.weightMap.values)
        .sorted()
        .map { modelDirectory.appendingPathComponent($0) }

    guard !urls.isEmpty,
        urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) })
    else {
        return nil
    }
    return urls
}

/// The conventionally named weight files among `present`, matching `mlx_lm.utils.load_model`'s
/// `model*.safetensors` glob, with `weight*.safetensors` and then everything as fallbacks.
private func conventionalWeightURLs(in present: [URL]) -> [URL] {
    for prefix in ["model", "weight"] {
        let matches = present.filter { $0.lastPathComponent.hasPrefix(prefix) }
        if !matches.isEmpty {
            return matches
        }
    }
    return present
}

private func topLevelSafetensorURLs(in modelDirectory: URL) throws -> [URL] {
    let contents = try contentsOfModelDirectory(modelDirectory)
    return
        contents
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        .map { modelDirectory.appendingPathComponent($0.lastPathComponent) }
}

func contentsOfModelDirectory(
    _ directory: URL, includingPropertiesForKeys keys: [URLResourceKey]? = nil,
    options: FileManager.DirectoryEnumerationOptions = []
) throws -> [URL] {
    try FileManager.default.contentsOfDirectory(
        at: directory.resolvingSymlinksInPath(), includingPropertiesForKeys: keys, options: options)
}

/// Load model weights.
///
/// This is typically called via ``GenericModelFactory/load(from:using:configuration:useLatest:progress:)``.
/// This function loads model weight `safetensor` files in the given `modelDirectory`,
/// calls ``BaseLanguageModel/prepareCheckpoint(_:)`` to allow per-model preprocessing,
/// applies optional quantization, and
/// updates the model with the weights. Derived inference-only state is prepared after the
/// checkpoint update and before the model is evaluated and returned to callers.
///
/// The weight files are chosen from `model.safetensors.index.json` when it names files that
/// exist, and otherwise by the conventional `model*.safetensors` names. A model can name extra
/// files it needs by conforming to ``AdditionalWeightFilesProviding``, and a caller can override
/// the choice with ``ModelConfiguration/weightFileSelection``.
///
/// The model loads without the `excludedComponents` it supports, see
/// ``ModelComponentsProviding``. Its on-demand components load the first time an input
/// needs them, unless `componentLoading` is ``ComponentLoading/immediate``. Tensors of components
/// that do not load now and of the model's ``BaseLanguageModel/excludedCheckpointNamespaces`` are
/// not read.
///
/// Supported frozen tables declared by ``InputOnlyEmbeddingsProviding`` use file-backed
/// storage when the checkpoint is larger than the recommended GPU working set. Select
/// ``EmbeddingStoragePolicy/backed`` or ``EmbeddingStoragePolicy/resident`` to choose.
///
/// - Important: Do not rewrite or truncate mapped checkpoint files while the model is in use.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    weightFileSelection: WeightFileSelection = .automatic,
    excludedComponents: Set<ModelComponent> = [],
    componentLoading: ComponentLoading = .onFirstUse,
    embeddingStorage: EmbeddingStoragePolicy = .automatic
) throws {
    let additionalFiles = (model as? any AdditionalWeightFilesProviding)?.additionalWeightFiles
    let weightURLs = try safetensorWeightURLs(
        in: modelDirectory,
        selection: weightFileSelection,
        additionalFiles: additionalFiles ?? [])
    let perLayerQuantization =
        perLayerQuantization
        ?? quantization.map { .init(quantization: $0, perLayerQuantization: [:]) }
    try ModelLoadCancellation.current?.check()
    let excludedNamespaces =
        try prepareComponents(
            of: model, urls: weightURLs, excluded: excludedComponents,
            loading: componentLoading, perLayerQuantization: perLayerQuantization)
        + model.excludedCheckpointNamespaces
    let embeddingStorage = embeddingStorage.resolved(
        checkpointBytes: weightURLs.reduce(0) {
            $0 + ((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        },
        workingSetBytes: GPU.maxRecommendedWorkingSetBytes())
    var checkpointStorage = CheckpointTensorStorage(
        model: model, policy: embeddingStorage, urls: weightURLs)
    // The checkpoint goes out of scope before materialization, so tensors that preparation
    // replaces are freed by then.
    do {
        var checkpoint = try loadModelCheckpoint(
            urls: weightURLs, excludedNamespaces: excludedNamespaces,
            leavesUnread: checkpointStorage?.isCandidate ?? { @Sendable _ in false })
        checkpointStorage?.record(checkpoint.weights)
        checkpoint.perLayerQuantization = perLayerQuantization
        checkpoint = try model.prepareCheckpoint(checkpoint)
        try ModelLoadCancellation.current?.check()
        if let checkpointStorage {
            checkpoint = checkpointStorage.backTables(in: checkpoint, of: model)
        }
        try applyCheckpoint(checkpoint, to: model)
    }
    // Runs after the checkpoint is released, so old embedding buffers can be reclaimed.
    let preparedEmbeddings = prepareEmbeddingStorage(
        in: model, policy: embeddingStorage, checkpoint: checkpointStorage)
    checkpointStorage = nil

    // Build derived inference-only state and realize the model while the loader
    // still has exclusive access. Forward passes must remain read-only.
    materializeModelForInference(model)
    if preparedEmbeddings > 0 { Memory.clearCache() }
}

/// Quantize the layers `checkpoint` has scales for, then update `module` with strict validation.
///
/// A layer the per-layer map names keeps that setting. Any other layer takes the group size,
/// bits and mode its weights were saved with, as mlx-lm's `infer_quant_config` does, and the
/// default when its shapes do not decide them.
func applyCheckpoint(_ checkpoint: ModelCheckpoint, to module: Module) throws {
    let weights = checkpoint.weights
    if let perLayerQuantization = checkpoint.perLayerQuantization {
        quantize(model: module) { path, layer in
            guard let scales = weights["\(path).scales"] else { return nil }
            if perLayerQuantization.perLayerQuantization[path] == nil,
                let weight = weights["\(path).weight"],
                let inferred = inferQuantization(of: layer, weight: weight, scales: scales)
            {
                return inferred.asTuple
            }
            return perLayerQuantization.quantization(layer: path)?.asTuple
        }
    }
    try module.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
}

/// The group size, bits and mode `weight` and `scales` were packed with, read from the width
/// of the still unquantized `module`, or `nil` when the shapes do not decide them.
///
/// Ported from `infer_quant_config` in mlx-lm `utils.py`.
func inferQuantization(of module: Module, weight: MLXArray, scales: MLXArray)
    -> BaseConfiguration.Quantization?
{
    guard module is Quantizable,
        let moduleWeight = module.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
        moduleWeight.ndim >= 1, weight.ndim >= 1, scales.ndim >= 1, scales.dim(-1) > 0
    else { return nil }
    let inputDims = moduleWeight.dim(-1)
    guard inputDims > 0, inputDims % scales.dim(-1) == 0, weight.dim(-1) * 32 % inputDims == 0
    else { return nil }
    let groupSize = inputDims / scales.dim(-1)
    let bits = weight.dim(-1) * 32 / inputDims
    // Only affine keeps the scales in the weight dtype. Each of the other modes allows
    // exactly one (bits, group size) pair.
    guard scales.dtype == .uint8 else {
        guard [2, 3, 4, 5, 6, 8].contains(bits) else { return nil }
        return .init(groupSize: groupSize, bits: bits, mode: .affine)
    }
    switch (bits, groupSize) {
    case (4, 16): return .init(groupSize: groupSize, bits: bits, mode: .nvfp4)
    case (4, 32): return .init(groupSize: groupSize, bits: bits, mode: .mxfp4)
    case (8, 32): return .init(groupSize: groupSize, bits: bits, mode: .mxfp8)
    default: return nil
    }
}

/// Async variant of
/// ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:weightFileSelection:excludedComponents:componentLoading:embeddingStorage:)-1uqs8``.
///
/// Loading blocks its thread on file I/O and fans out with `DispatchQueue.concurrentPerform`.
/// Swift concurrency's cooperative threads must never block, so this overload runs the load
/// on a global queue and suspends the caller instead. Async callers resolve to this overload;
/// the synchronous one remains for synchronous code such as model conversion.
///
/// Cancelling the task stops the load before its next read and throws `CancellationError`.
/// A model whose load was cancelled may be partly prepared; discard it.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    weightFileSelection: WeightFileSelection = .automatic,
    excludedComponents: Set<ModelComponent> = [],
    componentLoading: ComponentLoading = .onFirstUse,
    embeddingStorage: EmbeddingStoragePolicy = .automatic
) async throws {
    let model = SendableBox(model)
    let progress = ModelLoadProgressScope.reporter
    let cancellation = ModelLoadCancellation()
    try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation {
            (continuation: CheckedContinuation<Void, any Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                // The caller's withError, task locals and cancellation do not reach this thread.
                continuation.resume(
                    with: Result {
                        try ModelLoadProgressScope.$reporter.withValue(progress) {
                            try ModelLoadCancellation.$current.withValue(cancellation) {
                                try withLoaderThreadError {
                                    try loadWeights(
                                        modelDirectory: modelDirectory, model: model.consume(),
                                        quantization: quantization,
                                        perLayerQuantization: perLayerQuantization,
                                        weightFileSelection: weightFileSelection,
                                        excludedComponents: excludedComponents,
                                        componentLoading: componentLoading,
                                        embeddingStorage: embeddingStorage)
                                }
                            }
                        }
                    })
            }
        }
    } onCancel: {
        cancellation.cancel()
    }
}

/// Set when the task awaiting an async load is cancelled. The loader runs on other threads, so
/// it checks this flag instead of the task.
final class ModelLoadCancellation: @unchecked Sendable {
    @TaskLocal static var current: ModelLoadCancellation?

    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.withLock { cancelled = true }
    }

    /// Throws `CancellationError` once cancelled.
    func check() throws {
        if lock.withLock({ cancelled }) { throw CancellationError() }
    }
}

/// Run `body` in an MLX error scope on the current thread. An MLX error is thrown
/// in place of a later error it caused in `body`, such as a shape mismatch.
func withLoaderThreadError<R>(_ body: () throws -> R) throws -> R {
    try withError { mlxError in
        do {
            return try body()
        } catch {
            try mlxError.check()
            throw error
        }
    }
}
