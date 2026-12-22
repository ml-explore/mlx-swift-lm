// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

#if canImport(Darwin)
import Darwin
#endif

/// Storage for embedding tables during model loading.
public enum EmbeddingStoragePolicy: Sendable, Equatable {
    /// ``backed`` when the checkpoint files are larger than the GPU working set that
    /// Metal recommends, else ``resident``.
    case automatic
    /// File-back supported frozen input tables on Apple platforms; other tables stay resident.
    /// Each forward pass then reads the rows on the CPU, which adds one CPU-GPU
    /// synchronization. Keep checkpoint contents unchanged while the model is in use.
    case backed
    /// Keep all tables in normal MLX storage.
    case resident

    /// The policy for a checkpoint of `checkpointBytes`, with ``automatic`` resolved.
    func resolved(checkpointBytes: Int, workingSetBytes: Int?) -> EmbeddingStoragePolicy {
        guard self == .automatic else { return self }
        guard let workingSetBytes, checkpointBytes > workingSetBytes else { return .resident }
        return .backed
    }
}

/// Embedding tables used only for lookup, never shared with a dense output projection.
public protocol InputOnlyEmbeddingsProviding: Module {
    var inputOnlyEmbeddings: [Embedding] { get }
}

#if canImport(Darwin)
let embeddingStorageLogger = MLXLogger(label: "embedding-storage")
#endif

package func prepareEmbeddingStorage(
    in model: BaseLanguageModel, policy: EmbeddingStoragePolicy,
    checkpoint: CheckpointTensorStorage? = nil
) -> Int {
    #if canImport(Darwin)
    do {
        return try prepareEmbeddingStorage(
            in: model, policy: policy, directory: FileManager.default.temporaryDirectory,
            checkpoint: checkpoint)
    } catch {
        embeddingStorageLogger.warning(
            "Could not prepare embedding storage: \(String(describing: error))")
        return 0
    }
    #else
    return 0
    #endif
}

/// The arrays of the file-backed embedding tables in `module`.
func fileBackedEmbeddingArrays(in module: Module) -> [MLXArray] {
    #if canImport(Darwin)
    return module.namedModules().flatMap { _, module -> [MLXArray] in
        guard
            module is FileBackedEmbedding || module is FileBackedQuantizedEmbedding
                || module is FileBackedEmbeddingShard
        else {
            return []
        }
        return module.parameters().flattened().map(\.1)
    }
    #else
    return []
    #endif
}

/// The bytes of the pages of `arrays` that are paged in. Each buffer counts once.
func pagedBytes(of arrays: [MLXArray]) -> Int {
    #if canImport(Darwin)
    let page = Int(getpagesize())
    var counted = Set<UInt>()
    var pages = 0
    for array in arrays {
        array.asData(access: .noCopy).data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress, !bytes.isEmpty else { return }
            let start = UInt(bitPattern: base) / UInt(page) * UInt(page)
            guard counted.insert(start).inserted else { return }
            let length = Int(UInt(bitPattern: base) - start) + bytes.count
            var status = [CChar](repeating: 0, count: (length + page - 1) / page)
            guard mincore(UnsafeRawPointer(bitPattern: start), length, &status) == 0 else {
                return
            }
            pages += status.count { Int32($0) & MINCORE_INCORE != 0 }
        }
    }
    return pages * page
    #else
    return 0
    #endif
}

#if canImport(Darwin)

/// Copy one array into page-aligned temporary storage. The mapping owns its disk blocks.
package func fileBackedArray(_ source: MLXArray, directory: URL) throws -> MLXArray {
    try withExtendedLifetime(source) {
        try temporaryFileArray(like: source, directory: directory) { descriptor in
            let data = source.asData(access: .noCopyIfContiguous).data
            try data.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { throw POSIXError(.EINVAL) }
                try transfer(bytes.count) {
                    pwrite(descriptor, base + $0, min(bytes.count - $0, chunkSize), off_t($0))
                }
            }
        }
    }
}

/// Copy the bytes of an array shaped like `template` at `offset` in `descriptor` into
/// page-aligned temporary storage, one chunk at a time.
func fileBackedArray(
    like template: MLXArray, copying descriptor: Int32, offset: Int64, directory: URL
) throws -> MLXArray {
    try temporaryFileArray(like: template, directory: directory) {
        try copyFileBytes(template.nbytes, from: descriptor, at: offset, to: $0)
    }
}

/// Map the bytes of an array shaped like `template` at `offset` in `descriptor`. The offset
/// must be a multiple of the element size. The array owns the private mapping.
func fileBackedArray(
    like template: MLXArray, mapping descriptor: Int32, offset: Int64
) throws -> MLXArray {
    let page = Int(getpagesize())
    let leading = Int(offset % Int64(page))
    let length = try mappingLength(of: template, leading: leading)
    guard
        let pointer = mmap(
            nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE, descriptor, offset - Int64(leading)),
        pointer != MAP_FAILED
    else { throw POSIXError.lastError }
    // Sparse lookups do not need read-ahead for neighboring rows.
    _ = madvise(pointer, length, MADV_RANDOM)
    let storage = MLXArray(
        rawPointer: pointer, [length / page, page / template.itemSize], dtype: template.dtype
    ) {
        munmap(pointer, length)
    }
    guard
        storage.asData(access: .noCopy).data.withUnsafeBytes({ $0.baseAddress })
            == UnsafeRawPointer(pointer)
    else { throw POSIXError(.ENOTSUP) }
    let array = asStrided(
        storage, template.shape, offset: leading / template.itemSize, stream: .cpu)
    eval(array)
    return array
}

// Bytes per read or write. Smaller chunks made cold loads measurably slower.
private let chunkSize = 32 * 1024 * 1024

/// The page-rounded length of a mapping that holds `template` after `leading` bytes.
private func mappingLength(of template: MLXArray, leading: Int) throws -> Int {
    guard template.nbytes > 0 else { throw POSIXError(.EINVAL) }
    let page = Int(getpagesize())
    let (extent, overflow) = template.nbytes.addingReportingOverflow(leading + page - 1)
    let length = extent / page * page
    guard !overflow, length / template.itemSize <= Int32.max,
        length <= GPU.deviceInfo().maxBufferSize
    else { throw POSIXError(.EOVERFLOW) }
    return length
}

/// An array shaped like `template` in an unlinked temporary file that `fill` writes.
private func temporaryFileArray(
    like template: MLXArray, directory: URL, fill: (Int32) throws -> Void
) throws -> MLXArray {
    let length = try mappingLength(of: template, leading: 0)
    var path = Array(directory.appendingPathComponent("mlx-embedding-XXXXXX").path.utf8CString)
    let descriptor = mkstemp(&path)
    guard descriptor >= 0 else { throw POSIXError.lastError }
    defer { close(descriptor) }
    guard unlink(path) == 0 else { throw POSIXError.lastError }
    // Do not fill the file cache with rows that inference may never read.
    _ = fcntl(descriptor, F_NOCACHE, 1)
    guard ftruncate(descriptor, off_t(length)) == 0 else { throw POSIXError.lastError }
    try fill(descriptor)
    return try fileBackedArray(like: template, mapping: descriptor, offset: 0)
}

/// Copy `count` bytes at `offset` in `source` to the start of `destination`.
private func copyFileBytes(
    _ count: Int, from source: Int32, at offset: Int64, to destination: Int32
) throws {
    // Page alignment lets the writes bypass the file cache.
    let buffer = UnsafeMutableRawPointer.allocate(
        byteCount: min(chunkSize, count), alignment: Int(getpagesize()))
    defer { buffer.deallocate() }
    var copied = 0
    while copied < count {
        let length = min(chunkSize, count - copied)
        try transfer(length) {
            pread(source, buffer + $0, length - $0, offset + Int64(copied + $0))
        }
        try transfer(length) {
            pwrite(destination, buffer + $0, length - $0, off_t(copied + $0))
        }
        copied += length
    }
}

/// Call `step` with the bytes done so far until `count` bytes are done.
private func transfer(_ count: Int, _ step: (Int) -> Int) throws {
    var done = 0
    while done < count {
        let result = step(done)
        if result < 0 && errno == EINTR { continue }
        guard result > 0 else { throw result < 0 ? POSIXError.lastError : POSIXError(.EIO) }
        done += result
    }
}

extension POSIXError {
    /// The error for the current `errno`.
    fileprivate static var lastError: POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}

/// `x` clamped to the rows of `table`; negative indices still count from the end, as in
/// `take`. A CPU read past a mapping faults, where a GPU read returns undefined values.
private func rowIndices(_ x: MLXArray, in table: MLXArray, stream: MLX.Stream) -> MLXArray {
    let rows = table.dim(0)
    return clip(
        x, min: x.dtype.isSignedInteger ? -rows : 0, max: rows - 1, stream: .stream(stream))
}

// Each table reads its rows on its own CPU stream, which has its own thread. A row not in
// memory is a page fault, so the reads of different tables wait for the disk together.

package final class FileBackedEmbedding: Embedding {
    private let stream = MLX.Stream(.cpu)

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        weight.take(rowIndices(x, in: weight, stream: stream), axis: 0, stream: .stream(stream))
    }
}

package final class FileBackedQuantizedEmbedding: QuantizedEmbedding {
    private let stream = MLX.Stream(.cpu)

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let indices = rowIndices(x.flattened(), in: weight, stream: stream)
        return dequantized(
            weight.take(indices, axis: 0, stream: .stream(stream)),
            scales: scales.take(indices, axis: 0, stream: .stream(stream)),
            biases: biases.map { $0.take(indices, axis: 0, stream: .stream(stream)) },
            groupSize: groupSize, bits: bits, mode: mode
        ).reshaped(x.shape + [-1])
    }
}

/// An affine table stored as equal row shards. Its three parameters are byte views of the
/// checkpoint, including when a tensor starts between two aligned elements.
final class FileBackedEmbeddingShard: Module {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let dtype: DType
    let quantization: BaseConfiguration.Quantization

    init?(
        weight: MLXArray, scales: MLXArray, biases: MLXArray, dimensions: Int,
        quantization: BaseConfiguration.Quantization, storage: CheckpointTensorStorage
    ) {
        guard quantization.mode == .affine, quantization.groupSize > 0,
            dimensions.isMultiple(of: quantization.groupSize),
            [2, 3, 4, 5, 6, 8].contains(quantization.bits),
            weight.ndim == 2, weight.dim(0) > 0, weight.dtype == .uint32,
            weight.dim(1) * 32 == dimensions * quantization.bits,
            scales.shape == [weight.dim(0), dimensions / quantization.groupSize],
            scales.dtype.isFloatingPoint, biases.dtype == scales.dtype,
            biases.shape == scales.shape,
            let w = storage.mappedBytes(for: weight),
            let s = storage.mappedBytes(for: scales),
            let b = storage.mappedBytes(for: biases)
        else { return nil }
        self.weight = w
        self.scales = s
        self.biases = b
        self.dtype = scales.dtype
        self.quantization = quantization
        super.init()
        freeze()
    }

    /// Copy the requested rows in order. Only the result needs typed alignment.
    static func lookup(
        _ indices: MLXArray, in shards: [FileBackedEmbeddingShard], scale: MLXArray?
    ) -> MLXArray {
        let first = shards[0]
        let rows = first.weight.dim(0)
        let last = rows * shards.count - 1
        let ids = indices.asArray(Int64.self).map { min(max(Int($0), 0), last) }
        let groups = Dictionary(grouping: ids.indices) { ids[$0] / rows }

        func gather(_ key: KeyPath<FileBackedEmbeddingShard, MLXArray>, as dtype: DType) -> MLXArray
        {
            let width = first[keyPath: key].dim(1)
            let sources = groups.map { shard, positions in
                (shards[shard][keyPath: key].asData(access: .noCopy).data, positions)
            }
            var data = Data(count: ids.count * width)
            data.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
                // Workers write disjoint rows and finish before the buffer is released.
                nonisolated(unsafe) let destination = buffer
                DispatchQueue.concurrentPerform(iterations: sources.count) { i in
                    let (source, positions) = sources[i]
                    for position in positions {
                        let offset = ids[position] % rows * width
                        let start = position * width
                        let row = UnsafeMutableRawBufferPointer(
                            rebasing: destination[start ..< start + width])
                        source.copyBytes(to: row, from: offset ..< offset + width)
                    }
                }
            }
            return MLXArray(data, [ids.count, width / dtype.size], dtype: dtype)
        }

        return withExtendedLifetime(shards) {
            let weight = gather(\.weight, as: .uint32)
            let scales = gather(\.scales, as: first.dtype)
            let biases = gather(\.biases, as: first.dtype)
            return dequantized(
                weight, scales: scale.map { scales * $0 } ?? scales,
                biases: scale.map { biases * $0 } ?? biases,
                groupSize: first.quantization.groupSize, bits: first.quantization.bits
            ).reshaped(Array(indices.shape.dropLast()) + [-1])
        }
    }
}

func supportsFileBackedStorage(_ embedding: Embedding) -> Bool {
    guard embedding.trainableParameters().flattened().isEmpty else { return false }
    if let quantized = embedding as? QuantizedEmbedding {
        guard
            type(of: embedding) == QuantizedEmbedding.self
                || embedding is FileBackedQuantizedEmbedding
        else { return false }
        return quantized.mode == .affine && quantized.globalScale == nil
    }
    return type(of: embedding) == Embedding.self || embedding is FileBackedEmbedding
}

/// Prepare embedding access after checkpoint parameters have been applied.
@discardableResult
package func prepareEmbeddingStorage(
    in model: Module, policy: EmbeddingStoragePolicy = .backed, directory: URL,
    checkpoint: CheckpointTensorStorage? = nil
) throws -> Int {
    guard let provider = model as? any InputOnlyEmbeddingsProviding else { return 0 }
    let eligible = Set(provider.inputOnlyEmbeddings.map(ObjectIdentifier.init))
    guard !eligible.isEmpty else { return 0 }
    var replacements: [(String, Module)] = []
    var prepared: [ObjectIdentifier: Embedding] = [:]
    for (name, module) in model.namedModules() {
        guard !name.isEmpty, eligible.contains(ObjectIdentifier(module)),
            let embedding = module as? Embedding, supportsFileBackedStorage(embedding),
            policy == .backed || module is FileBackedEmbedding
                || module is FileBackedQuantizedEmbedding
        else { continue }
        let identity = ObjectIdentifier(embedding)
        if let replacement = prepared[identity] {
            replacements.append((name, replacement))
            continue
        }
        func backed(_ array: MLXArray) throws -> MLXArray {
            if let mapped = checkpoint?.array(matching: array) { return mapped }
            return try fileBackedArray(array, directory: directory)
        }
        let replacement: Embedding
        if let quantized = embedding as? QuantizedEmbedding {
            switch policy {
            case .backed:
                replacement = try FileBackedQuantizedEmbedding(
                    weight: backed(quantized.weight), scales: backed(quantized.scales),
                    biases: quantized.biases.map(backed),
                    groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode,
                    globalScale: quantized.globalScale)
            case .automatic, .resident:
                replacement = QuantizedEmbedding(
                    weight: quantized.weight, scales: quantized.scales, biases: quantized.biases,
                    groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode,
                    globalScale: quantized.globalScale)
            }
        } else {
            switch policy {
            case .backed:
                replacement = try FileBackedEmbedding(weight: backed(embedding.weight))
            case .automatic, .resident:
                replacement = Embedding(weight: embedding.weight)
            }
        }
        replacement.freeze()
        replacement.train(embedding.training)
        prepared[identity] = replacement
        replacements.append((name, replacement))
    }
    if !replacements.isEmpty {
        defer { model.invalidateCompiledTraces() }
        try replaceModules(replacements, in: model)
    }
    return prepared.count
}

/// Replace each named module through its parent. `update(modules:)` cannot leave out the
/// first elements of an array, so each changed array gets all its elements.
private func replaceModules(_ replacements: [(String, Module)], in model: Module) throws {
    let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
    var children: [String: [String: Module]] = [:]
    for (name, module) in replacements {
        var path = name.split(separator: ".").map(String.init)
        var relative: [String] = []
        repeat {
            relative.insert(path.removeLast(), at: 0)
        } while !path.isEmpty && modules[path.joined(separator: ".")] == nil
        children[path.joined(separator: "."), default: [:]][relative.joined(separator: ".")] =
            module
    }
    for (parent, updates) in children {
        guard let parentModule = parent.isEmpty ? model : modules[parent] else {
            throw POSIXError(.ENOENT)
        }
        var entries = updates
        for key in Set(updates.keys.compactMap { $0.split(separator: ".").first }) {
            let prefix = parent.isEmpty ? String(key) : "\(parent).\(key)"
            var index = 0
            while let sibling = modules["\(prefix).\(index)"] {
                entries["\(key).\(index)"] = entries["\(key).\(index)"] ?? sibling
                index += 1
            }
        }
        try parentModule.update(modules: ModuleChildren.unflattened(Array(entries)), verify: [])
    }
}

#endif
