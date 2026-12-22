// Copyright © 2026 Apple Inc.

import Foundation
@_spi(UpdateCount) import MLX
import MLXNN

#if canImport(Darwin)
import Darwin
#endif

/// A table whose checkpoint shards may have different row counts from its model parameters.
protocol ShardedEmbeddingCheckpoint: SendableMetatype {
    static func isEmbeddingShard(_ name: String) -> Bool
}

/// File-back the eligible tables of a checkpoint while it loads, so they are never read into
/// memory.
///
/// Tables are matched by identity, not by name. The loader leaves candidate tensors unread, the
/// model prepares the checkpoint as usual, and each parameter of an eligible table that is still
/// an unread tensor gets file-backed storage. A model can rename its checkpoint in any way.
/// A tensor that preparation updated in place is not unread, so it loads as usual.
package final class CheckpointTensorStorage {
    #if canImport(Darwin)
    fileprivate final class File: Sendable {
        let handle: FileHandle
        let url: URL
        let status: stat
        let directory: URL

        init(url: URL, directory: URL) throws {
            let handle = try FileHandle(forReadingFrom: url)
            var status = stat()
            guard fstat(handle.fileDescriptor, &status) == 0,
                status.st_mode & S_IFMT == S_IFREG
            else { throw POSIXError(.EINVAL) }
            self.handle = handle
            self.url = url
            self.status = status
            self.directory = directory
        }

        deinit { try? handle.close() }

        func matches(_ current: stat) -> Bool {
            status.st_dev == current.st_dev && status.st_ino == current.st_ino
                && status.st_size == current.st_size
                && status.st_mtimespec.tv_sec == current.st_mtimespec.tv_sec
                && status.st_mtimespec.tv_nsec == current.st_mtimespec.tv_nsec
                && status.st_ctimespec.tv_sec == current.st_ctimespec.tv_sec
                && status.st_ctimespec.tv_nsec == current.st_ctimespec.tv_nsec
        }

        func unchanged(checkPath: Bool) -> Bool {
            var current = stat()
            guard fstat(handle.fileDescriptor, &current) == 0, matches(current) else {
                return false
            }
            return !checkPath || (stat(url.path, &current) == 0 && matches(current))
        }

        /// The tensor in file-backed storage, or nil if the file changed.
        func array(for array: MLXArray, span: SafetensorSpan) throws -> MLXArray? {
            guard unchanged(checkPath: false) else { return nil }
            guard span.byteOffset >= 0, span.byteCount > 0,
                span.byteCount == array.nbytes,
                span.byteOffset <= status.st_size,
                span.byteCount <= status.st_size - span.byteOffset
            else { throw POSIXError(.EINVAL) }
            // Typed reads need aligned views, so tensors at other offsets are copied first.
            return if span.byteOffset.isMultiple(of: Int64(array.itemSize)) {
                try fileBackedArray(
                    like: array, mapping: handle.fileDescriptor, offset: span.byteOffset)
            } else {
                try fileBackedArray(
                    like: array, copying: handle.fileDescriptor, offset: span.byteOffset,
                    directory: directory)
            }
        }
    }

    private struct Location {
        let file: File
        let span: SafetensorSpan
    }

    private struct Source {
        let array: MLXArray
        let location: Location
        /// The in-place updates of `array` when it was recorded.
        let updateCount: Int
    }

    private let locations: [String: Location]
    /// Unread candidates by identity. Each source keeps its array, so no identity is reused.
    private var sources: [ObjectIdentifier: Source] = [:]
    /// The file-backed arrays made by ``backTables(in:of:)``, by data address.
    private var backed: [UInt: MLXArray] = [:]
    #endif

    /// The loader leaves whole tables and their checkpoint shards unread.
    let isCandidate: @Sendable (String, MLXArray) -> Bool

    /// Tensors that cannot map in place are copied into unlinked files in `directory`.
    init?(
        model: BaseLanguageModel, policy: EmbeddingStoragePolicy, urls: [URL],
        directory: URL = FileManager.default.temporaryDirectory
    ) {
        #if canImport(Darwin)
        guard policy == .backed,
            let provider = model as? any InputOnlyEmbeddingsProviding,
            !provider.inputOnlyEmbeddings.isEmpty,
            GPU.deviceInfo().maxBufferSize > 0
        else { return nil }
        var locations: [String: Location] = [:]
        do {
            for url in urls {
                let file = try File(url: url, directory: directory)
                for span in try safetensorSpansInFileOrder(url: url) {
                    locations[span.name] = Location(file: file, span: span)
                }
                guard file.unchanged(checkPath: true) else { return nil }
            }
        } catch { return nil }
        self.locations = locations
        let rows = Set(provider.inputOnlyEmbeddings.map { $0.weight.dim(0) })
        let sharded = model.modules().compactMap {
            type(of: $0) as? any ShardedEmbeddingCheckpoint.Type
        }
        self.isCandidate = { name, array in
            array.ndim == 2
                && (rows.contains(array.dim(0)) || sharded.contains { $0.isEmbeddingShard(name) })
        }
        #else
        return nil
        #endif
    }

    /// Remember the unread candidates among the loaded `weights`.
    func record(_ weights: [String: MLXArray]) {
        #if canImport(Darwin)
        for (name, value) in weights where isCandidate(name, value) {
            guard let location = locations[name] else { continue }
            sources[ObjectIdentifier(value)] = Source(
                array: value, location: location, updateCount: value.updateCount)
        }
        #endif
    }

    /// `checkpoint`, prepared by `model`, with the parameters of its eligible tables in
    /// file-backed storage. A table that preparation changed loads into memory and is
    /// file-backed after loading, at the cost of a transient copy, so it is logged.
    func backTables(in checkpoint: ModelCheckpoint, of model: BaseLanguageModel)
        -> ModelCheckpoint
    {
        #if canImport(Darwin)
        defer { sources = [:] }
        guard let provider = model as? any InputOnlyEmbeddingsProviding else { return checkpoint }
        let eligible = Set(provider.inputOnlyEmbeddings.map(ObjectIdentifier.init))
        var checkpoint = checkpoint
        for (name, module) in model.namedModules() where eligible.contains(ObjectIdentifier(module))
        {
            guard let embedding = module as? Embedding else { continue }
            var unread = true
            for parameter in Self.parameters(of: embedding, named: name, in: checkpoint) {
                let path = "\(name).\(parameter)"
                guard let value = checkpoint.weights[path] else { continue }
                if let array = try? backedArray(for: value) {
                    checkpoint.weights[path] = array
                } else {
                    unread = false
                }
            }
            if !unread {
                embeddingStorageLogger.warning(
                    "\(name) is read into memory before it is file-backed, "
                        + "because it is not an unchanged checkpoint tensor")
            }
        }
        return checkpoint
        #else
        return checkpoint
        #endif
    }

    #if canImport(Darwin)
    /// Map an unchanged shard as bytes. Only the gathered rows need typed alignment.
    func mappedBytes(for value: MLXArray) -> MLXArray? {
        guard let source = sources[ObjectIdentifier(value)],
            source.array.updateCount == source.updateCount
        else { return nil }
        return try? source.location.file.array(
            for: value.view(dtype: .uint8, stream: .cpu), span: source.location.span)
    }

    /// The file-backed array that `array` refers to, if ``backTables(in:of:)`` made it.
    func array(matching array: MLXArray) -> MLXArray? {
        let data = array.asData(access: .noCopy)
        guard let address = address(of: data), let backed = backed[address],
            backed.shape == array.shape, backed.dtype == array.dtype,
            backed.asData(access: .noCopy).strides == data.strides
        else { return nil }
        return backed
    }

    /// `value` in file-backed storage, or nil if it is not an unread candidate.
    private func backedArray(for value: MLXArray) throws -> MLXArray? {
        guard let source = sources[ObjectIdentifier(value)],
            source.array.updateCount == source.updateCount,
            let array = try source.location.file.array(
                for: source.array, span: source.location.span),
            let address = address(of: array.asData(access: .noCopy))
        else { return nil }
        backed[address] = array
        return array
    }

    private func address(of data: MLXArray.MLXArrayData) -> UInt? {
        data.data.withUnsafeBytes { $0.baseAddress.map(UInt.init(bitPattern:)) }
    }

    /// The parameters of `embedding` to file-back, as `checkpoint` applies to it.
    private static func parameters(
        of embedding: Embedding, named name: String, in checkpoint: ModelCheckpoint
    ) -> [String] {
        if embedding is QuantizedEmbedding {
            return supportsFileBackedStorage(embedding) ? ["weight", "scales", "biases"] : []
        }
        if let settings = checkpoint.perLayerQuantization?.quantization(layer: name) {
            guard type(of: embedding) == Embedding.self, settings.mode == .affine,
                checkpoint.weights["\(name).scales"] != nil
            else { return [] }
            return ["weight", "scales", "biases"]
        }
        return supportsFileBackedStorage(embedding) ? ["weight"] : []
    }
    #endif
}
