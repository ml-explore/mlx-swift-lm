// Copyright © 2026 Apple Inc.

import Foundation
import MLX

#if os(iOS) || os(tvOS) || os(visionOS)
import os
#endif

/// Reads how much more memory this process can use before the system terminates it.
struct ProcessMemory: Sendable {
    /// The reader in use. Tests replace it, because macOS has no per-process limit.
    @TaskLocal static var current = ProcessMemory()

    /// Bytes left before the process limit, or `nil` when unknown.
    var available: @Sendable () -> Int? = { systemAvailableBytes() }

    /// Bytes MLX holds for reuse. They count against the process limit but can be freed.
    var cached: @Sendable () -> Int = { Memory.cacheMemory }

    var clearCache: @Sendable () -> Void = { Memory.clearCache() }

    /// Returns the available bytes, clearing the MLX cache only if that makes `needed` fit.
    func availableBytes(fitting needed: Int) -> Int? {
        guard let bytes = available() else { return nil }
        let cachedBytes = cached()
        guard bytes < needed, bytes + cachedBytes >= needed else { return bytes }
        clearCache()
        // The system reuses the cleared memory at once, but can report it over a second later.
        return bytes + cachedBytes
    }

    private static func systemAvailableBytes() -> Int? {
        #if os(iOS) || os(tvOS) || os(visionOS)
        // Zero means either "not an app" or "over the limit", so treat it as unknown.
        let bytes = os_proc_available_memory()
        return bytes > 0 ? Int(clamping: bytes) : nil
        #else
        return nil
        #endif
    }
}
