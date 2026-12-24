// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import IntegrationTestHelpers
import MLX
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

/// Retry only the download, never model loading, generation or assertions.
func withHubRateLimitRetry<T>(
    sleep: (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
    _ download: () async throws -> T
) async throws -> T {
    do {
        return try await download()
    } catch let error as HTTPClientError {
        guard case .responseError(let response, _) = error, response.statusCode == 429 else {
            throw error
        }

        // The Hub's RateLimit field gives seconds to reset in t. Allow for rounding
        // without waiting longer than one five-minute window.
        let delay: Int
        if let retryAfter = response.value(forHTTPHeaderField: "Retry-After") {
            guard let seconds = Int(retryAfter), (0 ... 300).contains(seconds) else { throw error }
            delay = max(1, seconds)
        } else if let reset = response.value(forHTTPHeaderField: "RateLimit")?
            .split(separator: ";").map({ $0.trimmingCharacters(in: .whitespaces) })
            .first(where: { $0.hasPrefix("t=") })
        {
            guard let seconds = Int(reset.dropFirst(2)), (0 ... 300).contains(seconds) else {
                throw error
            }
            delay = min(300, seconds + 1)
        } else {
            delay = 5
        }

        print("Hub rate limit (HTTP 429). Retrying once in \(delay)s.")
        try await sleep(.seconds(delay))
        return try await download()
    }
}

private struct TestHubDownloader: Downloader {
    private let hub: any Downloader = #hubDownloader()

    func download(
        id: String, revision: String?, matching patterns: [String], useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        try await withHubRateLimitRetry {
            try await hub.download(
                id: id, revision: revision, matching: patterns, useLatest: useLatest,
                progressHandler: progressHandler)
        }
    }
}

let testHubDownloader: any Downloader = TestHubDownloader()

/// Singleton instance
let models = IntegrationTestModels(
    downloader: testHubDownloader,
    tokenizerLoader: #huggingFaceTokenizerLoader()
)

/// True when the GPU can hold the Gemma 4 31B 8-bit target (~31 GB) and its drafter.
/// Every test that loads the 31B target must be gated on this.
func gemma31BEnabled() -> Bool {
    Memory.memoryLimit > 35 * 1024 * 1024 * 1024
}

/// A test Suite that is serialized.  All inner types
/// will be serialized with respect to each other.
///
/// This is important because loading models is very resource
/// intensive and we don't want to try and load them all at once.
/// Test suites that load models should be inner types and can be
/// written like this (this particular pattern lets you write
/// the suite without excessive indentation):
///
/// ```swift
/// extension ModelLoadingSuite {
///     @Suite(.serialized) struct Gemma4EseriesLoadIntegrationTests {}
/// }
///
/// extension ModelLoadingSuite.Gemma4EseriesLoadIntegrationTests {
///
///     @Test func someTestThatLoadsAModel() { ...
/// ```
///
/// Load models through `models` or `TestModelManager.shared` so only one
/// model is in memory at a time.
@Suite(.serialized) struct ModelLoadingSuite {
}
