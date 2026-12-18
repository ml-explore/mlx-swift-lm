// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLMCommon
import XCTest

/// Counts the requests a `URLSession` starts and lets them through.
private final class RequestCounter: URLProtocol {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var requests = 0

    static var count: Int { lock.withLock { requests } }
    static func reset() { lock.withLock { requests = 0 } }

    override class func canInit(with request: URLRequest) -> Bool {
        lock.withLock { requests += 1 }
        return false
    }
}

final class HubDownloaderCacheIntegrationTests: XCTestCase {
    /// `useLatest: false` must serve a cached snapshot without asking the Hub.
    func testCachedSnapshotNeedsNoRequestUnlessLatestIsAsked() async throws {
        let cacheDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("hub-downloader-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cacheDirectory) }
        let configuration = URLSessionConfiguration.default
        configuration.protocolClasses =
            [RequestCounter.self] + (configuration.protocolClasses ?? [])
        let downloader = #hubDownloader(
            HubClient(
                session: URLSession(configuration: configuration),
                cache: HubCache(cacheDirectory: cacheDirectory)))

        func download(useLatest: Bool) async throws -> (URL, requests: Int) {
            RequestCounter.reset()
            let directory = try await downloader.download(
                id: "mlx-community/Qwen3-0.6B-4bit", revision: nil, matching: ["config.json"],
                useLatest: useLatest, progressHandler: { _ in })
            return (directory, RequestCounter.count)
        }

        // The first call downloads from the branch.
        let (first, firstRequests) = try await download(useLatest: false)
        XCTAssertGreaterThan(firstRequests, 0)
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: first.appendingPathComponent("config.json").path))

        // The second call reads the cached commit's file list from the Hub once and keeps it.
        let (second, _) = try await download(useLatest: false)
        XCTAssertEqual(second, first)

        let (third, thirdRequests) = try await download(useLatest: false)
        XCTAssertEqual(third, first)
        XCTAssertEqual(thirdRequests, 0)

        let (latest, latestRequests) = try await download(useLatest: true)
        XCTAssertEqual(latest, first)
        XCTAssertGreaterThan(latestRequests, 0)
    }
}
