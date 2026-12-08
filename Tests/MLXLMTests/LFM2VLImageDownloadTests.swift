// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXVLM

/// What a `HeldImageProtocol` request has seen.
private final class HeldRequest: @unchecked Sendable {
    private let lock = NSLock()
    private var startedValue = false
    private var stoppedValue = false
    private var answeredValue = false

    var started: Bool { lock.withLock { startedValue } }
    /// URLSession stopped the request before it was answered.
    var stopped: Bool { lock.withLock { stoppedValue } }

    func markStarted() {
        lock.withLock { startedValue = true }
    }

    func markStopped() {
        lock.withLock { if !answeredValue { stoppedValue = true } }
    }

    /// Whether the request may still be answered.
    func markAnswered() -> Bool {
        lock.withLock {
            defer { answeredValue = true }
            return !answeredValue && !stoppedValue
        }
    }
}

/// Polls `condition` until it holds or `limit` passes.
private func waitUntil(
    _ limit: Duration, _ condition: @Sendable () -> Bool
) async throws -> Bool {
    let deadline = ContinuousClock.now + limit
    while !condition() {
        guard ContinuousClock.now < deadline else { return false }
        try await Task.sleep(for: .milliseconds(10))
    }
    return true
}

/// Holds requests to `*.held.test` until they stop. A request that is never stopped gets a
/// 2x1 PNG after `fallback`, so a load that ignores cancellation still ends.
private final class HeldImageProtocol: URLProtocol, @unchecked Sendable {
    static let fallback = DispatchTimeInterval.seconds(30)
    static let png = Data(
        base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPgEpFjOJFi1AAABskCGzDccEoAAAAASUVORK5CYII="
    )!

    private static let lock = NSLock()
    nonisolated(unsafe) private static var requests: [String: HeldRequest] = [:]

    static func request(host: String) -> HeldRequest {
        lock.withLock {
            if let request = requests[host] { return request }
            let request = HeldRequest()
            requests[host] = request
            return request
        }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host?.hasSuffix(".held.test") ?? false
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    private var held: HeldRequest { Self.request(host: request.url?.host ?? "") }

    override func startLoading() {
        held.markStarted()
        DispatchQueue.global().asyncAfter(deadline: .now() + Self.fallback) { [self] in
            guard held.markAnswered(), let url = request.url,
                let response = HTTPURLResponse(
                    url: url, statusCode: 200, httpVersion: nil, headerFields: nil)
            else { return }
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Self.png)
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {
        held.markStopped()
    }
}

@Suite struct LFM2VLImageDownloadTests {
    @Test func cancellingStopsTheDownload() async throws {
        URLProtocol.registerClass(HeldImageProtocol.self)
        defer { URLProtocol.unregisterClass(HeldImageProtocol.self) }

        let host = "\(UUID().uuidString.lowercased()).held.test"
        let held = HeldImageProtocol.request(host: host)
        let processor = LFM2VLProcessor(
            LFM2VLProcessorConfiguration(settings: .init()), tokenizer: LFM2VLTestTokens.tokenizer)
        let image = UserInput.Image.url(try #require(URL(string: "http://\(host)/image.png")))
        let task = Task {
            _ = try await processor.prepare(input: UserInput(prompt: "Hi", images: [image]))
        }
        // Generous limits: a loaded machine can take a while to start the request.
        try #require(await waitUntil(.seconds(120)) { held.started })
        task.cancel()

        await #expect(throws: CancellationError.self) { try await task.value }
        // URLSession stops the request on its own queue.
        #expect(try await waitUntil(.seconds(60)) { held.stopped })
    }
}
