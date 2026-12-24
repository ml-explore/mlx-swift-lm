// Copyright © 2026 Apple Inc.

import Foundation
import HuggingFace
import Testing

struct HubRateLimitTests {
    private func failure(_ status: Int, headers: [String: String] = [:]) throws -> HTTPClientError {
        let response = try #require(
            HTTPURLResponse(
                url: URL(fileURLWithPath: "/snapshot"), statusCode: status,
                httpVersion: nil, headerFields: headers))
        return .responseError(response: response, detail: "fixture")
    }

    @Test(arguments: [
        (["RateLimit": #""api";r=0;t=23"#], 24),
        (["RateLimit": #""resolvers";r=0; t=300"#], 300),
        (["RateLimit": #""api";r=0;t=23"#, "Retry-After": "7"], 7),
        ([:], 5),
    ])
    func retriesAfterHubReset(headers: [String: String], seconds: Int) async throws {
        let error = try failure(429, headers: headers)
        var delays = [Duration]()
        var attempts = 0
        let result = try await withHubRateLimitRetry(sleep: { delays.append($0) }) {
            attempts += 1
            if attempts == 1 { throw error }
            return "snapshot"
        }
        #expect(result == "snapshot")
        #expect(attempts == 2)
        #expect(delays == [.seconds(seconds)])
    }

    @Test func persistentLimitRethrowsAfterOneRetry() async throws {
        let error = try failure(429, headers: ["Retry-After": "3"])
        var delays = [Duration]()
        var attempts = 0
        await #expect(throws: error) {
            try await withHubRateLimitRetry(sleep: { delays.append($0) }) {
                attempts += 1
                throw error
            }
        }
        #expect(attempts == 2)
        #expect(delays == [.seconds(3)])
    }

    @Test func doesNotRetryOtherErrorsOrWaitBeyondOneWindow() async throws {
        for error in [
            try failure(403), try failure(429, headers: ["Retry-After": "301"]),
            try failure(429, headers: ["RateLimit": #""api";r=0;t=-1"#]),
        ] {
            await #expect(throws: error) {
                try await withHubRateLimitRetry(sleep: { _ in Issue.record("Unexpected retry") }) {
                    throw error
                }
            }
        }
    }

    @Test func cancellationStopsTheRetry() async throws {
        let error = try failure(429)
        var attempts = 0
        await #expect(throws: CancellationError.self) {
            try await withHubRateLimitRetry(sleep: { _ in throw CancellationError() }) {
                attempts += 1
                throw error
            }
        }
        #expect(attempts == 1)
    }
}
