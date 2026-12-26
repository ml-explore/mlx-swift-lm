// Copyright © 2026 Apple Inc.

import Foundation
import MLXLLM
import Testing

struct LoRADataTests {

    /// The samples of a `.jsonl` file with these lines.
    static func load(_ lines: [String], separator: String = "\n") throws -> [String] {
        let url = FileManager.default.temporaryDirectory
            .appending(component: "\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        try lines.joined(separator: separator).write(to: url, atomically: true, encoding: .utf8)
        return try loadLoRAData(url: url)
    }

    @Test func `text lines load in order and blank lines are skipped`() throws {
        let samples = try Self.load([#"{"text": "one"}"#, "", #"{"text": "two", "id": 2}"#, ""])
        #expect(samples == ["one", "two"])
        #expect(try Self.load([#"  {"text": "one"}"#, "  "]) == ["one"])
    }

    @Test(arguments: [
        #"{"messages": [{"role": "user", "content": "hi"}]}"#,
        #"{"prompt": "hi", "completion": "hello"}"#,
        #"["text"]"#,
        #"{"text": "two""#,
    ])
    func `a line in another format throws with its number`(line: String) throws {
        for separator in ["\n", "\r\n"] {
            let error = try #require(throws: (any Error).self) {
                try Self.load([#"{"text": "one"}"#, "", line], separator: separator)
            }
            #expect(error.localizedDescription.contains("Line 3"))
        }
    }
}
