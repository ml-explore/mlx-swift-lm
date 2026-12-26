// Copyright © 2024 Apple Inc.

import Foundation

enum LoRADataError: LocalizedError {
    case fileNotFound(URL, String)
    case missingText(URL, line: Int)

    var errorDescription: String? {
        switch self {
        case .fileNotFound(let directory, let name):
            return String(
                localized: "Could not find data file '\(name)' in directory '\(directory.path())'.")
        case .missingText(let url, let line):
            return String(
                localized:
                    "Line \(line) of '\(url.lastPathComponent)' has no \"text\" value. Each line must be an object with the whole sample in \"text\"."
            )
        }
    }
}

/// Load a LoRA data file.
///
/// Given a directory and a base name, e.g. `train`, this will load a `.jsonl` or `.txt` file
/// if possible.
public func loadLoRAData(directory: URL, name: String) throws -> [String] {
    let extensions = ["jsonl", "txt"]

    for ext in extensions {
        let url = directory.appending(component: "\(name).\(ext)")
        if FileManager.default.fileExists(atPath: url.path()) {
            return try loadLoRAData(url: url)
        }
    }

    throw LoRADataError.fileNotFound(directory, name)
}

/// Load a .txt or .jsonl file and return the contents
///
/// Each line of a `.txt` file is a sample. Each line of a `.jsonl` file is an object with the
/// sample in `text`. Other formats, such as `messages` or `prompt` and `completion`, throw: render
/// them with the model's chat template first.
public func loadLoRAData(url: URL) throws -> [String] {
    switch url.pathExtension {
    case "jsonl":
        return try loadJSONL(url: url)

    case "txt":
        return try loadLines(url: url)

    default:
        fatalError("Unable to load data file, unknown type: \(url)")

    }
}

func loadJSONL(url: URL) throws -> [String] {

    struct Line: Codable {
        let text: String?
    }

    return try String(contentsOf: url)
        .split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        .enumerated()
        .filter { !$0.element.allSatisfy(\.isWhitespace) }
        .map { index, line in
            guard let text = try? JSONDecoder().decode(Line.self, from: Data(line.utf8)).text else {
                throw LoRADataError.missingText(url, line: index + 1)
            }
            return text
        }
}

func loadLines(url: URL) throws -> [String] {
    try String(contentsOf: url)
        .components(separatedBy: .newlines)
        .filter { !$0.isEmpty }
}
