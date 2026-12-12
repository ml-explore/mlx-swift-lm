// Copyright © 2026 Apple Inc.

/// Incrementally removes configured stop strings from streamed text.
///
/// The filter retains only a suffix that could still become a stop string, so
/// callers can stream all text known to be safe without exposing a partial
/// terminator.
struct StopStringFilter {
    let stopStrings: [String]
    /// The stop strings with a character of several scalars, such as "\r\n", which comparing
    /// characters alone can miss.
    let multiScalarStopStrings: Set<String>
    var buffer = ""
    var stopped = false

    init(stopStrings: Set<String>) {
        self.stopStrings = stopStrings.filter { !$0.isEmpty }.sorted {
            if $0.count == $1.count {
                return $0 < $1
            }
            return $0.count > $1.count
        }
        multiScalarStopStrings = Set(
            self.stopStrings.filter { $0.unicodeScalars.count != $0.count })
    }

    var isEnabled: Bool {
        !stopStrings.isEmpty
    }

    mutating func process(_ chunk: String) -> (text: String?, stopped: Bool) {
        guard !stopped else {
            return (nil, true)
        }
        guard isEnabled else {
            return (chunk.isEmpty ? nil : chunk, false)
        }

        buffer += chunk

        if let stopRange = earliestStopRange(in: buffer) {
            let text = String(buffer[..<stopRange.lowerBound])
            buffer = ""
            stopped = true
            return (text.isEmpty ? nil : text, true)
        }

        let scalars = buffer.unicodeScalars
        let suffixLength = longestStopPrefixSuffixLength(in: buffer)
        let emitEnd = scalars.index(scalars.endIndex, offsetBy: -suffixLength)
        let text = String(scalars[..<emitEnd])
        buffer = String(scalars[emitEnd...])
        return (text.isEmpty ? nil : text, false)
    }

    mutating func finish() -> String? {
        guard isEnabled, !stopped, !buffer.isEmpty else {
            return nil
        }
        let text = buffer
        buffer = ""
        return text
    }

    private func earliestStopRange(in text: String) -> Range<String.Index>? {
        var earliest: Range<String.Index>?
        for stopString in stopStrings {
            // A stop string can sit inside a character of the text, as "\n" does in "\r\n",
            // where comparing characters does not find it. Comparing scalars does, so the text
            // stops at the same place however it was split into chunks.
            let ranges = [
                text.range(of: stopString), Self.scalarRange(of: stopString, in: text),
            ].compactMap { $0 }
            guard let range = ranges.min(by: { $0.lowerBound < $1.lowerBound }) else {
                continue
            }
            if let current = earliest {
                if range.lowerBound < current.lowerBound {
                    earliest = range
                }
            } else {
                earliest = range
            }
        }
        return earliest
    }

    /// The first place the scalars of `stopString` appear in `text`.
    private static func scalarRange(of stopString: String, in text: String) -> Range<String.Index>?
    {
        let scalars = text.unicodeScalars
        let pattern = Array(stopString.unicodeScalars)
        guard let first = pattern.first, scalars.count >= pattern.count else { return nil }
        var start = scalars.startIndex
        let lastStart = scalars.index(scalars.endIndex, offsetBy: -pattern.count)
        while start <= lastStart {
            if scalars[start] == first {
                let end = scalars.index(start, offsetBy: pattern.count)
                if scalars[start ..< end].elementsEqual(pattern) { return start ..< end }
            }
            start = scalars.index(after: start)
        }
        return nil
    }

    /// The number of trailing Unicode scalars of `text` that could begin a stop string.
    ///
    /// Characters compare under canonical equivalence, as `earliestStopRange` matches, but
    /// "\r\n" is one character, so its "\r" alone is found only by comparing scalars.
    private func longestStopPrefixSuffixLength(in text: String) -> Int {
        let scalars = text.unicodeScalars
        var longest = 0
        for stopString in stopStrings {
            let maxCharacters = Swift.min(text.count, stopString.count - 1)
            for length in stride(from: maxCharacters, to: 0, by: -1)
            where text.suffix(length) == stopString.prefix(length) {
                longest = Swift.max(longest, text.suffix(length).unicodeScalars.count)
                break
            }
            guard multiScalarStopStrings.contains(stopString) else { continue }
            let stopScalars = stopString.unicodeScalars
            let maxScalars = Swift.min(scalars.count, stopScalars.count - 1)
            for length in stride(from: maxScalars, through: longest + 1, by: -1)
            where scalars.suffix(length).elementsEqual(stopScalars.prefix(length)) {
                longest = length
                break
            }
        }
        return longest
    }
}
