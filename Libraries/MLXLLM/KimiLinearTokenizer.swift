import Foundation
import MLXLMCommon

/// Kimi Linear ships ranked byte sequences and the chat template separately.
struct KimiLinearTokenizer: Tokenizer {
    var largestID: Int { names.keys.max() ?? bytes.count - 1 }

    private let ranks: [Data: Int]
    private let bytes: [Data]
    private let special: [String: Int]
    private let names: [Int: String]
    private let markers: NSRegularExpression
    private let pattern: NSRegularExpression
    let bosToken: String?
    let eosToken: String?
    let unknownToken: String?

    static func load(
        from directory: URL, modelType: String, using loader: any TokenizerLoader
    ) async throws -> any Tokenizer {
        let files = FileManager.default
        let vocabulary = directory.appendingPathComponent("tiktoken.model")
        guard modelType == "kimi_linear", files.fileExists(atPath: vocabulary.path),
            !files.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path)
        else { return try await loader.load(from: directory) }

        return try Self(
            vocabulary: Data(contentsOf: vocabulary, options: .mappedIfSafe),
            config: Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")))
    }

    private struct Config: Decodable {
        struct Token: Decodable { let content: String }
        let addedTokensDecoder: [Int: Token]
        let bosToken: String
        let eosToken: String
        let unkToken: String?
    }

    init(vocabulary: Data, config: Data) throws {
        let invalid = ModelFactoryError.invalidConfiguration("Invalid Kimi Linear tokenizer")
        guard config.count <= 4 * 1024 * 1024 else { throw invalid }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let settings = try decoder.decode(Config.self, from: config)
        var ranks = [Data: Int]()
        var bytes = [Data]()
        guard vocabulary.count <= 32 * 1024 * 1024, settings.addedTokensDecoder.count <= 512
        else { throw invalid }
        for line in vocabulary.split(separator: 10) {
            let fields = line.split(separator: 32)
            guard fields.count == 2,
                let token = Data(base64Encoded: Data(fields[0])), !token.isEmpty,
                let rank = Int(String(decoding: fields[1], as: UTF8.self)), rank == bytes.count,
                ranks.updateValue(rank, forKey: token) == nil
            else { throw invalid }
            bytes.append(token)
        }
        guard (UInt8.min ... UInt8.max).allSatisfy({ ranks[Data([$0])] != nil })
        else { throw invalid }
        let names = settings.addedTokensDecoder.mapValues(\.content)
        var special = [String: Int]()
        for (id, name) in names {
            guard id >= bytes.count, !name.isEmpty, name.utf8.count <= 256,
                special.updateValue(id, forKey: name) == nil
            else { throw invalid }
        }
        let required = [
            settings.bosToken, settings.eosToken, "<|im_user|>", "<|im_assistant|>",
            "<|im_system|>", "<|im_middle|>", "<|im_end|>", "<|tool_calls_section_begin|>",
            "<|tool_calls_section_end|>", "<|tool_call_begin|>", "<|tool_call_end|>",
            "<|tool_call_argument_begin|>",
        ]
        guard required.allSatisfy({ special[$0] != nil }) else { throw invalid }

        markers = try NSRegularExpression(
            pattern: special.keys.sorted { $0.count > $1.count }
                .map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
        self.ranks = ranks
        self.bytes = bytes
        self.special = special
        self.names = names
        bosToken = settings.bosToken
        eosToken = settings.eosToken
        unknownToken = settings.unkToken

        // The two case-sensitive alternatives exclude Han, which forms runs of its own.
        let upper = #"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"#
        let lower = #"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"#
        let prefix = #"[^\r\n\p{L}\p{N}]?"#
        let suffix = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
        pattern = try NSRegularExpression(
            pattern: [
                #"[\p{Han}]+"#, prefix + upper + "*" + lower + "+" + suffix,
                prefix + upper + "+" + lower + "*" + suffix, #"\p{N}{1,3}"#,
                #" ?[^\s\p{L}\p{N}]+[\r\n]*"#, #"\s*[\r\n]+"#, #"\s+(?!\S)"#, #"\s+"#,
            ].joined(separator: "|"))
    }

    private func append(_ piece: Data, to ids: inout [Int]) {
        if let rank = ranks[piece] {
            ids.append(rank)
            return
        }
        // A Han run can span the whole prompt. Order adjacent pairs by rank, then
        // byte offset, and only rescore the neighbors of each merge.
        let n = piece.count
        var next = Array(1 ... n)
        var previous = Array(-1 ..< n - 1)
        var candidates = IndexSet()
        func score(_ i: Int) -> Int? {
            guard i >= 0, next[i] < n,
                let rank = ranks[piece[i ..< next[next[i]]]]
            else { return nil }
            return rank * n + i
        }
        for i in 0 ..< n {
            if let key = score(i) { candidates.insert(key) }
        }
        while let key = candidates.first {
            candidates.remove(key)
            let i = key % n
            let j = next[i]
            if let left = score(previous[i]) { candidates.remove(left) }
            if let right = score(j) { candidates.remove(right) }
            next[i] = next[j]
            if next[i] < n { previous[next[i]] = i }
            if let left = score(previous[i]) { candidates.insert(left) }
            if let right = score(i) { candidates.insert(right) }
        }
        var i = 0
        while i < n {
            ids.append(ranks[piece[i ..< next[i]]]!)
            i = next[i]
        }
    }

    private func ordinary(_ text: String) -> [Int] {
        let source = text as NSString
        var ids = [Int]()
        pattern.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) {
            match, _, _ in
            if let match { append(Data(source.substring(with: match.range).utf8), to: &ids) }
        }
        return ids
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let source = text as NSString
        var ids = [Int]()
        var start = 0
        for match in markers.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            ids += ordinary(source.substring(with: NSRange(start ..< match.range.location)))
            if let id = special[source.substring(with: match.range)] { ids.append(id) }
            start = NSMaxRange(match.range)
        }
        ids += ordinary(source.substring(from: start))
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var data = Data()
        for id in tokenIds {
            if bytes.indices.contains(id) {
                data.append(bytes[id])
            } else if !skipSpecialTokens, let name = names[id] {
                data.append(contentsOf: name.utf8)
            }
        }
        return String(decoding: data, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? { special[token] ?? ranks[Data(token.utf8)] }

    func convertIdToToken(_ id: Int) -> String? {
        if bytes.indices.contains(id) { return String(data: bytes[id], encoding: .utf8) }
        return names[id]
    }

    /// Separates the items of compact JSON as `tojson` does in the chat template.
    private static func spaced(_ json: String) -> String {
        var result = ""
        var quoted = false
        var escaped = false
        for character in json.unicodeScalars {
            result.unicodeScalars.append(character)
            if escaped {
                escaped = false
            } else if quoted, character == "\\" {
                escaped = true
            } else if character == "\"" {
                quoted.toggle()
            } else if !quoted, character == "," || character == ":" {
                result.append(" ")
            }
        }
        return result
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        typealias Object = [String: any Sendable]
        var ids = [Int]()
        func marker(_ name: String) { ids.append(special["<|\(name)|>"]!) }
        func text(_ value: String) { ids += ordinary(value) }
        func json(_ value: Any, spaced: Bool = false) throws -> String {
            guard JSONSerialization.isValidJSONObject(value) else {
                throw ModelFactoryError.invalidConfiguration("Invalid Kimi tool JSON")
            }
            let compact = String(
                decoding: try JSONSerialization.data(
                    withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes]),
                as: UTF8.self)
            return spaced ? Self.spaced(compact) : compact
        }
        var callIDs = [String: String]()
        var callCount = 0
        if let tools, !tools.isEmpty {
            marker("im_system")
            text("tool_declare")
            marker("im_middle")
            text(try json(tools))
            marker("im_end")
        }
        for message in messages {
            let role = message["role"] as? String ?? "system"
            marker(role == "assistant" || role == "user" ? "im_\(role)" : "im_system")
            text(message["name"] as? String ?? role)
            marker("im_middle")
            var content = message["content"] as? String ?? ""
            if let parts = message["content"] as? [Object] {
                content = parts.compactMap { $0["text"] as? String }.joined()
            }
            if role == "tool" {
                let id = message["tool_call_id"] as? String ?? ""
                content = "## Return of \(callIDs[id] ?? id)\n" + content
            }
            text(content)
            if role == "assistant", let calls = message["tool_calls"] as? [Object], !calls.isEmpty {
                marker("tool_calls_section_begin")
                for call in calls {
                    let function = call["function"] as? Object ?? call
                    let name = function["name"] as? String ?? ""
                    marker("tool_call_begin")
                    // Chat clients may supply opaque IDs. Kimi reads the function name from the ID
                    // and numbers the calls through the whole conversation.
                    let original = call["id"] as? String ?? ""
                    let prefix = "functions.\(name):"
                    let id = original.hasPrefix(prefix) ? original : prefix + String(callCount)
                    callCount += 1
                    if !original.isEmpty { callIDs[original] = id }
                    text(id)
                    marker("tool_call_argument_begin")
                    if let arguments = function["arguments"] as? String {
                        text(arguments)
                    } else {
                        text(try json(function["arguments"] ?? Object(), spaced: true))
                    }
                    marker("tool_call_end")
                }
                marker("tool_calls_section_end")
            }
            marker("im_end")
        }
        if additionalContext?["add_generation_prompt"] as? Bool != false {
            marker("im_assistant")
            text("assistant")
            marker("im_middle")
        }
        return ids
    }
}
