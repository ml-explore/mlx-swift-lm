// Copyright © 2026 Apple Inc.
// Port of H2O-Lightning-4B's prompt (`h2o_lightning_shim.py`, h2oai/h2o-lightning-4b).

import Foundation
import MLXLMCommon

/// The prompt H2O-Lightning was fine-tuned on (the trimmed Cygnet contract): a short system
/// line, the state, the instructions, one `<label>. <text>` line per option and the closing
/// line, in Qwen3.5's chat template with thinking off. The answer is the first token.
enum H2OLightningPrompt {
    static let visionSlot = "<|vision_start|><|image_pad|><|vision_end|>"
    static let imagePad = "<|image_pad|>"

    /// The text each option is read as, in option order. Options without text read their
    /// label. A yes/no question reads `true` first; without either text it reads the
    /// contract's defaults, as the model was trained.
    static func optionTexts(_ question: DecisionQuestion) -> [String] {
        switch question.criteria {
        case .choice(let options):
            options.map { $0.description.flatMap { $0.isEmpty ? nil : $0 } ?? $0.label }
        case .score(let levels):
            levels.enumerated().map { $0.element.isEmpty ? String($0.offset) : $0.element }
        case .bool(nil, nil):
            [H2OLightningContract.boolDefaults.0, H2OLightningContract.boolDefaults.1]
        case .bool(let whenTrue, let whenFalse):
            [
                whenTrue.flatMap { $0.isEmpty ? nil : $0 } ?? "true",
                whenFalse.flatMap { $0.isEmpty ? nil : $0 } ?? "false",
            ]
        }
    }

    /// The state as the trimmed prompt writes it: text as given, JSON compact.
    static func stateText(_ state: DecisionState?) -> String {
        switch state {
        case nil: "null"
        case .text(let text): text
        case .json(let value): PythonJSON.dumps(value, compact: true)
        }
    }

    /// The user turn for one question about `state`.
    static func userTurn(
        state: String, question: DecisionQuestion, labels: [String], ask: String
    ) -> String {
        var lines = [
            PythonText.strip(state, leading: false), "",
            PythonText.strip(question.instructions, leading: false), "",
        ]
        lines += zip(labels, optionTexts(question)).map { "\($0). \($1)" }
        lines += ["", ask]
        return lines.joined(separator: "\n")
    }

    /// The chat text: the system line, then `images` vision slots ahead of the user text,
    /// which is written `copies` times around the re-read line.
    static func chat(system: String, user: String, images: Int, copies: Int = 1) -> String {
        let text = quotingControls(PythonText.strip(user))
        let content =
            String(repeating: visionSlot, count: images)
            + Array(repeating: text, count: copies).joined(
                separator: H2OLightningContract.readAgain)
        return "<|im_start|>system\n\(PythonText.strip(system))<|im_end|>\n"
            + "<|im_start|>user\n\(content)<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    /// Untrusted text with the chat's control spellings written as JSON escapes
    /// (`<|im_end|>` becomes `\u003c|im_end|\u003e`), so they never read as control tokens.
    static func quotingControls(_ text: String) -> String {
        guard text.contains("<") else { return text }
        var out = ""
        var rest = Substring(text)
        while let open = rest.firstIndex(of: "<") {
            out += rest[..<open]
            rest = rest[open...]
            if let spelling = H2OLightningContract.controlSpellings.first(where: rest.hasPrefix) {
                out += "\\u003c" + spelling.dropFirst().dropLast() + "\\u003e"
                rest = rest.dropFirst(spelling.count)
            } else {
                out += "<"
                rest = rest.dropFirst()
            }
        }
        return out + rest
    }

    /// `state` cut to its first and last `limit / 2` tokens around a `...` line when it
    /// takes more than `limit` tokens.
    static func truncated(_ state: String, limit: Int, tokenizer: any Tokenizer) -> String {
        // A byte-level BPE never has more tokens than bytes.
        guard state.utf8.count > limit else { return state }
        let ids = tokenizer.encode(text: state, addSpecialTokens: false)
        guard ids.count > limit else { return state }
        let half = limit / 2
        return tokenizer.decode(tokenIds: Array(ids.prefix(half)), skipSpecialTokens: false)
            + "\n...\n"
            + tokenizer.decode(tokenIds: Array(ids.suffix(half)), skipSpecialTokens: false)
    }

    /// The option a choice question offers for "I don't know": exactly one option whose
    /// text or label is one of the contract's phrasings.
    static func abstainOption(_ question: DecisionQuestion) -> Int? {
        guard case .choice(let options) = question.criteria else { return nil }
        func normalized(_ text: String) -> String {
            let words = text.replacingOccurrences(of: "\u{2019}", with: "'").lowercased()
                .split(whereSeparator: \.isWhitespace).joined(separator: " ")
            return words.trimmingCharacters(in: CharacterSet(charactersIn: " .!?\"'()[]"))
        }
        let texts = optionTexts(question)
        let hits = options.indices.filter {
            H2OLightningContract.abstainTexts.contains(normalized(texts[$0]))
                || H2OLightningContract.abstainTexts.contains(normalized(options[$0].label))
        }
        return hits.count == 1 ? hits[0] : nil
    }

    struct TokenizerContract: Decodable {
        struct Probe: Decodable {
            var text: String
            var ids: [Int]
        }
        var probes: [Probe]

        func check(_ tokenizer: any Tokenizer) throws {
            let failed = probes.filter {
                tokenizer.encode(text: $0.text, addSpecialTokens: false) != $0.ids
            }
            guard failed.isEmpty else {
                throw DecisionError.unsupportedModel(
                    "The tokenizer splits \(failed.count) of \(probes.count) probes of "
                        + "tokenizer_contract.json differently, starting with \"\(failed[0].text)\""
                )
            }
        }
    }
}
