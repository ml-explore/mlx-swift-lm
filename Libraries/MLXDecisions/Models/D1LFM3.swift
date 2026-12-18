// Copyright © 2026 Apple Inc.
// Port of LiquidAI's d1-2B reference code (LiquidAI/d1-2B on the Hugging Face Hub).

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - Checkpoint settings

/// The `d1_*` keys of a d1-2B `config.json`.
struct D1LFM3Configuration: Equatable, Sendable {
    /// The most questions read together after one state.
    var setSize: Int
    /// The option code scheme past 26 options.
    var codes: Int
}

extension D1LFM3Configuration: Decodable {
    private enum CodingKeys: String, CodingKey {
        case setSize = "d1_set_size"
        case codes = "d1_codes"
    }

    /// A missing key reads the reference's default: 4 and 1. `DecisionDescriptor` has already
    /// required `d1_attention` to be `set`.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        setSize = try container.decodeIfPresent(Int.self, forKey: .setSize) ?? 4
        guard (2 ... 128).contains(setSize) else {
            throw ModelFactoryError.invalidConfiguration("d1_set_size must be between 2 and 128")
        }
        codes = try container.decodeIfPresent(Int.self, forKey: .codes) ?? 1
    }
}

/// The temperature of `calibration.json`. Option scores are divided by it.
struct D1LFM3Calibration: Decodable {
    var temperature: Double

    private enum CodingKeys: String, CodingKey {
        case temperature = "default"
        case temperatures
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        temperature = try container.decodeIfPresent(Double.self, forKey: .temperature) ?? 1
        guard temperature.isFinite, temperature > 0 else {
            throw ModelFactoryError.invalidConfiguration(
                "calibration.json: default must be finite and positive")
        }
        // No released checkpoint has per-question temperatures to test against.
        guard try container.decode([String: Double].self, forKey: .temperatures).isEmpty else {
            throw DecisionError.unsupportedModel(
                "calibration.json: per-question temperatures are not supported.")
        }
    }
}

/// The special tokens of `tokenizer.json`.
struct D1LFM3SpecialTokens: Decodable {
    var names: [String]

    private enum CodingKeys: String, CodingKey {
        case addedTokens = "added_tokens"
    }

    private struct AddedToken: Decodable {
        var content: String
        var special: Bool
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        names = try container.decode([AddedToken].self, forKey: .addedTokens)
            .filter(\.special).map(\.content)
    }
}

// MARK: - Prompt

/// One packed sequence: the state, then each question up to its answer slot.
struct D1LFM3Row: Equatable, Sendable {
    var ids: [Int]
    /// Each token's question, counted from 1; -1 on the state.
    var question: [Int]
    /// The index of each question's last token.
    var slots: [Int]
}

/// The d1-2B prompt, packing and mask (`prompt.py`, `attention.py`).
enum D1LFM3Prompt {
    static let lead = "<think></think>"
    static let header = "QUESTION:\n"

    /// `text` with U+200B after the first code point of every special token in it, so that it
    /// no longer encodes to the token. `specialTokens` come from `D1LFM3SpecialTokens`.
    static func plain(_ text: String, specialTokens: [String]) -> String {
        // A name this short, or with U+200B, would still match after the break. Where two
        // names match, the reference takes the longest.
        let names = specialTokens.map { Array($0.unicodeScalars) }
            .filter { $0.count > 1 && !$0.contains("\u{200B}") }
            .sorted { $0.count > $1.count }
        var scalars = Array(text.unicodeScalars)
        var replaced = true
        // Another pass finds a token that overlapped one already broken.
        while replaced {
            replaced = false
            var out = [Unicode.Scalar]()
            var index = 0
            while index < scalars.count {
                if let name = names.first(where: { scalars[index...].starts(with: $0) }) {
                    out += [name[0], "\u{200B}"] + name.dropFirst()
                    index += name.count
                    replaced = true
                } else {
                    out.append(scalars[index])
                    index += 1
                }
            }
            scalars = out
        }
        return String(String.UnicodeScalarView(scalars))
    }

    /// Everything before the first question. With no state the header is left out too.
    static func prefixText(state: DecisionState?, bos: String, specialTokens: [String]) -> String {
        let body =
            state.map {
                "\(plain(D1Prompt.stateBlock($0), specialTokens: specialTokens))\n\(header)"
            } ?? ""
        return "\(bos)\(D1Prompt.imStart)user\n\(body)"
    }

    /// The question and the assistant header, up to the answer slot.
    static func suffixText(
        _ question: DecisionQuestion, aliases: [D1Prompt.Alias], specialTokens: [String]
    ) -> String {
        let body = D1Prompt.questionBlock(question, codes: aliases.map(\.code))
        return "\(plain(body, specialTokens: specialTokens))\(D1Prompt.imEnd)\n"
            + "\(D1Prompt.imStart)assistant\n\(lead)"
    }

    /// The prefix and first suffix encoded as one string, then `header` and each further suffix.
    static func row(
        prefix: String, suffixes: [String], header: String, tokenizer: any Tokenizer
    ) -> D1LFM3Row {
        func encode(_ text: String) -> [Int] {
            tokenizer.encode(text: text, addSpecialTokens: false)
        }
        var ids = encode(prefix + suffixes[0])
        // The reference counts the state this way. `encode(prefix).count` is one more when the
        // prefix's last token joins the first suffix.
        let stateLength = ids.count - encode(suffixes[0]).count
        var question =
            Array(repeating: -1, count: stateLength)
            + Array(repeating: 1, count: ids.count - stateLength)
        var slots = [ids.count - 1]
        for (index, suffix) in suffixes.dropFirst().enumerated() {
            let own = encode(header + suffix)
            ids += own
            question += Array(repeating: index + 2, count: own.count)
            slots.append(ids.count - 1)
        }
        return D1LFM3Row(ids: ids, question: question, slots: slots)
    }

    /// Full-attention visibility: the state sees every token, a question the state and itself.
    static func fullAttentionMask(question: [Int]) -> MLXFast.ScaledDotProductAttentionMaskMode {
        // One question sees everything. `nil` would mean causal to `LFM3AttentionMasks`.
        guard (question.max() ?? 0) > 1 else {
            return MLXFast.ScaledDotProductAttentionMaskMode.none
        }
        let group = MLXArray(question.map { Int32($0) })
        let query = group.expandedDimensions(axis: 1)
        let key = group.expandedDimensions(axis: 0)
        return .array((query .== key) .|| (query .< 0) .|| (key .< 0))
    }
}

// MARK: - Model

/// LiquidAI d1-2B: LFM3-VL weights that read up to 16 questions after one state.
///
/// ``DecisionModelFactory`` wraps the `LFM3VL` it loads from `lfm3_vl` checkpoints that name
/// `D1Model`; `VLMModelFactory` refuses them. Questions read together change each other's answers.
final class D1LFM3: Module, DecisionModel {
    /// The LFM3-VL model, a child module so that `train(false)` reaches it.
    let base: LFM3VL
    var configuration: D1LFM3Configuration
    var temperature: Double
    var specialTokens: [String]

    init(
        _ base: LFM3VL, configuration: D1LFM3Configuration, temperature: Double = 1,
        specialTokens: [String]
    ) {
        self.base = base
        self.configuration = configuration
        self.temperature = temperature
        self.specialTokens = specialTokens
        super.init()
    }

    var decisionCapabilities: DecisionCapabilities {
        DecisionCapabilities(
            questionKinds: [.choice, .score, .bool], media: [], maximumScoreLevels: 10)
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let (probabilities, inputTokens) = try probabilities(
            state: request.state, questions: request.questions.map(\.question),
            tokenizer: tokenizer)
        return DecisionProbabilities(probabilities: probabilities, inputTokens: inputTokens)
    }

    /// The request's sequences, `configuration.setSize` questions each, in request order.
    /// Each sequence starts with the state again.
    func rows(
        state: DecisionState?, questions: [DecisionQuestion], aliases: [[D1Prompt.Alias]],
        tokenizer: any Tokenizer
    ) -> [D1LFM3Row] {
        let prefix = D1LFM3Prompt.prefixText(
            state: state, bos: tokenizer.bosToken ?? "", specialTokens: specialTokens)
        let suffixes = zip(questions, aliases).map {
            D1LFM3Prompt.suffixText($0, aliases: $1, specialTokens: specialTokens)
        }
        return stride(from: 0, to: suffixes.count, by: configuration.setSize).map { start in
            D1LFM3Prompt.row(
                prefix: prefix,
                suffixes: Array(suffixes[start...].prefix(configuration.setSize)),
                header: state == nil ? "" : D1LFM3Prompt.header, tokenizer: tokenizer)
        }
    }

    /// Each question's option probabilities and the tokens read.
    func probabilities(
        state: DecisionState?, questions: [DecisionQuestion], tokenizer: any Tokenizer
    ) throws -> (probabilities: [[Double]], inputTokens: Int) {
        let aliases = try questions.map {
            try D1Prompt.aliases(for: $0, tokenizer: tokenizer, scheme: configuration.codes)
        }
        let groups = try zip(questions, aliases).map {
            try D1Prompt.readoutIDs($0, aliases: $1, tokenizer: tokenizer)
        }
        let rows = rows(state: state, questions: questions, aliases: aliases, tokenizer: tokenizer)
        var probabilities = [[Double]]()
        for row in rows {
            try Task.checkCancellation()
            let asked = groups[probabilities.count...].prefix(row.slots.count)
            let ids = Array(Set(asked.joined().joined())).sorted()
            let scores = slotScores(row, tokens: ids).asArray(Float.self)
            for (slot, options) in asked.enumerated() {
                let tempered = scores[slot * ids.count ..< (slot + 1) * ids.count].map {
                    Double($0) / temperature
                }
                probabilities.append(
                    D1Prompt.readout(
                        options,
                        logProbabilities: Dictionary(uniqueKeysWithValues: zip(ids, tempered))))
            }
        }
        return (probabilities, rows.reduce(0) { $0 + $1.ids.count })
    }

    /// Float32 scores `[row.slots.count, tokens.count]`: the output head's logits for `tokens`
    /// at each slot.
    func slotScores(_ row: D1LFM3Row, tokens: [Int]) -> MLXArray {
        let ids = MLXArray(row.ids.map { Int32($0) }).reshaped(1, row.ids.count)
        let masks = LFM3AttentionMasks(
            fullAttention: D1LFM3Prompt.fullAttentionMask(question: row.question))
        let hidden = base.languageModel.model(ids, masks: masks)
        let slots = hidden[0].take(MLXArray(row.slots.map { Int32($0) }), axis: 0)
        return base.languageModel.logits(slots)
            .take(MLXArray(tokens.map { Int32($0) }), axis: -1).asType(.float32)
    }
}

extension D1LFM3: ModelComponentsProviding {
    /// The components of the LFM3-VL model, at their paths in this model.
    var modelComponents: [ModelComponent: [CheckpointComponent]] {
        base.modelComponents.mapValues { parts in
            parts.map {
                CheckpointComponent(
                    name: $0.name, namespaces: $0.namespaces, destination: "base.\($0.destination)",
                    excludedNamespaces: $0.excludedNamespaces)
            }
        }
    }

    var onDemandComponents: [AnyOnDemandComponent] { base.onDemandComponents }
}
