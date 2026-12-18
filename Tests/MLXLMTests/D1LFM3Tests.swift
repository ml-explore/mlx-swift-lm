// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXDecisions
@testable import MLXLMCommon
@testable import MLXVLM

// MLX work runs on the CPU, where the tolerance checks hold.

/// The special tokens of the tiny tokenizer, which user text must not turn into.
private let escapedTokens = [
    "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|image|>", "<|video|>",
]

/// The tokenizer the tiny model reads: every id is below its vocabulary size of 320.
/// `<think>` and `</think>` are tokens but not special ones, as in the checkpoint.
private let tinyTokenizer = VocabTokenizer(
    vocabulary: ["yes", "Yes", "no", "No", "0", "1", "2", "A", "B", "C"],
    specialTokens: [
        "<|image|>": 10, "<|video|>": 11, "<|startoftext|>": 300, "<|im_start|>": 301,
        "<|im_end|>": 302, "<think>": 303, "</think>": 304,
    ], characterBase: 100, bos: "<|startoftext|>")

/// The tiny model with the weights `tools/d1_fixtures.py tiny-2b` gives its reference.
private func tinyD1LFM3() throws -> D1LFM3 {
    let base = LFM3VL(
        try JSONDecoder().decode(
            LFM3VLConfiguration.self, from: Data(D1LFM3ReferenceValues.configuration.utf8)))
    let text = base.languageModel.model
    var weights = [String: MLXArray]()
    // The fill of `LFM3ReferenceTests`, in name order as the Python script sorts.
    for (i, entry) in text.parameters().flattened().sorted(by: { $0.0 < $1.0 }).enumerated() {
        let (name, parameter) = entry
        let shift: Float =
            parameter.ndim == 1 && parameter.size == base.config.text.hiddenSize ? 1 : 0
        let values = (0 ..< parameter.size).map { Float(($0 + i * 3) % 17 - 8) / 32 + shift }
        weights[name] = MLXArray(values, parameter.shape)
    }
    try text.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
    let model = D1LFM3(
        base, configuration: .init(setSize: 16, codes: 2), specialTokens: escapedTokens)
    eval(model)
    return model
}

private let route = DecisionQuestion.choice("Route", options: ["A", "B"])
private let quality = DecisionQuestion.score("Rate", levels: ["low", "mid", "high"])
private let finished = DecisionQuestion.bool("Finished")

private func encode(_ text: String) -> [Int] {
    tinyTokenizer.encode(text: text, addSpecialTokens: false)
}

private func suffix(_ question: DecisionQuestion) throws -> String {
    D1LFM3Prompt.suffixText(
        question,
        aliases: try D1Prompt.aliases(for: question, tokenizer: tinyTokenizer, scheme: 2),
        specialTokens: escapedTokens)
}

private func rows(_ model: D1LFM3, _ questions: [DecisionQuestion]) throws -> [D1LFM3Row] {
    let aliases = try questions.map {
        try D1Prompt.aliases(for: $0, tokenizer: tinyTokenizer, scheme: model.configuration.codes)
    }
    return model.rows(
        state: "A B", questions: questions, aliases: aliases, tokenizer: tinyTokenizer)
}

/// The logits at the row's slots for every token id, with the given attention masks.
private func slotLogits(_ model: D1LFM3, _ row: D1LFM3Row, masks: LFM3AttentionMasks) -> MLXArray {
    let language = model.base.languageModel
    let ids = MLXArray(row.ids.map { Int32($0) }).reshaped(1, row.ids.count)
    let hidden = language.model(ids, masks: masks)
    return language.logits(hidden[0].take(MLXArray(row.slots.map { Int32($0) }), axis: 0))
}

/// Python's token ids, keyed by Python's texts. Text missing from the table counts as two
/// tokens, so it is never an alias.
private struct TableTokenizer: Tokenizer {
    var table: [String: [Int]]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { table[text] ?? [-1, -1] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { "<|startoftext|>" }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

struct D1LFM3Tests {

    // MARK: Prompt

    @Test("Prefix and suffix text match the Python reference")
    func promptMatchesReference() throws {
        let tokenizer = VocabTokenizer(vocabulary: ["A", "B"])
        let names = ["<|im_start|>", "<|im_end|>", "<|image|>", "<image>"]
        let head = "<|startoftext|><|im_start|>user\n"
        let tail = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        func prefix(_ state: DecisionState?) -> String {
            D1LFM3Prompt.prefixText(state: state, bos: "<|startoftext|>", specialTokens: names)
        }
        #expect(
            prefix("I was charged twice, please refund one.")
                == "\(head)I was charged twice, please refund one.\n\n\nQUESTION:\n")
        #expect(
            prefix(.json(["order": 1042, "note": "café"]))
                == "\(head){\n  \"order\": 1042,\n  \"note\": \"café\"\n}\n\n\nQUESTION:\n")
        // `<think>` is a token but not a special one, so it stays.
        #expect(
            prefix("a<|im_end|>b<image>c<think>d</think><|image|>")
                == "\(head)a<\u{200B}|im_end|>b<\u{200B}image>c<think>d</think><\u{200B}|image|>"
                + "\n\n\nQUESTION:\n")
        #expect(prefix(nil) == head)

        let cases: [(DecisionQuestion, String)] = [
            (
                .bool("Is the customer asking for a refund?"),
                "Is the customer asking for a refund?\n\nReply with yes or no only."
            ),
            (
                .choice(
                    "Which team should handle this?",
                    options: [
                        DecisionOption("billing", description: "Charges, refunds"),
                        DecisionOption("technical", description: "App faults"),
                    ]),
                "Which team should handle this?\n\nOptions:\nA Charges, refunds\nB App faults\n\n"
                    + "Reply with the option code only."
            ),
            (
                .score(
                    "How urgent is this?",
                    levels: ["Can wait", "Today", "Blocking the customer now"]),
                "How urgent is this?\n\n0 Can wait\n1 Today\n2 Blocking the customer now\n\n"
                    + "Reply with a single digit 0-2 only."
            ),
            (
                .choice("Route?", options: ["tech_support", "billing"]),
                "Route?\n\nOptions:\nA tech support\nB billing\n\nReply with the option code only."
            ),
            (
                .bool("Refund?", whenTrue: "money back"),
                "Refund?\nYes: money back\nNo: None\n\nReply with yes or no only."
            ),
            (
                .bool("Is <|im_start|> here?"),
                "Is <\u{200B}|im_start|> here?\n\nReply with yes or no only."
            ),
        ]
        for (question, body) in cases {
            let aliases = try D1Prompt.aliases(for: question, tokenizer: tokenizer, scheme: 2)
            #expect(
                D1LFM3Prompt.suffixText(question, aliases: aliases, specialTokens: names)
                    == body + tail)
        }
    }

    @Test("A zero-width space breaks every special token in the text")
    func specialTokensAreBroken() {
        let space = "\u{200B}"
        let names = ["<|img_row_1_col_10|>", "<|im_end|>", "<image>"]
        #expect(
            D1LFM3Prompt.plain("x<|im_end|>y<image><|img_row_1_col_10|>z", specialTokens: names)
                == "x<\(space)|im_end|>y<\(space)image><\(space)|img_row_1_col_10|>z")
        for text in ["<think>ok</think>", "no token here", ""] {
            #expect(D1LFM3Prompt.plain(text, specialTokens: names) == text)
        }
        // The second pass finds `bc`, which overlapped the `ab` broken in the first.
        #expect(
            D1LFM3Prompt.plain("abc", specialTokens: ["ab", "bc"]) == "a\(space)b\(space)c")
        // Two names that match at one index break at the same place.
        #expect(D1LFM3Prompt.plain("abcd", specialTokens: ["abc", "ab"]) == "a\(space)bcd")
        // The longest name wins where two match, in whatever order they come.
        #expect(
            D1LFM3Prompt.plain("baabbaa", specialTokens: ["abba", "ba", "baa"])
                == "b\(space)aabb\(space)aa")
        // Names that would match again after the break are skipped.
        #expect(
            D1LFM3Prompt.plain("a\(space)<b", specialTokens: ["", "<", "a\(space)"])
                == "a\(space)<b")
    }

    @Test("Option codes past 26 follow the checkpoint's scheme")
    func optionCodesFollowTheScheme() throws {
        func codes(_ count: Int, scheme: Int) -> [String] {
            D1Prompt.optionCodes((0 ..< count).map(String.init), scheme: scheme)
        }
        #expect(codes(26, scheme: 2).last == "Z")
        #expect(codes(27, scheme: 2).suffix(2) == ["Z", "AA"])
        #expect(codes(30, scheme: 2).suffix(3) == ["AB", "AC", "AD"])
        // Python gives `00`, `01` for every scheme other than 2.
        for scheme in [1, 3] {
            let numbered = codes(27, scheme: scheme)
            #expect([numbered[0], numbered[26]] == ["00", "26"])
        }
        #expect(D1Prompt.optionCodes(["x", " Y "], scheme: 2) == ["x", "Y"])

        let letters = (UInt8(ascii: "A") ... UInt8(ascii: "Z")).map { String(UnicodeScalar($0)) }
        let labels = (0 ..< 27).map { "label \($0)" }
        let own = try D1Prompt.aliases(
            labels, tokenizer: VocabTokenizer(vocabulary: letters + ["AA"]), scheme: 2)
        #expect(own.last == .init(code: "AA", id: 26))
        // "AA" is two tokens here, so it takes the first free code of the pool.
        let fallback = try D1Prompt.aliases(
            labels, tokenizer: VocabTokenizer(vocabulary: letters + ["00"]), scheme: 2)
        #expect(fallback.last == .init(code: "00", id: 26))
    }

    // MARK: Packing

    @Test("Questions are packed after the state, each up to its answer slot")
    func questionsArePackedAfterTheState() throws {
        let prefix = D1LFM3Prompt.prefixText(
            state: "A B", bos: "<|startoftext|>", specialTokens: escapedTokens)
        let suffixes = try [finished, route, quality].map(suffix)
        let header = D1LFM3Prompt.header
        let first = encode(prefix + suffixes[0])
        let stateLength = first.count - encode(suffixes[0]).count

        let one = D1LFM3Prompt.row(
            prefix: prefix, suffixes: [suffixes[0]], header: header, tokenizer: tinyTokenizer)
        #expect(one.ids == first)
        #expect(one.ids.prefix(2) == [300, 301])
        #expect(
            one.question
                == Array(repeating: -1, count: stateLength)
                + Array(repeating: 1, count: first.count - stateLength))
        #expect(one.slots == [first.count - 1])

        let (second, third) = (encode(header + suffixes[1]), encode(header + suffixes[2]))
        let three = D1LFM3Prompt.row(
            prefix: prefix, suffixes: suffixes, header: header, tokenizer: tinyTokenizer)
        #expect(three.ids == first + second + third)
        #expect(
            three.question
                == one.question + Array(repeating: 2, count: second.count)
                + Array(repeating: 3, count: third.count))
        #expect(
            three.slots == [first.count - 1, first.count + second.count - 1, three.ids.count - 1])
        // Every slot is `</think>`.
        #expect(three.slots.map { three.ids[$0] } == [304, 304, 304])

        // The prefix's last token (3) and the suffix's first (8) join into one (40). The
        // reference counts it as part of the question, so the state is 2 tokens, not 3.
        let joining = TableTokenizer(table: [
            "P": [1, 2, 3], "S": [8, 5, 6], "PS": [1, 2, 40, 5, 6],
        ])
        let joined = D1LFM3Prompt.row(
            prefix: "P", suffixes: ["S"], header: header, tokenizer: joining)
        #expect(
            joined == D1LFM3Row(ids: [1, 2, 40, 5, 6], question: [-1, -1, 1, 1, 1], slots: [4]))
    }

    @Test("A sequence holds up to 16 questions, and each starts with the state")
    func rowsHoldSixteenQuestions() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let prefix = encode(
                D1LFM3Prompt.prefixText(
                    state: "A B", bos: "<|startoftext|>", specialTokens: escapedTokens))
            let cases: [(Int, [Int])] = [(1, [1]), (16, [16]), (17, [16, 1]), (33, [16, 16, 1])]
            for (count, groups) in cases {
                let questions = (0 ..< count).map { DecisionQuestion.bool("Q\($0)") }
                let packed = try rows(model, questions)
                #expect(packed.map(\.slots.count) == groups, "\(count)")
                #expect(packed.allSatisfy { $0.ids.starts(with: prefix) }, "\(count)")
                let (probabilities, inputTokens) = try model.probabilities(
                    state: "A B", questions: questions, tokenizer: tinyTokenizer)
                #expect(probabilities.count == count)
                #expect(inputTokens == packed.reduce(0) { $0 + $1.ids.count }, "\(count)")
            }
        }
    }

    // MARK: Attention

    @Test("The state sees every token, a question the state and itself")
    func fullAttentionMaskTruthTable() throws {
        let mask = D1LFM3Prompt.fullAttentionMask(question: [-1, -1, 1, 1, 2, 2, 2])
        guard case .array(let visible) = mask else {
            Issue.record("Expected an array mask")
            return
        }
        let (t, f) = (true, false)
        let expected: [[Bool]] = [
            [t, t, t, t, t, t, t],
            [t, t, t, t, t, t, t],
            [t, t, t, t, f, f, f],
            [t, t, t, t, f, f, f],
            [t, t, f, f, t, t, t],
            [t, t, f, f, t, t, t],
            [t, t, f, f, t, t, t],
        ]
        #expect(visible.shape == [7, 7])
        #expect(visible.asArray(Bool.self) == expected.flatMap { $0 })

        // One question sees everything, which is no mask at all.
        guard case .none = D1LFM3Prompt.fullAttentionMask(question: [-1, -1, 1, 1]) else {
            Issue.record("Expected no mask for a single question")
            return
        }
    }

    @Test("A single question reads both ways, not causally")
    func aSingleQuestionReadsBothWays() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let row = try rows(model, [finished])[0]
            let scores = model.slotScores(row, tokens: Array(0 ..< 320))
            let count = row.ids.count
            let everything = MLXFast.ScaledDotProductAttentionMaskMode.array(
                MLXArray.ones([count, count], type: Bool.self))
            #expect(
                maxAbsDiff(scores, slotLogits(model, row, masks: .init(fullAttention: everything)))
                    < 1e-6)
            // The default masks are causal, which is what a `nil` full-attention mask gives.
            #expect(maxAbsDiff(scores, slotLogits(model, row, masks: .init())) > 1e-3)
        }
    }

    @Test("A causal run gives other scores for several questions")
    func aCausalRunGivesOtherScores() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let row = try rows(model, [route, quality, finished])[0]
            let scores = model.slotScores(row, tokens: Array(0 ..< 320))
            #expect(scores.shape == [3, 320])
            #expect(maxAbsDiff(scores, slotLogits(model, row, masks: .init())) > 1e-3)
        }
    }

    @Test("The seventeenth question runs in its own sequence")
    func theSeventeenthQuestionRunsAlone() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let questions = (0 ..< 16).map { DecisionQuestion.bool("Q\($0)") } + [quality]
            let (together, _) = try model.probabilities(
                state: "A B", questions: questions, tokenizer: tinyTokenizer)
            let (alone, _) = try model.probabilities(
                state: "A B", questions: [quality], tokenizer: tinyTokenizer)
            #expect(maxAbsDiff([together[16]], alone) < 1e-6)
        }
    }

    // MARK: Readout

    @Test("The temperature divides the scores, and bool reads false then true")
    func temperatureDividesTheScores() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let questions = [route, quality, finished]
            func probabilities() throws -> [[Double]] {
                try model.probabilities(
                    state: "A B", questions: questions, tokenizer: tinyTokenizer
                ).probabilities
            }
            let p = try probabilities()
            model.temperature = 2
            let q = try probabilities()
            #expect(q.map(\.count) == [2, 3, 2])
            // Dividing the scores by 2 takes the square root of each probability.
            let expected = p.map { row -> [Double] in
                let roots = row.map { $0.squareRoot() }
                return roots.map { $0 / roots.reduce(0, +) }
            }
            #expect(maxAbsDiff(q, expected) < 1e-6)

            // Tokens 0 and 1 are "yes" and "Yes", 2 and 3 "no" and "No"; the bool is slot 2.
            let row = try rows(model, questions)[0]
            let scores = model.slotScores(row, tokens: [0, 1, 2, 3]).asArray(Float.self)[8...]
                .map { Double($0) / 2 }
            let (yes, no) = (max(scores[0], scores[1]), max(scores[2], scores[3]))
            #expect(abs(yes - no) > 1e-3)
            #expect(abs(q[2][1] - 1 / (1 + exp(no - yes))) < 1e-6)
            #expect(abs(q[2][0] - 1 / (1 + exp(yes - no))) < 1e-6)
        }
    }

    @Test("The checkpoint's code scheme reaches the prompt")
    func theCodeSchemeReachesThePrompt() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            let letters = (0 ..< 26).map { String(UnicodeScalar(UInt8(65 + $0))) }
            let tokenizer = VocabTokenizer(vocabulary: letters + ["AA", "00"], characterBase: 100)
            let question = DecisionQuestion.choice(
                "Pick", options: (0 ..< 27).map { DecisionOption("label \($0)") })
            func probabilities() throws -> [[Double]] {
                try model.probabilities(state: "A B", questions: [question], tokenizer: tokenizer)
                    .probabilities
            }
            // Scheme 2 gives the last option `AA`. Scheme 1 gives the first one `00`.
            let lettered = try probabilities()
            model.configuration.codes = 1
            let numbered = try probabilities()
            #expect(maxAbsDiff(lettered, numbered) > 1e-3)
        }
    }

    @Test("Missing answer tokens throw, a missing option code first")
    func missingAnswerTokensThrow() throws {
        let model = try tinyD1LFM3()
        let tokenizer = VocabTokenizer(vocabulary: [])
        let options = (0 ..< 53).map { DecisionOption("label \($0)") }
        // Python builds every question's prompt, and so its aliases, before any readout.
        #expect(throws: DecisionError.noSingleTokenAlias(optionCount: 53)) {
            try model.probabilities(
                state: "A B", questions: [.bool("q"), .choice("q", options: options)],
                tokenizer: tokenizer)
        }
        #expect(
            throws: DecisionError.missingToken("The tokenizer has no single-token yes/no")
        ) {
            try model.probabilities(
                state: "A B", questions: [route, .bool("q")], tokenizer: tokenizer)
        }
    }

    // MARK: Container

    @Test("d1-2B answers text requests only")
    func capabilitiesAndContainerChecks() async throws {
        let model = try tinyD1LFM3()
        #expect(
            model.decisionCapabilities
                == DecisionCapabilities(
                    questionKinds: [.choice, .score, .bool], media: [], maximumScoreLevels: 10))
        let decider = DecisionModelContainer(model: model, tokenizer: tinyTokenizer)
            .decisionContainer(modelID: "test/d1-2b")
        await #expect(throws: DecisionError.unsupportedMedia(.images)) {
            try await decider.predict(
                state: "A B", questions: ["done": finished],
                images: [.url(URL(fileURLWithPath: "/nonexistent/cat.png"))])
        }
        await #expect(throws: DecisionError.missingState) {
            try await decider.predict(state: nil, questions: ["done": finished])
        }
        await #expect(throws: DecisionError.tooManyScoreLevels(name: "q", count: 11, maximum: 10)) {
            try await decider.predict(
                state: "A B", questions: ["q": .score("Q", levels: (0 ..< 11).map(String.init))])
        }
    }

    @Test("D1LFM3 declares the LFM3-VL components at its own module paths")
    func componentsFollowTheModuleTree() throws {
        let model = try tinyD1LFM3()
        let modules = Set(model.namedModules().map(\.0))
        let vision = try #require(model.modelComponents[.vision])
        #expect(vision.map(\.name) == model.base.modelComponents[.vision]?.map(\.name))
        #expect(vision.count == 2)
        #expect(vision.allSatisfy { modules.contains($0.destination) })
        #expect(model.onDemandComponents.count == 1)
    }

    // MARK: Reference values

    /// The checkpoint's own code on the tiny model, with its set attention and sliding window
    /// of 4 (`tools/d1_fixtures.py tiny-2b`). The tolerance is that of `LFM3ReferenceTests`.
    @Test("The tiny model matches the checkpoint's code")
    func tinyModelMatchesTheCheckpointCode() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyD1LFM3()
            for reference in D1LFM3ReferenceValues.rows {
                let row = D1LFM3Row(
                    ids: reference.ids, question: reference.question, slots: reference.slots)
                let scores = model.slotScores(row, tokens: Array(0 ..< 17))
                let expected = MLXArray(reference.logits, [reference.slots.count, 17])
                let difference = maxAbsDiff(scores, expected)
                print("d1-2B tiny \(reference.slots.count) questions: max_abs=\(difference)")
                #expect(difference < 2e-5, "\(reference.slots.count) questions")
                // The columns are the tokens asked for, in the order asked.
                let picked = [9, 4].map { Int32($0) }
                #expect(
                    maxAbsDiff(
                        model.slotScores(row, tokens: [9, 4]),
                        expected.take(MLXArray(picked), axis: -1)) < 2e-5)
            }
        }
    }
}

// MARK: - Real weights

/// Parity with the PyTorch d1-2B reference (the checkpoint's own code and LFM3 classes) on
/// the released checkpoint in float32, on the text cases of `d1-2B-float32.json`. Needs
/// `MLX_D1_2B_MODEL` and `MLX_D1_FIXTURES` (see README.md). Python's token ids, keyed by
/// Python's prompt texts, stand in for the tokenizer, so a prompt that differs from Python's
/// by one character fails the id check.
@Suite(
    .serialized,
    .enabled(if: D1Fixtures.d1LFM3Model != nil && D1Fixtures.directory != nil))
struct D1LFM3ParityTests {

    /// One request of `d1-2B-float32.json` and the reference's results for it.
    private struct Case: Decodable {
        struct Row: Decodable {
            var ids: [Int]
            var question: [Int]
            var slots: [Int]
        }

        var tag: String
        var state: JSONValue?
        var questions: [D1Fixtures.Question]
        var setSize: Int
        var rows: [Row]
        /// Python's order, bool as `[yes, no]`.
        var probabilities: [[Double]]
        var inputTokens: Int
        var tolerance: Double

        enum CodingKeys: String, CodingKey {
            case tag, state, questions, rows, probabilities, tolerance
            case setSize = "set_size"
            case inputTokens = "input_tokens"
        }
    }

    private struct Fixture: Decodable {
        /// Every string Python's prompt encoder tokenized, with its ids.
        var tokens: [String: [Int]]
        var cases: [Case]
    }

    /// Answers depend on the other questions of a sequence, so each case keeps Python's
    /// question order and set size, and its sequences must equal Python's before any pass.
    @Test("Text cases match the PyTorch reference")
    func cases() async throws {
        let directory = try #require(D1Fixtures.d1LFM3Model)
        func decode<T: Decodable>(_ type: T.Type, _ file: String) throws -> T {
            try JSONDecoder.json5().decode(
                type, from: Data(contentsOf: directory.appending(component: file)))
        }
        let base = LFM3VL(try decode(LFM3VLConfiguration.self, "config.json"))
        try await loadWeights(modelDirectory: directory, model: base)
        let float32 = base.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) }
        base.update(parameters: ModuleParameters.unflattened(float32))
        let model = D1LFM3(
            base, configuration: try decode(D1LFM3Configuration.self, "config.json"),
            temperature: try decode(D1LFM3Calibration.self, "calibration.json").temperature,
            specialTokens: try decode(D1LFM3SpecialTokens.self, "tokenizer.json").names)
        model.train(false)
        eval(model)

        let fixture = try JSONDecoder().decode(
            Fixture.self, from: Data(contentsOf: D1Fixtures.url("d1-2B-float32.json")))
        let tokenizer = TableTokenizer(table: fixture.tokens)
        try #require(!fixture.cases.isEmpty)
        for c in fixture.cases {
            let named = c.questions.map(\.named)
            let questions = named.map(\.question)
            let state = D1Fixtures.state(c.state)
            model.configuration.setSize = c.setSize

            let aliases = try questions.map {
                try D1Prompt.aliases(
                    for: $0, tokenizer: tokenizer, scheme: model.configuration.codes)
            }
            let rows = model.rows(
                state: state, questions: questions, aliases: aliases, tokenizer: tokenizer)
            try #require(
                rows
                    == c.rows.map {
                        D1LFM3Row(ids: $0.ids, question: $0.question, slots: $0.slots)
                    }, "\(c.tag)")

            let expected = zip(questions, c.probabilities).map { question, p in
                question.kind == .bool ? Array(p.reversed()) : p
            }
            let output = try await model.decisionProbabilities(
                DecisionRequest(state: state, questions: named), tokenizer: tokenizer,
                options: .init())
            let difference = maxAbsDiff(output.probabilities, expected)
            print("d1-2B \(c.tag): max |dp| \(difference)")
            #expect(difference <= c.tolerance, "\(c.tag)")
            #expect(output.inputTokens == c.inputTokens, "\(c.tag)")
        }
    }
}
