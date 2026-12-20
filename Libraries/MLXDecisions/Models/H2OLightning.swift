// Copyright © 2026 Apple Inc.
// Port of H2O-Lightning-4B's read path (`h2o_lightning_shim.py`, h2oai/h2o-lightning-4b), which
// serves the checkpoint through vLLM.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

/// H2O-Lightning-4B: Qwen3.5-4B fine-tuned to answer each question with one option label.
///
/// The answer is the first token after the prompt, read from the label tokens' logits; the
/// model generates nothing. It was trained to read prompts two-way: its full-attention layers
/// see the whole prompt, while its linear-attention layers stay causal. The shim's modes and
/// request settings pick the reading (``H2OLightningReading``).
///
/// ``DecisionModelFactory`` selects this reader for `qwen3_5` checkpoints with H2O's serving contract.
final class H2OLightning: Module, DecisionModel, DecisionBackboneProviding {
    /// The Qwen3.5 model, a child module so that `train(false)` reaches it.
    let base: Qwen35

    let contract: H2OLightningContract
    let calibration: H2OLightningCalibration?
    let imageProcessing: Qwen3VLProcessorConfiguration

    /// The most positions a layer reads at once.
    static let chunkSize = 2048

    init(
        _ base: Qwen35, contract: H2OLightningContract,
        calibration: H2OLightningCalibration?, imageProcessing: Qwen3VLProcessorConfiguration
    ) {
        self.base = base
        self.contract = contract
        self.calibration = calibration
        self.imageProcessing = imageProcessing
        super.init()
    }

    var decisionCapabilities: DecisionCapabilities {
        DecisionCapabilities(
            questionKinds: [.choice, .score, .bool], media: [.images],
            maximumScoreLevels: contract.labels.count,
            modes: Set(H2OLightningReading.modes), defaultMode: H2OLightningReading.defaultMode,
            parameters: H2OLightningReading.parameters)
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let reading = try H2OLightningReading(
            mode: options.mode, parameters: options.parameters, contract: contract)
        let images = try decisionImageErrors {
            try request.images.map { try OrientedImage($0) }
        }
        if !images.isEmpty {
            // The first image reads the vision tower from disk.
            try await base.loadMediaComponents([.vision])
        }
        return try probabilities(
            state: request.state, questions: request.questions.map(\.question), images: images,
            tokenizer: tokenizer, reading: reading,
            chunkSize: min(options.tokenBudget, Self.chunkSize))
    }

    /// Each question's option probabilities, in option order, and the tokens read.
    func probabilities(
        state: DecisionState?, questions: [DecisionQuestion], images: [OrientedImage] = [],
        tokenizer: any Tokenizer, reading: H2OLightningReading, chunkSize: Int = chunkSize
    ) throws -> DecisionProbabilities {
        try H2OLightningSession(
            model: self, state: state, questions: questions, images: images,
            tokenizer: tokenizer, reading: reading, chunkSize: chunkSize
        ).run()
    }
}

/// What a request asks of H2O-Lightning: the shim's mode, then the request's settings.
struct H2OLightningReading: Sendable, Equatable {
    var attention = Qwen35PromptAttention.bidirectional
    /// The most state tokens read, `nil` for the whole state.
    var stateTokenLimit: Int?
    var rereadsText = true
    var rereadsImages = true
    var commitsYesNo = false
    var abstains = false
    var calibrates = true

    /// The shim's modes (`request_mode`); `auto` is `aa`.
    static let modes: [DecisionMode] = ["decision_index", "aa", "auto", "jevbench"]
    /// The mode of `serve.sh` with no profile.
    static let defaultMode: DecisionMode = "aa"
    /// The shim's request settings this port honors.
    static let parameters: Set<String> = ["attention_mode", "max_state_tokens", "calhead"]

    init(
        mode: DecisionMode?, parameters: [String: DecisionJSON] = [:],
        contract: H2OLightningContract
    ) throws {
        switch mode ?? Self.defaultMode {
        case "decision_index":
            break
        case "aa", "auto":
            commitsYesNo = true
            abstains = true
        case "jevbench":
            // `serve_config.json` as shipped.
            stateTokenLimit = contract.maxStateTokens
            rereadsText = false
            commitsYesNo = true
        case let mode:
            throw DecisionError.unsupportedMode(mode)
        }
        for (name, value) in parameters {
            switch (name, value) {
            case ("attention_mode", .string("bidirectional")),
                ("attention_mode", .string("two-way")):
                attention = .bidirectional
            case ("attention_mode", .string("causal")), ("attention_mode", .string("one-way")):
                attention = .causal
            case ("max_state_tokens", .int(let limit)) where limit > 0:
                stateTokenLimit = limit
            case ("calhead", .bool(let on)):
                calibrates = on
            default:
                throw DecisionError.invalidParameter(
                    name: name, reason: "unsupported value \(value)")
            }
        }
    }
}

/// One request's reads: the first read of every question, the re-reads of unsure ones, the
/// calibration and the serving rules, in the shim's order. It runs once.
private struct H2OLightningSession: ~Copyable {
    let model: H2OLightning
    let questions: [DecisionQuestion]
    let images: [OrientedImage]
    let tokenizer: any Tokenizer
    let reading: H2OLightningReading
    let chunkSize: Int
    let state: String

    private var contract: H2OLightningContract { model.contract }
    private var imagePadID: Int { model.base.config.imageTokenId }

    init(
        model: H2OLightning, state: DecisionState?, questions: [DecisionQuestion],
        images: [OrientedImage], tokenizer: any Tokenizer, reading: H2OLightningReading,
        chunkSize: Int
    ) throws {
        let contract = model.contract
        guard images.count <= contract.maxImages else {
            throw DecisionError.invalidImage(
                "\(images.count) images; H2O-Lightning reads at most \(contract.maxImages)")
        }
        for question in questions where question.optionCount > contract.labels.count {
            throw DecisionError.noSingleTokenAlias(optionCount: question.optionCount)
        }
        let context = H2OLightningContract.contextLength - H2OLightningContract.stateHeadroom
        let room = context - images.count * contract.imageStateTokens
        guard room > 0 else {
            throw DecisionError.mediaTooLong(
                positions: images.count * contract.imageStateTokens, maximum: context)
        }
        self.model = model
        self.questions = questions
        self.images = images
        self.tokenizer = tokenizer
        self.reading = reading
        self.chunkSize = chunkSize
        self.state = H2OLightningPrompt.truncated(
            H2OLightningPrompt.stateText(state), limit: min(reading.stateTokenLimit ?? room, room),
            tokenizer: tokenizer)
    }

    consuming func run() throws -> DecisionProbabilities {
        let head =
            reading.calibrates && reading.attention == .bidirectional
            ? model.calibration : nil
        let prompts = try questions.map { try tokens(for: $0, copies: 1) }
        let first = try reads(
            prompts, questions: questions, pixels: contract.imageMaxPixels,
            residualLayers: head?.layers ?? [])
        var answers = questions.indices.map { tempered(first.reads[$0].logProbabilities, $0) }

        // An unsure answer is read again: text with its user turn written twice, images at
        // the larger pixel budget. The two reads are averaged.
        var pairs = [(first: [Double], again: [Double])?](repeating: nil, count: questions.count)
        let unsure: [Int]
        let again: [(logProbabilities: [Double], residual: [Float]?)]
        if images.isEmpty {
            unsure =
                reading.rereadsText && first.inputTokens <= H2OLightningContract.rereadMaxTokens
                ? questions.indices.filter {
                    questions[$0].kind != .score
                        && answers[$0].max()! < H2OLightningContract.rereadBelow
                } : []
            again = try reads(
                unsure.map { try tokens(for: questions[$0], copies: 2) },
                questions: unsure.map { questions[$0] }, pixels: contract.imageMaxPixels
            ).reads
        } else {
            unsure =
                reading.rereadsImages && contract.imageRereadPixels > 0
                ? questions.indices.filter { answers[$0].max()! < contract.imageRereadBelow }
                : []
            // The higher budget often produces exactly the same patches for small images.
            if try !unsure.isEmpty && needsLargerImages() {
                again = try reads(
                    unsure.map { prompts[$0] }, questions: unsure.map { questions[$0] },
                    pixels: contract.imageRereadPixels
                ).reads
            } else {
                again = unsure.map { first.reads[$0] }
            }
        }
        for (index, read) in zip(unsure, again) {
            let second = tempered(read.logProbabilities, index)
            pairs[index] = (answers[index], second)
            answers[index] = zip(answers[index], second).map { ($0 + $1) / 2 }
        }

        for (index, question) in questions.enumerated() {
            if let head, let residual = first.reads[index].residual {
                let t = temperature(question)
                let p1 = H2OLightningCalibration.atTemperatureOne(answers[index], t)
                let features = H2OLightningCalibration.features(
                    p1, isYesNo: question.kind == .bool && images.isEmpty,
                    isImage: !images.isEmpty, inputTokens: first.inputTokens, temperature: t,
                    reads: pairs[index])
                answers[index] = head.calibrated(p1, features: features, residual: residual)
            }
            if reading.abstains, let abstain = H2OLightningPrompt.abstainOption(question) {
                answers[index] = contract.abstaining(answers[index], at: abstain)
            }
            if reading.commitsYesNo, question.kind == .bool {
                answers[index][0] = contract.committed(answers[index][0])
                answers[index][1] = 1 - answers[index][0]
            }
        }
        // A yes/no question reads `true` first and answers `[P(false), P(true)]`.
        let probabilities = zip(questions, answers).map { $0.kind == .bool ? $1.reversed() : $1 }
        return DecisionProbabilities(probabilities: probabilities, inputTokens: first.inputTokens)
    }

    // MARK: Reading

    /// Each prompt's label log-probabilities, and the residual stream at its last position
    /// when `residualLayers` names layers. A prefix the prompts share is read once; the
    /// input tokens count it once.
    private func reads(
        _ prompts: [[Int]], questions: [DecisionQuestion], pixels: Int,
        residualLayers: [Int] = []
    ) throws -> (reads: [(logProbabilities: [Double], residual: [Float]?)], inputTokens: Int) {
        guard !prompts.isEmpty else { return ([], 0) }
        let vision = images.isEmpty ? nil : try vision(pixels)
        let expanded = prompts.map { expandingImages($0, frames: vision?.frames ?? []) }
        let common = commonPrefix(expanded)
        let inputTokens = expanded.reduce(0) { $0 + $1.count } - common * (expanded.count - 1)

        // Each suffix keeps at least its last token, and every image stays in the prefix.
        var shared = prompts.count > 1 ? min(common, expanded.map(\.count).min()! - 1) : 0
        if expanded.contains(where: { $0[shared...].contains(imagePadID) }) {
            shared = 0
        }
        let base = model.base
        let prefix: Qwen35PromptState? =
            shared > 0
            ? try base.readPrefix(
                base.prompt(
                    tokens: Array(expanded[0][..<shared]), imageFeatures: vision?.features,
                    frames: vision?.frames ?? []),
                attention: reading.attention, chunkSize: chunkSize)
            : nil

        var reads = [(logProbabilities: [Double], residual: [Float]?)]()
        for (question, tokens) in zip(questions, expanded) {
            let input = try base.prompt(
                tokens: Array(tokens[shared...]), imageFeatures: vision?.features,
                frames: vision?.frames ?? [], continuing: prefix)
            let capture =
                question.kind != .score
                && question.optionCount <= H2OLightningContract.calibratedOptions
            let read = try base.read(
                input, attention: reading.attention, chunkSize: chunkSize,
                residualLayers: capture ? residualLayers : [], continuing: prefix)
            // The shim reads the residual as float16.
            let residual = read.residuals.map {
                $0.asType(.float16).asType(.float32).reshaped(-1).asArray(Float.self)
            }
            reads.append((labelLogProbabilities(read.hidden, question: question), residual))
        }
        return (reads, inputTokens)
    }

    private func needsLargerImages() throws -> Bool {
        let processor = model.imageProcessing
        return try decisionImageErrors {
            try images.contains {
                try processor.targetSize(of: $0, maxPixels: contract.imageMaxPixels)
                    != processor.targetSize(of: $0, maxPixels: contract.imageRereadPixels)
            }
        }
    }

    /// Images attend independently. Keep only the merged features between images.
    private func vision(_ pixels: Int) throws -> (features: MLXArray, frames: [THW]) {
        var frames = [THW]()
        var parts = [MLXArray]()
        for image in images {
            try Task.checkCancellation()
            let patch = try decisionImageErrors {
                try model.imageProcessing.patches(of: image, maxPixels: pixels)
            }
            let features = try model.base.imageFeatures(
                pixels: patch.pixels, frames: [patch.frames])
            eval(features)
            parts.append(features)
            frames.append(patch.frames)
        }
        return (parts.count == 1 ? parts[0] : concatenated(parts), frames)
    }

    /// Repeat each image pad once per merged patch.
    private func expandingImages(_ tokens: [Int], frames: [THW]) -> [Int] {
        guard !frames.isEmpty else { return tokens }
        let merge = model.imageProcessing.mergeSize * model.imageProcessing.mergeSize
        var counts = frames.map { $0.product / merge }.makeIterator()
        var expanded = [Int]()
        for token in tokens {
            if token == imagePadID, let count = counts.next() {
                expanded.append(contentsOf: repeatElement(token, count: count))
            } else {
                expanded.append(token)
            }
        }
        return expanded
    }

    /// The chat tokens of one question, with one image pad per image.
    private func tokens(for question: DecisionQuestion, copies: Int) throws -> [Int] {
        let labels = contract.labels.prefix(question.optionCount).map(\.label)
        let user = H2OLightningPrompt.userTurn(
            state: state, question: question, labels: labels, ask: contract.ask)
        let text = H2OLightningPrompt.chat(
            system: contract.system, user: user, images: images.count, copies: copies)
        let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
        let pad = imagePadID
        guard tokens.count(where: { $0 == pad }) == images.count else {
            throw DecisionError.imagePlaceholderInText(H2OLightningPrompt.imagePad)
        }
        return tokens
    }

    /// `log P(label)`: each label's token probabilities summed, renormalized over the
    /// labels and floored, as the shim reads vLLM's masked first token.
    private func labelLogProbabilities(_ hidden: MLXArray, question: DecisionQuestion)
        -> [Double]
    {
        let groups = contract.labels.prefix(question.optionCount).map {
            $0.ids.isEmpty ? tokenizer.encode(text: $0.label, addSpecialTokens: false) : $0.ids
        }
        let logits = model.base.logits(hidden, ids: groups.flatMap { $0 }).asArray(Float.self)
        let top = Double(logits.max()!)
        var next = logits.makeIterator()
        let mass = groups.map { group in
            group.reduce(0.0) { total, _ in total + Foundation.exp(Double(next.next()!) - top) }
        }
        let total = mass.reduce(0, +)
        return mass.map { Foundation.log(max($0 / total, H2OLightningContract.floor)) }
    }

    // MARK: Serving rules

    private func temperature(_ question: DecisionQuestion) -> Double {
        contract.temperature(question.kind, options: question.optionCount, images: !images.isEmpty)
    }

    /// `softmax(logProbabilities / T)` at the temperature of question `index`.
    private func tempered(_ logProbabilities: [Double], _ index: Int) -> [Double] {
        let t = max(temperature(questions[index]), 1e-3)
        let top = logProbabilities.max()! / t
        return H2OLightningCalibration.normalized(
            logProbabilities.map { Foundation.exp($0 / t - top) })
    }
}

extension DecisionQuestion {
    /// The options a question reads: choice options, score levels, or `true` and `false`.
    fileprivate var optionCount: Int {
        switch criteria {
        case .choice(let options): options.count
        case .score(let levels): levels.count
        case .bool: 2
        }
    }
}

private func commonPrefix(_ sequences: [[Int]]) -> Int {
    guard let first = sequences.first else { return 0 }
    var count = sequences.map(\.count).min()!
    for sequence in sequences.dropFirst() {
        count = zip(first.prefix(count), sequence).prefix { $0 == $1 }.count
    }
    return count
}
