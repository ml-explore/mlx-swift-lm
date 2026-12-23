// Copyright © 2026 Apple Inc.
// Prompt and slot order follow OmniJev/Flide, plugins/flide_onejev (Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

enum OneJevPrompt {
    static let labels: [String] = {
        let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".map(String.init)
        let excluded = Set(
            "BQ BZ CJ CQ CZ DQ DZ EJ EY FJ FQ FV FZ GJ GK GQ GZ HJ IY JF JG JH JL JN JQ"
                .split(separator: " ").map(String.init))
        let pairs = letters.flatMap { a in letters.map { a + $0 } }
        return Array((letters + pairs.filter { !excluded.contains($0) }).prefix(256))
    }()

    static let header = """
        <|im_start|>system
        Apply the question to the state. Choose exactly one of the listed options. Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>
        <|im_start|>user
        <state>

        """

    static func prefix(_ state: String) -> String {
        header + state + "\n</state>\n\n"
    }

    static func suffix(_ question: DecisionQuestion) throws -> (text: String, count: Int) {
        var header = "Question"
        let fallback: String
        let entries: [(String, String?)]
        switch question.criteria {
        case .bool(let yes, let no):
            fallback = "Is the statement true, or is the answer to the question yes?"
            entries = [
                ("yes", yes ?? "the statement is true / the answer is yes"),
                ("no", no ?? "the statement is false / the answer is no"),
            ]
        case .choice(let options):
            fallback = "Which option applies to the state?"
            entries = options.map { ($0.label, $0.description) }
        case .score(let levels):
            header = "Rate the state"
            fallback = "Which level describes the state?"
            entries = levels.enumerated().map { ("level \($0.offset)", $0.element) }
        }
        guard entries.count <= labels.count else {
            throw DecisionError.noSingleTokenAlias(optionCount: entries.count)
        }
        let codes = labels.prefix(entries.count)
        let lines = zip(codes, entries).map { code, entry in
            let detail = entry.1?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return "\(code). \(entry.0)" + (detail.isEmpty ? "" : ": " + detail)
        }
        let instructions = question.instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        let unit = entries.count <= 26 ? "letter" : "label"
        let text =
            "\(header): \(instructions.isEmpty ? fallback : instructions)\n\nOptions:\n"
            + lines.joined(separator: "\n") + "\n\nAnswer with one \(unit): "
            + codes.joined(separator: ", ")
            + ".<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return (text, entries.count)
    }

    static func probabilities(_ logits: [Float], boolean: Bool) -> [Double] {
        let top = logits.max()!
        let weights = logits.map { exp(Double($0) - Double(top)) }
        let total = weights.reduce(0, +)
        let result = weights.map { $0 / total }
        return boolean ? result.reversed() : result
    }
}

final class OneJev: Module, DecisionModel, DecisionBackboneProviding {
    let base: Qwen35
    private let processor: Qwen3VLProcessor
    private let slotIDs: [Int32]
    private let headerIDs: [Int]
    private var headerCache: [KVCache]?

    // Include the retained header in DecisionContainer.memory() after its first use. The
    // underscore keeps it out of parameters() and update(parameters:) validation.
    override func items() -> ModuleItems {
        var items = super.items()
        if let headerCache {
            items["_headerState"] = .array(
                headerCache.flatMap(\.state).map { .value(.parameters($0)) })
        }
        return items
    }

    private func freshHeaderCache() throws -> [KVCache] {
        if let headerCache { return DecisionBatch.tile(headerCache, count: 1) }
        let cache = try base.newCache(parameters: nil)
        let ids = MLXArray(headerIDs.map(Int32.init), [1, headerIDs.count])
        let positions = broadcast(
            MLXArray(0 ..< headerIDs.count).asType(.int32),
            to: [3, 1, headerIDs.count])
        _ = base.hiddenStates(tokens: ids, embeddings: nil, positions: positions, cache: cache)
        let snapshot = DecisionBatch.tile(cache, count: 1)
        eval(snapshot)
        headerCache = snapshot
        return DecisionBatch.tile(snapshot, count: 1)
    }

    init(_ base: Qwen35, processor: Qwen3VLProcessor, tokenizer: any Tokenizer) throws {
        self.base = base
        self.processor = processor
        headerIDs = tokenizer.encode(text: OneJevPrompt.header, addSpecialTokens: false)
        slotIDs = try OneJevPrompt.labels.map { label in
            let ids = tokenizer.encode(text: label, addSpecialTokens: false)
            guard ids.count == 1, (0 ..< base.vocabularySize).contains(ids[0]),
                tokenizer.decode(tokenIds: ids, skipSpecialTokens: false) == label
            else { throw DecisionError.missingToken(label) }
            return Int32(ids[0])
        }
        super.init()
    }

    var decisionCapabilities: DecisionCapabilities {
        DecisionCapabilities(
            questionKinds: [.choice, .score, .bool], media: [.images],
            maximumScoreLevels: slotIDs.count)
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let questions = request.questions.map(\.question)
        let suffixes = try questions.map(OneJevPrompt.suffix)
        let counts = suffixes.map(\.count)
        let width = counts.max()!
        let config = base.config
        let limit = min(32768, config.textConfiguration.maxPositionEmbeddings)
        func encode(_ text: String) throws -> [Int] {
            let ids = tokenizer.encode(text: text, addSpecialTokens: false)
            guard !ids.contains(config.visionStartTokenId), !ids.contains(config.imageTokenId),
                !ids.contains(config.videoTokenId)
            else { throw DecisionError.imagePlaceholderInText("OneJev") }
            return ids
        }

        var state = request.state?.serialized(indent: 2) ?? ""
        if !request.images.isEmpty && !state.contains("<image:") {
            let markers = request.images.indices.map { "<image:\($0 + 1)>" }.joined(separator: "\n")
            state = markers + (state.isEmpty ? "" : "\n" + state)
        }
        var rest = OneJevPrompt.prefix(state)[...]
        var trunk = [Int]()
        var pixels = [MLXArray]()
        var frames = [THW]()
        let merge = config.visionConfiguration.spatialMergeSize
        for (index, image) in request.images.enumerated() {
            try Task.checkCancellation()
            let marker = "<image:\(index + 1)>"
            guard let range = rest.range(of: marker), !rest[..<range.lowerBound].contains("<image:")
            else {
                throw DecisionError.invalidImage("Expected \(marker) in the state.")
            }
            trunk += try encode(String(rest[..<range.lowerBound]))
            rest = rest[range.upperBound...]
            let (patches, grid) = try decisionImageErrors {
                try processor.decisionImage(OrientedImage(image))
            }
            pixels.append(patches)
            frames.append(grid)
            trunk.append(config.visionStartTokenId)
            trunk += repeatElement(config.imageTokenId, count: grid.product / (merge * merge))
            trunk.append(config.visionEndTokenId)
            guard trunk.count <= limit else {
                throw DecisionError.inputTooLong(positions: trunk.count, maximum: limit)
            }
        }
        guard !rest.contains("<image:") else {
            throw DecisionError.imagePlaceholderInText("<image:")
        }
        trunk += try encode(String(rest))
        var branches = try suffixes.map { try encode($0.text) }
        if branches.count == 1 { trunk += branches.removeLast() }
        let total = trunk.count + branches.reduce(0) { $0 + $1.count }
        let longest = trunk.count + (branches.map(\.count).max() ?? 0)
        guard longest <= limit, total <= 65536 else {
            throw DecisionError.inputTooLong(
                positions: longest > limit ? longest : total,
                maximum: longest > limit ? limit : 65536)
        }
        if !pixels.isEmpty {
            try await base.loadMediaComponents([.vision])
        }
        try Task.checkCancellation()
        let ids = MLXArray(trunk.map(Int32.init), [1, trunk.count])
        let image: LMInput.ProcessedImage? =
            pixels.isEmpty ? nil : .init(pixels: concatenated(pixels), frames: frames)
        let input = LMInput(text: .init(tokens: ids), image: image)
        let prepared = try base.prefillInputs(input, inputIds: ids)
        let rows = base.embeddingRows(MLXArray(Array(slotIDs.prefix(width)))).asType(.float32)
        func score(_ hidden: MLXArray) -> MLXArray {
            matmul(hidden.asType(.float32), rows.T)
        }
        let budget = options.tokenBudget
        let step = min(1024, budget)
        // A tokenizer can merge the header's final newline with the start of the state.
        let skip =
            !headerIDs.isEmpty && headerIDs.count <= step && trunk.count > headerIDs.count
                && trunk.starts(with: headerIDs) ? headerIDs.count : 0
        let cache: [KVCache]?
        if skip > 0 {
            cache = try freshHeaderCache()
        } else {
            cache =
                try branches.isEmpty && trunk.count <= step ? nil : base.newCache(parameters: nil)
        }
        func forward(
            _ tokens: MLXArray, embeddings: MLXArray?, positions: MLXArray, cache: [KVCache]?
        ) throws -> MLXArray {
            func window(_ range: Range<Int>) -> MLXArray {
                base.hiddenStates(
                    tokens: tokens[0..., range],
                    embeddings: embeddings?[0..., range, 0...],
                    positions: positions[0..., 0..., range], cache: cache)
            }
            var start = 0
            let length = tokens.dim(1)
            while length - start > step {
                try Task.checkCancellation()
                _ = window(start ..< start + step)
                if let cache { asyncEval(cache) }
                start += step
            }
            return window(start ..< length)
        }
        let hidden = try forward(
            ids[0..., skip...], embeddings: prepared.embeddings?[0..., skip..., 0...],
            positions: prepared.positions[0..., 0..., skip...], cache: cache)
        let logits: MLXArray
        if let cache, !branches.isEmpty {
            // Submit the shared prefix while the CPU builds the question graph.
            asyncEval(cache)
            // Keep the recurrent state batch small. A question longer than one window runs alone.
            logits = try DecisionBatch.scoreBranches(
                branches, trunk: trunk.count, cache: cache,
                tokenBudget: budget, maxRows: 8, maxWidth: step,
                hiddenStates: { tokens, branchCache in
                    let length = tokens.dim(1)
                    let positions =
                        MLXArray(trunk.count ..< trunk.count + length).asType(.int32)
                        + prepared.deltas
                    let grid = broadcast(positions, to: [3, tokens.dim(0), length])
                    return try forward(tokens, embeddings: nil, positions: grid, cache: branchCache)
                }, score: score)
        } else {
            logits = score(hidden[0..., -1, 0...])
        }
        let values = logits.asArray(Float.self)
        let probabilities = questions.indices.map { i in
            OneJevPrompt.probabilities(
                Array(values[i * width ..< i * width + counts[i]]),
                boolean: questions[i].kind == .bool)
        }
        return DecisionProbabilities(probabilities: probabilities, inputTokens: total)
    }
}
