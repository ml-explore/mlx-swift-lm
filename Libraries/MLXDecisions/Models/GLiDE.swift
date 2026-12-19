// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The `decision_config.json` of a GLiDE encoder checkpoint.
struct GLiDEConfiguration: Codable, Sendable {
    let backbone, attention_mode, pooling, prompt_format, prompt_layout: String
    let format_version, max_len, trunc_head: Int
    let temperature: Double
    let codes: [String]

    var supported: Bool {
        format_version == 1 && backbone == "encoder"
            && attention_mode == "noncausal_bidirectional_encoder" && pooling == "last"
            && prompt_format == "quick-empty-think-medium-v1" && prompt_layout == "std"
            && temperature > 0 && trunc_head >= 0 && trunc_head <= max_len - 3
            && !codes.isEmpty && Set(codes).count == codes.count && !codes.contains("")
    }

    /// `[CLS] + ids + [SEP]`. Longer prompts keep the first `trunc_head` and the last ids.
    func wrap(_ ids: [Int], cls: Int, sep: Int) -> [Int] {
        let capacity = max_len - 2
        if ids.count <= capacity { return [cls] + ids + [sep] }
        return [cls] + ids.prefix(trunc_head) + ids.suffix(capacity - trunc_head) + [sep]
    }

    func prompt(state: String, named: DecisionRequest.NamedQuestion) throws -> (String, Int) {
        let options: [DecisionOption]
        switch named.question.criteria {
        case .choice(let choices): options = choices
        case .bool(let yes, let no):
            options = [
                .init("true", description: (yes ?? "").isEmpty ? "Yes" : yes),
                .init("false", description: (no ?? "").isEmpty ? "No" : no),
            ]
        case .score(let levels):
            options = levels.enumerated().map {
                DecisionOption(String($0.offset), description: $0.element)
            }
        }
        guard options.count <= codes.count else {
            throw DecisionError.optionsDoNotFit(name: named.name)
        }
        var body =
            "<|im_start|>user\nContext:\n\(state)\n\nQuestion: \(named.question.instructions)\n\nOptions:"
        for (code, option) in zip(codes, options) {
            body += "\n(\(code)) \(option.label)"
            if let d = option.description, d != option.label,
                !d.isEmpty || named.question.kind == .score
            {
                body += ": \(d)"
            }
        }
        // Python `str.rstrip()`: Unicode white space plus the separators U+001C to U+001F.
        while let last = body.unicodeScalars.last,
            last.properties.isWhitespace || (0x1C ... 0x1F).contains(last.value)
        {
            body.unicodeScalars.removeLast()
        }
        body +=
            "\n\nThink it through briefly, then answer with the option letter only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: ("
        return (body, options.count)
    }
}

/// The special token ids in the encoder's `config.json`.
private struct GLiDETokens: Decodable {
    let cls_token_id, sep_token_id: Int
    let pad_token_id: Int?
}

/// Fastino GLiDE: a ModernBERT encoder whose decision head reads the token before `[SEP]`.
final class GLiDE: Module, DecisionModel, AdditionalWeightFilesProviding,
    InputOnlyEmbeddingsProviding
{
    let config: GLiDEConfiguration
    let cls, sep, pad: Int
    let additionalWeightFiles = ["readout.safetensors"]
    var inputOnlyEmbeddings: [Embedding] { [model.tokenEmbeddings] }
    let decisionCapabilities: DecisionCapabilities
    @ModuleInfo var model: ModernBertModel
    @ModuleInfo var readout: Linear

    init(configurationData: Data, config: GLiDEConfiguration) throws {
        guard config.supported else {
            throw DecisionError.unsupportedModel("Unsupported GLiDE decision configuration")
        }
        let encoder = try JSONDecoder.json5().decode(
            ModernBertConfiguration.self, from: configurationData)
        let tokens = try JSONDecoder.json5().decode(GLiDETokens.self, from: configurationData)
        self.config = config
        (cls, sep, pad) = (tokens.cls_token_id, tokens.sep_token_id, tokens.pad_token_id ?? 0)
        decisionCapabilities = DecisionCapabilities(
            questionKinds: [.choice, .score, .bool], media: [],
            maximumScoreLevels: config.codes.count)
        _model.wrappedValue = ModernBertModel(encoder)
        _readout.wrappedValue = Linear(encoder.hiddenSize, config.codes.count, bias: false)
        super.init()
        model.tokenEmbeddings.freeze()
    }

    func validate(tokenizer: any Tokenizer) throws {
        guard tokenizer.convertTokenToId("[CLS]") == cls,
            tokenizer.convertTokenToId("[SEP]") == sep
        else {
            throw DecisionError.missingToken(
                "GLiDE requires the root encoder tokenizer with [CLS] and [SEP]")
        }
    }

    /// Keeps the encoder's `model.` keys and names the readout file's single `weight`.
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = weights
        if let readout = weights.removeValue(forKey: "weight") {
            weights["readout.weight"] = readout
        }
        return weights
    }

    /// Readout logits `[Batch, codes]` for rows that end with `[SEP]`, left-padded when
    /// `attentionMask` is set.
    func logits(_ ids: MLXArray, attentionMask: MLXArray? = nil) throws -> MLXArray {
        let layers = model.configuration.hiddenLayers
        var states = 0
        var pending: MLXArray?
        // Only the token before [SEP] reaches the readout.
        let h = try model.encode(ids, attentionMask: attentionMask, position: ids.dim(1) - 2) {
            try Task.checkCancellation()
            states += 1
            // Keep at most two layers in flight while building the next graph.
            guard states <= layers else { return }
            asyncEval($0)
            if let pending { eval(pending) }
            pending = $0
        }
        return readout(h).squeezed(axis: 1).asType(.float32)
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let state = request.state?.serialized(indent: nil) ?? "null"
        let inputs = try request.questions.map { named in
            let (text, count) = try config.prompt(state: state, named: named)
            let ids = tokenizer.encode(text: text, addSpecialTokens: false)
            return (ids: config.wrap(ids, cls: cls, sep: sep), count: count)
        }
        var probabilities = Array(repeating: [Double](), count: inputs.count)
        let width = config.codes.count
        for batch in D1Prompt.chunks(
            lengths: inputs.map(\.ids.count), trunk: 0, budget: options.tokenBudget)
        {
            // Left padding puts every readout token at the same position. RoPE scores depend
            // only on relative positions, so padding changes only the rounding.
            let lengths = batch.map { inputs[$0].ids.count }
            let length = lengths.max() ?? 0
            let ids = batch.flatMap {
                Array(repeating: pad, count: length - inputs[$0].ids.count) + inputs[$0].ids
            }
            let mask =
                lengths.allSatisfy { $0 == length }
                ? nil
                : MLXArray(lengths.flatMap { n in (0 ..< length).map { $0 >= length - n } })
                    .reshaped(batch.count, length)
            let scores = try logits(
                MLXArray(ids).reshaped(batch.count, length), attentionMask: mask
            ).asArray(Float.self)
            for (row, index) in batch.enumerated() {
                let values = scores[(row * width) ..< (row * width + inputs[index].count)].map {
                    Double($0) / config.temperature
                }
                let peak = values.max() ?? 0
                let weights = values.map { exp($0 - peak) }
                let sum = weights.reduce(0, +)
                probabilities[index] = weights.map { $0 / sum }
                if request.questions[index].question.kind == .bool {
                    probabilities[index].reverse()
                }
            }
        }
        return DecisionProbabilities(
            probabilities: probabilities, inputTokens: inputs.reduce(0) { $0 + $1.ids.count })
    }
}
