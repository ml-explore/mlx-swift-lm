// Copyright © 2026 Apple Inc.
// Port of H2O-Lightning-4B's serving contract (`h2o_lightning_shim.py`, h2oai/h2o-lightning-4b).

import Foundation

/// The reading settings an H2O-Lightning checkpoint ships in `serve_config.json`, and the
/// constants of its shim.
struct H2OLightningContract: Sendable {
    /// A temperature per option count: keys `"N"`, `"N-M"`, `"N+"` or `">=N"`.
    struct Temperature: Sendable {
        var buckets: [(lowest: Int, highest: Int, value: Double)]

        init(_ value: Double) {
            buckets = [(1, Int.max, value)]
        }

        init(buckets: [(lowest: Int, highest: Int, value: Double)]) {
            // A single count takes precedence over a range that holds it.
            self.buckets = buckets.sorted {
                ($0.highest - $0.lowest, $0.lowest) < ($1.highest - $1.lowest, $1.lowest)
            }
        }

        func callAsFunction(_ count: Int) -> Double {
            buckets.first { $0.lowest ... $0.highest ~= count }?.value
                ?? buckets.min { $0.lowest < $1.lowest }!.value
        }
    }

    var system: String
    var ask: String
    /// The state limit of `serve_config.json` as shipped, which JevBench reads with.
    var maxStateTokens: Int
    var choiceTemperature: Temperature
    var scoreTemperature: Temperature
    var boolTemperature: Temperature
    var imageTemperature: Temperature
    var commitFloor: Double
    var abstainBelow: Double
    var maxImages: Int
    var imageMaxPixels: Int
    var imageRereadPixels: Int
    var imageRereadBelow: Double
    /// The option labels and the token ids each is read from: A to Z, then the wide pool.
    var labels: [(label: String, ids: [Int])]
    /// `calhead_4b_yfr.json`, when the checkpoint names a residual calibration head.
    var calibrationHead: String?

    /// `prompt.cygnet`: the user turn's text re-read writes it twice around this line.
    static let readAgain = "\n\nRead the same input again before answering:\n"
    /// The yes/no texts a question without its own reads (`NOUL_DEFAULTS`).
    static let boolDefaults = ("the statement holds", "it does not")
    /// Option texts that mean "I don't know" (`IDK_LABELS`).
    static let abstainTexts: Set<String> = [
        "i don't know", "i do not know", "don't know", "do not know", "dont know", "idk",
        "not sure", "i'm not sure", "i am not sure", "unsure", "no idea",
    ]
    /// vLLM's context in H2O's measured configuration (`MAX_LEN`).
    static let contextLength = 131_072
    /// Tokens kept free of the state for the rest of the prompt (`STATE_HEADROOM`).
    static let stateHeadroom = 4096
    /// The text re-read: below this top probability (`SHIM_REREAD_BELOW`)…
    static let rereadBelow = 0.9
    /// …for requests whose prompts, read once, take at most this many tokens.
    static let rereadMaxTokens = 2000
    /// Pixels per image token: 16-pixel patches, merged 2 x 2.
    static let imageTokenPixels = 32 * 32
    /// Wide labels past Z are read as one token id each; the calibration head was fit on A-Z.
    static let calibratedOptions = 26
    /// The first-token probability floor (`FLOOR`).
    static let floor = 1e-12
    /// The spellings `reserved_control_escape.py` quotes in untrusted text, longest first.
    static let controlSpellings: [String] = [
        "</think>", "</tool_call>", "</tool_response>", "<think>", "<tool_call>",
        "<tool_response>", "<tts_pad>", "<tts_text_bos>", "<tts_text_bos_single>",
        "<tts_text_eod>", "<|audio_end|>", "<|audio_pad|>", "<|audio_start|>", "<|box_end|>",
        "<|box_start|>", "<|endoftext|>", "<|file_sep|>", "<|fim_middle|>", "<|fim_pad|>",
        "<|fim_prefix|>", "<|fim_suffix|>", "<|im_end|>", "<|im_start|>", "<|image_pad|>",
        "<|object_ref_end|>", "<|object_ref_start|>", "<|quad_end|>", "<|quad_start|>",
        "<|repo_name|>", "<|video_pad|>", "<|vision_end|>", "<|vision_pad|>",
        "<|vision_start|>",
    ].sorted { $0.count > $1.count }

    /// The tokens a request's images may take in any read: the larger of the two budgets,
    /// plus the vision start and end markers.
    var imageStateTokens: Int {
        let pixels = max(imageMaxPixels, imageRereadPixels)
        return (pixels + Self.imageTokenPixels - 1) / Self.imageTokenPixels + 2
    }

    /// The real options renormalized; when their top is under the cutoff, the "I don't know"
    /// option takes the cutoff and the real options share the rest.
    func abstaining(_ p: [Double], at abstain: Int) -> [Double] {
        let total = p.indices.reduce(0) { $1 == abstain ? $0 : $0 + p[$1] }
        let real = p.indices.map {
            $0 == abstain ? 0 : total > 0 ? p[$0] / total : 1 / Double(p.count - 1)
        }
        guard real.max()! < abstainBelow else { return p }
        return real.indices.map { $0 == abstain ? abstainBelow : (1 - abstainBelow) * real[$0] }
    }

    /// `P(yes)` moved up to the commit floor on its own side; a tie goes to yes.
    func committed(_ yes: Double) -> Double {
        guard commitFloor > 0, max(yes, 1 - yes) < commitFloor else { return yes }
        return yes >= 0.5 ? commitFloor : 1 - commitFloor
    }

    /// The temperature of a question: its kind and option count, or the image temperature.
    func temperature(_ kind: DecisionQuestionKind, options: Int, images: Bool) -> Double {
        if images { return imageTemperature(options) }
        return switch kind {
        case .choice: choiceTemperature(options)
        case .score: scoreTemperature(options)
        case .bool: boolTemperature(options)
        }
    }
}

// MARK: - serve_config.json

extension H2OLightningContract {
    private struct Probe: Decodable {
        struct Prompt: Decodable { var contract: String? }
        var prompt: Prompt?
    }

    /// Other Qwen3.5 checkpoints may have unrelated serving settings.
    init?(serveConfiguration data: Data) throws {
        let decoder = JSONDecoder()
        guard try decoder.decode(Probe.self, from: data).prompt?.contract == "cygnet" else {
            return nil
        }
        let file = try decoder.decode(File.self, from: data)
        system = file.prompt.systemOverride ?? file.prompt.system
        ask = file.prompt.ask ?? "Answer with exactly one letter:"
        maxStateTokens = file.prompt.maxStateTokens ?? 32_000
        choiceTemperature = file.temperature.choice
        scoreTemperature = file.temperature.score
        boolTemperature = file.temperature.noul
        imageTemperature = file.image?.temperature ?? file.temperature.choice
        commitFloor = file.noulFloor
        abstainBelow = file.idk?.cutoff ?? 0
        maxImages = file.image?.maxImages ?? 4
        imageMaxPixels = file.image?.maxPixels ?? 1_638_400
        imageRereadPixels = file.image?.rereadBudget ?? 0
        imageRereadBelow = file.image?.rereadBelow ?? 0.9
        let letters = (UInt8(ascii: "A") ... UInt8(ascii: "Z")).map {
            String(UnicodeScalar($0))
        }
        labels = file.wideLabels?.map { ($0.label, $0.ids) } ?? letters.map { ($0, []) }
        guard labels.prefix(26).map(\.label) == letters else {
            throw DecisionError.unsupportedModel("serve_config.json: wide_labels must start A-Z")
        }
        calibrationHead = file.calibrators?["residual"]?.file
    }

    private struct File: Decodable {
        struct Prompt: Decodable {
            var system: String
            var systemOverride: String?
            var ask: String?
            var maxStateTokens: Int?

            enum CodingKeys: String, CodingKey {
                case system, ask
                case systemOverride = "system_override"
                case maxStateTokens = "max_state_tokens"
            }
        }
        struct Temperatures: Decodable {
            var choice: Temperature
            var score: Temperature
            var noul: Temperature
        }
        struct Image: Decodable {
            var maxImages: Int?
            var maxPixels: Int?
            var rereadBudget: Int?
            var rereadBelow: Double?
            var temperature: Temperature?

            enum CodingKeys: String, CodingKey {
                case temperature
                case maxImages = "max_images"
                case maxPixels = "max_pixels"
                case rereadBudget = "reread_budget"
                case rereadBelow = "reread_below"
            }
        }
        struct Abstain: Decodable { var cutoff: Double? }
        struct Calibrator: Decodable { var file: String }
        struct WideLabel: Decodable {
            var label: String
            var ids: [Int]
            init(from decoder: Decoder) throws {
                var container = try decoder.unkeyedContainer()
                label = try container.decode(String.self)
                ids = try container.decode([Int].self)
            }
        }

        var prompt: Prompt
        var temperature: Temperatures
        var noulFloor: Double
        var idk: Abstain?
        var image: Image?
        var wideLabels: [WideLabel]?
        var calibrators: [String: Calibrator]?

        enum CodingKeys: String, CodingKey {
            case prompt, temperature, idk, image, calibrators
            case noulFloor = "noul_floor"
            case wideLabels = "wide_labels"
        }
    }
}

extension H2OLightningContract.Temperature: Decodable {
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Double.self) {
            self.init(value)
            return
        }
        let table = try container.decode([String: Double].self)
        guard !table.isEmpty else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "empty temperature table")
        }
        let buckets = try table.map { key, value -> (Int, Int, Double) in
            let key = key.trimmingCharacters(in: .whitespaces)
            if key.hasPrefix(">="), let lowest = Int(key.dropFirst(2)), lowest > 0 {
                return (lowest, Int.max, value)
            }
            if key.hasSuffix("+"), let lowest = Int(key.dropLast()), lowest > 0 {
                return (lowest, Int.max, value)
            }
            let bounds = key.split(separator: "-", omittingEmptySubsequences: false)
            guard (1 ... 2).contains(bounds.count),
                let lowest = Int(bounds[0]), lowest > 0,
                let highest = Int(bounds[bounds.count - 1]), highest >= lowest
            else {
                throw DecodingError.dataCorruptedError(
                    in: container, debugDescription: "temperature bucket \(key)")
            }
            return (lowest, highest, value)
        }
        self.init(buckets: buckets)
    }
}
