// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXDecisions
@testable import MLXVLM

// MARK: - Tiny model

/// A 4-layer Qwen3.5 (linear, full, linear, full) with random float32 weights.
private func tinyQwen35(tied: Bool = true) throws -> Qwen35 {
    let json = """
        {
            "model_type": "qwen3_5", "image_token_id": 500, "video_token_id": 501,
            "vision_start_token_id": 502, "vision_end_token_id": 503, "vocab_size": 512,
            "text_config": {
                "model_type": "qwen3_5", "hidden_size": 64, "num_hidden_layers": 4,
                "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 32, "vocab_size": 512, "full_attention_interval": 2,
                "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                "linear_key_head_dim": 32, "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4, "max_position_embeddings": 4096,
                "tie_word_embeddings": \(tied),
                "rope_parameters": {
                    "type": "default", "mrope_section": [4, 2, 2], "rope_theta": 100000.0,
                    "partial_rotary_factor": 0.5
                }
            },
            "vision_config": {
                "model_type": "qwen3_vl", "depth": 1, "hidden_size": 32, "intermediate_size": 64,
                "out_hidden_size": 64, "num_heads": 2, "patch_size": 16, "spatial_merge_size": 2,
                "temporal_patch_size": 2, "num_position_embeddings": 64
            }
        }
        """
    let config = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(json.utf8))
    let model = withRandomState(MLXRandom.RandomState(seed: 3)) { Qwen35(config) }
    eval(model)
    return model
}

private func tokens(_ count: Int, seed: Int = 0) -> [Int] {
    (0 ..< count).map { ($0 * 37 + seed * 11 + 5) % 480 }
}

private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a - b).max().item(Float.self)
}

/// Every layer run whole, with the model's own modules: a causal or an all-visible mask on
/// the full-attention layers. Returns the final-normed last position and each layer's input
/// at the last position.
private func referenceRead(_ model: Qwen35, _ ids: [Int], bidirectional: Bool) -> (
    hidden: MLXArray, inputs: [MLXArray]
) {
    let text = model.languageModel.model
    var h = text.embedTokens(MLXArray(ids.map { Int32($0) }).reshaped(1, -1))
    let count = ids.count
    let mask =
        bidirectional
        ? MLXArray.zeros([count, count])
        : triu(MLXArray.full([count, count], values: MLXArray(Float(-1e9))), k: 1)
    var inputs = [MLXArray]()
    for layer in text.layers {
        inputs.append(h[0, count - 1])
        h = layer(
            h, attentionMask: layer.isLinear ? nil : mask, ssmMask: nil,
            cache: layer.isLinear ? MambaCache() : nil, positionIds: nil)
    }
    return (text.norm(h)[0, count - 1], inputs)
}

@Suite struct H2OLightningReaderTests {
    @Test(arguments: [Qwen35PromptAttention.causal, .bidirectional])
    func readMatchesTheModelLayers(attention: Qwen35PromptAttention) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let ids = tokens(37)
            let reference = referenceRead(model, ids, bidirectional: attention == .bidirectional)
            let read = try model.read(
                model.prompt(tokens: ids), attention: attention, chunkSize: 1000,
                residualLayers: [1, 3])
            #expect(maxDifference(read.hidden, reference.hidden) < 1e-4)
            #expect(
                maxDifference(read.residuals!, stacked([reference.inputs[1], reference.inputs[3]]))
                    < 1e-4)
        }
    }

    @Test func causalReadMatchesThePrefill() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let ids = tokens(29)
            let hidden = model.languageModel.model(
                MLXArray(ids.map { Int32($0) }).reshaped(1, -1),
                cache: try model.newCache(parameters: nil))
            let read = try model.read(
                model.prompt(tokens: ids), attention: .causal, chunkSize: 1000)
            #expect(maxDifference(read.hidden, hidden[0, ids.count - 1]) < 1e-4)
        }
    }

    @Test func twoWayReadsDifferFromOneWay() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let prompt = try model.prompt(tokens: tokens(20))
            let causal = try model.read(prompt, attention: .causal, chunkSize: 1000)
            let twoWay = try model.read(prompt, attention: .bidirectional, chunkSize: 1000)
            #expect(maxDifference(causal.hidden, twoWay.hidden) > 1e-3)
        }
    }

    @Test(arguments: [Qwen35PromptAttention.causal, .bidirectional])
    func chunksDoNotChangeTheRead(attention: Qwen35PromptAttention) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let prompt = try model.prompt(tokens: tokens(41))
            let whole = try model.read(
                prompt, attention: attention, chunkSize: 1000, residualLayers: [2])
            let chunked = try model.read(
                prompt, attention: attention, chunkSize: 6, residualLayers: [2])
            #expect(maxDifference(whole.hidden, chunked.hidden) < 1e-4)
            #expect(maxDifference(whole.residuals!, chunked.residuals!) < 1e-4)
        }
    }

    @Test(arguments: [Qwen35PromptAttention.causal, .bidirectional], [4, 64])
    func aSharedPrefixDoesNotChangeTheRead(attention: Qwen35PromptAttention, chunk: Int) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let ids = tokens(33)
            let whole = try model.read(
                model.prompt(tokens: ids), attention: attention, chunkSize: 1000,
                residualLayers: [1, 3])
            let state = try model.readPrefix(
                model.prompt(tokens: Array(ids[..<24])), attention: attention, chunkSize: chunk + 1)
            #expect(state.count == 24 && state.nextPosition == 24)
            let prefix = Optional(state)
            let suffix = try model.prompt(tokens: Array(ids[24...]), continuing: prefix)
            let continued = try model.read(
                suffix, attention: attention, chunkSize: chunk, residualLayers: [1, 3],
                continuing: prefix)
            #expect(maxDifference(whole.hidden, continued.hidden) < 1e-4)
            #expect(maxDifference(whole.residuals!, continued.residuals!) < 1e-4)
        }
    }

    /// Query blocks and the fused kernel, which a small score budget forces on the GPU, give
    /// the attention of one unfused call.
    @Test(
        .enabled(if: Device.defaultDevice().deviceType == .gpu, "needs a GPU"),
        arguments: [false, true])
    func attentionUnderAScoreBudget(causal: Bool) {
        let queries = MLXRandom.normal([1, 4, 1100, 64], key: MLXRandom.key(1))
        let keys = MLXRandom.normal([1, 2, 1300, 64], key: MLXRandom.key(2))
        let values = MLXRandom.normal([1, 2, 1300, 64], key: MLXRandom.key(3))
        let whole = Qwen35.attention(
            queries, keys: keys, values: values, visible: 1250, scale: 0.125, causal: causal)
        // 512 rows per block, then too few rows for blocks.
        let rowBytes = 1250 * 4 * queries.itemSize
        for budget in [512 * rowBytes, 100 * rowBytes] {
            let cut = Qwen35.attention(
                queries, keys: keys, values: values, visible: 1250, scale: 0.125,
                causal: causal, scoreBudget: budget)
            #expect(maxDifference(whole, cut) < 1e-4)
        }
    }

    @Test func float32GatedNormRestoresTheActivationPrecision() {
        let norm = Qwen35Language.RMSNormGated(dimensions: 128)
        let input = MLXRandom.normal([1, 5, 2, 128], key: MLXRandom.key(1)).asType(.bfloat16)
        let gate = MLXRandom.normal(input.shape, key: MLXRandom.key(2)).asType(.bfloat16)
        let expected = norm(input.asType(.float32), gate: gate.asType(.float32))
        let actual = norm(input, gate: gate)
        #expect(actual.dtype == .bfloat16)
        #expect(maxDifference(actual, expected.asType(.bfloat16)) == 0)
    }

    @Test func tiedDecisionEmbeddingCanBeFileBacked() throws {
        let original = try tinyQwen35()
        #expect(original.inputOnlyEmbeddings.isEmpty)
        let embedding = original.languageModel.model.embedTokens
        embedding.update(
            parameters: ModuleParameters.unflattened([
                ("weight", embedding.weight.asType(.bfloat16))
            ]))
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(
            arrays: Dictionary(uniqueKeysWithValues: original.parameters().flattened()),
            metadata: ["format": "mlx"], url: directory.appending(component: "model.safetensors"))
        let reader = Qwen35(forDecisions: original.config)
        try loadWeights(modelDirectory: directory, model: reader, embeddingStorage: .backed)
        #if canImport(Darwin)
        #expect(try reader.memory().backed > 0)
        #endif
        let ids = [12, 4, 12, 501]
        let prompt = try reader.prompt(tokens: ids)
        #expect(maxDifference(prompt.embeddings, try original.prompt(tokens: ids).embeddings) == 0)
        let hidden = MLXRandom.normal([64], key: MLXRandom.key(5)).asType(.bfloat16)
        let expected = original.languageModel.model.embedTokens.asLinear(
            hidden.asType(.float32).reshaped(1, -1)
        ).reshaped(-1)
        let scores = reader.logits(hidden, ids: ids)
        #expect(scores.dtype == .float32)
        #expect(maxDifference(scores, expected.take(MLXArray(ids.map(Int32.init)))) < 1e-4)
    }

    @Test func sharedPrefixDoesNotBecomeAParameter() throws {
        let contract = try #require(
            try H2OLightningContract(serveConfiguration: Data(serveConfiguration.utf8)))
        let processor = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self, from: Data(processorConfiguration.utf8))
        let model = H2OLightning(
            try tinyQwen35(), contract: contract, calibration: nil, imageProcessing: processor)
        let weights = model.parameters()
        let questions: [DecisionQuestion] = [.bool("First?"), .bool("Second?")]
        var table = [String: [Int]]()
        for (index, question) in questions.enumerated() {
            let user = H2OLightningPrompt.userTurn(
                state: "state", question: question, labels: ["A", "B"], ask: contract.ask)
            let prompt = H2OLightningPrompt.chat(system: contract.system, user: user, images: 0)
            table[prompt] = tokens(17) + [20 + index]
        }
        let reading = try H2OLightningReading(
            mode: "jevbench", parameters: ["attention_mode": "causal"], contract: contract)
        _ = try model.probabilities(
            state: "state", questions: questions, tokenizer: TableTokenizer(table: table),
            reading: reading, chunkSize: 4)
        try model.update(parameters: weights, verify: .all)
    }

    @Test func quantizedHeadScoresSelectedLabelsInFloat32() throws {
        let model = try tinyQwen35(tied: false)
        let weight = try #require(model.languageModel.lmHead).weight.asType(.bfloat16)
        let head = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        model.languageModel.update(modules: ModuleChildren.unflattened([("lm_head", head)]))
        let hidden = MLXRandom.normal([64], key: MLXRandom.key(6)).asType(.bfloat16)
        let ids = [12, 4, 12, 501]
        let all = head(hidden.asType(.float32).reshaped(1, -1)).reshaped(-1)
        let scores = model.logits(hidden, ids: ids)
        #expect(scores.dtype == .float32)
        #expect(maxDifference(scores, all.take(MLXArray(ids.map(Int32.init)))) < 1e-4)
    }

    @Test func encodingImagesSeparatelyPreservesPatchOrder() throws {
        let model = try tinyQwen35()
        let frames = [THW(1, 4, 4), THW(1, 2, 4)]
        let patches = frames.enumerated().map { index, frame in
            MLXRandom.normal([frame.product, 3 * 2 * 16 * 16], key: MLXRandom.key(UInt64(index)))
        }
        let together = try model.imageFeatures(pixels: concatenated(patches), frames: frames)
        let separate = try zip(patches, frames).map {
            try model.imageFeatures(pixels: $0, frames: [$1])
        }
        #expect(maxDifference(together, concatenated(separate)) < 1e-4)
    }

    @Test func labelLogitsMatchTheVocabularyHead() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try tinyQwen35()
            let read = try model.read(
                model.prompt(tokens: tokens(9)), attention: .bidirectional, chunkSize: 1000)
            let all = model.languageModel.model.embedTokens.asLinear(read.hidden.reshaped(1, 1, -1))
                .reshaped(-1)
            let ids = [7, 3, 300]
            #expect(
                maxDifference(
                    model.logits(read.hidden, ids: ids), all.take(MLXArray(ids.map { Int32($0) })))
                    < 1e-4)
        }
    }
}

// MARK: - Prompt and serving rules

/// The parts of `serve_config.json` the contract reads, as H2O ships them.
private let serveConfiguration = """
    {
        "temperature": {"choice": {"2": 0.79, "3": 0.97, "4": 0.97, "5": 0.97, ">=6": 1.04},
                        "score": 0.97, "noul": 0.97},
        "noul_floor": 0.801,
        "idk": {"cutoff": 0.8},
        "prompt": {"contract": "cygnet", "system": "Long system.", "trim": true,
                   "max_state_tokens": 16000,
                   "system_override": "Short system.", "ask": "Answer with exactly one letter:"},
        "image": {"max_images": 8, "max_pixels": 1638400, "reread_budget": 3276800,
                  "reread_below": 0.8, "temperature": {"2": 1.08, "3": 0.81, "4": 0.81,
                  "5": 0.97, ">=6": 1.13}},
        "wide_labels": [["A", [32]], ["B", [33]], ["C", [34]], ["D", [35]], ["E", [36]],
            ["F", [37]], ["G", [38]], ["H", [39]], ["I", [40]], ["J", [41]], ["K", [42]],
            ["L", [43]], ["M", [44]], ["N", [45]], ["O", [46]], ["P", [47]], ["Q", [48]],
            ["R", [49]], ["S", [50]], ["T", [51]], ["U", [52]], ["V", [53]], ["W", [54]],
            ["X", [55]], ["Y", [56]], ["Z", [57]], ["a", [64]]],
        "calibrators": {"residual": {"file": "calhead_4b_yfr.json", "md5": "x"}}
    }
    """

private let processorConfiguration = """
    {"patch_size":16,"temporal_patch_size":2,"merge_size":2,
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
     "image_processor_type":"Qwen2VLImageProcessorFast"}
    """

@Suite struct H2OLightningContractTests {
    private let contract: H2OLightningContract

    init() throws {
        contract = try #require(
            try H2OLightningContract(serveConfiguration: Data(serveConfiguration.utf8)))
    }

    @Test func readsTheServingContract() {
        #expect(contract.system == "Short system.")
        #expect(contract.labels.count == 27 && contract.labels[26].label == "a")
        #expect(contract.labels[0].ids == [32])
        #expect(contract.calibrationHead == "calhead_4b_yfr.json")
        #expect(contract.imageStateTokens == 3202)
    }

    @Test func temperaturesFollowTheOptionCount() {
        #expect(contract.temperature(.choice, options: 2, images: false) == 0.79)
        #expect(contract.temperature(.choice, options: 4, images: false) == 0.97)
        #expect(contract.temperature(.choice, options: 40, images: false) == 1.04)
        #expect(contract.temperature(.bool, options: 2, images: false) == 0.97)
        #expect(contract.temperature(.score, options: 7, images: false) == 0.97)
        #expect(contract.temperature(.bool, options: 2, images: true) == 1.08)
        #expect(contract.temperature(.score, options: 6, images: true) == 1.13)
    }

    @Test func singleCountsTakePrecedenceOverRanges() throws {
        let temperature = try JSONDecoder().decode(
            H2OLightningContract.Temperature.self,
            from: Data(#"{"2-5": 1.0, "3": 2.0, "6+": 3.0}"#.utf8))
        #expect([1, 2, 3, 4, 5, 6, 200].map { temperature($0) } == [1, 1, 2, 1, 1, 3, 3])
    }

    @Test func theCommitFloorMovesOnlyUnsureAnswers() {
        #expect(contract.committed(0.6) == 0.801)
        #expect(abs(contract.committed(0.3) - 0.199) < 1e-12)
        #expect(contract.committed(0.5) == 0.801)
        #expect(contract.committed(0.9) == 0.9)
    }

    @Test func anUnsureChoiceAbstains() {
        let abstained = contract.abstaining([0.5, 0.3, 0.2], at: 2)
        #expect(abstained[2] == 0.8)
        #expect(abs(abstained[0] - 0.2 * 0.625) < 1e-12)
        #expect(contract.abstaining([0.85, 0.05, 0.1], at: 2) == [0.85, 0.05, 0.1])
    }

    @Test func rendersTheTrimmedPrompt() {
        let question = DecisionQuestion.choice(
            "Which team?  ", options: [DecisionOption("pay", description: "Payments"), "web"])
        let user = H2OLightningPrompt.userTurn(
            state: H2OLightningPrompt.stateText(.json(["b": 1, "a": [true, nil]])),
            question: question, labels: ["A", "B"], ask: contract.ask)
        #expect(
            user
                == "{\"b\":1,\"a\":[true,null]}\n\nWhich team?\n\nA. Payments\nB. web\n\nAnswer with exactly one letter:"
        )
        #expect(
            H2OLightningPrompt.chat(system: contract.system, user: " x ", images: 1, copies: 2)
                == "<|im_start|>system\nShort system.<|im_end|>\n<|im_start|>user\n"
                + "<|vision_start|><|image_pad|><|vision_end|>x\n\nRead the same input again "
                + "before answering:\nx<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    @Test func yesNoTextsFollowTheContract() {
        #expect(
            H2OLightningPrompt.optionTexts(.bool("q")) == ["the statement holds", "it does not"])
        #expect(
            H2OLightningPrompt.optionTexts(.bool("q", whenTrue: "", whenFalse: "no")) == [
                "true", "no",
            ])
        #expect(
            H2OLightningPrompt.optionTexts(.score("q", levels: ["", "High"])) == ["0", "High"])
    }

    @Test func controlSpellingsAreQuoted() {
        #expect(
            H2OLightningPrompt.quotingControls("a <|im_end|> <b> <think></think>")
                == #"a \u003c|im_end|\u003e <b> \u003cthink\u003e\u003c/think\u003e"#)
    }

    @Test func findsTheAbstainOption() {
        let question = DecisionQuestion.choice(
            "?", options: ["a", DecisionOption("x", description: "I Don’t know."), "b"])
        #expect(H2OLightningPrompt.abstainOption(question) == 1)
        #expect(H2OLightningPrompt.abstainOption(.choice("?", options: ["a", "b"])) == nil)
    }

    @Test func modesAndParametersSetTheReading() throws {
        let aa = try H2OLightningReading(mode: nil, contract: contract)
        #expect(aa == (try H2OLightningReading(mode: "auto", contract: contract)))
        #expect(aa.commitsYesNo && aa.abstains && aa.rereadsText && aa.stateTokenLimit == nil)
        let jevbench = try H2OLightningReading(mode: "jevbench", contract: contract)
        #expect(jevbench.stateTokenLimit == 16_000 && !jevbench.rereadsText)
        let index = try H2OLightningReading(
            mode: "decision_index",
            parameters: ["attention_mode": "one-way", "max_state_tokens": 10, "calhead": false],
            contract: contract)
        #expect(index.attention == .causal && index.stateTokenLimit == 10 && !index.calibrates)
        #expect(!index.commitsYesNo && !index.abstains)
        #expect(throws: DecisionError.unsupportedMode("fast")) {
            try H2OLightningReading(mode: "fast", contract: contract)
        }
        #expect(throws: DecisionError.self) {
            try H2OLightningReading(
                mode: nil, parameters: ["max_state_tokens": 0], contract: contract)
        }
    }

    @Test func theContainerChecksModesAndParameterNames() throws {
        let capabilities = DecisionCapabilities(
            questionKinds: [.bool], media: [], modes: ["a"], defaultMode: "a",
            parameters: ["x"])
        let request = DecisionRequest(
            state: "s", questions: [.init(name: "q", question: .bool("?"))])
        try validateDecisionRequest(
            request, options: .mode("a", parameters: ["x": 1]), capabilities: capabilities)
        #expect(throws: DecisionError.unsupportedMode("b")) {
            try validateDecisionRequest(request, options: .mode("b"), capabilities: capabilities)
        }
        #expect(throws: DecisionError.self) {
            try validateDecisionRequest(
                request, options: .init(parameters: ["y": 1]), capabilities: capabilities)
        }
    }
}

@Suite struct H2OLightningRoutingTests {
    private func directory(serveConfiguration: String?) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "h2o-routing-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"model_type": "qwen3_5"}"#.utf8)
            .write(to: directory.appending(component: "config.json"))
        if let serveConfiguration {
            try Data(serveConfiguration.utf8)
                .write(to: directory.appending(component: "serve_config.json"))
        }
        return directory
    }

    /// A Qwen3.5 checkpoint is a decision model only with H2O's serving contract beside it.
    @Test(arguments: [
        (serveConfiguration, true), (nil, false),
        (#"{"prompt": {"contract": "other"}}"#, false), ("{}", false),
    ])
    func routesOnTheServingContract(serveConfiguration: String?, supported: Bool) throws {
        let directory = try directory(serveConfiguration: serveConfiguration)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(try DecisionModelFactory.shared.supports(directory) == supported)
    }

    @Test func oneJevMarkerTakesPrecedenceOverServingSettings() throws {
        let directory = try directory(serveConfiguration: "not json")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"format_id":"onejev-slot-v2"}"#.utf8)
            .write(to: directory.appending(component: "decision_config.json"))
        #expect(try DecisionModelFactory.shared.supports(directory))
    }

    @Test(arguments: [
        "not json", #"{"prompt":{"contract":"cygnet"}}"#,
        serveConfiguration.replacingOccurrences(of: #""score": 0.97"#, with: #""score": {}"#),
        serveConfiguration.replacingOccurrences(
            of: #""score": 0.97"#, with: #""score": {"5-2":1}"#),
    ])
    func malformedServingContractNamesTheFile(_ contents: String) throws {
        let directory = try directory(serveConfiguration: contents)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect {
            try DecisionModelFactory.shared.supports(directory)
        } throws: { error in
            if case ModelFactoryError.configurationDecodingError("serve_config.json", _, _) = error
            {
                return true
            }
            return false
        }
    }

    @Test(arguments: ["calhead_4b_yfr.json", "tokenizer_contract.json"])
    func malformedOptionalFileFailsBeforeLoadingWeights(_ file: String) async throws {
        let directory = try directory(serveConfiguration: serveConfiguration)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(processorConfiguration.utf8).write(
            to: directory.appending(component: "preprocessor_config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: file))
        let loader = TableTokenizerLoader(tokenizer: TableTokenizer(table: [:]))
        await #expect {
            try await DecisionModelFactory.shared.loadContainer(from: directory, using: loader)
        } throws: { error in
            if case ModelFactoryError.configurationDecodingError(let name, _, _) = error {
                return name == file
            }
            return false
        }
    }

    @Test func onlyMissingCalibrationWeightsAllowTemperatureFallback() throws {
        let directory = try directory(serveConfiguration: serveConfiguration)
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifest = """
            {"kind":"Y_FR","weights":"calhead_4b_yfr.npz","residual":{"layers":[10],"dim":2560},
             "feature_index":[0,1,2,3,4,5,6,7,12,13,14,15]}
            """
        let head = try H2OLightningCalibration(manifest: Data(manifest.utf8), directory: directory)
        #expect(head == nil)

        // A ZIP64 header that ends before its size field must fail without reading past EOF.
        var header = Data(repeating: 0, count: 30)
        header[0 ..< 4] = Data([0x50, 0x4b, 0x03, 0x04])
        header[18 ..< 22] = Data(repeating: 0xff, count: 4)
        try header.write(to: directory.appending(component: "calhead_4b_yfr.npz"))
        #expect(throws: DecisionError.self) {
            try H2OLightningCalibration(manifest: Data(manifest.utf8), directory: directory)
        }
    }
}

// MARK: - Real weights

/// The checkpoint and fixtures for the gated real-weight suite, named by environment
/// variables. `tools/h2o_lightning_fixtures.py` writes the fixture file.
enum H2OLightningFixtures {
    private static let environment = ProcessInfo.processInfo.environment

    /// The `h2oai/h2o-lightning-4b` snapshot with `calhead_4b_yfr.npz`,
    /// `MLX_H2O_LIGHTNING_MODEL`.
    static let model = environment["MLX_H2O_LIGHTNING_MODEL"].map { URL(fileURLWithPath: $0) }

    /// The directory `tools/h2o_lightning_fixtures.py` writes, `MLX_H2O_LIGHTNING_FIXTURES`.
    static let directory = environment["MLX_H2O_LIGHTNING_FIXTURES"].map {
        URL(fileURLWithPath: $0)
    }

    struct File: Decodable {
        var cases: [Case]
        var calibration: Calibration
    }

    struct Case: Decodable {
        var name: String
        /// File names in the fixture directory.
        var images: [String]
        var state: State
        var questions: [D1Fixtures.Question]
        var readings: [String: Reading]
    }

    struct Reading: Decodable {
        var inputTokens: Int
        var texts: [String: [Int]]
        var probabilities: [[Double]]
    }

    struct Calibration: Decodable {
        var p1, first, again, residual, features, calibrated: [Double]
        var inputTokens: Int
        var temperature: Double
    }

    /// A text state, or a JSON object's members in order.
    struct State: Decodable {
        var value: DecisionState

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                value = .text(text)
                return
            }
            let members = try container.decode([[JSONValue]].self)
            value = .json(
                .object(
                    members.map {
                        guard case .string(let key) = $0[0] else { fatalError("state key") }
                        return DecisionJSON.Member(key: key, value: DecisionJSON($0[1]))
                    }))
        }
    }

    static func file() throws -> File {
        let url = try #require(directory).appending(component: "h2o-lightning-4b-float32.json")
        return try JSONDecoder().decode(File.self, from: Data(contentsOf: url))
    }
}

/// Python's token ids, keyed by Python's prompt texts, stand in for the tokenizer, so a
/// prompt that differs from H2O's by one character fails the lookup.
private struct TableTokenizer: Tokenizer {
    var table: [String: [Int]]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard let ids = table[text] else {
            Issue.record("No Python ids for prompt:\n\(text)")
            return []
        }
        return ids
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

private struct TableTokenizerLoader: TokenizerLoader {
    var tokenizer: TableTokenizer
    func load(from directory: URL) async throws -> any Tokenizer { tokenizer }
}

private func loadLightning(_ directory: URL, table: [String: [Int]] = [:]) async throws
    -> (H2OLightning, any Tokenizer)
{
    var table = table
    // The tokenizer contract's probes, so the loader's check passes.
    let probes = try JSONDecoder().decode(
        H2OLightningPrompt.TokenizerContract.self,
        from: Data(contentsOf: directory.appending(component: "tokenizer_contract.json")))
    for probe in probes.probes { table[probe.text] = probe.ids }
    let data = try Data(contentsOf: directory.appending(component: "serve_config.json"))
    let contract = try #require(try H2OLightningContract(serveConfiguration: data))
    return try await DecisionModelFactory.shared.loadH2OLightning(
        resolved: ResolvedModelConfiguration(directory: directory), contract: contract,
        tokenizerLoader: TableTokenizerLoader(tokenizer: TableTokenizer(table: table)))
}

/// H2O's shim and calibration head over mlx-vlm's Qwen3.5 (the fixture) against this port,
/// in float32 on the GPU. Needs `MLX_H2O_LIGHTNING_MODEL` and `MLX_H2O_LIGHTNING_FIXTURES`.
@Suite(
    .serialized,
    .enabled(if: H2OLightningFixtures.model != nil && H2OLightningFixtures.directory != nil))
struct H2OLightningParityTests {
    /// A fixture reading's name: the mode, then `name=value` request settings.
    private static func options(_ name: String) -> DecisionExecutionOptions {
        let words = name.split(separator: " ")
        let parameters = words.dropFirst().map { $0.split(separator: "=") }
        return .mode(
            DecisionMode(rawValue: String(words[0])),
            parameters: Dictionary(
                uniqueKeysWithValues: parameters.map {
                    (String($0[0]), DecisionJSON.string(String($0[1])))
                }))
    }

    @Test func servedProbabilitiesMatchTheShim() async throws {
        let file = try H2OLightningFixtures.file()
        var table = [String: [Int]]()
        for reading in file.cases.flatMap(\.readings.values) {
            table.merge(reading.texts) { a, _ in a }
        }
        let directory = try #require(H2OLightningFixtures.model)
        let (model, tokenizer) = try await loadLightning(directory, table: table)
        #expect(model.calibration != nil)
        // Float32 like the reference, the vision tower too, which loads on first use.
        try await model.base.loadMediaComponents([.vision])
        for module in [model.base, try model.base.vision()] as [Module] {
            module.update(
                parameters: ModuleParameters.unflattened(
                    module.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) }))
        }

        for testCase in file.cases {
            for (name, expected) in testCase.readings.sorted(by: { $0.key < $1.key }) {
                let options = Self.options(name)
                let reading = try H2OLightningReading(
                    mode: options.mode, parameters: options.parameters, contract: model.contract)
                let images = try testCase.images.map {
                    try OrientedImage(
                        .url(try #require(H2OLightningFixtures.directory).appending(component: $0)))
                }
                let start = Date()
                let served = try model.probabilities(
                    state: testCase.state.value,
                    questions: testCase.questions.map(\.named.question),
                    images: images, tokenizer: tokenizer, reading: reading)
                let difference = maxAbsDiff(served.probabilities, expected.probabilities)
                print(
                    "\(testCase.name) \(name): max |Δp| \(difference), "
                        + String(format: "%.2f s", Date().timeIntervalSince(start)))
                #expect(served.inputTokens == expected.inputTokens, "\(testCase.name) \(name)")
                // The vision towers of mlx-vlm and transformers already differ by this much on
                // the image case's unsure question, read two-way.
                let tolerance = testCase.images.isEmpty ? 2e-3 : 0.05
                #expect(difference < tolerance, "\(testCase.name) \(name)")
            }
        }
    }

    @Test func checkpointPrecisionAndVisionEviction() async throws {
        let directory = try #require(H2OLightningFixtures.model)
        let (model, _) = try await loadLightning(directory)
        let before = try model.memory()
        #expect(before.components.isEmpty)
        #if canImport(Darwin)
        #expect(before.backed > 0)
        #endif
        let read = try model.base.read(
            model.base.prompt(tokens: tokens(64)), attention: .bidirectional,
            chunkSize: 64, residualLayers: [10, 16, 21, 26])
        #expect(read.hidden.dtype == .bfloat16)
        #expect(read.residuals?.dtype == .bfloat16)
        #expect(model.base.logits(read.hidden, ids: [32, 33]).dtype == .float32)
        try await model.base.loadMediaComponents([.vision])
        let loaded = try model.memory()
        #expect(loaded.components.map(\.kind) == [.vision])
        #expect(loaded.total > before.total)
        #expect(model.evict([.vision]) == [.vision])
        #expect(try model.memory().total == before.total)
    }

    @Test func calibrationHeadMatchesTheReference() throws {
        let directory = try #require(H2OLightningFixtures.model)
        let reference = try H2OLightningFixtures.file().calibration
        let head = try #require(
            try H2OLightningCalibration(
                manifest: Data(contentsOf: directory.appending(component: "calhead_4b_yfr.json")),
                directory: directory))
        let features = H2OLightningCalibration.features(
            reference.p1, isYesNo: false, isImage: false, inputTokens: reference.inputTokens,
            temperature: reference.temperature, reads: (reference.first, reference.again))
        #expect(maxAbsDiff([features], [reference.features]) < 1e-12)
        let calibrated = head.calibrated(
            reference.p1, features: features, residual: reference.residual.map(Float.init))
        #expect(maxAbsDiff([calibrated], [reference.calibrated]) < 1e-9)
    }
}

/// Read speed and peak memory of the two-way engine on synthetic prompts. Needs
/// `MLX_H2O_LIGHTNING_MODEL` and `MLX_H2O_LIGHTNING_BENCH=1`; run it in Release.
@Suite(
    .serialized,
    .enabled(
        if: H2OLightningFixtures.model != nil
            && ProcessInfo.processInfo.environment["MLX_H2O_LIGHTNING_BENCH"] == "1"))
struct H2OLightningBenchmarks {
    @Test func twoWayReads() async throws {
        let directory = try #require(H2OLightningFixtures.model)
        let (lightning, _) = try await loadLightning(directory)
        let model = lightning.base
        let memory = try lightning.memory()
        print(
            "weights \(memory.model / 1_048_576) MiB, file-backed \(memory.backed / 1_048_576) MiB")
        for length in [64, 256, 1024, 4096, 16_384, 32_768] {
            let ids = (0 ..< length).map { 1000 + ($0 * 7919) % 100_000 }
            for attention in [Qwen35PromptAttention.bidirectional, .causal] {
                for chunk in [512, H2OLightning.chunkSize] {
                    _ = try model.read(
                        model.prompt(tokens: Array(ids.prefix(64))), attention: attention,
                        chunkSize: chunk)
                    Memory.clearCache()
                    let base = Memory.activeMemory
                    Memory.peakMemory = 0
                    let start = Date()
                    let read = try model.read(
                        model.prompt(tokens: ids), attention: attention, chunkSize: chunk,
                        residualLayers: [10, 16, 21, 26])
                    eval(model.logits(read.hidden, ids: Array(32 ... 57)), read.residuals!)
                    let seconds = Date().timeIntervalSince(start)
                    print(
                        "\(attention) \(length) tokens, chunk \(chunk): "
                            + String(
                                format: "%.3f s, %.0f tok/s, peak +%.0f MiB", seconds,
                                Double(length) / seconds,
                                Double(Memory.peakMemory - base) / 1_048_576))
                }
            }
        }
    }
}
