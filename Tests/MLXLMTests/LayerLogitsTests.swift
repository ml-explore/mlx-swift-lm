// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

@Suite(.serialized)
struct LayerLogitsTests {

    enum Architecture: CaseIterable {
        case llama, qwen3, qwen35, qwen35MoE, qwen35Vision

        /// The vision model scores the first token in its own prefill.
        var unobservedTokens: Int { self == .qwen35Vision ? 1 : 0 }
    }

    private static let layerCount = 3
    private static let prompt = [1, 2, 3, 4, 5]

    private func makeModel(
        _ architecture: Architecture, layers: Int = layerCount, tied: Bool, bits: Int?
    ) throws -> any LanguageModel {
        // Qwen3.5 alternates linear and full attention, and compiles across layers.
        let hybrid = """
            "full_attention_interval": 2, "linear_num_value_heads": 2,
            "linear_num_key_heads": 1, "linear_key_head_dim": 32,
            "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            """
        let experts = """
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            """
        func text(_ type: String, _ extra: String = "") -> String {
            """
            {
                "model_type": "\(type)", \(extra)
                "hidden_size": 64, "num_hidden_layers": \(layers), "intermediate_size": 128,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                "rms_norm_eps": 0.00001, "vocab_size": 100, "tie_word_embeddings": \(tied)
            }
            """
        }
        func decode<T: Decodable>(_ json: String) throws -> T {
            try JSONDecoder().decode(T.self, from: Data(json.utf8))
        }
        let model: any LanguageModel =
            switch architecture {
            case .llama: LlamaModel(try decode(text("llama")))
            case .qwen3: Qwen3Model(try decode(text("qwen3")))
            case .qwen35: Qwen35TextModel(try decode(text("qwen3_5_text", hybrid)))
            case .qwen35MoE: Qwen35MoEModel(try decode(text("qwen3_5_moe", hybrid + experts)))
            case .qwen35Vision:
                Qwen35(
                    try decode(
                        """
                        {
                            "model_type": "qwen3_5", "vocab_size": 100,
                            "image_token_id": 90, "video_token_id": 91,
                            "vision_start_token_id": 92, "vision_end_token_id": 93,
                            "text_config": \(text("qwen3_5_text", hybrid)),
                            "vision_config": {
                                "model_type": "qwen3_5", "depth": 1, "hidden_size": 32,
                                "intermediate_size": 64, "out_hidden_size": 64, "num_heads": 2,
                                "patch_size": 16, "spatial_merge_size": 2,
                                "temporal_patch_size": 2, "num_position_embeddings": 16
                            }
                        }
                        """))
            }
        // Training turns compiled decoding off.
        model.train(false)
        if let bits { quantize(model: model, groupSize: 32, bits: bits) }
        return model
    }

    /// The model cut after its first `layers` layers, with the same weights.
    private func truncated(
        _ model: any LanguageModel, _ architecture: Architecture, layers: Int, tied: Bool,
        bits: Int?
    ) throws -> any LanguageModel {
        let short = try makeModel(architecture, layers: layers, tied: tied, bits: bits)
        let weights = model.parameters().flattened().filter { key, _ in
            !(layers ..< Self.layerCount).contains { key.contains("model.layers.\($0).") }
        }
        try short.update(parameters: .unflattened(weights), verify: .all)
        return short
    }

    private func reported(
        _ model: any LanguageModel, _ parameters: GenerateParameters
    ) throws -> [GenerateTokenLogProbabilities] {
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(Self.prompt)), model: model, parameters: parameters)
        var values: [GenerateTokenLogProbabilities] = []
        while iterator.next() != nil {
            values.append(try #require(iterator.lastLogProbabilities).materialize())
        }
        return values
    }

    @Test(arguments: Architecture.allCases, [(true, nil), (false, nil), (true, 4), (false, 4)])
    func everyLayerMatchesTheModelCutAfterIt(
        _ architecture: Architecture, _ head: (tied: Bool, bits: Int?)
    ) throws {
        try withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = try makeModel(architecture, tied: head.tied, bits: head.bits)
            // The penalty changes what is sampled, not the layers.
            let values = try reported(
                model,
                .init(
                    maxTokens: 4, temperature: 0, logProbabilities: 3,
                    logProbabilityLayers: true, repetitionPenalty: 1.3))
            #expect(values.count == 4)

            for layers in 1 ... Self.layerCount {
                let short = try truncated(
                    model, architecture, layers: layers, tied: head.tied, bits: head.bits)
                var tokens = Self.prompt
                for (index, value) in values.enumerated() {
                    defer { tokens.append(value.chosen.token) }
                    guard index >= architecture.unobservedTokens else {
                        #expect(value.chosen.layerLogits == nil)
                        continue
                    }
                    let input = LMInput.Text(tokens: MLXArray(tokens)[.newAxis])
                    let expected = short(input, cache: nil, state: nil).logits[0, -1]
                        .asArray(Float.self)
                    for token in [value.chosen] + value.topLogProbabilities {
                        let logits = try #require(token.layerLogits)
                        #expect(logits.count == Self.layerCount)
                        #expect(
                            abs(logits[layers - 1] - expected[token.token])
                                < MatmulPrecision.splitTolerance)
                    }
                }
            }
        }
    }

    /// Runs in `bfloat16`, where every architecture decodes compiled.
    @Test(arguments: Architecture.allCases)
    func layersLeaveTheOtherValuesUnchanged(_ architecture: Architecture) throws {
        try withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = try makeModel(architecture, tied: true, bits: nil)
            model.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            var parameters = GenerateParameters(
                maxTokens: 8, temperature: 0.8, logProbabilities: 3, seed: 7)
            let plain = try reported(model, parameters)
            parameters.logProbabilityLayers = true
            let layered = try reported(model, parameters)

            #expect(plain.allSatisfy { $0.chosen.layerLogits == nil })
            #expect(
                layered.dropFirst(architecture.unobservedTokens)
                    .allSatisfy { $0.chosen.layerLogits?.count == Self.layerCount })
            #expect(layered.map(\.chosen.token) == plain.map(\.chosen.token))
            #expect(layered.map(\.chosen.logProbability) == plain.map(\.chosen.logProbability))
            #expect(layered.map(\.entropy) == plain.map(\.entropy))
        }
    }

    @Test func layersNeedLogProbabilities() throws {
        let model = try makeModel(.llama, tied: true, bits: nil)
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(Self.prompt)), model: model,
            parameters: .init(maxTokens: 1, temperature: 0, logProbabilityLayers: true))
        #expect(iterator.next() != nil)
        #expect(iterator.lastLogProbabilities == nil)
    }

    @Test func onlyTheChosenTokenWithoutTopCandidates() throws {
        let model = try makeModel(.qwen3, tied: true, bits: nil)
        let value = try #require(
            try reported(
                model,
                .init(
                    maxTokens: 1, temperature: 0, logProbabilities: 0,
                    logProbabilityLayers: true)
            ).first)
        #expect(value.topLogProbabilities.isEmpty)
        #expect(value.chosen.layerLogits?.count == Self.layerCount)
    }

    /// An adapter's output is not a product with its base weight rows.
    @Test func projectionKeepsTheForwardOfAnAdaptedHead() {
        final class Adapted: Linear {
            override func callAsFunction(_ x: MLXArray) -> MLXArray { super.callAsFunction(x) * 2 }
        }
        let hidden = MLXRandom.normal([3, 16])
        let tokens = MLXArray([7, 2] as [Int32])
        let embedding = Embedding(embeddingCount: 10, dimensions: 16)
        for head in [Linear(16, 10, bias: true), Adapted(16, 10, bias: true)] {
            let logits = vocabularyProjection(
                hidden, of: tokens, head: head, embedding: embedding)
            #expect(
                allClose(logits, take(head(hidden), tokens, axis: -1), atol: 1e-2)
                    .item(Bool.self))
        }
    }

    @Test func transformerRequestsTheLayers() {
        var parameters = GenerateParameters()
        LogProbabilityGenerationTransformer.logProbabilities(topCount: 2, layers: true)
            .configure(&parameters)
        #expect(parameters.logProbabilityLayers)
        #expect(parameters.logProbabilities == 2)
    }
}
