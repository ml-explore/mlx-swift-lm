// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import os

@testable import MLXVLM

/// A tokenizer that gives one id to each known token in a text and has a fixed chat template.
private struct StubTokenizer: Tokenizer {
    static let imageTokenId = 9
    static let ids = [
        "<image>": imageTokenId, "<fake_token_around_image>": 10, "<global-img>": 11, "\n": 12,
    ]

    var promptTokens: [Int] = [1, imageTokenId, 2]

    func convertTokenToId(_ token: String) -> Int? { Self.ids[token] }
    func convertIdToToken(_ id: Int) -> String? { Self.ids.first { $0.value == id }?.key }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

    /// Reads known tokens from the front of the text; `<row_r_col_c>` markers become id 13.
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var tokens = [Int]()
        var rest = Substring(text)
        while !rest.isEmpty {
            if let (token, id) = Self.ids.first(where: { rest.hasPrefix($0.key) }) {
                tokens.append(id)
                rest = rest.dropFirst(token.count)
            } else if rest.hasPrefix("<row_"), let end = rest.firstIndex(of: ">") {
                tokens.append(13)
                rest = rest[rest.index(after: end)...]
            } else {
                rest = rest.dropFirst()
            }
        }
        return tokens
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { promptTokens }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
}

@Suite("Granite Docling", .serialized)
struct GraniteDoclingTests {

    // MARK: - Fixtures

    /// The fields of `config.json` that the two published checkpoints differ in.
    private struct Checkpoint {
        var routerHiddenSize = "128"
        var attentionMultiplier = 0.015625
        var textHiddenSize = 1024
        var textIntermediateSize = 2048
        var textLayers = 28
        var logitsScaling = 4
        var residualMultiplier = 0.263
        var maxPositionEmbeddings = 32768
        var deepStackIndexes = "[3, 7, 10]"
        var visionHiddenSize = 768
        var visionIntermediateSize = 3072
        var visionHeads = 12
        var visionLayers = 12
        var scaleFactor = 4
        var useFineRoute = true

        /// `ibm-granite/granite-docling-v2-500m-mlx`
        static let v2_500M = Checkpoint()

        /// `ibm-granite/granite-docling-v2-2b-mlx`
        static let v2_2B = Checkpoint(
            routerHiddenSize: "null", attentionMultiplier: 0.0078125, textHiddenSize: 2048,
            textIntermediateSize: 8192, textLayers: 24, logitsScaling: 8, residualMultiplier: 0.22,
            maxPositionEmbeddings: 131072, deepStackIndexes: "[8, 16, 24]", visionHiddenSize: 1152,
            visionIntermediateSize: 4304, visionHeads: 16, visionLayers: 27, scaleFactor: 2,
            useFineRoute: false)

        var json: String {
            """
            {
              "architectures": ["GraniteDoclingForConditionalGeneration"],
              "density_router_hidden_size": \(routerHiddenSize),
              "density_router_loss_weight": 0.1,
              "density_router_threshold": 0.4,
              "eos_token_id": 100257,
              "image_token_id": 100337,
              "model_type": "granite_docling",
              "text_config": {
                "attention_bias": false,
                "attention_multiplier": \(attentionMultiplier),
                "embedding_multiplier": 12,
                "hidden_act": "silu",
                "hidden_size": \(textHiddenSize),
                "intermediate_size": \(textIntermediateSize),
                "logits_scaling": \(logitsScaling),
                "max_position_embeddings": \(maxPositionEmbeddings),
                "mlp_bias": false,
                "model_type": "granite_docling_text",
                "num_attention_heads": 16,
                "num_hidden_layers": \(textLayers),
                "num_key_value_heads": 4,
                "residual_multiplier": \(residualMultiplier),
                "rms_norm_eps": 1e-05,
                "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
                "tie_word_embeddings": true,
                "vocab_size": 133800,
                "num_mtp_layers": 3
              },
              "tie_word_embeddings": true,
              "vision_config": {
                "deepstack_visual_indexes": \(deepStackIndexes),
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": \(visionHiddenSize),
                "image_size": 512,
                "intermediate_size": \(visionIntermediateSize),
                "layer_norm_eps": 1e-06,
                "model_type": "granite_docling_vision",
                "num_attention_heads": \(visionHeads),
                "num_channels": 3,
                "num_hidden_layers": \(visionLayers),
                "out_hidden_size": \(textHiddenSize),
                "patch_size": 16,
                "scale_factor": \(scaleFactor),
                "use_fine_route": \(useFineRoute)
              }
            }
            """
        }
    }

    private func configuration(_ json: String) throws -> GraniteDoclingConfiguration {
        try JSONDecoder.json5().decode(GraniteDoclingConfiguration.self, from: Data(json.utf8))
    }

    /// `processor_config.json` of the 500M (`dense_min_aspect` 1.2, `image_seq_len` 64) or
    /// of the 2B (`dense_min_aspect` 0.0, `image_seq_len` 256).
    private func processorConfiguration(
        denseMinAspect: Double = 1.2, imageSequenceLength: Int = 64, tileSize: Int = 512
    ) throws -> GraniteDoclingProcessorConfiguration {
        let json = """
            {
              "image_processor": {
                "crop_to_patches": true,
                "dense_max_aspect": 2.5,
                "dense_max_patches": 54,
                "dense_max_scale": 0.75,
                "dense_min_aspect": \(denseMinAspect),
                "do_convert_rgb": true,
                "do_normalize": true,
                "do_rescale": true,
                "do_resize": true,
                "fine_route": false,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_processor_type": "GraniteDoclingImageProcessor",
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "max_patches": 32,
                "min_patches": 1,
                "resample": 3,
                "rescale_factor": 0.00392156862745098,
                "size": {"height": \(tileSize), "width": \(tileSize)}
              },
              "image_seq_len": \(imageSequenceLength),
              "processor_class": "GraniteDoclingProcessor"
            }
            """
        return try JSONDecoder.json5().decode(
            GraniteDoclingProcessorConfiguration.self, from: Data(json.utf8))
    }

    /// A small random model: 16-pixel tiles of 4-pixel patches, so a tile gives 4 image
    /// tokens on the coarse path and 16 on the fine path.
    private func tinyModel(router: Bool = true, fineRoute: Bool = true, threshold: Float = 0.4)
        throws -> GraniteDocling
    {
        let config = try configuration(
            tinyJSON(router: router, fineRoute: fineRoute, threshold: threshold))
        // Pin the initializer weights. Task-local, so parallel tests do not share the stream.
        let model = withRandomState(MLXRandom.RandomState(seed: 1)) { GraniteDocling(config) }
        model.train(false)
        eval(model)
        return model
    }

    private func tinyJSON(router: Bool = true, fineRoute: Bool = true, threshold: Float = 0.4)
        -> String
    {
        """
        {
          "model_type": "granite_docling",
          "image_token_id": 9,
          "density_router_hidden_size": \(router ? "8" : "null"),
          "density_router_threshold": \(threshold),
          "text_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 50,
            "attention_multiplier": 0.125, "embedding_multiplier": 12, "logits_scaling": 1,
            "residual_multiplier": 0.25,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"}
          },
          "vision_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "image_size": 16, "patch_size": 4,
            "out_hidden_size": 16, "scale_factor": 2, "deepstack_visual_indexes": [0, 1],
            "use_fine_route": \(fineRoute)
          }
        }
        """
    }

    private func setParameters(_ model: GraniteDocling, _ values: [String: MLXArray]) {
        model.update(parameters: ModuleParameters.unflattened(values))
        eval(model)
    }

    private func input(tiles: Int, tokensPerTile: Int) -> LMInput {
        var ids = [1]
        for _ in 0 ..< tiles {
            ids += [10] + Array(repeating: 9, count: tokensPerTile)
        }
        ids += [2, 3]
        let pixels = randomPixels([tiles, 16, 16, 3], seed: 7)
        return LMInput(
            text: .init(tokens: MLXArray(ids).expandedDimensions(axis: 0)),
            image: .init(pixels: pixels))
    }

    private func logits(
        _ model: GraniteDocling, _ input: LMInput, prefill: PrefillParameters = .init()
    ) throws -> MLXArray {
        let result = try model.prepare(
            input, cache: model.newCache(parameters: nil), state: nil, prefill: prefill)
        guard case .logits(let output) = result else {
            Issue.record("prepare did not return logits")
            return MLXArray(0)
        }
        return output.logits[0..., -1, 0...]
    }

    // MARK: - Configuration

    @Test("Decodes the 500M checkpoint's configuration")
    func configuration500M() throws {
        let config = try configuration(Checkpoint.v2_500M.json)

        #expect(config.imageTokenId == 100337)
        #expect(config.densityRouterHiddenSize == 128)
        #expect(config.densityRouterThreshold == 0.4)

        let text = config.textConfiguration
        #expect(text.hiddenSize == 1024)
        #expect(text.hiddenLayers == 28)
        #expect(text.attentionHeads == 16)
        #expect(text.kvHeads == 4)
        #expect(text.attentionMultiplier == 0.015625)
        #expect(text.embeddingMultiplier == 12)
        #expect(text.logitsScaling == 4)
        #expect(text.residualMultiplier == 0.263)
        #expect(text.ropeTheta == 10_000_000)
        #expect(text.ropeScaling == nil)
        #expect(text.tieWordEmbeddings)

        let vision = config.visionConfiguration
        #expect(vision.hiddenSize == 768)
        #expect(vision.hiddenLayers == 12)
        #expect(vision.scaleFactor == 4)
        #expect(vision.deepStackVisualIndexes == [3, 7, 10])
        #expect(vision.useFineRoute)
        #expect(vision.imageSize == 512)
        #expect(vision.patchSize == 16)
    }

    @Test("Decodes the 2B checkpoint's configuration, which has no router")
    func configuration2B() throws {
        let config = try configuration(Checkpoint.v2_2B.json)

        #expect(config.densityRouterHiddenSize == nil)
        #expect(config.textConfiguration.hiddenSize == 2048)
        #expect(config.textConfiguration.hiddenLayers == 24)
        #expect(config.textConfiguration.attentionMultiplier == 0.0078125)
        #expect(config.textConfiguration.logitsScaling == 8)
        #expect(config.textConfiguration.maxPositionEmbeddings == 131072)
        #expect(config.visionConfiguration.hiddenSize == 1152)
        #expect(config.visionConfiguration.hiddenLayers == 27)
        #expect(config.visionConfiguration.scaleFactor == 2)
        #expect(config.visionConfiguration.deepStackVisualIndexes == [8, 16, 24])
        #expect(!config.visionConfiguration.useFineRoute)
    }

    @Test("Rejects a router without a fine path, and mismatched hidden sizes")
    func configurationValidation() throws {
        var routerWithoutFinePath = Checkpoint.v2_500M
        routerWithoutFinePath.useFineRoute = false
        #expect(throws: ModelFactoryError.self) {
            try configuration(routerWithoutFinePath.json)
        }

        let mismatched = Checkpoint.v2_500M.json.replacingOccurrences(
            of: "\"out_hidden_size\": 1024", with: "\"out_hidden_size\": 512")
        #expect(throws: ModelFactoryError.self) {
            try configuration(mismatched)
        }
    }

    /// Each of these stopped the process when the model was built or used.
    @Test(
        "The registry rejects a model configuration that the model cannot use",
        arguments: [
            // The fine path would shuffle by a factor of zero.
            ("\"scale_factor\": 2", "\"scale_factor\": 1"),
            ("\"scale_factor\": 2", "\"scale_factor\": 0"),
            ("\"scale_factor\": 2", "\"scale_factor\": 3"),
            ("\"deepstack_visual_indexes\": [0, 1]", "\"deepstack_visual_indexes\": []"),
            ("\"deepstack_visual_indexes\": [0, 1]", "\"deepstack_visual_indexes\": [0, 2]"),
            ("\"patch_size\": 4", "\"patch_size\": 0"),
            ("\"patch_size\": 4", "\"patch_size\": 5"),
            ("\"num_key_value_heads\": 1", "\"num_key_value_heads\": 0"),
            (
                "\"num_attention_heads\": 2, \"num_key_value_heads\": 1",
                "\"num_attention_heads\": 3"
            ),
            (
                "\"num_attention_heads\": 2, \"image_size\"",
                "\"num_attention_heads\": 3, \"image_size\""
            ),
            ("\"out_hidden_size\": 16", "\"out_hidden_size\": 18"),
        ])
    func registryRejectsModelConfiguration(field: String, replacement: String) async throws {
        let json = tinyJSON()
        #expect(json.contains(field))
        await #expect(throws: ModelFactoryError.self) {
            _ = try await VLMTypeRegistry.shared.createModel(
                configuration: Data(json.replacingOccurrences(of: field, with: replacement).utf8),
                modelType: "granite_docling")
        }
    }

    @Test(
        "The registry rejects a processor configuration that the processor cannot use",
        arguments: [
            "{\"image_processor\": {\"image_mean\": [0.5, 0.5]}}",
            "{\"image_processor\": {\"image_std\": [0.5, 0.5, 0.5, 0.5]}}",
            "{\"image_processor\": {\"min_patches\": 4, \"max_patches\": 2}}",
            "{\"image_processor\": {\"min_patches\": 4, \"dense_max_patches\": 2}}",
            "{\"image_processor\": {\"min_patches\": 0}}",
            "{\"image_processor\": {\"size\": {\"height\": 0, \"width\": 512}}}",
            "{\"image_seq_len\": 0}",
        ])
    func registryRejectsProcessorConfiguration(json: String) async throws {
        await #expect(throws: ModelFactoryError.self) {
            _ = try await VLMProcessorTypeRegistry.shared.createModel(
                configuration: Data(json.utf8), processorType: "GraniteDoclingProcessor",
                tokenizer: StubTokenizer())
        }
    }

    /// The defaults of mlx-vlm 0.8.4's `granite_docling/config.py`.
    @Test("A missing field has the reference default")
    func configurationDefaults() throws {
        let config = try configuration("{}")
        #expect(config.imageTokenId == 100337)
        #expect(config.densityRouterHiddenSize == nil)
        #expect(config.densityRouterThreshold == 0.4)

        let text = config.textConfiguration
        #expect(text.hiddenSize == 1024)
        #expect(text.intermediateSize == 2048)
        #expect(text.hiddenLayers == 28)
        #expect(text.attentionHeads == 16)
        #expect(text.kvHeads == 4)
        #expect(text.vocabularySize == 133800)
        #expect(text.attentionMultiplier == 0.015625)
        #expect(text.embeddingMultiplier == 12)
        #expect(text.logitsScaling == 4)
        #expect(text.residualMultiplier == 0.263)
        #expect(text.rmsNormEps == 1e-5)
        #expect(text.maxPositionEmbeddings == 32768)
        #expect(!text.attentionBias)
        #expect(!text.mlpBias)
        #expect(text.tieWordEmbeddings)
        #expect(text.ropeTheta == 10000)

        let vision = config.visionConfiguration
        #expect(vision.hiddenSize == 768)
        #expect(vision.intermediateSize == 3072)
        #expect(vision.hiddenLayers == 12)
        #expect(vision.attentionHeads == 12)
        #expect(vision.numChannels == 3)
        #expect(vision.imageSize == 512)
        #expect(vision.patchSize == 16)
        #expect(vision.layerNormEps == 1e-6)
        #expect(vision.outHiddenSize == 1024)
        #expect(vision.scaleFactor == 4)
        #expect(vision.deepStackVisualIndexes == [3, 7, 10])
        #expect(vision.useFineRoute)
    }

    @Test("A missing num_key_value_heads is 4, and a null is the attention head count")
    func keyValueHeads() throws {
        let missing = try configuration("{\"text_config\": {\"num_attention_heads\": 8}}")
        #expect(missing.textConfiguration.kvHeads == 4)

        let null = try configuration(
            "{\"text_config\": {\"num_attention_heads\": 8, \"num_key_value_heads\": null}}")
        #expect(null.textConfiguration.kvHeads == 8)
    }

    @Test("A missing processor field has the reference default")
    func processorConfigurationDefaults() throws {
        let config = try JSONDecoder.json5().decode(
            GraniteDoclingProcessorConfiguration.self, from: Data("{}".utf8))
        #expect(config.imageSequenceLength == 64)
        #expect(config.imageProcessor.size.height == 512)
        #expect(config.imageProcessor.size.width == 512)
        #expect(config.imageProcessor.imageMean == [0.48145466, 0.4578275, 0.40821073])
        #expect(config.imageProcessor.imageStd == [0.26862954, 0.26130258, 0.27577711])
        #expect(config.imageProcessor.cropToPatches)
        #expect(config.imageProcessor.minPatches == 1)
        #expect(config.imageProcessor.maxPatches == 32)
        #expect(config.imageProcessor.denseMaxPatches == 0)
        #expect(config.imageProcessor.denseMaxScale == 0)
        #expect(config.imageProcessor.denseMinAspect == 0)
        #expect(config.imageProcessor.denseMaxAspect == 0)
        #expect(!config.imageProcessor.fineRoute)
        #expect(config.useFineRoute)
    }

    @Test("Decodes both checkpoints' processor configurations")
    func processorConfigurations() throws {
        let small = try processorConfiguration()
        #expect(small.imageSequenceLength == 64)
        #expect(small.imageProcessor.size.height == 512)
        #expect(small.imageProcessor.size.width == 512)
        #expect(small.imageProcessor.maxPatches == 32)
        #expect(small.imageProcessor.denseMaxPatches == 54)
        #expect(small.imageProcessor.denseMaxScale == 0.75)
        #expect(small.imageProcessor.denseMinAspect == 1.2)
        #expect(small.imageProcessor.denseMaxAspect == 2.5)
        #expect(!small.imageProcessor.fineRoute)
        #expect(small.imageMeanTuple.0 == 0.48145466)

        let large = try processorConfiguration(denseMinAspect: 0, imageSequenceLength: 256)
        #expect(large.imageSequenceLength == 256)
        #expect(large.imageProcessor.denseMinAspect == 0)
    }

    // MARK: - Weights

    @Test("Sanitizing maps Transformers keys to the module tree")
    func sanitize() async throws {
        let model = try tinyModel()
        let weights: [String: MLXArray] = [
            "model.text_model.embed_tokens.weight": MLXArray.zeros([50, 16]),
            "model.text_model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([16, 16]),
            "model.vision_model.embeddings.patch_embedding.weight": MLXArray.zeros([16, 3, 4, 4]),
            "model.vision_model.embeddings.position_ids": MLXArray.zeros([1, 16]),
            "model.vision_model.connector.fine.projection.weight": MLXArray.zeros([16, 16]),
            "model.density_router.att.weight": MLXArray.zeros([1, 16]),
            "lm_head.weight": MLXArray.zeros([50, 16]),
            "mtp.layers.0.weight": MLXArray.zeros([16, 16]),
        ]

        let sanitized = try model.sanitize(weights: weights)

        #expect(
            Set(sanitized.keys) == [
                "language_model.model.embed_tokens.weight",
                "language_model.model.layers.0.self_attn.q_proj.weight",
                "vision_model.embeddings.patch_embedding.weight",
                "vision_model.connector.fine.projection.weight",
                "density_router.att.weight",
            ])
        // PyTorch (out, in, kH, kW) becomes MLX (out, kH, kW, in).
        #expect(
            sanitized["vision_model.embeddings.patch_embedding.weight"]?.shape == [16, 4, 4, 3])
    }

    @Test("Preparing a checkpoint renames the layer settings with the tensors")
    func prepareCheckpoint() throws {
        let model = try tinyModel()
        let checkpoint = ModelCheckpoint(
            weights: [
                "model.text_model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([16, 16]),
                "model.density_router.fc1.weight": MLXArray.zeros([8, 16]),
                "mtp.layers.0.weight": MLXArray.zeros([16, 16]),
            ],
            perLayerQuantization: .init(perLayerQuantization: [
                "model.text_model.layers.0.self_attn.q_proj": .quantize(
                    .init(groupSize: 32, bits: 8)),
                "model.density_router.fc1": .skip,
                "mtp.layers.0": .skip,
            ]))

        let prepared = try model.prepareCheckpoint(checkpoint)

        #expect(
            Set(prepared.weights.keys) == [
                "language_model.model.layers.0.self_attn.q_proj.weight",
                "density_router.fc1.weight",
            ])
        let settings = try #require(prepared.perLayerQuantization?.perLayerQuantization)
        #expect(
            Set(settings.keys) == [
                "language_model.model.layers.0.self_attn.q_proj", "density_router.fc1",
            ])

        // Two names for one tensor are an error, not a silent overwrite.
        #expect(throws: ModelCheckpoint.MappingError.self) {
            _ = try model.sanitize(weights: [
                "model.vision_model.post_layernorm.weight": MLXArray.zeros([16]),
                "vision_model.post_layernorm.weight": MLXArray.zeros([16]),
            ])
        }
    }

    @Test("Sanitizing keeps keys and shapes that are already in MLX form")
    func sanitizeConverted() async throws {
        let model = try tinyModel()
        let weights: [String: MLXArray] = [
            "language_model.model.norm.weight": MLXArray.zeros([16]),
            "vision_model.embeddings.patch_embedding.weight": MLXArray.zeros([16, 4, 4, 3]),
            "density_router.fc2.bias": MLXArray.zeros([1]),
        ]

        let sanitized = try model.sanitize(weights: weights)

        #expect(Set(sanitized.keys) == Set(weights.keys))
        #expect(
            sanitized["vision_model.embeddings.patch_embedding.weight"]?.shape == [16, 4, 4, 3])
    }

    @Test("The module tree has the checkpoints' weight keys")
    func parameterKeys() async throws {
        let keys = Set(try tinyModel().parameters().flattened().map(\.0))
        for key in [
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.2.self_attn.o_proj.weight",
            "language_model.model.layers.0.mlp.gate_proj.weight",
            "language_model.model.norm.weight",
            "vision_model.embeddings.patch_embedding.bias",
            "vision_model.embeddings.position_embedding.weight",
            "vision_model.encoder.layers.1.self_attn.out_proj.bias",
            "vision_model.encoder.layers.0.mlp.fc1.weight",
            "vision_model.post_layernorm.weight",
            "vision_model.connector.ln_in.weight",
            "vision_model.connector.coarse.projection.weight",
            "vision_model.connector.coarse.deepstack_mergers.1.linear_2.bias",
            "vision_model.connector.fine.deepstack_mergers.0.layer_norm.weight",
            "vision_model.connector.mlp_fc2.weight",
            "vision_model.connector.ln_out.bias",
            "density_router.att.weight",
            "density_router.norm.weight",
            "density_router.fc1.bias",
            "density_router.fc2.weight",
        ] {
            #expect(keys.contains(key), "missing \(key)")
        }
        #expect(!keys.contains { $0.contains("lm_head") || $0.contains("positions") })

        let plain = Set(
            try tinyModel(router: false, fineRoute: false).parameters().flattened().map(\.0))
        #expect(!plain.contains { $0.hasPrefix("density_router") || $0.contains(".fine.") })
    }

    // MARK: - Tiling

    /// Grids from mlx-vlm 0.8.1's `GraniteDoclingImageProcessor.get_tile_grid`.
    @Test(
        "Tile grids match mlx-vlm for the 500M's processor configuration",
        arguments: [
            (768, 1552, 4, 2), (1224, 1632, 4, 3), (1749, 2222, 5, 4), (1480, 1928, 4, 3),
            (2250, 1750, 4, 5), (1700, 2200, 4, 3), (512, 512, 1, 1), (300, 200, 2, 3),
            (1024, 512, 1, 2), (4000, 500, 1, 8), (500, 4000, 8, 1), (2550, 3300, 4, 3),
            (3300, 2550, 6, 8), (1000, 1000, 2, 2), (9000, 300, 1, 16),
        ])
    func tileGrid500M(width: Int, height: Int, rows: Int, columns: Int) throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer())
        let grid = processor.tileGrid(height: height, width: width)
        #expect(grid.rows == rows)
        #expect(grid.columns == columns)
    }

    @Test("A very large page gets a grid")
    func tileGridLargePage() throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer())
        // The product of the sides does not fit in Int.
        let grid = processor.tileGrid(height: 1 << 40, width: 1 << 40)
        #expect(grid.rows == 5)
        #expect(grid.columns == 5)
    }

    /// The 2B has no lower aspect limit, so a portrait page that the standard grid would
    /// scale below `dense_max_scale` also gets the dense grid.
    @Test(
        "Tile grids match mlx-vlm for the 2B's processor configuration",
        arguments: [
            (1700, 2200, 4, 3), (2550, 3300, 8, 6), (3300, 2550, 6, 8), (512, 512, 1, 1),
        ])
    func tileGrid2B(width: Int, height: Int, rows: Int, columns: Int) throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(denseMinAspect: 0, imageSequenceLength: 256),
            tokenizer: StubTokenizer())
        let grid = processor.tileGrid(height: height, width: width)
        #expect(grid.rows == rows)
        #expect(grid.columns == columns)
    }

    // MARK: - Prompt

    @Test("A one-tile page has one row marker and no global tile")
    func pagePromptSingleTile() throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 2), tokenizer: StubTokenizer())
        #expect(
            processor.pagePrompt(rows: 1, columns: 1, fineRoute: false)
                == "<fake_token_around_image><row_1_col_1><image><image>\n")
    }

    @Test("A tiled page lists tiles by row, then the global tile")
    func pagePromptGrid() throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 1), tokenizer: StubTokenizer())
        let marker = "<fake_token_around_image>"
        let expected = [
            "\(marker)<row_1_col_1><image>\(marker)<row_1_col_2><image>\n",
            "\(marker)<row_2_col_1><image>\(marker)<row_2_col_2><image>\n",
            "\n\(marker)<global-img><image>\(marker)",
        ].joined()
        #expect(processor.pagePrompt(rows: 2, columns: 2, fineRoute: false) == expected)
    }

    @Test("The fine route has four times as many image tokens for each tile")
    func pagePromptFineRoute() throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 2), tokenizer: StubTokenizer())
        let prompt = processor.pagePrompt(rows: 1, columns: 2, fineRoute: true)
        // Two tiles and the global tile, each with 4 x 2 image tokens.
        #expect(prompt.components(separatedBy: "<image>").count - 1 == 3 * 8)
    }

    @Test("The message has the page images before the prompt text")
    func messageLayout() throws {
        let image = UserInput.Image.ciImage(CIImage(color: .white))
        let message = GraniteDoclingMessageGenerator().generate(
            message: .user("<doclang>", images: [image]))

        #expect(message["role"] as? String == "user")
        let content = try #require(message["content"] as? [[String: String]])
        #expect(content == [["type": "image"], ["type": "text", "text": "<doclang>"]])
    }

    // MARK: - Processor

    private func page(width: CGFloat, height: CGFloat) -> UserInput.Image {
        .ciImage(
            CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5))
                .cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    @Test(
        "Granite Docling 258M uses Idefics3 tile settings and one image token run per crop",
        arguments: [
            (width: 12, height: 16, split: true, crops: 5),
            (width: 26, height: 50, split: true, crops: 3),
            (width: 12, height: 16, split: false, crops: 1),
        ])
    func idefics3Page(width: Int, height: Int, split: Bool, crops: Int) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(
            component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        // The checkpoint stores the tile size and the token count in separate files.
        let settings = """
            {"processor_class":"Idefics3Processor","image_mean":[0.5,0.5,0.5],
             "image_std":[0.5,0.5,0.5],"size":{"longest_edge":32},
             "max_image_size":{"longest_edge":16},"do_image_splitting":\(split)}
            """
        try Data(settings.utf8).write(
            to: directory.appending(component: "preprocessor_config.json"))
        try Data(#"{"processor_class":"Idefics3Processor","image_seq_len":4}"#.utf8)
            .write(to: directory.appending(component: "processor_config.json"))
        let resolved = try await resolveProcessorConfiguration(
            from: directory,
            context: VLMProcessorLoadingContext(
                modelId: "test", modelType: "idefics3", configurationData: Data("{}".utf8)),
            registry: .shared)
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: resolved.data, processorType: resolved.processorType,
            tokenizer: StubTokenizer())
        let image = page(width: CGFloat(width), height: CGFloat(height))
        let input = try await processor.prepare(
            input: UserInput(chat: [.user("Convert this page.", images: [image])]))
        #expect(input.image?.pixels.shape == [crops, 16, 16, 3])
        let tokens = input.text.tokens.asArray(Int.self)
        // The template's prefix and suffix surround the tile rows, then the global view.
        let tile = [10, 13, 9, 9, 9, 9]
        let row = crops == 5 ? tile + tile + [12] : tile + [12]
        let grid = split ? row + row + [12] : []
        #expect(tokens == [1] + grid + [10, 11, 9, 9, 9, 9, 10, 2])
    }

    @Test(
        "Idefics3 rejects a missing or ambiguous image placeholder",
        arguments: [[1, 2], [1, 9, 9, 2]])
    func idefics3InvalidTemplate(tokens: [Int]) throws {
        let config = try JSONDecoder().decode(
            Idefics3ProcessorConfiguration.self,
            from: Data(
                """
                {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
                 "size":{"longest_edge":16},"image_seq_len":4}
                """.utf8))
        let processor = Idefics3Processor(config, tokenizer: StubTokenizer(promptTokens: tokens))
        #expect(throws: VLMError.self) {
            try processor.prepare(
                input: UserInput(
                    chat: [.user("Convert this page.", images: [page(width: 16, height: 16)])]))
        }
    }

    @Test("The tiles hold their own part of the page, and the global tile holds all of it")
    func preprocessTiles() throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(tileSize: 16), tokenizer: StubTokenizer())
        // A 32 x 32 page of four colors. Core Image has its origin at the bottom left.
        let colors: [[CGFloat]] = [
            [0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8], [0.6, 0.6, 0.2],
        ]
        let origins: [(CGFloat, CGFloat)] = [(0, 16), (16, 16), (0, 0), (16, 0)]
        var image = CIImage.empty()
        for (color, origin) in zip(colors, origins) {
            image = CIImage(color: CIColor(red: color[0], green: color[1], blue: color[2]))
                .cropped(to: CGRect(x: origin.0, y: origin.1, width: 16, height: 16))
                .composited(over: image)
        }

        let page = try processor.preprocess(image: image, processing: nil)

        #expect(page.rows == 2)
        #expect(page.columns == 2)
        #expect(page.pixels.shape == [5, 16, 16, 3])
        let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
        let std: [Float] = [0.26862954, 0.26130258, 0.27577711]
        func expected(_ quadrant: Int) -> MLXArray {
            MLXArray((0 ..< 3).map { (Float(colors[quadrant][$0]) - mean[$0]) / std[$0] })
        }
        func close(_ pixel: MLXArray, _ quadrant: Int) -> Bool {
            allClose(pixel, expected(quadrant), rtol: 0, atol: 0.05).item(Bool.self)
        }
        // Tiles in row-major order from the top left, each of one color.
        for quadrant in 0 ..< 4 {
            #expect(close(page.pixels[quadrant, 2, 2], quadrant), "tile \(quadrant)")
            #expect(close(page.pixels[quadrant, 13, 13], quadrant), "tile \(quadrant)")
        }
        // The global tile has the four colors in its four quarters.
        for (quadrant, (row, column)) in [(4, 4), (4, 12), (12, 4), (12, 12)].enumerated() {
            #expect(close(page.pixels[4, row, column], quadrant), "global tile \(quadrant)")
        }
    }

    @Test("Prepare tiles the page and expands its placeholder")
    func prepareExpandsPlaceholder() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 4, tileSize: 16),
            tokenizer: StubTokenizer())

        // A 32 x 16 page: two tiles in one row, then the global tile.
        let input = try await processor.prepare(
            input: UserInput(chat: [.user("<doclang>", images: [page(width: 32, height: 16)])]))

        let tile = [10, 13, 9, 9, 9, 9]
        let global = [10, 11, 9, 9, 9, 9, 10]
        let expected: [Int] = [[1], tile, tile, [12, 12], global, [2]].flatMap { $0 }
        #expect(input.text.tokens.asArray(Int.self) == expected)
        #expect(input.image?.pixels.shape == [3, 16, 16, 3])
    }

    @Test("The fine_route context value selects the fine layout")
    func prepareFineRoute() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 4, tileSize: 16),
            tokenizer: StubTokenizer())
        var userInput = UserInput(chat: [.user("<doclang>", images: [page(width: 16, height: 16)])])
        userInput.additionalContext = [GraniteDoclingProcessor.fineRouteKey: true]

        let input = try await processor.prepare(input: userInput)

        let tokens = input.text.tokens.asArray(Int.self)
        #expect(tokens.count(where: { $0 == StubTokenizer.imageTokenId }) == 16)
        #expect(input.image?.pixels.shape == [1, 16, 16, 3])
    }

    @Test("A fine_route array selects the layout of each page")
    func prepareFineRouteForEachPage() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 4, tileSize: 16),
            tokenizer: StubTokenizer(promptTokens: [1, 9, 9, 2]))
        // A one-tile page, then a 32 x 16 page: two tiles and the global tile.
        var userInput = UserInput(
            chat: [
                .user(
                    "<doclang>",
                    images: [page(width: 16, height: 16), page(width: 32, height: 16)])
            ])
        userInput.additionalContext = [GraniteDoclingProcessor.fineRouteKey: [true, false]]

        let input = try await processor.prepare(input: userInput)

        let fineTile = [10, 13] + Array(repeating: 9, count: 16)
        let tile = [10, 13, 9, 9, 9, 9]
        let global = [10, 11, 9, 9, 9, 9, 10]
        let expected: [Int] =
            [[1], fineTile, [12], tile, tile, [12, 12], global, [2]].flatMap { $0 }
        #expect(input.text.tokens.asArray(Int.self) == expected)
        #expect(input.image?.pixels.shape == [4, 16, 16, 3])
        #expect(
            input.image?.frames?.map(\.values).map { [$0.0, $0.1, $0.2] } == [
                [1, 1, 1], [3, 1, 2],
            ])

        userInput.additionalContext = [GraniteDoclingProcessor.fineRouteKey: [true]]
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(input: userInput)
        }
    }

    @Test("Prepare rejects a prompt whose placeholders do not match the pages")
    func prepareRejectsPlaceholderMismatch() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(tileSize: 16),
            tokenizer: StubTokenizer(promptTokens: [1, 2]))
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(
                input: UserInput(chat: [.user("x", images: [page(width: 16, height: 16)])]))
        }
    }

    @Test("Prepare rejects a fine_route value that is not a Bool or a [Bool]")
    func prepareRejectsRouteType() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(imageSequenceLength: 4, tileSize: 16),
            tokenizer: StubTokenizer())
        var userInput = UserInput(chat: [.user("<doclang>", images: [page(width: 16, height: 16)])])
        userInput.additionalContext = [GraniteDoclingProcessor.fineRouteKey: "true"]
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(input: userInput)
        }
    }

    @Test("The loaded processor rejects the fine route for a checkpoint without a fine path")
    func prepareRejectsFineRouteWithoutFinePath() async throws {
        // The factory copies use_fine_route from config.json into the processor configuration.
        let directory = FileManager.default.temporaryDirectory.appending(
            component: "granite-docling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONEncoder().encode(try processorConfiguration(tileSize: 16)).write(
            to: directory.appending(component: "processor_config.json"))
        // The fixture has no processor_class, so name the type as a resolver.
        let registry = VLMProcessorLoadingRegistry(resolvers: [
            ModelTypeProcessorResolver(processorTypes: [
                "granite_docling": "GraniteDoclingProcessor"
            ])
        ])

        func processor(_ checkpoint: Checkpoint) async throws -> any UserInputProcessor {
            let resolved = try await resolveProcessorConfiguration(
                from: directory,
                context: VLMProcessorLoadingContext(
                    modelId: "test", modelType: "granite_docling",
                    configurationData: Data(checkpoint.json.utf8)),
                registry: registry)
            return try await VLMProcessorTypeRegistry.shared.createModel(
                configuration: resolved.data, processorType: resolved.processorType,
                tokenizer: StubTokenizer())
        }
        var userInput = UserInput(chat: [.user("<doclang>", images: [page(width: 16, height: 16)])])
        userInput.additionalContext = [GraniteDoclingProcessor.fineRouteKey: true]

        await #expect(throws: VLMError.processing("This checkpoint has no fine connector path.")) {
            _ = try await processor(.v2_2B).prepare(input: userInput)
        }
        let input = try await processor(.v2_500M).prepare(input: userInput)
        #expect(input.image?.pixels.dim(0) == 1)
    }

    @Test("Prepare checks the placeholders before it reads the pages")
    func prepareChecksLayoutFirst() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(tileSize: 16),
            tokenizer: StubTokenizer(promptTokens: [1, 2]))
        // An image without bounds cannot be read, so its error would come first.
        let unbounded = UserInput.Image.ciImage(CIImage(color: .white))
        await #expect(
            throws: VLMError.processing("Each prompt must have one image placeholder per page.")
        ) {
            _ = try await processor.prepare(
                input: UserInput(chat: [.user("x", images: [unbounded])]))
        }
    }

    @Test("Prepare rejects an image placeholder without a page")
    func prepareRejectsPlaceholderWithoutPage() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer())
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(input: UserInput(chat: [.user("<image>")]))
        }
    }

    @Test("Prepare rejects a page without bounds")
    func prepareRejectsUnboundedPage() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(tileSize: 16), tokenizer: StubTokenizer())
        let unbounded = UserInput.Image.ciImage(CIImage(color: .white))
        await #expect(throws: VLMError.self) {
            _ = try await processor.prepare(
                input: UserInput(chat: [.user("<doclang>", images: [unbounded])]))
        }
    }

    @Test("Prepare rejects video")
    func prepareRejectsVideo() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer())
        let video = UserInput.Video.url(URL(fileURLWithPath: "/tmp/page.mov"))
        await #expect(throws: VLMError.processing("Granite Docling does not accept video")) {
            _ = try await processor.prepare(
                input: UserInput(chat: [.user("<doclang>", videos: [video])]))
        }
    }

    @Test("Prepare rejects audio")
    func prepareRejectsAudio() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer())
        let audio = UserInput.Audio.url(URL(fileURLWithPath: "/tmp/page.wav"))
        await #expect(throws: VLMError.processing("Granite Docling does not accept audio")) {
            _ = try await processor.prepare(
                input: UserInput(chat: [.user("<doclang>", audios: [audio])]))
        }
    }

    @Test("Text-only input carries the prompt and no image")
    func prepareTextOnly() async throws {
        let processor = GraniteDoclingProcessor(
            try processorConfiguration(), tokenizer: StubTokenizer(promptTokens: [1, 2, 3]))
        let input = try await processor.prepare(input: UserInput(chat: [.user("hello")]))
        #expect(input.text.tokens.asArray(Int.self) == [1, 2, 3])
        #expect(input.image == nil)
    }

    // MARK: - Model

    @Test("Both routes prepare and give finite logits", arguments: [4, 16])
    func prepareRoutes(tokensPerTile: Int) async throws {
        let model = try tinyModel()
        let logits = try logits(model, input(tiles: 3, tokensPerTile: tokensPerTile))
        #expect(logits.shape == [1, 50])
        #expect(all(isFinite(logits)).item(Bool.self))
    }

    @Test("Chunked prefill gives the logits of a single forward", arguments: [4, 16])
    func chunkedPrefill(tokensPerTile: Int) async throws {
        let model = try tinyModel()
        let input = input(tiles: 3, tokensPerTile: tokensPerTile)

        let whole = try logits(model, input, prefill: .init(chunking: .unchunked))
        // Chunks of 5 split the image tokens of a tile, and so their DeepStack features.
        let boundaries = OSAllocatedUnfairLock(initialState: [Int]())
        let chunked = try logits(
            model, input,
            prefill: .init(
                stepSize: 5,
                progress: { processed, _ in boundaries.withLock { $0.append(processed) } }
            ))

        #expect(maxAbsDiff(whole, chunked) <= MatmulPrecision.splitTolerance)
        let ids = input.text.tokens.asArray(Int.self)
        #expect(
            boundaries.withLock { $0 }.contains {
                $0 > 0 && $0 < ids.count && ids[$0 - 1] == 9 && ids[$0] == 9
            })
    }

    @Test("The DeepStack features change the logits")
    func deepStackContributes() async throws {
        let model = try tinyModel()
        let input = input(tiles: 1, tokensPerTile: 4)

        // The last layer of each coarse merger gives the DeepStack features. With zero
        // weights, the features are the bias, and the image features stay as they were.
        func logits(deepStackBias: Float) throws -> MLXArray {
            var parameters = [String: MLXArray]()
            for merger in 0 ..< 2 {
                let key = "vision_model.connector.coarse.deepstack_mergers.\(merger).linear_2"
                parameters["\(key).weight"] = MLXArray.zeros([16, 16])
                parameters["\(key).bias"] = MLXArray.full([16], values: MLXArray(deepStackBias))
            }
            setParameters(model, parameters)
            return try self.logits(model, input)
        }
        let withDeepStack = try logits(deepStackBias: 64)
        let withoutDeepStack = try logits(deepStackBias: 0)

        #expect(maxAbsDiff(withDeepStack, withoutDeepStack) > 1e-3)
    }

    @Test("Prepare rejects image tokens that match neither route")
    func prepareRejectsTokenMismatch() async throws {
        let model = try tinyModel()
        #expect(throws: VLMError.self) {
            _ = try logits(model, input(tiles: 2, tokensPerTile: 5))
        }
    }

    @Test("A checkpoint without a fine path rejects the fine layout")
    func prepareRejectsFineLayoutWithoutFinePath() async throws {
        let model = try tinyModel(router: false, fineRoute: false)
        #expect(throws: VLMError.processing("This checkpoint has no fine connector path.")) {
            _ = try logits(model, input(tiles: 2, tokensPerTile: 16))
        }
    }

    @Test("A page after a cached prefix gives the logits of a cold prefill")
    func pageAfterCachedPrefix() async throws {
        let model = try tinyModel()
        // Turn one has one tile; turn two adds a page of three tiles.
        let tile = [10, 9, 9, 9, 9]
        let firstTurn = [1] + tile + [2, 3, 4]
        let ids = firstTurn + tile + tile + tile + [2, 3]
        let pixels = randomPixels([4, 16, 16, 3], seed: 11)
        func input(_ ids: [Int], _ pixels: MLXArray) -> LMInput {
            LMInput(
                text: .init(tokens: MLXArray(ids).expandedDimensions(axis: 0)),
                image: .init(pixels: pixels))
        }
        func lastLogits(_ input: LMInput, cache: [any KVCache], stepSize: Int? = nil) throws
            -> MLXArray
        {
            let prefill = PrefillParameters(
                stepSize: stepSize, chunking: stepSize == nil ? .unchunked : .balanced)
            guard
                case .logits(let output) = try model.prepare(
                    input, cache: cache, state: nil, prefill: prefill)
            else {
                throw VLMError.processing("prepare did not return logits")
            }
            return output.logits[0..., -1, 0...]
        }
        let full = input(ids, pixels)
        let cold = try lastLogits(full, cache: try model.newCache(parameters: nil))

        let cache = try model.newCache(parameters: nil)
        _ = try lastLogits(input(firstTurn, pixels[..<1]), cache: cache)
        let suffix = try #require(model.splitPreparedInput(full, droppingFirst: firstTurn.count))
        #expect(suffix.text.tokens.asArray(Int.self) == Array(ids[firstTurn.count...]))
        #expect(arrayEqual(try #require(suffix.image?.pixels), pixels[1...]).item(Bool.self))
        // Chunks of 5 split the tiles' image tokens at a cache offset that is not zero.
        let warm = try lastLogits(suffix, cache: cache, stepSize: 5)
        #expect(cache[0].offset == ids.count)
        #expect(maxAbsDiff(warm, cold) <= MatmulPrecision.splitTolerance)

        // The same suffix at offset zero, or with other tiles, gives other logits.
        let atZero = try lastLogits(suffix, cache: try model.newCache(parameters: nil))
        #expect(maxAbsDiff(atZero, cold) > 1e-3)
        let otherCache = try model.newCache(parameters: nil)
        _ = try lastLogits(input(firstTurn, pixels[..<1]), cache: otherCache)
        let otherTiles = try lastLogits(
            input(Array(ids[firstTurn.count...]), pixels[..<3]), cache: otherCache)
        #expect(maxAbsDiff(otherTiles, cold) > 1e-3)

        // A cut inside a tile's image tokens cannot be split.
        #expect(model.splitPreparedInput(full, droppingFirst: firstTurn.count + 3) == nil)
    }

    @Test("Pages on different routes give the features of each page alone")
    func mixedRoutes() async throws {
        let model = try tinyModel()
        // Three tiles: the first on the fine path, the others on the coarse path.
        let fine = input(tiles: 3, tokensPerTile: 16)
        let coarse = input(tiles: 3, tokensPerTile: 4)
        let pixels = try #require(coarse.image?.pixels)
        let ids =
            [1, 10] + Array(repeating: 9, count: 16) + [10, 9, 9, 9, 9, 10, 9, 9, 9, 9, 2, 3]
        let mixed = LMInput(
            text: .init(tokens: MLXArray(ids).expandedDimensions(axis: 0)),
            image: .init(pixels: pixels))

        // The cut after the first tile leaves two coarse tiles for the second prefill.
        let cold = try logits(model, mixed)
        let cache = try model.newCache(parameters: nil)
        let firstTurn = LMInput(
            text: .init(tokens: MLXArray(Array(ids[..<18])).expandedDimensions(axis: 0)),
            image: .init(pixels: pixels[..<1]))
        _ = try model.prepare(firstTurn, cache: cache, state: nil, prefill: .init())
        let suffix = try #require(model.splitPreparedInput(mixed, droppingFirst: 18))
        #expect(suffix.image?.pixels.dim(0) == 2)
        guard
            case .logits(let warm) = try model.prepare(
                suffix, cache: cache, state: nil, prefill: .init())
        else {
            Issue.record("prepare did not return logits")
            return
        }
        #expect(
            maxAbsDiff(cold, warm.logits[0..., -1, 0...]) <= MatmulPrecision.splitTolerance)

        #expect(maxAbsDiff(cold, try logits(model, coarse)) > 1e-3)
        #expect(maxAbsDiff(cold, try logits(model, fine)) > 1e-3)
    }

    @Test("Prepare rejects a batch of prompts with images")
    func prepareRejectsBatch() async throws {
        let model = try tinyModel()
        // Two prompts of one tile each, with two tiles: the counts match, the positions do not.
        let one = input(tiles: 1, tokensPerTile: 4)
        let batch = LMInput(
            text: .init(tokens: concatenated([one.text.tokens, one.text.tokens], axis: 0)),
            image: input(tiles: 2, tokensPerTile: 4).image)
        #expect(throws: VLMError.self) {
            _ = try logits(model, batch)
        }
    }

    @Test(
        "The model rejects tiles that the vision model cannot read",
        arguments: [[0, 16, 16, 3], [1, 16, 16], [1, 8, 8, 3], [1, 16, 16, 1], [1, 16, 16, 4]])
    func rejectsTileShape(shape: [Int]) async throws {
        let model = try tinyModel()
        let input = LMInput(
            text: input(tiles: 1, tokensPerTile: 4).text,
            image: .init(pixels: MLXArray.zeros(shape)))
        #expect(throws: VLMError.self) {
            _ = try logits(model, input)
        }
        #expect(throws: VLMError.self) {
            _ = try model.predictFineRoutes(input)
        }
    }

    @Test("The router gives one route for each page, from either layout")
    func predictFineRoutes() async throws {
        let model = try tinyModel()
        #expect(model.hasDensityRouter)
        let coarse = try model.predictFineRoutes(input(tiles: 3, tokensPerTile: 4))
        let fine = try model.predictFineRoutes(input(tiles: 3, tokensPerTile: 16))
        #expect(coarse.count == 1)
        #expect(coarse == fine)
    }

    @Test("A router probability equal to the threshold selects the fine path")
    func predictFineRoutesAtThreshold() async throws {
        let model = try tinyModel(threshold: 0.5)
        // A zero last layer gives a logit of 0, and so a probability of exactly 0.5.
        setParameters(
            model,
            [
                "density_router.fc2.weight": MLXArray.zeros([1, 8]),
                "density_router.fc2.bias": MLXArray.zeros([1]),
            ])
        #expect(try model.predictFineRoutes(input(tiles: 2, tokensPerTile: 4)) == [true])

        setParameters(model, ["density_router.fc2.bias": MLXArray([Float(-0.001)])])
        #expect(try model.predictFineRoutes(input(tiles: 2, tokensPerTile: 4)) == [false])
    }

    @Test("The router routes each page from its own tiles")
    func predictFineRoutesForEachPage() async throws {
        let model = try tinyModel()
        let pixels = try #require(input(tiles: 3, tokensPerTile: 4).image?.pixels)
        func routes(_ pixels: MLXArray, frames: [THW]?) throws -> [Bool] {
            try model.predictFineRoutes(
                LMInput(
                    text: .init(tokens: MLXArray([1])), image: .init(pixels: pixels, frames: frames)
                ))
        }

        // The last bias of the router moves every page's logit by the same amount. Find,
        // for each page alone, the bias at which its route changes to the fine path.
        func setBias(_ bias: Float) {
            setParameters(model, ["density_router.fc2.bias": MLXArray([bias])])
        }
        func changeBias(_ page: MLXArray) throws -> Float {
            var (low, high): (Float, Float) = (-64, 64)
            for _ in 0 ..< 40 {
                let middle = (low + high) / 2
                setBias(middle)
                if try routes(page, frames: nil) == [true] { high = middle } else { low = middle }
            }
            return high
        }
        let (first, second) = (pixels[..<1], pixels[1...])
        let (firstBias, secondBias) = (try changeBias(first), try changeBias(second))
        try #require(abs(firstBias - secondBias) > 1e-3)

        // Between the two, one page takes the fine path and the other does not.
        setBias((firstBias + secondBias) / 2)
        let firstIsFine = firstBias < secondBias
        #expect(try routes(first, frames: nil) == [firstIsFine])
        #expect(try routes(second, frames: nil) == [!firstIsFine])
        #expect(
            try routes(pixels, frames: [THW(1, 1, 1), THW(2, 1, 1)]) == [firstIsFine, !firstIsFine])
        // The pages in the other order: two tiles, then one.
        #expect(
            try routes(concatenated([second, first]), frames: [THW(2, 1, 1), THW(1, 1, 1)])
                == [!firstIsFine, firstIsFine])
    }

    @Test(
        "The router rejects frames that do not divide the tiles into pages",
        arguments: [[1], [1, 3], [3, 0], [-1, 4], [4, -1]])
    func predictFineRoutesRejectsFrames(tilesPerPage: [Int]) async throws {
        let model = try tinyModel()
        let pixels = try #require(input(tiles: 3, tokensPerTile: 4).image?.pixels)
        let input = LMInput(
            text: .init(tokens: MLXArray([1])),
            image: .init(pixels: pixels, frames: tilesPerPage.map { THW($0, 1, 1) }))
        #expect(throws: VLMError.self) {
            _ = try model.predictFineRoutes(input)
        }
    }

    @Test("A checkpoint without a router throws when asked for a route")
    func predictFineRouteWithoutRouter() async throws {
        let model = try tinyModel(router: false)
        #expect(!model.hasDensityRouter)
        #expect(throws: VLMError.processing("This checkpoint has no density router.")) {
            _ = try model.predictFineRoutes(input(tiles: 1, tokensPerTile: 4))
        }
    }

    @Test("The registries know the model and processor types")
    func registration() async throws {
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: JSONEncoder().encode(try processorConfiguration()),
            processorType: "GraniteDoclingProcessor", tokenizer: StubTokenizer())
        #expect(processor is GraniteDoclingProcessor)
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: Data(tinyJSON().utf8), modelType: "granite_docling")
        #expect(model is GraniteDocling)
        #expect(VLMRegistry.graniteDoclingV2_500M.defaultPrompt == "<doclang>")
        #expect(VLMRegistry.graniteDoclingV2_2B_8bit.defaultPrompt == "<doclang>")
    }
}
