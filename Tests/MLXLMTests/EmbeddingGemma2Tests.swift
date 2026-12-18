// Copyright © 2026 Apple Inc.

import CoreImage
import CoreMedia
import Foundation
import ImageIO
import MLX
import MLXEmbedders
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// Deterministic-checkpoint tests for ``EmbeddingGemma2``: reference vectors and audio
/// features from the Transformers float32 implementation, the checkpoint tensor manifest,
/// sequence layout, frame sampling, image resize weights, and task prompts. No weights are
/// downloaded.
struct EmbeddingGemma2Tests {

    /// A tiny text-only config with sliding and global layers of different head sizes.
    private static let tinyConfig =
        #"{"text_config":{"hidden_size":16,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"intermediate_size":32,"hidden_size_per_layer_input":8,"embedding_dim":12,"vocab_size":32,"rms_norm_eps":1e-6,"sliding_window":2,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"per_layer_config":{"01":{"head_dim":8,"num_key_value_heads":1},"03":{"head_dim":8,"num_key_value_heads":1}},"rope_parameters":{"full_attention":{"rope_theta":1000000.0,"rope_type":"default"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}}}}"#

    /// The tiny config plus a small vision encoder and image tokens.
    private static let tinyVisionConfig =
        #"{"text_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"intermediate_size":32,"hidden_size_per_layer_input":8,"embedding_dim":12,"vocab_size":32,"rms_norm_eps":1e-06,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"per_layer_config":{"01":{"head_dim":8,"num_key_value_heads":1}},"rope_parameters":{"full_attention":{"rope_theta":1000000.0,"rope_type":"default"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}}},"vision_config":{"model_type":"gemma4_vision","hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"patch_size":4,"pooling_kernel_size":2,"position_embedding_size":64,"default_output_length":9,"rms_norm_eps":1e-06,"use_clipped_linears":false,"standardize":false,"rope_parameters":{"rope_theta":100.0,"rope_type":"axial"}},"image_token_id":7,"boi_token_id":5,"eoi_token_id":6}"#

    /// `text_config`, `vision_config`, `audio_config`, and media tokens of
    /// `google/embeddinggemma-2`.
    private static let checkpointConfig =
        #"{"text_config":{"attention_bias":false,"attention_dropout":0.0,"bos_token_id":2,"dtype":"bfloat16","embedding_dim":768,"eos_token_id":1,"head_dim":256,"hidden_activation":"gelu_pytorch_tanh","hidden_size":512,"hidden_size_per_layer_input":512,"initializer_range":0.02,"intermediate_size":2048,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],"max_position_embeddings":262144,"model_type":"embedding_gemma2_text","num_attention_heads":4,"num_hidden_layers":24,"num_key_value_heads":2,"pad_token_id":0,"per_layer_config":{"05":{"head_dim":512,"num_key_value_heads":1},"11":{"head_dim":512,"num_key_value_heads":1},"17":{"head_dim":512,"num_key_value_heads":1},"23":{"head_dim":512,"num_key_value_heads":1}},"rms_norm_eps":1e-06,"rope_parameters":{"full_attention":{"rope_theta":1000000.0,"rope_type":"default"},"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}},"sliding_window":512,"vocab_size":262144},"vision_config":{"model_type":"gemma4_vision","hidden_size":768,"intermediate_size":3072,"num_hidden_layers":16,"num_attention_heads":12,"num_key_value_heads":12,"head_dim":64,"patch_size":16,"pooling_kernel_size":3,"position_embedding_size":10240,"default_output_length":280,"rms_norm_eps":1e-06,"use_clipped_linears":false,"standardize":false,"rope_parameters":{"rope_theta":100.0,"rope_type":"axial"}},"audio_config":{"attention_chunk_size":12,"attention_context_left":13,"attention_context_right":0,"attention_invalid_logits_value":-1000000000.0,"attention_logit_cap":50.0,"conv_kernel_size":5,"gradient_clipping":10000000000.0,"hidden_act":"silu","hidden_size":1024,"model_type":"gemma4_audio","num_attention_heads":8,"num_hidden_layers":12,"output_proj_dims":1536,"residual_weight":0.5,"rms_norm_eps":1e-06,"subsampling_conv_channels":[128,32],"use_clipped_linears":true},"image_token_id":258880,"video_token_id":258884,"boi_token_id":255999,"eoi_token_id":258882,"audio_token_id":258881,"boa_token_id":256000,"eoa_token_index":258883}"#

    /// The tiny vision config plus a tiny audio encoder and video and audio tokens.
    private static let tinyMediaConfig = tinyVisionConfig.replacingOccurrences(
        of: #""eoi_token_id":6}"#,
        with:
            #""eoi_token_id":6,"video_token_id":8,"audio_token_id":9,"boa_token_id":10,"eoa_token_index":11,"audio_config":"#
            + tinyAudioConfig(futureContext: 0) + "}")

    private static func decode(_ json: String) throws -> EmbeddingGemma2Configuration {
        try JSONDecoder().decode(EmbeddingGemma2Configuration.self, from: Data(json.utf8))
    }

    private static func deterministicWeights(for model: Module) throws -> [String: MLXArray] {
        Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { (name, value) in
                (name, MLXArray((0 ..< value.size).map { Float($0 % 17 - 8) * 0.05 }, value.shape))
            })
    }

    @Test(arguments: [false, true])
    func configurationRoundTripsWithoutLosingEncodersOrAttention(_ media: Bool) throws {
        let original = try Self.decode(media ? Self.checkpointConfig : Self.tinyConfig)
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(EmbeddingGemma2Configuration.self, from: data)
        #expect(decoded.attention == original.attention)
        #expect(decoded.softTokenIDs == original.softTokenIDs)
        #expect(decoded.embeddingDim == original.embeddingDim)
        #expect(decoded.vision?.encoder.hiddenSize == original.vision?.encoder.hiddenSize)
        #expect(decoded.audio?.encoder.hiddenSize == original.audio?.encoder.hiddenSize)
    }

    @Test
    func selectingEncodersSurvivesSerialization() throws {
        let config = try Self.decode(Self.checkpointConfig).selectingEncoders(
            vision: false, audio: false)
        let roundTrip = try JSONDecoder().decode(
            EmbeddingGemma2Configuration.self, from: JSONEncoder().encode(config))
        #expect(roundTrip.vision == nil)
        #expect(roundTrip.audio == nil)
        #expect(roundTrip.attention == config.attention)
    }

    @Test
    func rejectsInvalidAttentionLayoutsBeforeAllocatingWeights() throws {
        for (old, new) in [
            (#""num_attention_heads":2"#, #""num_attention_heads":0"#),
            (#""head_dim":4"#, #""head_dim":3"#),
            (#""sliding_window":2"#, #""sliding_window":0"#),
            (#""sliding_attention","full_attention""#, #""unknown","full_attention""#),
        ] {
            #expect(throws: ModelFactoryError.self) {
                try Self.decode(Self.tinyConfig.replacingOccurrences(of: old, with: new))
            }
        }
    }

    @Test
    func rejectsMalformedAudioEncoderBeforeConstruction() {
        let invalid = Self.tinyAudioConfig(futureContext: 0).replacingOccurrences(
            of: "[8,4]", with: "[]")
        #expect(throws: ModelFactoryError.self) {
            try JSONDecoder().decode(Gemma4AudioConfiguration.self, from: Data(invalid.utf8))
        }
    }

    @Test
    func sanitizationPromotesFloat16InEveryEncoder() throws {
        let model = EmbeddingGemma2(try Self.decode(Self.tinyMediaConfig))
        let half = MLXArray.ones([1], dtype: .float16)
        let clean = try model.sanitize(weights: [
            "language_model.norm.weight": half, "vision_tower.test.weight": half,
            "audio_tower.test.weight": half,
        ])
        #expect(clean.values.allSatisfy { $0.dtype == .float32 })
    }

    private struct TestTokenizer: MLXLMCommon.Tokenizer {
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            let tokens = text.unicodeScalars.map { 12 + Int($0.value) % 20 }
            return addSpecialTokens ? [2] + tokens + [1] : tokens
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? {
            switch token {
            case "<bos>": 2
            case "<eos>": 1
            default: nil
            }
        }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { "<bos>" }
        var eosToken: String? { "<eos>" }
        var unknownToken: String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    private struct TestTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer { TestTokenizer() }
    }

    private static func checkpointDirectory(
        _ json: String = tinyConfig, modelType: String = "embedding_gemma2"
    ) throws -> URL {
        var config = try JSONSerialization.jsonObject(with: Data(json.utf8)) as! [String: Any]
        if modelType == "embedding_gemma2_text" { config = config["text_config"] as! [String: Any] }
        config["model_type"] = modelType
        let directory = try processorDirectory("{}")
        try JSONSerialization.data(withJSONObject: config).write(
            to: directory.appendingPathComponent("config.json"))
        let model = EmbeddingGemma2(try decode(json))
        var weights = try deterministicWeights(for: model)
        if modelType == "embedding_gemma2_text" {
            weights = Dictionary(
                uniqueKeysWithValues: weights.map {
                    ($0.key.replacingOccurrences(of: "language_model.", with: ""), $0.value)
                })
        }
        try MLX.save(
            arrays: weights,
            url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    @Test(arguments: ["embedding_gemma2", "embedding_gemma2_text"])
    func embedderFactoryLoadsCheckpointAndUsesItsPooledOutput(modelType: String) async throws {
        let directory = try Self.checkpointDirectory(modelType: modelType)
        defer { try? FileManager.default.removeItem(at: directory) }
        let poolingDirectory = directory.appendingPathComponent("1_Pooling")
        try FileManager.default.createDirectory(
            at: poolingDirectory, withIntermediateDirectories: true)
        try Data(#"{"word_embedding_dimension":12,"pooling_mode_mean_tokens":true}"#.utf8)
            .write(to: poolingDirectory.appendingPathComponent("config.json"))
        let recorder = ModelLoadProgressTests.Recorder()
        let context = try await EmbedderModelFactory.shared.load(
            from: directory, using: TestTokenizerLoader(),
            progress: .weights { recorder.record($0) })
        #expect(recorder.fractions.contains { $0 < 1 })
        #expect(recorder.fractions.last == 1)
        #expect(recorder.fractions == recorder.fractions.sorted())
        #expect((context.model as? MLXLMCommon.EmbeddingGemma2) != nil)
        #expect(context.model.maxPositionEmbeddings == 8192)
        #expect(context.pooling.strategy == .none)
        let ids = MLXArray(Array(1 ..< 10).map(Int32.init), [1, 9])
        let result = context.pooling(
            context.model(
                ids, positionIds: nil, tokenTypeIds: nil, attentionMask: nil), normalize: true)
        try MLX.checkedEval(result)
        let expected: [Float] = [
            -0.062816948, 0.280682176, 0.407530546, 0.737360120, 0.214800760, 0.127999231,
            0.049736522, 0.164332777, 0.185940713, 0.187425271, 0.166393027, 0.134533703,
        ]
        #expect(result.shape == [1, 12])
        expectClose(result, expected, atol: 1e-5, reducedAtol: 1e-2)
    }

    @Test
    func publicActorLoadsWeightsPromptsAndRejectsInvalidRequests() async throws {
        let directory = try Self.checkpointDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let actor = try await EmbeddingGemma2Embedding(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader())
        let actual = try await actor.embed(.init(text: "Swift"), task: .codeRetrieval)
        let context = try await EmbedderModelFactory.shared.load(
            from: directory, using: TestTokenizerLoader())
        let ids = TestTokenizer().encode(
            text: "task: code retrieval | query: Swift", addSpecialTokens: true)
        let expected = context.model(
            MLXArray(ids.map(Int32.init), [1, ids.count]),
            positionIds: nil, tokenTypeIds: nil, attentionMask: nil
        ).pooledOutput!
        try MLX.checkedEval(expected)
        #expect(Self.cosine(actual, expected.asArray(Float.self)) > 0.999999)
        await #expect(throws: EmbeddingGemma2Embedding.Error.invalidDimension) {
            try await actor.embed(.init(text: "Swift"), task: .searchQuery, dimensions: 7)
        }
        await #expect(throws: EmbeddingGemma2Embedding.Error.emptyInput) {
            try await actor.embed(.init(text: "  "), task: .searchQuery)
        }
        await #expect(throws: EmbeddingGemma2Embedding.Error.unsupportedMedia) {
            try await actor.embed(.init([.image(.url(directory))]), task: .document)
        }
        let cancelled = Swift.Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await actor.embed(.init(text: "Swift"), task: .searchQuery)
        }
        await #expect(throws: CancellationError.self) { try await cancelled.value }
    }

    @Test
    func publicActorDefersProcessorValidationUntilFirstMediaUse() async throws {
        let directory = try Self.checkpointDirectory(Self.tinyVisionConfig)
        try Data(#"{"patch_size":0}"#.utf8).write(
            to: directory.appendingPathComponent("processor_config.json"))
        defer { try? FileManager.default.removeItem(at: directory) }
        let lazy = try await EmbeddingGemma2Embedding(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader())
        #expect(await lazy.supportedModalities == [.text, .image])
        #expect(try await lazy.embed(.init(text: "Swift"), task: .none).count == 12)
        await #expect(throws: DecodingError.self) {
            try await lazy.embed(.init(images: [.url(directory)]), task: .none)
        }
        let textOnly = try await EmbeddingGemma2Embedding(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader(), loadVision: false)
        #expect(await textOnly.supportedModalities == [.text])
        #expect(try await textOnly.embed(.init(text: "Swift"), task: .none).count == 12)
    }

    @Test
    func publicActorMemoryCountsAMediaEncoderOnceItLoads() async throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        try Data(
            #"{"processor_class":"Gemma4Processor","do_normalize":false,"patch_size":4,"pooling_kernel_size":2,"max_soft_tokens":9}"#
                .utf8
        ).write(to: checkpoint.directory.appendingPathComponent("processor_config.json"))
        let actor = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory, tokenizerLoader: TestTokenizerLoader())
        let image = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 32, height: 32))

        let before = try await actor.memory()
        _ = try await actor.embed(.init(images: [.ciImage(image)]), task: .none)
        let after = try await actor.memory()

        #expect(before.model > 0)
        #expect(before.components.isEmpty)
        #expect(after.model == before.model)
        #expect(after.components.map(\.kind) == [.vision])
        #expect(after.components.allSatisfy { $0.bytes > 0 })
    }

    @Test
    func checkpointConfigurationResolvesAttentionAndEncoders() throws {
        let config = try Self.decode(Self.checkpointConfig)
        let sliding = EmbeddingGemma2Configuration.Attention(
            headDim: 256, kvHeads: 2, ropeBase: 10_000, isGlobal: false)
        let global = EmbeddingGemma2Configuration.Attention(
            headDim: 512, kvHeads: 1, ropeBase: 1_000_000, isGlobal: true)
        #expect(
            config.attention == (0 ..< 24).map { [5, 11, 17, 23].contains($0) ? global : sliding })
        #expect(config.slidingWindow == 512)
        #expect(config.embeddingDim == 768)
        let vision = try #require(config.vision)
        #expect(vision.imageTokenID == 258_880)
        #expect(vision.beginImageTokenID == 255_999)
        #expect(vision.endImageTokenID == 258_882)
        #expect(vision.videoTokenID == 258_884)
        #expect(vision.encoder.hiddenSize == 768)
        let audio = try #require(config.audio)
        #expect(audio.audioTokenID == 258_881)
        #expect(audio.beginAudioTokenID == 256_000)
        #expect(audio.endAudioTokenID == 258_883)
        #expect(audio.encoder.outputProjectionDimensions == 1536)
    }

    @Test
    func perLayerKeysMustBeLayerIndices() {
        let invalid = Self.tinyConfig.replacingOccurrences(of: #""03":"#, with: #""last":"#)
        #expect(throws: ModelFactoryError.self) { try Self.decode(invalid) }
    }

    @Test
    func rejectsClippedOrStandardizedVisionEncoders() throws {
        for flag in ["use_clipped_linears", "standardize"] {
            let json = Self.tinyVisionConfig.replacingOccurrences(
                of: #""\#(flag)":false"#, with: #""\#(flag)":true"#)
            #expect(throws: ModelFactoryError.self) { try Self.decode(json) }
        }
    }

    /// Names and shapes of every tensor in the `mlx-community/embeddinggemma-2-bf16`
    /// safetensors header, through the module tree the loader updates.
    @Test
    func modulesMatchTheCheckpointTensors() throws {
        let model = EmbeddingGemma2(try Self.decode(Self.checkpointConfig))
        var expected: [String: [Int]] = [
            "language_model.embed_tokens.weight": [262144, 512],
            "language_model.embedding_projection.weight": [768, 512],
            "language_model.norm.weight": [512],
            "language_model.ple.per_layer_model_projection.weight": [12288, 512],
            "language_model.ple.per_layer_projection_norm.weight": [512],
            "embed_vision.embedding_projection.weight": [512, 768],
            "vision_tower.patch_embedder.input_proj.weight": [768, 768],
            "vision_tower.patch_embedder.position_embedding_table": [2, 10240, 768],
            "embed_audio.embedding_projection.weight": [512, 1536],
            "audio_tower.output_proj.weight": [1536, 1024],
            "audio_tower.output_proj.bias": [1536],
            "audio_tower.subsample_conv_projection.layer0.conv.weight": [128, 3, 3, 1],
            "audio_tower.subsample_conv_projection.layer0.norm.weight": [128],
            "audio_tower.subsample_conv_projection.layer1.conv.weight": [32, 3, 3, 128],
            "audio_tower.subsample_conv_projection.layer1.norm.weight": [32],
            "audio_tower.subsample_conv_projection.input_proj_linear.weight": [1024, 1024],
        ]
        for layer in 0 ..< 24 {
            let width = [5, 11, 17, 23].contains(layer) ? 512 : 256
            let tensors: [String: [Int]] = [
                "input_layernorm.weight": [512], "layer_scalar": [1],
                "mlp.down_proj.weight": [512, 2048], "mlp.gate_proj.weight": [2048, 512],
                "mlp.up_proj.weight": [2048, 512],
                "ple_block.per_layer_input_gate.weight": [512, 512],
                "ple_block.per_layer_projection.weight": [512, 512],
                "ple_block.post_per_layer_input_norm.weight": [512],
                "post_attention_layernorm.weight": [512],
                "post_feedforward_layernorm.weight": [512],
                "pre_feedforward_layernorm.weight": [512],
                "self_attn.q_norm.weight": [width], "self_attn.k_norm.weight": [width],
                "self_attn.q_proj.weight": [4 * width, 512],
                "self_attn.o_proj.weight": [512, 4 * width],
                "self_attn.k_proj.weight": [512, 512], "self_attn.v_proj.weight": [512, 512],
            ]
            for (name, shape) in tensors {
                expected["language_model.layers.\(layer).\(name)"] = shape
            }
        }
        for layer in 0 ..< 16 {
            let tensors: [String: [Int]] = [
                "input_layernorm.weight": [768], "post_attention_layernorm.weight": [768],
                "pre_feedforward_layernorm.weight": [768],
                "post_feedforward_layernorm.weight": [768],
                "mlp.gate_proj.linear.weight": [3072, 768],
                "mlp.up_proj.linear.weight": [3072, 768],
                "mlp.down_proj.linear.weight": [768, 3072],
                "self_attn.q_proj.linear.weight": [768, 768],
                "self_attn.k_proj.linear.weight": [768, 768],
                "self_attn.v_proj.linear.weight": [768, 768],
                "self_attn.o_proj.linear.weight": [768, 768],
                "self_attn.q_norm.weight": [64], "self_attn.k_norm.weight": [64],
            ]
            for (name, shape) in tensors {
                expected["vision_tower.encoder.layers.\(layer).\(name)"] = shape
            }
        }
        for layer in 0 ..< 12 {
            var tensors: [String: [Int]] = [
                "feed_forward1.pre_layer_norm.weight": [1024],
                "feed_forward1.post_layer_norm.weight": [1024],
                "feed_forward2.pre_layer_norm.weight": [1024],
                "feed_forward2.post_layer_norm.weight": [1024],
                "lconv1d.depthwise_conv1d.weight": [1024, 5, 1],
                "lconv1d.pre_layer_norm.weight": [1024], "lconv1d.conv_norm.weight": [1024],
                "self_attn.relative_k_proj.weight": [1024, 1024],
                "self_attn.per_dim_scale": [128],
                "norm_pre_attn.weight": [1024], "norm_post_attn.weight": [1024],
                "norm_out.weight": [1024],
            ]
            let clipped: [(String, [Int])] = [
                ("feed_forward1.ffw_layer_1", [4096, 1024]),
                ("feed_forward1.ffw_layer_2", [1024, 4096]),
                ("feed_forward2.ffw_layer_1", [4096, 1024]),
                ("feed_forward2.ffw_layer_2", [1024, 4096]),
                ("lconv1d.linear_start", [2048, 1024]), ("lconv1d.linear_end", [1024, 1024]),
                ("self_attn.q_proj", [1024, 1024]), ("self_attn.k_proj", [1024, 1024]),
                ("self_attn.v_proj", [1024, 1024]), ("self_attn.post", [1024, 1024]),
            ]
            for (name, shape) in clipped {
                tensors["\(name).linear.weight"] = shape
                for bound in ["input_min", "input_max", "output_min", "output_max"] {
                    tensors["\(name).\(bound)"] = []
                }
            }
            for (name, shape) in tensors {
                expected["audio_tower.layers.\(layer).\(name)"] = shape
            }
        }
        let actual = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { (name, value) in
                (name, value.shape)
            })
        #expect(actual.count == 413 + 211 + 752)
        #expect(actual == expected)
    }

    @Test(arguments: [true, false])
    func sanitizeKeepsTheConfiguredEncoders(_ hasMedia: Bool) throws {
        let tensor = MLXArray.zeros([1])
        let model = EmbeddingGemma2(
            try Self.decode(hasMedia ? Self.tinyMediaConfig : Self.tinyConfig))
        let clean = try model.sanitize(
            weights: [
                "language_model.norm.weight": tensor,
                "vision_tower.patch_embedder.input_proj.weight": tensor,
                "embed_vision.embedding_projection.weight": tensor,
                "audio_tower.output_proj.weight": tensor,
                "embed_audio.embedding_projection.weight": tensor,
            ])
        let media: Set<String> = [
            "vision_tower.patch_embedder.input_proj.weight",
            "embed_vision.embedding_projection.weight",
            "audio_tower.output_proj.weight",
            "embed_audio.embedding_projection.weight",
        ]
        #expect(
            Set(clean.keys)
                == (hasMedia
                    ? media.union(["language_model.norm.weight"]) : ["language_model.norm.weight"])
        )
    }

    /// PyTorch checkpoints store convolution kernels channels-first.
    @Test
    func sanitizeMovesConvolutionChannelsLast() throws {
        let model = EmbeddingGemma2(try Self.decode(Self.tinyMediaConfig))
        let kernels = [
            "audio_tower.subsample_conv_projection.layer1.conv.weight": [4, 8, 3, 3],
            "audio_tower.layers.0.lconv1d.depthwise_conv1d.weight": [32, 1, 3],
        ]
        let clean = try model.sanitize(
            weights: kernels.mapValues { MLXArray(Array(0 ..< Int32($0.reduce(1, *))), $0) })
        let layer1 = try #require(clean["audio_tower.subsample_conv_projection.layer1.conv.weight"])
        #expect(layer1.shape == [4, 3, 3, 8])
        #expect(layer1[1, 2, 0, 5].item(Int32.self) == ((1 * 8 + 5) * 3 + 2) * 3)
        let depthwise = try #require(clean["audio_tower.layers.0.lconv1d.depthwise_conv1d.weight"])
        #expect(depthwise.shape == [32, 3, 1])
        #expect(depthwise[7, 2, 0].item(Int32.self) == 7 * 3 + 2)
    }

    /// Media keeps its place among the text: `<boi> <image|video>×n <eoi>` per image and
    /// video frame, `<boa> <audio>×n <eoa>` per audio.
    @Test
    func sequenceInterleavesMediaAndTruncatesText() throws {
        let config = try Self.decode(Self.tinyMediaConfig)
        func tokens(_ segments: [EmbeddingGemma2Sequence.Segment], limit: Int = 64) throws -> [Int]
        {
            try EmbeddingGemma2Sequence.tokens(
                segments, configuration: config, beginOfSequence: 2, endOfSequence: 1,
                limit: limit)
        }
        #expect(
            try tokens([
                .text([20, 21]), .image(tokens: 2), .text([22]),
                .video(frames: 2, tokensPerFrame: 1), .audio(tokens: 3),
            ]) == [2, 20, 21, 5, 7, 7, 6, 22, 5, 8, 6, 5, 8, 6, 10, 9, 9, 9, 11, 1])
        #expect(try tokens([.audio(tokens: 0)]) == [2, 10, 11, 1])
        #expect(
            try tokens([.text([20, 21, 22]), .image(tokens: 1), .text([23, 24])], limit: 9)
                == [2, 20, 21, 22, 5, 7, 6, 23, 1])
        #expect(throws: EmbeddingGemma2Embedding.Error.contextExceeded) {
            try tokens([.text([20]), .image(tokens: 5)], limit: 8)
        }
        #expect(try tokens([.text([20, 7])]) == [2, 20, 7, 1])
        #expect(throws: EmbeddingGemma2Embedding.Error.placeholderInText) {
            try tokens([.text([20, 7]), .image(tokens: 1)])
        }
        let visionOnly = try Self.decode(Self.tinyVisionConfig)
        #expect(throws: EmbeddingGemma2Embedding.Error.unsupportedMedia) {
            try EmbeddingGemma2Sequence.tokens(
                [.audio(tokens: 1)], configuration: visionOnly, beginOfSequence: 2,
                endOfSequence: 1, limit: 64)
        }
    }

    /// Blocked windows give the masked dense result for grouped heads, a padded row and a
    /// ragged last block.
    @Test
    func windowedAttentionMatchesTheMaskedDenseAttention() throws {
        let (length, radius) = (20, 3)
        func signal(_ shape: [Int], _ phase: Double) -> MLXArray {
            MLXArray(
                (0 ..< shape.reduce(1, *)).map { Float(sin(Double($0) * 0.37 + phase)) }, shape)
        }
        let queries = signal([2, 4, length, 8], 0)
        let keys = signal([2, 2, length, 8], 1)
        let values = signal([2, 2, length, 8], 2)
        let valid = MLXArray(
            (0 ..< 2 * length).map { Int32($0 < length + 13 ? 1 : 0) }, [2, length])
        let dense = EmbeddingGemma2Span.full(
            EmbeddingGemma2Masks.combine(
                pattern: EmbeddingGemma2Masks.slidingWindowPattern(seqLen: length, radius: radius),
                batch: 2, seqLen: length, paddingMask: valid)
        ).attention(queries: queries, keys: keys, values: values)
        let windowed = EmbeddingGemma2Span.window(radius: radius, validKeys: valid)
            .attention(queries: queries, keys: keys, values: values)
        try MLX.checkedEval(dense, windowed)
        #expect(windowed.shape == [2, 4, length, 8])
        #expect(allClose(windowed, dense, atol: 1e-5).item(Bool.self))
    }

    /// Expected weights are `torch.nn.functional.interpolate(mode: "bicubic", antialias: true)`
    /// applied to unit impulses.
    @Test
    func resizeWeightsMatchAntialiasedBicubic() {
        let downscale: [Float] = [
            0.351812, 0.421268, 0.242666, 0.029551, -0.031708, -0.013589, 0, 0, 0, 0, -0.029034,
            0.027059, 0.2222, 0.38574, 0.322141, 0.114359, -0.015998, -0.024689, -0.001778, 0, 0,
            -0.001778, -0.024689, -0.015998, 0.114359, 0.322141, 0.38574, 0.2222, 0.027059,
            -0.029034, 0, 0, 0, 0, -0.013589, -0.031708, 0.029551, 0.242666, 0.421268, 0.351812,
        ]
        let upscale: [Float] = [
            1.079327, -0.079327, 0, 0, 0.697947, 0.340234, -0.038181, 0, 0.045264, 0.985457,
            -0.030722, 0, -0.0625, 0.5625, 0.5625, -0.0625, 0, -0.030722, 0.985457, 0.045265, 0,
            -0.038181, 0.340234, 0.697947, 0, 0, -0.079327, 1.079327,
        ]
        for (input, output, expected) in [(10, 4, downscale), (4, 7, upscale)] {
            let weights = EmbeddingGemma2ImageProcessor.bicubicWeights(input: input, output: output)
            #expect(weights.shape == [output, input])
            #expect(
                zip(weights.asArray(Float.self), expected).allSatisfy { abs($0 - $1) < 0.000002 })
        }
    }

    @Test(
        arguments: [
            (37, 53, 11, 17), (37, 53, 37, 17), (37, 53, 11, 53),
            (7, 11, 19, 23), (1, 53, 1, 17), (37, 1, 11, 1),
        ], [false, true])
    func compactResizeMatchesDenseFloatReference(size: (Int, Int, Int, Int), cpu: Bool) throws {
        let (sourceHeight, sourceWidth, height, width) = size
        let byteCount = 3 * sourceHeight * sourceWidth
        let bytes: [UInt8] = (0 ..< byteCount).map { (index: Int) -> UInt8 in
            let value = index * 37 + index / 13
            return UInt8(value % 256)
        }
        let pixels = MLXArray(bytes, [1, 3, sourceHeight, sourceWidth]).asType(.float32) / 255
        let compact = pixels.asType(.float16)
        let rows = EmbeddingGemma2ImageProcessor.bicubicWeights(input: sourceHeight, output: height)
        let columns = EmbeddingGemma2ImageProcessor.bicubicWeights(
            input: sourceWidth, output: width)
        let dense = matmul(matmul(rows, pixels), columns.transposed())
        let expected = round(clip(dense * 255, min: 0, max: 255)) / 255
        for input in [compact, pixels, compact, pixels] {
            let actual = Device.withDefaultDevice(cpu ? .cpu : .gpu) {
                EmbeddingGemma2ImageProcessor.resized(input, height: height, width: width)
            }
            try MLX.checkedEval(actual, expected)
            #expect(actual.shape == [1, 3, height, width])
            #expect(abs(actual - expected).max().item(Float.self) <= 1.0 / 255 + 1e-7)
        }
    }

    @Test(arguments: ["public.png", "public.jpeg"])
    func compactImageRenderPreservesFloatPipelinePixels(type: String) throws {
        let width = 53
        let height = 37
        let byteCount = width * height * 4
        let pixelBytes: [UInt8] = (0 ..< byteCount).map { (index: Int) -> UInt8 in
            let value = index * 37 + index / 13
            return UInt8(value % 256)
        }
        let bytes = Data(pixelBytes)
        let bitmap = CIImage(
            bitmapData: bytes, bytesPerRow: width * 4,
            size: CGSize(width: width, height: height), format: .RGBA8,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        let cgImage = try #require(CIContext().createCGImage(bitmap, from: bitmap.extent))
        let encoded = NSMutableData()
        let destination = try #require(
            CGImageDestinationCreateWithData(encoded, type as CFString, 1, nil))
        CGImageDestinationAddImage(destination, cgImage, nil)
        #expect(CGImageDestinationFinalize(destination))
        let image = try EmbeddingGemma2ImageProcessor.prepared(
            #require(CIImage(data: encoded as Data)))
        let original = MediaProcessing.asMLXArray(image)
        for (targetHeight, targetWidth) in [(height, width), (11, 17)] {
            let rows = EmbeddingGemma2ImageProcessor.bicubicWeights(
                input: height, output: targetHeight)
            let columns = EmbeddingGemma2ImageProcessor.bicubicWeights(
                input: width, output: targetWidth)
            let dense = matmul(matmul(rows, original), columns.transposed())
            let expected =
                targetHeight == height && targetWidth == width
                ? original : round(clip(dense * 255, min: 0, max: 255)) / 255
            let actual = EmbeddingGemma2ImageProcessor.pixels(
                image, height: targetHeight, width: targetWidth)
            try MLX.checkedEval(actual, expected)
            #expect(abs(actual - expected).max().item(Float.self) <= 1.0 / 255 + 1e-7)
        }
    }

    /// Expected rows come from the Transformers float32 implementation with the same
    /// deterministic weights, followed by masked mean pooling and L2 normalization.
    @Test
    func matchesTransformersReferenceWithSlidingWindowAndPadding() throws {
        let model = EmbeddingGemma2(try Self.decode(Self.tinyConfig))
        try model.update(
            parameters: ModuleParameters.unflattened(try Self.deterministicWeights(for: model)),
            verify: .all)
        let ids = MLXArray(
            Array(1 ..< 10).map(Int32.init) + Array(3 ..< 9).map(Int32.init) + [0, 0, 0], [2, 9])
        let mask = MLXArray(Array(repeating: Int32(1), count: 15) + [0, 0, 0], [2, 9])
        let expected: [[Float]] = [
            [
                -0.062816948, 0.280682176, 0.407530546, 0.737360120, 0.214800760, 0.127999231,
                0.049736522, 0.164332777, 0.185940713, 0.187425271, 0.166393027, 0.134533703,
            ],
            [
                -0.554485321, -0.071141891, -0.274588585, 0.334987015, -0.038480520, 0.090331979,
                0.037629712, 0.189092800, 0.249697328, 0.304722756, 0.351788193, 0.417249590,
            ],
        ]

        let batched = model.embed(inputIds: ids, attentionMask: mask)
        try MLX.checkedEval(batched)
        #expect(batched.shape == [2, 12])
        expectClose(batched, expected.flatMap { $0 }, atol: 1e-5, reducedAtol: 1e-2)

        let single = model.embed(inputIds: ids[1..., 0 ..< 6], attentionMask: mask[1..., 0 ..< 6])
        try MLX.checkedEval(single)
        expectClose(single, expected[1], atol: 1e-5, reducedAtol: 1e-2)
    }

    /// Expected row comes from the Transformers float32 implementation with the same
    /// deterministic weights: a 32×16 image with 32 real patches inside a 36-patch padded
    /// budget, among text tokens.
    @Test
    func matchesTransformersReferenceWithAnImage() throws {
        let config = try Self.decode(Self.tinyVisionConfig)
        let model = EmbeddingGemma2(config)
        try model.update(
            parameters: ModuleParameters.unflattened(try Self.deterministicWeights(for: model)),
            verify: .all)
        let values: [Float] = (0 ..< (3 * 16 * 32)).map { index in
            let (c, y, x) = (index / 512, index / 32 % 16, index % 32)
            return Float((c * 31 + y * 7 + x * 13) % 256) / 255
        }
        let features = try #require(try model.imageFeatures(MLXArray(values, [1, 3, 16, 32])))
        #expect(features.shape == [1, 8, 16])
        let tokens = try EmbeddingGemma2Sequence.tokens(
            [.text([9, 11]), .image(tokens: 8)], configuration: config, beginOfSequence: 2,
            endOfSequence: 1, limit: 64)
        #expect(tokens == [2, 9, 11, 5, 7, 7, 7, 7, 7, 7, 7, 7, 6, 1])
        let output = model.embed(
            inputIds: MLXArray(tokens.map(Int32.init), [1, tokens.count]),
            attentionMask: nil, softTokens: features)
        try MLX.checkedEval(output)
        let expected: [Float] = [
            0.868728220, 0.079042479, -0.071267642, 0.054610837, -0.041429795, -0.136714175,
            -0.154088214, -0.177199394, -0.185128003, -0.179980844, -0.219441086, -0.201574326,
        ]
        expectClose(output, expected, atol: 1e-5, reducedAtol: 1e-2)
    }

    /// A batch of image sequences embeds as each sequence does alone.
    @Test
    func batchedImagesMatchEachAlone() throws {
        let config = try Self.decode(Self.tinyVisionConfig)
        let model = EmbeddingGemma2(config)
        try model.update(
            parameters: ModuleParameters.unflattened(try Self.deterministicWeights(for: model)),
            verify: .all)
        let features = try (0 ..< 2).map { shift in
            let values: [Float] = (0 ..< (3 * 16 * 32)).map {
                Float(($0 * 13 + shift * 101) % 256) / 255
            }
            return try #require(try model.imageFeatures(MLXArray(values, [1, 3, 16, 32])))
        }
        let tokens = try EmbeddingGemma2Sequence.tokens(
            [.text([9, 11]), .image(tokens: 8)], configuration: config, beginOfSequence: 2,
            endOfSequence: 1, limit: 64)
        let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
        let alone = features.map { model.embed(inputIds: ids, attentionMask: nil, softTokens: $0) }
        let batched = model.embed(
            inputIds: concatenated([ids, ids]), attentionMask: nil,
            softTokens: concatenated(features))
        try MLX.checkedEval(batched)
        #expect(batched.shape == [2, 12])
        expectClose(batched, concatenated(alone), atol: 1e-5, reducedAtol: 1e-2)
    }

    /// A tiny `gemma4_audio` tower: chunks of 4 over 11 soft tokens, so the attention
    /// window crosses both ends of the sequence.
    private static func tinyAudioConfig(futureContext: Int) -> String {
        #"{"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"rms_norm_eps":1e-06,"output_proj_dims":8,"subsampling_conv_channels":[8,4],"conv_kernel_size":3,"attention_chunk_size":4,"attention_context_left":5,"attention_context_right":\#(futureContext),"attention_logit_cap":30.0,"use_clipped_linears":true}"#
    }

    /// Outputs of the Transformers float32 tower for each `attention_context_right`, with
    /// the deterministic weights and clip bounds that cut about 2% of the activations.
    private static let tinyAudioReference: [Int: [Float]] = [
        0: [
            -0.933767, -0.846326, 0.221115, 0.273132, 0.288333, 0.328264, 0.135564,
            0.087918, -0.696081, -0.802359, 0.182187, 0.181690, 0.169614, 0.206382,
            0.169736, 0.114505, -0.681569, -0.815859, 0.179993, 0.181179, 0.173097,
            0.224357, 0.181873, 0.105458, -0.731858, -0.841028, 0.180635, 0.186791,
            0.174811, 0.224677, 0.194891, 0.134735, -0.299818, -0.706131, 0.084466,
            -0.017602, -0.028063, 0.047058, 0.128417, 0.226803, -0.590354, -0.978634,
            0.209407, 0.148739, 0.113140, 0.153664, 0.172085, 0.149428, -0.460860,
            -1.132344, 0.125645, 0.042860, 0.032337, 0.099797, 0.212641, 0.251729,
            -0.893023, -1.488873, 0.398187, 0.313482, 0.201339, 0.174255, 0.109238,
            0.037691, -0.370202, -1.210834, 0.294910, 0.028567, -0.049218, -0.001000,
            0.096048, 0.158592, -1.278117, -1.653687, 0.555845, 0.481059, 0.357230,
            0.281642, 0.086224, -0.079523, -0.926034, -1.201573, 0.589157, 0.326747,
            0.222999, 0.185851, 0.076138, -0.179193,
        ],
        2: [
            -0.935235, -0.848296, 0.218164, 0.276064, 0.281384, 0.314349, 0.132809,
            0.091375, -0.704404, -0.816061, 0.171046, 0.187457, 0.173699, 0.208407,
            0.173070, 0.114981, -0.671281, -0.839357, 0.174135, 0.182636, 0.174083,
            0.224189, 0.182372, 0.103993, -0.728773, -0.856568, 0.172951, 0.194290,
            0.179700, 0.226396, 0.196834, 0.122967, -0.317566, -0.768354, 0.122657,
            0.004535, -0.011907, 0.060337, 0.137775, 0.187942, -0.594634, -1.002948,
            0.234127, 0.150830, 0.110685, 0.148926, 0.170591, 0.130869, -0.244566,
            -1.113590, 0.154602, -0.079547, -0.105573, -0.033637, 0.136045, 0.300083,
            -0.970510, -1.515017, 0.374081, 0.305015, 0.215908, 0.200127, 0.153027,
            0.102904, -0.031959, -0.935692, 0.252074, -0.321020, -0.422316, -0.368416,
            -0.113295, 0.432087, -1.240948, -1.675985, 0.567147, 0.464822, 0.350919,
            0.277336, 0.080232, -0.097979, -1.008366, -1.170696, 0.641507, 0.325328,
            0.221699, 0.178156, 0.080128, -0.175418,
        ],
    ]

    @Test(arguments: [0, 2])
    func audioTowerMatchesTransformersReference(futureContext: Int) throws {
        let config = try JSONDecoder().decode(
            Gemma4AudioConfiguration.self,
            from: Data(Self.tinyAudioConfig(futureContext: futureContext).utf8))
        let model = Gemma4AudioModel(config: config)
        var weights = try Self.deterministicWeights(for: model)
        // The shared fill would give every clip bound one value and clamp each linear
        // to a constant.
        for key in weights.keys where key.hasSuffix("_min") || key.hasSuffix("_max") {
            let bound: Float = key.contains(".input_") ? 0.9 : 1.25
            weights[key] = MLXArray(key.hasSuffix("_min") ? -bound : bound)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let mel = MLXArray((0 ..< 41 * 8).map { Float($0 % 13 - 6) * 0.07 }, [1, 41, 8])
        let output = model(mel)
        try MLX.checkedEval(output)
        #expect(output.shape == [1, 11, 8])
        let expected = try #require(Self.tinyAudioReference[futureContext])
        expectClose(output, expected, atol: 1e-5, reducedAtol: 1e-2)
    }

    /// Writes `processor_config.json` into a new temporary directory.
    private static func processorDirectory(_ json: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(json.utf8).write(to: directory.appendingPathComponent("processor_config.json"))
        return directory
    }

    /// Reference `Gemma4AudioFeatureExtractor` output for a 4 kHz extractor with 80-sample
    /// frames and 8 mel bins, on two tones and deterministic noise.
    private static let tinyLogMelReference: [Float] = [
        1.31248, 1.95176, 3.13166, 2.48220, 0.72991, 1.48046, 2.72239,
        1.71994, -2.30106, 0.16224, 3.36003, 2.33272, -1.03142, 1.40204,
        2.77141, -0.61510, -2.23433, 0.15352, 3.36799, 2.34194, -1.01509,
        1.39812, 2.78635, -0.61601, -2.18675, 0.17375, 3.36440, 2.33750,
        -1.01892, 1.38831, 2.76945, -0.60327, -2.34667, 0.12412, 3.35855,
        2.33840, -1.00370, 1.39116, 2.75880, -0.62509, -2.26412, 0.08245,
        3.35469, 2.33608, -0.97315, 1.40137, 2.77483, -0.61724, -2.21721,
        0.20032, 3.36333, 2.34128, -1.01380, 1.40629, 2.78734, -0.61443,
        -2.29538, 0.11555, 3.36679, 2.34524, -0.96905, 1.39865, 2.77799,
        -0.62369, -2.33946, 0.17500, 3.36348, 2.33919, -0.95968, 1.37600,
        2.75736, -0.62709, -2.28899, 0.11003, 3.35705, 2.34493, -0.97272,
        1.38441, 2.76407, -0.59484, -2.30095, 0.12808, 3.35628, 2.33730,
        -0.94436, 1.39968, 2.78671, -0.59988,
    ]

    @Test
    func logMelFeaturesMatchTransformersReference() throws {
        let directory = try Self.processorDirectory(
            #"{"feature_extractor":{"feature_size":8,"sampling_rate":4000,"frame_length":80,"hop_length":40,"fft_length":128,"min_frequency":0.0,"max_frequency":2000.0,"mel_floor":0.001,"preemphasis":0.0,"input_scale_factor":1.0,"per_bin_mean":null,"per_bin_stddev":null}}"#
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        let processor = try EmbeddingGemma2AudioProcessor(directory: directory)
        let samples = (0 ..< 450).map { index in
            let time = Double(index) / 4000
            let noise = Double(index * 7919 % 113) / 113 - 0.5
            return Float(
                0.6 * sin(2 * Double.pi * 440 * time) + 0.3 * sin(2 * Double.pi * 1250 * time)
                    + 0.05 * noise)
        }
        let features = processor.features(samples: MLXArray(samples))
        try MLX.checkedEval(features)
        #expect(features.shape == [11, 8])
        expectClose(features, Self.tinyLogMelReference, atol: 1e-4, reducedAtol: 1e-2)
    }

    /// Frame counts of the reference mask, which keeps the first 480,000 samples and
    /// only frames of real samples.
    @Test
    func logMelFramesCoverOnlyRealSamples() throws {
        let directory = try Self.processorDirectory(
            #"{"feature_extractor":{"feature_size":128,"sampling_rate":16000,"frame_length":320,"hop_length":160,"fft_length":512,"min_frequency":0.0,"max_frequency":8000.0,"mel_floor":0.001,"preemphasis":0.0,"input_scale_factor":1.0,"per_bin_mean":null,"per_bin_stddev":null}}"#
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        let processor = try EmbeddingGemma2AudioProcessor(directory: directory)
        for (samples, frames) in [(80, 0), (161, 1), (16_000, 99), (40_000, 249), (656_000, 2_999)]
        {
            let features = processor.features(samples: MLXArray.zeros([samples]))
            #expect(features.shape == [frames, 128])
        }
    }

    /// Expected indices come from the reference `sample_frames`: one frame per second, at
    /// most 32; decoded frames without a frame rate keep every frame before the cap.
    @Test
    func videoSamplingFollowsTheReference() {
        let cases: [(frames: Int, rate: Double?, expected: [Int])] = [
            (300, 30, [0, 30, 60, 90, 120, 150, 180, 210, 240, 270]),
            (
                3000, 25,
                [
                    0, 75, 175, 275, 375, 475, 575, 650, 750, 850, 950, 1050, 1150, 1225, 1325,
                    1425, 1525, 1625, 1725, 1800, 1900, 2000, 2100, 2200, 2300, 2375, 2475, 2575,
                    2675, 2775, 2875, 2975,
                ]
            ),
            (50, 29.97, [0]),
            (241, 23.976, [0, 23, 47, 71, 95, 119, 143, 167, 191, 215]),
            (
                40, nil,
                [
                    0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26,
                    27, 28, 30, 31, 32, 33, 35, 36, 37, 39,
                ]
            ),
            (5, nil, [0, 1, 2, 3, 4]),
        ]
        for (frames, rate, expected) in cases {
            #expect(
                EmbeddingGemma2VideoProcessor.sampledIndices(
                    frameCount: frames, frameRate: rate, framesPerSecond: 1, maximumFrames: 32)
                    == expected)
        }
    }

    @Test
    func taskPromptsFollowTheModelCard() {
        #expect(
            EmbeddingGemma2Embedding.prompt(text: "hello", title: nil, task: .searchQuery)
                == "task: search result | query: hello")
        #expect(
            EmbeddingGemma2Embedding.prompt(text: "hello", title: nil, task: .document)
                == "title: none | text: hello")
        #expect(
            EmbeddingGemma2Embedding.prompt(
                text: "hello", title: " Quarterly\n Report ", task: .document)
                == "title: Quarterly Report | text: hello")
        #expect(
            EmbeddingGemma2Embedding.prompt(text: "hello", title: nil, task: .clustering)
                == "task: clustering | query: hello")
        #expect(
            EmbeddingGemma2Embedding.prompt(text: "hello", title: nil, task: .classification)
                == "task: classification | query: hello")
        #expect(
            EmbeddingGemma2Embedding.prompt(
                text: "title: Swift | text: hello", title: nil, task: .document)
                == "title: Swift | text: hello")
    }

    @Test(arguments: UInt32(1) ... UInt32(8))
    func imagesTurnUprightByTheirExifOrientationOnce(orientation: UInt32) throws {
        let background = CIImage(color: .red).cropped(
            to: CGRect(x: 0, y: 0, width: 40, height: 20))
        let image = CIImage(color: .blue).cropped(
            to: CGRect(x: 0, y: 0, width: 10, height: 10)
        ).composited(over: background)
        let cgImage = try #require(CIContext().createCGImage(image, from: image.extent))
        let data = NSMutableData()
        let destination = try #require(
            CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(
            destination, cgImage, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        let tagged = try #require(CIImage(data: data as Data))
        let decodedUpright = try #require(
            CIImage(data: data as Data, options: [.applyOrientationProperty: true]))
        let upright =
            orientation >= 5
            ? CGSize(width: 20, height: 40) : CGSize(width: 40, height: 20)
        let prepared = try EmbeddingGemma2ImageProcessor.prepared(tagged)
        let decoded = try EmbeddingGemma2ImageProcessor.prepared(decodedUpright)
        #expect(prepared.extent.size == upright)
        #expect(decoded.extent.size == upright)
        let actual = EmbeddingGemma2ImageProcessor.pixels(
            prepared, height: Int(upright.height), width: Int(upright.width))
        let expected = EmbeddingGemma2ImageProcessor.pixels(
            decoded, height: Int(upright.height), width: Int(upright.width))
        // The two paths orient the same JPEG at different stages, so decoders may round them a
        // few 8-bit steps apart. A wrong orientation moves the blue square over red: about 1.
        let difference = abs(actual - expected).max().item(Float.self)
        #expect(difference <= 0.05, "max difference \(difference)")
        #expect(try EmbeddingGemma2ImageProcessor.prepared(image).extent.size == image.extent.size)
    }

    @Test
    func textBatchesKeepEveryInputOnceWithinTheTokenLimit() {
        let lengths = [5, 300, 7, 9, 300, 1, 4_000, 8_192, 64]
        let batches = EmbeddingGemma2Sequence.batches(lengths: lengths, limit: 1_024)
        #expect(batches.flatMap { $0 }.sorted() == Array(lengths.indices))
        #expect(batches.flatMap { $0 }.map { lengths[$0] } == lengths.sorted())
        for batch in batches where batch.count > 1 {
            #expect(batch.count * (batch.map { lengths[$0] }.max() ?? 0) <= 1_024)
        }
        #expect(
            batches.map { $0.map { lengths[$0] } }
                == [[1, 5, 7, 9, 64], [300, 300], [4_000], [8_192]])
        #expect(EmbeddingGemma2Sequence.batches(lengths: [], limit: 1_024).isEmpty)
    }

    /// Lengths straddle the sliding window, so padding meets both the windowed and the
    /// global attention masks.
    @Test
    func batchedTextMatchesEachInputAlone() async throws {
        let directory = try Self.checkpointDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let actor = try await EmbeddingGemma2Embedding(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader())
        let items: [(text: String, title: String?)] = [
            (String(repeating: "aurora ", count: 9), nil), ("Swift", nil), ("Swift", "Notes.md"),
            ("northern lights", nil), ("task: none | query: verbatim", nil),
        ]
        let batched = try await actor.embed(
            items.map { .init(text: $0.text, title: $0.title) }, task: .document)
        #expect(batched.count == items.count)
        for (item, vector) in zip(items, batched) {
            let alone = try await actor.embed(
                .init(text: item.text, title: item.title), task: .document)
            #expect(Self.cosine(vector, alone) > 0.99999)
        }
        #expect(try await actor.embed([], task: .document).isEmpty)
    }

    @Test(arguments: ["embedding_gemma2", "embedding_gemma2_text"])
    func factoryLoadsEitherLayoutAsTheSharedContract(modelType: String) async throws {
        let directory = try Self.checkpointDirectory(modelType: modelType)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(await MultimodalEmbeddingTypeRegistry.shared.contains(modelType))
        let embedding = try await MultimodalEmbeddingFactory.shared.loadContainer(
            from: directory, using: TestTokenizerLoader())
        #expect(embedding is EmbeddingGemma2Embedding)
        #expect(await embedding.supportedModalities == [.text])
        let shared = try await embedding.embed([.init(text: "Swift")], task: .codeRetrieval)
        let direct = try await EmbeddingGemma2Embedding(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader()
        ).embed(.init(text: "Swift"), task: .codeRetrieval)
        #expect(Self.cosine(shared[0], direct) > 0.999999)
        let local = try await MultimodalEmbeddingFactory.load(
            modelDirectory: directory, tokenizerLoader: TestTokenizerLoader())
        #expect(try await local.embed([.init(text: "Swift")], task: .codeRetrieval) == shared)
    }

    @Test
    func factoryRejectsOtherModelTypesBeforeLoadingWeights() async throws {
        let directory = try Self.processorDirectory("{}")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"bert"}"#.utf8).write(
            to: directory.appendingPathComponent("config.json"))
        await #expect(throws: ModelFactoryError.self) {
            try await MultimodalEmbeddingFactory.load(
                modelDirectory: directory, tokenizerLoader: TestTokenizerLoader())
        }
    }

    private struct RegisteredEmbedding: MultimodalEmbedding {
        let supportedModalities: Set<EmbeddingModality> = [.text]
        let vector: [Float]

        func embed(_ inputs: sending [EmbeddingInput], task: EmbeddingTask) async throws
            -> [[Float]]
        {
            inputs.map { _ in vector }
        }
    }

    @Test
    func factoryAcceptsApplicationDefinedRegistries() async throws {
        let directory = try Self.processorDirectory("{}")
        defer { try? FileManager.default.removeItem(at: directory) }
        let data = Data(#"{"model_type":"application_embedding","vector":[0,1]}"#.utf8)
        try data.write(to: directory.appendingPathComponent("config.json"))
        let types = ModelTypeRegistry<MultimodalEmbeddingLoader>()
        await types.registerModelType("application_embedding") { data in
            struct Configuration: Decodable { let vector: [Float] }
            let config = try JSONDecoder().decode(Configuration.self, from: data)
            return { _, _ in RegisteredEmbedding(vector: config.vector) }
        }
        let model = ModelConfiguration(id: "application/embedding")
        let factory = MultimodalEmbeddingFactory(
            typeRegistry: types, modelRegistry: AbstractModelRegistry(modelConfigurations: [model]))
        #expect(factory.contains(id: model.name))
        #expect(factory.configuration(id: model.name).name == model.name)
        let embedding = try await factory.load(from: directory, using: TestTokenizerLoader())
        #expect(try await embedding.embed([.init(text: "Swift")], task: .document) == [[0, 1]])
        #expect(await embedding.supportedModalities == [.text])
        #expect(await embedding.evict([.vision, .audio]).isEmpty)
    }

    private struct CheckpointDownloader: Downloader {
        let directory: URL

        func download(
            id: String, revision: String?, matching patterns: [String], useLatest: Bool,
            progressHandler: @Sendable @escaping (Progress) -> Void
        ) async throws -> URL {
            #expect(id == "application/embedding" && revision == "test-revision")
            #expect(useLatest)
            #expect(patterns.contains("*.safetensors"))
            return directory
        }
    }

    private struct DirectoryCheckingTokenizerLoader: TokenizerLoader {
        let expectedDirectory: URL

        func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
            #expect(directory == expectedDirectory)
            return TestTokenizer()
        }
    }

    @Test
    func factoryPreservesResolvedLoadingOptions() async throws {
        let directory = try Self.checkpointDirectory(Self.tinyVisionConfig)
        defer { try? FileManager.default.removeItem(at: directory) }
        let weightsURL = directory.appendingPathComponent("model.safetensors")
        var weights = try loadArrays(url: weightsURL)
        let key = try #require(weights.keys.sorted().first { $0.hasPrefix("language_model.") })
        let value = try #require(weights[key])
        weights[key] = nil
        eval(Array(weights.values), value)
        try save(arrays: weights, url: weightsURL)
        try save(arrays: [key: value], url: directory.appendingPathComponent("extra.safetensors"))
        let tokenizerDirectory = directory.appendingPathComponent("separate-tokenizer")
        var config = ModelConfiguration(
            id: "application/embedding", revision: "test-revision",
            tokenizerSource: .directory(tokenizerDirectory))
        config.weightFileSelection = .allFilesPresent
        config.excludedComponents = [.vision]
        let embedding = try await MultimodalEmbeddingFactory.shared.loadContainer(
            from: CheckpointDownloader(directory: directory),
            using: DirectoryCheckingTokenizerLoader(expectedDirectory: tokenizerDirectory),
            configuration: config, useLatest: true)
        #expect(await embedding.supportedModalities == [.text])
        let vectors = try await embedding.embed([.init(text: "Swift")], task: .none)
        #expect(vectors.count == 1 && vectors[0].count == 12)
        #expect(vectors[0].allSatisfy { $0.isFinite })
        await #expect(throws: EmbeddingGemma2Embedding.Error.unsupportedMedia) {
            try await embedding.embed([.init(images: [.url(directory)])], task: .none)
        }
    }

    private static func cosine(_ left: [Float], _ right: [Float]) -> Double {
        precondition(left.count == right.count)
        var (dot, leftNorm, rightNorm) = (0.0, 0.0, 0.0)
        for (a, b) in zip(left, right) {
            dot += Double(a) * Double(b)
            leftNorm += Double(a) * Double(a)
            rightNorm += Double(b) * Double(b)
        }
        return dot / (leftNorm.squareRoot() * rightNorm.squareRoot())
    }
}

extension EmbeddingGemma2Tests {
    private struct MediaCheckpoint {
        let directory: URL
        let configuration: EmbeddingGemma2Configuration
        let precision: BaseConfiguration.PerLayerQuantization?
    }

    private static func mediaCheckpoint(scoped: Bool = false, quantized: Bool = false) throws
        -> MediaCheckpoint
    {
        let configuration = try decode(tinyMediaConfig)
        let source = EmbeddingGemma2(configuration)
        try source.update(
            parameters: .unflattened(try deterministicWeights(for: source)), verify: .all)
        let override = "audio_tower.layers.0.self_attn.q_proj.linear"
        if quantized {
            MLXNN.quantize(
                model: source,
                filter: { path, module -> (Int, Int, QuantizationMode)? in
                    let weight = (module as? Linear)?.weight ?? (module as? Embedding)?.weight
                    guard let weight, weight.dim(-1) % 32 == 0 else { return nil }
                    return (32, path == override ? 8 : 4, .affine)
                })
        }
        let precision: BaseConfiguration.PerLayerQuantization? =
            quantized
            ? .init(
                quantization: .init(groupSize: 32, bits: 4),
                perLayerQuantization: [
                    (scoped ? "model." : "") + override: .quantize(.init(groupSize: 32, bits: 8))
                ]) : nil
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        // Exercise convolution conversion after audio has detached, in both checkpoint layouts.
        for (key, value) in weights
        where key.hasSuffix(".conv.weight") || key.hasSuffix(".depthwise_conv1d.weight") {
            weights[key] = value.movedAxis(source: -1, destination: 1)
        }
        if scoped {
            weights = Dictionary(
                uniqueKeysWithValues: weights.map { ("model." + $0.key, $0.value) })
        }
        let directory = try processorDirectory("{}")
        var json =
            try JSONSerialization.jsonObject(with: Data(tinyMediaConfig.utf8)) as! [String: Any]
        json["model_type"] = "embedding_gemma2"
        if quantized {
            json["quantization"] =
                [
                    "group_size": 32, "bits": 4, "mode": "affine",
                    (scoped ? "model." : "") + override: ["group_size": 32, "bits": 8],
                ] as [String: Any]
        }
        try JSONSerialization.data(withJSONObject: json).write(
            to: directory.appendingPathComponent("config.json"))
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        return MediaCheckpoint(
            directory: directory, configuration: configuration, precision: precision)
    }

    private static var imagePixels: MaterializedArray {
        MLXArray((0 ..< 3 * 16 * 16).map { Float($0 % 251) / 250 }, [1, 3, 16, 16])
            .materialized()
    }

    private static var audioFrames: MaterializedArray {
        MLXArray((0 ..< 44 * 8).map { Float(sin(Double($0) * 0.17)) }, [44, 8])
            .materialized()
    }

    private static var audioSamples: MaterializedArray {
        MLXArray((0 ..< 1760).map { Float(sin(Double($0) * 0.17)) })
            .materialized()
    }

    private static func textVector(_ model: EmbeddingGemma2) -> MLXArray {
        model.embed(inputIds: MLXArray([2, 15, 18, 20, 1] as [Int32], [1, 5]), attentionMask: nil)
    }

    @Test(arguments: [false, true], [false, true])
    func onDemandEncodersMatchImmediateWithoutChangingTheModel(scoped: Bool, quantized: Bool) throws
    {
        let checkpoint = try Self.mediaCheckpoint(scoped: scoped, quantized: quantized)
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let immediate = EmbeddingGemma2(checkpoint.configuration)
        try loadWeights(
            modelDirectory: checkpoint.directory, model: immediate,
            perLayerQuantization: checkpoint.precision, componentLoading: .immediate)
        let lazy = EmbeddingGemma2(checkpoint.configuration)
        try loadWeights(
            modelDirectory: checkpoint.directory, model: lazy,
            perLayerQuantization: checkpoint.precision)
        let parameters = lazy.parameters().flattened().map(\.0)
        #expect(parameters.allSatisfy { $0.hasPrefix("language_model.") })
        #expect(lazy.onDemandComponents.allSatisfy { !$0.isLoaded })
        #expect(arrayEqual(Self.textVector(lazy), Self.textVector(immediate)).item(Bool.self))

        let image = try #require(try lazy.imageFeatures(Self.imagePixels))
        let imageReference = try #require(try immediate.imageFeatures(Self.imagePixels))
        #expect(arrayEqual(image, imageReference).item(Bool.self))
        #expect(lazy.onDemandComponents.first { $0.component == .vision }?.isLoaded == true)
        #expect(lazy.onDemandComponents.first { $0.component == .audio }?.isLoaded == false)
        let audio = try #require(try lazy.audioFeatures(Self.audioFrames))
        let audioReference = try #require(try immediate.audioFeatures(Self.audioFrames))
        #expect(arrayEqual(audio, audioReference).item(Bool.self))

        let ids = try EmbeddingGemma2Sequence.tokens(
            [.text([15]), .image(tokens: image.dim(1)), .audio(tokens: audio.dim(1))],
            configuration: checkpoint.configuration, beginOfSequence: 2, endOfSequence: 1,
            limit: 256)
        let input = MLXArray(ids.map(Int32.init), [1, ids.count])
        let actual = lazy.embed(
            inputIds: input, attentionMask: nil,
            softTokens: concatenated([image[0], audio[0]]))
        let expected = immediate.embed(
            inputIds: input, attentionMask: nil,
            softTokens: concatenated([imageReference[0], audioReference[0]]))
        #expect(arrayEqual(actual, expected).item(Bool.self))
        #expect(lazy.parameters().flattened().map(\.0) == parameters)
        #expect(lazy.onDemandComponents.allSatisfy { $0.isLoaded })

        // Conversion can rebuild the detached modules and save a complete checkpoint.
        try loadWeights(
            modelDirectory: checkpoint.directory, model: lazy,
            perLayerQuantization: checkpoint.precision, componentLoading: .immediate)
        #expect(
            Set(lazy.parameters().flattened().map(\.0))
                == Set(immediate.parameters().flattened().map(\.0)))
        #expect(
            arrayEqual(try #require(try lazy.audioFeatures(Self.audioFrames)), audioReference).item(
                Bool.self))
    }

    @Test(arguments: [false, true], [false, true])
    func publicActorEvictsSelectedEncodersAndReloadsIdenticalVectors(scoped: Bool, quantized: Bool)
        async throws
    {
        let checkpoint = try Self.mediaCheckpoint(scoped: scoped, quantized: quantized)
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        try Data(
            #"{"processor_class":"Gemma4Processor","patch_size":4,"pooling_kernel_size":2,"max_soft_tokens":4,"feature_extractor":{"feature_size":8,"sampling_rate":4000,"frame_length":80,"hop_length":40,"fft_length":128,"min_frequency":0.0,"max_frequency":2000.0,"mel_floor":0.001}}"#
                .utf8
        ).write(to: checkpoint.directory.appendingPathComponent("processor_config.json"))
        let embeddings = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory, tokenizerLoader: TestTokenizerLoader())
        #expect(await embeddings.evict([.vision, .audio]).isEmpty)
        let text = try await embeddings.embed(.init(text: "Swift"), task: .searchQuery)
        let image = try await embeddings.embed(
            .init(images: [.array(Self.imagePixels[0].materialized())]), task: .document)
        let audio = try await embeddings.embed(
            .init([.audio(.array(Self.audioSamples))]), task: .document)

        #expect(await embeddings.evict([.vision]) == [.vision])
        #expect(await embeddings.evict([.vision]).isEmpty)
        #expect(await embeddings.supportedModalities == [.text, .image, .video, .audio])
        #expect(try await embeddings.embed(.init(text: "Swift"), task: .searchQuery) == text)
        #expect(
            try await embeddings.embed(
                .init(images: [.array(Self.imagePixels[0].materialized())]), task: .document)
                == image)
        #expect(await embeddings.evict([.vision, .audio]) == [.vision, .audio])
        #expect(
            try await embeddings.embed(
                .init([.audio(.array(Self.audioSamples))]), task: .document) == audio)
        let erased: any MultimodalEmbedding = embeddings
        #expect(await erased.evict([.audio]) == [.audio])
    }

    @Test
    func publicActorEvictionLeavesImmediateAndExcludedComponentsAlone() async throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let immediate = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory, tokenizerLoader: TestTokenizerLoader(),
            componentLoading: .immediate)
        #expect(await immediate.evict([.vision, .audio]).isEmpty)
        #expect(await immediate.supportedModalities == [.text, .image, .video, .audio])
        let excluded = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory, tokenizerLoader: TestTokenizerLoader(),
            excludedComponents: [.vision, .audio])
        #expect(await excluded.evict([.vision, .audio]).isEmpty)
        #expect(await excluded.supportedModalities == [.text])
        #expect(
            try await immediate.embed(.init(text: "Swift"), task: .searchQuery)
                == excluded.embed(.init(text: "Swift"), task: .searchQuery))
    }

    @Test(arguments: [false, true])
    func embedderContainerEvictionPreservesTextAndReloadsBothEncoders(quantized: Bool) async throws
    {
        let checkpoint = try Self.mediaCheckpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let container = try await EmbedderModelFactory.shared.loadContainer(
            from: checkpoint.directory, using: TestTokenizerLoader())
        #expect(await container.evict([.vision, .audio]).isEmpty)
        let before = try await Self.mediaVectors(in: container)

        #expect(await container.evict([.vision]) == [.vision])
        let loaded = await container.perform { context in
            (context.model as? any ModelComponentsProviding)?.onDemandComponents
                .filter(\.isLoaded).map(\.component)
        }
        #expect(loaded == [.audio])
        #expect(await container.evict([.vision, .audio]) == [.audio])
        #expect(try await Self.mediaVectors(in: container) == before)
    }

    private static func mediaVectors(in container: EmbedderModelContainer) async throws -> [[Float]]
    {
        try await container.perform { context in
            let model = try #require(context.model as? MLXLMCommon.EmbeddingGemma2)
            return [
                Self.textVector(model).asArray(Float.self),
                try #require(try model.imageFeatures(Self.imagePixels)).asArray(Float.self),
                try #require(try model.audioFeatures(Self.audioFrames)).asArray(Float.self),
            ]
        }
    }

    @Test(arguments: [[ModelComponent.vision], [.audio], [.vision, .audio]])
    func excludedComponentsNeverLoad(_ components: [ModelComponent]) throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let model = EmbeddingGemma2(checkpoint.configuration)
        try loadWeights(
            modelDirectory: checkpoint.directory, model: model, excludedComponents: Set(components))
        let before = Self.textVector(model).asArray(Float.self)
        for holder in model.onDemandComponents where components.contains(holder.component) {
            #expect(throws: OnDemandComponentError.self) { try holder.loadModule() }
            #expect(!holder.isLoaded)
        }
        #expect(model.supportedComponents == Set([.vision, .audio]).subtracting(components))
        #expect(Self.textVector(model).asArray(Float.self) == before)
    }

    @Test
    func textOnlyCheckpointKeepsItsMultimodalConfigurationAndNeedsNoProcessor() async throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let url = checkpoint.directory.appendingPathComponent("model.safetensors")
        let text = try loadArrays(url: url).filter { $0.key.hasPrefix("language_model.") }
        eval(Array(text.values))
        try save(arrays: text, url: url)
        try FileManager.default.removeItem(
            at: checkpoint.directory.appendingPathComponent("processor_config.json"))
        let context = try await EmbedderModelFactory.shared.load(
            from: checkpoint.directory, using: TestTokenizerLoader())
        let model = try #require(context.model as? MLXLMCommon.EmbeddingGemma2)
        #expect(model.config.vision != nil && model.config.audio != nil)
        let before = Self.textVector(model).asArray(Float.self)
        #expect(before.allSatisfy { $0.isFinite })
        #expect(throws: UpdateError.self) { try model.imageFeatures(Self.imagePixels) }
        #expect(Self.textVector(model).asArray(Float.self) == before)
        let actor = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory, tokenizerLoader: TestTokenizerLoader())
        #expect(try await actor.embed(.init(text: "Swift"), task: .codeRetrieval).count == 12)
        let excluded = try await EmbeddingGemma2Embedding(
            modelDirectory: checkpoint.directory,
            tokenizerLoader: TestTokenizerLoader(), excludedComponents: [.vision, .audio])
        #expect(await excluded.supportedModalities == [.text])
    }

    @Test
    func failedMediaLoadCanRetryWithoutPublishingPartialWeights() throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let url = checkpoint.directory.appendingPathComponent("model.safetensors")
        let complete = try Data(contentsOf: url)
        let model = EmbeddingGemma2(checkpoint.configuration)
        try loadWeights(modelDirectory: checkpoint.directory, model: model)
        let before = Self.textVector(model).asArray(Float.self)
        let text = try loadArrays(url: url).filter { $0.key.hasPrefix("language_model.") }
        eval(Array(text.values))
        try save(arrays: text, url: url)
        #expect(throws: UpdateError.self) { try model.imageFeatures(Self.imagePixels) }
        #expect(model.onDemandComponents.allSatisfy { !$0.isLoaded })
        #expect(Self.textVector(model).asArray(Float.self) == before)
        try complete.write(to: url)
        #expect(try model.imageFeatures(Self.imagePixels) != nil)
        #expect(model.onDemandComponents.first { $0.component == .vision }?.isLoaded == true)
    }

    private final class LoadedModules: @unchecked Sendable {
        private let lock = NSLock()
        private var modules: [ModelComponent: Set<ObjectIdentifier?>] = [:]
        func record(_ module: Module?, for component: ModelComponent) {
            _ = lock.withLock {
                modules[component, default: []].insert(module.map(ObjectIdentifier.init))
            }
        }
        func identities(for component: ModelComponent) -> Set<ObjectIdentifier?> {
            lock.withLock { modules[component, default: []] }
        }
    }

    @Test
    func concurrentFirstUsesShareOneFullyLoadedEncoder() throws {
        let checkpoint = try Self.mediaCheckpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let model = EmbeddingGemma2(checkpoint.configuration)
        try loadWeights(
            modelDirectory: checkpoint.directory, model: model,
            perLayerQuantization: checkpoint.precision)
        let vision = try #require(model.onDemandComponents.first { $0.component == .vision })
        let audio = try #require(model.onDemandComponents.first { $0.component == .audio })
        let loaded = LoadedModules()
        DispatchQueue.concurrentPerform(iterations: 8) { index in
            let holder = index.isMultiple(of: 2) ? vision : audio
            loaded.record(try? holder.loadModule(), for: holder.component)
        }
        for holder in [vision, audio] {
            #expect(
                loaded.identities(for: holder.component) == [
                    ObjectIdentifier(try holder.loadModule())
                ])
        }
        #expect(model.parameters().flattened().allSatisfy { $0.0.hasPrefix("language_model.") })
    }

    @Test
    func mediaPreloadingUsesTheExistingBackgroundLoader() async throws {
        let checkpoint = try Self.mediaCheckpoint()
        defer { try? FileManager.default.removeItem(at: checkpoint.directory) }
        let model = EmbeddingGemma2(checkpoint.configuration)
        try await loadWeights(modelDirectory: checkpoint.directory, model: model)
        let holder = try #require(model.onDemandComponents.first { $0.component == .audio })
        let gate = NSLock()
        var queue = ""
        holder.setSource(
            .init(
                urls: [checkpoint.directory.appendingPathComponent("model.safetensors")],
                namespaces: model.modelComponents[.audio]!.flatMap(\.namespaces),
                perLayerQuantization: nil,
                prepare: { checkpoint in
                    gate.withLock { queue = String(cString: __dispatch_queue_get_label(nil)) }
                    return try model.prepareCheckpoint(checkpoint)
                }))
        try await model.loadMediaComponents([.audio])
        #expect(holder.isLoaded)
        #expect(
            gate.withLock { queue.hasPrefix("com.apple.root.") && !queue.contains("cooperative") })
        #expect(model.onDemandComponents.first { $0.component == .vision }?.isLoaded == false)
    }
}
