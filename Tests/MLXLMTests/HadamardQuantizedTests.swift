// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXVLM
import XCTest

@testable import MLXLMCommon

final class HadamardQuantizedTests: XCTestCase {

    // MARK: - Fixtures

    /// A deterministic ±1 vector.
    private static func signs(_ n: Int) -> MLXArray {
        TurboQuantRotation.whtSigns(dim: n, seed: 7)
    }

    /// A deterministic float array with values in about `[-1, 1]`.
    private static func values(_ shape: [Int], phase: Float = 0) -> MLXArray {
        let count = shape.reduce(1, *)
        return MLXArray((0 ..< count).map { sin(Float($0) * 0.37 + phase) }, shape)
    }

    private func assertClose(
        _ actual: MLXArray, _ expected: MLXArray, rtol: Double = 1e-4, atol: Double = 1e-4,
        _ message: String = "", file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, message, file: file, line: line)
        XCTAssertTrue(
            actual.allClose(expected, rtol: rtol, atol: atol).item(Bool.self),
            "\(message) actual=\(actual) expected=\(expected)", file: file, line: line)
    }

    private func assertThrows(
        _ expected: HadamardQuantizedCheckpointError, file: StaticString = #filePath,
        line: UInt = #line, _ body: () throws -> Void
    ) {
        XCTAssertThrowsError(try body(), file: file, line: line) {
            XCTAssertEqual(
                $0 as? HadamardQuantizedCheckpointError, expected, file: file, line: line)
        }
    }

    /// The policy the `PrismHadamardQwen35` classes create.
    private static func qwen35Policy(_ manifest: HadamardQuantizedManifest) throws
        -> HadamardQuantizedCheckpointPolicy
    {
        try HadamardQuantizedCheckpointPolicy(
            manifest: manifest, baseModelType: "qwen3_5", tensorNamespace: "mlx-vlm-qwen3_5",
            pathPrefix: "language_model.")
    }

    // MARK: - Rotation

    func testForwardMatchesExplicitSignedHadamard() {
        let block = 8
        let rotation = SignedBlockHadamard(blockSize: block)
        let x = Self.values([3, 16])
        let signs = Self.signs(16)

        let h = TurboQuantRotation.hadamardMatrix(dim: block) / sqrt(Float(block))
        let expected = matmul((x * signs).reshaped(-1, block), h).reshaped(3, 16)

        // TF32 matmuls (neural accelerators) need atol ~6e-4 here (max abs error 7.2e-4); see
        // MatmulPrecision.
        assertClose(
            rotation.forward(x, signs: signs), expected,
            atol: MatmulPrecision.tolerance(float32: 1e-4, reduced: 2e-3))
    }

    func testInverseUndoesForwardAndKeepsDType() {
        let rotation = SignedBlockHadamard(blockSize: 32)
        let x = Self.values([2, 5, 64]).asType(.float16)
        let signs = Self.signs(64)

        let rotated = rotation.forward(x, signs: signs)
        XCTAssertEqual(rotated.dtype, .float16)
        assertClose(rotation.inverse(rotated, signs: signs), x, rtol: 1e-2, atol: 1e-2)
    }

    /// Blocks of 8 share a simdgroup, 32 and 256 fill one, 1024 and 4096 exchange slices.
    /// Larger blocks are valid and use ops.
    func testKernelMatchesTheOpsTransformForEveryBlockLayout() {
        let largest = SignedBlockHadamard.maximumKernelBlockSize
        XCTAssertTrue(SignedBlockHadamard.isValidBlockSize(2 * largest))
        for block in [8, 32, 256, 1024, largest, 2 * largest] {
            let rotation = SignedBlockHadamard(blockSize: block)
            let signs = Self.signs(3 * block)
            for dtype in [DType.float32, .float16, .bfloat16] {
                let x = Self.values([5, 3 * block]).asType(dtype)
                let tolerance = dtype == .float32 ? 1e-5 : dtype == .float16 ? 2e-3 : 1e-2
                let message = "block \(block) \(dtype)"

                let forward = rotation.forward(x, signs: signs, useKernel: true)
                XCTAssertEqual(forward.dtype, dtype, message)
                assertClose(
                    forward.asType(.float32),
                    rotation.forward(x, signs: signs).asType(.float32),
                    rtol: tolerance, atol: tolerance, message)
                assertClose(
                    rotation.inverse(x, signs: signs, useKernel: true).asType(.float32),
                    rotation.inverse(x, signs: signs).asType(.float32),
                    rtol: tolerance, atol: tolerance, message)
            }
        }
    }

    /// The kernel has no gradient, so the rotation uses differentiable ops unless asked.
    func testRotationIsDifferentiableByDefault() {
        let rotation = SignedBlockHadamard(blockSize: 64)
        let signs = Self.signs(128)
        let x = Self.values([2, 128])
        let cotangent = Self.values([2, 128], phase: 1)
        let forward = grad { (rotation.forward($0, signs: signs) * cotangent).sum() }(x)
        let inverse = grad { (rotation.inverse($0, signs: signs) * cotangent).sum() }(x)
        // R is orthogonal, so each direction's gradient is the other direction.
        assertClose(forward, rotation.inverse(cotangent, signs: signs), rtol: 1e-5, atol: 1e-5)
        assertClose(inverse, rotation.forward(cotangent, signs: signs), rtol: 1e-5, atol: 1e-5)
    }

    // MARK: - Layers

    func testLinearRotatesTheInputBeforeThePackedMatmul() {
        let (inputs, outputs, groupSize, bits) = (64, 8, 32, 2)
        let rotation = SignedBlockHadamard(blockSize: 32)
        let (weight, scales, biases) = quantized(
            Self.values([outputs, inputs]), groupSize: groupSize, bits: bits)
        let signs = Self.signs(inputs)
        let layer = HadamardQuantizedLinear(
            weight: weight, scales: scales, biases: biases, signs: signs,
            groupSize: groupSize, bits: bits, rotation: rotation)
        let x = Self.values([2, inputs], phase: 1)

        let rotated = rotation.forward(x, signs: signs)
        let expected = quantizedMM(
            rotated, weight, scales: scales, biases: biases, transpose: true,
            groupSize: groupSize, bits: bits)
        assertClose(layer(x), expected)

        let dequantizedWeight = dequantized(
            weight, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
        // TF32 matmuls (neural accelerators) need atol ~1.4e-3 here (max abs error 2.7e-3); see
        // MatmulPrecision.
        assertClose(
            layer(x), matmul(rotated, dequantizedWeight.T), rtol: 1e-3,
            atol: MatmulPrecision.tolerance(float32: 1e-3, reduced: 5e-3))

        let unrotated = quantizedMM(
            x, weight, scales: scales, biases: biases, transpose: true,
            groupSize: groupSize, bits: bits)
        XCTAssertFalse(layer(x).allClose(unrotated, rtol: 1e-2, atol: 1e-2).item(Bool.self))
    }

    /// The kernel has no gradient, so a layer in training rotates with differentiable ops.
    func testLinearInTrainingDifferentiatesThroughTheRotation() {
        let (inputs, outputs, groupSize, bits) = (512, 8, 32, 2)
        let rotation = SignedBlockHadamard(blockSize: 256)
        let (weight, scales, biases) = quantized(
            Self.values([outputs, inputs]), groupSize: groupSize, bits: bits)
        let signs = Self.signs(inputs)
        let layer = HadamardQuantizedLinear(
            weight: weight, scales: scales, biases: biases, signs: signs,
            groupSize: groupSize, bits: bits, rotation: rotation)
        let x = Self.values([2, inputs], phase: 1)

        layer.train(true)
        let training = layer(x)
        let gradient = grad { layer($0).sum() }(x)
        let dequantizedWeight = dequantized(
            weight, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
        let expected = rotation.inverse(
            broadcast(dequantizedWeight.sum(axis: 0), to: x.shape), signs: signs,
            useKernel: false)
        assertClose(gradient, expected, rtol: 1e-3, atol: 1e-3)

        layer.train(false)
        assertClose(layer(x), training)
    }

    func testEmbeddingUnrotatesRowsAndRotatesForTheHead() {
        let (count, dimensions, groupSize, bits) = (16, 64, 32, 2)
        let rotation = SignedBlockHadamard(blockSize: 32)
        let (weight, scales, biases) = quantized(
            Self.values([count, dimensions]), groupSize: groupSize, bits: bits)
        let signs = Self.signs(dimensions)
        let layer = HadamardQuantizedEmbedding(
            replacing: Embedding(weight: Self.values([count, dimensions])), groupSize: groupSize,
            bits: bits, rotation: rotation)
        layer.update(parameters: ModuleParameters.unflattened(["signs": signs]))

        XCTAssertEqual(layer.shape.0, count)
        XCTAssertEqual(layer.shape.1, dimensions)

        let ids = MLXArray([3, 5, 1, 3], [2, 2])
        let rows = dequantized(
            weight[ids.flattened()], scales: scales[ids.flattened()],
            biases: biases.map { $0[ids.flattened()] }, groupSize: groupSize, bits: bits)
        let expected = rotation.inverse(rows, signs: signs).reshaped(2, 2, dimensions)
        assertClose(layer(ids), expected)

        let x = Self.values([3, dimensions], phase: 2)
        let expectedLogits = quantizedMM(
            rotation.forward(x, signs: signs), weight, scales: scales, biases: biases,
            transpose: true, groupSize: groupSize, bits: bits)
        assertClose(layer.asLinear(x), expectedLogits)
    }

    /// The kernel runs only on the GPU, so inference on the CPU rotates with ops.
    func testInferenceRotatesOnTheCPU() {
        let (count, dimensions, groupSize, bits) = (16, 64, 32, 4)
        let rotation = SignedBlockHadamard(blockSize: 64)
        let signs = Self.signs(dimensions)
        let (weight, scales, biases) = quantized(
            Self.values([8, dimensions]), groupSize: groupSize, bits: bits)
        let linear = HadamardQuantizedLinear(
            weight: weight, scales: scales, biases: biases, signs: signs,
            groupSize: groupSize, bits: bits, rotation: rotation)
        let embedding = HadamardQuantizedEmbedding(
            replacing: Embedding(weight: Self.values([count, dimensions])), groupSize: groupSize,
            bits: bits, rotation: rotation)
        embedding.update(parameters: ModuleParameters.unflattened(["signs": signs]))
        linear.train(false)
        embedding.train(false)
        let ids = MLXArray([3, 5, 1])
        let x = Self.values([3, dimensions], phase: 1)

        func outputs() -> [MLXArray] {
            let values = [linear(x), embedding(ids), embedding.asLinear(x)]
            eval(values)
            return values
        }
        let gpu = outputs()
        let cpu = Device.withDefaultDevice(.cpu) { outputs() }
        for (actual, expected) in zip(cpu, gpu) {
            assertClose(actual, expected, rtol: 1e-3, atol: 1e-3)
        }
    }

    /// The ops path returns an empty input as the kernel does; `hadamardTransform` would trap.
    func testEmptyInputRotatesToAnEmptyResultOnEveryPath() {
        let rotation = SignedBlockHadamard(blockSize: 64)
        let signs = Self.signs(64)
        for shape in [[0, 64], [2, 0, 64]] {
            let x = MLXArray.zeros(shape, dtype: .float16)
            func rotated(useKernel: Bool) -> [MLXArray] {
                let values = [
                    rotation.forward(x, signs: signs, useKernel: useKernel),
                    rotation.inverse(x, signs: signs, useKernel: useKernel),
                ]
                eval(values)
                return values
            }
            let results =
                rotated(useKernel: true) + rotated(useKernel: false)
                + Device.withDefaultDevice(.cpu) { rotated(useKernel: true) }
            for result in results {
                XCTAssertEqual(result.shape, shape)
                XCTAssertEqual(result.dtype, .float16)
            }
        }
    }

    // MARK: - Substitution

    private final class TinyMLP: Module {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear

        override init() {
            _gate.wrappedValue = Linear(64, 32, bias: false)
            _up.wrappedValue = Linear(64, 32, bias: false)
        }
    }

    private final class TinyInner: Module {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        let layers: [TinyMLP]

        override init() {
            _embedTokens.wrappedValue = Embedding(embeddingCount: 16, dimensions: 64)
            layers = [TinyMLP()]
        }
    }

    private final class TinyModel: Module {
        @ModuleInfo(key: "model") var model: TinyInner
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        override init() {
            _model.wrappedValue = TinyInner()
            _lmHead.wrappedValue = Linear(64, 16, bias: false)
        }
    }

    private final class TinyWrapper: Module {
        @ModuleInfo(key: "language_model") var languageModel: TinyModel

        override init() {
            _languageModel.wrappedValue = TinyModel()
        }
    }

    /// A policy over ``TinyWrapper`` for `modules`.
    private static func tinyPolicy(_ modules: [HadamardQuantizedModule]) throws
        -> HadamardQuantizedCheckpointPolicy
    {
        try HadamardQuantizedCheckpointPolicy(
            manifest: HadamardQuantizedManifest(
                baseModelType: "tiny", tensorNamespace: "tiny", modules: modules,
                quantization: .init(groupSize: 32, bits: 2)),
            baseModelType: "tiny", tensorNamespace: "tiny", pathPrefix: "language_model.")
    }

    private static let tinyModules: [HadamardQuantizedModule] = [
        .init(path: "model.embed_tokens", block: 32, embedding: true),
        .init(path: "model.layers.0.gate_proj", block: 32),
        .init(path: "lm_head", block: 32),
    ]

    /// Packed arrays for one rotated module, keyed the way a checkpoint stores them.
    private static func packedWeights(
        path: String, rows: Int, columns: Int, phase: Float
    ) -> [String: MLXArray] {
        let (weight, scales, biases) = quantized(
            values([rows, columns], phase: phase).asType(.float16), groupSize: 32, bits: 2)
        return [
            "\(path).weight": weight, "\(path).scales": scales, "\(path).biases": biases!,
            "\(path).signs": signs(columns),
        ]
    }

    func testSubstitutionReplacesManifestModulesOnly() throws {
        let wrapper = TinyWrapper()
        try Self.tinyPolicy(Self.tinyModules).substituteModules(in: wrapper)

        let inner = wrapper.languageModel.model
        XCTAssertTrue(inner.embedTokens is HadamardQuantizedEmbedding)
        XCTAssertTrue(inner.layers[0].gate is HadamardQuantizedLinear)
        XCTAssertTrue(wrapper.languageModel.lmHead is HadamardQuantizedLinear)
        XCTAssertTrue(type(of: inner.layers[0].up) == Linear.self)

        let keys = Set(wrapper.parameters().flattened().map(\.0))
        XCTAssertTrue(keys.contains("language_model.model.layers.0.gate_proj.signs"))
        XCTAssertTrue(keys.contains("language_model.model.embed_tokens.scales"))
        XCTAssertFalse(keys.contains("language_model.model.layers.0.up_proj.signs"))

        let gate = try XCTUnwrap(inner.layers[0].gate as? HadamardQuantizedLinear)
        XCTAssertEqual(gate.weight.shape, [32, 4])
        XCTAssertEqual(gate.scales.shape, [32, 2])
        XCTAssertEqual(gate.signs.shape, [64])
        XCTAssertEqual(gate.rotation, SignedBlockHadamard(blockSize: 32))
    }

    func testSubstitutedModulesSurviveTheLoaderQuantizePassAndLoadWeights() throws {
        let wrapper = TinyWrapper()
        try Self.tinyPolicy(Self.tinyModules).substituteModules(in: wrapper)
        let gateBefore = wrapper.languageModel.model.layers[0].gate

        var weights = [
            Self.packedWeights(
                path: "language_model.model.embed_tokens", rows: 16, columns: 64, phase: 0),
            Self.packedWeights(
                path: "language_model.model.layers.0.gate_proj", rows: 32, columns: 64, phase: 1),
            Self.packedWeights(path: "language_model.lm_head", rows: 16, columns: 64, phase: 2),
        ].reduce(into: [String: MLXArray]()) { $0.merge($1) { $1 } }
        // An ordinary quantized layer beside the rotated ones.
        let (upWeight, upScales, upBiases) = quantized(
            Self.values([32, 64], phase: 3).asType(.float16), groupSize: 32, bits: 2)
        weights["language_model.model.layers.0.up_proj.weight"] = upWeight
        weights["language_model.model.layers.0.up_proj.scales"] = upScales
        weights["language_model.model.layers.0.up_proj.biases"] = upBiases

        try applyCheckpoint(
            ModelCheckpoint(
                weights: weights,
                perLayerQuantization: .init(
                    quantization: .init(groupSize: 32, bits: 2), perLayerQuantization: [:])),
            to: wrapper)

        XCTAssertTrue(wrapper.languageModel.model.layers[0].gate === gateBefore)
        XCTAssertTrue(type(of: wrapper.languageModel.model.layers[0].up) == QuantizedLinear.self)

        let gate = try XCTUnwrap(
            wrapper.languageModel.model.layers[0].gate as? HadamardQuantizedLinear)
        assertClose(gate.signs, Self.signs(64))
        let x = Self.values([1, 64], phase: 4).asType(.float16)
        let expected = quantizedMM(
            gate.rotation.forward(x, signs: gate.signs), gate.weight, scales: gate.scales,
            biases: gate.biases, transpose: true, groupSize: 32, bits: 2)
        assertClose(gate(x), expected, rtol: 1e-2, atol: 1e-2)

        let ids = MLXArray([1, 2, 3], [1, 3])
        XCTAssertEqual(wrapper.languageModel.model.embedTokens(ids).shape, [1, 3, 64])
    }

    func testSubstitutionRejectsUnknownAndUnsubstitutablePaths() throws {
        assertThrows(.moduleNotFound("language_model.model.layers.9.gate_proj")) {
            try Self.tinyPolicy([.init(path: "model.layers.9.gate_proj", block: 32)])
                .substituteModules(in: TinyWrapper())
        }
        assertThrows(
            .moduleNotSubstitutable("language_model.model.embed_tokens", found: "Embedding")
        ) {
            try Self.tinyPolicy([.init(path: "model.embed_tokens", block: 32, embedding: false)])
                .substituteModules(in: TinyWrapper())
        }
    }

    func testPolicyRejectsDuplicatePathsAndBlocksThatDoNotDivideTheWidth() throws {
        assertThrows(.duplicateModule("lm_head")) {
            _ = try Self.tinyPolicy([
                .init(path: "lm_head", block: 32), .init(path: "lm_head", block: 32),
            ])
        }
        let gate = "language_model.model.layers.0.gate_proj"
        for block in [128, 48, 0] {
            assertThrows(.unsupportedBlockSize(gate, block: block, width: 64)) {
                try Self.tinyPolicy([.init(path: "model.layers.0.gate_proj", block: block)])
                    .substituteModules(in: TinyWrapper())
            }
        }
    }

    func testPrepareRejectsSignsOutsidePlusMinusOne() throws {
        let policy = try Self.tinyPolicy(Self.tinyModules)
        let gate = "language_model.model.layers.0.gate_proj"
        var weights = Self.packedWeights(path: gate, rows: 32, columns: 64, phase: 1)
        XCTAssertNoThrow(try policy.prepare(ModelCheckpoint(weights: weights)))

        weights["\(gate).signs"] = MLXArray((0 ..< 64).map { $0 == 5 ? Float(0.5) : 1 })
        assertThrows(.invalidSigns(gate)) {
            _ = try policy.prepare(ModelCheckpoint(weights: weights))
        }
    }

    // MARK: - Upstream fusions

    /// The fused and trimmed paths that rewrite quantized layers must leave rotated ones alone:
    /// dropping the rotation decodes fluent nonsense instead of failing.
    func testUpstreamFusionsLeaveRotatedLayersAlone() {
        let (weight, scales, biases) = quantized(Self.values([64, 64]), groupSize: 64, bits: 4)
        func plain() -> QuantizedLinear {
            QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64, bits: 4)
        }
        let rotated = HadamardQuantizedLinear(
            weight: weight, scales: scales, biases: biases, signs: Self.signs(64), groupSize: 64,
            bits: 4, rotation: SignedBlockHadamard(blockSize: 32))

        XCTAssertNotNil(fuseQuantizedLinearProjections([plain(), plain()]))
        XCTAssertNil(fuseQuantizedLinearProjections([plain(), rotated]))

        let hidden = Self.values([1, 200, 64])
        XCTAssertLessThan(
            quantizedVocabularyProjectionInput(hidden, projection: plain()).dim(1), 200)
        XCTAssertEqual(quantizedVocabularyProjectionInput(hidden, projection: rotated).dim(1), 200)
    }

    // MARK: - Manifest

    private static let packConfig = """
        {
            "model_type": "prism_hadamard_qwen35",
            "base_model_type": "qwen3_5",
            "schema_version": 2,
            "tensor_namespace": "mlx-vlm-qwen3_5",
            "gdn_activation_layout": "grouped",
            "quantization": {"bits": 2, "group_size": 32, "mode": "affine"},
            "modules": [
                {"path": "model.embed_tokens", "block": 32, "embedding": true, "dtype": "float16"},
                {"path": "lm_head", "block": 32, "embedding": false, "dtype": "float16"},
                {"path": "model.layers.0.mlp.gate_proj", "block": 32, "embedding": false},
                {"path": "model.layers.0.mlp.up_proj", "block": 32, "embedding": false},
                {"path": "model.layers.0.mlp.down_proj", "block": 32, "embedding": false},
                {"path": "model.layers.0.linear_attn.in_proj_qkv", "block": 32},
                {"path": "model.layers.0.linear_attn.in_proj_z", "block": 32},
                {"path": "model.layers.0.linear_attn.out_proj", "block": 32},
                {"path": "model.layers.1.self_attn.q_proj", "block": 32},
                {"path": "model.layers.1.self_attn.k_proj", "block": 32},
                {"path": "model.layers.1.self_attn.v_proj", "block": 32},
                {"path": "model.layers.1.self_attn.o_proj", "block": 32}
            ],
            "image_token_id": 500,
            "video_token_id": 501,
            "vision_start_token_id": 502,
            "vision_end_token_id": 503,
            "vocab_size": 512,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 512,
                "full_attention_interval": 2,
                "layer_types": [
                    "linear_attention", "full_attention", "linear_attention", "full_attention"
                ],
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "max_position_embeddings": 4096,
                "tie_word_embeddings": false,
                "rope_parameters": {
                    "type": "default",
                    "mrope_section": [8, 4, 4],
                    "rope_theta": 100000.0,
                    "partial_rotary_factor": 1.0
                }
            },
            "vision_config": {
                "model_type": "qwen3_vl",
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 64,
                "num_heads": 2,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 64
            }
        }
        """

    func testManifestDecodesThePackConfig() throws {
        let manifest = try JSONDecoder().decode(
            HadamardQuantizedManifest.self, from: Data(Self.packConfig.utf8))
        XCTAssertEqual(try manifest.activationDType(), .float16)
        XCTAssertEqual(manifest.modules[0].dtype, "float16")
        XCTAssertNil(manifest.modules[2].dtype)
        XCTAssertEqual(manifest.schemaVersion, 2)
        XCTAssertEqual(manifest.baseModelType, "qwen3_5")
        XCTAssertEqual(manifest.tensorNamespace, "mlx-vlm-qwen3_5")
        XCTAssertEqual(manifest.gdnActivationLayout, "grouped")
        XCTAssertEqual(manifest.quantization.bits, 2)
        XCTAssertEqual(manifest.quantization.groupSize, 32)
        XCTAssertEqual(manifest.quantization.mode, .affine)
        XCTAssertEqual(manifest.modules.count, 12)
        XCTAssertEqual(
            manifest.modules[0],
            .init(path: "model.embed_tokens", block: 32, embedding: true, dtype: "float16"))
        XCTAssertEqual(manifest.modules[5].embedding, false)

        let policy = try Self.qwen35Policy(manifest)
        XCTAssertEqual(policy.activationDType, .float16)
        XCTAssertEqual(policy.pathPrefix, "language_model.")
    }

    func testManifestValidationRejectsWhatTheLoaderCannotHonor() throws {
        let base = try JSONDecoder().decode(
            HadamardQuantizedManifest.self, from: Data(Self.packConfig.utf8))

        var schema = base
        schema.schemaVersion = 1
        assertThrows(.unsupportedSchemaVersion(1)) { _ = try Self.qwen35Policy(schema) }

        assertThrows(.unsupportedBaseModelType("qwen3_5", expected: "llama")) {
            _ = try HadamardQuantizedCheckpointPolicy(
                manifest: base, baseModelType: "llama", tensorNamespace: "mlx-vlm-qwen3_5")
        }
        assertThrows(.unsupportedTensorNamespace("mlx-vlm-qwen3_5", expected: "mlx-lm-qwen3_5")) {
            _ = try HadamardQuantizedCheckpointPolicy(
                manifest: base, baseModelType: "qwen3_5", tensorNamespace: "mlx-lm-qwen3_5")
        }

        var layout = base
        layout.gdnActivationLayout = "tiled"
        assertThrows(.unsupportedActivationLayout("tiled")) { _ = try Self.qwen35Policy(layout) }

        var empty = base
        empty.modules = []
        assertThrows(.emptyManifest) { _ = try Self.qwen35Policy(empty) }

        var mixed = base
        mixed.modules[2].dtype = "bfloat16"
        assertThrows(.mixedActivationDTypes(["bfloat16", "float16"])) {
            _ = try Self.qwen35Policy(mixed)
        }

        var wide = base
        for i in wide.modules.indices { wide.modules[i].dtype = "float32" }
        assertThrows(.unsupportedActivationDType("float32")) { _ = try Self.qwen35Policy(wide) }
    }

    // MARK: - Factories

    private func rotatedModulePaths(in model: Module) -> Set<String> {
        Set(
            model.leafModules().flattened().compactMap { path, module in
                module is HadamardQuantizedLinear || module is HadamardQuantizedEmbedding
                    ? path : nil
            })
    }

    private static let expectedRotatedPaths: Set<String> = [
        "language_model.model.embed_tokens",
        "language_model.lm_head",
        "language_model.model.layers.0.mlp.gate_proj",
        "language_model.model.layers.0.mlp.up_proj",
        "language_model.model.layers.0.mlp.down_proj",
        "language_model.model.layers.0.linear_attn.in_proj_qkv",
        "language_model.model.layers.0.linear_attn.in_proj_z",
        "language_model.model.layers.0.linear_attn.out_proj",
        "language_model.model.layers.1.self_attn.q_proj",
        "language_model.model.layers.1.self_attn.k_proj",
        "language_model.model.layers.1.self_attn.v_proj",
        "language_model.model.layers.1.self_attn.o_proj",
    ]

    /// Both classes substitute the same manifest modules and cast the same unpacked tensors;
    /// `visionTower` is false for the text class, whose checkpoint drops the tower.
    private func assertRotatedQwen35(_ model: Module & LanguageModel, visionTower: Bool) throws {
        XCTAssertEqual(rotatedModulePaths(in: model), Self.expectedRotatedPaths)
        let paths = Set(model.leafModules().flattened().map(\.0))
        // Layer 0 is gated-delta and layer 1 full attention; both keep their unrotated parts.
        XCTAssertTrue(paths.contains("language_model.model.layers.0.linear_attn.in_proj_a"))
        XCTAssertTrue(paths.contains("language_model.model.layers.1.self_attn.q_norm"))
        XCTAssertEqual(paths.contains { $0.hasPrefix("vision_tower.") }, visionTower)
        // The pack stores its norms in float32; the checkpoint hook brings them to float16.
        let prepared = try model.prepareCheckpoint(
            ModelCheckpoint(weights: Self.unpackedWeightsFixture(), metadata: ["format": "mlx"]))
        Self.assertUnpackedWeightsCast(prepared.weights, visionTower: visionTower)
    }

    func testLLMRegistryBuildsTheQwen35TextClassWithRotatedModules() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.packConfig.utf8), modelType: "prism_hadamard_qwen35")
        XCTAssertTrue(model is Qwen35Model)
        XCTAssertTrue(model is PrismHadamardQwen35Model)
        try assertRotatedQwen35(model, visionTower: false)
    }

    /// #800: an adapter copied the packed arrays and dropped the rotation, so it decoded nonsense.
    func testAdaptersRejectRotatedModulesAndLeaveTheModelUnchanged() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.packConfig.utf8), modelType: "prism_hadamard_qwen35")

        for fineTuneType in [LoRAConfiguration.FineTuneType.lora, .dora] {
            XCTAssertThrowsError(
                try LoRAContainer.from(
                    model: model, configuration: .init(fineTuneType: fineTuneType))
            ) { error in
                guard case ModelAdapterError.unsupportedLayer(_, let type) = error else {
                    return XCTFail("unexpected error \(error)")
                }
                XCTAssertEqual(type, "HadamardQuantizedLinear")
            }
        }
        XCTAssertFalse(model.namedModules().contains { $0.1 is LoRALayer })
        XCTAssertEqual(rotatedModulePaths(in: model), Self.expectedRotatedPaths)
        XCTAssertFalse(
            model.trainableParameters().flattened().isEmpty, "a rejected adapter froze the model")

        // The unrotated layers still take an adapter.
        _ = try LoRAContainer.from(
            model: model,
            configuration: LoRAConfiguration(
                loraParameters: .init(rank: 4, keys: ["linear_attn.in_proj_a"])))
        let adapted = model.namedModules().filter { $0.1 is LoRALayer }.map(\.0)
        XCTAssertEqual(
            Set(adapted),
            [
                "language_model.model.layers.0.linear_attn.in_proj_a",
                "language_model.model.layers.2.linear_attn.in_proj_a",
            ])
    }

    func testVLMRegistryBuildsTheQwen35VisionClassWithRotatedModules() async throws {
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: Data(Self.packConfig.utf8), modelType: "prism_hadamard_qwen35")
        XCTAssertTrue(model is Qwen35)
        XCTAssertTrue(model is PrismHadamardQwen35)
        try assertRotatedQwen35(model, visionTower: true)
    }

    /// What a pack stores beside its packed modules: float32 norms, taps and the small
    /// gated-delta projections, float32 `A_log` and `signs`, float16 scales, a packed
    /// uint32 weight, and a float16 vision tower.
    private static func unpackedWeightsFixture() -> [String: MLXArray] {
        [
            "language_model.model.norm.weight": MLXArray.ones([64], dtype: .float32),
            "language_model.model.layers.0.input_layernorm.weight": MLXArray.ones(
                [64], dtype: .float32),
            "language_model.model.layers.0.linear_attn.conv1d.weight": MLXArray.ones(
                [96, 4, 1], dtype: .float32),
            "language_model.model.layers.0.linear_attn.in_proj_a.weight": MLXArray.ones(
                [2, 64], dtype: .float32),
            "language_model.model.layers.0.linear_attn.A_log": MLXArray.ones([2], dtype: .float32),
            "language_model.model.layers.0.linear_attn.dt_bias": MLXArray.ones(
                [2], dtype: .float32),
            "language_model.model.layers.0.mlp.gate_proj.signs": MLXArray.ones(
                [64], dtype: .float32),
            "language_model.model.layers.0.mlp.gate_proj.scales": MLXArray.ones(
                [32, 2], dtype: .float16),
            "language_model.model.layers.0.mlp.gate_proj.weight": MLXArray.zeros(
                [32, 4], dtype: .uint32),
            "vision_tower.blocks.0.norm1.weight": MLXArray.ones([8], dtype: .float16),
        ]
    }

    private static func assertUnpackedWeightsCast(
        _ weights: [String: MLXArray], visionTower: Bool
    ) {
        func dtype(_ key: String) -> DType? { weights[key]?.dtype }
        XCTAssertEqual(dtype("language_model.model.norm.weight"), .float16)
        XCTAssertEqual(dtype("language_model.model.layers.0.input_layernorm.weight"), .float16)
        XCTAssertEqual(dtype("language_model.model.layers.0.linear_attn.conv1d.weight"), .float16)
        XCTAssertEqual(
            dtype("language_model.model.layers.0.linear_attn.in_proj_a.weight"), .float16)
        XCTAssertEqual(dtype("language_model.model.layers.0.linear_attn.dt_bias"), .float16)
        XCTAssertEqual(dtype("language_model.model.layers.0.linear_attn.A_log"), .float32)
        XCTAssertEqual(dtype("language_model.model.layers.0.mlp.gate_proj.signs"), .float32)
        XCTAssertEqual(dtype("language_model.model.layers.0.mlp.gate_proj.scales"), .float16)
        XCTAssertEqual(dtype("language_model.model.layers.0.mlp.gate_proj.weight"), .uint32)
        XCTAssertEqual(dtype("vision_tower.blocks.0.norm1.weight"), visionTower ? .float16 : nil)
        XCTAssertEqual(weights.count, unpackedWeightsFixture().count - (visionTower ? 0 : 1))
    }

    func testRegistriesRejectAnUnsupportedSchema() async throws {
        let config = Self.packConfig.replacingOccurrences(
            of: "\"schema_version\": 2", with: "\"schema_version\": 1")
        for registry in [LLMTypeRegistry.shared, VLMTypeRegistry.shared] {
            do {
                _ = try await registry.createModel(
                    configuration: Data(config.utf8), modelType: "prism_hadamard_qwen35")
                XCTFail("schema 1 should not load")
            } catch {
                XCTAssertEqual(
                    error as? HadamardQuantizedCheckpointError, .unsupportedSchemaVersion(1))
            }
        }
    }

    // MARK: - On-demand vision

    /// The VLM class inherits `Qwen35`'s on-demand vision tower: a load reads only the language
    /// model, and the first image reads the tower through the same `prepareCheckpoint`.
    func testVLMReadsTheVisionTowerOnlyForMedia() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        // The pack's layout: packed rotated modules beside float32 norms and vision tower.
        let config = Data(Self.packConfig.utf8)
        let source = try await VLMTypeRegistry.shared.createModel(
            configuration: config, modelType: "prism_hadamard_qwen35")
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        for key in weights.keys where key.hasSuffix(".signs") {
            weights[key] = Self.signs(weights[key]!.dim(0))
        }
        XCTAssertEqual(weights["vision_tower.patch_embed.proj.weight"]?.dtype, .float32)
        try save(
            arrays: weights, metadata: ["format": "mlx"],
            url: directory.appendingPathComponent("model.safetensors"))

        let created = try await VLMTypeRegistry.shared.createModel(
            configuration: config, modelType: "prism_hadamard_qwen35")
        let model = try XCTUnwrap(created as? PrismHadamardQwen35)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: config)
        try await loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: base.perLayerQuantization)

        let loaded = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        XCTAssertFalse(model.onDemandComponents[0].isLoaded)
        XCTAssertFalse(loaded.keys.contains { $0.hasPrefix("vision_tower") })
        XCTAssertEqual(rotatedModulePaths(in: model), Self.expectedRotatedPaths)
        let gateSigns = "language_model.model.layers.0.mlp.gate_proj.signs"
        assertClose(try XCTUnwrap(loaded[gateSigns]), Self.signs(64))
        XCTAssertEqual(loaded["language_model.model.norm.weight"]?.dtype, .float16)
        XCTAssertEqual(loaded["language_model.model.layers.0.linear_attn.A_log"]?.dtype, .float32)

        // No image tokens in the prompt, so the merge fails after the tower loads.
        let input = LMInput(
            text: .init(tokens: MLXArray([1] as [Int32])),
            image: .init(pixels: MLXArray.zeros([4, 3 * 2 * 16 * 16]), frames: [THW(1, 2, 2)]))
        XCTAssertThrowsError(
            try model.prepare(
                input, cache: model.newCache(parameters: nil), state: nil, prefill: .init()))
        XCTAssertTrue(model.onDemandComponents[0].isLoaded)
        XCTAssertFalse(model.parameters().flattened().contains { $0.0.hasPrefix("vision_tower") })

        // The deferred tower went through the subclass hook, as an eager load would.
        let vision = try model.onDemandComponents[0].loadModule().parameters().flattened()
            .filter { $0.1.dtype.isFloatingPoint }
        XCTAssertFalse(vision.isEmpty)
        XCTAssertEqual(Set(vision.map(\.1.dtype)), [.float16])
    }
}
