// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@_spi(Testing) @testable import MLXVLM

final class DeepseekOCRLanguageTests: XCTestCase {

    func testMoEGateUsesGroupedSigmoidRouting() throws {
        let model = try makeMoEModel()
        let gateWeights = concatenated([MLX.eye(4), zeros([4, 28], type: Float.self)], axis: 1)
        let correctionBias = MLXArray([Float](arrayLiteral: 0, 0, 1, 0))

        try model.update(
            parameters: ModuleParameters.unflattened([
                "model.layers.0.mlp.gate.weight": gateWeights,
                "model.layers.0.mlp.gate.e_score_correction_bias": correctionBias,
            ]),
            verify: [])

        let hiddenPrefix = MLXArray([Float](arrayLiteral: 2, 1, 0, -1)).reshaped(1, 1, 4)
        let hidden = concatenated([hiddenPrefix, zeros([1, 1, 28], type: Float.self)], axis: -1)
        let routed = try XCTUnwrap(model.routeLayerForTesting(hidden, layerIndex: 0))

        let indices = routed.0.reshaped(-1).asArray(Int32.self).map(Int.init)
        let scores = routed.1.reshaped(-1).asArray(Float.self)

        // Selection follows bias-corrected grouped scores (group {2,3} wins on
        // sigmoid(0) + 1 = 1.5), but the returned weights come from the raw
        // sigmoid scores — the Python reference gathers from `raw_flat`.
        XCTAssertEqual(Set(indices), [2, 3])
        XCTAssertEqual(scores.max() ?? .nan, 0.5, accuracy: 1e-4)
        XCTAssertEqual(scores.min() ?? .nan, 1 / (1 + expf(1)), accuracy: 1e-4)
    }

    /// The shipped packs route with `scoring_func: "softmax"` and `topk_method: "greedy"`
    /// (`TextConfig`'s defaults, which DeepSeek-OCR and Unlimited-OCR both take); the sigmoid
    /// test above exercises a branch neither pack uses. Gate logits `[2, 1, 0, -1]` put experts
    /// 0 and 1 on top, and with `norm_topk_prob: false` and `routed_scaling_factor: 1.0` the
    /// returned weights are the raw softmax scores.
    func testMoEGateRoutesTheShippedSoftmaxGreedyBranch() throws {
        let model = try makeMoEModel(topkMethod: "greedy", scoringFunc: "softmax")
        let gateWeights = concatenated([MLX.eye(4), zeros([4, 28], type: Float.self)], axis: 1)

        try model.update(
            parameters: ModuleParameters.unflattened([
                "model.layers.0.mlp.gate.weight": gateWeights
            ]),
            verify: [])

        let hiddenPrefix = MLXArray([Float](arrayLiteral: 2, 1, 0, -1)).reshaped(1, 1, 4)
        let hidden = concatenated([hiddenPrefix, zeros([1, 1, 28], type: Float.self)], axis: -1)
        let routed = try XCTUnwrap(model.routeLayerForTesting(hidden, layerIndex: 0))

        let indices = routed.0.reshaped(-1).asArray(Int32.self).map(Int.init)
        let scores = routed.1.reshaped(-1).asArray(Float.self)

        let softmax = [2.0, 1.0, 0.0, -1.0].map { expf(Float($0)) }
        let total = softmax.reduce(0, +)
        XCTAssertEqual(Set(indices), [0, 1], "the two highest gate logits win")
        XCTAssertEqual(scores.max() ?? .nan, softmax[0] / total, accuracy: 1e-4)
        XCTAssertEqual(scores.min() ?? .nan, softmax[1] / total, accuracy: 1e-4)
    }

    /// mlx-vlm computes the gate logits in the activation dtype (`x @ self.weight.T`). Logits
    /// 8 + 2⁻⁶ and 8 tie in bf16 but not in float32, so only a bf16 gate weighs them equally.
    func testMoEGateComputesLogitsInTheActivationDtype() throws {
        let model = try makeMoEModel(topkMethod: "greedy", scoringFunc: "softmax")
        var rows = [[Float]](repeating: [Float](repeating: 0, count: 32), count: 4)
        rows[0][0] = 1
        rows[0][1] = 1
        rows[1][0] = 1
        rows[3][0] = -1
        let gateWeights = MLXArray(rows.flatMap { $0 }, [4, 32]).asType(.bfloat16)

        try model.update(
            parameters: ModuleParameters.unflattened([
                "model.layers.0.mlp.gate.weight": gateWeights
            ]),
            verify: [])

        var hiddenValues = [Float](repeating: 0, count: 32)
        hiddenValues[0] = 8
        hiddenValues[1] = 1.0 / 64
        let hidden = MLXArray(hiddenValues, [1, 1, 32]).asType(.bfloat16)
        let routed = try XCTUnwrap(model.routeLayerForTesting(hidden, layerIndex: 0))

        let indices = routed.0.reshaped(-1).asArray(Int32.self).map(Int.init)
        let scores = routed.1.reshaped(-1).asType(.float32).asArray(Float.self)
        XCTAssertEqual(Set(indices), [0, 1])
        XCTAssertEqual(routed.1.dtype, .bfloat16)
        XCTAssertEqual(scores[0], scores[1], "bf16 logits 8 + 2⁻⁶ and 8 tie")
    }

    func testSanitizeStacksQuantizedExpertWeightsIntoSwitchMLP() throws {
        let model = try makeMoEModel()
        let weights: [String: MLXArray] = [
            "model.layers.0.mlp.experts.0.gate_proj.weight": zeros([64, 32], type: UInt32.self),
            "model.layers.0.mlp.experts.1.gate_proj.weight": ones([64, 32], type: UInt32.self),
            "model.layers.0.mlp.experts.0.gate_proj.scales": zeros([64, 1], type: Float.self),
            "model.layers.0.mlp.experts.1.gate_proj.scales": ones([64, 1], type: Float.self),
            "model.layers.0.mlp.experts.0.gate_proj.biases": zeros([64, 1], type: Float.self),
            "model.layers.0.mlp.experts.1.gate_proj.biases": ones([64, 1], type: Float.self),
            "model.layers.0.mlp.experts.0.up_proj.weight": zeros([64, 32], type: UInt32.self),
            "model.layers.0.mlp.experts.1.up_proj.weight": ones([64, 32], type: UInt32.self),
            "model.layers.0.mlp.experts.0.down_proj.weight": zeros([32, 64], type: UInt32.self),
            "model.layers.0.mlp.experts.1.down_proj.weight": ones([32, 64], type: UInt32.self),
        ]

        let sanitized = model.sanitize(weights: weights)

        XCTAssertEqual(
            sanitized["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape, [2, 64, 32])
        XCTAssertEqual(
            sanitized["model.layers.0.mlp.switch_mlp.gate_proj.scales"]?.shape, [2, 64, 1])
        XCTAssertEqual(
            sanitized["model.layers.0.mlp.switch_mlp.gate_proj.biases"]?.shape, [2, 64, 1])
        XCTAssertEqual(
            sanitized["model.layers.0.mlp.switch_mlp.up_proj.weight"]?.shape, [2, 64, 32])
        XCTAssertEqual(
            sanitized["model.layers.0.mlp.switch_mlp.down_proj.weight"]?.shape, [2, 32, 64])
        XCTAssertEqual(
            sanitized.keys.filter { $0.contains(".mlp.experts.") }, [],
            "per-expert keys must be removed once stacked")
    }

    func testSingleTokenDecodeRunsWithQuantizedSwitchMLPWeights() throws {
        let source = try makeMoEModel()
        let target = try makeMoEModel()

        quantize(model: source) { path, _ in
            path.contains("model.layers.0.mlp.switch_mlp") ? (32, 4, .affine) : nil
        }
        quantize(model: target) { path, _ in
            path.contains("model.layers.0.mlp.switch_mlp") ? (32, 4, .affine) : nil
        }

        let quantizedWeights = Dictionary(
            uniqueKeysWithValues: source.parameters().flattened().filter {
                $0.0.contains("model.layers.0.mlp.switch_mlp")
            })

        try target.update(parameters: ModuleParameters.unflattened(quantizedWeights), verify: [])
        eval(target)

        let output = target(
            LMInput.Text(tokens: MLXArray([Int32(1)]).reshaped(1, 1)), cache: nil, state: nil)
        XCTAssertEqual(output.logits.shape, [1, 1, 32])
    }

    /// Python only creates `e_score_correction_bias` under `topk_method == "noaux_tc"`, so a
    /// greedy model must not declare the parameter — otherwise a strict (`verify: [.all]`)
    /// load against DeepSeek-OCR safetensors, which lack the key, would fail.
    func testGreedyGateOmitsCorrectionBiasParameterAndWeightKey() throws {
        let greedy = try makeMoEModel(topkMethod: "greedy")
        let biasKeys = greedy.parameters().flattened().map(\.0).filter {
            $0.hasSuffix("e_score_correction_bias")
        }
        XCTAssertEqual(biasKeys, [])

        // sanitize must not synthesize the key either, and must drop it if a pack ships one.
        let sanitized = greedy.sanitize(weights: [
            "model.layers.0.mlp.gate.weight": zeros([4, 32], type: Float.self),
            "model.layers.0.mlp.gate.e_score_correction_bias": zeros([4], type: Float.self),
        ])
        XCTAssertNil(sanitized["model.layers.0.mlp.gate.e_score_correction_bias"])

        // Strict load of the surviving weights succeeds.
        try greedy.update(
            parameters: ModuleParameters.unflattened(sanitized), verify: [.noUnusedKeys])
    }

    /// The `noaux_tc` path keeps the parameter, and sanitize still backfills zeros for packs
    /// that omit it.
    func testNoauxGateKeepsCorrectionBiasAndBackfillsMissingWeight() throws {
        let noaux = try makeMoEModel()
        let biasKeys = noaux.parameters().flattened().map(\.0).filter {
            $0.hasSuffix("e_score_correction_bias")
        }
        XCTAssertEqual(biasKeys, ["model.layers.0.mlp.gate.e_score_correction_bias"])

        let sanitized = noaux.sanitize(weights: [
            "model.layers.0.mlp.gate.weight": zeros([4, 32], type: Float.self)
        ])
        XCTAssertEqual(sanitized["model.layers.0.mlp.gate.e_score_correction_bias"]?.shape, [4])
    }

    // MARK: - chunked prefill

    /// mlx-vlm 0.8.0 (`generate/ar.py`): chunks of `min(step, remaining - 1)`, then the last
    /// prompt position alone. One progress report per forward, ending at `(total, total)`.
    func testPrefillStridesLikeMLXVLMAndRunsTheLastPositionAlone() throws {
        let model = try makeDenseModel()
        let log = ProgressLog()
        let cache = try model.newCache(parameters: nil)

        let output = try prefillLogits(
            model, cache: cache,
            prefill: PrefillParameters(stepSize: 4, progress: { log.append($0, $1) }))
        eval(output)

        XCTAssertEqual(log.events, [[4, 12], [8, 12], [11, 12], [12, 12]])
        XCTAssertEqual(output.shape, [1, 1, 32], "only the last position reaches the lm_head")
        XCTAssertEqual(cache.first?.offset, 12)
    }

    func testPrefillDefaultsToMLXVLMsStepSize() throws {
        XCTAssertEqual(DeepseekOCR.defaultPrefillStepSize, 2048)

        let model = try makeDenseModel()
        let log = ProgressLog()
        let output = try prefillLogits(
            model, cache: try model.newCache(parameters: nil),
            prefill: PrefillParameters(progress: { log.append($0, $1) }))

        XCTAssertEqual(log.events, [[11, 12], [12, 12]])
        XCTAssertEqual(output.shape, [1, 1, 32])
    }

    func testUnchunkedPrefillIsOneForward() throws {
        let model = try makeDenseModel()
        let log = ProgressLog()
        let output = try prefillLogits(
            model, cache: try model.newCache(parameters: nil),
            prefill: PrefillParameters(chunking: .unchunked, progress: { log.append($0, $1) }))

        XCTAssertEqual(log.events, [[12, 12]])
        XCTAssertEqual(output.shape, [1, 12, 32])
    }

    /// Chunking changes only reduction order: the last-position logits match the single
    /// forward on a plain cache and on the ring cache, whose prefix is the whole prompt.
    func testChunkedPrefillMatchesSingleForwardOnPlainAndRingCaches() throws {
        for (name, model) in [
            ("plain", try makeDenseModel()),
            ("ring", try makeDenseModel(slidingWindowSize: 4)),
        ] {
            let chunkedCache = try model.newCache(parameters: nil)
            let chunked = try prefillLogits(
                model, cache: chunkedCache, prefill: PrefillParameters(stepSize: 4))
            let reference = try prefillLogits(
                model, cache: try model.newCache(parameters: nil),
                prefill: PrefillParameters(chunking: .unchunked))

            XCTAssertTrue(
                allClose(
                    chunked[0..., -1, 0...], reference[0..., -1, 0...], rtol: 1e-2, atol: 1e-2
                ).item(Bool.self), name)
            XCTAssertEqual(chunkedCache.first?.offset, 12, name)
            if name == "ring" {
                let ring = try XCTUnwrap(chunkedCache.first as? RingSlidingKVCache)
                XCTAssertEqual(ring.prefillLength, 12, "the lone last position is in the prefix")
            }
        }
    }

    func testWarmRingPrefillMatchesFullPromptAtExactCapacity() throws {
        let model = try makeDenseModel(slidingWindowSize: 2)
        let warm = try model.newCache(parameters: nil)
        let prompt = (0 ..< 12).map(Int32.init)
        _ = try prefillLogits(model, cache: warm, prefill: .init(), tokens: Array(prompt.prefix(4)))
        for token in prompt[4 ..< 6] {
            let output = model(
                .init(tokens: MLXArray([token]).reshaped(1, 1)), cache: warm, state: nil)
            eval(output.logits)
        }
        let ring = try XCTUnwrap(warm.first as? RingSlidingKVCache)
        XCTAssertEqual(ring.offset, 6)
        XCTAssertEqual(ring.offset, ring.maxSize)

        let warmLogits = try prefillLogits(
            model, cache: warm, prefill: .init(stepSize: 2), tokens: Array(prompt.suffix(6)))
        let coldLogits = try prefillLogits(
            model, cache: try model.newCache(parameters: nil), prefill: .init(), tokens: prompt)
        XCTAssertEqual(ring.prefillLength, 12)
        XCTAssertEqual(ring.offset, 12)
        XCTAssertTrue(
            allClose(
                warmLogits[0..., -1, 0...], coldLogits[0..., -1, 0...], rtol: 1e-2, atol: 1e-2
            ).item(Bool.self))
    }

    func testPrepareRejectsLostRingHistoryBeforeChangingAnyLayer() throws {
        let model = try makeDenseModel(slidingWindowSize: 2)
        let intact = RingSlidingKVCache(windowSize: 2)
        let lossy = RingSlidingKVCache(windowSize: 2)
        let token = MLXArray.zeros([1, 1, 1, 1])
        for _ in 0 ..< 4 {
            _ = lossy.update(keys: token, values: token)
        }
        // The tiny model has one layer. The extra cache entry must still be checked
        // before prepare mutates the first one.
        let metadata = lossy.metaState
        XCTAssertThrowsError(try prefillLogits(model, cache: [intact, lossy], prefill: .init()))
        XCTAssertNil(intact.prefillLength)
        XCTAssertEqual(intact.offset, 0)
        XCTAssertEqual(lossy.metaState, metadata)
    }

    private final class ProgressLog: @unchecked Sendable {
        private let lock = NSLock()
        private var storage: [[Int]] = []
        var events: [[Int]] { lock.withLock { storage } }
        func append(_ processed: Int, _ total: Int) {
            lock.withLock { storage.append([processed, total]) }
        }
    }

    /// Prefills a 12-token prompt and returns the logits `prepare` hands to the iterator.
    private func prefillLogits(
        _ model: DeepseekOCR, cache: [KVCache], prefill: PrefillParameters,
        tokens: [Int32] = (0 ..< 12).map(Int32.init)
    ) throws -> MLXArray {
        let tokens = MLXArray(tokens).reshaped(1, tokens.count)
        let result = try model.prepare(
            LMInput(text: .init(tokens: tokens)), cache: cache, state: nil, prefill: prefill)
        guard case .logits(let output) = result else {
            struct UnexpectedPrepareResult: Error {}
            XCTFail("expected prefill logits, got \(result)")
            throw UnexpectedPrepareResult()
        }
        return output.logits
    }

    /// One dense layer, so a chunk boundary cannot flip an expert choice; a window makes it an
    /// `UnlimitedOCR` with ring caches.
    private func makeDenseModel(slidingWindowSize: Int? = nil) throws -> DeepseekOCR {
        var json = Self.configJSON.replacingOccurrences(
            of: "\"first_k_dense_replace\": 0", with: "\"first_k_dense_replace\": 1")
        if let slidingWindowSize {
            json = json.replacingOccurrences(
                of: "\"model_type\": \"deepseekocr\",",
                with: "\"model_type\": \"deepseekocr\", "
                    + "\"sliding_window_size\": \(slidingWindowSize),")
        }
        let config = try JSONDecoder().decode(
            DeepseekOCRConfiguration.self, from: Data(json.utf8))
        return slidingWindowSize == nil ? DeepseekOCR(config) : UnlimitedOCR(config)
    }

    private func makeMoEModel(
        topkMethod: String = "noaux_tc", scoringFunc: String = "sigmoid"
    ) throws -> DeepseekOCR {
        let config = try JSONDecoder().decode(
            DeepseekOCRConfiguration.self,
            from: Data(
                Self.configJSON
                    .replacingOccurrences(
                        of: "\"topk_method\": \"noaux_tc\"",
                        with: "\"topk_method\": \"\(topkMethod)\""
                    )
                    .replacingOccurrences(
                        of: "\"scoring_func\": \"sigmoid\"",
                        with: "\"scoring_func\": \"\(scoringFunc)\""
                    )
                    .utf8))
        return DeepseekOCR(config)
    }

    private static let configJSON = #"""
        {
          "model_type": "deepseekocr",
          "vision_config": {
            "hidden_size": 32,
            "output_channels": 8,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "image_size": 32,
            "patch_size": 16,
            "window_size": 2,
            "global_attn_indexes": [0],
            "mlp_dim": 64
          },
          "language_config": {
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 32,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_layer_freq": 1,
            "first_k_dense_replace": 0,
            "norm_topk_prob": false,
            "n_group": 2,
            "topk_group": 1,
            "routed_scaling_factor": 1.0,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc"
          }
        }
        """#
}
