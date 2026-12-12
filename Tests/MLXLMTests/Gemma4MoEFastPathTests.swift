// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Gemma4MoEFastPathTests: XCTestCase {
    private func vlmMoEConfig(
        hiddenSize: Int = 64,
        intermediateSize: Int = 96,
        moeIntermediateSize: Int = 32,
        numExperts: Int = 8,
        topK: Int = 8
    ) throws -> MLXVLM.Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": \(hiddenSize),
                "num_hidden_layers": 2,
                "intermediate_size": \(intermediateSize),
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 32,
                "global_head_dim": 32,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "vocab_size_per_layer_input": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 16,
                "sliding_window_pattern": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "max_position_embeddings": 1024,
                "attention_k_eq_v": true,
                "final_logit_softcapping": 30.0,
                "use_double_wide_mlp": false,
                "tie_word_embeddings": true,
                "enable_moe_block": true,
                "num_experts": \(numExperts),
                "top_k_experts": \(topK),
                "moe_intermediate_size": \(moeIntermediateSize),
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }
            """
        return try JSONDecoder().decode(MLXVLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func llmMoEConfig() throws -> MLXLLM.Gemma4TextConfiguration {
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 96,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 32,
                "global_head_dim": 32,
                "rms_norm_eps": 1e-6,
                "vocab_size": 32,
                "vocab_size_per_layer_input": 32,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 16,
                "sliding_window_pattern": 2,
                "layer_types": ["sliding_attention", "full_attention"],
                "max_position_embeddings": 1024,
                "attention_k_eq_v": true,
                "final_logit_softcapping": 30.0,
                "use_double_wide_mlp": false,
                "tie_word_embeddings": true,
                "enable_moe_block": true,
                "num_experts": 8,
                "top_k_experts": 8,
                "moe_intermediate_size": 32,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000.0,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default"
                    }
                }
            }
            """
        return try JSONDecoder().decode(MLXLLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
    }

    private func assertExact(
        _ actual: MLXArray, _ expected: MLXArray,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, file: file, line: line)
        XCTAssertEqual(actual.dtype, expected.dtype, file: file, line: line)
        XCTAssertTrue(
            allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self), file: file, line: line)
    }

    func testCompiledGeluApproximateProductMatchesUnfusedAndGradients() {
        MLXRandom.seed(11)
        for dtype in [DType.float16, .bfloat16, .float32] {
            for shape in [[1, 1, 704], [1, 19, 64], [4, 8, 128]] {
                let gate = MLXRandom.normal(shape).asType(dtype)
                let up = MLXRandom.normal(shape).asType(dtype)
                assertExact(compiledGeluApproximateProduct(gate, up), geluApproximate(gate) * up)
            }
        }

        let gate = MLXRandom.normal([2, 64])
        let up = MLXRandom.normal([2, 64])
        let fusedGrad = valueAndGrad(
            { (inputs: [MLXArray]) in
                [compiledGeluApproximateProduct(inputs[0], inputs[1]).sum()]
            }, argumentNumbers: [0, 1])([gate, up]).1
        let refGrad = valueAndGrad(
            { (inputs: [MLXArray]) in
                [(geluApproximate(inputs[0]) * inputs[1]).sum()]
            }, argumentNumbers: [0, 1])([gate, up]).1
        assertExact(fusedGrad[0], refGrad[0])
        assertExact(fusedGrad[1], refGrad[1])
    }

    func testSwitchGLUCompiledGeGLUMatchesUnfused() {
        MLXRandom.seed(17)
        for quantized in [false, true] {
            let unfused = SwitchGLU(
                inputDims: 64, hiddenDims: 32, numExperts: 8,
                activation: geluApproximate, bias: false)
            let fused = SwitchGLU(
                inputDims: 64, hiddenDims: 32, numExperts: 8,
                activation: geluApproximate,
                activationProduct: compiledGeluApproximateProduct,
                bias: false)
            fused.update(parameters: unfused.parameters())
            if quantized {
                quantize(model: unfused, groupSize: 32, bits: 4)
                quantize(model: fused, groupSize: 32, bits: 4)
            }
            unfused.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            fused.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            eval(unfused, fused)

            for tokens in [1, 19] {
                let x = MLXRandom.normal([tokens, 64]).asType(.bfloat16)
                let indices = MLXArray((0 ..< tokens * 8).map { UInt32(($0 * 5 + $0 / 8) % 8) })
                    .reshaped(tokens, 8)
                assertExact(fused(x, indices), unfused(x, indices))
            }
        }
    }

    func testVLMRouterAndExpertsMatchLegacyBitwise() throws {
        let config = try vlmMoEConfig()
        for dtype in [DType.bfloat16, .float16] {
            for quantized in [true, false] {
                MLXRandom.seed(quantized ? 23 : 29)
                let router = Gemma4TextRouter(config: config)
                let experts = Gemma4TextExperts(config: config)
                router.apply { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
                experts.apply { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
                if quantized {
                    quantize(model: router, groupSize: 32, bits: 4)
                    quantize(model: experts, groupSize: 32, bits: 4)
                }
                router.train(false)
                experts.train(false)
                eval(router, experts)

                let rootSize = pow(Float(config.hiddenSize), -0.5)
                for length in [1, 19] {
                    let x = MLXRandom.normal([1, length, 64]).asType(dtype)

                    let (gotIdx, gotW) = router(x)
                    let normed = MLXFast.rmsNorm(
                        x, weight: (router.scale * rootSize).asType(x.dtype),
                        eps: config.rmsNormEps)
                    let scores = router.proj(normed)
                    if length == 1 {
                        XCTAssertTrue(supportsFusedRouterTopK(scores, k: 8))
                    }
                    let refIdx = MLX.argPartition(scores, kth: -8, axis: -1)[.ellipsis, (-8)...]
                    var refW = MLX.takeAlong(scores, refIdx, axis: -1)
                    refW = MLX.softmax(refW, axis: -1)
                    refW = refW * router.perExpertScale[refIdx].asType(refW.dtype)
                    eval(gotIdx, gotW, refIdx, refW)
                    XCTAssertEqual(
                        gotIdx.reshaped(-1).asArray(UInt32.self),
                        refIdx.reshaped(-1).asArray(UInt32.self))
                    assertExact(gotW, refW)

                    let flatX = x.reshaped(length, 64)
                    let flatIdx = gotIdx.reshaped(length, 8)
                    let flatW = gotW.reshaped(length, 8).asType(dtype)
                    XCTAssertEqual(
                        experts.switchGLU.supportsDirectWeightedReduction(
                            flatX, flatIdx, weights: flatW),
                        quantized && dtype == .bfloat16 && length >= 8)

                    let gotOut = experts(x, topKIndices: gotIdx, topKWeights: gotW)
                    let legacyOut = weightedExpertSum(
                        experts.switchGLU(flatX, flatIdx), flatW
                    ).reshaped(1, length, 64)
                    assertExact(gotOut, legacyOut)
                }
            }
        }
    }

    func testLLMMoEDecodeAndPrefillAndCPUFallback() throws {
        let llmCfg = try llmMoEConfig()
        let vlmCfg = try vlmMoEConfig()
        MLXRandom.seed(31)
        let llm = Gemma4TextModel(llmCfg)
        llm.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: llm, groupSize: 32, bits: 4)
        llm.train(false)
        eval(llm)

        let prefillTokens = MLXArray((0 ..< 19).map { Int32($0 % 32) }).reshaped(1, 19)
        let decodeToken = MLXArray([Int32(5)]).reshaped(1, 1)

        // GPU quantized prefill (direct expert reduction) + single-token decode (fused router top-k)
        let gpuCacheA = try llm.newCache(parameters: nil)
        let gpuCacheB = try llm.newCache(parameters: nil)
        let pA = llm(prefillTokens, cache: gpuCacheA)
        let dA = llm(decodeToken, cache: gpuCacheA)
        let pB = llm(prefillTokens, cache: gpuCacheB)
        let dB = llm(decodeToken, cache: gpuCacheB)
        assertExact(pA, pB)
        assertExact(dA, dB)

        // CPU device must keep supportsFusedRouterTopK / supportsDirectWeightedReduction false
        // and execute without dispatching Metal kernels.
        let vlmRouter = Gemma4TextRouter(config: vlmCfg)
        let vlmExperts = Gemma4TextExperts(config: vlmCfg)
        vlmRouter.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        vlmExperts.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: vlmRouter, groupSize: 32, bits: 4)
        quantize(model: vlmExperts, groupSize: 32, bits: 4)
        vlmRouter.train(false)
        vlmExperts.train(false)
        eval(vlmRouter, vlmExperts)

        try Stream.withNewDefaultStream(device: .cpu) {
            let xDecode = MLXRandom.normal([1, 1, 64]).asType(.bfloat16)
            let xPrefill = MLXRandom.normal([1, 19, 64]).asType(.bfloat16)
            let scores = MLXRandom.normal([1, 1, 128]).asType(.bfloat16)
            XCTAssertFalse(supportsFusedRouterTopK(scores, k: 8))

            let (dIdx, dW) = vlmRouter(xDecode)
            let dOut = vlmExperts(xDecode, topKIndices: dIdx, topKWeights: dW)
            let (pIdx, pW) = vlmRouter(xPrefill)
            XCTAssertFalse(
                vlmExperts.switchGLU.supportsDirectWeightedReduction(
                    xPrefill.reshaped(19, 64), pIdx.reshaped(19, 8),
                    weights: pW.reshaped(19, 8).asType(.bfloat16)))
            let pOut = vlmExperts(xPrefill, topKIndices: pIdx, topKWeights: pW)
            eval(dOut, pOut)
            XCTAssertEqual(dOut.shape, [1, 1, 64])
            XCTAssertEqual(pOut.shape, [1, 19, 64])

            let cpuCache = try llm.newCache(parameters: nil)
            let llmP = llm(prefillTokens, cache: cpuCache)
            let llmD = llm(decodeToken, cache: cpuCache)
            eval(llmP, llmD)
            XCTAssertEqual(llmP.shape, [1, 19, 32])
            XCTAssertEqual(llmD.shape, [1, 1, 32])
        }
    }

    func testQuantizedGemma4MoELoRABackwardFlowsThroughDirectExpertReduction() throws {
        MLXRandom.seed(53)

        let model = Gemma4TextModel(try llmMoEConfig())
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: model, groupSize: 32, bits: 4)
        eval(model)

        _ = try LoRAContainer.from(
            model: model,
            configuration: .init(
                numLayers: 2,
                loraParameters: .init(
                    rank: 4, scale: 1.0, keys: ["self_attn.q_proj", "mlp.gate_proj"])))

        // Initialize lora_b non-zero so gradients flow into both lora_a and lora_b
        // on the first step across both layers (passing through layer 1's frozen MoE).
        let updatedParams = model.trainableParameters().mapValues { value in
            MLXRandom.normal(value.shape).asType(value.dtype) * 0.05
        }
        model.update(parameters: updatedParams)
        model.train(true)
        eval(model)

        let seqLen = 16
        let tokens = MLXArray((0 ..< seqLen).map { Int32($0 % 32) }).reshaped(1, seqLen)
        let targets = MLXArray((1 ... seqLen).map { Int32($0 % 32) }).reshaped(1, seqLen)

        // Confirm the frozen MoE layers actually take the weightedExpertUnsort path.
        let probeX = MLXRandom.normal([seqLen, 64]).asType(.bfloat16)
        let probeIdx = MLXArray((0 ..< seqLen * 8).map { UInt32($0 % 8) }).reshaped(seqLen, 8)
        let probeW = MLXArray.ones([seqLen, 8]).asType(.bfloat16) / 8
        let switchGLUs = model.modules().compactMap { $0 as? SwitchGLU }
        XCTAssertEqual(switchGLUs.count, 2)
        for switchGLU in switchGLUs {
            XCTAssertTrue(
                switchGLU.supportsDirectWeightedReduction(probeX, probeIdx, weights: probeW))
        }

        let lossAndGrad = valueAndGrad(model: model) {
            (model: Gemma4TextModel, inputs: [MLXArray]) in
            let logits = model(inputs[0], cache: nil).asType(.float32)
            let loss = crossEntropy(logits: logits, targets: inputs[1], reduction: .mean)
            return [loss]
        }

        // Verify both multi-token prefill (weightedExpertUnsort) and single-row [1, 1]
        // (fusedRouterTopK, reachable from 2-token LoRA samples in tail batches).
        for (inputSeq, targetSeq) in [
            (tokens, targets),
            (MLXArray([Int32(3)]).reshaped(1, 1), MLXArray([Int32(7)]).reshaped(1, 1)),
        ] {
            let (lossValues, gradients) = lossAndGrad(model, [inputSeq, targetSeq])
            eval(lossValues, gradients)

            let lossScalar = lossValues[0].item(Float.self)
            XCTAssertTrue(lossScalar.isFinite, "LoRA loss must be finite, got \(lossScalar)")

            let flatGrads = gradients.flattened()
            XCTAssertEqual(flatGrads.count, 8, "expected lora_a/lora_b grads for 2 keys x 2 layers")
            for (key, grad) in flatGrads {
                let maxAbs = abs(grad.asType(.float32)).max().item(Float.self)
                XCTAssertTrue(maxAbs.isFinite, "gradient for \(key) is not finite: \(maxAbs)")
                // On a 1-token sequence, 1x1 self-attention softmax is identically 1.0,
                // so q_proj has zero gradient by definition; all other adapters must be non-zero.
                if inputSeq.dim(1) > 1 || !key.contains("self_attn.q_proj") {
                    XCTAssertGreaterThan(maxAbs, 0, "gradient for \(key) vanished")
                }
            }
        }
    }

    func testQuantizedVLMGemma4MoEBackwardMatchesLegacy() throws {
        MLXRandom.seed(61)

        let vlmCfg = try vlmMoEConfig()
        let vlmRouter = Gemma4TextRouter(config: vlmCfg)
        let vlmExperts = Gemma4TextExperts(config: vlmCfg)
        vlmRouter.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        vlmExperts.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        quantize(model: vlmRouter, groupSize: 32, bits: 4)
        quantize(model: vlmExperts, groupSize: 32, bits: 4)
        vlmRouter.freeze()
        vlmExperts.freeze()
        eval(vlmRouter, vlmExperts)

        let rootSize = pow(Float(vlmCfg.hiddenSize), -0.5)
        let topK = try XCTUnwrap(vlmCfg.topKExperts)

        func legacyBlock(_ x: MLXArray) -> MLXArray {
            let normed = MLXFast.rmsNorm(
                x, weight: (vlmRouter.scale * rootSize).asType(x.dtype), eps: vlmCfg.rmsNormEps)
            let scores = vlmRouter.proj(normed)
            let idx = stopGradient(
                MLX.argPartition(scores, kth: -topK, axis: -1)[
                    .ellipsis, (-topK)...
                ])
            var weights = MLX.takeAlong(scores, idx, axis: -1)
            weights = MLX.softmax(weights, axis: -1)
            weights = weights * vlmRouter.perExpertScale[idx].asType(weights.dtype)
            let batch = x.dim(0)
            let length = x.dim(1)
            let hidden = x.dim(2)
            let flatX = x.reshaped(batch * length, hidden)
            let flatIdx = idx.reshaped(batch * length, topK)
            let flatW = weights.reshaped(batch * length, topK).asType(flatX.dtype)
            return vlmExperts.switchGLU.callAndWeightedReduce(
                flatX, flatIdx, weights: flatW, fuseSortedReduction: false
            ).reshaped(batch, length, hidden)
        }

        // Prefill seqLen=16 hits weightedExpertUnsort even in eval mode; single-row seqLen=1
        // in training mode bypasses fusedRouterTopK via useFusedKernel: !training.
        for (length, isTraining) in [(16, false), (1, true)] {
            vlmRouter.train(isTraining)
            vlmExperts.train(isTraining)
            let vlmInput = MLXRandom.normal([1, length, 64]).asType(.bfloat16)
            let vlmProj = MLXRandom.normal([1, length, 64]).asType(.bfloat16)

            // Confirm eligibility on actual router outputs rather than synthetic probes.
            let (actualIdx, actualW) = vlmRouter(vlmInput)
            let flatX = vlmInput.reshaped(length, 64)
            let flatIdx = actualIdx.reshaped(length, topK)
            let flatW = actualW.reshaped(length, topK).asType(.bfloat16)
            XCTAssertEqual(
                vlmExperts.switchGLU.supportsDirectWeightedReduction(
                    flatX, flatIdx, weights: flatW),
                length >= 8)

            let (expectedLoss, expectedGrad) = valueAndGrad({ (inputs: [MLXArray]) in
                [(legacyBlock(inputs[0]) * vlmProj).asType(.float32).sum()]
            })([vlmInput])
            let (actualLoss, actualGrad) = valueAndGrad({ (inputs: [MLXArray]) in
                let (idx, weights) = vlmRouter(inputs[0])
                let out = vlmExperts(inputs[0], topKIndices: idx, topKWeights: weights)
                return [(out * vlmProj).asType(.float32).sum()]
            })([vlmInput])
            eval(expectedLoss, actualLoss, expectedGrad, actualGrad)

            XCTAssertTrue(
                allClose(actualLoss[0], expectedLoss[0], rtol: 0, atol: 0).item(Bool.self))
            // Both router and 8-expert SwitchGLU branches accumulate bfloat16 gradients into
            // inputs[0] (including GPU scatter_add), introducing small bfloat16 rounding noise.
            XCTAssertTrue(
                allClose(actualGrad[0], expectedGrad[0], rtol: 2e-2, atol: 1e-2).item(Bool.self))
            let vlmMaxGrad = abs(actualGrad[0].asType(.float32)).max().item(Float.self)
            XCTAssertTrue(vlmMaxGrad.isFinite && vlmMaxGrad > 0)
        }
    }

    /// Opt-in benchmark at exact Gemma 4 26B-A4B MoE dimensions
    /// (`hidden=2816, moe_intermediate=704, 128 experts, top_k=8`, 4-bit & 8-bit).
    func testGemma4_26B_A4B_MoEFastPathBenchmark() throws {
        guard ProcessInfo.processInfo.environment["MLX_BENCHMARK_GEMMA4_MOE"] == "1" else {
            throw XCTSkip("Set MLX_BENCHMARK_GEMMA4_MOE=1 to benchmark")
        }

        let cfg = try vlmMoEConfig(
            hiddenSize: 2816,
            intermediateSize: 2112,
            moeIntermediateSize: 704,
            numExperts: 128,
            topK: 8)
        let rootSize = pow(Float(2816), -0.5)

        for bits in [4, 8] {
            MLXRandom.seed(UInt64(100 + bits))
            let router = Gemma4TextRouter(config: cfg)
            let experts = Gemma4TextExperts(config: cfg)
            router.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            experts.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            quantize(model: router, groupSize: 64, bits: bits)
            quantize(model: experts, groupSize: 64, bits: bits)
            router.train(false)
            experts.train(false)
            eval(router, experts)

            let unfusedSwitch = SwitchGLU(
                inputDims: 2816, hiddenDims: 704, numExperts: 128,
                activation: geluApproximate, bias: false)
            unfusedSwitch.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
            quantize(model: unfusedSwitch, groupSize: 64, bits: bits)
            unfusedSwitch.update(parameters: experts.switchGLU.parameters())
            unfusedSwitch.train(false)
            eval(unfusedSwitch)

            func legacyMoE(_ x: MLXArray) -> MLXArray {
                let normed = MLXFast.rmsNorm(
                    x, weight: (router.scale * rootSize).asType(x.dtype), eps: 1e-6)
                let scores = router.proj(normed)
                let idx = MLX.argPartition(scores, kth: -8, axis: -1)[.ellipsis, (-8)...]
                var w = MLX.takeAlong(scores, idx, axis: -1)
                w = MLX.softmax(w, axis: -1)
                w = w * router.perExpertScale[idx].asType(w.dtype)
                let (b, l, h) = (x.dim(0), x.dim(1), x.dim(2))
                let out = unfusedSwitch(x.reshaped(b * l, h), idx.reshaped(b * l, 8))
                return weightedExpertSum(out, w.reshaped(b * l, 8).asType(out.dtype))
                    .reshaped(b, l, h)
            }

            func fastMoE(_ x: MLXArray) -> MLXArray {
                let (idx, w) = router(x)
                return experts(x, topKIndices: idx, topKWeights: w)
            }

            let x1 = MLXRandom.normal([1, 1, 2816]).asType(.bfloat16)
            let x512 = MLXRandom.normal([1, 512, 2816]).asType(.bfloat16)
            eval(x1, x512)

            assertExact(fastMoE(x1), legacyMoE(x1))
            assertExact(fastMoE(x512), legacyMoE(x512))

            // 30x decode chained in one eval (matches 30 layers per token)
            for _ in 0 ..< 5 {
                var a = x1
                var b = x1
                for _ in 0 ..< 30 {
                    a = legacyMoE(a)
                    b = fastMoE(b)
                }
                eval(a, b)
            }
            var decSamples = [[Double]](repeating: [], count: 2)
            for round in 0 ..< 9 {
                for arm in (round.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                    let start = ProcessInfo.processInfo.systemUptime
                    for _ in 0 ..< 5 {
                        var h = x1
                        for _ in 0 ..< 30 { h = arm == 0 ? legacyMoE(h) : fastMoE(h) }
                        eval(h)
                    }
                    decSamples[arm].append((ProcessInfo.processInfo.systemUptime - start) * 200)
                }
            }
            let decMed = decSamples.map { $0.sorted()[4] }
            print(
                String(
                    format:
                        "[Gemma4 26B-A4B %d-bit 30L MoE decode L=1  ] base %6.2f ms | fast %6.2f ms (%.2fx, %+.2f ms)",
                    bits, decMed[0], decMed[1], decMed[0] / decMed[1], decMed[1] - decMed[0]))

            // 6x prefill L=512 in one eval (1/5th stack)
            for _ in 0 ..< 2 {
                eval((0 ..< 6).map { _ in legacyMoE(x512) })
                eval((0 ..< 6).map { _ in fastMoE(x512) })
            }
            var pfSamples = [[Double]](repeating: [], count: 2)
            for round in 0 ..< 7 {
                for arm in (round.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                    let start = ProcessInfo.processInfo.systemUptime
                    let outs = (0 ..< 6).map { _ in arm == 0 ? legacyMoE(x512) : fastMoE(x512) }
                    eval(outs)
                    pfSamples[arm].append((ProcessInfo.processInfo.systemUptime - start) * 1000)
                }
            }
            let pfMed = pfSamples.map { $0.sorted()[3] }
            print(
                String(
                    format:
                        "[Gemma4 26B-A4B %d-bit  6L MoE prefill L=512] base %6.2f ms | fast %6.2f ms (%.2fx, %+.2f ms, ×30L %+.1f ms)",
                    bits, pfMed[0], pfMed[1], pfMed[0] / pfMed[1], pfMed[1] - pfMed[0],
                    (pfMed[1] - pfMed[0]) * 5))
            Memory.clearCache()
        }
    }
}
