// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpPerfTests: XCTestCase {

    // MARK: - Helpers

    private func configurationData(
        _ edit: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Data {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(Qwen4ExpReferenceValues.configuration.utf8))
                as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        edit(&text)
        root["text_config"] = text
        return try JSONSerialization.data(withJSONObject: root)
    }

    private func configuration(
        _ edit: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Qwen4ExpConfiguration {
        let config = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: configurationData(edit))
        try config.validateModelConfiguration()
        return config
    }

    private func buildModel(
        dtype: DType = .float32,
        quantized: Bool = false,
        options: Qwen4ExpFastPathOptions,
        edit: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Qwen4ExpModel {
        let model = Qwen4ExpModel(try configuration(edit))
        var weights = [String: MLXArray]()
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        for (i, (name, parameter)) in parameters.enumerated() {
            let indices = MLXArray(Int32(0) ..< Int32(parameter.size))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if parameter.ndim == 1 && name.hasSuffix(".weight") {
                values = values + 1
            }
            weights[name] = values.reshaped(parameter.shape).asType(dtype)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        if quantized {
            quantize(model: model, groupSize: 32, bits: 4) { path, module in
                guard module is Quantizable,
                    !path.hasSuffix(".mlp.gate"),
                    let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
                else { return false }
                return weight.1.dim(-1) % 32 == 0
            }
        }
        model.train(false)
        model.setFastPathOptions(options)
        if options.fusedProjections {
            try model.prepare()
        }
        eval(model)
        return model
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func settledActiveMemory() -> Int {
        Stream.gpu.synchronize()
        usleep(150_000)
        Memory.clearCache()
        return Memory.activeMemory
    }

    // MARK: - Rollback switch

    func testRollbackEnvironmentSwitch() {
        XCTAssertTrue(isQwen4ExpFastPathsEnabled(environment: [:]))
        XCTAssertTrue(
            isQwen4ExpFastPathsEnabled(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "1"]))
        XCTAssertTrue(
            isQwen4ExpFastPathsEnabled(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "true"]))
        XCTAssertFalse(
            isQwen4ExpFastPathsEnabled(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "0"]))
        XCTAssertFalse(
            isQwen4ExpFastPathsEnabled(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "false"]))
        XCTAssertFalse(
            isQwen4ExpFastPathsEnabled(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": " OFF "]))
        XCTAssertEqual(Qwen4ExpFastPathOptions.from(environment: [:]), .allEnabled)
        XCTAssertEqual(
            Qwen4ExpFastPathOptions.from(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "0"]),
            .allDisabled)
        XCTAssertEqual(
            Qwen4ExpFastPathOptions.from(environment: ["MLX_SWIFT_LM_QWEN4_FASTPATHS": "qsa"]),
            .init(
                hyperConnections: false, sparseQSA: true, fusedProjections: false,
                compiledDecode: false))
    }

    // MARK: - Kernel and compiled fusion primitives

    func testHyperConnectionAndNormKernelsMatchReference() {
        MLXRandom.seed(4204)
        let dtypes: [DType] = [.float32, .float16, .bfloat16]
        let eps: Float = 1e-6

        for dtype in dtypes {
            let tol: Float = dtype == .float32 ? 1e-6 : (dtype == .float16 ? 2e-3 : 1.6e-2)
            for (b, s, d) in [(1, 1, 2048), (1, 5, 2560), (2, 7, 128)] {
                let hc = 4
                let hcDim = hc * d
                let x = MLXRandom.normal([b, s, hcDim]).asType(dtype)
                let w = (MLXArray.ones([hcDim]) + MLXRandom.normal([hcDim]) * 0.1).asType(dtype)

                let fastNorm = qwen4GroupedRMSNorm(
                    x, weight: w, groupSize: d, eps: eps, enabled: true)
                let refNorm = qwen4GroupedRMSNorm(
                    x, weight: w, groupSize: d, eps: eps, enabled: false)
                eval(fastNorm, refNorm)
                XCTAssertEqual(fastNorm.dtype, dtype)
                XCTAssertEqual(fastNorm.shape, refNorm.shape)
                if dtype == .bfloat16 {
                    XCTAssertTrue(
                        arrayEqual(fastNorm, refNorm).item(Bool.self),
                        "groupedRMSNorm \(dtype) [\(b),\(s),\(d)]: maxDiff=\(maxAbsDiff(fastNorm, refNorm))"
                    )
                } else {
                    XCTAssertLessThan(
                        maxAbsDiff(fastNorm, refNorm), dtype == .float32 ? 1e-6 : 2e-3,
                        "groupedRMSNorm \(dtype) [\(b),\(s),\(d)]")
                }

                let up = (MLXRandom.normal([b, s, hcDim]) * 3).asType(dtype)
                let fastMix = qwen4HyperStreamMix(
                    up: up, normed: refNorm, hc: hc, d: d, enabled: true)
                let refMix = qwen4HyperStreamMix(
                    up: up, normed: refNorm, hc: hc, d: d, enabled: false)
                eval(fastMix, refMix)
                XCTAssertEqual(fastMix.dtype, dtype)
                XCTAssertEqual(fastMix.shape, [b, s, d])
                XCTAssertLessThan(maxAbsDiff(fastMix, refMix), dtype == .float32 ? 1e-6 : tol)

                let down = (MLXRandom.normal([b, s, 260]) * 4).asType(dtype)
                let fastSilu = qwen4HyperScaledSilu(down[.ellipsis, ..<256], hc: hc, enabled: true)
                let refSilu = qwen4HyperScaledSilu(down[.ellipsis, ..<256], hc: hc, enabled: false)
                eval(fastSilu, refSilu)
                XCTAssertTrue(arrayEqual(fastSilu, refSilu).item(Bool.self))

                let subOut = MLXRandom.normal([b, s, d]).asType(dtype)
                let rawInject = down[.ellipsis, 256...]
                let fastInj = qwen4HyperInjectResidual(
                    hyper: x, x: subOut, rawInject: rawInject, hc: hc, enabled: true)
                let refInj = qwen4HyperInjectResidual(
                    hyper: x, x: subOut, rawInject: rawInject, hc: hc, enabled: false)
                eval(fastInj, refInj)
                XCTAssertTrue(
                    arrayEqual(fastInj, refInj).item(Bool.self),
                    "injectResidual \(dtype) [\(b),\(s),\(d)]: maxDiff=\(maxAbsDiff(fastInj, refInj))"
                )
            }
        }
    }

    func testQSAIndexerScoreKernelMatchesEinsumReference() {
        MLXRandom.seed(4205)
        for dtype in [DType.float32, .float16, .bfloat16] {
            for blockCount in [513, 1024, 4096] {
                let queries = MLXRandom.normal([1, 4, 1, 128]).asType(dtype)
                let pooled = MLXRandom.normal([1, blockCount, 128]).asType(dtype)
                let fast = qwen4QSAIndexerScores(queries: queries, pooled: pooled, enabled: true)
                let ref = qwen4QSAIndexerScores(queries: queries, pooled: pooled, enabled: false)
                eval(fast, ref)
                XCTAssertEqual(fast.dtype, .float32)
                XCTAssertEqual(fast.shape, [1, 1, blockCount])
                XCTAssertLessThan(
                    maxAbsDiff(fast, ref), 1e-5,
                    "QSA score kernel \(dtype) blocks=\(blockCount)")
            }
        }
    }

    // MARK: - End-to-end equivalence ([1, 1] decode, [1, 5] MTP verify, chunked prefill)

    func testFP32EquivalenceAcrossDecodeMTPVerifyAndChunkedPrefill() throws {
        let edit: (inout [String: Any]) -> Void = { text in
            text["hidden_size"] = 64
            text["ple_embed_dim"] = 64
            text["moe_intermediate_size"] = 64
            text["shared_expert_intermediate_size"] = 64
            text["indexer_head_dim"] = 128
            text["indexer_n_heads"] = 4
        }
        let baseline = try buildModel(
            dtype: .float32, quantized: false, options: .allDisabled, edit: edit)
        let fast = try buildModel(
            dtype: .float32, quantized: false, options: .allEnabled, edit: edit)

        let tokens = MLXArray(Qwen4ExpReferenceValues.tokens[0]).reshaped(1, -1)

        // 1. Chunked prefill across QSA budget boundary (budget = 8 tokens).
        let basePrefillCache = try baseline.newCache(parameters: nil)
        let fastPrefillCache = try fast.newCache(parameters: nil)
        var start = 0
        for chunk in [3, 5, 9, 1, 4] {
            let slice = tokens[0..., start ..< (start + chunk)]
            let refOut = baseline(slice, cache: basePrefillCache)
            let fastOut = fast(slice, cache: fastPrefillCache)
            XCTAssertLessThan(
                maxAbsDiff(fastOut, refOut), 1e-5,
                "fp32 chunked prefill start=\(start) len=\(chunk)")
            start += chunk
        }

        // 2. Single-token [1, 1] decode across partial-block tails (0, 1, 2, 3) past QSA budget.
        let baseDecodeCache = try baseline.newCache(parameters: nil)
        let fastDecodeCache = try fast.newCache(parameters: nil)
        let basePrefill = baseline(tokens[0..., ..<9], cache: baseDecodeCache)
        let fastPrefill = fast(tokens[0..., ..<9], cache: fastDecodeCache)
        eval(basePrefill, fastPrefill)
        for t in 9 ..< 17 {
            let step = tokens[0..., t ..< (t + 1)]
            let refOut = baseline(step, cache: baseDecodeCache)
            let fastOut = fast(step, cache: fastDecodeCache)
            XCTAssertLessThan(maxAbsDiff(fastOut, refOut), 1e-5, "fp32 [1,1] decode t=\(t)")
        }
        XCTAssertGreaterThan(fast.compiledDecodeSegmentCount, 0)

        // 3. [1, 5] MTP speculative verify step past QSA budget.
        let verifySlice = tokens[0..., 17 ..< 22]
        let refVerify = baseline(verifySlice, cache: baseDecodeCache)
        let fastVerify = fast(verifySlice, cache: fastDecodeCache)
        XCTAssertLessThan(maxAbsDiff(fastVerify, refVerify), 1e-5, "fp32 [1,5] MTP verify")
    }

    func testQuantizedBF16EquivalenceAndNextTokenLogits() throws {
        let edit: (inout [String: Any]) -> Void = { text in
            text["hidden_size"] = 64
            text["ple_embed_dim"] = 64
            text["moe_intermediate_size"] = 64
            text["shared_expert_intermediate_size"] = 64
            text["indexer_head_dim"] = 128
            text["indexer_n_heads"] = 4
            text["vocab_size"] = 256
        }
        let baseline = try buildModel(
            dtype: .bfloat16, quantized: true, options: .allDisabled, edit: edit)
        let fast = try buildModel(
            dtype: .bfloat16, quantized: true, options: .allEnabled, edit: edit)
        XCTAssertGreaterThan(fast.fusedProjectionCount, 0)

        // Long prompt (> 97 tokens) exercises quantizedVocabularyProjectionInput trimming.
        let longPrompt = MLXArray((0 ..< 140).map { Int32(($0 * 7 + 3) % 250 + 2) }).reshaped(
            1, 140)
        let baseCache = try baseline.newCache(parameters: nil)
        let fastCache = try fast.newCache(parameters: nil)

        let baseNext = baseline.nextTokenLogits(
            LMInput.Text(tokens: longPrompt), cache: baseCache, state: nil)
        let fastNext = fast.nextTokenLogits(
            LMInput.Text(tokens: longPrompt), cache: fastCache, state: nil)
        let lastBase = baseNext.logits[0..., (-1)..., 0...]
        let lastFast = fastNext.logits[0..., (-1)..., 0...]
        eval(lastBase, lastFast)
        XCTAssertLessThan(maxAbsDiff(lastFast, lastBase), 2e-2, "bf16 nextTokenLogits last row")
        XCTAssertEqual(
            argMax(lastFast, axis: -1).item(Int.self),
            argMax(lastBase, axis: -1).item(Int.self))

        // Follow-up [1, 1] decode and [1, 5] MTP verify on warm quantized BF16 caches.
        for t in 0 ..< 6 {
            let tok = MLXArray([Int32(10 + t)]).reshaped(1, 1)
            let refOut = baseline(tok, cache: baseCache)
            let fastOut = fast(tok, cache: fastCache)
            XCTAssertLessThan(maxAbsDiff(fastOut, refOut), 2e-2, "bf16 [1,1] decode step \(t)")
            XCTAssertEqual(
                argMax(fastOut, axis: -1).item(Int.self),
                argMax(refOut, axis: -1).item(Int.self))
        }

        let verify = MLXArray([Int32(21), 22, 23, 24, 25]).reshaped(1, 5)
        let refVerify = baseline(verify, cache: baseCache)
        let fastVerify = fast(verify, cache: fastCache)
        XCTAssertLessThan(maxAbsDiff(fastVerify, refVerify), 2e-2, "bf16 [1,5] MTP verify")
    }

    // MARK: - Lifecycle, invalidation, and memory release

    func testFusedProjectionsPreserveTopologyInvalidateAndReleaseMemory() throws {
        let edit: (inout [String: Any]) -> Void = { text in
            text["hidden_size"] = 64
            text["ple_embed_dim"] = 64
            text["moe_intermediate_size"] = 64
            text["shared_expert_intermediate_size"] = 64
        }

        let baseMem = settledActiveMemory()
        try autoreleasepool {
            let unquantized = try buildModel(
                dtype: .bfloat16, quantized: false, options: .allDisabled, edit: edit)
            quantize(model: unquantized, groupSize: 32, bits: 4) { path, module in
                guard module is Quantizable,
                    !path.hasSuffix(".mlp.gate"),
                    let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
                else { return false }
                return weight.1.dim(-1) % 32 == 0
            }
            let keysBefore = Set(unquantized.parameters().flattened().map(\.0))

            unquantized.setFastPathOptions(.allEnabled)
            try unquantized.prepare()
            XCTAssertGreaterThan(unquantized.fusedProjectionCount, 0)

            let keysAfter = Set(unquantized.parameters().flattened().map(\.0))
            XCTAssertEqual(keysAfter, keysBefore)
            XCTAssertFalse(keysAfter.contains { $0.contains("fused") })

            // Intentionally leave prefill unevaluated before the first compiled S == 1 decode step.
            let cache = try unquantized.newCache(parameters: nil)
            _ = unquantized(MLXArray([Int32(3), 4, 5]).reshaped(1, 3), cache: cache)
            for token: Int32 in [6, 7, 8] {
                let logits = unquantized(MLXArray([token]).reshaped(1, 1), cache: cache)
                eval(logits)
            }
            XCTAssertGreaterThan(unquantized.compiledDecodeSegmentCount, 0)

            // Updating a fused projection scale invalidates both the fused slot and compiled trace.
            let (scaleKey, scaleVal) = try XCTUnwrap(
                unquantized.parameters().flattened().first {
                    $0.0.hasSuffix("in_proj_qkv.scales")
                })
            try unquantized.update(
                parameters: ModuleParameters.unflattened([scaleKey: scaleVal * 1.125]),
                verify: [])
            XCTAssertEqual(unquantized.compiledDecodeSegmentCount, 0)
            eval(cache.flatMap(\.state))
        }

        let retained = settledActiveMemory() - baseMem
        XCTAssertLessThan(
            retained, 256, "\(retained) bytes stayed allocated after model deallocation")
    }

    // MARK: - Opt-in Release Interleaved ABBA Benchmarks

    /// Run interleaved ABBA Release benchmarks on synthetic long-context QSA and live Qwen4-35B-A3B.
    ///
    /// Invoke with `TEST_RUNNER_MLX_QWEN4_BENCH=1` under `-configuration Release -enableCodeCoverage NO`.
    func testOptInInterleavedABBABenchmarks() throws {
        guard ProcessInfo.processInfo.environment["MLX_QWEN4_BENCH"] == "1" else {
            throw XCTSkip("Set MLX_QWEN4_BENCH=1 to run the Qwen4Exp Release ABBA benchmarks")
        }

        if let modelPath = ProcessInfo.processInfo.environment["MLX_QWEN4_BENCH_MODEL"],
            !modelPath.isEmpty
        {
            try runLiveCheckpointBenchmark(directory: URL(filePath: modelPath))
        } else {
            try runSyntheticQSALongContextBenchmark()
        }
    }

    private struct LinearStateSnapshot {
        let slots: [[MLXArray]]
        let offsets: [Int]
    }

    private func primeCachesToLength(
        _ model: Qwen4ExpModel, caches: [KVCache], contextLength: Int, reserveExtra: Int = 64
    ) -> LinearStateSnapshot {
        // Seed initial recurrent/conv/PLE state, then pre-allocate QSA caches to `contextLength`.
        let seedTokens = MLXArray((0 ..< 16).map { Int32(($0 * 13 + 5) % 1000 + 2) }).reshaped(
            1, 16)
        let seedOut = model(seedTokens, cache: caches)
        eval(seedOut)
        eval(caches.flatMap { $0.innerState() })

        let targetWithSlack = contextLength + reserveExtra
        let remaining = targetWithSlack - 16
        let kvHeads = model.configuration.kvHeads
        let headDim = model.configuration.headDim
        let idxDim = model.configuration.indexerHeadDim

        let chunk = 4096
        var added = 0
        while added < remaining {
            let step = Swift.min(chunk, remaining - added)
            let synthK = (MLXRandom.normal([1, kvHeads, step, headDim]) * 0.05).asType(.bfloat16)
            let synthV = (MLXRandom.normal([1, kvHeads, step, headDim]) * 0.05).asType(.bfloat16)
            let synthIdx = (MLXRandom.normal([1, step, idxDim]) * 0.05).asType(.bfloat16)
            for cache in caches {
                if let list = cache as? CacheList {
                    _ = list[0].update(keys: synthK, values: synthV)
                    var idxCache = list[1]
                    var state = idxCache.state
                    if let existing = state.first {
                        state = [concatenated([existing, synthIdx], axis: 1)]
                    } else {
                        state = [synthIdx]
                    }
                    idxCache.state = state
                } else if let arrays = cache as? ArraysCache {
                    arrays.advance(step)
                }
            }
            eval(caches.flatMap { $0.innerState() })
            added += step
        }

        for cache in caches {
            if let list = cache as? CacheList {
                list[0].trim(reserveExtra)
                list[1].trim(reserveExtra)
            } else if let arrays = cache as? ArraysCache {
                arrays.offset -= reserveExtra
            }
        }

        // Materialize pooled indexer blocks once, then trim that 1 warmup token back.
        let warmTok = MLXArray([Int32(42)]).reshaped(1, 1)
        let warmOut = model(warmTok, cache: caches)
        eval(warmOut)
        eval(caches.flatMap { $0.innerState() })
        for cache in caches {
            if let list = cache as? CacheList {
                list[0].trim(1)
                list[1].trim(1)
            } else if let arrays = cache as? ArraysCache {
                arrays.offset -= 1
            }
        }

        let slots = caches.map { cache -> [MLXArray] in
            guard cache is ArraysCache else { return [] }
            return cache.state.map { contiguous($0) }
        }
        eval(slots.flatMap { $0 })
        return LinearStateSnapshot(slots: slots, offsets: caches.map(\.offset))
    }

    private func restoreCaches(
        _ caches: [KVCache], to snapshot: LinearStateSnapshot, targetOffset: Int
    ) {
        for (i, cache) in caches.enumerated() {
            if let list = cache as? CacheList {
                let delta = list[0].offset - targetOffset
                if delta > 0 {
                    list[0].trim(delta)
                    list[1].trim(delta)
                }
            } else if let arrays = cache as? ArraysCache {
                arrays.state = snapshot.slots[i]
                arrays.offset = snapshot.offsets[i]
            }
        }
    }

    private func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 0 {
            return (sorted[mid - 1] + sorted[mid]) / 2
        }
        return sorted[mid]
    }

    private func runSyntheticQSALongContextBenchmark() throws {
        let layerTypes = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ], count: 2
            ).joined())
        let edit: (inout [String: Any]) -> Void = { text in
            text["num_hidden_layers"] = 8
            text["layer_types"] = layerTypes
            text["hidden_size"] = 512
            text["hc_count"] = 4
            text["hc_lowrank"] = 64
            text["num_attention_heads"] = 16
            text["num_key_value_heads"] = 2
            text["head_dim"] = 256
            text["indexer_n_heads"] = 4
            text["indexer_kv_heads"] = 1
            text["indexer_head_dim"] = 128
            text["indexer_budget"] = 2048
            text["indexer_compress_ratio"] = 4
            text["linear_num_key_heads"] = 8
            text["linear_num_value_heads"] = 16
            text["linear_key_head_dim"] = 64
            text["linear_value_head_dim"] = 64
            text["num_experts"] = 32
            text["num_experts_per_tok"] = 8
            text["moe_intermediate_size"] = 128
            text["shared_expert_intermediate_size"] = 128
            text["ple_embed_dim"] = 512
            text["ple_layer_ids"] = [2]
            text["vocab_size"] = 4096
        }

        let baseline = try buildModel(
            dtype: .bfloat16, quantized: true, options: .allDisabled, edit: edit)
        let fast = try buildModel(
            dtype: .bfloat16, quantized: true, options: .allEnabled, edit: edit)

        let decodeSteps = 32
        let prompt = MLXArray([Int32(17)])
        let params = GenerateParameters(maxTokens: decodeSteps, temperature: 0)

        for ctx in [512, 4096, 16384, 65536] {
            let baseCaches = try baseline.newCache(parameters: nil)
            let fastCaches = try fast.newCache(parameters: nil)
            let baseSnap = primeCachesToLength(baseline, caches: baseCaches, contextLength: ctx)
            let fastSnap = primeCachesToLength(fast, caches: fastCaches, contextLength: ctx)

            func runDecode(
                _ model: Qwen4ExpModel, caches: [KVCache], snap: LinearStateSnapshot
            ) throws -> (Double, [Int]) {
                restoreCaches(caches, to: snap, targetOffset: ctx)
                var iterator = try TokenIterator(
                    input: LMInput(tokens: prompt), model: model, cache: caches,
                    parameters: params)
                Stream.gpu.synchronize()
                let t0 = CFAbsoluteTimeGetCurrent()
                var out: [Int] = []
                while let tok = iterator.next() {
                    out.append(tok)
                }
                Stream.gpu.synchronize()
                return (CFAbsoluteTimeGetCurrent() - t0, out)
            }

            _ = try runDecode(baseline, caches: baseCaches, snap: baseSnap)
            _ = try runDecode(fast, caches: fastCaches, snap: fastSnap)

            var baseTimes: [Double] = []
            var fastTimes: [Double] = []
            for pair in 0 ..< 3 {
                let order = pair.isMultiple(of: 2) ? [false, true] : [true, false]
                for useFast in order {
                    let (dt, _) = try runDecode(
                        useFast ? fast : baseline,
                        caches: useFast ? fastCaches : baseCaches,
                        snap: useFast ? fastSnap : baseSnap)
                    if useFast { fastTimes.append(dt) } else { baseTimes.append(dt) }
                }
            }

            let baseMed = median(baseTimes)
            let fastMed = median(fastTimes)
            let baseMs = (baseMed / Double(decodeSteps)) * 1000
            let fastMs = (fastMed / Double(decodeSteps)) * 1000
            print(
                String(
                    format:
                        "[qwen4-synth-abba] ctx=%d baseline=%.2fms/tok (%.1f tok/s) fast=%.2fms/tok (%.1f tok/s) speedup=+%.2f%%",
                    ctx, baseMs, Double(decodeSteps) / baseMed,
                    fastMs, Double(decodeSteps) / fastMed,
                    100 * (baseMed / fastMed - 1)))
        }
    }

    private func runLiveCheckpointBenchmark(directory: URL) throws {
        let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: configData)
        let baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)

        let model = Qwen4ExpModel(config)
        try loadWeights(
            modelDirectory: directory,
            model: model,
            perLayerQuantization: baseConfig.perLayerQuantization)
        model.train(false)
        print("[qwen4-live] loaded model fusedProjections=\(model.fusedProjectionCount)")

        let prefillLen = 512
        let decodeTokens = 65
        let prompt = MLXArray((0 ..< prefillLen).map { Int32(($0 * 31 + 17) % 32_000 + 10) })
        let genParams = GenerateParameters(
            maxTokens: decodeTokens, temperature: 0,
            prefill: PrefillParameters(stepSize: 512))

        func runFull(_ options: Qwen4ExpFastPathOptions) throws -> (
            prefill: Double, decode: Double, tokens: [Int]
        ) {
            model.setFastPathOptions(options)
            Stream.gpu.synchronize()
            let prefillStart = CFAbsoluteTimeGetCurrent()
            var iterator = try TokenIterator(
                input: LMInput(tokens: prompt), model: model, parameters: genParams)
            var generated: [Int] = []
            generated.reserveCapacity(decodeTokens)
            if let first = iterator.next() {
                generated.append(first)
            }
            let decodeStart = CFAbsoluteTimeGetCurrent()
            let prefillElapsed = decodeStart - prefillStart
            while let token = iterator.next() {
                generated.append(token)
            }
            Stream.gpu.synchronize()
            return (prefillElapsed, CFAbsoluteTimeGetCurrent() - decodeStart, generated)
        }

        _ = try runFull(.allDisabled)
        _ = try runFull(.allEnabled)

        var basePrefill: [Double] = []
        var fastPrefill: [Double] = []
        var baseDecode: [Double] = []
        var fastDecode: [Double] = []
        for pair in 0 ..< 4 {
            let order = pair.isMultiple(of: 2) ? [false, true] : [true, false]
            for useFast in order {
                let res = try runFull(useFast ? .allEnabled : .allDisabled)
                if useFast {
                    fastPrefill.append(res.prefill)
                    fastDecode.append(res.decode)
                } else {
                    basePrefill.append(res.prefill)
                    baseDecode.append(res.decode)
                }
            }
        }

        let bp = median(basePrefill)
        let fp = median(fastPrefill)
        let bd = median(baseDecode)
        let fd = median(fastDecode)
        let steppedTokens = Double(Swift.max(decodeTokens - 1, 1))
        print(
            String(
                format:
                    "[qwen4-live-512] prefill_base=%.2fms (%.1f tok/s) prefill_fast=%.2fms (%.1f tok/s) prefill_gain=+%.2f%% | decode_base=%.2fms/tok (%.2f tok/s) decode_fast=%.2fms/tok (%.2f tok/s) decode_gain=+%.2f%%",
                bp * 1000, Double(prefillLen) / bp,
                fp * 1000, Double(prefillLen) / fp,
                100 * (bp / fp - 1),
                (bd / steppedTokens) * 1000, steppedTokens / bd,
                (fd / steppedTokens) * 1000, steppedTokens / fd,
                100 * (bd / fd - 1)))

        let oneTok = MLXArray([Int32(101)])
        let qsaDecodeCount = 33
        let qsaParams = GenerateParameters(maxTokens: qsaDecodeCount, temperature: 0)
        for ctx in [4096, 16384, 65536] {
            Memory.clearCache()
            model.setFastPathOptions(.allEnabled)
            let caches = try model.newCache(parameters: nil)
            let snap = primeCachesToLength(model, caches: caches, contextLength: ctx)

            func runLongDecode(_ options: Qwen4ExpFastPathOptions) throws -> Double {
                model.setFastPathOptions(options)
                restoreCaches(caches, to: snap, targetOffset: ctx)
                Stream.gpu.synchronize()
                var it = try TokenIterator(
                    input: LMInput(tokens: oneTok), model: model, cache: caches,
                    parameters: qsaParams)
                _ = it.next()
                let t0 = CFAbsoluteTimeGetCurrent()
                while it.next() != nil {}
                Stream.gpu.synchronize()
                return CFAbsoluteTimeGetCurrent() - t0
            }

            _ = try runLongDecode(.allDisabled)
            _ = try runLongDecode(.allEnabled)
            var bTimes: [Double] = []
            var fTimes: [Double] = []
            for pair in 0 ..< 4 {
                let order = pair.isMultiple(of: 2) ? [false, true] : [true, false]
                for useFast in order {
                    let dt = try runLongDecode(useFast ? .allEnabled : .allDisabled)
                    if useFast { fTimes.append(dt) } else { bTimes.append(dt) }
                }
            }
            let bm = median(bTimes)
            let fm = median(fTimes)
            let nTok = Double(qsaDecodeCount - 1)
            print(
                String(
                    format:
                        "[qwen4-live-qsa] ctx=%d base=%.2fms/tok (%.2f tok/s) fast=%.2fms/tok (%.2f tok/s) speedup=+%.2f%%",
                    ctx, (bm / nTok) * 1000, nTok / bm, (fm / nTok) * 1000, nTok / fm,
                    100 * (bm / fm - 1)))
        }
    }
}
