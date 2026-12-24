// Copyright © 2026 Apple Inc.

import CoreImage
import Foundation
import MLX
import MLXNN
import Testing
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

// The kernels are checked against plain MLX computations of the same math, and the model
// against itself: a full-sequence forward must match token-by-token decoding through the
// caches, which exercises the sliding-window ring, the per-pass caches of the loop and the
// convolution states.

// MARK: - Configuration

@Suite("Inkling2 configuration")
struct Inkling2ConfigurationTests {

    /// `config.json` of `mlx-community/Inkling-2-Mini-4bit`, trimmed to the fields the port reads.
    static let miniJSON = """
        {
          "model_type": "inkling2_loop",
          "text_config": {
            "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
            "unpadded_vocab_size": 200058, "num_attention_heads": 24, "num_key_value_heads": 8,
            "head_dim": 128, "swa_head_dim": 128, "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8, "sliding_window_size": 1024,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "d_rel": 16, "rel_extent": 1024, "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
            "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 6, "n_routed_experts": 128,
            "num_experts_per_tok": 8, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0, "final_logit_softcapping": 30.0,
            "loop_config": {
              "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64,
              "is_varloop": false
            }
          },
          "vision_config": {
            "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096,
            "hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16
          }
        }
        """

    @Test("The loop core runs once per pass between the prelude and the coda")
    func layerVisits() throws {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Self.miniJSON.utf8))
        let text = config.textConfiguration
        let visits = text.layerVisits
        #expect(visits.count == 48)
        #expect(Array(visits.prefix(7)) == [0, 1, 2, 3, 4, 5, 6])
        #expect(Array(visits[18 ..< 20]) == [6, 7])
        #expect(Array(visits.suffix(6)) == Array(18 ..< 24))
        #expect(config.imageTokenId == 200054)
        #expect(config.visionConfiguration?.blockSize == 40)
        #expect(text.isSliding(0) && !text.isSliding(5) && !text.isSliding(23))
    }

    @Test("Missing softcaps and route scale take the reference defaults")
    func referenceDefaults() throws {
        var json = Self.miniJSON
        for key in [
            "\"mlp_gate_softcap\": 4.0,", "\"mlp_up_softcap\": 25.0,", "\"route_scale\": 8.0,",
            "\"final_logit_softcapping\": 30.0,",
        ] {
            #expect(json.contains(key))
            json = json.replacingOccurrences(of: key, with: "")
        }
        let text = try JSONDecoder().decode(Inkling2Configuration.self, from: Data(json.utf8))
            .textConfiguration
        #expect(text.gateSoftcap == 4 && text.upSoftcap == 25)
        #expect(text.routeScale == 8 && text.finalLogitSoftcap == 30)
    }

    @Test("The processor configuration reads the vision settings of config.json")
    func processorConfiguration() throws {
        let config = try JSONDecoder().decode(
            Inkling2ProcessorConfiguration.self, from: Data(Self.miniJSON.utf8))
        #expect(config.patchSize == 20)
        #expect(config.mergeSize == 2)
        #expect(config.imageTokenId == 200054)
    }

    @Test("Expert formats follow the tensor shapes")
    func expertFormats() {
        let experts = 4
        let nvfp4: [String: MLXArray] = [
            "e.weight": MLXArray.zeros([experts, 8, 64 / 8], dtype: .uint32),
            "e.scales": MLXArray.zeros([experts, 8, 64 / 16], dtype: .uint8),
            "e.global_scale": MLXArray.ones([experts]),
        ]
        #expect(
            Inkling2ExpertFormat(path: "e", weights: nvfp4, inputDims: 64)
                == Inkling2ExpertFormat(mode: .nvfp4, bits: 4, groupSize: 16, hasGlobalScale: true))

        let mxfp8: [String: MLXArray] = [
            "e.weight": MLXArray.zeros([experts, 8, 64 / 4], dtype: .uint32),
            "e.scales": MLXArray.zeros([experts, 8, 64 / 32], dtype: .uint8),
        ]
        #expect(
            Inkling2ExpertFormat(path: "e", weights: mxfp8, inputDims: 64)
                == Inkling2ExpertFormat(mode: .mxfp8, bits: 8, groupSize: 32, hasGlobalScale: false)
        )
        #expect(Inkling2ExpertFormat(path: "missing", weights: mxfp8, inputDims: 64) == nil)
    }
}

// MARK: - Kernels

/// Attention with a relative bias and a sink, materialized in float32.
///
/// - Parameter distance: `[L, S]`, each query's distance to each key.
private func referenceRelativeAttention(
    q: MLXArray, k: MLXArray, v: MLXArray, rel: MLXArray, sinks: MLXArray, scale: Float,
    window: Int, keep: Int = 0, distance: MLXArray
) -> MLXArray {
    let (b, hq, l, d) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (hkv, s) = (k.dim(1), k.dim(2))
    let extent = rel.dim(-1)
    let group = hq / hkv
    let kk = repeated(k.asType(.float32), count: group, axis: 1)
    let vv = repeated(v.asType(.float32), count: group, axis: 1)
    var logits = matmul(q.asType(.float32), kk.swappedAxes(-1, -2)) * scale
    let index = broadcast(clip(distance, min: 0, max: extent - 1), to: [b, hq, l, s])
    var bias = takeAlong(rel.asType(.float32).transposed(0, 2, 1, 3), index, axis: -1)
    bias = which(distance .< extent, bias, MLXArray(Float(0)))
    var visible = distance .>= 0
    if window > 0 {
        visible = logicalAnd(
            visible, logicalOr(distance .< window, MLXArray.arange(s) .< keep))
    }
    logits = which(visible, logits + bias, MLXArray(-Float.infinity))
    let sinkLogits = sinks.asType(.float32).transposed(0, 2, 1)[.ellipsis, .newAxis]
    let weights = softmax(concatenated([logits, sinkLogits], axis: -1), axis: -1)[
        .ellipsis, ..<s]
    return matmul(weights, vv).transposed(0, 2, 1, 3).reshaped(b, l, hq, d)
}

private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}

@Suite("Inkling2 kernels")
struct Inkling2KernelTests {

    @Test("Depth attention matches the softmax over the sources", arguments: [1, 2, 4])
    func depthAttention(queriesPerGroup: Int) {
        MLXRandom.seed(1)
        let blocks = MLXRandom.normal([3, 2, 5, 256])
        let partial = MLXRandom.normal([2, 5, 256])
        let queries = MLXRandom.normal([4, 256])
        let scale = 1 / Float(256).squareRoot()
        let out = inkling2DepthAttention(
            blocks: blocks, partial: partial, queries: queries, scale: scale,
            queriesPerGroup: queriesPerGroup)

        let sources = movedAxis(
            concatenated([blocks, partial.expandedDimensions(axis: 0)]), source: 0,
            destination: -2)
        let weights = softmax(matmul(sources, queries.transposed()) * scale, axis: -2)
        let expected = matmul(weights.swappedAxes(-1, -2), sources)
        #expect(out.shape == [2, 5, 4, 256])
        // MLX runs float32 matmuls in TF32 on GPUs with neural accelerators.
        #expect(maxDifference(out, expected) < 1e-2)
    }

    @Test(
        "Prefill attention matches the reference",
        arguments: [
            (window: 0, cached: 0, keep: 0, evicted: 0),
            (window: 16, cached: 0, keep: 0, evicted: 0),
            (window: 16, cached: 23, keep: 0, evicted: 0),
            (window: 0, cached: 23, keep: 4, evicted: 3),
            (window: 20, cached: 60, keep: 4, evicted: 3),
        ])
    func prefillAttention(window: Int, cached: Int, keep: Int, evicted: Int) {
        MLXRandom.seed(2)
        let (b, hq, hkv, l, d, extent) = (1, 4, 2, 40, 64, 24)
        let s = cached + l
        let q = (MLXRandom.normal([b, hq, l, d]) * 0.3).asType(.bfloat16)
        let k = (MLXRandom.normal([b, hkv, s, d]) * 0.3).asType(.bfloat16)
        let v = MLXRandom.normal([b, hkv, s, d]).asType(.bfloat16)
        let rel = MLXRandom.normal([b, l, hq, extent]).asType(.bfloat16)
        let sinks = MLXRandom.normal([b, l, hq]).asType(.bfloat16)

        let out = inkling2RelativeAttention(
            q: q, k: k, v: v, rel: rel, sinks: sinks, scale: 0.125, window: window,
            keyStart: MLXArray([Int32(-evicted)]), keep: keep, evicted: evicted)
        // The pinned keys hold positions 0 ..< keep and the others end at the last query.
        let queries = MLXArray.arange(l, dtype: .int32) + Int32(s - l + evicted)
        let slots = MLXArray.arange(s, dtype: .int32)
        let positions = which(slots .< Int32(keep), slots, slots + Int32(evicted))
        let distance = queries[0..., .newAxis] - positions[.newAxis]
        let expected = referenceRelativeAttention(
            q: q, k: k, v: v, rel: rel, sinks: sinks, scale: 0.125, window: window, keep: keep,
            distance: distance)
        #expect(maxDifference(out, expected) < 2e-2)
    }

    @Test(
        "Decode attention matches the reference",
        arguments: [
            (keys: 37, ring: false, window: 0, keep: 0, evicted: 0),
            (keys: 37, ring: true, window: 0, keep: 0, evicted: 0),
            (keys: 64, ring: true, window: 48, keep: 0, evicted: 0),
            (keys: 3000, ring: false, window: 0, keep: 0, evicted: 0),
            (keys: 1500, ring: true, window: 1100, keep: 0, evicted: 0),
            (keys: 37, ring: false, window: 0, keep: 4, evicted: 2),
            (keys: 37, ring: true, window: 0, keep: 4, evicted: 2),
            (keys: 3000, ring: true, window: 0, keep: 4, evicted: 900),
        ])
    func decodeAttention(keys s: Int, ring: Bool, window: Int, keep: Int, evicted: Int) {
        MLXRandom.seed(3)
        let (b, hq, hkv, d, extent) = (2, 6, 2, 64, 40)
        let q = (MLXRandom.normal([b, hq, 1, d]) * 0.3).asType(.bfloat16)
        // The cache view is a slice of a longer buffer, as KVCacheSimple returns it.
        let kBuffer = (MLXRandom.normal([b, hkv, s + 5, d]) * 0.3).asType(.bfloat16)
        let vBuffer = MLXRandom.normal([b, hkv, s + 5, d]).asType(.bfloat16)
        let k = kBuffer[0..., 0..., ..<s, 0...]
        let v = vBuffer[0..., 0..., ..<s, 0...]
        let relative = (MLXRandom.normal([b, hq, 8]) * 0.25).asType(.bfloat16)
        let table = MLXRandom.normal([8, extent]).asType(.bfloat16)
        let rel = matmul(relative.asType(.float32), table.asType(.float32)).expandedDimensions(
            axis: 1)
        let sinks = MLXRandom.normal([b, 1, hq]).asType(.bfloat16)

        // The pinned keys come first; the ring after them holds its oldest key at ringIndex.
        let ringIndex = ring ? 11 : nil
        var ringK = k
        var ringV = v
        if let ringIndex {
            let n = s - keep
            let order = MLXArray(
                (0 ..< s).map { Int32($0 < keep ? $0 : keep + ($0 - ringIndex + n) % n) })
            ringK = k.take(order, axis: 2)
            ringV = v.take(order, axis: 2)
        }
        let gate = (MLXRandom.normal([b, 1, hq * d]) * 0.5).asType(.bfloat16)
        let out = inkling2DecodeAttention(
            q: q.squeezed(axis: 2), k: ringK, v: ringV, relative: relative, table: table,
            sinks: sinks, gate: gate, scale: 0.125, ringIndex: ringIndex, window: window,
            keep: keep, evicted: evicted)

        let slots = MLXArray.arange(s, dtype: .int32)
        let distance =
            (MLXArray(Int32(s - 1)) - slots + which(slots .< Int32(keep), Int32(evicted), Int32(0)))[
                .newAxis]
        let expected = referenceRelativeAttention(
            q: q, k: k, v: v, rel: rel, sinks: sinks, scale: 0.125, window: window,
            distance: distance)
        let gated =
            expected.asType(.float32).reshaped(b, hq * d)
            * sigmoid(gate.asType(.float32)).reshaped(b, hq * d)
        #expect(out.shape == [b, hq * d])
        #expect(maxDifference(out, gated) < 1e-2)
    }

    @Test("Expert routing picks the top bias-corrected scores")
    func expertRouting() {
        MLXRandom.seed(4)
        let logits = MLXRandom.normal([3, 2, 128]) * 3
        let bias = MLXRandom.normal([128]) * 0.1
        let (indices, weights) = inkling2ExpertRouting(
            logits: logits, bias: bias, topK: 8, scoreEps: 1e-20, routeScale: 8)

        let scores = sigmoid(logits)
        let order = argSort(-(scores + bias), axis: -1)[.ellipsis, ..<8]
        let selected = takeAlong(scores, order, axis: -1)
        let expected = selected / selected.sum(axis: -1, keepDims: true) * 8
        #expect(
            indices.asType(.int32).asArray(Int32.self) == order.asType(.int32).asArray(Int32.self))
        #expect(maxDifference(weights, expected) < 1e-5)
    }

    @Test(
        "The fused expert kernels match the gathered quantized matmuls",
        arguments: [
            (QuantizationMode.nvfp4, 4, 16), (.mxfp8, 8, 32), (.affine, 4, 64), (.affine, 8, 32),
        ])
    func fusedExperts(mode: QuantizationMode, bits: Int, groupSize: Int) {
        MLXRandom.seed(8)
        let (rows, d, inner, experts, k) = (2, 128, 64, 6, 3)
        func quantize(_ shape: [Int]) -> Inkling2ExpertTensors {
            let dense = (MLXRandom.normal(shape) * 0.1).asType(.bfloat16)
            let (weight, scales, biases) = MLX.quantized(
                dense, groupSize: groupSize, bits: bits, mode: mode)
            let global = mode == .nvfp4 ? MLXRandom.uniform(2000 ..< 3000, [experts]) : nil
            return .init(
                weight: weight, scales: scales, biases: biases, globalScale: global,
                format: .init(
                    mode: mode, bits: bits, groupSize: groupSize, hasGlobalScale: global != nil))
        }
        let gateUp = quantize([experts, 2 * inner, d])
        let down = quantize([experts, d, inner])
        let x = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let indices = MLXArray([0, 4, 2, 5, 1, 4] as [UInt32]).reshaped(rows, k)
        let weights = MLXRandom.uniform(0 ..< 1, [rows, k])
        let residual = MLXRandom.normal([rows, d])
        let state = MLXRandom.normal([rows, 3, d]).asType(.bfloat16)
        let convolution = (MLXRandom.normal([d, 4, 1]) * 0.5).asType(.bfloat16)
        func gathered(_ x: MLXArray, _ experts: Inkling2ExpertTensors) -> MLXArray {
            gatherQuantizedMM(
                x, experts.weight, scales: experts.scales, biases: experts.biases,
                rhsIndices: indices, transpose: true, groupSize: groupSize, bits: bits,
                mode: mode, globalScale: experts.globalScale
            ).squeezed(axis: -2)
        }

        let activations = inkling2ExpertGateUp(
            x, experts: gateUp, indices: indices, softcaps: MLXArray([Float(4), 25]))
        let g = gathered(x.reshaped(rows, 1, 1, d), gateUp).asType(.float32)
        let (gate, up) = (
            g[.ellipsis, .stride(from: 0, by: 2)], g[.ellipsis, .stride(from: 1, by: 2)]
        )
        let expectedActivations = tanh(gate / 4) * 4 * sigmoid(gate) * tanh(up / 25) * 25
        #expect(activations.shape == [rows, k, inner])
        // One bfloat16 step at the largest activations is 0.03.
        #expect(maxDifference(activations, expectedActivations) < 5e-2)

        let fused = inkling2ExpertDown(
            activations, experts: down, indices: indices, weights: weights, residual: residual,
            state: state, convolutionWeight: convolution)
        let expected = inkling2ExpertEpilogue(
            outputs: gathered(activations.reshaped(rows, k, 1, inner), down), weights: weights,
            residual: residual, state: state, convolutionWeight: convolution)
        #expect(maxDifference(fused.hidden, expected.hidden) < 2e-2)
        #expect(maxDifference(fused.state, expected.state) < 2e-2)
    }

    @Test(
        "The shared expert kernels match the gathered quantized matmuls",
        arguments: [
            (QuantizationMode.nvfp4, 4, 16), (.mxfp8, 8, 32), (.affine, 4, 64), (.affine, 8, 32),
        ])
    func sharedExperts(mode: QuantizationMode, bits: Int, groupSize: Int) {
        MLXRandom.seed(9)
        let (rows, d, inner, experts, k) = (5, 128, 64, 6, 3)
        func quantize(_ shape: [Int]) -> Inkling2ExpertTensors {
            let dense = (MLXRandom.normal(shape) * 0.1).asType(.bfloat16)
            let (weight, scales, biases) = MLX.quantized(
                dense, groupSize: groupSize, bits: bits, mode: mode)
            let global = mode == .nvfp4 ? MLXRandom.uniform(2000 ..< 3000, [experts]) : nil
            return .init(
                weight: weight, scales: scales, biases: biases, globalScale: global,
                format: .init(
                    mode: mode, bits: bits, groupSize: groupSize, hasGlobalScale: global != nil))
        }
        let gateUp = quantize([experts, 2 * inner, d])
        let down = quantize([experts, d, inner])
        let x = MLXRandom.normal([rows, d]).asType(.bfloat16)
        // Expert 4 serves every row, expert 0 three of them.
        let indices = MLXArray(
            [0, 4, 2, 4, 5, 1, 3, 0, 4, 4, 1, 0, 2, 5, 4] as [UInt32]
        ).reshaped(rows, k)
        func gathered(_ x: MLXArray, _ experts: Inkling2ExpertTensors) -> MLXArray {
            gatherQuantizedMM(
                x, experts.weight, scales: experts.scales, biases: experts.biases,
                rhsIndices: indices, transpose: true, groupSize: groupSize, bits: bits,
                mode: mode, globalScale: experts.globalScale
            ).squeezed(axis: -2)
        }

        let out = inkling2SharedExperts(
            x, gateUp: gateUp, down: down, indices: indices,
            softcaps: MLXArray([Float(4), 25]))
        let g = gathered(x.reshaped(rows, 1, 1, d), gateUp).asType(.float32)
        let (gate, up) = (
            g[.ellipsis, .stride(from: 0, by: 2)], g[.ellipsis, .stride(from: 1, by: 2)]
        )
        let activations = (tanh(gate / 4) * 4 * sigmoid(gate) * tanh(up / 25) * 25)
            .asType(.bfloat16)
        let expected = gathered(activations.reshaped(rows, k, 1, inner), down)
        #expect(out.shape == [rows * k, d])
        #expect(maxDifference(out, expected.reshaped(rows * k, d)) < 5e-2)
    }

    @Test(
        "The prefill convolution matches the causal convolution of its inputs",
        arguments: [(37, true, false), (2, true, true), (19, false, true), (37, true, true)])
    func rowConvolution(length l: Int, hasState: Bool, experts: Bool) {
        MLXRandom.seed(9)
        let (b, c, k) = (2, 64, 3)
        let state = hasState ? MLXRandom.normal([b, 3, c]).asType(.bfloat16) : nil
        let weight = (MLXRandom.normal([c, 4, 1]) * 0.5).asType(.bfloat16)
        let base = MLXRandom.normal([b, l, c])

        // With experts, each input row is the weighted sum of K outputs stored in shuffled rows.
        var x = MLXRandom.normal([b, l, c]).asType(.bfloat16)
        var routing: (weights: MLXArray, order: MLXArray?)?
        var input = x
        if experts {
            let outputs = MLXRandom.normal([b * l * k, c]).asType(.bfloat16)
            let weights = MLXRandom.uniform(0 ..< 1, [b, l, k])
            let order = MLXArray((0 ..< (b * l * k)).reversed().map { UInt32($0) })
            routing = (weights, order)
            x = outputs
            input =
                (outputs[order].reshaped(b, l, k, c).asType(.float32)
                * weights.expandedDimensions(axis: -1)).sum(axis: 2).asType(.bfloat16)
        }
        let (out, nextState) = inkling2RowConvolution(
            x, state: state, weight: weight, base: base, outputType: .float32, experts: routing)

        let window = concatenated(
            [state ?? MLXArray.zeros([b, 3, c], dtype: .bfloat16), input], axis: 1)
        let taps = weight.squeezed(axis: -1).transposed().asType(.float32)
        var acc = window[0..., 0 ..< l, 0...].asType(.float32) * taps[0]
        for tap in 1 ..< 4 {
            acc = acc + window[0..., tap ..< (tap + l), 0...].asType(.float32) * taps[tap]
        }
        let y =
            ((acc.asType(.bfloat16).asType(.float32) + input.asType(.float32))
            / Float(5).squareRoot()).asType(.bfloat16)
        #expect(out.shape == [b, l, c])
        #expect(maxDifference(out, base + y.asType(.float32)) < 2e-2)
        #expect(maxDifference(nextState, window[0..., l...]) < 2e-2)
    }

    @Test("The prefill convolution adds the dynamic taps of each head")
    func dynamicRowConvolution() {
        MLXRandom.seed(10)
        let (b, l, c, heads) = (2, 21, 64, 4)
        let x = MLXRandom.normal([b, l, c]).asType(.bfloat16)
        let state = MLXRandom.normal([b, 3, c]).asType(.bfloat16)
        let staticTaps = (MLXRandom.normal([4, c]) * 0.5).asType(.bfloat16)
        // A strided view, as the projection of the layer input returns it.
        let taps = (MLXRandom.normal([b, l, heads * 4 + 3]) * 0.5).asType(.bfloat16)[
            .ellipsis, ..<(heads * 4)]
        let (out, nextState) = inkling2RowConvolution(
            x, state: state, weight: staticTaps, outputType: .bfloat16, dynamicTaps: taps)

        let window = concatenated([state, x], axis: 1).asType(.float32)
        let perChannel = repeated(
            taps.asType(.float32).reshaped(b, l, heads, 1, 4), count: c / heads, axis: 3
        )
        .reshaped(b, l, c, 4)
        var acc = MLXArray.zeros([b, l, c])
        for lag in 0 ..< 4 {
            let weights = staticTaps[lag].asType(.float32) + perChannel[.ellipsis, lag]
            acc = acc + window[0..., (3 - lag) ..< (3 - lag + l), 0...] * weights
        }
        let expected = ((acc + x.asType(.float32)) / 3).asType(.bfloat16)
        #expect(maxDifference(out, expected) < 2e-2)
        #expect(maxDifference(nextState, window[0..., l...]) == 0)
    }

    @Test(
        "The prefill prologue clips, scales and normalizes the attention inputs",
        arguments: [false, true])
    func prefillPrologue(full: Bool) {
        MLXRandom.seed(11)
        let (b, l, hq, hkv, dh, dr) = (2, 5, 4, 2, 64, 16)
        // Strided views, as the fused projection returns them.
        let projection = (MLXRandom.normal([b, l, hq * (dh + dr) + 8]) * 4).asType(.bfloat16)
        let q = projection[.ellipsis, ..<(hq * dh)]
        let r = projection[.ellipsis, (hq * dh) ..< (hq * (dh + dr))]
        let k = (MLXRandom.normal([b, l, hkv * dh]) * 4).asType(.bfloat16)
        let v = (MLXRandom.normal([b, l, hkv * dh]) * 4).asType(.bfloat16)
        let qScale = MLXRandom.uniform(0.5 ..< 1.5, [hq, dh])
        let rScale = MLXRandom.uniform(0.5 ..< 1.5, [hq, dr])
        let tau = full ? MLXRandom.uniform(1 ..< 1.5, [l]) : nil
        let out = inkling2PrefillPrologue(
            q: q, r: r, k: k, v: v, qScale: qScale, rScale: rScale, tau: tau, heads: hq,
            kvHeads: hkv, headDim: dh, relativeDim: dr, qkThreshold: 20, relativeThreshold: 8)

        func clipped(_ x: MLXArray, _ scale: MLXArray?, _ threshold: Float) -> MLXArray {
            var states = x.asType(.float32)
            if let scale { states = states * scale }
            let norm = sqrt(states.square().sum(axis: -1, keepDims: true))
            var y = (states * minimum(threshold / (norm + 1e-6), 1)).asType(.bfloat16)
            if let tau { y = (y.asType(.float32) * tau.reshaped(1, l, 1, 1)).asType(.bfloat16) }
            return y
        }
        let keys = k.reshaped(b, l, hkv, dh).asType(.float32)
        let norm = sqrt(keys.square().sum(axis: -1, keepDims: true))
        let values = v.reshaped(b, l, hkv, dh).asType(.float32)
        #expect(maxDifference(out[0], clipped(q.reshaped(b, l, hq, dh), qScale, 20)) < 5e-2)
        #expect(maxDifference(out[1], clipped(r.reshaped(b, l, hq, dr), rScale, 8)) < 5e-2)
        #expect(maxDifference(out[2], keys * minimum(20 / (norm + 1e-6), 1)) < 5e-2)
        #expect(
            maxDifference(
                out[3], values * rsqrt(values.square().mean(axis: -1, keepDims: true) + 1e-6))
                < 5e-2)
    }

    @Test("Message controllers match the gated blend", arguments: [(3, false), (1, true)])
    func messageControllers(streams: Int, f32Copy: Bool) {
        MLXRandom.seed(6)
        let (rows, d, rank, first) = (2, 320, 8, 1)
        let inputs = MLXRandom.normal([streams, rows, d])
        let messages = MLXRandom.normal([rows, 6, d])
        let down = (MLXRandom.normal([streams, rank, 2 * d]) * 0.1).asType(.bfloat16)
        let forget = (MLXRandom.normal([streams, rank, d]) * 0.3).asType(.bfloat16)
        let gain = (MLXRandom.normal([streams, rank, d]) * 0.3).asType(.bfloat16)
        let normWeight = MLXRandom.uniform(0.5 ..< 1.5, [streams, d]).asType(.bfloat16)
        let (out, outF32) = inkling2MessageControllers(
            inputs: inputs, messages: messages, first: first, down: down, forget: forget,
            gain: gain, normWeight: normWeight, eps: 1e-6, f32Copy: f32Copy)

        func rmsNormed(_ x: MLXArray) -> MLXArray {
            x * rsqrt(x.square().mean(axis: -1, keepDims: true) + 1e-6)
        }
        let message = messages[0..., first ..< (first + streams), 0...].transposed(1, 0, 2)
        let pair = concatenated([rmsNormed(inputs), rmsNormed(message)], axis: -1)
            .asType(.bfloat16).asType(.float32)
        let h = matmul(pair, down.asType(.float32).transposed(0, 2, 1))
            .asType(.bfloat16).asType(.float32)
        let blend =
            (1 - tanh(matmul(h, forget.asType(.float32)))) * inputs
            + tanh(matmul(h, gain.asType(.float32))) * message
        let expected = normWeight.asType(.float32).expandedDimensions(axis: 1) * rmsNormed(blend)

        #expect(out.dtype == .bfloat16)
        #expect(maxDifference(out, expected) < 2e-2)
        #expect((outF32 != nil) == f32Copy)
        if let outF32 {
            #expect(maxDifference(outF32, out) == 0)
        }
    }

    @Test("The depth mix matches the softmax over the blocks and the residual")
    func depthMix() {
        MLXRandom.seed(7)
        let (rows, d, k, q) = (2, 320, 3, 3)
        let blocks = MLXRandom.normal([k, rows, d])
        let base = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let x = MLXRandom.normal([rows, d]).asType(.bfloat16)
        let state = MLXRandom.normal([rows, 3, d]).asType(.bfloat16)
        let weight = (MLXRandom.normal([d, 4, 1]) * 0.5).asType(.bfloat16)
        let queries = MLXRandom.normal([q, d]) * 0.2
        let normWeight = MLXRandom.uniform(0.5 ..< 1.5, [q, d]).asType(.bfloat16)
        let mix = inkling2DepthMix(
            blocks: blocks, base: base, convolution: (x, state, weight), queries: queries,
            normWeight: normWeight, f32Copy: true, eps: 1e-6)

        let window = concatenated([state, x.expandedDimensions(axis: 1)], axis: 1)
            .asType(.float32)
        let taps = weight.asType(.float32).reshaped(d, 4).transposed()
        let convolved = (window * taps).sum(axis: 1).asType(.bfloat16).asType(.float32)
        let residual =
            base.asType(.float32)
            + ((convolved + x.asType(.float32)) / Float(5).squareRoot())
            .asType(.bfloat16).asType(.float32)
        let normed = residual * rsqrt(residual.square().mean(axis: -1, keepDims: true) + 1e-6)
        let sources = concatenated([blocks, normed.expandedDimensions(axis: 0)])
        let weights = softmax(
            matmul(sources, queries.transposed()) / Float(d).squareRoot(), axis: 0)
        let readout =
            (weights.expandedDimensions(axis: -1)
            * sources.expandedDimensions(axis: 2)).sum(axis: 0)
        let expected =
            normWeight.asType(.float32)
            * readout * rsqrt(readout.square().mean(axis: -1, keepDims: true) + 1e-6)

        #expect(maxDifference(mix.residual, residual) < 1e-4)
        #expect(maxDifference(mix.normed, normed) < 1e-4)
        #expect(maxDifference(mix.readout, expected) < 2e-2)
        #expect(maxDifference(mix.readoutF32!, mix.readout) == 0)
        let expectedState = concatenated(
            [state[0..., 1...], x.expandedDimensions(axis: 1)], axis: 1)
        #expect(maxDifference(mix.state!, expectedState) == 0)
    }
}

// MARK: - Model

@Suite("Inkling2 model")
struct Inkling2ModelTests {

    /// Six layers in blocks of two; layers 2 and 3 loop twice. Layers 3 and 5 attend to all
    /// positions, the others to a window of 8.
    static let tinyJSON = """
        {
          "model_type": "inkling2_loop",
          "text_config": {
            "hidden_size": 64, "num_hidden_layers": 6, "vocab_size": 50,
            "unpadded_vocab_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 32, "sliding_window_size": 8, "local_layer_ids": [0, 1, 2, 4],
            "d_rel": 8, "rel_extent": 16, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 2, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "intermediate_size": 32, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 2.0, "final_logit_softcapping": 30.0,
            "loop_config": {
              "core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 8,
              "is_varloop": false
            }
          }
        }
        """

    /// A tiny model with random weights and NVFP4 experts. In bfloat16, the tensors that the
    /// checkpoint stores in float32 stay float32, and the model is prepared as after a load.
    static func makeModel(bfloat16: Bool = false, json: String = tinyJSON) throws -> Inkling2 {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(json.utf8))
        let model = Inkling2(config)
        MLXRandom.seed(5)
        var parameters = [String: MLXArray]()
        for (key, value) in model.parameters().flattened() where value.dtype == .float32 {
            parameters[key] = MLXRandom.normal(value.shape) * 0.3
        }
        for (key, value) in model.parameters().flattened() where key.hasSuffix(".global_scale") {
            parameters[key] = MLXArray.ones(value.shape)
        }
        for (key, value) in model.parameters().flattened()
        where key.hasSuffix("_proj.weight") && value.dtype == .uint32 {
            let prefix = String(key.dropLast(".weight".count))
            let (rows, packed) = (value.dim(1), value.dim(2))
            let dense = MLXRandom.normal([value.dim(0), rows, packed * 8]) * 0.3
            let (weight, scales, _) = MLX.quantized(
                dense, groupSize: 16, bits: 4, mode: .nvfp4)
            parameters[key] = weight
            parameters["\(prefix).scales"] = scales
        }
        if bfloat16 {
            let float32Suffixes = [
                ".query", "mlp.gate.weight", "e_score_correction_bias",
                "forget_gate_proj.weight", "message_gate_proj.weight", ".global_scale",
            ]
            for (key, value) in parameters
            where value.dtype == .float32 && !float32Suffixes.contains(where: key.hasSuffix) {
                parameters[key] = value.asType(.bfloat16)
            }
        }
        try model.update(
            parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)
        if bfloat16 {
            try model.prepare()
        }
        eval(model)
        return model
    }

    @Test("The parameter count holds every value the NVFP4 experts pack")
    func parameterCount() throws {
        let model = try Self.makeModel()
        let isExpertTensor = { (key: String) in
            [".weight", ".scales", ".global_scale"].contains { key.hasSuffix("_proj\($0)") }
                && key.contains(".experts.")
        }
        let dense = model.parameters().flattened().filter { !isExpertTensor($0.0) }
            .reduce(0) { $0 + $1.1.size }
        // Six layers of four experts: a 64 -> 2 x 32 gate-up and a 32 -> 64 down projection.
        #expect(model.numParameters() == dense + 6 * 4 * (64 * 2 * 32 + 32 * 64))
    }

    @Test("Pinned keys keep their positions in the reference distances")
    func pinnedDistances() {
        let masks = Inkling2DecodeMasks()
        let ring = masks.distance(keys: 7, queries: 1, ringIndex: 6, keep: 2, evicted: 10)
        #expect(ring.asArray(Int32.self) == [16, 15, 3, 2, 1, 0, 4])
        let prefill = masks.distance(keys: 6, queries: 2, ringIndex: nil, keep: 2, evicted: 3)
        #expect(prefill.asArray(Int32.self) == [7, 6, 2, 1, 0, -1, 8, 7, 3, 2, 1, 0])
    }

    @Test(
        "A pinned prefix reads the same through the ring and the rewind view",
        arguments: [false, true])
    func pinnedPrefix(bfloat16: Bool) throws {
        let model = try Self.makeModel(bfloat16: bfloat16)
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let capacity = try KVCacheConfiguration.Capacity(maxTokens: 12, preservedPrefixTokens: 4)
        func decode(rewind: Int?) throws -> [MLXArray] {
            let configuration = KVCacheConfiguration(
                capacity: capacity, rewind: try rewind.map { try .init(maxTokens: $0) })
            let cache = try model.newCache(parameters: .init(kvCache: configuration))
            try validateKVCacheCompatibility(cache, configuration: configuration)
            _ = model(tokens[0..., ..<5], cache: cache)
            return (5 ..< 30).map { position in
                let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
                eval(step)
                return step
            }
        }
        let ring = try decode(rewind: nil)
        let view = try decode(rewind: 8)
        let tolerance: Float = bfloat16 ? 0.1 : 1e-2
        for (position, (a, b)) in zip(5..., zip(ring, view)) {
            #expect(maxDifference(a, b) < tolerance, "position \(position)")
        }
    }

    /// Positions 18 ..< 24 through caches of 12 positions that pin `keep`: written at once by
    /// `write` after one-token steps up to 18, and decoded one token at a time.
    private static func cappedWrite(
        keep: Int, bfloat16: Bool, write: (Inkling2, MLXArray, [KVCache]) throws -> MLXArray
    ) throws -> (written: MLXArray, steps: [MLXArray]) {
        let model = try makeModel(bfloat16: bfloat16)
        let tokens = MLXArray((0 ..< 24).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let capacity = try KVCacheConfiguration.Capacity(
            maxTokens: 12, preservedPrefixTokens: keep)
        let parameters = GenerateParameters(kvCache: KVCacheConfiguration(capacity: capacity))
        func decode(_ cache: [KVCache], to end: Int) -> [MLXArray] {
            _ = model(tokens[0..., ..<5], cache: cache)
            return (5 ..< end).map { position in
                let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
                eval(step)
                return step
            }
        }
        let steps = decode(try model.newCache(parameters: parameters), to: 24)
        let cache = try model.newCache(parameters: parameters)
        _ = decode(cache, to: 18)
        return (try write(model, tokens[0..., 18...], cache), Array(steps[13...]))
    }

    @Test(
        "A write of several tokens past the capacity gives the logits of one-token steps",
        arguments: [(0, false), (4, false), (0, true), (4, true)])
    func cappedWrite(keep: Int, bfloat16: Bool) throws {
        let (written, steps) = try Self.cappedWrite(keep: keep, bfloat16: bfloat16) {
            model, tokens, cache in model(tokens, cache: cache)
        }
        let tolerance: Float = bfloat16 ? 0.1 : 1e-2
        for (index, step) in steps.enumerated() {
            #expect(
                maxDifference(written[0..., index ..< (index + 1)], step) < tolerance,
                "position \(18 + index)")
        }
    }

    @Test(
        "A verify round past the capacity gives the logits of one-token steps",
        arguments: [(0, false), (4, false), (0, true), (4, true)])
    func cappedRound(keep: Int, bfloat16: Bool) throws {
        let (written, steps) = try Self.cappedWrite(keep: keep, bfloat16: bfloat16) {
            model, tokens, cache in
            let storage = KVCacheStorage(cache, plan: .disabled)
            let round = try #require(storage.beginRound(maximumPositions: tokens.dim(1)))
            defer { storage.rollback(round) }
            #expect(round.caches.contains { ($0 as? CacheList)?[0] is RotatingStagedKVCache })
            let logits = model(tokens, cache: round.caches)
            eval(logits)
            return logits
        }
        let tolerance: Float = bfloat16 ? 0.1 : 1e-2
        for (index, step) in steps.enumerated() {
            #expect(
                maxDifference(written[0..., index ..< (index + 1)], step) < tolerance,
                "position \(18 + index)")
        }
    }

    @Test(
        "Cache schemes that compute attention leave the attention caches in full precision",
        arguments: ["varn4", "turbo8v4"])
    func attentionOwningKVScheme(scheme: String) throws {
        let model = try Self.makeModel()
        let prompt = LMInput(tokens: MLXArray((0 ..< 12).map { Int32(($0 * 7 + 3) % 48) }))
        func greedy(_ parameters: GenerateParameters) throws -> [Int] {
            var iterator = try TokenIterator(input: prompt, model: model, parameters: parameters)
            return Array(AnyIterator { iterator.next() })
        }
        let plain = try greedy(.init(maxTokens: 8, temperature: 0))
        #expect(try greedy(.init(maxTokens: 8, kvScheme: scheme, temperature: 0)) == plain)
    }

    @Test("Decoding through the caches matches the full-sequence forward")
    func incrementalDecoding() throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 21).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let full = model(tokens, cache: nil)
        #expect(full.shape == [1, 21, 48])

        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 8)
        // Prefill 5 tokens, then decode the rest one at a time past the window of 8.
        let prefill = model(tokens[0..., ..<5], cache: cache)
        // The tolerance allows for TF32 float32 matmuls; a wrong cache is off by far more.
        #expect(maxDifference(prefill, full[0..., ..<5]) < 1e-2)
        for position in 5 ..< 21 {
            let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
            #expect(
                maxDifference(step, full[0..., position ..< (position + 1)]) < 1e-2,
                "position \(position)")
        }
    }

    @Test("The bfloat16 decode kernels match the full-sequence forward")
    func bfloat16DecodeKernels() throws {
        let model = try Self.makeModel(bfloat16: true)
        let tokens = MLXArray((0 ..< 21).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let full = model(tokens, cache: nil)

        let cache = try model.newCache(parameters: nil)
        _ = model(tokens[0..., ..<5], cache: cache)
        var worst: Float = 0
        for position in 5 ..< 21 {
            let step = model(tokens[0..., position ..< (position + 1)], cache: cache)
            worst = max(worst, maxDifference(step, full[0..., position ..< (position + 1)]))
        }
        #expect(worst < 0.1)
    }

    @Test("Chunked prefill matches one prefill")
    func chunkedPrefill() throws {
        let model = try Self.makeModel()
        let tokens = MLXArray((0 ..< 30).map { Int32(($0 * 5 + 1) % 48) }).reshaped(1, -1)
        let whole = try model.prepare(
            LMInput(tokens: tokens), cache: model.newCache(parameters: nil), state: nil,
            prefill: .init())
        let chunked = try model.prepare(
            LMInput(tokens: tokens), cache: model.newCache(parameters: nil), state: nil,
            prefill: .init(stepSize: 7))
        guard case .logits(let a) = whole, case .logits(let b) = chunked else {
            Issue.record("prepare did not return logits")
            return
        }
        #expect(a.logits.shape == [1, 1, 48])
        #expect(maxDifference(a.logits, b.logits) < 1e-2)
    }

    @Test("A long prefill over a quantized cache matches short chunks through quantized matmuls")
    func quantizedCachePrefill() throws {
        let model = try Self.makeModel(bfloat16: true)
        let tokens = MLXArray((0 ..< 80).map { Int32(($0 * 5 + 1) % 48) }).reshaped(1, -1)
        func quantizedCache() throws -> [KVCache] {
            var cache = try model.newCache(parameters: nil)
            _ = model(tokens[0..., ..<8], cache: cache)
            maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 32)
            return cache
        }
        let long = try quantizedCache()
        #expect(long.contains { ($0 as! CacheList)[0] is QuantizedKVCacheProtocol })
        let whole = model(tokens[0..., 8...], cache: long)
        let short = try quantizedCache()
        let chunked = concatenated(
            [
                model(tokens[0..., 8 ..< 44], cache: short),
                model(tokens[0..., 44...], cache: short),
            ],
            axis: 1)
        #expect(whole.shape == [1, 72, 48])
        #expect(maxDifference(whole, chunked) < 0.1)
    }
}

// MARK: - Speculative decoding

/// Proposes the target's greedy continuation, wrong at every third draft, so rounds accept some
/// drafts and reject the rest.
private final class ScriptedDrafter: Module, MTPDrafterModel {
    let continuation: [Int]
    let promptLength: Int
    let requiresSharedTargetKV = false
    let requiresGreedySampling = true
    private var drafted = 0

    init(continuation: [Int], promptLength: Int) {
        self.continuation = continuation
        self.promptLength = promptLength
    }

    func validateCompatibility(with _: any LanguageModel) throws {}

    /// `queryOffset` is the position of `lastToken`, the continuation's token at
    /// `queryOffset - promptLength`.
    func draftBlock(
        target _: any LanguageModel, lastToken _: MLXArray, lastHidden _: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)], positionDeltas _: MLXArray?,
        queryOffset: Int, blockSize: Int, sampler _: any LogitSampler
    ) -> MLXArray {
        let drafts = (1 ..< blockSize).map { step -> Int32 in
            drafted += 1
            let index = min(queryOffset - promptLength + step, continuation.count - 1)
            let token = continuation[index]
            return Int32(drafted.isMultiple(of: 3) ? (token + 1) % 48 : token)
        }
        return MLXArray(drafts).reshaped(1, -1)
    }
}

@Suite("Inkling2 speculative decoding")
struct Inkling2SpeculativeDecodingTests {

    /// The tiny model of ``Inkling2ModelTests`` with a two-layer draft that reads its first
    /// prelude visit, its last core visit and its final hidden states.
    static let draftJSON = Inkling2ModelTests.tinyJSON.replacingOccurrences(
        of: "\"model_type\": \"inkling2_loop\",",
        with: """
            "model_type": "inkling2_loop",
            "mtp_config": {
              "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
              "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 32,
              "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "local_layer_ids": [0],
              "sliding_window_size": 4, "block_size": 4, "markov_rank": 8,
              "markov_head_type": "rnn_hidden", "target_layer_ids": [1, 5, 8]
            },
            """)

    private static func greedy(_ model: Inkling2, prompt: LMInput, count: Int) throws -> [Int] {
        var iterator = try TokenIterator(
            input: prompt, model: model, parameters: .init(maxTokens: count, temperature: 0))
        return Array(AnyIterator { iterator.next() })
    }

    private static var prompt: LMInput {
        LMInput(tokens: MLXArray((0 ..< 5).map { Int32(($0 * 7 + 3) % 48) }))
    }

    @Test("Rejected drafts rewind every cache to the greedy sequence, past the window")
    func rewindMatchesGreedy() throws {
        let model = try Inkling2ModelTests.makeModel()
        let expected = try Self.greedy(model, prompt: Self.prompt, count: 30)
        let drafter = ScriptedDrafter(continuation: expected, promptLength: 5)
        var iterator = try MTPSpeculativeTokenIterator(
            input: Self.prompt, mainModel: model, drafter: drafter,
            parameters: .init(maxTokens: 30, temperature: 0), blockSize: 4)
        let output = Array(AnyIterator { iterator.next() })

        // With TF32 the verify pass and one-token decode round differently, so a near tie in
        // this random model can pick another token. See MatmulPrecision.
        if !MatmulPrecision.isReducedFloat32 {
            #expect(output == expected)
        }
        #expect(output.count == expected.count)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.acceptedCount > 0 && iterator.acceptedCount < iterator.proposedCount)
    }

    @Test("The caches open a verify round of 64 positions")
    func wideRound() throws {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Inkling2ModelTests.tinyJSON.utf8))
        let storage = KVCacheStorage(
            try Inkling2(config).newCache(parameters: nil), plan: .disabled)
        let round = try #require(storage.beginRound(maximumPositions: 64))
        storage.rollback(round)
    }

    @Test("A saved prompt cache loads back with convolution states that a round can rewind")
    func savedCacheRound() throws {
        let model = try Inkling2ModelTests.makeModel()
        let tokens = MLXArray((0 ..< 6).map { Int32(($0 * 7 + 3) % 48) }).reshaped(1, -1)
        let cache = try model.newCache(parameters: nil)
        eval(model(tokens[0..., ..<5], cache: cache))
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try savePromptCache(url: url, cache: cache, metadata: [:])
        let (loaded, _) = try loadPromptCache(url: url)

        let convolution = try #require((loaded[0] as? CacheList)?[1] as? ConvolutionStatesCache)
        #expect(convolution.offset == 5 && convolution.maximumRewind == 64)
        let storage = KVCacheStorage(loaded, plan: .disabled)
        let round = try #require(storage.beginRound(maximumPositions: 8))
        storage.rollback(round)
        let next = model(tokens[0..., 5...], cache: loaded)
        #expect(maxDifference(next, model(tokens[0..., 5...], cache: cache)) < 1e-2)
    }

    @Test("The vision-language drafter registry creates the DSpark draft without registration")
    func registryCreatesDraft() async throws {
        let drafter = try await MTPDrafterTypeRegistry.visionLanguage.createModel(
            configuration: Data(Self.draftJSON.utf8), modelType: "inkling2_loop")
        #expect(drafter is Inkling2DSparkDraftModel)
        #expect(await MTPDrafterTypeRegistry.visionLanguage.contains("inkling2"))
        #expect(await !MTPDrafterTypeRegistry.shared.contains("inkling2_loop"))
    }

    @Test("The DSpark draft runs on the target's features and keeps greedy decoding")
    func draftKeepsGreedy() throws {
        let model = try Inkling2ModelTests.makeModel()
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.draftJSON.utf8))
        try configuration.validateModelConfiguration()
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(12)
        var parameters = [String: MLXArray]()
        for (key, value) in drafter.parameters().flattened() {
            parameters[key] = MLXRandom.normal(value.shape) * 0.3
        }
        try drafter.update(
            parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)
        try drafter.validateCompatibility(with: model)

        let expected = try Self.greedy(model, prompt: Self.prompt, count: 20)
        var iterator = try MTPSpeculativeTokenIterator(
            input: Self.prompt, mainModel: model, drafter: drafter,
            parameters: .init(maxTokens: 20, temperature: 0), blockSize: 4)
        let output = Array(AnyIterator { iterator.next() })

        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test("DSpark prompt prefill keeps the caller's chunking schedule")
    func draftPreservesChunkedPrefill() throws {
        final class ProgressLog: @unchecked Sendable {
            var processed = [Int]()
        }

        let model = try Inkling2ModelTests.makeModel()
        #expect(model.supportsChunkedPromptPrefill)
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.draftJSON.utf8))
        try configuration.validateModelConfiguration()
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(12)
        var parameters = [String: MLXArray]()
        for (key, value) in drafter.parameters().flattened() {
            parameters[key] = MLXRandom.normal(value.shape) * 0.3
        }
        try drafter.update(
            parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)
        try drafter.validateCompatibility(with: model)

        let prompt = LMInput(tokens: MLXArray((0 ..< 10).map { Int32(($0 * 7 + 3) % 48) }))
        let progressLog = ProgressLog()
        var generateParameters = GenerateParameters(maxTokens: 12, temperature: 0)
        generateParameters.prefill = PrefillParameters(
            stepSize: 4, chunking: .balanced,
            progress: { processed, _ in progressLog.processed.append(processed) })

        var plainIterator = try TokenIterator(
            input: prompt, model: model, parameters: generateParameters)
        let expected = Array(AnyIterator { plainIterator.next() })

        progressLog.processed.removeAll()
        var iterator = try MTPSpeculativeTokenIterator(
            input: prompt, mainModel: model, drafter: drafter,
            parameters: generateParameters, blockSize: 4)
        let output = Array(AnyIterator { iterator.next() })

        #expect(progressLog.processed == [3, 6, 9, 10])
        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test("The DSpark draft speculates at temperature 1")
    func draftSamples() throws {
        let model = try Inkling2ModelTests.makeModel()
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.draftJSON.utf8))
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(12)
        var parameters = [String: MLXArray]()
        for (key, value) in drafter.parameters().flattened() {
            parameters[key] = MLXRandom.normal(value.shape) * 0.3
        }
        try drafter.update(
            parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)

        var iterator = try MTPSpeculativeTokenIterator(
            input: Self.prompt, mainModel: model, drafter: drafter,
            parameters: .init(maxTokens: 20, temperature: 1, seed: 5), blockSize: 4)
        let output = Array(AnyIterator { iterator.next() })

        #expect(output.count == 20)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test("Folding hidden_out into the quantized head keeps the logit correction")
    func foldedHead() throws {
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.draftJSON.utf8))
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(13)
        let head = MLXRandom.normal([50, 64]) * 0.3
        let (weight, scales, biases) = MLX.quantized(head, groupSize: 64, bits: 4)
        let projection = MLXRandom.normal([64, 8]) * 0.3
        let bias = MLXRandom.normal([64]) * 0.3
        let checkpoint = try drafter.prepareCheckpoint(
            ModelCheckpoint(
                weights: [
                    "lm_head.weight": weight, "lm_head.scales": scales,
                    "lm_head.biases": biases!, "markov_head.hidden_out.weight": projection,
                    "markov_head.hidden_out.bias": bias,
                ],
                perLayerQuantization: .init(
                    quantization: .init(groupSize: 64, bits: 4), perLayerQuantization: [:])))

        let latent = MLXRandom.normal([3, 8])
        let dense = dequantized(weight, scales: scales, biases: biases, groupSize: 64, bits: 4)
        let expected = matmul(matmul(latent, projection.T) + bias, dense.T)
        let folded = try #require(checkpoint.weights["markov_head.fold.weight"])
        let foldedBias = try #require(checkpoint.weights["markov_head.fold.bias"])
        let actual = matmul(latent, folded.asType(.float32).T) + foldedBias.asType(.float32)
        #expect(maxDifference(actual, expected) < 5e-2)
        #expect(checkpoint.weights["lm_head.weight"] == nil, "the head stays the target's")
    }

    @Test("The draft layers load in 8 bits and the norms stay as they are")
    func quantizedDraftLayers() throws {
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self, from: Data(Self.draftJSON.utf8))
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(14)
        let projection = MLXRandom.normal([64, 64]) * 0.3
        let norm = MLXRandom.normal([64])
        let checkpoint = try drafter.prepareCheckpoint(
            ModelCheckpoint(weights: [
                "lm_head.weight": MLXRandom.normal([50, 64]),
                "markov_head.hidden_out.weight": MLXRandom.normal([64, 8]),
                "markov_head.hidden_out.bias": MLXRandom.normal([64]),
                "layers.0.self_attn.q_proj.weight": projection,
                "layers.0.input_layernorm.weight": norm,
            ]))

        let weights = checkpoint.weights
        let scales = try #require(weights["layers.0.self_attn.q_proj.scales"])
        let restored = dequantized(
            weights["layers.0.self_attn.q_proj.weight"]!, scales: scales,
            biases: weights["layers.0.self_attn.q_proj.biases"], groupSize: 64, bits: 8)
        #expect(maxDifference(restored, projection) < 1e-2)
        #expect(
            checkpoint.perLayerQuantization?.quantization(layer: "layers.0.self_attn.q_proj")?
                .bits == 8)
        #expect(weights["layers.0.input_layernorm.weight"].map { maxDifference($0, norm) } == 0)
        #expect(weights["layers.0.input_layernorm.scales"] == nil)
    }
}

// MARK: - Stream protocol

private final class InklingTestTokenizer: Tokenizer, @unchecked Sendable {
    static let controls = [
        "<|message_model|>": 200_001, "<|content_text|>": 200_004,
        "<|content_model_end_sampling|>": 200_006, "<|content_thinking|>": 200_008,
        "<|end_message|>": 200_010, "<|content_invoke_tool_json|>": 200_049,
    ]
    private let holdsTextUntilFinish: Bool
    private var nextID = 1
    private var textToID = InklingTestTokenizer.controls
    private var idToText = Dictionary(
        uniqueKeysWithValues: InklingTestTokenizer.controls.map { ($1, $0) })

    init(holdsTextUntilFinish: Bool = false) {
        self.holdsTextUntilFinish = holdsTextUntilFinish
    }

    func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        holdsTextUntilFinish
            ? HoldingDetokenizer(tokenizer: self) : NaiveStreamingDetokenizer(tokenizer: self)
    }

    func id(_ text: String) -> Int {
        if let id = textToID[text] { return id }
        let id = nextID
        nextID += 1
        textToID[text] = id
        idToText[id] = text
        return id
    }

    func ids(_ pieces: String...) -> [Int] { pieces.map(id) }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [id(text)] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { idToText[$0] }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { textToID[token] }
    func convertIdToToken(_ id: Int) -> String? { idToText[id] }
    var bosToken: String? { nil }
    var eosToken: String? { "<|content_model_end_sampling|>" }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Releases nothing until `finish()`, as a detokenizer may for a context-dependent suffix.
private struct HoldingDetokenizer: StreamingDetokenizer {
    let tokenizer: any Tokenizer
    var tokens = [Int]()

    mutating func append(token: Int) { tokens.append(token) }
    mutating func next() -> String? { nil }
    mutating func finish() -> String? {
        defer { tokens.removeAll() }
        return tokens.isEmpty ? nil : tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
    }
}

@Suite("Inkling2 stream protocol")
struct Inkling2StreamProtocolTests {

    private func events(
        _ tokenizer: InklingTestTokenizer, _ tokens: [Int],
        tools: [[String: any Sendable]]? = nil
    ) throws -> [TokenStreamEvent] {
        var decoder = try #require(
            ToolCallFormat.inkling.makeProtocolTokenStreamDecoder(
                tokenizer: tokenizer, tools: tools, stopStrings: []))
        var events = [TokenStreamEvent]()
        for token in tokens {
            _ = decoder.push(token) {
                events.append($0)
                return true
            }
        }
        _ = decoder.finish {
            events.append($0)
            return true
        }
        return events
    }

    private func text(_ events: [TokenStreamEvent]) -> (reasoning: String, response: String) {
        (
            events.compactMap { if case .reasoning(let t) = $0 { t } else { nil } }.joined(),
            events.compactMap { if case .response(let t) = $0 { t } else { nil } }.joined()
        )
    }

    private static let weatherTool: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "parameters": [
                "type": "object",
                "properties": ["city": ["type": "string"] as [String: any Sendable]],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    @Test("Thinking and text frames become reasoning and response without markers")
    func reasoningAndResponse() throws {
        let tokenizer = InklingTestTokenizer()
        let tokens = tokenizer.ids(
            "<|message_model|>", "<|content_thinking|>", "Plan", " it.", "<|end_message|>",
            "<|message_model|>", "<|content_text|>", "Hello", " there.", "<|end_message|>",
            "<|content_model_end_sampling|>")
        let events = try events(tokenizer, tokens)
        let (reasoning, response) = text(events)
        #expect(reasoning == "Plan it.")
        #expect(response == "Hello there.")
        #expect(!events.contains { if case .protocolError = $0 { true } else { false } })
    }

    @Test("Generation that stops inside a frame flushes the text the detokenizer holds")
    func unfinishedFramesFlush() throws {
        let tokenizer = InklingTestTokenizer(holdsTextUntilFinish: true)
        let thinking = try events(
            tokenizer,
            tokenizer.ids("<|message_model|>", "<|content_thinking|>", "Plan", " it."))
        #expect(text(thinking).reasoning == "Plan it.")
        let answer = try events(
            tokenizer,
            tokenizer.ids(
                "<|message_model|>", "<|content_thinking|>", "Plan.", "<|end_message|>",
                "<|message_model|>", "<|content_text|>", "Hello", " there"))
        #expect(text(answer).reasoning == "Plan.")
        #expect(text(answer).response == "Hello there")
        let continued = try events(tokenizer, tokenizer.ids("and", " more"))
        #expect(text(continued).response == "and more")
        for events in [thinking, answer, continued] {
            #expect(
                !events.contains {
                    switch $0 {
                    case .protocolError, .rejectedToolCall: true
                    default: false
                    }
                })
        }
    }

    @Test("A tool frame becomes a tool call")
    func toolCall() throws {
        let tokenizer = InklingTestTokenizer()
        let tokens = tokenizer.ids(
            "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
            #"{"name":"get_weather","args":{"city":"Rome"}}"#, "<|end_message|>",
            "<|content_model_end_sampling|>")
        let events = try events(tokenizer, tokens, tools: [Self.weatherTool])
        let calls = events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }
        #expect(calls.count == 1)
        #expect(calls.first?.function.name == "get_weather")
        #expect(calls.first?.function.arguments["city"] == .string("Rome"))
        #expect(text(events).response.isEmpty)
    }

    @Test("Undeclared, malformed and unfinished tool frames are rejected")
    func rejectedToolCalls() throws {
        let tokenizer = InklingTestTokenizer()
        func rejection(_ tokens: [Int]) throws -> RejectedToolCall.Reason? {
            try events(tokenizer, tokens, tools: [Self.weatherTool]).compactMap {
                if case .rejectedToolCall(let r) = $0 { r.reason } else { nil }
            }.first
        }
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "rm", "<|content_invoke_tool_json|>",
                    #"{"name":"rm","args":{}}"#, "<|end_message|>")) == .undeclaredTool)
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
                    #"{"name": "#, "<|end_message|>")) == .malformedSyntax)
        #expect(
            try rejection(
                tokenizer.ids(
                    "<|message_model|>", "get_weather", "<|content_invoke_tool_json|>",
                    #"{"name":"get_weather","#)) == .incompleteOutput)
    }

    /// A budget cut must force the frame boundary and nothing else: the model opens its own
    /// answer frame, and `<|end_message|>` does not end the turn.
    @Test("A thinking budget closes only the thinking frame")
    func budgetTransitionClosesTheFrame() throws {
        let config = try JSONDecoder().decode(
            Inkling2Configuration.self, from: Data(Inkling2ModelTests.tinyJSON.utf8))
        #expect(Inkling2(config).reasoningConfig == InklingReasoningProtocol.inkling2)

        let tokenizer = InklingTestTokenizer()
        let plan = try ThinkingBudgetPlan(
            configuration: ThinkingBudgetConfiguration(maximumTokenCount: 8),
            reasoning: InklingReasoningProtocol.inkling2,
            tokenizer: tokenizer)
        #expect(plan.forcedTransitionTokenIDs == tokenizer.ids("<|end_message|>"))
        let decoder = try #require(
            ToolCallFormat.inkling.makeProtocolTokenStreamDecoder(
                tokenizer: tokenizer, tools: nil, stopStrings: []))
        #expect(!decoder.additionalStopTokenIDs.contains(tokenizer.id("<|end_message|>")))
    }

    /// A continued final message ends the prompt inside its text frame, so the model writes
    /// the rest of the text before any frame marker.
    @Test("A continued text frame streams as response")
    func continuedTextFrame() throws {
        let tokenizer = InklingTestTokenizer()
        let continued = try events(
            tokenizer,
            tokenizer.ids(
                "    return a", "\n}", "<|end_message|>", "<|content_model_end_sampling|>"))
        #expect(text(continued).response == "    return a\n}")
        #expect(text(continued).reasoning.isEmpty)
        #expect(!continued.contains { if case .protocolError = $0 { true } else { false } })

        let closed = try events(
            tokenizer, tokenizer.ids("<|end_message|>", "<|content_model_end_sampling|>"))
        #expect(!closed.contains { if case .protocolError = $0 { true } else { false } })
    }

    @Test("The text parser reads a tool frame")
    func textParser() {
        let call = InklingToolCallParser().parse(
            content: #"<|content_invoke_tool_json|>{"name":"f","args":{"n":2}}<|end_message|>"#,
            tools: nil)
        #expect(call?.function.name == "f")
        #expect(call?.function.arguments["n"] == .int(2))
    }
}

// MARK: - Checkpoint

@Suite("Inkling2 checkpoint")
struct Inkling2CheckpointTests {

    /// One tensor per rename, with the name the reference gives it.
    @Test(
        "Thinking Machines' tensor names convert as in the reference",
        arguments: [
            (
                "model.llm.attn_res.attn_queries.0",
                "model.language_model.layers.1.attention_input.query"
            ),
            ("model.llm.attn_res.mlp_queries.0", "model.language_model.layers.0.mlp_input.query"),
            ("model.llm.attn_res.output_query", "model.language_model.final_input.query"),
            ("model.llm.embed.weight", "model.language_model.embed_tokens.weight"),
            ("model.llm.unembed.weight", "lm_head.weight"),
            (
                "model.llm.layers.0.attn.attn_sink_proj.weight",
                "model.language_model.layers.0.self_attn.sink_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.gate_attn.weight",
                "model.language_model.layers.0.self_attn.gate_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.k_sconv.weight",
                "model.language_model.layers.0.self_attn.k_sconv.conv1d.weight"
            ),
            (
                "model.llm.layers.0.attn.wk_dv.weight",
                "model.language_model.layers.0.self_attn.k_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.wo_ud.weight",
                "model.language_model.layers.0.self_attn.o_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.wq_du.weight",
                "model.language_model.layers.0.self_attn.q_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.wr_du.weight",
                "model.language_model.layers.0.self_attn.r_proj.weight"
            ),
            (
                "model.llm.layers.0.attn.wv_dv.weight",
                "model.language_model.layers.0.self_attn.v_proj.weight"
            ),
            (
                "model.llm.layers.0.attn_norm.weight",
                "model.language_model.layers.0.input_layernorm.weight"
            ),
            (
                "model.llm.layers.0.attn_sconv.weight",
                "model.language_model.layers.0.post_attention_convolution.conv1d.weight"
            ),
            (
                "model.llm.layers.0.mlp.gate.bias",
                "model.language_model.layers.0.mlp.gate.e_score_correction_bias"
            ),
            (
                "model.llm.layers.0.mlp_norm.weight",
                "model.language_model.layers.0.post_attention_layernorm.weight"
            ),
            (
                "model.llm.layers.0.mlp_sconv.weight",
                "model.language_model.layers.0.post_mlp_convolution.conv1d.weight"
            ),
            (
                "model.llm.layers.10.controllers.attn.down_weight",
                "model.language_model.layers.10.q_message_gate.down_proj.weight"
            ),
            (
                "model.llm.layers.10.controllers.attn.gain_weight",
                "model.language_model.layers.10.q_message_gate.message_gate_proj.weight"
            ),
            (
                "model.llm.layers.10.controllers.k.forget_weight",
                "model.language_model.layers.10.k_message_gate.forget_gate_proj.weight"
            ),
            (
                "model.llm.layers.11.attn.k_sconv.static_w",
                "model.language_model.layers.11.self_attn.k_sconv.static_weight"
            ),
            (
                "model.llm.layers.11.attn.k_sconv.weight_proj",
                "model.language_model.layers.11.self_attn.k_sconv.weight_proj.weight"
            ),
            (
                "model.llm.layers.11.k_input_norm.weight",
                "model.language_model.layers.11.k_input_layernorm.weight"
            ),
            (
                "model.llm.layers.0.mlp.experts.w13_weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj.weight"
            ),
            (
                "model.llm.layers.0.mlp.experts.w13_weight_scale",
                "model.language_model.layers.0.mlp.experts.gate_up_proj.scales"
            ),
            (
                "model.llm.layers.0.mlp.experts.w2_weight_amax",
                "model.language_model.layers.0.mlp.experts.down_proj.amax"
            ),
            (
                "model.visual.backbone.embeddings.position_embedding",
                "model.vision_tower.embeddings.position_embedding.weight"
            ),
            (
                "model.visual.backbone.layers.0.ln_1.bias",
                "model.vision_tower.layers.0.layernorm_before.bias"
            ),
            (
                "model.visual.backbone.layers.0.ln_2.bias",
                "model.vision_tower.layers.0.layernorm_after.bias"
            ),
            ("model.visual.backbone.layers.0.ls_1.gamma", "model.vision_tower.layers.0.lambda_1"),
            (
                "model.visual.backbone.layers.0.mlp.c_fc.bias",
                "model.vision_tower.layers.0.mlp.fc1.bias"
            ),
            (
                "model.visual.backbone.layers.0.mlp.c_proj.bias",
                "model.vision_tower.layers.0.mlp.fc2.bias"
            ),
            ("model.visual.backbone.ln_pre.bias", "model.vision_tower.pre_layernorm.bias"),
            ("model.visual.proj_in.weight", "model.vision_tower.merger.linear_1.weight"),
            ("model.visual.proj_out.weight", "model.vision_tower.merger.linear_2.weight"),
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.layers.0.self_attn.q_proj.weight"
            ),
        ])
    func names(original: String, converted: String) {
        #expect(Inkling2Checkpoint.convertedName(original) == converted)
    }

    @Test("Thinking Machines' tensors take the converted layout and dtypes")
    func values() throws {
        let conv = MLXArray(0 ..< 8).reshaped(2, 1, 4).asType(.bfloat16)
        let packed = MLXArray((0 ..< 16).map { UInt8($0) }).reshaped(1, 2, 8)
        let queries = MLXArray((0 ..< 4).map { Float($0) }).reshaped(4, 1)
        let kvQueries = MLXArray((10 ..< 14).map { Float($0) }).reshaped(4, 1)
        let checkpoint = try Inkling2Checkpoint.convertingOriginalLayout(
            ModelCheckpoint(weights: [
                "model.llm.layers.0.mlp_sconv.weight": conv,
                "model.llm.layers.0.mlp.gate.weight": MLXArray.ones([2, 2], dtype: .bfloat16),
                "model.llm.layers.0.mlp.experts.w2_weight": packed,
                "model.llm.layers.0.mlp.experts.w2_weight_amax": MLXArray([Float(2), 4]),
                "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": MLXArray(
                    [Float(448)]),
                "model.llm.middle_cycle_cross_pass_queries": queries,
                "model.llm.middle_cycle_cross_pass_kv_queries": kvQueries,
            ]))
        let weights = checkpoint.weights
        let prefix = "model.language_model.layers.0"

        let convolution = try #require(weights["\(prefix).post_mlp_convolution.conv1d.weight"])
        #expect(convolution.shape == [2, 4, 1])
        #expect(convolution.asArray(Float.self) == conv.asArray(Float.self))
        #expect(weights["\(prefix).mlp.gate.weight"]?.dtype == .float32)

        let expert = try #require(weights["\(prefix).mlp.experts.down_proj.weight"])
        #expect(expert.dtype == .uint32 && expert.shape == [1, 2, 2])
        let scale = try #require(weights["\(prefix).mlp.experts.down_proj.global_scale"])
        #expect(scale.asArray(Float.self) == [12, 24])
        #expect(!weights.keys.contains { $0.hasSuffix(".amax") || $0.hasSuffix("denominator") })

        // [query, mlp] and [key, value] per looped layer become [query, key, value, mlp].
        let message = try #require(weights["model.language_model.message_input.query"])
        #expect(message.shape == [2, 4, 1])
        #expect(message.asArray(Float.self) == [0, 10, 11, 1, 2, 12, 13, 3])
    }

    @Test("A converted checkpoint passes through unchanged")
    func convertedPassesThrough() throws {
        let model = try Inkling2ModelTests.makeModel()
        let weights = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map { ("model.\($0)", $1) })
        let checkpoint = try Inkling2Checkpoint.convertingOriginalLayout(
            ModelCheckpoint(weights: weights))
        #expect(Set(checkpoint.weights.keys) == Set(weights.keys))
        for (name, value) in weights {
            #expect(checkpoint.weights[name] === value, "\(name)")
        }
    }

    @Test("The drafter folds the head of Thinking Machines' layout")
    func drafterReadsOriginalHead() throws {
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self,
            from: Data(Inkling2SpeculativeDecodingTests.draftJSON.utf8))
        let drafter = Inkling2DSparkDraftModel(configuration)
        let checkpoint = try drafter.prepareCheckpoint(
            ModelCheckpoint(weights: [
                "model.llm.unembed.weight": MLXArray.ones([50, 64]),
                "markov_head.hidden_out.weight": MLXArray.ones([64, 8]),
                "markov_head.hidden_out.bias": MLXArray.zeros([64]),
            ]))
        #expect(checkpoint.weights["markov_head.fold.weight"]?.shape == [50, 8])
        #expect(checkpoint.weights["model.llm.unembed.weight"] == nil)
    }

    // MARK: oQ layout

    /// The layers, local layers, loop and vision depth of Inkling 2 Mini, at small dimensions.
    static let oqJSON = """
        {
          "model_type": "inkling2_loop",
          "text_config": {
            "hidden_size": 64, "num_hidden_layers": 24, "vocab_size": 50,
            "unpadded_vocab_size": 48, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 32, "sliding_window_size": 8,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "d_rel": 8, "rel_extent": 16, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0,
            "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 6, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "intermediate_size": 64, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 2.0, "final_logit_softcapping": 30.0,
            "loop_config": {
              "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 8,
              "is_varloop": false
            }
          },
          "vision_config": {
            "native_patch_size": 2, "adapter_merge_size": 2, "projection_hidden_dim": 64,
            "hidden_size": 32, "num_hidden_layers": 23, "num_attention_heads": 2,
            "posemb_grid_size": 4
          }
        }
        """

    static func oqConfiguration() throws -> Inkling2Configuration {
        try JSONDecoder().decode(Inkling2Configuration.self, from: Data(oqJSON.utf8))
    }

    /// The tensors of `mlx-community/Inkling-2-Mini-oQ4e-mtp`, with the names of its
    /// `model.safetensors.index.json` and its shapes at the dimensions of `oqJSON`: the experts
    /// of layers 0-19 are NVFP4, those of layers 20-23 affine 4-bit, the other projections, the
    /// embedding and the head affine 8-bit.
    static func oqTensors(_ config: Inkling2Configuration) -> [String: MLXArray] {
        let c = config.textConfiguration
        let d = c.hiddenSize
        let k = c.convolutionKernelSize
        var tensors = [String: MLXArray]()
        func tensor(_ name: String, _ shape: [Int], _ dtype: DType = .bfloat16) {
            tensors[name] = MLXArray.zeros(shape, dtype: dtype)
        }
        func affine(_ path: String, _ rows: [Int], inputs: Int, bits: Int) {
            tensor("\(path).weight", rows + [inputs * bits / 32], .uint32)
            tensor("\(path).scales", rows + [inputs / 64])
            tensor("\(path).biases", rows + [inputs / 64])
        }
        func nvfp4(_ path: String, _ rows: [Int], inputs: Int) {
            tensor("\(path).weight", rows + [inputs / 8], .uint32)
            tensor("\(path).scales", rows + [inputs / 16], .uint8)
            tensor("\(path).global_scale", [rows[0]], .float32)
        }

        affine("lm_head", [c.vocabularySize], inputs: d, bits: 8)
        affine("model.embed", [c.vocabularySize], inputs: d, bits: 8)
        tensor("model.embed_norm.weight", [d])
        tensor("model.norm.weight", [d])
        tensor("model.final_input.query", [1, d], .float32)
        for layer in 0 ..< c.hiddenLayers {
            let p = "model.layers.\(layer)."
            let sliding = c.isSliding(layer)
            let heads = sliding ? c.slidingAttentionHeads : c.attentionHeads
            let kvHeads = sliding ? c.slidingKVHeads : c.kvHeads
            let headDim = sliding ? c.slidingHeadDim : c.headDim
            let (q, kv, r) = (heads * headDim, kvHeads * headDim, heads * c.relativeDim)
            if sliding {
                affine(p + "attn.in_proj", [2 * q + 2 * kv + r + heads], inputs: d, bits: 8)
                tensor(p + "attn.k_conv", [kv, k])
                tensor(p + "attn.v_conv", [kv, k])
                tensor(p + "attn_norm.weight", [d])
            } else {
                affine(p + "attn.q_proj", [2 * q + r + heads], inputs: d, bits: 8)
                for n in ["k", "v"] {
                    affine(p + "attn.\(n)_proj", [kv + kvHeads * k], inputs: d, bits: 8)
                    tensor(p + "attn.\(n)_static", [k, kv])
                }
                for n in ["q", "k", "v"] { tensor(p + "\(n)_input_norm.weight", [d]) }
            }
            affine(p + "attn.o_proj", [d], inputs: q, bits: 8)
            tensor(p + "attn.q_scale", [heads, headDim])
            tensor(p + "attn.r_scale", [heads, c.relativeDim])
            tensor(
                p + "attn.rel_proj", [c.relativeDim, sliding ? c.slidingWindow : c.relativeExtent])
            tensor(p + "attn_conv", [d, k])
            tensor(p + "mlp_conv", [d, k])
            if layer > 0 { tensor(p + "attn_input.query", [sliding ? 1 : 3, d], .float32) }
            tensor(p + "mlp_input.query", [1, d], .float32)
            tensor(p + "mlp_norm.weight", [d])
            tensor(p + "mlp.router_weight", [c.experts, d], .float32)
            tensor(p + "mlp.router_bias", [c.experts], .float32)
            let hidden = c.intermediateSize
            if layer < 20 {
                nvfp4(p + "mlp.experts.w13", [c.experts, 2 * hidden], inputs: d)
                nvfp4(p + "mlp.experts.w2", [c.experts, d], inputs: hidden)
            } else {
                affine(p + "mlp.experts.w13", [c.experts, 2 * hidden], inputs: d, bits: 4)
                affine(p + "mlp.experts.w2", [c.experts, d], inputs: hidden, bits: 4)
            }
            if let loop = c.loop, loop.core.contains(layer) {
                tensor(p + "loop_down", [4, 2, d, loop.gateRank], .float32)
                tensor(p + "loop_gain_forget", [4, loop.gateRank, 2 * d], .float32)
                tensor(p + "loop_message.query", [4, d], .float32)
            }
        }

        let v = config.visionConfiguration!
        let (h, b) = (v.hiddenSize, "vision_tower.backbone.")
        tensor(b + "embeddings.class_embedding", [h])
        tensor(b + "embeddings.cls_position_embedding", [h])
        tensor(b + "embeddings.patch_embedding.weight", [h, 3 * v.patchSize * v.patchSize])
        tensor(b + "embeddings.position_embedding", [v.positionGridSize * v.positionGridSize, h])
        tensor(b + "ln_pre.weight", [h])
        tensor(b + "ln_pre.bias", [h])
        for layer in 0 ..< v.hiddenLayers {
            let p = "\(b)layers.\(layer)."
            for n in ["ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias", "ls_1.gamma"]
                + ["ls_2.gamma", "mlp.c_proj.bias"]
            {
                tensor(p + n, [h])
            }
            for n in ["q", "k", "v", "out"] {
                tensor(p + "self_attn.\(n)_proj.weight", [h, h])
                tensor(p + "self_attn.\(n)_proj.bias", [h])
            }
            tensor(p + "mlp.c_fc.weight", [4 * h, h])
            tensor(p + "mlp.c_fc.bias", [4 * h])
            tensor(p + "mlp.c_proj.weight", [h, 4 * h])
        }
        let merged = v.mergeSize * v.mergeSize * h
        tensor("vision_tower.proj_in.weight", [v.projectionHiddenSize, merged])
        tensor("vision_tower.proj_out.weight", [d, v.projectionHiddenSize])
        return tensors
    }

    /// The `quantization` of the checkpoint's `config.json`, keyed by the oQ layer names.
    static func oqQuantization(_ c: Inkling2TextConfiguration) throws
        -> BaseConfiguration.PerLayerQuantization?
    {
        let affine8: [String: Any] = ["group_size": 64, "bits": 8, "mode": "affine"]
        let nvfp4: [String: Any] = ["group_size": 16, "bits": 4, "mode": "nvfp4"]
        var settings: [String: Any] = [
            "group_size": 64, "bits": 4, "mode": "affine", "model.embed": affine8,
            "lm_head": affine8,
        ]
        for layer in 0 ..< c.hiddenLayers {
            let p = "model.layers.\(layer)."
            for projection in c.isSliding(layer) ? ["in_proj"] : ["q_proj", "k_proj", "v_proj"] {
                settings[p + "attn.\(projection)"] = affine8
            }
            settings[p + "attn.o_proj"] = affine8
            if layer < 20 {
                settings[p + "mlp.experts.w13"] = nvfp4
                settings[p + "mlp.experts.w2"] = nvfp4
            }
        }
        let data = try JSONSerialization.data(
            withJSONObject: ["model_type": "inkling2_loop", "quantization": settings])
        return try JSONDecoder().decode(BaseConfiguration.self, from: data).perLayerQuantization
    }

    @Test("Every tensor of Inkling-2-Mini-oQ4e-mtp loads into the model at its precision")
    func oqCheckpointLoads() throws {
        let config = try Self.oqConfiguration()
        let tensors = Self.oqTensors(config)
        #expect(tensors.count == 1098)
        let model = Inkling2(config)
        let checkpoint = try model.prepareCheckpoint(
            ModelCheckpoint(
                weights: tensors,
                perLayerQuantization: try #require(
                    try Self.oqQuantization(config.textConfiguration))))
        // Strict: every parameter is set, none is left over and every shape matches.
        try applyCheckpoint(checkpoint, to: model)

        let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
        let layer0 = "language_model.layers.0.self_attn."
        let layer5 = "language_model.layers.5.self_attn."
        for path in [
            "\(layer0)q_proj", "\(layer0)k_proj", "\(layer0)sink_proj", "\(layer5)gate_proj",
            "\(layer5)k_proj", "\(layer5)k_sconv.weight_proj", "\(layer5)o_proj", "lm_head",
        ] {
            #expect((modules[path] as? QuantizedLinear)?.bits == 8, "\(path)")
        }
        #expect((modules["language_model.embed_tokens"] as? QuantizedEmbedding)?.bits == 8)
    }

    @Test("Fused oQ projections split into rows that concatenate back to the fused tensors")
    func oqSplitValues() throws {
        let c = try Self.oqConfiguration().textConfiguration
        let d = c.hiddenSize
        let rows = 2 * 64 + 2 * 32 + 16 + 2
        let (weight, scales, optionalBiases) = MLX.quantized(
            MLXRandom.normal([rows, d]), groupSize: 64, bits: 8)
        let rank = 8
        let down = (0 ..< 4).map { _ in MLXRandom.normal([rank, 2 * d]) }
        let gain = (0 ..< 4).map { _ in MLXRandom.normal([d, rank]) }
        let forget = (0 ..< 4).map { _ in MLXRandom.normal([d, rank]) }
        // The oQ layout of the controllers of each of q, k, v and mlp.
        let loopDown = stacked(down.map { $0.reshaped(rank, 2, d).transposed(1, 2, 0) })
        let loopGainForget = stacked(
            zip(gain, forget).map { concatenated([$0.transposed(), $1.transposed()], axis: 1) })

        let biases = try #require(optionalBiases)
        let weights = try Inkling2Checkpoint.convertingOQLayout(
            ModelCheckpoint(weights: [
                "model.layers.0.attn.in_proj.weight": weight,
                "model.layers.0.attn.in_proj.scales": scales,
                "model.layers.0.attn.in_proj.biases": biases,
                "model.layers.6.loop_down": loopDown,
                "model.layers.6.loop_gain_forget": loopGainForget,
            ]), configuration: c
        ).weights

        let attention = "model.language_model.layers.0.self_attn."
        let parts = ["q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj"]
        #expect(weights["\(attention)q_proj.weight"]?.shape == [64, 16])
        #expect(weights["\(attention)sink_proj.scales"]?.shape == [2, 1])
        for (name, fused) in [("weight", weight), ("scales", scales), ("biases", biases)] {
            let split = try parts.map { try #require(weights["\(attention)\($0).\(name)"]) }
            #expect(arrayEqual(concatenated(split), fused).item(Bool.self), "\(name)")
        }

        let gates = "model.language_model.layers.6."
        for (i, gate) in ["q", "k", "v", "mlp"].enumerated() {
            let path = "\(gates)\(gate)_message_gate."
            let downProj = try #require(weights["\(path)down_proj.weight"])
            #expect(downProj.dtype == .bfloat16)
            #expect(arrayEqual(downProj, down[i].asType(.bfloat16)).item(Bool.self), "\(gate)")
            let gainProj = try #require(weights["\(path)message_gate_proj.weight"])
            let forgetProj = try #require(weights["\(path)forget_gate_proj.weight"])
            #expect(arrayEqual(gainProj, gain[i]).item(Bool.self), "\(gate)")
            #expect(arrayEqual(forgetProj, forget[i]).item(Bool.self), "\(gate)")
        }
    }

    @Test("Layer settings of a fused oQ projection apply to its parts, without the model scope")
    func oqLayerSettings() throws {
        let config = try Self.oqConfiguration()
        let model = Inkling2(config)
        let eight = BaseConfiguration.QuantizationOption.quantize(.init(groupSize: 64, bits: 8))
        func settings(_ weights: [String: MLXArray], _ layers: [String]) throws -> Set<String> {
            let checkpoint = try model.prepareCheckpoint(
                ModelCheckpoint(
                    weights: weights,
                    perLayerQuantization: .init(
                        quantization: .init(groupSize: 64, bits: 4),
                        perLayerQuantization: Dictionary(
                            uniqueKeysWithValues: layers.map { ($0, eight) }))))
            return try Set(#require(checkpoint.perLayerQuantization).perLayerQuantization.keys)
        }

        let oq = try settings(
            ["model.layers.0.attn.in_proj.weight": MLXArray.zeros([210, 16], dtype: .uint32)],
            ["model.layers.0.attn.in_proj", "model.layers.5.attn.k_proj", "model.embed", "lm_head"])
        let attention = "language_model.layers.0.self_attn."
        #expect(
            oq
                == Set(
                    ["q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj"].map {
                        attention + $0
                    } + [
                        "language_model.layers.5.self_attn.k_proj",
                        "language_model.layers.5.self_attn.k_sconv.weight_proj",
                        "language_model.embed_tokens", "lm_head",
                    ]))

        // The scope also leaves the settings of mlx-vlm's layout, as in Inkling-2-Mini-OptiQ-4bit.
        let converted = try settings(
            ["model.language_model.norm.weight": MLXArray.zeros([64])],
            ["model.language_model.layers.0.self_attn.q_proj", "lm_head"])
        #expect(converted == ["language_model.layers.0.self_attn.q_proj", "lm_head"])
    }
}

// MARK: - Processor

@Suite("Inkling2 processor")
struct Inkling2ProcessorTests {

    @Test("Images are padded to whole blocks and patchified block by block")
    func patches() throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: InklingTestTokenizer())
        let image = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 50, height: 30))
        let (patches, grid) = try processor.preprocess(image: image, processing: nil)
        // ceil(30 / 40) x ceil(50 / 40) blocks of 2 x 2 patches of 20 x 20 x 3.
        #expect(grid.h == 2 && grid.w == 4)
        #expect(patches.shape == [8, 1200])
        let padding = (Float(-1) / 255 - 0.5) / 0.5
        // The last patch of the second block is right of the image.
        #expect(abs(patches[7].min().item(Float.self) - padding) < 1e-6)
        // The first pixel is red.
        #expect(abs(patches[0, 0].item(Float.self) - 1) < 1e-3)
        #expect(abs(patches[0, 1].item(Float.self) + 1) < 1e-3)
    }

    @Test("Transparent pixels are put on an 8 px checkerboard")
    func checkerboard() throws {
        let processor = Inkling2Processor(
            Inkling2ProcessorConfiguration(), tokenizer: InklingTestTokenizer())
        let image = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 40, height: 40))
        let (patches, _) = try processor.preprocess(image: image, processing: nil)
        let light = (Float(204) / 255 - 0.5) / 0.5
        let dark = (Float(153) / 255 - 0.5) / 0.5
        // The red channel of (row, col) in the first 20 x 20 patch.
        func red(_ row: Int, _ col: Int) -> Float {
            patches[0, (row * 20 + col) * 3].item(Float.self)
        }
        for (row, col, expected) in [
            (0, 0, light), (0, 1, light), (1, 0, light), (7, 7, light),
            (0, 8, dark), (8, 0, dark), (8, 8, light), (9, 15, light),
        ] {
            #expect(abs(red(row, col) - expected) < 1e-3, "(\(row), \(col))")
        }
    }

    @Test("Patch positions are whole rows and columns, merge block by merge block")
    func gridPositions() {
        let (row, col) = inkling2GridPositions(gridH: 4, gridW: 6, merge: 2)
        var rows = [Int32]()
        var cols = [Int32]()
        for blockRow in 0 ..< 2 {
            for blockCol in 0 ..< 3 {
                for r in 0 ..< 2 {
                    for c in 0 ..< 2 {
                        rows.append(Int32(blockRow * 2 + r))
                        cols.append(Int32(blockCol * 2 + c))
                    }
                }
            }
        }
        #expect(row.dtype == .int32 && col.dtype == .int32)
        #expect(row.asArray(Int32.self) == rows)
        #expect(col.asArray(Int32.self) == cols)
    }
}

// MARK: - Memory that grows with the input

final class Inkling2PrefillMemoryTests: XCTestCase {

    /// A text prefill embeds each chunk on its own, so it never holds the whole prompt's
    /// embeddings. With bounded caches, a 4 times longer prompt then raises the peak by much
    /// less than its extra embeddings.
    func testTextPrefillHoldsTheEmbeddingsOfOneChunk() throws {
        let model = try Inkling2ModelTests.makeModel()
        func peakGrowth(_ length: Int) throws -> Int {
            let tokens = MLXArray((0 ..< length).map { Int32(($0 * 5 + 1) % 48) })
                .reshaped(1, -1)
            let parameters = GenerateParameters(
                kvCache: KVCacheConfiguration(capacity: try .init(maxTokens: 64)))
            let cache = try model.newCache(parameters: parameters)
            eval(tokens)
            Memory.clearCache()
            let baseline = Memory.activeMemory
            Memory.peakMemory = 0
            let result = try model.prepare(
                LMInput(tokens: tokens), cache: cache, state: nil, prefill: .init(stepSize: 64))
            guard case .logits(let output) = result else {
                XCTFail("prepare did not return logits")
                return 0
            }
            eval(output.logits)
            return Memory.peakMemory - baseline
        }
        // The peak is global to the process, and tests running in parallel can raise it, so
        // keep the lowest of a few runs.
        func lowestPeakGrowth(_ length: Int) throws -> Int {
            try (0 ..< 3).map { _ in try peakGrowth(length) }.min()!
        }
        let (short, long) = (4_096, 16_384)
        let shortGrowth = try lowestPeakGrowth(short)
        let longGrowth = try lowestPeakGrowth(long)
        let extraEmbeddingBytes = (long - short) * 64 * MemoryLayout<Float>.size
        XCTAssertLessThan(
            longGrowth - shortGrowth, extraEmbeddingBytes / 2,
            "peak grew by \(shortGrowth) bytes for \(short) tokens, \(longGrowth) for \(long)")
    }
}
