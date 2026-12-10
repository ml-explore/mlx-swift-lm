// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Nanbeige-shaped: 3 layers looped twice, so the draft indexes 6 logical layers.
private let tinyDFlash2TargetJSON = """
    {
      "model_type": "nanbeige",
      "hidden_size": 16,
      "num_hidden_layers": 3,
      "intermediate_size": 32,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 8,
      "rms_norm_eps": 1e-5,
      "vocab_size": 64,
      "rope_theta": 120000000.0,
      "num_loops": 2,
      "loop_loss_weights": [],
      "skip_loop_final_norm": false
    }
    """

private let tinyDFlash2JSON = """
    {
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 16,
      "num_hidden_layers": 2,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 8,
      "intermediate_size": 32,
      "hidden_act": "silu",
      "rms_norm_eps": 1e-5,
      "vocab_size": 64,
      "rope_theta": 120000000.0,
      "layer_types": ["full_attention", "full_attention"],
      "block_size": 4,
      "num_target_layers": 6,
      "dflash_config": {
        "attention_mode": "gqa",
        "conv_group_size": 4,
        "conv_kernel_size": 2,
        "mask_token_id": 63,
        "selector_rank": 4,
        "selector_top_k": 3,
        "target_layer_ids": [1, 4]
      }
    }
    """

private func tinyDFlash2Configuration(
    _ edit: (inout [String: Any]) -> Void = { _ in }
) throws -> DFlash2Configuration {
    var object =
        try JSONSerialization.jsonObject(with: Data(tinyDFlash2JSON.utf8)) as! [String: Any]
    edit(&object)
    return try JSONDecoder().decode(
        DFlash2Configuration.self, from: JSONSerialization.data(withJSONObject: object))
}

private func tinyDFlash2Target(layers: Int = 3) throws -> NanbeigeModel {
    var object =
        try JSONSerialization.jsonObject(with: Data(tinyDFlash2TargetJSON.utf8)) as! [String: Any]
    object["num_hidden_layers"] = layers
    return NanbeigeModel(
        try JSONDecoder().decode(
            NanbeigeConfiguration.self, from: JSONSerialization.data(withJSONObject: object)))
}

@Test
func dflash2ParametersMatchTheReleasedCheckpointLayout() throws {
    let drafter = DFlash2DraftModel(try tinyDFlash2Configuration())
    let parameters = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())

    #expect(drafter.maximumBlockSize == 4)
    #expect(drafter.targetLayerIds == [1, 4])
    #expect(drafter.requiresPromptPrefill)
    #expect(!drafter.requiresSharedTargetKV)
    #expect(!drafter.requiresGreedySampling)
    #expect(parameters["fc.weight"]?.shape == [16, 32])
    #expect(parameters["hidden_norm.weight"]?.shape == [16])
    #expect(parameters["norm.weight"]?.shape == [16])
    #expect(parameters["layers.1.self_attn.q_norm.weight"]?.shape == [8])
    #expect(parameters["layers.1.attention_conv.base_kernel"]?.shape == [2, 2, 16])
    #expect(parameters["layers.1.attention_conv.kernel_projection.weight"]?.shape == [16, 16])
    #expect(parameters["layers.1.mlp_conv.base_kernel"]?.shape == [2, 2, 16])
    #expect(parameters["candidate_selector.predecessor_codebook"]?.shape == [64, 4])
    #expect(parameters["candidate_selector.successor_codebook"]?.shape == [64, 4])
    #expect(parameters["candidate_selector.hidden_projection.weight"]?.shape == [4, 16])
    #expect(parameters["lm_head.weight"] == nil)
    #expect(parameters["embed_tokens.weight"] == nil)
}

@Test
func dflash2RegistrationSelectsItsArchitectureAmongQwen3Drafts() async throws {
    let model = try await MTPDrafterTypeRegistry.shared.createModel(
        configuration: Data(tinyDFlash2JSON.utf8), modelType: "qwen3")

    #expect(model is DFlash2DraftModel)
    #expect(MTPDrafterRegistry.shared.contains(id: "Nanbeige/Nanbeige4.3-3B-Dflash2"))
}

@Test(arguments: [
    "architecture", "unsorted layers", "layer out of range", "convolution group",
    "attention mode", "mask token",
])
func dflash2ValidationRejectsInconsistentConfigurations(_ defect: String) throws {
    let configuration = try tinyDFlash2Configuration { object in
        var dflash = object["dflash_config"] as! [String: Any]
        switch defect {
        case "architecture": object["architectures"] = ["DFlashDraftModel"]
        case "unsorted layers": dflash["target_layer_ids"] = [4, 1]
        case "layer out of range": dflash["target_layer_ids"] = [1, 6]
        case "convolution group": dflash["conv_group_size"] = 5
        case "attention mode": dflash["attention_mode"] = "mla"
        default: dflash["mask_token_id"] = 64
        }
        object["dflash_config"] = dflash
    }
    #expect(throws: ModelFactoryError.self) { try configuration.validateModelConfiguration() }
}

@Suite(.serialized)
struct DFlash2MetalTests {
    @Test(arguments: [[2, 3, 5000], [1, 7, 4096], [1, 2, 300]])
    func topIndicesFindTheLargestValues(shape: [Int]) {
        let x = withRandomState(MLXRandom.RandomState(seed: 3)) { MLXRandom.normal(shape) }
        let expected = sorted(argPartition(-x, kth: 15, axis: -1)[.ellipsis, ..<16], axis: -1)
        let actual = sorted(DFlash2DraftModel.topIndices(x, count: 16), axis: -1)
        #expect(actual.shape == expected.shape)
        #expect(all(actual.asType(.int32) .== expected.asType(.int32)).item(Bool.self))
    }

    /// `y[t] = sum over k of (base[k] + delta[t, k]) * x[t - k]` with one delta per group.
    @Test
    func convolutionMatchesScalarReference() {
        let configuration = try! tinyDFlash2Configuration()
        let convolution = DFlash2Convolution(configuration)
        withRandomState(MLXRandom.RandomState(seed: 5)) {
            convolution.update(
                parameters: ModuleParameters.unflattened([
                    "base_kernel": MLXRandom.normal([2, 2, 16]),
                    "kernel_projection.weight": MLXRandom.normal([16, 16]) * 0.3,
                ]))
        }
        let x = withRandomState(MLXRandom.RandomState(seed: 6)) { MLXRandom.normal([1, 4, 16]) }
        let out = MLXRandom.normal([1, 4, 16], key: MLXRandom.key(7))
        let (prepared, kernel) = convolution.prepare(x)
        let finished = convolution.finish(out, kernel: kernel)

        let delta = matmul(x, convolution.kernelProjection.weight.T).reshaped(4, 2, 2, 4)
            .asArray(Float.self)
        let base = convolution.baseKernel.asArray(Float.self)
        func reference(_ input: [Float], side: Int) -> [Float] {
            (0 ..< 4).flatMap { t in
                (0 ..< 16).map { c in
                    (0 ..< 2).reduce(Float(0)) { sum, tap in
                        guard t >= tap else { return sum }
                        let coefficient =
                            base[(side * 2 + tap) * 16 + c]
                            + delta[((t * 2 + side) * 2 + tap) * 4 + c / 4]
                        return sum + coefficient * input[(t - tap) * 16 + c]
                    }
                }
            }
        }
        let tolerance = MatmulPrecision.tolerance(float32: Float(1e-5), reduced: 5e-3)
        let preparedError = abs(
            prepared - MLXArray(reference(x.asArray(Float.self), side: 0), [1, 4, 16])
        ).max().item(Float.self)
        let finishedError = abs(
            finished - MLXArray(reference(out.asArray(Float.self), side: 1), [1, 4, 16])
        ).max().item(Float.self)
        #expect(preparedError < tolerance)
        #expect(finishedError < tolerance)
    }

    /// `score[e, p, c] = unary[e, c] + <A[pred(e, p)] * W h[e], B[candidate[e, c]]>`, where the
    /// predecessor of slot 0 is the anchor and of slot `e` the `p`-th candidate of slot `e - 1`.
    @Test
    func latticeMatchesScalarReference() {
        let selector = DFlash2CandidateSelector(try! tinyDFlash2Configuration())
        withRandomState(MLXRandom.RandomState(seed: 8)) {
            selector.update(
                parameters: ModuleParameters.unflattened([
                    "predecessor_codebook": MLXRandom.normal([64, 4]),
                    "successor_codebook": MLXRandom.normal([64, 4]),
                    "hidden_projection.weight": MLXRandom.normal([4, 16]),
                ]))
        }
        let candidates = MLXArray([Int32(3), 9, 40, 7, 1, 33, 60, 2, 12], [1, 3, 3])
        let unary = withRandomState(MLXRandom.RandomState(seed: 9)) { MLXRandom.normal([1, 3, 3]) }
        let hidden = withRandomState(MLXRandom.RandomState(seed: 10)) {
            MLXRandom.normal([1, 3, 16])
        }
        let scores = selector.lattice(
            candidates: candidates, unary: unary, hidden: hidden, anchor: MLXArray([Int32(21)]))

        let a = selector.predecessorCodebook.asArray(Float.self)
        let b = selector.successorCodebook.asArray(Float.self)
        let projected = matmul(hidden, selector.hiddenProjection.weight.T).asArray(Float.self)
        let ids = candidates.asArray(Int32.self).map(Int.init)
        let u = unary.asArray(Float.self)
        var expected = [Float]()
        for e in 0 ..< 3 {
            for p in 0 ..< 3 {
                let predecessor = e == 0 ? 21 : ids[(e - 1) * 3 + p]
                for c in 0 ..< 3 {
                    let successor = ids[e * 3 + c]
                    let transition = (0 ..< 4).reduce(Float(0)) {
                        $0 + a[predecessor * 4 + $1] * projected[e * 4 + $1] * b[successor * 4 + $1]
                    }
                    expected.append(u[e * 3 + c] + transition)
                }
            }
        }
        let reference = MLXArray(expected, [1, 3, 3, 3])
        let error = (abs(scores - reference).max() / abs(reference).max()).item(Float.self)
        #expect(error < MatmulPrecision.tolerance(float32: Float(1e-5), reduced: 5e-3))
    }

    /// Greedy walking picks the best candidate after the previous draw, never an independent
    /// per-slot argmax, and offers the sampler only that slot's candidates.
    @Test
    func walkFollowsTheSelectorPath() {
        let candidates = MLXArray([Int32(5), 6, 10, 11, 20, 21], [1, 3, 2])
        // Slot 0 prefers 6. After 6, slot 1 prefers 10, which loses after 5. After 10, slot 2
        // prefers 21, which loses after 11.
        let scores = MLXArray(
            [
                Float(0), 1, 0, 1,
                0, 9, 5, 2,
                1, 3, 7, 0,
            ], [1, 3, 2, 2])
        let sampler = RecordingSampler()
        let drafts = DFlash2DraftModel.walk(
            candidates: candidates, scores: scores, vocabularySize: 32, sampler: sampler)

        #expect(drafts.asArray(Int32.self) == [6, 10, 21])
        for (slot, logits) in sampler.logits.enumerated() {
            let finite = logits.asArray(Float.self).enumerated().filter { $0.element.isFinite }
            let allowed = candidates[0, slot].asArray(Int32.self).map(Int.init)
            #expect(finite.map(\.offset) == allowed)
        }
    }

    @Test
    func draftBlockIsTransientAndCommitsOnlyVerifiedFeatures() throws {
        MLXRandom.seed(41)
        let target = try tinyDFlash2Target()
        let drafter = DFlash2DraftModel(try tinyDFlash2Configuration())
        let sampler = GenerateParameters(temperature: 0).sampler()
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true
        emit[mtpTargetLayerIdsKey] = drafter.targetLayerIds
        let prompt = MLXArray([Int32(1), 2, 3, 4, 5])[.newAxis]
        let features = try #require(
            target(LMInput.Text(tokens: prompt), cache: nil, state: emit)
                .state?[mtpLastHiddenStatesKey])
        #expect(features.shape == [1, 5, 32])

        var state = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target, promptTokens: prompt, targetHidden: features,
            firstBonus: MLXArray([Int32(6)]), positionDeltas: nil, state: &state, sampler: sampler)
        let drafts = drafter.draftBlock(
            target: target, lastToken: MLXArray([Int32(6)]), lastHidden: features,
            sharedKV: [:], positionDeltas: nil, queryOffset: 5, blockSize: 3, state: &state,
            sampler: sampler)
        eval(drafts)
        #expect(drafts.shape == [1, 2])
        #expect(state.cache.allSatisfy { $0.offset == 5 })

        let verify = try #require(
            target(
                LMInput.Text(
                    tokens: concatenated([MLXArray([Int32(6)]), drafts.flattened()])[.newAxis]),
                cache: nil, state: emit
            ).state?[mtpLastHiddenStatesKey])
        drafter.commitDrafterState(
            target: target, targetHidden: verify, draftTokens: drafts, acceptedCount: 1,
            finalToken: MLXArray([Int32(7)]), positionDeltas: nil, state: &state,
            sampler: sampler)
        #expect(state.nextPosition == 7)
        #expect(state.cache.allSatisfy { $0.offset == 7 })

        // A generation that ends with one verified row it did not emit hands back 6 rows.
        #expect(
            drafter.finalizeDrafterState(
                target: target, targetBoundaryHidden: verify[0..., ..<1],
                targetProcessedTokenCount: 6, discardedTargetTokens: 1, positionDeltas: nil,
                state: &state))
        #expect(state.cache.allSatisfy { $0.offset == 6 })
        #expect(
            drafter.resumeDrafterState(
                target: target, suffixTokens: MLXArray([Int32(8), 9]),
                suffixTargetHidden: verify[0..., ..<2], targetBoundaryHidden: verify[0..., ..<1],
                firstBonus: MLXArray([Int32(10)]), positionDeltas: nil, state: &state,
                sampler: sampler))
        #expect(state.nextPosition == 8)
        #expect(state.cache.allSatisfy { $0.offset == 8 })
        #expect(
            !drafter.finalizeDrafterState(
                target: target, targetBoundaryHidden: verify[0..., ..<1],
                targetProcessedTokenCount: 5, discardedTargetTokens: 0, positionDeltas: nil,
                state: &state))
    }

    @Test(arguments: [3, 11, 40])
    func greedySpeculationMatchesTheTarget(promptLength: Int) throws {
        MLXRandom.seed(42)
        let target = try tinyDFlash2Target()
        let drafter = DFlash2DraftModel(try tinyDFlash2Configuration())
        let input = LMInput(tokens: MLXArray((0 ..< promptLength).map { Int32($0 * 7 % 61) }))
        var parameters = GenerateParameters(maxTokens: 24, temperature: 0)
        parameters.prefill.stepSize = 8

        var baseline = try TokenIterator(input: input, model: target, parameters: parameters)
        var iterator = try MTPSpeculativeTokenIterator(
            input: input, mainModel: target, drafter: drafter, parameters: parameters,
            blockSize: 4)
        var expected = [Int]()
        while let token = baseline.next() { expected.append(token) }
        var output = [Int]()
        while let token = iterator.next() { output.append(token) }

        #expect(output == expected)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.proposedCount > 0)
    }

    @Test
    func drafterRejectsTargetsWithOtherLogicalLayers() throws {
        let drafter = DFlash2DraftModel(try tinyDFlash2Configuration())
        let target = try tinyDFlash2Target(layers: 2)
        #expect(drafter.isCompatible(with: try tinyDFlash2Target()))
        #expect(!drafter.isCompatible(with: target))
        #expect(throws: MTPDrafterCompatibilityError.self) {
            _ = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray([Int32(1), 2])), mainModel: target,
                drafter: drafter, parameters: GenerateParameters(temperature: 0), blockSize: 4)
        }
    }

    @Test
    func loadingQuantizesOnlyTheDraftLayers() throws {
        let configuration = try tinyDFlash2Configuration { object in
            object["hidden_size"] = 64
            object["head_dim"] = 32
            object["intermediate_size"] = 128
        }
        let drafter = DFlash2DraftModel(configuration)
        let weights = Dictionary(uniqueKeysWithValues: drafter.parameters().flattened())
        let checkpoint = try drafter.prepareCheckpoint(ModelCheckpoint(weights: weights))
        let quantized = try #require(checkpoint.perLayerQuantization)

        #expect(quantized.quantization(layer: "fc")?.bits == 4)
        #expect(quantized.quantization(layer: "layers.0.mlp.down_proj")?.bits == 4)
        #expect(quantized.quantization(layer: "layers.1.attention_conv.kernel_projection") != nil)
        #expect(quantized.quantization(layer: "candidate_selector.hidden_projection") == nil)
        #expect(checkpoint.weights["candidate_selector.successor_codebook"]?.dtype == .float32)
        #expect(checkpoint.weights["layers.0.mlp.down_proj.scales"] != nil)
        #expect(checkpoint.weights["layers.0.attention_conv.base_kernel"]?.shape == [2, 2, 64])

        // An already quantized layer keeps its own quantization.
        let again = try drafter.prepareCheckpoint(checkpoint)
        #expect(again.weights["fc.weight"]?.shape == checkpoint.weights["fc.weight"]?.shape)
    }
}

private final class RecordingSampler: LogitSampler {
    var logits = [MLXArray]()

    func sample(logits: MLXArray) -> MLXArray {
        self.logits.append(logits[0])
        return argMax(logits, axis: -1)
    }
}
