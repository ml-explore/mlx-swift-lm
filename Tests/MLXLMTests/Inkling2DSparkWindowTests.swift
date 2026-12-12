// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Inkling2 DSpark window")
struct Inkling2DSparkWindowTests {

    @Test("A local draft layer keeps its window, not the whole conversation")
    func localLayerKeepsItsWindow() throws {
        let target = try Inkling2ModelTests.makeModel()
        let configuration = try JSONDecoder().decode(
            Inkling2DSparkConfiguration.self,
            from: Data(Inkling2SpeculativeDecodingTests.draftJSON.utf8))
        let drafter = Inkling2DSparkDraftModel(configuration)
        MLXRandom.seed(12)
        var parameters = [String: MLXArray]()
        for (key, value) in drafter.parameters().flattened() {
            parameters[key] = MLXRandom.normal(value.shape) * 0.3
        }
        try drafter.update(
            parameters: ModuleParameters.unflattened(parameters), verify: .noUnusedKeys)

        let local = try #require(configuration.localLayers.first)
        let window = configuration.slidingWindow
        let block = configuration.blockSize
        let width = configuration.targetLayerIDs.count * configuration.hiddenSize
        let sampler = GenerateParameters(temperature: 0).sampler()
        func features(_ rows: Int) -> MLXArray { MLXRandom.normal([1, rows, width]) }

        var state = drafter.makeState(parameters: nil)
        // Every layer keeps every row here, which is what the window must not change.
        var reference = MTPDrafterState(
            cache: (0 ..< configuration.hiddenLayers).map { _ in KVCacheSimple() })
        func both<T>(_ body: (inout MTPDrafterState) -> T) -> (T, T) {
            (body(&state), body(&reference))
        }

        let prompt = features(10)
        _ = both {
            drafter.prepareDrafterState(
                target: target, promptTokens: MLXArray([Int32(1)]), targetHidden: prompt,
                firstBonus: MLXArray([Int32(2)]), positionDeltas: nil, state: &$0,
                sampler: sampler)
        }

        var token = MLXArray([Int32(3)])
        for accepted in [0, 3, 1, 0, 0, 2, 3, 3, 0, 1] {
            let lastHidden = features(1)
            let (drafts, expected) = both {
                drafter.draftBlock(
                    target: target, lastToken: token, lastHidden: lastHidden, sharedKV: [:],
                    positionDeltas: nil, queryOffset: 0, blockSize: block, state: &$0,
                    sampler: sampler)
            }
            #expect(drafts.asArray(Int32.self) == expected.asArray(Int32.self))

            let committed = features(accepted + 1)
            _ = both {
                drafter.commitDrafterState(
                    target: target, targetHidden: committed, draftTokens: drafts,
                    acceptedCount: accepted, finalToken: token, positionDeltas: nil,
                    state: &$0, sampler: sampler)
            }
            token = drafts[0..., 0]

            let rows = try #require(state.cache[local].state.first).dim(2)
            #expect(rows <= window + block, "the local layer holds \(rows) rows")
            #expect(state.cache[local].offset == reference.cache[local].offset)
        }
    }
}
