// Copyright © 2026 Apple Inc.

import Darwin
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class InferenceStateMemoryTests: XCTestCase {

    private final class ManyLayersModel: Module, BaseLanguageModel {
        let layers = (0 ..< 300).map { _ in Linear(1, 1, bias: false) }
    }

    /// Each layer draws its initial weight from the global random state, and the weights of
    /// a checkpoint replace it. The pending draws must go too: they added about 2 KB per
    /// layer to every load.
    func testLoadingLeavesNoRandomDrawsBehind() throws {
        func load() throws {
            let model = ManyLayersModel()
            try model.update(
                parameters: model.mapParameters { MLXArray.zeros($0.shape) }, verify: [.all])
            materializeModelForInference(model)
        }
        func heapBytes() -> Int {
            var statistics = malloc_statistics_t()
            malloc_zone_statistics(nil, &statistics)
            return statistics.size_in_use
        }

        for _ in 0 ..< 3 { try load() }
        let before = heapBytes()
        for _ in 0 ..< 10 { try load() }
        XCTAssertLessThan(heapBytes() - before, 2_000_000)
    }

    /// Releasing the draws must not change what a seed gives.
    func testLoadingKeepsTheRandomSequence() {
        func draw(loading: Bool) -> [Float] {
            MLXRandom.seed(7)
            let model = ManyLayersModel()
            if loading { materializeModelForInference(model) }
            return MLXRandom.uniform(0 ..< 1, [4]).asArray(Float.self)
        }
        XCTAssertEqual(draw(loading: true), draw(loading: false))
    }
}
