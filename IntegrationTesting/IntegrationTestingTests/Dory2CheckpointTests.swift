import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest

/// Compares a published Dory 2.0 checkpoint with tools/dory2-checkpoint-reference.py.
final class Dory2CheckpointTests: XCTestCase {
    private var usesReducedFloat32: Bool {
        let a = withRandomState(MLXRandom.RandomState(seed: 0)) { MLXRandom.normal([64, 512]) }
        let b = withRandomState(MLXRandom.RandomState(seed: 1)) { MLXRandom.normal([512, 64]) }
        let cpu = matmul(a, b, stream: .cpu)
        let gpu = matmul(a, b, stream: .gpu)
        return abs(gpu - cpu).max().item(Float.self) / abs(cpu).max().item(Float.self) > 1e-5
    }

    private func loadModel(loops: Int) throws -> Dory2Model {
        guard let path = ProcessInfo.processInfo.environment["MLX_DORY2_CHECKPOINT"] else {
            throw XCTSkip("Set MLX_DORY2_CHECKPOINT to a local Dory 2.0 checkpoint")
        }
        let directory = URL(filePath: path)
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        var json = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        json["n_recurrent_loops"] = loops
        let model = Dory2Model(
            try JSONDecoder().decode(
                Dory2Configuration.self, from: JSONSerialization.data(withJSONObject: json)))
        let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        // Rejects checkpoint keys the model lacks and model parameters the checkpoint lacks.
        try loadWeights(
            modelDirectory: directory, model: model,
            perLayerQuantization: baseConfig.perLayerQuantization)
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.float32) : $0 }
        model.train(false)
        try model.prepare()
        return model
    }

    func testPublishedCheckpointReferenceParity() throws {
        guard let path = ProcessInfo.processInfo.environment["MLX_DORY2_REFERENCE_FILE"] else {
            throw XCTSkip("Set MLX_DORY2_REFERENCE_FILE to the matching FP32 reference outputs")
        }
        guard !usesReducedFloat32 else {
            throw XCTSkip("Set MLX_ENABLE_TF32=0 to compare the published model in IEEE FP32")
        }
        let reference = try loadArrays(url: URL(filePath: path))
        let text = try XCTUnwrap(reference["tokens_text"])
        let chat = try XCTUnwrap(reference["tokens_chat"])

        for loops in 1 ... 4 {
            let model = try loadModel(loops: loops)
            let expected = try XCTUnwrap(reference["logits_\(loops)"])
            let logits = model(text[.newAxis], cache: try model.newCache(parameters: nil))[0]
            let error = abs(logits - expected).max().item(Float.self)
            let choices = argMax(logits, axis: -1) .!= argMax(expected, axis: -1)
            let changed = choices.sum().item(Int.self)

            // A greedy reply, one token at a time from the cache.
            let cache = try model.newCache(parameters: nil)
            var next = argMax(model(chat[.newAxis], cache: cache)[0, -1])
            let expectedReply = try XCTUnwrap(reference["reply_\(loops)"]).asArray(Int32.self)
            var reply: [Int32] = []
            for _ in expectedReply {
                reply.append(next.item(Int32.self))
                next = argMax(model(next.reshaped(1, 1), cache: cache)[0, -1])
            }
            let same = zip(reply, expectedReply).prefix { $0 == $1 }.count
            print(
                "Dory2 published FP32 loops=\(loops): logits_max_abs=\(error),"
                    + " top_choices_changed=\(changed)/\(text.size),"
                    + " reply_tokens_same=\(same)/\(expectedReply.count)")
            XCTAssertLessThan(error, 2e-4)
            XCTAssertEqual(changed, 0)
            XCTAssertEqual(reply, expectedReply)
        }
    }
}
