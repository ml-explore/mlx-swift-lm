// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXDecisions

struct GLiNERTests {
    @Test func schemaKeepsTaskAndLabelOrder() throws {
        let parts = [
            "(", "[P]", "sentiment: Choose [L] [DESCRIPTION] good: positive", "[L]", "good", "bad",
            ")", "[SEP_STRUCT]", "urgent", "false", "true", "[SEP_TEXT]", "über-café", "!",
            "severity", "low", "high",
        ]
        let input = try GLiNERInput(
            DecisionRequest(
                state: "Über-Café!",
                questions: [
                    "sentiment": .choice(
                        "Choose [L]", options: [.init("good", description: "positive"), "bad"]),
                    "urgent": .bool(""), "severity": .score("", levels: ["low", "high"]),
                ]), tokenizer: VocabTokenizer(vocabulary: parts), maximum: 4096)
        #expect(
            input.ids == [
                0, 1, 2, 0, 3, 4, 3, 5, 6, 6, 7, 0, 1, 8, 0, 3, 9, 3, 10, 6, 6, 7, 0, 1, 14, 0, 3,
                15, 3, 16, 6, 6, 11, 12, 13,
            ])
        #expect(input.markers == [4, 6, 15, 17, 26, 28])
        #expect(input.groups == [0 ..< 2, 2 ..< 4, 4 ..< 6])
    }

    @Test func splitBeforeSubwordEncoding() throws {
        let parts = ["[SEP_TEXT]", "www.example.com", "@abc", "me@example.com", "你好", ".", "!"]
        let request = DecisionRequest(
            state: "WWW.Example.com @AbC me@Example.com 你好", questions: [])
        let tokenizer = VocabTokenizer(vocabulary: parts)
        let full = try GLiNERInput(request, tokenizer: tokenizer, maximum: 5)
        #expect(full.ids == [0, 1, 2, 3, 4, 5])
        let short = try GLiNERInput(request, tokenizer: tokenizer, maximum: 2)
        #expect(short.ids == [0, 1, 2])
    }

    @Test func signedRelativeBuckets() {
        #expect(GLiNERPositions.bucket(-128) == -128)
        #expect(GLiNERPositions.bucket(129) == 129)
        #expect(GLiNERPositions.bucket(-511) == -255)
        let short = GLiNERPositions(length: 3)
        #expect(short.rows == 254 ..< 259)
        #expect(short.indices(for: 0 ..< 3).asArray(Int32.self) == [2, 1, 0, 3, 2, 1, 4, 3, 2])
        let long = GLiNERPositions(length: 600)
        #expect(long.rows == 0 ..< 512)
        #expect(long.indices(for: 0 ..< 1)[0, 599].item(Int32.self) == 0)
        #expect(long.indices(for: 599 ..< 600)[0, 0].item(Int32.self) == 511)
    }

    @Test func relativeScoresUseQueryAndKeyRows() {
        let c2p = MLXArray((0 ..< 30).map(Float.init)).reshaped(2, 3, 5)
        let p2c = c2p * 10
        let scores = MLXArray.ones([2, 2, 3])
        let output = GLiNERScores.apply(
            scores, c2p: c2p, p2c: p2c,
            positions: GLiNERPositions(length: 3), range: 1 ..< 3, scale: 0.5)
        var expected = [Float]()
        for head in 0 ..< 2 {
            for i in 1 ..< 3 {
                for j in 0 ..< 3 {
                    let offset = head * 15 + 2 + i - j
                    let a = Float(i * 5 + offset)
                    let b = Float(j * 5 + offset)
                    expected.append((1 + a + 10 * b) * 0.5)
                }
            }
        }
        #expect(output.asArray(Float.self) == expected)
    }

    @Test func tiledAttentionMatchesOneFullPass() throws {
        let layer = GLiNERLayer(eps: 1e-5)
        // Over tileSize, so the layer tiles the rows and pipelines the chunk evals.
        let n = 600
        let x = MLXRandom.normal([n, 768])
        let relative = MLXRandom.normal([n, 768])
        let positions = GLiNERPositions(length: n)
        let tiled = try layer(x, relative: relative, positions: positions, markers: nil)

        // The same attention over all rows at once: tiling must not change the result.
        func heads(_ a: MLXArray) -> MLXArray { a.reshaped(-1, 12, 64).transposed(1, 0, 2) }
        let shared = concatenated([x, relative])
        let q = heads(layer.query(shared))
        let k = heads(layer.key(shared))
        let v = heads(layer.value(x))
        let keys = k[0..., ..<n]
        let queries = q[0..., ..<n]
        let c2p = matmul(queries, k[0..., n...].transposed(0, 2, 1))
        let p2c = matmul(keys, q[0..., n...].transposed(0, 2, 1))
        let scale = 1 / sqrt(Float(64 * 3))
        let scores = matmul(queries, keys.transposed(0, 2, 1))
        let scaled = GLiNERScores.apply(
            scores, c2p: c2p, p2c: p2c, positions: positions, range: 0 ..< n, scale: scale)
        let context = matmul(softmax(scaled, axis: -1, precise: true), v)
            .transposed(1, 0, 2).reshaped(n, 768)
        let h = layer.attentionNorm(x + layer.attentionOutput(context))
        let reference = layer.outputNorm(h + layer.output(gelu(layer.intermediate(h))))

        let actual = tiled.asArray(Float.self)
        let expected = reference.asArray(Float.self)
        #expect(actual.count == n * 768)
        #expect(actual.allSatisfy { $0.isFinite })
        let error = zip(actual, expected).map { abs($0 - $1) }.max() ?? 1
        #expect(error < 1e-4)
    }

    @Test func requiresCompatibleEncoder() throws {
        let data = Data(#"{"model_type":"gliner2","architecture":"boundary"}"#.utf8)
        let descriptor = try JSONDecoder().decode(DecisionDescriptor.self, from: data)
        #expect(descriptor.architecture == nil)
    }
}

/// Set GLINER_MODEL_DIR to the original float32 checkpoint to run these reference cases.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["GLINER_MODEL_DIR"] != nil))
struct GLiNERParityTests {
    @Test func multilingualClassification() throws {
        let path = try #require(ProcessInfo.processInfo.environment["GLINER_MODEL_DIR"])
        let directory = URL(fileURLWithPath: path)
        #expect(try DecisionModelFactory.shared.supports(directory))
        let model = try GLiNER(
            configurationData: Data(contentsOf: directory.appendingPathComponent("config.json")))
        try loadWeights(modelDirectory: directory, model: model, embeddingStorage: .backed)
        #if canImport(Darwin)
        #expect(try model.memory().backed >= 250112 * 768 * 4)
        #endif

        // Hugging Face token IDs for sentiment (positive, negative) and urgent (false, true).
        let schema = [
            275, 250104, 34226, 275, 250108, 18206, 250108, 260, 32589, 260, 272, 260, 272,
            250102, 275, 250104, 68945, 268, 15165, 2562, 292, 250111, 6275, 268, 260, 36697, 485,
            275, 250108, 260, 1411, 250108, 6275, 260, 272, 260, 272, 250103,
        ]
        let text = [659, 49049, 260, 10802, 260, 310]  // Mi piace molto!
        // PyTorch DebertaV2Model followed by the checkpoint's two classifier layers.
        let cases: [(Int, [Float])] = [
            (1, [2.021212816, -2.547542572, 0.177467957, -0.071049765]),
            (16, [0.897077203, -0.922945976, 0.222484738, -0.147028267]),
            (128, [0.299655139, -0.086129129, 0.385196894, -0.237769186]),
        ]
        for (copies, expected) in cases {
            let ids = schema + Array(repeating: text, count: copies).flatMap { $0 }
            let logits = try model.logits(ids: ids, markers: [4, 6, 28, 31]).asArray(Float.self)
            #expect(logits.count == expected.count)
            for (actual, reference) in zip(logits, expected) {
                #expect(abs(actual - reference) < 1e-4)
            }
        }
    }
}
