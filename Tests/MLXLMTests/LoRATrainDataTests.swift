// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import MLXScriptedLM
import Testing

struct LoRATrainDataTests {

    /// Throws from `train` before any training step, so the model and loss are never used.
    static func train(_ train: [String], validate: [String]) throws {
        let model = Linear(1, 1, bias: false)
        try LoRATrain.train(
            model: model, train: train, validate: validate,
            optimizer: SGD(learningRate: 0.01),
            loss: { model, _, _, _ in
                let prediction = (model as! Linear)(MLXArray.ones([1, 1]))
                return ((prediction * prediction).mean(), MLXArray(1))
            },
            tokenizer: PseudoWordTokenizer(),
            parameters: .init(batchSize: 1, iterations: 1, validationBatches: 1),
            progress: { _ in .more })
    }

    @Test func `a one-token training sample throws with its index`() {
        #expect(throws: LoRATrainError.sampleTooShort(dataset: .train, index: 1, tokenCount: 1)) {
            try Self.train(["two words", "one", "three more words"], validate: ["fine here"])
        }
    }

    @Test func `a short validation sample throws`() {
        #expect(throws: LoRATrainError.sampleTooShort(dataset: .validate, index: 0, tokenCount: 0))
        {
            try Self.train(["two words"], validate: [""])
        }
    }

    @Test func `samples of two or more tokens train`() throws {
        try Self.train(["two words", "three more words"], validate: ["fine here"])
    }

    /// The inputs and targets of the first batch.
    static func batch(_ sample: String, tokenizer: any Tokenizer) throws -> ([Int], [Int]) {
        var batch: ([Int], [Int]) = ([], [])
        try LoRATrain.train(
            model: Linear(1, 1, bias: false), train: [sample], validate: [sample],
            optimizer: SGD(learningRate: 0.01),
            loss: { model, inputs, targets, _ in
                batch = (inputs.asArray(Int.self), targets.asArray(Int.self))
                return ((model as! Linear)(MLXArray.ones([1, 1])).square().mean(), MLXArray(1))
            },
            tokenizer: tokenizer,
            parameters: .init(batchSize: 1, iterations: 1, validationBatches: 1),
            progress: { _ in .more })
        return batch
    }

    @Test func `a sample ends with the end of sequence token once`() throws {
        let tokenizer = ScriptedTokenizer(corpus: ["two words"])
        let end = try #require(tokenizer.eosToken)
        let eos = try #require(tokenizer.eosTokenId)
        let tokens = tokenizer.encode(text: "two words")

        for sample in ["two words", "two words" + end] {
            let (inputs, targets) = try Self.batch(sample, tokenizer: tokenizer)
            #expect(inputs == tokens)
            #expect(targets == tokens.dropFirst() + [eos])
        }
    }

    @Test func `the error names the dataset and sample`() {
        let error = LoRATrainError.sampleTooShort(dataset: .train, index: 3, tokenCount: 1)
        #expect(error.localizedDescription.contains("train sample 3"))
    }
}
