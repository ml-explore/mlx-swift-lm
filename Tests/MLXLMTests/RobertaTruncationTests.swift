// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXEmbedders

/// RoBERTa position IDs start after the padding ID, so a table of
/// `max_position_embeddings` rows covers `max_position_embeddings - pad_token_id - 1` tokens.
struct RobertaTruncationTests {

    private func makeModel() throws -> BertModel {
        let json = """
            {
              "model_type": "roberta",
              "hidden_size": 32,
              "num_attention_heads": 4,
              "intermediate_size": 64,
              "num_hidden_layers": 1,
              "type_vocab_size": 1,
              "vocab_size": 50,
              "max_position_embeddings": 10,
              "pad_token_id": 1
            }
            """
        return BertModel(
            try JSONDecoder().decode(BertConfiguration.self, from: Data(json.utf8)))
    }

    @Test
    func aBatchWithoutRowsLongerThanTheTableIsCutLikeAnyOther() throws {
        let hidden = try makeModel()(
            MLXArray.zeros([0, 12], dtype: .int32), positionIds: nil, tokenTypeIds: nil,
            attentionMask: nil
        ).hiddenStates!
        #expect(hidden.shape == [0, 8, 32])
    }

    @Test
    func aTableWithNoPositionAfterThePaddingTokenIsRefused() {
        let json = """
            {
              "model_type": "roberta", "hidden_size": 32, "num_attention_heads": 4,
              "intermediate_size": 64, "num_hidden_layers": 1, "type_vocab_size": 1,
              "vocab_size": 50, "max_position_embeddings": 10, "pad_token_id": 9
            }
            """
        #expect(throws: ModelFactoryError.self) {
            try JSONDecoder().decode(BertConfiguration.self, from: Data(json.utf8))
        }
    }

    @Test
    func maximumInputLengthLeavesRoomForThePaddingOffset() throws {
        #expect(try makeModel().maxPositionEmbeddings == 8)
    }

    @Test
    func longInputsAreTruncatedToPositionsInsideTheTable() throws {
        let model = try makeModel()
        let tokens = (0 ..< 12).map { Int32(5 + $0) }
        let long = model(
            MLXArray(tokens).reshaped(1, -1), positionIds: nil, tokenTypeIds: nil,
            attentionMask: nil
        ).hiddenStates!
        let fitting = model(
            MLXArray(Array(tokens.prefix(8))).reshaped(1, -1), positionIds: nil,
            tokenTypeIds: nil, attentionMask: nil
        ).hiddenStates!

        #expect(long.shape == fitting.shape)
        if long.shape == fitting.shape {
            #expect(abs(long - fitting).max().item(Float.self) < 1e-6)
        }
    }

    @Test
    func poolingAcceptsTheMaskOfATruncatedInput() throws {
        let model = try makeModel()
        let tokens = MLXArray((0 ..< 12).map { Int32(5 + $0) }).reshaped(1, -1)
        let mask = MLXArray.ones([1, 12], dtype: .bool)
        let pooling = Pooling(strategy: .mean)

        let long = pooling(
            model(tokens, positionIds: nil, tokenTypeIds: nil, attentionMask: mask),
            mask: mask)
        let fitting = pooling(
            model(
                tokens[0..., ..<8], positionIds: nil, tokenTypeIds: nil,
                attentionMask: mask[0..., ..<8]),
            mask: mask[0..., ..<8])

        #expect(long.shape == fitting.shape)
        if long.shape == fitting.shape {
            #expect(abs(long - fitting).max().item(Float.self) < 1e-6)
        }
    }

    /// Left padding takes no positions, so a padded row whose tokens fit is not cut.
    @Test
    func leftPaddingDoesNotCountTowardTheLimit() throws {
        let model = try makeModel()
        let tokens = (0 ..< 8).map { Int32(5 + $0) }
        let padded = model(
            MLXArray([Int32(1), 1] + tokens).reshaped(1, -1), positionIds: nil,
            tokenTypeIds: nil,
            attentionMask: MLXArray([Int32(0), 0] + Array(repeating: 1, count: 8)).reshaped(1, -1)
        ).hiddenStates!
        let unpadded = model(
            MLXArray(tokens).reshaped(1, -1), positionIds: nil, tokenTypeIds: nil,
            attentionMask: nil
        ).hiddenStates!

        #expect(padded.dim(1) == 10)
        if padded.dim(1) == 10 {
            #expect(abs(padded[0..., 2...] - unpadded).max().item(Float.self) < 1e-5)
        }
    }

    /// A row is cut by its own length, not by a longer row beside it.
    @Test
    func aLeftPaddedRowKeepsItsTokensBesideALongerRow() throws {
        let model = try makeModel()
        let fitting = [Int32(1), 1] + (0 ..< 8).map { Int32(5 + $0) }
        let fittingMask = [Int32(0), 0] + Array(repeating: 1, count: 8)
        let long = (0 ..< 10).map { Int32(20 + $0) }

        let alone = model(
            MLXArray(fitting).reshaped(1, -1), positionIds: nil, tokenTypeIds: nil,
            attentionMask: MLXArray(fittingMask).reshaped(1, -1)
        ).hiddenStates!
        let batched = model(
            MLXArray(fitting + long).reshaped(2, -1), positionIds: nil, tokenTypeIds: nil,
            attentionMask: MLXArray(fittingMask + Array(repeating: 1, count: 10)).reshaped(2, -1)
        ).hiddenStates!

        #expect(batched.dim(1) == alone.dim(1))
        if batched.dim(1) == alone.dim(1) {
            #expect(abs(batched[0 ..< 1, 2...] - alone[0..., 2...]).max().item(Float.self) < 1e-5)
        }
    }

    /// Right padding past the limit is cut to the limit, as a model without padding-aware
    /// positions cuts it, instead of running attention over every padded column.
    @Test
    func rightPaddingPastTheLimitIsCut() throws {
        let model = try makeModel()
        let tokens = [Int32(5), 6, 7] + Array(repeating: Int32(1), count: 17)
        let mask = [Int32(1), 1, 1] + Array(repeating: 0, count: 17)
        let output = model(
            MLXArray(tokens).reshaped(1, -1), positionIds: nil, tokenTypeIds: nil,
            attentionMask: MLXArray(mask).reshaped(1, -1)
        ).hiddenStates!
        #expect(output.dim(1) == 8)
    }

    /// A row cut to the limit pools only the tokens the model read, beside a wider row.
    @Test(arguments: [Pooling.Strategy.mean, .last, .max])
    func aRowCutBesideALeftPaddedRowPoolsWhatItRead(strategy: Pooling.Strategy) throws {
        let model = try makeModel()
        let fitting = [Int32(1), 1] + (0 ..< 8).map { Int32(5 + $0) }
        let fittingMask = [Int32(0), 0] + Array(repeating: 1, count: 8)
        let long = (0 ..< 10).map { Int32(20 + $0) }
        let pooling = Pooling(strategy: strategy)

        let longMask = MLXArray(Array(repeating: Int32(1), count: 10)).reshaped(1, -1)
        let alone = pooling(
            model(
                MLXArray(long).reshaped(1, -1), positionIds: nil, tokenTypeIds: nil,
                attentionMask: longMask),
            mask: longMask)
        let batchMask = MLXArray(fittingMask + Array(repeating: 1, count: 10)).reshaped(2, -1)
        let batched = pooling(
            model(
                MLXArray(fitting + long).reshaped(2, -1), positionIds: nil, tokenTypeIds: nil,
                attentionMask: batchMask),
            mask: batchMask)

        #expect(abs(batched[1 ..< 2] - alone).max().item(Float.self) < 1e-5)
    }

    /// Without a mask, a row reads its padding whether or not another row in the batch is cut.
    @Test
    func rowsWithoutAMaskDoNotDependOnACutNeighbor() throws {
        let model = try makeModel()
        let padded: [Int32] = [5, 6, 7, 1, 1, 1, 1, 1, 1, 1]
        let cut = (0 ..< 10).map { Int32(5 + $0) }
        let fitting: [Int32] = [5, 6, 7, 8, 9, 10, 11, 12, 1, 1]
        let allPadding = [Int32](repeating: 1, count: 10)

        func rows(_ batch: [[Int32]]) -> MLXArray {
            model(
                MLXArray(batch.flatMap { $0 }).reshaped(batch.count, -1), positionIds: nil,
                tokenTypeIds: nil, attentionMask: nil
            ).hiddenStates!
        }

        let besideACutRow = rows([padded, cut])[0]
        let besideAFittingRow = rows([padded, fitting])[0]
        #expect(abs(besideACutRow - besideAFittingRow).max().item(Float.self) < 1e-6)
        #expect(!isNaN(rows([allPadding, cut])).any().item(Bool.self))
    }
}
