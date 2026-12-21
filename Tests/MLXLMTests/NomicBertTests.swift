// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXEmbedders

struct NomicBertTests {

    @Test
    func testFullRoPESkipsLearnedPositions() throws {
        // NomicEmbedding skips learned position table when rotary_emb_fraction == 1.0
        // nomic-embed-text-v1.5 has rotary_emb_fraction == 1.0 and no learned position_embeddings.weight
        // tensor.
        // Loading the module unconditionally caused weight loading
        // to fail with "Key embeddings.position_embeddings.weight not found".
        let json = """
            {
              "vocab_size": 100,
              "n_embd": 32,
              "n_head": 4,
              "n_layer": 1,
              "max_position_embeddings": 2048,
              "rotary_emb_fraction": 1.0
            }
            """
        let config = try JSONDecoder().decode(
            NomicBertConfiguration.self, from: Data(json.utf8))
        let embedding = NomicEmbedding(config)

        #expect(embedding.positionEmbeddings == nil)
    }

    /// As in the reference NomicBertEmbeddings, only a model without rotary embeddings has a
    /// learned position table; partial rotary embeddings use none.
    @Test(arguments: [(0.0, true), (0.4, false)])
    func testOnlyModelsWithoutRoPEAllocateLearnedPositions(
        fraction: Double, allocates: Bool
    ) throws {
        let json = """
            {
              "vocab_size": 100,
              "n_embd": 32,
              "n_head": 4,
              "n_layer": 1,
              "max_position_embeddings": 512,
              "rotary_emb_fraction": \(fraction)
            }
            """
        let config = try JSONDecoder().decode(NomicBertConfiguration.self, from: Data(json.utf8))
        let embedding = NomicEmbedding(config)

        #expect((embedding.positionEmbeddings != nil) == allocates)
    }

    private func nomic(_ extra: String = "") throws -> NomicBertModel {
        let json = """
            {
              "vocab_size": 50, "n_embd": 32, "n_head": 4, "n_layer": 1, "n_inner": 64,
              "max_position_embeddings": 16, "max_trained_positions": 16,
              "rotary_emb_fraction": 1.0, "type_vocab_size": 2\(extra)
            }
            """
        return NomicBertModel(
            try JSONDecoder().decode(NomicBertConfiguration.self, from: Data(json.utf8)))
    }

    /// Rotary positions have no table to run past, so long inputs are not cut.
    @Test
    func rotaryNomicReadsPastMaxPositionEmbeddings() throws {
        let model = try nomic()
        let ids = MLXArray((0 ..< 20).map { Int32(3 + $0) }).reshaped(1, -1)

        #expect(model.maxPositionEmbeddings == nil)
        #expect(model(ids).hiddenStates!.dim(1) == 20)
    }

    /// The scaling factor only raises the base beyond the trained length.
    @Test
    func scalingFactorLeavesInputsWithinTheTrainedLengthUnchanged() throws {
        let plain = try nomic()
        let scaled = try nomic(#", "rotary_scaling_factor": 2.0"#)
        try scaled.update(parameters: plain.parameters(), verify: [.noUnusedKeys])
        let ids = MLXArray([Int32(3), 7, 9, 11, 13, 15]).reshaped(1, -1)

        let difference = abs(plain(ids).hiddenStates! - scaled(ids).hiddenStates!).max()
        #expect(difference.item(Float.self) < 1e-6)
    }

    /// Beyond the trained length the base becomes
    /// `base * (s * L / Lmax - (s - 1)) ^ (d / (d - 2))`, as in the reference.
    @Test
    func scalingFactorRaisesTheBaseBeyondTheTrainedLength() throws {
        // 20 tokens, a trained length of 16, a factor of 2, a head size of 8 and Nomic's
        // default base of 1000.
        let base = 1_000 * pow(Float(2 * 20) / 16 - 1, Float(8) / 6)
        let scaled = try nomic(#", "rotary_scaling_factor": 2.0"#)
        let expected = try nomic(#", "rotary_emb_base": \#(base)"#)
        let unscaled = try nomic()
        try expected.update(parameters: scaled.parameters(), verify: [.noUnusedKeys])
        try unscaled.update(parameters: scaled.parameters(), verify: [.noUnusedKeys])
        let ids = MLXArray((0 ..< 20).map { Int32(3 + $0) }).reshaped(1, -1)

        let output = scaled(ids).hiddenStates!
        let difference = abs(output - expected(ids).hiddenStates!).max().item(Float.self)
        let control = abs(output - unscaled(ids).hiddenStates!).max().item(Float.self)
        #expect(difference < 1e-5)
        #expect(control > 1e-3)
    }
}
