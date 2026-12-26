// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXVLM

final class Qwen25VLVisionBlockTests: XCTestCase {

    /// Patches of 2 pixels, so that embedding them takes little memory.
    private func makeModel() throws -> Qwen25VL {
        let json = """
            {
                "model_type": "qwen2_5_vl", "hidden_size": 64, "num_hidden_layers": 1,
                "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6, "vocab_size": 512, "max_position_embeddings": 4096,
                "rope_theta": 1000000.0, "tie_word_embeddings": false,
                "sliding_window": 32768, "use_sliding_window": false, "max_window_layers": 2,
                "image_token_id": 500, "video_token_id": 501, "vision_start_token_id": 502,
                "vision_end_token_id": 503, "vision_token_id": 504,
                "rope_scaling": { "type": "mrope", "mrope_section": [2, 3, 3] },
                "vision_config": {
                    "depth": 2, "hidden_size": 128, "intermediate_size": 128,
                    "out_hidden_size": 64, "num_heads": 2, "patch_size": 2,
                    "spatial_patch_size": 2, "spatial_merge_size": 2,
                    "temporal_patch_size": 2, "window_size": 16,
                    "fullatt_block_indexes": [1], "tokens_per_second": 2, "in_chans": 3
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen25VLConfiguration.self, from: Data(json.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 25)) {
            let model = Qwen25VL(config)
            model.apply { $0.dtype.isFloatingPoint ? $0.asType(.float16) : $0 }
            eval(model)
            return model
        }
    }

    private func logits(_ model: Qwen25VL, pixels: MLXArray, grid: THW) throws -> MLXArray {
        let tokens = [502] + Array(repeating: 501, count: grid.product / 4) + [503, 1]
        let result = try model.prepare(
            LMInput(
                text: .init(tokens: MLXArray(tokens)[.newAxis]),
                video: .init(pixels: pixels, frames: [grid])),
            cache: try model.newCache(parameters: nil), state: nil,
            prefill: PrefillParameters())
        guard case .logits(let output) = result else {
            throw XCTSkip("the model returned tokens")
        }
        return output.logits
    }

    /// Runs of equal blocks are batched, so the lengths mix runs with single blocks.
    func testBlocksMatchTheMaskedAttention() {
        let boundaries = [0, 16, 32, 40, 44, 60, 76, 92, 96]
        let rows = 96
        let parts = (0 ..< 3).map { MLXRandom.normal([rows, 2, 64], key: MLXRandom.key($0)) }

        var mask = MLXArray.zeros([rows, rows], dtype: .bool)
        for (start, end) in zip(boundaries, boundaries.dropFirst()) {
            mask[start ..< end, start ..< end] = MLXArray(true)
        }
        let whole = parts.map { $0[.newAxis].transposed(0, 2, 1, 3) }
        let expected = MLXFast.scaledDotProductAttention(
            queries: whole[0], keys: whole[1], values: whole[2], scale: 0.125,
            mask: .array(mask)
        )
        .transposed(0, 2, 1, 3).reshaped(rows, -1)

        let output = qwen2VLSegmentedVisionAttention(
            queries: parts[0], keys: parts[1], values: parts[2], scale: 0.125,
            cuSeqlens: boundaries)

        XCTAssertEqual(output.shape, [rows, 128])
        XCTAssertTrue(allClose(output, expected, rtol: 1e-4, atol: 1e-5).item(Bool.self))
    }

    /// One mask over the 18432 patches of this video takes 680 MB.
    func testVideoMemoryDoesNotGrowWithTheSquareOfThePatches() throws {
        let model = try makeModel()
        let grid = THW(8, 36, 64)
        let pixels = MLXArray.zeros([grid.product, 3 * 2 * 2 * 2], dtype: .float16)
        eval(pixels)

        Memory.clearCache()
        let before = Memory.activeMemory
        Memory.peakMemory = 0
        eval(try logits(model, pixels: pixels, grid: grid))

        XCTAssertLessThan(Memory.peakMemory - before, 680_000_000)
    }
}
