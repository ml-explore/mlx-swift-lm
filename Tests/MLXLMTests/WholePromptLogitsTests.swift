// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

// The row trim acts on `QuantizedEmbedding` and `QuantizedLinear` only, so a model whose
// head is one of these subclasses projects every row with the same weights.
private final class FullRowsEmbedding: QuantizedEmbedding {}
private final class FullRowsLinear: QuantizedLinear {}

/// Models that forward a whole prompt at once may project fewer rows onto the vocabulary,
/// but the last row and the cache must match a model that projects every row.
final class WholePromptLogitsTests: XCTestCase {
    private let lengths = [96, 97, 200, 513, 700]

    /// Quantize the token table and the head to 4 bits.
    private func quantizeHead(_ model: Module, trimmable: Bool) {
        quantize(
            model: model, groupSize: 32, bits: 4,
            filter: { path, _ in path.hasSuffix("embed_tokens") || path.hasSuffix("lm_head") },
            apply: { layer, groupSize, bits in
                if trimmable {
                    return quantizeSingle(layer: layer, groupSize: groupSize, bits: bits)
                }
                if let embedding = layer as? Embedding {
                    return FullRowsEmbedding(embedding, groupSize: groupSize, bits: bits)
                }
                if let linear = layer as? Linear {
                    return FullRowsLinear(linear, groupSize: groupSize, bits: bits)
                }
                return nil
            })
        eval(model)
    }

    /// The same random weights twice: one model the trim applies to, one it does not.
    private func pair<Model: Module>(_ make: () throws -> Model) rethrows -> (Model, Model) {
        let trimmed = try withRandomState(MLXRandom.RandomState(seed: 17)) { try make() }
        let full = try withRandomState(MLXRandom.RandomState(seed: 17)) { try make() }
        quantizeHead(trimmed, trimmable: true)
        quantizeHead(full, trimmable: false)
        return (trimmed, full)
    }

    private func tokens(_ count: Int, vocabulary: Int) -> MLXArray {
        MLXArray((0 ..< count).map { Int32(($0 * 37 + 11) % vocabulary) }).reshaped(1, count)
    }

    private func assertSameLastRowAndCache(
        _ trimmed: LMOutput, _ trimmedCache: [KVCache], _ full: LMOutput, _ fullCache: [KVCache],
        length: Int, _ name: String, file: StaticString = #filePath, line: UInt = #line
    ) {
        let message = "\(name) length=\(length)"
        XCTAssertEqual(full.logits.dim(1), length, message, file: file, line: line)
        if length >= 97 {
            XCTAssertLessThanOrEqual(trimmed.logits.dim(1), 96, message, file: file, line: line)
        }
        XCTAssertTrue(
            allClose(
                trimmed.logits[0..., -1, 0...], full.logits[0..., -1, 0...], rtol: 0, atol: 0
            ).item(Bool.self), "last row differs: \(message)", file: file, line: line)
        XCTAssertEqual(trimmedCache.count, fullCache.count, message, file: file, line: line)
        for (a, b) in zip(trimmedCache, fullCache) {
            XCTAssertEqual(a.offset, b.offset, message, file: file, line: line)
            for (x, y) in zip(a.state, b.state) {
                XCTAssertTrue(
                    allClose(x, y, rtol: 0, atol: 0).item(Bool.self),
                    "cache differs: \(message)", file: file, line: line)
            }
        }
    }

    private func logits(_ result: PrepareResult) throws -> LMOutput {
        guard case .logits(let output) = result else {
            XCTFail("expected logits from prepare")
            throw CancellationError()
        }
        return output
    }

    func testGemma3nText() throws {
        var values = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: JSONEncoder().encode(Gemma3nTextConfiguration())) as? [String: Any])
        values.merge([
            "hidden_size": 64, "num_hidden_layers": 6,
            "intermediate_size": Array(repeating: 64, count: 6),
            "num_attention_heads": 2, "head_dim": 32, "vocab_size": 256,
            "num_key_value_heads": 1, "num_kv_shared_layers": 2,
            "vocab_size_per_layer_input": 256, "hidden_size_per_layer_input": 16,
            "altup_num_inputs": 2, "laurel_rank": 8, "sliding_window": 4,
            "layer_types": [
                "sliding_attention", "full_attention", "sliding_attention", "full_attention",
                "sliding_attention", "full_attention",
            ],
            "activation_sparsity_pattern": Array(repeating: 0, count: 6),
        ]) { _, new in new }
        let configuration = try JSONDecoder().decode(
            Gemma3nTextConfiguration.self, from: JSONSerialization.data(withJSONObject: values))
        let (trimmed, full) = pair { Gemma3nTextModel(config: configuration) }

        for length in lengths {
            let text = LMInput.Text(tokens: tokens(length, vocabulary: 256))
            let trimmedCache = try trimmed.newCache(parameters: nil)
            let fullCache = try full.newCache(parameters: nil)
            assertSameLastRowAndCache(
                trimmed.nextTokenLogits(text, cache: trimmedCache, state: nil), trimmedCache,
                full.nextTokenLogits(text, cache: fullCache, state: nil), fullCache,
                length: length, "Gemma3nText")
            // The regular forward still projects every row.
            XCTAssertEqual(trimmed(text.tokens, cache: nil).dim(1), length)
        }
    }

    func testPaliGemma() throws {
        let configuration = try JSONDecoder().decode(
            PaliGemmaConfiguration.self,
            from: Data(
                """
                {"model_type":"paligemma","vocab_size":256,"ignore_index":-100,
                 "image_token_index":255,"hidden_size":64,"pad_token_id":0,
                 "text_config":{"model_type":"gemma","hidden_size":64,"num_hidden_layers":2,
                  "intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":1,
                  "vocab_size":256},
                 "vision_config":{"model_type":"siglip_vision_model","hidden_size":32,
                  "num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":2,
                  "patch_size":14,"projection_dim":64,"image_size":28}}
                """.utf8))
        let (trimmed, full) = pair { PaliGemma(configuration) }
        let pixels = withRandomState(MLXRandom.RandomState(seed: 3)) {
            MLXRandom.normal([1, 3, 28, 28])
        }

        for length in lengths {
            // Four image tokens, one per patch, then text that avoids the pad and image ids.
            let text = (tokens(length - 4, vocabulary: 200) + 1).asType(.int32)
            let ids = concatenated(
                [MLXArray([Int32](repeating: 255, count: 4))[.newAxis], text], axis: 1)
            let input = LMInput(
                text: .init(tokens: ids, mask: MLXArray.ones(like: ids)),
                image: .init(pixels: pixels))
            let trimmedCache = try trimmed.newCache(parameters: nil)
            let fullCache = try full.newCache(parameters: nil)
            assertSameLastRowAndCache(
                try logits(
                    trimmed.prepare(input, cache: trimmedCache, state: nil, prefill: .init())),
                trimmedCache,
                try logits(full.prepare(input, cache: fullCache, state: nil, prefill: .init())),
                fullCache, length: length, "PaliGemma")
        }
    }

    func testQwen3VLMoE() throws {
        let vision = """
            {"model_type":"qwen3_vl_moe","depth":2,"hidden_size":32,"intermediate_size":64,
             "out_hidden_size":64,"num_heads":2,"patch_size":16,"spatial_merge_size":2,
             "temporal_patch_size":2,"num_position_embeddings":64}
            """
        for tied in [true, false] {
            let configuration = try JSONDecoder().decode(
                Qwen3VLMoEConfiguration.self,
                from: Data(
                    """
                    {"model_type":"qwen3_vl_moe","image_token_id":250,"video_token_id":251,
                     "vision_start_token_id":252,"vision_end_token_id":253,"vocab_size":256,
                     "text_config":{"model_type":"qwen3_vl_moe","hidden_size":64,
                      "num_hidden_layers":2,"intermediate_size":128,"num_attention_heads":4,
                      "num_key_value_heads":2,"head_dim":16,"vocab_size":256,
                      "max_position_embeddings":4096,"rms_norm_eps":1e-6,"rope_theta":100000.0,
                      "num_experts":2,"num_experts_per_tok":1,"decoder_sparse_step":1,
                      "mlp_only_layers":[],"moe_intermediate_size":32,
                      "tie_word_embeddings":\(tied),
                      "rope_scaling":{"rope_type":"default","mrope_section":[4,2,2]}},
                     "vision_config":\(vision)}
                    """.utf8))
            let (trimmed, full) = pair { Qwen3VLMoE(configuration) }

            for length in lengths {
                let input = LMInput(text: .init(tokens: tokens(length, vocabulary: 200)))
                let trimmedCache = try trimmed.newCache(parameters: nil)
                let fullCache = try full.newCache(parameters: nil)
                assertSameLastRowAndCache(
                    try logits(
                        trimmed.prepare(input, cache: trimmedCache, state: nil, prefill: .init())),
                    trimmedCache,
                    try logits(
                        full.prepare(input, cache: fullCache, state: nil, prefill: .init())),
                    fullCache, length: length, "Qwen3VLMoE tied=\(tied)")
                // The regular forward still projects every row.
                XCTAssertEqual(
                    trimmed(input.text, cache: nil, state: nil).logits.dim(1), length)
            }
        }
    }
}
