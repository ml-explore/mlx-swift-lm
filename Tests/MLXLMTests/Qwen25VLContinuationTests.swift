// Copyright © 2026 Apple Inc.
//
// Equivalence tests for Qwen2.5-VL and Qwen2-VL windowed prefill and warm
// (cached-prefix) continuation, on tiny random-weight models so they run in CI
// without downloads. The invariant under test mirrors Qwen35ContinuationTests:
// however a prompt reaches the KV cache — one shot, windowed chunks, or split
// across a warm continuation — the next-token logits must match, because M-RoPE
// positions must be anchored at the cache offset (plus the carried rope delta),
// never restarted at zero. Image prompts must also keep the cache in the model dtype.

import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

final class Qwen25VLContinuationTests: XCTestCase {

    // MARK: - Tiny models

    private func makeTinyQwen25VL() throws -> Qwen25VL {
        let json = """
            {
                "model_type": "qwen2_5_vl",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 512,
                "max_position_embeddings": 4096,
                "rope_theta": 1000000.0,
                "rope_traditional": false,
                "tie_word_embeddings": false,
                "sliding_window": 32768,
                "use_sliding_window": false,
                "max_window_layers": 2,
                "image_token_id": 500,
                "video_token_id": 501,
                "vision_start_token_id": 502,
                "vision_end_token_id": 503,
                "vision_token_id": 504,
                "rope_scaling": {
                    "type": "mrope",
                    "mrope_section": [2, 3, 3]
                },
                "vision_config": {
                    "depth": 2,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "window_size": 64,
                    "fullatt_block_indexes": [1],
                    "tokens_per_second": 2,
                    "in_chans": 3
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen25VLConfiguration.self, from: Data(json.utf8))
        return Qwen25VL(config)
    }

    private func makeTinyQwen2VL() throws -> Qwen2VL {
        let json = """
            {
                "model_type": "qwen2_vl",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 512,
                "max_position_embeddings": 4096,
                "rope_theta": 1000000.0,
                "rope_traditional": false,
                "tie_word_embeddings": false,
                "image_token_id": 500,
                "video_token_id": 501,
                "rope_scaling": {
                    "type": "mrope",
                    "mrope_section": [2, 3, 3]
                },
                "vision_config": {
                    "depth": 2,
                    "embed_dim": 32,
                    "hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "mlp_ratio": 2.0,
                    "spatial_patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "in_channels": 3
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen2VLConfiguration.self, from: Data(json.utf8))
        return Qwen2VL(config)
    }

    // MARK: - Shared assertions

    /// The Qwen2 family and Qwen2.5-VL share the tiny-model token ids.
    private let continuation = ContinuationAssertions(
        imageTokenId: 500, visionStartTokenId: 502)

    /// M-RoPE computes cos and sin in float32. Without a cast back, an image prompt caches
    /// float32 keys, and every later layer runs and caches in float32 too.
    private func assertImagePromptKeepsCacheDtype<M: LanguageModel>(
        _ model: M, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.float16) : $0 }
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let tokens = concatenated(
                [continuation.textTokens(10), continuation.imageRun(), continuation.textTokens(8)],
                axis: 1)
            let cache = try model.newCache(parameters: nil)
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens), image: continuation.image()),
                cache: cache, state: nil, prefill: PrefillParameters())
            let (_, state) = try continuation.lastLogits(result)
            let step = model(
                LMInput.Text(tokens: continuation.textTokens(1)), cache: cache, state: state)
            eval(step.logits)

            for layer in cache {
                XCTAssertEqual(
                    layer.state.map(\.dtype), [.float16, .float16], file: file, line: line)
            }
        }
    }

    /// A decode step after an image prefill runs the fused `RoPE` at cache offset plus rope
    /// delta. It must match the same token prefilled with the image in one forward, which
    /// builds its M-RoPE cos/sin from position ids. The prompt is shorter than one prefill
    /// window, so that forward takes the position-id path. The paths split the attention and
    /// round cos/sin differently, so they agree to `splitTolerance`, not bitwise; the image
    /// makes the rope delta nonzero, so a decode that ignored it would miss by far more.
    private func assertImageDecodeMatchesFullPrefill<M: LanguageModel>(
        _ model: M, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        try withRandomState(MLXRandom.RandomState(seed: 5)) {
            let image = continuation.image()
            let prefix = concatenated(
                [continuation.textTokens(10), continuation.imageRun(), continuation.textTokens(8)],
                axis: 1)
            let next = continuation.textTokens(1, seed: 9)

            let decodeCache = try model.newCache(parameters: nil)
            let (_, state) = try continuation.lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: prefix), image: image),
                    cache: decodeCache, state: nil, prefill: PrefillParameters()))
            let decoded = model(
                LMInput.Text(tokens: next), cache: decodeCache, state: state
            ).logits[0..., -1, 0...]

            let fullCache = try model.newCache(parameters: nil)
            let (full, _) = try continuation.lastLogits(
                model.prepare(
                    LMInput(
                        text: .init(tokens: concatenated([prefix, next], axis: 1)), image: image),
                    cache: fullCache, state: nil, prefill: PrefillParameters()))

            eval(decoded, full)
            XCTAssertLessThanOrEqual(
                continuation.maxAbsDiff(decoded, full), MatmulPrecision.splitTolerance,
                "image decode step diverged from the full prefill", file: file, line: line)
        }
    }

    // MARK: - Qwen2.5-VL

    func testQwen25VLWarmTextContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmTextContinuation(makeTinyQwen25VL())
    }

    func testQwen25VLWarmImageContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmImageContinuation(makeTinyQwen25VL())
    }

    func testQwen25VLSplitMediaSuffixContinuationMatchesFullPrefill() throws {
        try continuation.assertSplitMediaSuffixContinuation(makeTinyQwen25VL())
    }

    func testQwen25VLSplitTextSuffixContinuationMatchesFullPrefill() throws {
        try continuation.assertSplitTextSuffixContinuation(makeTinyQwen25VL())
    }

    func testQwen25VLImageMidContinuationResumeState() throws {
        try continuation.assertImageMidContinuationResumeState(makeTinyQwen25VL())
    }

    func testQwen25VLRewoundStateContinuationMatchesFullPrefill() throws {
        try continuation.assertRewoundStateContinuation(makeTinyQwen25VL())
    }

    func testQwen25VLRewoundStateKeepsThePrefixMediaDelta() throws {
        try continuation.assertRewoundStateKeepsThePrefixMediaDelta(makeTinyQwen25VL())
    }

    func testQwen25VLWindowedPrefillMatchesSingleShot() throws {
        try continuation.assertWindowedTextPrefill(makeTinyQwen25VL())
    }

    func testQwen25VLWindowedImagePrefillMatchesSingleShot() throws {
        try continuation.assertWindowedImagePrefill(makeTinyQwen25VL())
    }

    /// Through the `PreparedInputSplitting` conformance, so the config-derived token
    /// ids and merge size are exercised alongside the split itself.
    func testQwen25VLAppendOnlyMediaSplitMatchesFullPrefill() throws {
        let model = try makeTinyQwen25VL()
        try continuation.assertAppendOnlyMediaSplit(
            model,
            split: { (model as PreparedInputSplitting).splitPreparedInput($0, droppingFirst: $1) },
            expectsIsolation: true)
    }

    func testQwen25VLImagePromptKeepsCacheDtype() throws {
        try assertImagePromptKeepsCacheDtype(makeTinyQwen25VL())
    }

    func testQwen25VLImageDecodeMatchesFullPrefill() throws {
        try assertImageDecodeMatchesFullPrefill(makeTinyQwen25VL())
    }

    // MARK: - Qwen2-VL

    func testQwen2VLWarmTextContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmTextContinuation(makeTinyQwen2VL())
    }

    func testQwen2VLWarmImageContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmImageContinuation(makeTinyQwen2VL())
    }

    func testQwen2VLImageMidContinuationResumeState() throws {
        try continuation.assertImageMidContinuationResumeState(makeTinyQwen2VL())
    }

    func testQwen2VLRewoundStateContinuationMatchesFullPrefill() throws {
        try continuation.assertRewoundStateContinuation(makeTinyQwen2VL())
    }

    func testQwen2VLRewoundStateKeepsThePrefixMediaDelta() throws {
        try continuation.assertRewoundStateKeepsThePrefixMediaDelta(makeTinyQwen2VL())
    }

    func testQwen2VLWindowedPrefillMatchesSingleShot() throws {
        try continuation.assertWindowedTextPrefill(makeTinyQwen2VL())
    }

    func testQwen2VLWindowedImagePrefillMatchesSingleShot() throws {
        try continuation.assertWindowedImagePrefill(makeTinyQwen2VL())
    }

    func testQwen2VLImagePromptKeepsCacheDtype() throws {
        try assertImagePromptKeepsCacheDtype(makeTinyQwen2VL())
    }

    func testQwen2VLImageDecodeMatchesFullPrefill() throws {
        try assertImageDecodeMatchesFullPrefill(makeTinyQwen2VL())
    }

    /// `Qwen2VL` vision attention stays inside each image, so the split is exact.
    /// `Qwen2VL` does not conform, so the split runs through `QwenVL` directly.
    func testQwen2VLAppendOnlyMediaSplitMatchesFullPrefill() throws {
        let model = try makeTinyQwen2VL()
        try continuation.assertAppendOnlyMediaSplit(
            model,
            split: {
                QwenVL.splitPreparedInput(
                    $0,
                    droppingFirst: $1,
                    imageTokenId: model.config.baseConfiguration.imageTokenId,
                    videoTokenId: model.config.baseConfiguration.videoTokenId,
                    mergeSize: model.config.visionConfiguration.spatialMergeSize)
            },
            expectsIsolation: true)
    }
}
