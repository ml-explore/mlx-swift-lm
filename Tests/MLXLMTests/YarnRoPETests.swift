// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// YaRN blends two frequency sets over a range of indices. A checkpoint says with
/// `truncate` whether the ends of that range are rounded to whole indices.
struct YarnRoPETests {
    /// gpt-oss: head size 64, base 150000, factor 32. The expected inverse
    /// frequencies are those of the model's reference implementation, which keeps
    /// the range fractional, and of the rounded range.
    private static let expected: [(truncate: Bool, inverseFrequencies: [Int: Float])] = [
        (false, [8: 0.0508132748, 9: 0.0317056962, 13: 0.00386035932, 17: 0.000129318701]),
        (true, [8: 0.0508132748, 9: 0.0316207523, 13: 0.00406955471, 17: 0.000227947796]),
    ]

    @Test(arguments: [false, true])
    func gptOSSAttentionFollowsTruncate(truncate: Bool) throws {
        let json = """
            {"model_type": "gpt_oss", "num_hidden_layers": 1, "num_local_experts": 1,
             "num_experts_per_tok": 1, "vocab_size": 8, "rms_norm_eps": 1e-5,
             "hidden_size": 64, "intermediate_size": 64, "head_dim": 64,
             "num_attention_heads": 2, "num_key_value_heads": 1, "rope_theta": 150000,
             "sliding_window": 128,
             "rope_scaling": {"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0,
                              "beta_slow": 1.0, "original_max_position_embeddings": 4096,
                              "truncate": \(truncate)}}
            """
        let config = try JSONDecoder().decode(GPTOSSConfiguration.self, from: Data(json.utf8))

        try expectFrequencies(AttentionBlock(config).rope, truncate: truncate)
    }

    @Test(arguments: [false, true])
    func initializeRopeFollowsTruncate(truncate: Bool) throws {
        var scaling: [String: StringOrNumber] = [
            "rope_type": .string("yarn"), "factor": .float(32), "beta_fast": .float(32),
            "beta_slow": .float(1), "original_max_position_embeddings": .int(4096),
        ]
        // Left out, the range is rounded.
        if !truncate { scaling["truncate"] = .bool(false) }
        let rope = initializeRope(
            dims: 64, base: 150_000, traditional: false, scalingConfig: scaling,
            maxPositionEmbeddings: 131_072)

        try expectFrequencies(rope, truncate: truncate)
    }

    /// Rotate pairs of (1, 0): the angle of each pair is the position times its
    /// inverse frequency.
    private func expectFrequencies(_ rope: any OffsetLayer, truncate: Bool) throws {
        // Far enough to tell the two apart, close enough that no angle wraps.
        let position = 60
        let x = concatenated([ones([1, 1, 1, 32]), zeros([1, 1, 1, 32])], axis: -1)
        let rotated = rope(x, offset: position).reshaped(2, 32)
        let angles = atan2(rotated[1], rotated[0]).asArray(Float.self)

        let expected = try #require(Self.expected.first { $0.truncate == truncate })
        for (index, inverseFrequency) in expected.inverseFrequencies {
            let angle = Float(position) * inverseFrequency
            #expect(abs(angles[index] - angle) < 1e-4, "pair \(index)")
        }
    }
}
