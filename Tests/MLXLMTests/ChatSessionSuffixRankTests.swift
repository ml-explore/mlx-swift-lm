// Copyright © 2026 Apple Inc.
//
// A turn that reuses the cache prefills only the prompt's suffix. These tests run
// two turns through `ChatSession` and check the second turn's first logits against
// a cold session holding the same history. Qwen VL processors emit [1, L], and
// these models used to take a rank-1 suffix on a warm cache the wrong way:
// Qwen2-VL and Qwen2.5-VL dropped the rope delta, Qwen3-VL-MoE trapped.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

@Suite("ChatSession suffix rank")
struct ChatSessionSuffixRankTests {

    @Test("Qwen2.5-VL text turn after an image turn matches a cold session")
    func qwen25VLTextAfterImage() async throws {
        let model = try Self.qwen25VL()
        let tokenizer = ChatTokenizer(keepsReplies: true)
        let processor = Qwen25VLProcessor(
            try JSONDecoder().decode(
                Qwen25VLProcessorConfiguration.self, from: Data(Self.processorJSON.utf8)),
            tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen25vl"), model: model,
            processor: processor, tokenizer: tokenizer)
        let image = UserInput.Image.ciImage(
            CIImage(color: .gray).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64)))
        let processing = UserInput.Processing(minPixels: 4096, maxPixels: 4096)

        let warm = Turns(context: context, processing: processing)
        let reply = try await warm.session.respond(to: "look", image: image)
        let (warmLogits, cachedTokens) = try await warm.secondTurn()
        #expect(cachedTokens > 0)

        let cold = Turns(
            context: context, processing: processing,
            history: [.user("look", images: [image]), .assistant(reply)])
        let (coldLogits, _) = try await cold.secondTurn()

        #expect(maxAbsDiff(warmLogits, coldLogits) <= MatmulPrecision.splitTolerance)
    }

    @Test(
        "Qwen3-VL-MoE second text turn matches a cold session",
        arguments: [true, false])
    func qwen3VLMoESecondTurn(keepsReplies: Bool) async throws {
        let model = try Self.qwen3VLMoE()
        // A template that drops past replies makes the session trim its cache back.
        let tokenizer = ChatTokenizer(keepsReplies: keepsReplies)
        let processor = Qwen3VLProcessor(
            try JSONDecoder().decode(
                Qwen3VLProcessorConfiguration.self, from: Data(Self.processorJSON.utf8)),
            tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3vlmoe"), model: model,
            processor: processor, tokenizer: tokenizer)

        let warm = Turns(context: context)
        let reply = try await warm.session.respond(to: "first")
        let (warmLogits, cachedTokens) = try await warm.secondTurn()
        #expect(cachedTokens > 0)

        let cold = Turns(context: context, history: [.user("first"), .assistant(reply)])
        let (coldLogits, _) = try await cold.secondTurn()

        #expect(maxAbsDiff(warmLogits, coldLogits) <= MatmulPrecision.splitTolerance)
    }

    // MARK: - Setup

    private static let processorJSON = """
        {
          "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
          "min_pixels": 4096, "max_pixels": 4096, "merge_size": 2,
          "patch_size": 16, "temporal_patch_size": 2,
          "image_processor_type": "Qwen2VLImageProcessor"
        }
        """

    private static func qwen25VL() throws -> Qwen25VL {
        let config = try JSONDecoder().decode(
            Qwen25VLConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "qwen2_5_vl", "hidden_size": 64, "num_hidden_layers": 2,
                    "intermediate_size": 128, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "vocab_size": 512,
                    "max_position_embeddings": 4096, "rope_theta": 1000000.0,
                    "rope_traditional": false, "tie_word_embeddings": false,
                    "sliding_window": 32768, "use_sliding_window": false,
                    "max_window_layers": 2, "image_token_id": 500, "video_token_id": 501,
                    "vision_start_token_id": 502, "vision_end_token_id": 503,
                    "vision_token_id": 504,
                    "rope_scaling": { "type": "mrope", "mrope_section": [2, 3, 3] },
                    "vision_config": {
                        "depth": 2, "hidden_size": 32, "intermediate_size": 64,
                        "out_hidden_size": 64, "num_heads": 2, "patch_size": 16,
                        "spatial_patch_size": 16, "spatial_merge_size": 2,
                        "temporal_patch_size": 2, "window_size": 64,
                        "fullatt_block_indexes": [1], "tokens_per_second": 2, "in_chans": 3
                    }
                }
                """.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen25VL(config) }
    }

    private static func qwen3VLMoE() throws -> Qwen3VLMoE {
        let config = try JSONDecoder().decode(
            Qwen3VLMoEConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "qwen3_vl_moe", "image_token_id": 500, "video_token_id": 501,
                    "vision_start_token_id": 502, "vision_end_token_id": 503,
                    "vocab_size": 512,
                    "text_config": {
                        "model_type": "qwen3_vl_moe", "hidden_size": 64,
                        "num_hidden_layers": 4, "intermediate_size": 128,
                        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                        "vocab_size": 512, "max_position_embeddings": 4096,
                        "rms_norm_eps": 1e-6, "rope_theta": 100000.0, "num_experts": 2,
                        "num_experts_per_tok": 1, "decoder_sparse_step": 1,
                        "mlp_only_layers": [], "moe_intermediate_size": 32,
                        "rope_scaling": { "rope_type": "default", "mrope_section": [4, 2, 2] }
                    },
                    "vision_config": {
                        "model_type": "qwen3_vl_moe", "depth": 2, "hidden_size": 32,
                        "intermediate_size": 64, "out_hidden_size": 64, "num_heads": 2,
                        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
                        "num_position_embeddings": 64
                    }
                }
                """.utf8))
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen3VLMoE(config) }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }
}

/// A session that records the logits of every step, so a turn's first entry is its
/// prompt's last position.
private struct Turns {
    let session: ChatSession
    let logits = LogitsBox()

    init(
        context: ModelContext, processing: UserInput.Processing = .init(),
        history: [Chat.Message] = []
    ) {
        let logits = logits
        session = ChatSession(
            context, history: history,
            generateParameters: GenerateParameters(maxTokens: 3, temperature: 0),
            components: GenerationComponents(logitProcessorFactory: {
                CapturingProcessor(box: logits)
            }),
            processing: processing)
    }

    /// Runs the turn "second" and returns its first logits and the prompt tokens it reused.
    func secondTurn() async throws -> (MLXArray, Int) {
        logits.reset()
        var cachedTokens = -1
        for try await item in session.streamDetails(to: "second") {
            if let info = item.info { cachedTokens = info.cachedPromptTokenCount }
        }
        return (try #require(logits.first), cachedTokens)
    }
}

/// Renders Qwen's vision tags as the tiny models' ids (502, 500, 503); every other id
/// round-trips through a private-use scalar, so a reply re-renders as the same tokens.
private struct ChatTokenizer: Tokenizer {
    /// When false, past replies render empty, as templates that strip reasoning do.
    let keepsReplies: Bool

    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = []
        var rest = Substring(text)
        let tags = [("<|vision_start|>", 502), ("<|image_pad|>", 500), ("<|vision_end|>", 503)]
        while let scalar = rest.unicodeScalars.first {
            if let (tag, id) = tags.first(where: { rest.hasPrefix($0.0) }) {
                ids.append(id)
                rest = rest.dropFirst(tag.count)
            } else {
                let value = Int(scalar.value) - 0xE000
                ids.append((0 ..< 512).contains(value) ? value : Int(scalar.value) % 400 + 1)
                rest = Substring(rest.unicodeScalars.dropFirst())
            }
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.compactMap { UnicodeScalar(0xE000 + $0) }))
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { UnicodeScalar(0xE000 + id).map(String.init) }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var ids: [Int] = []
        for message in messages {
            let isAssistant = message["role"] as? String == "assistant"
            ids.append(isAssistant ? 494 : 490)
            if !isAssistant || keepsReplies {
                for part in message["content"] as? [[String: any Sendable]] ?? [] {
                    if part["type"] as? String == "image" {
                        ids += encode(
                            text: "<|vision_start|><|image_pad|><|vision_end|>",
                            addSpecialTokens: false)
                    } else {
                        ids += encode(text: part["text"] as? String ?? "", addSpecialTokens: false)
                    }
                }
            }
            ids.append(isAssistant ? 493 : 492)
        }
        return ids + [494]
    }
}

private final class LogitsBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [MLXArray] = []

    func append(_ logits: MLXArray) { lock.withLock { stored.append(logits) } }
    func reset() { lock.withLock { stored.removeAll() } }
    var first: MLXArray? { lock.withLock { stored.first } }
}

private struct CapturingProcessor: LogitProcessor {
    let box: LogitsBox

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        box.append(logits)
        // Keep sampled ids clear of the special ids, so the reply re-renders as the same tokens.
        return which(MLXArray(0 ..< 512) .< 480, logits, MLXArray(-Float.infinity))
    }

    mutating func didSample(token: MLXArray) {}
}
