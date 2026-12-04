import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers
import XCTest

/// Live verification of `mlx-community/Qwen4-35B-A3B-4bit-text` against Python `mlx-lm`.
///
/// Set `MLX_QWEN4_MOE_CHECKPOINT` to the snapshot directory and `MLX_QWEN4_MOE_REFERENCE_FILE`
/// to the JSON reference emitted by `mlx-lm`.
final class Qwen4MoeCheckpointTests: XCTestCase {
    private let tokenizerLoader = #huggingFaceTokenizerLoader()

    private struct LiveCase: Decodable {
        let promptIds: [Int]
        let prefillLastTop5Ids: [Int]
        let greedy16Ids: [Int]?
        let greedy32Ids: [Int]?

        enum CodingKeys: String, CodingKey {
            case promptIds = "prompt_ids"
            case prefillLastTop5Ids = "prefill_last_top5_ids"
            case greedy16Ids = "greedy_16_ids"
            case greedy32Ids = "greedy_32_ids"
        }
    }

    private struct LiveReference: Decodable {
        let raw19: LiveCase
        let chatEffortOff: LiveCase

        enum CodingKeys: String, CodingKey {
            case raw19 = "raw_19"
            case chatEffortOff = "chat_effort_off"
        }
    }

    func testPublishedQwen435BA3BMatchesPythonGreedy() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let ckptPath = env["MLX_QWEN4_MOE_CHECKPOINT"],
            let refPath = env["MLX_QWEN4_MOE_REFERENCE_FILE"]
        else {
            throw XCTSkip(
                "Set MLX_QWEN4_MOE_CHECKPOINT and MLX_QWEN4_MOE_REFERENCE_FILE to run this test")
        }

        let ref = try JSONDecoder().decode(
            LiveReference.self, from: Data(contentsOf: URL(filePath: refPath)))
        let context = try await LLMModelFactory.shared.load(
            from: URL(filePath: ckptPath), using: tokenizerLoader)
        let model = try XCTUnwrap(context.model as? Qwen4ExpModel)
        XCTAssertEqual(context.configuration.toolCallFormat, .xmlFunction)
        XCTAssertEqual(context.configuration.reasoningConfig, QwenReasoningProtocol.tagged)

        let question = "What is the capital of France? Answer in one short sentence."
        for effort in ["xhigh", "high", "low", "off"] {
            let prepared = try await context.processor.prepare(
                input: UserInput(
                    chat: [.user(question)],
                    additionalContext: ["reasoning_effort": effort]))
            let ids = prepared.text.tokens.asArray(Int.self)
            if effort == "off" {
                XCTAssertEqual(ids, ref.chatEffortOff.promptIds)
            }
        }

        func greedy(_ promptIds: [Int], steps: Int) throws -> [Int] {
            let cache = try model.newCache(parameters: nil)
            let input = MLXArray(promptIds.map(Int32.init)).reshaped(1, -1)
            var logits = model(input, cache: cache)[0, -1].asType(.float32)
            eval(logits)
            var generated: [Int] = []
            for _ in 0 ..< steps {
                let next = argMax(logits, axis: -1)
                generated.append(next.item(Int.self))
                logits = model(next.reshaped(1, 1), cache: cache)[0, -1].asType(.float32)
                eval(logits)
            }
            return generated
        }

        let expectedRaw19 = try XCTUnwrap(ref.raw19.greedy16Ids)
        XCTAssertEqual(
            try greedy(ref.raw19.promptIds, steps: 8),
            Array(expectedRaw19.prefix(8)))

        let endOfTurn = try XCTUnwrap(context.tokenizer.convertTokenToId("<|im_end|>"))
        let expectedChat = try XCTUnwrap(ref.chatEffortOff.greedy32Ids)
        let count = (expectedChat.firstIndex(of: endOfTurn).map { $0 + 1 }) ?? expectedChat.count
        XCTAssertEqual(
            try greedy(ref.chatEffortOff.promptIds, steps: count),
            Array(expectedChat.prefix(count)))
    }
}
