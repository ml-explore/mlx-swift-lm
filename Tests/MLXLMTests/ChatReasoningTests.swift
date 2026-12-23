import MLXLMCommon
import MLXVLM
import Testing

struct ChatReasoningTests {
    @Test("An assistant turn's reasoning reaches the chat template")
    func assistantReasoning() {
        let chat: [Chat.Message] = [
            .user("2 + 2?"), .assistant("4", reasoning: "Two and two."), .assistant("Done."),
            .assistant("Bye.", reasoning: ""),
        ]
        for generator: any MessageGenerator in [
            DefaultMessageGenerator(), Qwen3VLMessageGenerator(), Gemma4MessageGenerator(),
        ] {
            let messages = generator.generate(messages: chat)
            #expect(messages[1]["reasoning_content"] as? String == "Two and two.")
            #expect(messages[2]["reasoning_content"] == nil)
            #expect(messages[3]["reasoning_content"] == nil)
        }
    }
}
