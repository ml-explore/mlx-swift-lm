// Copyright © 2026 Apple Inc.

import Foundation
import MLXLMCommon
import Testing

struct LFM2ParallelToolCallTests {
    private let twoCalls =
        "<|tool_call_start|>[get_weather(location='Paris'), current_time(timezone='UTC')]<|tool_call_end|>"

    @Test("both calls of one LFM2 block arrive in a single chunk")
    func bothCallsInOneChunk() {
        let processor = ToolCallProcessor(format: .lfm2)

        _ = processor.processChunk(twoCalls)
        processor.processEOS()

        #expect(processor.toolCalls.map(\.function.name) == ["get_weather", "current_time"])
    }

    @Test("both calls of one LFM2 block arrive while streaming")
    func bothCallsWhileStreaming() {
        let processor = ToolCallProcessor(format: .lfm2)

        var rest = Substring(twoCalls)
        while !rest.isEmpty {
            let piece = rest.prefix(7)
            rest = rest.dropFirst(piece.count)
            _ = processor.processChunk(String(piece))
        }
        processor.processEOS()

        #expect(processor.toolCalls.map(\.function.name) == ["get_weather", "current_time"])
    }

    /// The generation loop ends a stream through `processEOSOutputs`.
    @Test("both calls of a block without its end marker arrive in the ordered output")
    func bothCallsWithoutEndMarker() {
        let processor = ToolCallProcessor(format: .lfm2)

        var outputs = processor.processChunkOutputs(
            String(twoCalls.dropLast("<|tool_call_end|>".count)))
        outputs += processor.processEOSOutputs()

        let names = outputs.compactMap { output -> String? in
            guard case .toolCall(let call) = output else { return nil }
            return call.function.name
        }
        #expect(names == ["get_weather", "current_time"])
    }

    @Test("a block with one call still yields one call")
    func singleCallIsUnchanged() {
        let processor = ToolCallProcessor(format: .lfm2)

        _ = processor.processChunk(
            "<|tool_call_start|>[get_weather(location='Paris')]<|tool_call_end|>")
        processor.processEOS()

        #expect(processor.toolCalls.map(\.function.name) == ["get_weather"])
    }
}
