// Copyright © 2026 Apple Inc.

import Foundation
import IntegrationTestHelpers
import MLX
import MLXLLM
import MLXLMCommon
import Testing

extension ModelLoadingSuite {
    @Suite(.serialized) struct ToolCallIntegrationTests {}
}

extension ModelLoadingSuite.ToolCallIntegrationTests {

    // MARK: - LFM2

    @Test func lfm2FormatAutoDetection() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm2))
        try await ToolCallTests.lfm2FormatAutoDetection(container: container)
    }

    @Test func lfm2EndToEnd() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm2))
        try await ToolCallTests.lfm2EndToEndGeneration(container: container)
    }

    // MARK: - GLM4

    @Test func glm4FormatAutoDetection() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.glm4))
        try await ToolCallTests.glm4FormatAutoDetection(container: container)
    }

    // GLM-4-9B-0414 emits a markerless `get_weather\n{json-args}` call, which
    // the .glm4 processor anchors on the declared tool names.
    @Test func glm4EndToEnd() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.glm4))
        try await ToolCallTests.glm4EndToEndGeneration(container: container)
    }

    // MARK: - LFM3

    // LFM3 writes the same XML calls as Nemotron, so it reuses those checks.
    @Test func lfm3FormatAutoDetection() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm3))
        try await ToolCallTests.nemotronFormatAutoDetection(container: container)
    }

    @Test func lfm3EndToEnd() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm3))
        try await ToolCallTests.nemotronEndToEndGeneration(container: container)
    }

    // Thinking is on by default, and a tool call can end the thought.
    @Test func lfm3EndToEndWithThinking() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm3))
        try await ToolCallTests.nemotronEndToEndGeneration(
            container: container, enableThinking: true)
    }

    @Test func lfm3MultiTool() async throws {
        let container = try await models.llmContainer(for: .init(id: IntegrationTestModelIDs.lfm3))
        try await ToolCallTests.nemotronMultiToolGeneration(container: container)
    }

    // MARK: - Mistral3

    @Test func mistral3FormatAutoDetection() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.mistral3))
        try await ToolCallTests.mistral3FormatAutoDetection(container: container)
    }

    @Test func mistral3EndToEnd() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.mistral3))
        try await ToolCallTests.mistral3EndToEndGeneration(container: container)
    }

    @Test func mistral3MultiTool() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.mistral3))
        try await ToolCallTests.mistral3MultiToolGeneration(container: container)
    }

    // MARK: - Nemotron

    @Test func nemotronFormatAutoDetection() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.nemotron))
        try await ToolCallTests.nemotronFormatAutoDetection(container: container)
    }

    @Test func nemotronEndToEnd() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.nemotron))
        try await ToolCallTests.nemotronEndToEndGeneration(container: container)
    }

    @Test func nemotronMultiTool() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.nemotron))
        try await ToolCallTests.nemotronMultiToolGeneration(container: container)
    }

    // MARK: - Qwen3.5

    @Test func qwen35FormatAutoDetection() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.qwen35))
        try await ToolCallTests.qwen35FormatAutoDetection(container: container)
    }

    @Test func qwen35EndToEnd() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.qwen35))
        try await ToolCallTests.qwen35EndToEndGeneration(container: container)
    }

    @Test func qwen35StructuredToolContinuation() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.qwen35))
        try await ChatSessionTests.structuredToolContinuation(container: container)
    }

    @Test func qwen35MultiTool() async throws {
        let container = try await models.llmContainer(
            for: .init(id: IntegrationTestModelIDs.qwen35))
        try await ToolCallTests.qwen35MultiToolGeneration(container: container)
    }
}
