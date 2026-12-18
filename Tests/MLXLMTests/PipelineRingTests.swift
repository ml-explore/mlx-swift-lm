// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXScriptedLM
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Runs a model split across two processes that form a ring backend group on loopback.
///
/// Skipped unless `MLX_TEST_DISTRIBUTED=1` is set. A process joins one group only, so run
/// this class on its own:
///
/// ```
/// TEST_RUNNER_MLX_TEST_DISTRIBUTED=1 xcodebuild test -scheme mlx-swift-lm-Package \
///     -destination 'platform=macOS' -skipPackagePluginValidation \
///     -only-testing:MLXLMTests/PipelineRingTests
/// ```
final class PipelineRingTests: XCTestCase {

    func testTwoRanksGenerateLikeTheWholeModel() async throws {
        try await RingHarness.run(
            ranks: 2, test: "PipelineRingTests/testTwoRanksGenerateLikeTheWholeModel"
        ) { group, model, hybridModel, harness in
            try await runRank(
                group: group, model: model, hybridModel: hybridModel, harness: harness)
        }
    }

    private func runRank(
        group: MLXDistributed.Group, model: URL, hybridModel: URL, harness: RingHarness
    ) async throws {
        let rank = try group.rank
        let whole = try await LLMModelFactory.shared.load(
            from: model, using: PipelineTokenizerLoader()
        ).model
        let part = try await LLMModelFactory.shared.load(
            from: model, using: PipelineTokenizerLoader(), pipeline: group
        ).model
        let stage = try XCTUnwrap((part as? any PipelineParallelModel)?.pipelineStage)
        XCTAssertEqual(stage.layers, rank == 0 ? 2 ..< 4 : 0 ..< 2)

        // Every rank runs the same generation. Prefill in chunks evaluates only the caches.
        let prefill = PrefillParameters(stepSize: 4)
        let cases: [(String, GenerateParameters)] = [
            ("greedy", .init(maxTokens: 8, temperature: 0, prefill: prefill)),
            ("rotating", .init(maxTokens: 8, maxKVSize: 16, temperature: 0, prefill: prefill)),
            (
                "quantized",
                .init(maxTokens: 8, kvBits: 4, kvGroupSize: 32, temperature: 0, prefill: prefill)
            ),
            ("sampled", .init(maxTokens: 8, temperature: 0.8, prefill: prefill, seed: 7)),
        ]
        for (name, parameters) in cases {
            let expected = try generate(whole, parameters)
            XCTAssertEqual(expected.count, 8, name)
            XCTAssertEqual(try generate(part, parameters), expected, "\(name) rank \(rank)")
        }

        // Unseeded sampling shares rank 0's seed so both ranks sample identical tokens.
        let unseededTokens = try generate(
            part, .init(maxTokens: 8, temperature: 0.8, prefill: prefill, seed: nil))
        XCTAssertEqual(unseededTokens.count, 8)
        let gathered = MLXDistributed.allGather(
            MLXArray(unseededTokens.map(Int32.init)).expandedDimensions(axis: 0), group: group)
        eval(gathered)
        XCTAssertEqual(
            gathered[0].asArray(Int32.self), gathered[1].asArray(Int32.self),
            "unseeded ranks diverged")

        // Multi-turn ChatSession on an asymmetric hybrid model: rank 1 holds only
        // full-attention layers (KVCacheSimple) while rank 0 holds only sliding-window
        // layers (RotatingKVCache). Both ranks must stay in lockstep across turns and forks.
        let chatTokenizer = Self.makeChatTokenizer()
        let chatLoader = FixedTokenizerLoader(tokenizer: chatTokenizer)
        let wholeContainer = try await LLMModelFactory.shared.loadContainer(
            from: hybridModel, using: chatLoader)
        let partContainer = try await LLMModelFactory.shared.loadContainer(
            from: hybridModel, using: chatLoader, pipeline: group)
        let chatParams = GenerateParameters(maxTokens: 6, temperature: 0, prefill: prefill)
        let wholeSession = ChatSession(
            wholeContainer, instructions: "Be concise.", generateParameters: chatParams)
        let partSession = ChatSession(
            partContainer, instructions: "Be concise.", generateParameters: chatParams)
        for prompt in [
            "Tell me about moons and stars.",
            "Now tell me about planets and orbits.",
        ] {
            let expectedReply = try await wholeSession.respond(to: prompt)
            let actualReply = try await partSession.respond(to: prompt)
            XCTAssertEqual(actualReply, expectedReply, "ChatSession rank \(rank) prompt: \(prompt)")
        }
        // Forking from empty history rewinds to the preamble checkpoint across asymmetric caches.
        let wholeFork = await wholeSession.fork(history: [])
        let partFork = await partSession.fork(history: [])
        let expectedFork = try await wholeFork.respond(to: "Start fresh with comets.")
        let actualFork = try await partFork.respond(to: "Start fresh with comets.")
        XCTAssertEqual(actualFork, expectedFork, "ChatSession fork rank \(rank)")

        // rewinding the prompt cache
        let wholeCache = try whole.newCache(parameters: nil)
        let partCache = try part.newCache(parameters: nil)
        func step(_ tokens: MLXArray) -> Float {
            let expected = whole(tokens[.newAxis], cache: wholeCache)
            let actual = part(tokens[.newAxis], cache: partCache)
            eval(expected, actual)
            return pipelineMaxDifference(actual, expected)
        }
        XCTAssertLessThanOrEqual(step(pipelinePrompt(9)), 1e-5)
        XCTAssertEqual(trimPromptCache(wholeCache, numTokens: 3), 3)
        XCTAssertEqual(trimPromptCache(partCache, numTokens: 3), 3)
        XCTAssertLessThanOrEqual(step(pipelinePrompt(4)), 1e-5)

        // rank 0 waits for rank 1 longer than a GPU command buffer may run
        if rank == 1 {
            try await Task.sleep(for: .seconds(6))
        }
        XCTAssertLessThanOrEqual(step(pipelinePrompt(2)), 1e-5)

        guard rank == 0 else { return }

        // rank 1 has exited: the next step fails instead of ending the process
        harness.waitForOtherRanks()
        XCTAssertThrowsError(
            try withError {
                try checkedEval(part(pipelinePrompt(3)[.newAxis], cache: nil))
            }
        ) { error in
            XCTAssertTrue("\(error)".contains("peer"), "\(error)")
        }
    }

    static func makeChatTokenizer() -> ScriptedTokenizer {
        ScriptedTokenizer(
            corpus: [
                "Be concise.", "Tell me about moons and stars.",
                "Now tell me about planets and orbits.", "Start fresh with comets.",
            ],
            template: MinimalChatTemplate(),
            eos: .none)
    }

    private func generate(_ model: any LanguageModel, _ parameters: GenerateParameters) throws
        -> [Int]
    {
        var iterator = try TokenIterator(
            input: LMInput(tokens: pipelinePrompt(13)), model: model, parameters: parameters)
        var tokens = [Int]()
        while let token = iterator.next() {
            tokens.append(token)
        }
        return tokens
    }
}

private struct FixedTokenizerLoader: TokenizerLoader {
    let tokenizer: any Tokenizer
    func load(from directory: URL) async throws -> any Tokenizer { tokenizer }
}

// MARK: - Harness

/// Runs a test in several processes that form a ring backend group.
///
/// The test process is rank 0. It writes the model, reserves a loopback port per rank,
/// starts the test bundle again for every other rank and then runs the same body.
final class RingHarness: @unchecked Sendable {

    private static let spawnedVariable = "MLX_TEST_DISTRIBUTED_RANK"
    private static let modelVariable = "MLX_TEST_DISTRIBUTED_MODEL"
    private static let hybridModelVariable = "MLX_TEST_DISTRIBUTED_HYBRID_MODEL"

    private let spawned: [Process]

    private init(spawned: [Process]) {
        self.spawned = spawned
    }

    static func run(
        ranks: Int, test: String, timeout: TimeInterval = 300,
        body: (MLXDistributed.Group, URL, URL, RingHarness) async throws -> Void
    ) async throws {
        let environment = ProcessInfo.processInfo.environment

        // A lost peer fails the step instead of ending the process, as in Python.
        signal(SIGPIPE, SIG_IGN)

        if environment[spawnedVariable] != nil,
            let model = environment[modelVariable],
            let hybridModel = environment[hybridModelVariable]
        {
            let group = try MLXDistributed.initialize(backend: .ring, strict: true)
            try await body(
                group, URL(filePath: model), URL(filePath: hybridModel), RingHarness(spawned: []))
            return
        }

        guard environment["MLX_TEST_DISTRIBUTED"] == "1" else {
            throw XCTSkip("Set MLX_TEST_DISTRIBUTED=1 to run tests across processes.")
        }
        let executable = URL(filePath: CommandLine.arguments[0])
        let bundle = Bundle(for: RingHarness.self).bundleURL
        guard executable.lastPathComponent == "xctest", bundle.pathExtension == "xctest" else {
            throw XCTSkip("The test bundle cannot be started again as another rank.")
        }
        let ports = try reserveLoopbackPorts(count: ranks)

        let model = try await PipelineFixture.qwen3.writeCheckpoint(quantized: true)
        let chatVocab = ((PipelineRingTests.makeChatTokenizer().vocabulary.size + 31) / 32) * 32
        let hybridModel = try await PipelineFixture.qwen3AsymmetricSlidingWindow.writeCheckpoint(
            quantized: true, vocabularySize: chatVocab)
        let hostfile = FileManager.default.temporaryDirectory
            .appending(component: "pipeline-ring-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: ports.map { ["127.0.0.1:\($0)"] })
            .write(to: hostfile)
        defer {
            try? FileManager.default.removeItem(at: model)
            try? FileManager.default.removeItem(at: hybridModel)
            try? FileManager.default.removeItem(at: hostfile)
        }

        // XCTest's session variables would make the new process wait for Xcode.
        var rankEnvironment = environment.filter { key, value in
            !key.hasPrefix("XCTest") && !key.hasPrefix("XCInject")
                && !(key == "DYLD_INSERT_LIBRARIES" && value.contains("XCTest"))
        }
        rankEnvironment["MLX_HOSTFILE"] = hostfile.path
        rankEnvironment[modelVariable] = model.path
        rankEnvironment[hybridModelVariable] = hybridModel.path
        let spawned = (1 ..< ranks).map { rank in
            let process = Process()
            process.executableURL = executable
            process.arguments = ["-XCTest", test, bundle.path]
            var environment = rankEnvironment
            environment["MLX_RANK"] = "\(rank)"
            environment[spawnedVariable] = "\(rank)"
            process.environment = environment
            return process
        }
        let harness = RingHarness(spawned: spawned)
        let watchdog = Watchdog(spawned: spawned, timeout: timeout)
        defer {
            watchdog.disarm()
            for process in spawned where process.isRunning {
                process.terminate()
            }
        }
        for process in spawned {
            try process.run()
        }

        setenv("MLX_HOSTFILE", hostfile.path, 1)
        setenv("MLX_RANK", "0", 1)
        defer {
            unsetenv("MLX_HOSTFILE")
            unsetenv("MLX_RANK")
        }
        let group = try MLXDistributed.initialize(backend: .ring, strict: true)
        XCTAssertEqual(try group.size, ranks)
        try await body(group, model, hybridModel, harness)
        harness.waitForOtherRanks()
    }

    /// Waits for the other ranks to exit, and fails the test if one failed.
    func waitForOtherRanks() {
        for (index, process) in spawned.enumerated() {
            process.waitUntilExit()
            XCTAssertEqual(
                process.terminationStatus, 0, "rank \(index + 1) failed, see its output above")
        }
    }
}

/// Ends the test process when a rank fails or the ranks take too long: forming the group and
/// receiving both block without a timeout.
private final class Watchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var armed = true
    private let spawned: [Process]

    init(spawned: [Process], timeout: TimeInterval) {
        self.spawned = spawned
        for (index, process) in spawned.enumerated() {
            process.terminationHandler = { [weak self] process in
                let status = process.terminationStatus
                guard status != 0, let self else { return }
                // give rank 0 time to report the failure itself
                DispatchQueue.global().asyncAfter(deadline: .now() + 10) { [weak self] in
                    self?.fire("rank \(index + 1) exited with \(status)")
                }
            }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + timeout) { [weak self] in
            self?.fire("the ranks did not finish within \(Int(timeout)) seconds")
        }
    }

    func disarm() {
        lock.withLock { armed = false }
    }

    private func fire(_ reason: String) {
        guard lock.withLock({ armed }) else { return }
        for process in spawned where process.isRunning {
            process.terminate()
        }
        FileHandle.standardError.write(Data("RingHarness: \(reason)\n".utf8))
        exit(1)
    }
}

/// Picks free loopback ports by binding them, keeping each bound until all are picked.
private func reserveLoopbackPorts(count: Int) throws -> [Int] {
    struct Failure: Error {}
    var sockets = [Int32]()
    defer { sockets.forEach { close($0) } }

    return try (0 ..< count).map { _ in
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw Failure() }
        sockets.append(fd)

        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, length) == 0 && getsockname(fd, $0, &length) == 0
            }
        }
        guard bound else { throw Failure() }
        return Int(UInt16(bigEndian: address.sin_port))
    }
}
