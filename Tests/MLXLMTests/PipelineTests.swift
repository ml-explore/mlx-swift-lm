// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXScriptedLM
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

// MARK: - Fixtures

/// A small random model of a family that supports pipeline parallelism, saved as a sharded
/// checkpoint: the embedding, layers 0-1, layers 2-3, and the norm and head in four files.
enum PipelineFixture: String, CaseIterable, Sendable {
    case llama, qwen2, qwen3, qwen3SlidingWindow, qwen3AsymmetricSlidingWindow, qwen3MoE

    static let layerCount = 4
    static let vocabularySize = 128

    var modelType: String {
        switch self {
        case .llama: "llama"
        case .qwen2: "qwen2"
        case .qwen3, .qwen3SlidingWindow, .qwen3AsymmetricSlidingWindow: "qwen3"
        case .qwen3MoE: "qwen3_moe"
        }
    }

    /// Llama ties its head to the embedding; the others have an `lm_head`.
    func configuration(quantized: Bool, vocabularySize: Int = Self.vocabularySize) throws -> Data {
        var values: [String: Any] = [
            "model_type": modelType,
            "hidden_size": 64,
            "num_hidden_layers": Self.layerCount,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "vocab_size": vocabularySize,
            "tie_word_embeddings": self == .llama,
        ]
        switch self {
        case .llama, .qwen2:
            break
        case .qwen3:
            values["head_dim"] = 32
        case .qwen3SlidingWindow:
            values["head_dim"] = 32
            // stages of a split hold different mixes of the two kinds
            values["layer_types"] = [
                "full_attention", "sliding_attention", "sliding_attention", "full_attention",
            ]
            values["sliding_window"] = 4
            values["use_sliding_window"] = true
        case .qwen3AsymmetricSlidingWindow:
            values["head_dim"] = 32
            // on a [2, 2] split, rank 1 holds only full-attention layers and rank 0 holds only
            // sliding-window layers
            values["layer_types"] = [
                "full_attention", "full_attention", "sliding_attention", "sliding_attention",
            ]
            values["sliding_window"] = 4
            values["use_sliding_window"] = true
        case .qwen3MoE:
            values["head_dim"] = 32
            values["num_experts"] = 4
            values["num_experts_per_tok"] = 2
            values["decoder_sparse_step"] = 1
            // layer 0 is dense, so the stage that runs the last layers sees no layer 0 experts
            values["mlp_only_layers"] = [0]
            values["moe_intermediate_size"] = 64
        }
        if quantized {
            values["quantization"] = ["group_size": 32, "bits": 4]
        }
        return try JSONSerialization.data(withJSONObject: values)
    }

    /// The weight file of a tensor.
    static func file(of name: String) -> String {
        let index =
            if name.hasPrefix("model.embed_tokens.") {
                1
            } else if let layer = layerIndex(name) {
                layer < 2 ? 2 : 3
            } else {
                4
            }
        return "model-0000\(index)-of-00004.safetensors"
    }

    static func layerIndex(_ name: String) -> Int? {
        let prefix = "model.layers."
        guard name.hasPrefix(prefix) else { return nil }
        return Int(name.dropFirst(prefix.count).prefix { $0 != "." })
    }

    /// Writes a deterministic random model to a new directory.
    ///
    /// An unquantized Qwen3 MoE checkpoint keeps its experts unstacked, as the original
    /// checkpoints do, so loading must stack them.
    func writeCheckpoint(
        quantized: Bool, vocabularySize: Int = Self.vocabularySize
    ) async throws -> URL {
        let configuration = try configuration(quantized: quantized, vocabularySize: vocabularySize)
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: configuration, modelType: modelType)
        if quantized {
            quantize(model: model, groupSize: 32, bits: 4)
        }
        model.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
        eval(model)

        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        if self == .qwen3MoE, !quantized {
            weights = Self.unstackingExperts(weights)
        }

        let directory = FileManager.default.temporaryDirectory
            .appending(component: "pipeline-\(rawValue)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try configuration.write(to: directory.appending(component: "config.json"))

        let files = Dictionary(grouping: weights.keys, by: Self.file(of:))
        for (file, names) in files {
            try save(
                arrays: weights.filter { names.contains($0.key) },
                url: directory.appending(component: file))
        }
        let index: [String: Any] = [
            "metadata": [:] as [String: Any],
            "weight_map": Dictionary(
                uniqueKeysWithValues: weights.keys.map { ($0, Self.file(of: $0)) }),
        ]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: directory.appending(component: "model.safetensors.index.json"))
        return directory
    }

    private static func unstackingExperts(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (name, value) in weights {
            guard name.contains(".mlp.switch_mlp."), name.hasSuffix(".weight") else {
                result[name] = value
                continue
            }
            for expert in 0 ..< value.dim(0) {
                let unstacked = name.replacingOccurrences(
                    of: ".mlp.switch_mlp.", with: ".mlp.experts.\(expert).")
                result[unstacked] = value[expert]
            }
        }
        return result
    }
}

struct PipelineTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any Tokenizer {
        PseudoWordTokenizer(vocabularySize: PipelineFixture.vocabularySize)
    }
}

/// Passes hidden states between stages that run one after another in one process.
private final class Mailbox: PipelineTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var arrays = [Int: MLXArray]()
    private var _receiveCount = 0
    private var _sendCount = 0
    private var _allGatherCount = 0

    var receiveCount: Int { lock.withLock { _receiveCount } }
    var sendCount: Int { lock.withLock { _sendCount } }
    var allGatherCount: Int { lock.withLock { _allGatherCount } }

    func resetCounts() {
        lock.withLock {
            _receiveCount = 0
            _sendCount = 0
            _allGatherCount = 0
        }
    }

    func receive(like x: MLXArray, from rank: Int) -> MLXArray {
        lock.withLock {
            _receiveCount += 1
            return arrays.removeValue(forKey: rank - 1)!
        }
    }

    func send(_ x: MLXArray, to rank: Int) -> MLXArray {
        lock.withLock {
            _sendCount += 1
            arrays[rank] = x
        }
        return x
    }

    /// Only rank 0's result is used, and rank 0 runs last.
    func allGather(_ x: MLXArray) -> MLXArray {
        lock.withLock { _allGatherCount += 1 }
        return x
    }

    func allMin(_ x: MLXArray) -> MLXArray { x }

    func allMax(_ x: MLXArray) -> MLXArray { x }
}

func pipelinePrompt(_ count: Int) -> MLXArray {
    MLXArray((0 ..< count).map { Int32(($0 * 37 + 11) % PipelineFixture.vocabularySize) })
}

func pipelineMaxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}

private func loadWhole(_ directory: URL) async throws -> any LanguageModel {
    try await LLMModelFactory.shared.load(
        from: directory, using: PipelineTokenizerLoader()
    ).model
}

private func loadStage(
    _ directory: URL, rank: Int, size: Int, split: [Int]? = nil,
    transport: (any PipelineTransport)? = nil
) async throws -> any PipelineParallelModel {
    let context = try await LLMModelFactory.shared._load(
        configuration: .init(directory: directory), tokenizerLoader: PipelineTokenizerLoader(),
        pipeline: PipelineConfiguration(rank: rank, size: size, split: split, transport: transport))
    return try #require(context.model as? any PipelineParallelModel)
}

// MARK: - Layer assignment

@Suite struct PipelineStageTests {

    private func assignment(_ layerCount: Int, _ size: Int, split: [Int]? = nil) throws
        -> [Range<Int>]
    {
        try (0 ..< size).map {
            try PipelineStage.layers(rank: $0, size: size, layerCount: layerCount, split: split)
        }
    }

    @Test func everyLayerRunsOnOneRankInReverseRankOrder() throws {
        for (layerCount, size) in [(4, 2), (7, 2), (10, 4), (48, 3), (62, 4), (5, 5), (80, 1)] {
            let ranges = try assignment(layerCount, size)
            #expect(ranges.flatMap { Array($0) }.sorted() == Array(0 ..< layerCount))
            // the last rank runs the first layers, rank 0 the last ones
            #expect(ranges[size - 1].lowerBound == 0)
            #expect(ranges[0].upperBound == layerCount)
            for rank in 1 ..< size {
                #expect(ranges[rank].upperBound == ranges[rank - 1].lowerBound)
            }
            // an even split, with the extra layers on the low ranks
            let counts = ranges.map(\.count)
            #expect(counts == counts.sorted(by: >))
            #expect(counts.max()! - counts.min()! <= 1)
        }
        #expect(try assignment(80, 2) == [40 ..< 80, 0 ..< 40])
    }

    @Test func explicitSplitSetsTheLayersOfEachRank() throws {
        #expect(try assignment(4, 2, split: [1, 3]) == [3 ..< 4, 0 ..< 3])
        #expect(try assignment(10, 3, split: [2, 3, 5]) == [8 ..< 10, 5 ..< 8, 0 ..< 5])
    }

    @Test func badSplitsAreRefused() throws {
        #expect(throws: PipelineError.invalidSplit("The split has 3 entries for a group of 2.")) {
            try assignment(4, 2, split: [1, 1, 2])
        }
        #expect(
            throws: PipelineError.invalidSplit(
                "The split [0, 4] must be positive and sum to 4 layers.")
        ) {
            try assignment(4, 2, split: [0, 4])
        }
        #expect(throws: PipelineError.self) { try assignment(4, 2, split: [2, 3]) }
        // more ranks than layers
        #expect(throws: PipelineError.self) { try assignment(2, 3) }
        #expect(throws: PipelineError.invalidSplit("Rank 2 is not in a group of 2.")) {
            try PipelineStage.layers(rank: 2, size: 2, layerCount: 4)
        }
    }

    @Test func checkpointNamesFollowTheStage() throws {
        let stage = try PipelineStage(rank: 0, size: 2, layerCount: 4, transport: nil)
        #expect(stage.layers == 2 ..< 4)
        #expect(
            stage.excludedNamespaces(layerNamespace: "model.layers") == [
                "model.layers.0", "model.layers.1",
            ])

        let checkpoint = ModelCheckpoint(
            weights: [
                "model.embed_tokens.weight": MLXArray(0),
                "model.layers.1.mlp.up_proj.weight": MLXArray(1),
                "model.layers.2.mlp.up_proj.weight": MLXArray(2),
                "model.layers.3.mlp.up_proj.scales": MLXArray(3),
                "model.layers_extra.2.weight": MLXArray(4),
            ],
            perLayerQuantization: .init(
                quantization: nil,
                perLayerQuantization: ["model.layers.3.mlp.up_proj": .skip]))
        let local = try stage.localLayers(checkpoint, layerNamespace: "model.layers")
        #expect(
            Set(local.weights.keys) == [
                "model.embed_tokens.weight", "model.layers.0.mlp.up_proj.weight",
                "model.layers.1.mlp.up_proj.scales", "model.layers_extra.2.weight",
            ])
        #expect(local.weights["model.layers.0.mlp.up_proj.weight"]?.item(Int32.self) == 2)
        #expect(
            Array(local.perLayerQuantization!.perLayerQuantization.keys) == [
                "model.layers.1.mlp.up_proj"
            ])
    }

    @Test func errorsDescribeTheProblem() {
        #expect(
            PipelineError.unsupportedModel("lfm2").localizedDescription
                == "The model type 'lfm2' does not support pipeline parallelism.")
        #expect(
            PipelineError.unsupportedOperation("LoRA is unsupported.").localizedDescription
                == "LoRA is unsupported.")
    }
}

// MARK: - Loading and forward passes

@Suite struct PipelineModelTests {

    static let cases: [(PipelineFixture, Bool)] = PipelineFixture.allCases.flatMap {
        [($0, false), ($0, true)]
    }

    @Test(arguments: cases)
    func eachStageHoldsOnlyItsLayers(fixture: PipelineFixture, quantized: Bool) async throws {
        let directory = try await fixture.writeCheckpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }

        let whole = try await loadWhole(directory)
        #expect((whole as? any PipelineParallelModel)?.pipelineStage == nil)
        #expect(whole.excludedCheckpointNamespaces.isEmpty)
        let reference = Dictionary(uniqueKeysWithValues: whole.parameters().flattened())

        for rank in 0 ..< 2 {
            let stage = try await loadStage(directory, rank: rank, size: 2)
            let layers = try #require(stage.pipelineStage).layers
            #expect(layers == (rank == 0 ? 2 ..< 4 : 0 ..< 2))
            #expect(try stage.newCache(parameters: nil).count == layers.count)

            var layerTensors = 0
            for (name, value) in stage.parameters().flattened() {
                var source = name
                if let local = PipelineFixture.layerIndex(name) {
                    #expect(local < layers.count, "\(name)")
                    source = name.replacingOccurrences(
                        of: "model.layers.\(local).",
                        with: "model.layers.\(local + layers.lowerBound).")
                    layerTensors += 1
                }
                // the embedding, the norm and the head are on every rank
                let expected = try #require(reference[source], "\(source)")
                #expect(value.dtype == expected.dtype, "\(name)")
                #expect(arrayEqual(value, expected).item(Bool.self), "\(name)")
            }
            let expectedLayerTensors = reference.keys.filter {
                PipelineFixture.layerIndex($0).map(layers.contains) ?? false
            }
            #expect(layerTensors == expectedLayerTensors.count)
        }
    }

    @Test(arguments: cases)
    func splitForwardMatchesTheWholeModel(fixture: PipelineFixture, quantized: Bool) async throws {
        let directory = try await fixture.writeCheckpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }

        let whole = try await loadWhole(directory)
        for split in [[2, 2], [1, 3], [2, 1, 1]] {
            let mailbox = Mailbox()
            var stages = [any PipelineParallelModel]()
            for rank in 0 ..< split.count {
                stages.append(
                    try await loadStage(
                        directory, rank: rank, size: split.count, split: split,
                        transport: mailbox))
            }
            let wholeCache = try whole.newCache(parameters: nil)
            let stageCaches = try stages.map { try $0.newCache(parameters: nil) }

            // prefill, then decode token by token
            var tokens = pipelinePrompt(9)[.newAxis]
            for step in 0 ..< 4 {
                let expected = whole(tokens, cache: wholeCache)
                var actual = expected
                // the last rank runs the first layers
                for rank in stages.indices.reversed() {
                    actual = stages[rank](tokens, cache: stageCaches[rank])
                }
                #expect(actual.shape == expected.shape)
                #expect(
                    pipelineMaxDifference(actual, expected) <= 1e-5,
                    "\(fixture) quantized: \(quantized) split: \(split) step: \(step)")
                for cache in stageCaches {
                    #expect(cache[0].offset == wholeCache[0].offset)
                }
                tokens = argMax(expected[0..., -1, 0...], axis: -1)[.newAxis]
            }
        }
    }

    @Test(arguments: cases)
    func prefillSkipsAllGatherAndMatchesWholeModel(
        fixture: PipelineFixture, quantized: Bool
    ) async throws {
        let directory = try await fixture.writeCheckpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }

        let whole = try await loadWhole(directory)
        let mailbox = Mailbox()
        let rank0 = try await loadStage(directory, rank: 0, size: 2, transport: mailbox)
        let rank1 = try await loadStage(directory, rank: 1, size: 2, transport: mailbox)

        let wholeCache = try whole.newCache(parameters: nil)
        let rank0Cache = try rank0.newCache(parameters: nil)
        let rank1Cache = try rank1.newCache(parameters: nil)

        // Prefill two chunks with prefillStep (no allGather), then sample one token via
        // nextTokenLogits.
        let chunk1 = LMInput.Text(tokens: pipelinePrompt(6)[.newAxis])
        let chunk2 = LMInput.Text(tokens: pipelinePrompt(5)[.newAxis])
        for chunk in [chunk1, chunk2] {
            _ = whole(chunk, cache: wholeCache, state: nil)
            _ = rank1.prefillStep(chunk, cache: rank1Cache, state: nil)
            _ = rank0.prefillStep(chunk, cache: rank0Cache, state: nil)
            eval(wholeCache, rank1Cache, rank0Cache)
        }
        #expect(mailbox.sendCount == 2)
        #expect(mailbox.receiveCount == 2)
        #expect(mailbox.allGatherCount == 0)

        let next = LMInput.Text(tokens: pipelinePrompt(1)[.newAxis])
        let expected = whole.nextTokenLogits(next, cache: wholeCache, state: nil).logits
        _ = rank1.nextTokenLogits(next, cache: rank1Cache, state: nil)
        let actual = rank0.nextTokenLogits(next, cache: rank0Cache, state: nil).logits
        #expect(
            pipelineMaxDifference(actual[0..., -1, 0...], expected[0..., -1, 0...]) <= 1e-5,
            "\(fixture) quantized: \(quantized)")
    }

    @Test func estimatorProbesLocallyWithoutCommunicating() async throws {
        let directory = try await PipelineFixture.qwen3AsymmetricSlidingWindow.writeCheckpoint(
            quantized: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let mailbox = Mailbox()
        let rank0 = try await loadStage(directory, rank: 0, size: 2, transport: mailbox)
        let rank1 = try await loadStage(directory, rank: 1, size: 2, transport: mailbox)

        let est0 = try rank0.estimator(parameters: nil)
        let est1 = try rank1.estimator(parameters: nil)
        #expect(mailbox.receiveCount == 0)
        #expect(mailbox.sendCount == 0)
        #expect(mailbox.allGatherCount == 0)
        #expect(est0.cache.bytes(tokens: 16) > 0)
        #expect(est1.cache.bytes(tokens: 16) > 0)
    }

    @Test func unsupportedModelsAreRefused() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "pipeline-unsupported-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let configuration: [String: Any] = [
            "model_type": "gemma", "hidden_size": 64, "num_hidden_layers": 2,
            "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 32, "rms_norm_eps": 1e-6, "vocab_size": 128,
        ]
        try JSONSerialization.data(withJSONObject: configuration)
            .write(to: directory.appending(component: "config.json"))

        await #expect(throws: PipelineError.unsupportedModel("gemma")) {
            try await loadStage(directory, rank: 0, size: 2)
        }
    }

    @Test func fallbackFactoryHandlesNilAndRefusesPipeline() async throws {
        let factory = LegacyStubFactory()
        let config = ResolvedModelConfiguration(directory: URL(filePath: "/tmp"))
        let loaded = try await factory._load(
            configuration: config, tokenizerLoader: PipelineTokenizerLoader(), pipeline: nil)
        #expect(loaded == "legacy")
        await #expect(throws: PipelineError.self) {
            _ = try await factory._load(
                configuration: config, tokenizerLoader: PipelineTokenizerLoader(),
                pipeline: PipelineConfiguration(rank: 0, size: 2))
        }
    }

    @Test func loraAndSpeculativeDecodingAreRefusedOnPipelinedModels() async throws {
        let directory = try await PipelineFixture.llama.writeCheckpoint(quantized: false)
        defer { try? FileManager.default.removeItem(at: directory) }

        let whole = try await loadWhole(directory)
        let stage = try await loadStage(directory, rank: 0, size: 2)
        let adapter = try LoRAContainer.from(model: whole, configuration: .init(numLayers: 1))

        #expect(throws: PipelineError.self) {
            _ = try LoRAContainer.from(model: stage, configuration: .init(numLayers: 1))
        }
        #expect(throws: PipelineError.self) {
            try adapter.load(into: stage)
        }
        #expect(throws: PipelineError.self) {
            try adapter.fuse(with: stage)
        }
        #expect(throws: PipelineError.self) {
            try LoRATrain.train(
                model: stage, train: ["hello world"], validate: ["hello world"],
                optimizer: Adam(learningRate: 1e-4),
                tokenizer: PseudoWordTokenizer(vocabularySize: PipelineFixture.vocabularySize),
                parameters: .init(batchSize: 1, iterations: 1)
            ) { _ in .more }
        }
        #expect(throws: PipelineError.self) {
            _ = try SpeculativeTokenIterator(
                input: LMInput(tokens: pipelinePrompt(4)),
                mainModel: stage, draftModel: whole,
                parameters: .init(maxTokens: 4, temperature: 0), numDraftTokens: 2)
        }
    }

    @Test func splitsThatDoNotFitAreRefused() async throws {
        let directory = try await PipelineFixture.llama.writeCheckpoint(quantized: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        await #expect(throws: PipelineError.self) {
            try await loadStage(directory, rank: 0, size: 2, split: [3, 3])
        }
        await #expect(throws: PipelineError.self) {
            try await loadStage(directory, rank: 0, size: 5)
        }
    }

    @Test func eachStageDownloadsOnlyItsWeightFiles() async throws {
        let source = try await PipelineFixture.qwen3.writeCheckpoint(quantized: true)
        defer { try? FileManager.default.removeItem(at: source) }

        for (rank, file) in [
            (0, "model-00003-of-00004.safetensors"), (1, "model-00002-of-00004.safetensors"),
        ] {
            let downloader = CopyingDownloader(source: source)
            defer { try? FileManager.default.removeItem(at: downloader.destination) }
            let pipeline = PipelineConfiguration(rank: rank, size: 2)
            let resolved = try await LLMModelFactory.shared.resolve(
                configuration: .init(id: "org/model"), pipeline: pipeline,
                from: downloader, useLatest: false, progress: .init())

            let downloaded = try FileManager.default.contentsOfDirectory(
                atPath: resolved.modelDirectory.path
            ).filter { $0.hasSuffix(".safetensors") }.sorted()
            #expect(
                downloaded
                    == [
                        "model-00001-of-00004.safetensors", file,
                        "model-00004-of-00004.safetensors",
                    ].sorted())

            let context = try await LLMModelFactory.shared._load(
                configuration: resolved, tokenizerLoader: PipelineTokenizerLoader(),
                progress: .init(), pipeline: pipeline)
            let stage = try #require(context.model as? any PipelineParallelModel)
            #expect(stage.pipelineStage?.layers == (rank == 0 ? 2 ..< 4 : 0 ..< 2))
        }
    }
}

/// A factory that implements only the legacy `_load(configuration:tokenizerLoader:)` method.
private struct LegacyStubFactory: GenericModelFactory {
    var modelRegistry: AbstractModelRegistry { AbstractModelRegistry(modelConfigurations: []) }

    func _load(
        configuration: ResolvedModelConfiguration,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> String {
        "legacy"
    }

    func _wrap(_ context: String) -> String { context }
}

/// Copies the files of `source` that match the requested patterns.
private struct CopyingDownloader: Downloader {
    let source: URL
    let destination = FileManager.default.temporaryDirectory
        .appending(component: "pipeline-download-\(UUID().uuidString)")

    func download(
        id: String, revision: String?, matching patterns: [String], useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        try FileManager.default.createDirectory(
            at: destination, withIntermediateDirectories: true)
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path)
        where patterns.contains(where: { fnmatch($0, name, 0) == 0 }) {
            let target = destination.appending(component: name)
            if !FileManager.default.fileExists(atPath: target.path) {
                try FileManager.default.copyItem(
                    at: source.appending(component: name), to: target)
            }
        }
        return destination
    }
}
