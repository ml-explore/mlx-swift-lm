// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The GLiNER2 boundary classifier with the multilingual DeBERTa-v3 base encoder.
struct GLiNERConfiguration: Decodable {
    struct Encoder: Decodable {
        let model_type, hidden_act, norm_rel_ebd: String
        let hidden_size, intermediate_size, num_attention_heads, num_hidden_layers: Int
        let position_buckets, max_position_embeddings, max_relative_positions: Int
        let type_vocab_size, vocab_size: Int
        let relative_attention, share_att_key, position_biased_input: Bool
        let pos_att_type: [String]
        let layer_norm_eps: Float
    }
    struct Head: Decodable {
        let classification_temperature: Float
    }
    let architecture, token_pooling: String
    let architectures: [String]
    let encoder_config: Encoder
    let boundary_head: Head
    let max_len: Int

    var supported: Bool {
        let e = encoder_config
        return architecture == "boundary" && architectures.contains("Gliner2ForSchemaExtraction")
            && token_pooling == "first" && max_len > 0
            && boundary_head.classification_temperature > 0
            && e.model_type == "deberta-v2" && e.hidden_act == "gelu"
            && e.norm_rel_ebd == "layer_norm"
            && e.hidden_size == 768 && e.intermediate_size == 3072 && e.num_attention_heads == 12
            && e.num_hidden_layers == 12 && e.position_buckets == 256
            && e.max_position_embeddings == 512
            && e.max_relative_positions == -1 && e.type_vocab_size == 0 && e.vocab_size == 250112
            && e.relative_attention && e.share_att_key && !e.position_biased_input
            && Set(e.pos_att_type) == ["c2p", "p2c"] && e.layer_norm_eps > 0
    }
}

struct GLiNERInput {
    var ids = [Int]()
    var markers = [Int]()
    var groups = [Range<Int>]()

    // GLiNER's whitespace splitter keeps links, addresses, handles and compounds together.
    private static let words = try! NSRegularExpression(
        pattern:
            #"(?i)https?://\S+|www\.\S+|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+|[\w\p{N}]+(?:[-_][\w\p{N}]+)*|\S"#
    )

    init(_ request: borrowing DecisionRequest, tokenizer: any Tokenizer, maximum: Int) throws {
        var cache = [String: [Int]]()
        func tokens(_ text: String) -> [Int] {
            if let cached = cache[text] { return cached }
            let ids = tokenizer.encode(text: text, addSpecialTokens: false)
            cache[text] = ids
            return ids
        }
        for item in request.questions {
            let question = item.question
            let labels: [DecisionOption]
            switch question.criteria {
            case .choice(let options): labels = options
            case .score(let levels): labels = levels.map { DecisionOption($0) }
            case .bool(let yes, let no):
                labels = [.init("false", description: no), .init("true", description: yes)]
            }
            var prompt = item.name
            if !question.instructions.isEmpty { prompt += ": " + question.instructions }
            for label in labels {
                if let description = label.description, !description.isEmpty {
                    prompt += " [DESCRIPTION] \(label.label): \(description)"
                }
            }
            if !groups.isEmpty { ids += tokens("[SEP_STRUCT]") }
            for part in ["(", "[P]", prompt, "("] { ids += tokens(part) }
            let start = markers.count
            for label in labels {
                markers.append(ids.count)
                ids += tokens("[L]")
                ids += tokens(label.label)
            }
            groups.append(start ..< markers.count)
            ids += tokens(")") + tokens(")")
        }
        ids += tokens("[SEP_TEXT]")
        var text = request.state?.serialized(indent: nil) ?? ""
        if !text.hasSuffix(".") && !text.hasSuffix("!") && !text.hasSuffix("?") { text += "." }
        let source = text as NSString
        var count = 0
        var pieces = [Int]()
        Self.words.enumerateMatches(in: text, range: NSRange(text.startIndex..., in: text)) {
            match, _, stop in
            guard let match else { return }
            pieces += tokens(source.substring(with: match.range).lowercased())
            count += 1
            if count == maximum || Task.isCancelled { stop.pointee = true }
        }
        try Task.checkCancellation()
        ids += pieces
    }
}

struct GLiNERPositions {
    let rows: Range<Int>
    let offsets: MLXArray

    func indices(for rows: Range<Int>) -> MLXArray {
        let n = (offsets.size + 1) / 2
        return offsets.take(MLXArray(rows)[0..., .newAxis] - MLXArray(0 ..< n) + (n - 1), axis: 0)
    }

    static func bucket(_ distance: Int) -> Int {
        let d = abs(distance)
        guard d > 128 else { return distance }
        let magnitude = 128 + Int(ceil(log(Double(d) / 128) / log(511.0 / 128) * 127))
        return distance < 0 ? -magnitude : magnitude
    }

    init(length: Int) {
        let radius = min(256, Self.bucket(length - 1))
        let start = 256 - radius
        rows = start ..< min(512, 257 + radius)
        offsets = MLXArray(
            (1 - length ..< length).map {
                Int32(min(511, max(0, 256 + Self.bucket($0))) - start)
            })
    }
}

/// Gather both relative terms directly into the scaled attention scores.
enum GLiNERScores {
    private static let kernel = MLXFast.metalKernel(
        name: "gliner_scores",
        inputNames: ["scores", "c2p", "p2c", "offsets", "start", "scale"],
        outputNames: ["out"],
        source: """
            uint j = thread_position_in_grid.x;
            uint i = thread_position_in_grid.y;
            uint h = thread_position_in_grid.z;
            uint n = scores_shape[2];
            uint width = c2p_shape[2];
            uint row = start + i;
            uint bucket = offsets[row + n - 1 - j];
            uint index = (h * scores_shape[1] + i) * n + j;
            float a = c2p[(h * n + row) * width + bucket];
            float b = p2c[(h * n + j) * width + bucket];
            out[index] = (float(scores[index]) + a + b) * scale;
            """)

    static func apply(
        _ scores: MLXArray, c2p: MLXArray, p2c: MLXArray,
        positions: GLiNERPositions, range: Range<Int>, scale: Float
    ) -> MLXArray {
        if Device.defaultDevice().deviceType == .gpu {
            return kernel(
                [scores, c2p, p2c, positions.offsets, Int32(range.lowerBound), scale],
                grid: (scores.dim(2), range.count, scores.dim(0)),
                threadGroup: (min(scores.dim(2), 256), 1, 1),
                outputShapes: [scores.shape], outputDTypes: [scores.dtype])[0]
        }
        // Transposing the second gather makes both terms use bucket(i-j).
        let index = broadcast(positions.indices(for: range)[.newAxis], to: scores.shape)
        let bias =
            takeAlong(c2p[0..., range], index, axis: 2)
            + takeAlong(p2c, index.transposed(0, 2, 1), axis: 2).transposed(0, 2, 1)
        return (scores + bias) * scale
    }
}

final class GLiNERLayer: Module {
    static let tileSize = 512

    @ModuleInfo var query: Linear
    @ModuleInfo var key: Linear
    @ModuleInfo var value: Linear
    @ModuleInfo var attentionOutput: Linear
    @ModuleInfo var attentionNorm: LayerNorm
    @ModuleInfo var intermediate: Linear
    @ModuleInfo var output: Linear
    @ModuleInfo var outputNorm: LayerNorm

    init(eps: Float) {
        _query.wrappedValue = Linear(768, 768)
        _key.wrappedValue = Linear(768, 768)
        _value.wrappedValue = Linear(768, 768)
        _attentionOutput.wrappedValue = Linear(768, 768)
        _attentionNorm.wrappedValue = LayerNorm(dimensions: 768, eps: eps)
        _intermediate.wrappedValue = Linear(768, 3072)
        _output.wrappedValue = Linear(3072, 768)
        _outputNorm.wrappedValue = LayerNorm(dimensions: 768, eps: eps)
    }

    func callAsFunction(
        _ x: MLXArray, relative: MLXArray, positions: GLiNERPositions, markers: MLXArray?
    ) throws -> MLXArray {
        let n = x.dim(0)
        func heads(_ x: MLXArray) -> MLXArray {
            x.reshaped(-1, 12, 64).transposed(1, 0, 2)
        }
        let shared = concatenated([x, relative])
        let q = heads(query(shared))
        let k = heads(key(shared))
        let v = heads(value(x))
        let keys = k[0..., ..<n]
        let queries = q[0..., ..<n]
        let c2p = matmul(queries, k[0..., n...].transposed(0, 2, 1))
        let p2c = matmul(keys, q[0..., n...].transposed(0, 2, 1))
        let scale = 1 / sqrt(Float(64 * 3))
        var chunks = [MLXArray]()
        var pending: MLXArray?
        // Bound the temporary per-head score matrices for long inputs.
        let step = max(1, Self.tileSize * Self.tileSize / n)
        for start in stride(from: 0, to: n, by: step) {
            try Task.checkCancellation()
            let range = start ..< min(start + step, n)
            let scores = matmul(queries[0..., range], keys.transposed(0, 2, 1))
            let scaled = GLiNERScores.apply(
                scores, c2p: c2p, p2c: p2c, positions: positions, range: range, scale: scale)
            let chunk = matmul(softmax(scaled, axis: -1, precise: true), v)
            // Overlap graph construction with GPU execution, keeping two chunks in flight.
            if step < n {
                asyncEval(chunk)
                if let pending { eval(pending) }
                pending = chunk
            }
            chunks.append(chunk)
        }
        if let pending { eval(pending) }
        let context = concatenated(chunks, axis: 1).transposed(1, 0, 2).reshaped(n, 768)
        // Only marker rows reach the classifier after the last attention layer.
        let h: MLXArray
        if let markers {
            h = attentionNorm(
                x.take(markers, axis: 0) + attentionOutput(context.take(markers, axis: 0)))
        } else {
            h = attentionNorm(x + attentionOutput(context))
        }
        return outputNorm(h + output(gelu(intermediate(h))))
    }
}

final class GLiNER: Module, DecisionModel, InputOnlyEmbeddingsProviding {
    let config: GLiNERConfiguration
    @ModuleInfo var words: Embedding
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var positions: Embedding
    @ModuleInfo var positionNorm: LayerNorm
    @ModuleInfo private var layers: [GLiNERLayer]
    @ModuleInfo var hidden: Linear
    @ModuleInfo var classifier: Linear

    var excludedCheckpointNamespaces: [String] {
        ["boundary_head", "record_decoder", "relation_scorer"]
    }
    var inputOnlyEmbeddings: [Embedding] { [words] }
    let decisionCapabilities = DecisionCapabilities(
        questionKinds: [.choice, .score, .bool], media: [])

    init(configurationData: Data) throws {
        let c = try JSONDecoder.json5().decode(GLiNERConfiguration.self, from: configurationData)
        guard c.supported else {
            throw DecisionError.unsupportedModel("Unsupported GLiNER configuration")
        }
        config = c
        let eps = c.encoder_config.layer_norm_eps
        _words.wrappedValue = Embedding(embeddingCount: 250112, dimensions: 768)
        _norm.wrappedValue = LayerNorm(dimensions: 768, eps: eps)
        _positions.wrappedValue = Embedding(embeddingCount: 512, dimensions: 768)
        _positionNorm.wrappedValue = LayerNorm(dimensions: 768, eps: eps)
        _layers.wrappedValue = (0 ..< 12).map { _ in GLiNERLayer(eps: eps) }
        _hidden.wrappedValue = Linear(768, 1536)
        _classifier.wrappedValue = Linear(1536, 1)
        super.init()
        words.freeze()
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let names = [
            "encoder.embeddings.word_embeddings": "words", "encoder.embeddings.LayerNorm": "norm",
            "encoder.encoder.rel_embeddings": "positions",
            "encoder.encoder.LayerNorm": "positionNorm",
            "classifier.0": "hidden", "classifier.3": "classifier",
            "attention.self.query_proj": "query", "attention.self.key_proj": "key",
            "attention.self.value_proj": "value",
            "attention.output.dense": "attentionOutput",
            "attention.output.LayerNorm": "attentionNorm",
            "intermediate.dense": "intermediate", "output.dense": "output",
            "output.LayerNorm": "outputNorm",
        ]
        return try checkpoint.mapNames { name in
            var parts = name.components(separatedBy: ".")
            let parameter = parts.removeLast()
            var prefix = ""
            if parts.starts(with: ["encoder", "encoder", "layer"]), parts.count > 4 {
                prefix = "layers.\(parts[3])."
                parts.removeFirst(4)
            }
            guard let key = names[parts.joined(separator: ".")] else { return name }
            return prefix + key + "." + parameter
        }
    }

    func validate(tokenizer: any Tokenizer) throws {
        for token in ["[P]", "[L]", "[SEP_STRUCT]", "[SEP_TEXT]", "[DESCRIPTION]"] {
            guard let id = tokenizer.convertTokenToId(token), id != tokenizer.unknownTokenId,
                (0 ..< config.encoder_config.vocab_size).contains(id),
                tokenizer.encode(text: token, addSpecialTokens: false) == [id]
            else { throw DecisionError.missingToken(token) }
        }
    }

    func decisionProbabilities(
        _ request: consuming DecisionRequest, tokenizer: any Tokenizer,
        options: DecisionExecutionOptions
    ) async throws -> DecisionProbabilities {
        let input = try GLiNERInput(request, tokenizer: tokenizer, maximum: config.max_len)
        guard input.ids.allSatisfy({ (0 ..< config.encoder_config.vocab_size).contains($0) }) else {
            throw DecisionError.missingToken("GLiNER token outside the encoder vocabulary")
        }
        let logits = try logits(ids: input.ids, markers: input.markers)
        let probabilities = input.groups.map { softmax(logits[$0], axis: 0) }
        eval(probabilities)
        try Task.checkCancellation()
        return DecisionProbabilities(
            probabilities: probabilities.map { $0.asArray(Float.self).map(Double.init) },
            inputTokens: input.ids.count)
    }

    func logits(ids: [Int], markers markerPositions: [Int]) throws -> MLXArray {
        let positions = GLiNERPositions(length: ids.count)
        let relative = positionNorm(self.positions.weight[positions.rows])
        var x = norm(words(MLXArray(ids)))
        let markers = MLXArray(markerPositions)
        var pending: MLXArray?
        for (i, layer) in layers.enumerated() {
            x = try layer(
                x, relative: relative, positions: positions,
                markers: i == layers.count - 1 ? markers : nil)
            // Overlap graph construction with GPU execution, keeping two layers in flight.
            if ids.count <= GLiNERLayer.tileSize && i < layers.count - 1 {
                asyncEval(x)
                if let pending { eval(pending) }
                pending = x
            }
        }
        try Task.checkCancellation()
        return classifier(relu(hidden(x))).flattened().asType(.float32)
            / config.boundary_head.classification_temperature
    }
}
