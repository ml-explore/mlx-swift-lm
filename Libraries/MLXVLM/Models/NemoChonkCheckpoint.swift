import Foundation
import MLX
import MLXLMCommon

/// The MLX Community exports count blocks, while the text model counts sublayers.
struct NemoChonkCheckpoint {
    let supportsMTP: Bool
    let language: NemoChonkConfiguration
    let hiddenSize: Int
    let epsilon: Float
    private let recurrent: Set<String>
    private let widths: [String: [(String, Int)]]
    private let maxForget: Float
    private let heads: Int
    private let reflections: Int
    private let kernelSize: Int

    init(data: Data) throws {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            var text = root["text_config"] as? [String: Any],
            let pattern = text["hybrid_layer_pattern"] as? String,
            let layers = text["num_hidden_layers"] as? Int,
            let hidden = text["hidden_size"] as? Int,
            let norm = text["rms_norm_eps"] as? NSNumber,
            let forget = text["wide_residual_max_forget"] as? NSNumber,
            let heads = text["linear_num_key_heads"] as? Int,
            let kernelSize = text["linear_conv_kernel_dim"] as? Int,
            let kd = text["linear_key_head_dim"] as? Int,
            let vd = text["linear_value_head_dim"] as? Int,
            let count = text["linear_num_householder"] as? Int,
            let attnHeads = text["num_attention_heads"] as? Int,
            let dim = text["head_dim"] as? Int,
            text["v_head_dim"] as? Int == dim,
            text["n_shared_experts"] as? Int == 1,
            text["norm_topk_prob"] as? Bool == true,
            text["scoring_func"] as? String == "sigmoid",
            text["linear_decay_lower_bound"] is NSNull || text["linear_decay_lower_bound"] == nil,
            [heads, kd, vd, count, attnHeads, dim].allSatisfy({ (1 ... 65536).contains($0) })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "Unsupported Mistral 5 Nano text configuration.")
        }
        if let mtp = text["mtp_config"] as? [String: Any], let dsa = mtp["dsa"] as? [String: Any] {
            supportsMTP =
                mtp["n_layers"] as? Int == 1 && (mtp["depth"] as? Int ?? 0) > 0
                && mtp["target_activation_layers"] as? String == "-1"
                && mtp["norm_strategy"] as? String == "megatron"
                && mtp["shortcut_moe"] as? Bool == true && mtp["is_moe"] as? Bool == true
                && mtp["nope"] as? String == "nope"
                && (dsa["rope_head_dim"] as? Int ?? 0) == 0
                && dsa["topk"] as? Int == text["index_topk"] as? Int
                && dsa["n_heads"] as? Int == text["index_n_heads"] as? Int
                && dsa["head_dim"] as? Int == text["index_head_dim"] as? Int
                && dsa["norm_eps"] as? Double == text["indexer_norm_eps"] as? Double
        } else {
            supportsMTP = false
        }
        self.heads = heads
        reflections = count
        self.kernelSize = kernelSize
        hiddenSize = hidden
        epsilon = norm.floatValue
        maxForget = forget.floatValue
        let blocks = pattern.filter { $0 == "M" || $0 == "*" }
        guard blocks.count == layers else {
            throw ModelFactoryError.invalidConfiguration(
                "Mistral 5 block count does not match its layer pattern.")
        }
        recurrent = Set(
            blocks.enumerated().compactMap { i, block in
                block == "M" ? "language_model.model.layers.\(i).self_attn" : nil
            })
        widths = [
            "wqkv_gate": [
                ("q_proj", heads * kd), ("k_proj", heads * kd * count),
                ("v_proj", heads * vd * count), ("o_gate", heads * vd),
            ],
            "w_decay_beta": [("decay_proj", heads), ("beta_proj", heads * count)],
            "qkv_proj": [("q_proj", attnHeads * dim), ("k_proj", dim), ("v_proj", dim)],
        ]
        text["model_type"] = root["model_type"]
        text["num_hidden_layers"] = pattern.count
        text["squared_relu_tanh_clamp_scale"] = text["activation_tanh_clamp_scale"]
        func group(_ keys: [String: String]) -> [String: Any] {
            keys.compactMapValues { text[$0] }
        }
        text["gdp"] = group([
            "n_qk_heads": "linear_num_key_heads", "n_v_heads": "linear_num_value_heads",
            "qk_head_dim": "linear_key_head_dim", "v_head_dim": "linear_value_head_dim",
            "conv_kernel_size": "linear_conv_kernel_dim",
            "num_householder": "linear_num_householder",
        ])
        text["dsa"] = group([
            "topk": "index_topk", "n_heads": "index_n_heads",
            "head_dim": "index_head_dim", "norm_eps": "indexer_norm_eps",
        ])
        var moe = group([
            "num_experts": "n_routed_experts", "num_experts_per_tok": "num_experts_per_tok",
            "routed_scale": "routed_scaling_factor", "expert_hidden_dim": "moe_intermediate_size",
            "expert_latent_dim": "moe_latent_size", "router_bias_space": "router_bias_space",
        ])
        moe["renorm_strategy"] = "NORMALIZED_SIGMOID"
        text["moe"] = moe
        text["residual"] = ["wide_residual": group(["num_residuals": "num_residual_streams"])]
        language = try JSONDecoder().decode(
            NemoChonkConfiguration.self,
            from: JSONSerialization.data(withJSONObject: text))
        try language.validateModelConfiguration()
    }

    // oQ stores each head's reflections together. The recurrence processes one
    // reflection across all heads. Convert rows once, including scales and offsets.
    private func reflectionMajor(_ rows: MLXArray) -> MLXArray {
        rows.reshaped(heads, reflections, -1).swappedAxes(0, 1).reshaped(rows.shape)
    }

    /// The weights of the target, without the prediction head.
    func prepare(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        try convert(source, head: false)
    }

    /// The weights of the prediction head alone, named as the drafter's `mtp` module.
    func prepareHead(_ source: ModelCheckpoint) throws -> ModelCheckpoint {
        let prefix = "language_model."
        return try convert(source, head: true).mapNames { name in
            name.hasPrefix(prefix) ? String(name.dropFirst(prefix.count)) : nil
        }
    }

    private func convert(_ source: ModelCheckpoint, head: Bool) throws -> ModelCheckpoint {
        var checkpoint = try source.mapNames { name in
            if name.hasPrefix("language_model.mtp.") != head { return nil }
            var key = name
            if let range = key.range(of: ".self_attn."),
                recurrent.contains(String(key[..<range.upperBound].dropLast()))
            {
                key.replaceSubrange(range, with: ".linear_attn.")
            }
            return key.replacingOccurrences(of: ".attention_wide_residual.", with: ".attn_conn.")
                .replacingOccurrences(of: ".ffn_wide_residual.", with: ".ffn_conn.")
                .replacingOccurrences(of: ".mlp.shortcut_norm.", with: ".shortcut_pre_norm.")
        }
        // Split packed rows and their scales together, without expanding quantized weights.
        var quant = checkpoint.perLayerQuantization
        let sourceWeights = checkpoint.weights
        for (key, tensor) in sourceWeights {
            let parts = key.split(separator: ".")
            guard parts.count > 2, let suffix = parts.last else { continue }
            let layer = String(key.dropLast(suffix.count + 1))
            let projection = String(parts[parts.count - 2])
            if let rows = widths[projection] {
                guard tensor.ndim == 2, tensor.dim(0) == rows.reduce(0, { $0 + $1.1 }) else {
                    throw ModelFactoryError.invalidConfiguration("Invalid packed rows in \(key).")
                }
                let prefix = layer.dropLast(projection.count)
                if let option = quant?.perLayerQuantization.removeValue(forKey: layer) {
                    for (name, _) in rows { quant?.perLayerQuantization[prefix + name] = option }
                }
                var start = 0
                for (name, size) in rows {
                    let part = tensor[start ..< (start + size)]
                    let reflected =
                        projection != "qkv_proj"
                        && (name == "k_proj" || name == "v_proj" || name == "beta_proj")
                    let split = "\(prefix)\(name).\(suffix)"
                    if sourceWeights[split] != nil {
                        throw ModelCheckpoint.MappingError.collision(key, split, destination: split)
                    }
                    checkpoint.weights[split] = reflected ? reflectionMajor(part) : part
                    start += size
                }
            } else if key.hasSuffix(".linear_attn.conv1d.weight"), let packed = widths["wqkv_gate"]
            {
                // The depthwise filters follow the Q, K and V rows, without the output gate.
                let channels = packed.dropLast().reduce(0) { $0 + $1.1 }
                guard tensor.shape == [channels, kernelSize, 1] else {
                    throw ModelFactoryError.invalidConfiguration(
                        "Invalid convolution shape in \(key).")
                }
                // Converted checkpoints already store reflection-major filters.
                let prefix = key.dropLast("conv1d.weight".count)
                guard sourceWeights[prefix + "wqkv_gate.weight"] != nil else { continue }
                let q = packed[0].1
                let v = q + packed[1].1
                checkpoint.weights[key] = concatenated(
                    [
                        tensor[..<q], reflectionMajor(tensor[q ..< v]),
                        reflectionMajor(tensor[v...]),
                    ], axis: 0)
                continue
            } else if suffix == "read_logit" {
                let target = (layer + ".read_weight")
                    .replacingOccurrences(
                        of: ".mlp.shortcut_wide_residual.read_weight", with: ".shortcut_read_weight"
                    )
                    .replacingOccurrences(
                        of: ".wide_residual_readout.read_weight", with: ".head_read_weight")
                checkpoint.weights[target] = sigmoid(tensor)
            } else if suffix == "write_logit" {
                checkpoint.weights[layer + ".write_weight"] = residualFactor(tensor, write: true)
            } else if suffix == "retention_logit" {
                checkpoint.weights[layer + ".retain_weight"] = residualFactor(tensor, write: false)
            } else if suffix == "weight", projection == "o_norm" {
                checkpoint.weights[layer] = tensor
            } else {
                continue
            }
            checkpoint.weights.removeValue(forKey: key)
        }
        checkpoint.perLayerQuantization = quant
        return checkpoint
    }

    // Compute once before decoding. Rounding the sigmoid before the final scale
    // changes the residual stream even for a single prompt.
    private func residualFactor(_ logits: MLXArray, write: Bool) -> MLXArray {
        guard Device.defaultDevice().deviceType == .gpu, logits.size > 0 else {
            return write ? 2 * sigmoid(logits) : 1 - maxForget * sigmoid(-logits)
        }
        return Self.factor(
            [logits.asType(.float32), MLXArray(maxForget)],
            template: [("Write", write)], grid: (logits.size, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [logits.shape], outputDTypes: [.float32])[0]
    }

    private static let factor = MLXFast.metalKernel(
        name: "nemo_residual_factor", inputNames: ["x", "forget"], outputNames: ["y"],
        source: """
            uint i = thread_position_in_grid.x;
            y[i] = Write ? 2.f / (1.f + exp(-x[i])) : 1.f - forget / (1.f + exp(x[i]));
            """)
}
