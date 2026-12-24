//  PEFTAdapter.swift
//  mlx-libraries
//
//  Created by Sachin Desai on 5/21/26.
//

// Loader for PEFT-format LoRA adapters (the format used by Hugging Face's
// `peft` library). Converts to the MLX-native `LoRAContainer` representation.

import Foundation
import MLX
import MLXNN

/// PEFT `adapter_config.json` schema. Only the fields we use are decoded.
public struct PEFTAdapterConfiguration: Codable, Sendable {
    public let peftType: String
    public let r: Int
    public let loraAlpha: Float
    public let loraDropout: Float
    /// The adapted module names, or one regular expression when PEFT saved a string.
    public let targetModules: [String]
    public let useDora: Bool
    /// Whether the scale is `lora_alpha / sqrt(r)` (rank-stabilized LoRA) instead of
    /// `lora_alpha / r`.
    public let useRslora: Bool
    /// Per-module ranks that differ from `r`.
    public let rankPattern: [String: Int]
    /// Per-module alphas that differ from `lora_alpha`.
    public let alphaPattern: [String: Float]
    /// Modules trained in full and saved beside the LoRA weights.
    public let modulesToSave: [String]
    /// Which biases were trained: `none`, `all` or `lora_only`.
    public let bias: String
    /// Whether the B matrices were trained with a bias.
    public let loraBias: Bool
    /// The token sequence that switches an activated LoRA (aLoRA) on.
    public let aloraInvocationTokens: [Int]
    /// Parameters adapted directly, such as the stacked weights of mixture-of-experts layers.
    public let targetParameters: [String]
    /// Base layer ranges repeated to build a deeper model before the adapter applies.
    public let layerReplication: [[Int]]

    enum CodingKeys: String, CodingKey {
        case peftType = "peft_type"
        case r = "r"
        case loraAlpha = "lora_alpha"
        case loraDropout = "lora_dropout"
        case targetModules = "target_modules"
        case useDora = "use_dora"
        case useRslora = "use_rslora"
        case rankPattern = "rank_pattern"
        case alphaPattern = "alpha_pattern"
        case modulesToSave = "modules_to_save"
        case bias = "bias"
        case loraBias = "lora_bias"
        case aloraInvocationTokens = "alora_invocation_tokens"
        case targetParameters = "target_parameters"
        case layerReplication = "layer_replication"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        peftType = try c.decodeIfPresent(String.self, forKey: .peftType) ?? "LORA"
        r = try c.decode(Int.self, forKey: .r)
        loraAlpha = try c.decode(Float.self, forKey: .loraAlpha)
        let loraDropout = try c.decodeIfPresent(Float.self, forKey: .loraDropout) ?? 0.0
        guard LoRAConfiguration.LoRAParameters.isValidDropout(loraDropout) else {
            throw DecodingError.dataCorruptedError(
                forKey: .loraDropout, in: c,
                debugDescription: "PEFT LoRA dropout must be in the range [0, 1)")
        }
        self.loraDropout = loraDropout
        if let pattern = try? c.decode(String.self, forKey: .targetModules) {
            targetModules = [pattern]
        } else {
            targetModules = try c.decode([String].self, forKey: .targetModules)
        }
        useDora = try c.decodeIfPresent(Bool.self, forKey: .useDora) ?? false
        useRslora = try c.decodeIfPresent(Bool.self, forKey: .useRslora) ?? false
        rankPattern = try c.decodeIfPresent([String: Int].self, forKey: .rankPattern) ?? [:]
        alphaPattern = try c.decodeIfPresent([String: Float].self, forKey: .alphaPattern) ?? [:]
        modulesToSave = try c.decodeIfPresent([String].self, forKey: .modulesToSave) ?? []
        bias = try c.decodeIfPresent(String.self, forKey: .bias) ?? "none"
        loraBias = try c.decodeIfPresent(Bool.self, forKey: .loraBias) ?? false
        aloraInvocationTokens =
            try c.decodeIfPresent([Int].self, forKey: .aloraInvocationTokens) ?? []
        targetParameters =
            try c.decodeIfPresent([String].self, forKey: .targetParameters) ?? []
        layerReplication = try c.decodeIfPresent([[Int]].self, forKey: .layerReplication) ?? []
    }

    /// The factor applied to the adapter's output.
    var scale: Float {
        useRslora ? loraAlpha / Float(r).squareRoot() : loraAlpha / Float(r)
    }
}

extension LoRAContainer {

    /// Loads a PEFT-format LoRA adapter directory and returns a
    /// ``LoRAContainer`` you can ``LoRAContainer/load(into:)`` on a model.
    ///
    /// PEFT format (Hugging Face `peft` library):
    /// ```
    /// adapter_config.json:
    ///   {
    ///     "peft_type": "LORA",
    ///     "r": 128,
    ///     "lora_alpha": 512,
    ///     "target_modules": ["o_proj"],
    ///     ...
    ///   }
    /// adapter_model.safetensors (one pair per target module per layer):
    ///   base_model.model.<inner-path>.<target_module>.lora_A.weight  shape [r, in]
    ///   base_model.model.<inner-path>.<target_module>.lora_B.weight  shape [out, r]
    /// ```
    ///
    /// MLX-native format (``LoRALinear`` / ``QLoRALinear``):
    /// ```
    /// loraA: [in, r], loraB: [r, out], scale = lora_alpha / r
    /// ```
    ///
    /// Conversion performed by this loader:
    /// - Strip the leading `base_model.model.` prefix.
    /// - Rename `.lora_A.weight` → `.lora_a`, `.lora_B.weight` → `.lora_b`.
    /// - Transpose both tensors to match MLX's `[in, r]` / `[r, out]` convention.
    /// - Compute `scale = lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`.
    ///
    /// - Parameters:
    ///   - directory: Directory containing `adapter_config.json` and
    ///     `adapter_model.safetensors`.
    ///   - numLayers: Apply the adapter to at most the last `numLayers`
    ///     entries of the model's `loraLayers`. Defaults to a large value so
    ///     the suffix slice covers every layer; pass a smaller value to
    ///     restrict adapters to only the upper N transformer blocks. Zero or
    ///     less also covers every layer.
    /// - Returns: A ``LoRAContainer`` ready to be loaded into any
    ///   ``LoRAModel``-conforming model.
    /// - Throws: ``ModelAdapterError/unsupportedAdapterType(_:)`` if the
    ///   adapter is not LORA, or if it sets `use_dora=true`, a `rank_pattern` or
    ///   `alpha_pattern` that differs from `r` or `lora_alpha`, `modules_to_save`, trained
    ///   biases (`bias` other than `none` with bias weights in the file), `lora_bias`,
    ///   `alora_invocation_tokens`, `target_parameters`, `layer_replication`, or trained token
    ///   deltas.
    public static func fromPEFT(directory: URL, numLayers: Int = 1024) throws -> LoRAContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let configData = try Data(contentsOf: configURL)
        let peft = try JSONDecoder().decode(PEFTAdapterConfiguration.self, from: configData)

        guard peft.peftType.uppercased() == "LORA" else {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT adapter type \(peft.peftType) (only LORA is supported)")
        }
        if peft.useDora {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT LORA with use_dora=true")
        }
        // A rank of zero divides the scale by zero, and a negative one is no matrix shape.
        guard peft.r > 0 else {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA with r=\(peft.r)")
        }
        // One rank and scale apply to every adapted layer.
        if peft.rankPattern.values.contains(where: { $0 != peft.r })
            || peft.alphaPattern.values.contains(where: { $0 != peft.loraAlpha })
        {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT LORA with rank_pattern or alpha_pattern")
        }
        // Fully trained modules and biases would otherwise be dropped with the other
        // non-LoRA keys.
        if !peft.modulesToSave.isEmpty {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT LORA with modules_to_save")
        }
        if peft.loraBias {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA with lora_bias=true")
        }
        // An activated LoRA is off until its invocation tokens appear; applied as a plain LoRA it
        // would change every position.
        if !peft.aloraInvocationTokens.isEmpty {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT LORA with alora_invocation_tokens")
        }
        if !peft.targetParameters.isEmpty {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA with target_parameters")
        }
        // The adapter's layers follow the replicated stack, not the model's own layers.
        if !peft.layerReplication.isEmpty {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA with layer_replication")
        }

        let weightsURL = directory.appending(component: "adapter_model.safetensors")
        let raw = try MLX.loadArrays(url: weightsURL)
        // A model without biases in the adapted layers saves none, and then nothing is lost.
        if peft.bias != "none", raw.keys.contains(where: { $0.hasSuffix(".bias") }) {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA with bias=\(peft.bias)")
        }
        let (renamed, keys) = try renamePEFTWeights(
            raw, targetModules: peft.targetModules, rank: peft.r)

        let configuration = LoRAConfiguration(
            numLayers: numLayers,
            fineTuneType: .lora,
            loraParameters: LoRAConfiguration.LoRAParameters(
                rank: peft.r, scale: peft.scale, dropout: peft.loraDropout, keys: keys))

        return LoRAContainer(
            configuration: configuration,
            parameters: ModuleParameters.unflattened(renamed))
    }

    /// PEFT key → MLX key transformation, plus tensor transposition.
    /// Returns (renamed_weights, mlx_target_keys).
    private static func renamePEFTWeights(
        _ raw: [String: MLXArray], targetModules: [String], rank: Int
    ) throws -> ([String: MLXArray], [String]) {
        var renamed: [String: MLXArray] = [:]
        var seenTargetKeys = Set<String>()
        var modulesWithA = Set<String>()
        var modulesWithB = Set<String>()

        for (key, tensor) in raw {
            // Drop the leading "base_model.model." prefix that PEFT injects.
            var k = key
            if k.hasPrefix("base_model.model.") {
                k = String(k.dropFirst("base_model.model.".count))
            }

            let suffix: String
            let mlxParam: String
            if k.hasSuffix(".lora_A.weight") {
                suffix = ".lora_A.weight"
                mlxParam = ".lora_a"
                modulesWithA.insert(String(k.dropLast(suffix.count)))
            } else if k.hasSuffix(".lora_B.weight") {
                suffix = ".lora_B.weight"
                mlxParam = ".lora_b"
                modulesWithB.insert(String(k.dropLast(suffix.count)))
            } else if k.contains("lora_") {
                // An embedding's lora_embedding_A, or a key with an adapter name such as
                // lora_A.default.weight, holds deltas this loader would drop.
                throw ModelAdapterError.unsupportedAdapterType("PEFT LORA weight \(key)")
            } else if k.contains("trainable_tokens_") {
                // Token rows trained through trainable_token_indices.
                throw ModelAdapterError.unsupportedAdapterType("PEFT LORA weight \(key)")
            } else {
                // Other bookkeeping tensors hold no LoRA weights.
                continue
            }

            // The layers are built with the configured rank before the weights are checked
            // against them, so a rank the file does not hold must not get that far.
            guard tensor.ndim == 2, tensor.dim(mlxParam == ".lora_a" ? 0 : 1) == rank else {
                throw ModelAdapterError.unsupportedAdapterType(
                    "PEFT LORA weight \(key) of shape \(tensor.shape) for r=\(rank)")
            }
            let modulePath = String(k.dropLast(suffix.count))
            // `Module.update` indexes the layers with this number.
            let parts = modulePath.split(separator: ".")
            if zip(parts, parts.dropFirst()).contains(where: {
                $0 == "layers" && (Int($1) ?? 0) < 0
            }) {
                throw ModelAdapterError.unsupportedAdapterType("PEFT LORA weight \(key)")
            }
            // Track which path the LoRA layer needs to live at (e.g.
            // "encoder.layers.0.self_attn.o_proj"). LoRAContainer's
            // `keys` filter walks each `loraLayers` entry and matches against
            // the path *relative to that entry*, so we strip the
            // "encoder.layers.<n>." prefix to get the layer-relative key.
            if let relative = stripLayerPrefix(modulePath) {
                seenTargetKeys.insert(relative)
            }

            // PEFT stores lora_A as [r, in] and lora_B as [out, r]. MLX wants
            // lora_a as [in, r] and lora_b as [r, out]. Transpose both.
            renamed[modulePath + mlxParam] = tensor.transposed()
        }

        guard !renamed.isEmpty else {
            throw ModelAdapterError.unsupportedAdapterType("PEFT LORA without lora_A or lora_B")
        }

        // A missing matrix would keep its initial value in the model.
        if let incomplete = modulesWithA.symmetricDifference(modulesWithB).sorted().first {
            throw ModelAdapterError.unsupportedAdapterType(
                "PEFT LORA module \(incomplete) without both lora_A and lora_B")
        }

        // Sort for determinism in tests.
        let keys = Array(seenTargetKeys).sorted()
        return (renamed, keys)
    }

    private static func stripLayerPrefix(_ path: String) -> String? {
        // Match "<encoder|model>.layers.<n>." then return the rest. This
        // matches the two common backbone layouts the project uses.
        let parts = path.split(separator: ".", omittingEmptySubsequences: false)
        // Need at least 3 parts to form "<root>.layers.<n>".
        guard parts.count >= 3 else { return nil }
        for i in 0 ... (parts.count - 3) {
            if parts[i + 1] == "layers", Int(parts[i + 2]) != nil {
                let tail = parts[(i + 3)...].joined(separator: ".")
                return tail.isEmpty ? nil : tail
            }
        }
        return nil
    }
}
