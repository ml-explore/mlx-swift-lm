// Copyright © 2026 Apple Inc.

/// The rotary embedding entries of a `config.json`.
///
/// `transformers` 5 writes the base, the scaling and the partial rotary factor inside
/// `rope_parameters`. Older exports use the top level `rope_theta`, `rope_scaling` and
/// `partial_rotary_factor`. As in `transformers`, a non-empty `rope_scaling` entry takes
/// precedence over `rope_parameters`, and a value inside the entry over the top level one.
package struct RopeSettings: Decodable {
    package let theta: Float?
    /// `nil` when the configuration asks for no scaling.
    package let scaling: [String: StringOrNumber]?
    package let partialRotaryFactor: Float?

    private enum CodingKeys: String, CodingKey {
        case theta = "rope_theta"
        case scaling = "rope_scaling"
        case parameters = "rope_parameters"
        case partialRotaryFactor = "partial_rotary_factor"
    }

    /// A value `StringOrNumber` cannot hold, such as `null`, counts as absent.
    private struct Value: Decodable {
        let value: StringOrNumber?

        init(from decoder: Decoder) {
            value = try? StringOrNumber(from: decoder)
        }
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        var scaling = try container.decodeIfPresent([String: Value].self, forKey: .scaling)?
            .compactMapValues(\.value)
        // Kept as an empty dictionary it would fail the checks for a missing `factor`.
        if scaling?.isEmpty == true { scaling = nil }

        var parameters: [String: StringOrNumber]?
        if scaling == nil {
            // Keyed by layer type when the layers differ.
            if let byLayerType = try? container.decodeIfPresent(
                [String: [String: Value]?].self, forKey: .parameters)
            {
                parameters = byLayerType["full_attention"]??.compactMapValues(\.value)
            } else {
                parameters = try container.decodeIfPresent(
                    [String: Value].self, forKey: .parameters)?.compactMapValues(\.value)
            }
        }

        let entry = parameters ?? scaling
        theta =
            try entry?["rope_theta"]?.asFloat()
            ?? container.decodeIfPresent(Float.self, forKey: .theta)
        partialRotaryFactor =
            try entry?["partial_rotary_factor"]?.asFloat()
            ?? container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor)

        // `initializeRope` has no dynamic scaling, which leaves the embedding unchanged
        // up to `max_position_embeddings`.
        let type = parameters?["rope_type"] ?? parameters?["type"]
        let unscaled: [StringOrNumber?] = [nil, .string("default"), .string("dynamic")]
        self.scaling = unscaled.contains(type) ? scaling : parameters
    }
}
