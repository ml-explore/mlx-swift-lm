// Copyright © 2026 Apple Inc.

import Foundation

extension ScriptedColor: Codable {
    private enum CodingKeys: String, CodingKey {
        case red, green, blue
    }

    /// Decodes a name, such as `"red"`, or `{ "red": 1, "green": 0.5, "blue": 0 }`.
    public init(from decoder: any Decoder) throws {
        if let name = try? decoder.singleValueContainer().decode(String.self) {
            guard let color = Self.named[name] else {
                throw DecodingError.dataCorrupted(
                    .init(
                        codingPath: decoder.codingPath,
                        debugDescription:
                            "Unknown color \(name); use one of \(Self.named.keys.sorted())"))
            }
            self = color
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            red: try container.decode(Double.self, forKey: .red),
            green: try container.decode(Double.self, forKey: .green),
            blue: try container.decode(Double.self, forKey: .blue))
    }

    /// Encodes a name when the color has one.
    public func encode(to encoder: any Encoder) throws {
        if let name = Self.named.first(where: { $0.value == self })?.key {
            var container = encoder.singleValueContainer()
            try container.encode(name)
            return
        }
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(red, forKey: .red)
        try container.encode(green, forKey: .green)
        try container.encode(blue, forKey: .blue)
    }
}

extension ScriptedImage: Codable {
    private enum CodingKeys: String, CodingKey {
        case solid, gradient, width, height, source, label
    }

    /// Decodes `{ "solid": "red" }` or `{ "gradient": ["red", "blue"] }`, with optional
    /// `width` and `height` (default 64), `source` (default `"ciImage"`), and `label`.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let fill: Fill
        if let color = try container.decodeIfPresent(ScriptedColor.self, forKey: .solid) {
            fill = .solid(color)
        } else if let colors = try container.decodeIfPresent(
            [ScriptedColor].self, forKey: .gradient)
        {
            guard colors.count == 2 else {
                throw DecodingError.dataCorruptedError(
                    forKey: .gradient, in: container,
                    debugDescription: "A gradient needs two colors")
            }
            fill = .gradient(colors[0], colors[1])
        } else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription: "An image needs solid or gradient"))
        }
        self.init(
            fill,
            width: try container.decodeIfPresent(Int.self, forKey: .width) ?? 64,
            height: try container.decodeIfPresent(Int.self, forKey: .height) ?? 64,
            source: try container.decodeIfPresent(Source.self, forKey: .source) ?? .ciImage,
            label: try container.decodeIfPresent(String.self, forKey: .label))
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch fill {
        case .solid(let color): try container.encode(color, forKey: .solid)
        case .gradient(let from, let to): try container.encode([from, to], forKey: .gradient)
        }
        try container.encode(width, forKey: .width)
        try container.encode(height, forKey: .height)
        try container.encode(source, forKey: .source)
        try container.encodeIfPresent(label, forKey: .label)
    }
}

extension ScriptedVideo: Codable {
    private enum CodingKeys: String, CodingKey {
        case frames, fps
    }

    /// Decodes `{ "frames": [images], "fps": 2 }`; `fps` defaults to 2.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            frames: try container.decode([ScriptedImage].self, forKey: .frames),
            framesPerSecond: try container.decodeIfPresent(Double.self, forKey: .fps) ?? 2)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(frames, forKey: .frames)
        try container.encode(framesPerSecond, forKey: .fps)
    }
}

extension ScriptedAudio: Codable {
    private enum CodingKeys: String, CodingKey {
        case tone, silence, seconds
        case sampleRate = "sample_rate"
        case source
    }

    /// Decodes `{ "tone": 440 }` or `{ "silence": true }`, with optional `seconds`
    /// (default 1), `sample_rate` (default 16000), and `source` (default `"array"`).
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let signal: Signal
        if let frequency = try container.decodeIfPresent(Double.self, forKey: .tone) {
            signal = .tone(frequency)
        } else if try container.decodeIfPresent(Bool.self, forKey: .silence) == true {
            signal = .silence
        } else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription: "Audio needs tone or silence"))
        }
        self.init(
            signal,
            seconds: try container.decodeIfPresent(Double.self, forKey: .seconds) ?? 1,
            sampleRate: try container.decodeIfPresent(Double.self, forKey: .sampleRate)
                ?? 16_000,
            source: try container.decodeIfPresent(Source.self, forKey: .source) ?? .array)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch signal {
        case .tone(let frequency): try container.encode(frequency, forKey: .tone)
        case .silence: try container.encode(true, forKey: .silence)
        }
        try container.encode(seconds, forKey: .seconds)
        try container.encode(sampleRate, forKey: .sampleRate)
        try container.encode(source, forKey: .source)
    }
}
