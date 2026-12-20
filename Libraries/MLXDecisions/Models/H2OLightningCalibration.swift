// Copyright © 2026 Apple Inc.
// Port of H2O-Lightning-4B's calibration head (`calhead_head.py`, h2oai/h2o-lightning-4b).

import Foundation

/// H2O-Lightning's Y_FR calibration head: a per-question temperature from the answer's own
/// probabilities and the residual stream at the last prompt position.
///
/// The head takes the answer back to temperature 1, reads 12 output features and a PCA of
/// the residual stream entering layers 10, 16, 21 and 26, and returns an exponent: the served
/// probabilities are `normalize(p ** exponent)`. The top option never changes.
struct H2OLightningCalibration: Sendable {
    /// The layers whose input the head reads, in order.
    let layers: [Int]

    let dimensions: Int
    private let lowest, highest: Double
    private let residualMean, residualScale: [Float]
    private let componentsMean: [Double]
    /// `[components, layers * dimensions]`
    private let components: Matrix
    private let baseMean, baseScale, baseWeights: [Double]
    private let netMean, netScale: [Double]
    /// Per net, per layer: weights `[out, in]` and biases.
    private let nets: [[(weights: Matrix, bias: [Double])]]

    /// The output features the head reads, of the 16 the shim computes.
    private static let featureIndex = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]

    /// A valid manifest can ship without its optional weights.
    init?(manifest data: Data, directory: URL) throws {
        struct Manifest: Decodable {
            struct Residual: Decodable {
                var layers: [Int]
                var dim: Int
            }
            var kind: String
            var weights: String
            var residual: Residual
            var featureIndex: [Int]

            enum CodingKeys: String, CodingKey {
                case kind, weights, residual
                case featureIndex = "feature_index"
            }
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        guard manifest.kind == "Y_FR", manifest.featureIndex == Self.featureIndex else {
            throw DecisionError.unsupportedModel(
                "Unknown calibration head for \(manifest.weights)")
        }
        let url = directory.appending(component: manifest.weights)
        guard FileManager.default.fileExists(atPath: url.path(percentEncoded: false)) else {
            return nil
        }
        let npz = try NumpyArchive(url)
        layers = manifest.residual.layers
        dimensions = manifest.residual.dim
        let kept = try npz.count("d")
        lowest = try npz.scalar("zlo")
        highest = try npz.scalar("zhi")
        residualMean = try npz.values("pca_mu").map(Float.init)
        residualScale = try npz.values("pca_sd").map(Float.init)
        componentsMean = try npz.values("pca_mean")
        let width = residualMean.count
        let pca = try npz.matrix("pca_comp")
        guard !layers.isEmpty, dimensions > 0, width % dimensions == 0,
            width / dimensions == layers.count, layers == Set(layers).sorted(),
            residualScale.count == width, componentsMean.count == width,
            pca.columns == width, kept <= pca.rows
        else {
            throw DecisionError.unsupportedModel("\(manifest.weights): unexpected PCA dimensions")
        }
        // The archive stores more components than the head reads.
        components = pca.prefix(rows: kept)
        baseMean = try npz.values("base_mu")
        baseScale = try npz.values("base_sd")
        baseWeights = try npz.values("base_th")
        let epochs = try npz.count("ep")
        netMean = try npz.values("scale_mu")
        netScale = try npz.values("scale_sd")
        let features = Self.featureIndex.count + kept
        guard baseMean.count == features, baseScale.count == features,
            baseWeights.count == features + 1, netMean.count == features,
            netScale.count == features
        else {
            throw DecisionError.unsupportedModel("\(manifest.weights): unexpected shapes")
        }
        let depth = try npz.count("n_layers")
        let count = epochs == 0 ? 0 : try npz.count("n_nets")
        nets = try (0 ..< count).map { net in
            var input = features
            return try (0 ..< depth).map { layer in
                let weights = try npz.matrix("net\(net)_W\(layer)")
                let bias = try npz.values("net\(net)_b\(layer)")
                guard weights.columns == input, weights.rows == bias.count else {
                    throw DecisionError.unsupportedModel("\(manifest.weights): invalid layer shape")
                }
                input = weights.rows
                return (weights, bias)
            }
        }
    }

    /// The 16 output features of one answer: `p1` at temperature 1 in option order, and the
    /// first and second reads of a re-read answer, each at the answer's temperature.
    static func features(
        _ p1: [Double], isYesNo: Bool, isImage: Bool, inputTokens: Int, temperature: Double,
        reads: (first: [Double], again: [Double])?
    ) -> [Double] {
        let sorted = p1.sorted(by: >)
        let entropy = -p1.reduce(0) { $0 + $1 * Foundation.log(max($1, 1e-300)) }
        let k = Double(p1.count)
        var x = [
            Foundation.log(max(sorted[0], 1e-300)), sorted[0] - sorted[1], entropy,
            entropy / Foundation.log(k), Foundation.log(k), isYesNo ? 1 : 0, isImage ? 1 : 0,
            Foundation.log1p(Double(max(inputTokens, 0))),
        ]
        // The two-way block is constant in the fit.
        x += [0, 0, 1, 0]
        if let reads {
            let top = p1.indices.max { p1[$0] < p1[$1] }!
            let a = atTemperatureOne(reads.first, temperature)
            let b = atTemperatureOne(reads.again, temperature)
            let argmaxA = a.indices.max { a[$0] < a[$1] }!
            let argmaxB = b.indices.max { b[$0] < b[$1] }!
            let variation = 0.5 * zip(a, b).reduce(0) { $0 + abs($1.0 - $1.1) }
            x += [abs(a[top] - b[top]), variation, argmaxA == argmaxB ? 0 : 1, 1]
        } else {
            x += [0, 0, 0, 0]
        }
        return x
    }

    /// `normalize(p ** t)`: probabilities formed at temperature `t`, taken back to 1.
    static func atTemperatureOne(_ p: [Double], _ t: Double) -> [Double] {
        normalized(p.map { Foundation.pow(max($0, 1e-300), t) })
    }

    static func normalized(_ p: [Double]) -> [Double] {
        let total = p.reduce(0, +)
        return p.map { $0 / total }
    }

    /// The calibrated probabilities of `p1`, from its features and the residual stream
    /// `[layers * dimensions]`.
    func calibrated(_ p1: [Double], features x16: [Double], residual: [Float]) -> [Double] {
        let f = Self.featureIndex.map { x16[$0] }
        var centered = [Double](repeating: 0, count: residual.count)
        for i in residual.indices {
            centered[i] =
                Double((residual[i] - residualMean[i]) / residualScale[i]) - componentsMean[i]
        }
        let x = f + components.times(centered)

        var z = baseWeights[0]
        for i in x.indices {
            z += baseWeights[i + 1] * (x[i] - baseMean[i]) / baseScale[i]
        }
        z = min(max(z, lowest), highest)
        if !nets.isEmpty {
            let scaled = x.indices.map { (x[$0] - netMean[$0]) / netScale[$0] }
            let outputs = nets.map { layers in
                var h = scaled
                for (index, layer) in layers.enumerated() {
                    h = zip(layer.weights.times(h), layer.bias).map(+)
                    if index < layers.count - 1 { h = h.map(tanh) }
                }
                return h[0]
            }
            z = min(max(z + outputs.reduce(0, +) / Double(outputs.count), lowest), highest)
        }
        let exponent = Foundation.exp(z)
        return Self.normalized(p1.map { Foundation.pow(max($0, 1e-300), exponent) })
    }
}

/// A row-major matrix, multiplied row by row without copying rows.
private struct Matrix: Sendable {
    let values: [Double]
    let columns: Int

    var rows: Int { values.count / columns }

    func prefix(rows: Int) -> Matrix {
        Matrix(values: Array(values.prefix(rows * columns)), columns: columns)
    }

    /// `self · x`, each row summed in order, as the Python reference sums it.
    func times(_ x: [Double]) -> [Double] {
        values.withUnsafeBufferPointer { all in
            (0 ..< rows).map { row in
                zip(all[row * columns ..< (row + 1) * columns], x).reduce(0) { $0 + $1.0 * $1.1 }
            }
        }
    }
}

/// The arrays of an uncompressed NumPy `.npz` archive, as Doubles.
private struct NumpyArchive {
    private var entries = [String: (values: [Double], shape: [Int])]()

    init(_ url: URL) throws {
        let file = try Data(contentsOf: url)
        func fail(_ reason: String) -> Error {
            DecisionError.unsupportedModel("\(url.lastPathComponent): \(reason)")
        }
        entries = try file.withUnsafeBytes { try Self.entries($0, fail: fail) }
    }

    /// Every entry of the archive in `bytes`. Fields and arrays are read in place, unaligned.
    private static func entries(_ bytes: UnsafeRawBufferPointer, fail: (String) -> Error) throws
        -> [String: (values: [Double], shape: [Int])]
    {
        var entries = [String: (values: [Double], shape: [Int])]()
        func integer<T: FixedWidthInteger & BitwiseCopyable>(_ offset: Int, _: T.Type) -> Int {
            Int(clamping: T(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: T.self)))
        }
        var offset = 0
        while offset + 30 <= bytes.count, integer(offset, UInt32.self) == 0x0403_4b50 {
            guard integer(offset + 8, UInt16.self) == 0 else { throw fail("compressed entries") }
            var size = integer(offset + 18, UInt32.self)
            let nameLength = integer(offset + 26, UInt16.self)
            let extraLength = integer(offset + 28, UInt16.self)
            let nameStart = offset + 30
            let start = nameStart + nameLength + extraLength
            guard start <= bytes.count else { throw fail("truncated archive header") }
            if size == 0xFFFF_FFFF {
                // The ZIP64 extra field holds the sizes.
                var extra = nameStart + nameLength
                while extra + 4 <= start, integer(extra, UInt16.self) != 1 {
                    extra += 4 + integer(extra + 2, UInt16.self)
                }
                guard extra + 20 <= start, integer(extra + 2, UInt16.self) >= 16 else {
                    throw fail("missing ZIP64 sizes")
                }
                size = integer(extra + 12, UInt64.self)
            }
            guard size <= bytes.count - start else { throw fail("truncated archive") }
            let name = String(decoding: bytes[nameStart ..< nameStart + nameLength], as: UTF8.self)
            entries[String(name.dropLast(4))] = try array(
                UnsafeRawBufferPointer(rebasing: bytes[start ..< start + size]), fail: fail)
            offset = start + size
        }
        return entries
    }

    /// One `.npy` file: little-endian `i8`, `f4` or `f8`, C order.
    private static func array(_ npy: UnsafeRawBufferPointer, fail: (String) -> Error) throws
        -> ([Double], [Int])
    {
        guard npy.count >= 12, npy[0] == 0x93, npy[1 ... 5].elementsEqual("NUMPY".utf8)
        else { throw fail("not a .npy entry") }
        let wide = npy[6] >= 2
        let length =
            wide
            ? Int(UInt32(littleEndian: npy.loadUnaligned(fromByteOffset: 8, as: UInt32.self)))
            : Int(UInt16(littleEndian: npy.loadUnaligned(fromByteOffset: 8, as: UInt16.self)))
        let headerStart = wide ? 12 : 10
        guard headerStart + length <= npy.count else { throw fail("truncated .npy header") }
        let header = String(
            decoding: npy[headerStart ..< headerStart + length], as: UTF8.self)
        guard header.contains("'fortran_order': False"),
            let descr = header.firstMatch(of: #/'descr': '([<|])([a-z])(\d)'/#),
            let shapeText = header.firstMatch(of: #/'shape': \(([^)]*)\)/#)
        else { throw fail("unsupported .npy header \(header)") }
        let body = headerStart + length
        var count = 1
        let shape = try shapeText.1.split(separator: ",").map { field in
            guard let dimension = Int(field.trimmingCharacters(in: .whitespaces)),
                dimension > 0, dimension <= (npy.count - body) / count
            else { throw fail("invalid .npy shape") }
            count *= dimension
            return dimension
        }
        func load<T: BitwiseCopyable>(_: T.Type, _ convert: (T) -> Double) throws -> [Double] {
            let stride = MemoryLayout<T>.size
            guard count <= (npy.count - body) / stride else { throw fail("truncated .npy entry") }
            return (0 ..< count).map {
                convert(npy.loadUnaligned(fromByteOffset: body + $0 * stride, as: T.self))
            }
        }
        let values: [Double] =
            switch (descr.2, descr.3) {
            case ("f", "8"): try load(Double.self) { $0 }
            case ("f", "4"): try load(Float.self) { Double($0) }
            case ("i", "8"): try load(Int64.self) { Double($0) }
            default: throw fail("unsupported dtype in \(header)")
            }
        return (values, shape)
    }

    func array(_ name: String) throws -> ([Double], [Int]) {
        guard let entry = entries[name] else {
            throw DecisionError.unsupportedModel("calibration weights: no array \(name)")
        }
        return entry
    }

    func values(_ name: String) throws -> [Double] { try array(name).0 }

    func matrix(_ name: String) throws -> Matrix {
        let (values, shape) = try array(name)
        guard shape.count == 2, shape[1] > 0 else {
            throw DecisionError.unsupportedModel("calibration weights: \(name) is not a matrix")
        }
        return Matrix(values: values, columns: shape[1])
    }

    func scalar(_ name: String) throws -> Double {
        guard let value = try values(name).first else {
            throw DecisionError.unsupportedModel("calibration weights: \(name) is empty")
        }
        return value
    }

    func count(_ name: String) throws -> Int {
        guard let value = Int(exactly: try scalar(name)), value >= 0 else {
            throw DecisionError.unsupportedModel("calibration weights: invalid count \(name)")
        }
        return value
    }
}
