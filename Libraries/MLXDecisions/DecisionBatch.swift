// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Batch independent, right-padded questions over one cached state.
enum DecisionBatch {
    static func scoreBranches(
        _ branches: [[Int]], trunk: Int, cache: [KVCache], tokenBudget: Int,
        maxRows: Int = .max, maxWidth: Int = .max,
        hiddenStates: (MLXArray, [KVCache]) throws -> MLXArray,
        score: (MLXArray) -> MLXArray
    ) throws -> MLXArray {
        var out = [MLXArray]()
        let chunks = D1Prompt.chunks(
            lengths: branches.map(\.count), trunk: trunk, budget: tokenBudget, maxRows: maxRows,
            maxWidth: maxWidth)
        for chunk in chunks {
            try Task.checkCancellation()
            let rows = chunk.map { branches[$0] }
            let width = rows.map(\.count).max() ?? 0
            let padded = MLXArray(
                rows.flatMap { row in
                    row.map { Int32($0) } + Array(repeating: 0, count: width - row.count)
                }, [rows.count, width])
            let hidden = try hiddenStates(padded, tile(cache, count: rows.count))
            // A windowed forward returns only the final window.
            let skipped = width - hidden.dim(1)
            let last = MLXArray(rows.map { Int32($0.count - skipped - 1) })
            let z = score(hidden[MLXArray(Int32(0) ..< Int32(rows.count)), last])
            // A single batch is already in request order. Its caller reads the scores.
            if chunks.count == 1 { return z }
            eval(z)
            out.append(z)
        }
        // Chunks follow length, so put the rows back in branch order.
        var rowOfBranch = [Int32](repeating: 0, count: branches.count)
        for (row, branch) in chunks.joined().enumerated() {
            rowOfBranch[branch] = Int32(row)
        }
        return concatenated(out, axis: 0).take(MLXArray(rowOfBranch), axis: 0)
    }

    /// Each branch needs its own attention, convolution and (on Qwen) recurrent state.
    static func tile(_ cache: [KVCache], count: Int) -> [KVCache] {
        func repeated(_ x: MLXArray) -> MLXArray {
            broadcast(x, to: [count] + x.shape.dropFirst())
        }
        return cache.map { source -> KVCache in
            if let conv = source as? MambaCache {
                let copy = MambaCache()
                copy[0] = conv[0].map(repeated)
                copy[1] = conv[1].map(repeated)
                return copy
            }
            let copy = KVCacheSimple()
            copy.state = source.state.map(repeated)
            return copy
        }
    }
}

/// The base model is a child module at `base` in the decision wrapper.
protocol DecisionBackboneProviding: ModelComponentsProviding {
    associatedtype Backbone: ModelComponentsProviding
    var base: Backbone { get }
}

extension DecisionBackboneProviding {
    var modelComponents: [ModelComponent: [CheckpointComponent]] {
        base.modelComponents.mapValues { parts in
            parts.map {
                CheckpointComponent(
                    name: $0.name, namespaces: $0.namespaces, destination: "base.\($0.destination)",
                    excludedNamespaces: $0.excludedNamespaces)
            }
        }
    }

    var onDemandComponents: [AnyOnDemandComponent] { base.onDemandComponents }
}
