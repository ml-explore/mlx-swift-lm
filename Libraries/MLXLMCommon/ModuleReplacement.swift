// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Replace the layers of `model` that `filter` returns settings for with quantized ones.
///
/// Unlike `quantize(model:filter:)`, this can leave out any layer of a list. That function
/// supports only lists whose unquantized layers all come last.
package func quantizeLayers(
    of model: Module,
    filter: (String, Module) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?
) throws {
    let replacements = model.leafModules().flattened().compactMap {
        path, layer -> (String, Module)? in
        guard let (groupSize, bits, mode) = filter(path, layer),
            let quantized = quantizeSingle(
                layer: layer, groupSize: groupSize, bits: bits, mode: mode)
        else { return nil }
        return (path, quantized)
    }
    try replaceModules(replacements, in: model)
}

/// Replace each named module through its parent. `update(modules:)` cannot leave out the
/// first elements of an array, so each changed array gets all its elements.
func replaceModules(_ replacements: [(String, Module)], in model: Module) throws {
    let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
    var children: [String: [String: Module]] = [:]
    for (name, module) in replacements {
        var path = name.split(separator: ".").map(String.init)
        var relative: [String] = []
        repeat {
            relative.insert(path.removeLast(), at: 0)
        } while !path.isEmpty && modules[path.joined(separator: ".")] == nil
        children[path.joined(separator: "."), default: [:]][relative.joined(separator: ".")] =
            module
    }
    for (parent, updates) in children {
        guard let parentModule = parent.isEmpty ? model : modules[parent] else {
            throw POSIXError(.ENOENT)
        }
        var entries = updates
        for key in Set(updates.keys.compactMap { $0.split(separator: ".").first }) {
            let prefix = parent.isEmpty ? String(key) : "\(parent).\(key)"
            var index = 0
            while let sibling = modules["\(prefix).\(index)"] {
                entries["\(key).\(index)"] = entries["\(key).\(index)"] ?? sibling
                index += 1
            }
        }
        try parentModule.update(modules: ModuleChildren.unflattened(Array(entries)), verify: [])
    }
}
