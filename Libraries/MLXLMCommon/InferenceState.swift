// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

package struct InferenceStatePreparationFailure {
    package let modelType: String
    package let error: any Error
}

package struct InferenceStatePreparationReport {
    package let failures: [InferenceStatePreparationFailure]

    package var succeeded: Bool { failures.isEmpty }
}

private let inferenceStateLogger = MLXLogger(label: "inference-state")

/// Prepare a language model after checkpoint loading or an explicit topology
/// update.
///
/// A failed optional optimization is logged and reported while the model
/// remains usable through its unfused path. `BaseLanguageModel` values outside
/// the inference lifecycle, such as rerankers, require no preparation.
@discardableResult
package func prepareInferenceState(
    in model: BaseLanguageModel
) -> InferenceStatePreparationReport {
    guard let languageModel = model as? any LanguageModel else {
        return InferenceStatePreparationReport(failures: [])
    }

    do {
        try languageModel.prepare()
        return InferenceStatePreparationReport(failures: [])
    } catch {
        let modelType = String(reflecting: type(of: languageModel))
        inferenceStateLogger.error(
            "Failed to prepare inference state for \(modelType): \(String(describing: error))")
        return InferenceStatePreparationReport(failures: [
            .init(modelType: modelType, error: error)
        ])
    }
}

/// Prepare derived state and realize a fully loaded model before publication.
///
/// All custom checkpoint loaders should finalize through this function so
/// inference-only optimizations are applied consistently.
///
/// It also clears the MLX buffer cache. Tensors the load read and dropped, or that
/// preparation replaced, would otherwise stay there until generation clears it.
///
/// The initializers of the model drew their keys from the global random state. Each draw
/// adds a pending split to it, so evaluating the state releases the splits. Generation
/// samples from a state of its own and would never evaluate them.
@discardableResult
package func materializeModelForInference(
    _ model: BaseLanguageModel
) -> InferenceStatePreparationReport {
    let report = prepareInferenceState(in: model)
    eval(model, MLXRandom.globalState)
    Memory.clearCache()
    return report
}
