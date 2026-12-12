import MLX
import MLXLMCommon
import MLXNN
import XCTest

final class DirectExpertReductionTests: XCTestCase {
    func testWeightedExpertUnsortMatchesLegacyReductionExactly() {
        MLXRandom.seed(17)

        for (tokens, hidden) in [(8, 64), (17, 128), (257, 256)] {
            let assignmentCount = tokens * 8
            let expertIndexValues: [UInt32] = (0 ..< assignmentCount).map { index in
                UInt32((index * 13 + index / 7) % 29)
            }
            let expertIndices = MLXArray(expertIndexValues)
            let order = argSort(expertIndices)
            let inverseOrder = argSort(order)

            let outputs = MLXRandom.normal([tokens, 8, hidden]).asType(.bfloat16)
            let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)
            let sortedOutputs = outputs.reshaped(assignmentCount, hidden)[order]

            let expected = weightedExpertSum(outputs, weights)
            let actual = weightedExpertUnsort(
                sortedOutputs: sortedOutputs,
                inverseOrder: inverseOrder,
                weights: weights)
            eval(expected, actual)

            XCTAssertTrue(
                allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self),
                "tokens=\(tokens), hidden=\(hidden)")
        }
    }

    func testQuantizedSwitchGLUDirectReductionMatchesLegacyExactly() {
        MLXRandom.seed(23)

        let layer = SwitchGLU(inputDims: 64, hiddenDims: 64, numExperts: 8)
        quantize(model: layer, groupSize: 32, bits: 4)

        let tokens = 19
        let input = MLXRandom.normal([tokens, 64]).asType(.bfloat16)
        let indexValues: [UInt32] = (0 ..< tokens * 8).map { index in
            UInt32((index * 5 + index / 8) % 8)
        }
        let indices = MLXArray(indexValues).reshaped(tokens, 8)
        let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)

        XCTAssertTrue(layer.supportsDirectWeightedReduction(input, indices, weights: weights))

        let expected = layer.callAndWeightedReduce(
            input, indices, weights: weights, fuseSortedReduction: false)
        let actual = layer.callAndWeightedReduce(
            input, indices, weights: weights, fuseSortedReduction: true)
        eval(expected, actual)

        XCTAssertTrue(allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self))
    }

    func testDirectReductionEligibilityRetainsFallbacks() {
        MLXRandom.seed(29)

        let unquantized = SwitchGLU(inputDims: 64, hiddenDims: 64, numExperts: 8)
        let input = MLXRandom.normal([8, 64]).asType(.bfloat16)
        let indices = MLXArray((0 ..< 64).map { UInt32($0 % 8) }).reshaped(8, 8)
        let weights = MLXArray.ones([8, 8]).asType(.bfloat16) / 8
        XCTAssertFalse(
            unquantized.supportsDirectWeightedReduction(input, indices, weights: weights))

        let quantized = SwitchGLU(inputDims: 64, hiddenDims: 64, numExperts: 8)
        quantize(model: quantized, groupSize: 32, bits: 4)

        XCTAssertFalse(
            quantized.supportsDirectWeightedReduction(
                input[0 ..< 1], indices[0 ..< 1], weights: weights[0 ..< 1]),
            "decode-sized calls must stay on the established path")
        XCTAssertFalse(
            quantized.supportsDirectWeightedReduction(
                input.asType(.float32), indices, weights: weights),
            "non-bfloat16 calls must stay on the established path")
    }

    func testWeightedExpertUnsortVJPMatchesLegacyExactly() {
        MLXRandom.seed(37)

        for (tokens, hidden) in [(8, 64), (19, 128)] {
            let assignmentCount = tokens * 8
            let expertIndexValues: [UInt32] = (0 ..< assignmentCount).map { index in
                UInt32((index * 13 + index / 7) % 29)
            }
            let expertIndices = MLXArray(expertIndexValues)
            let order = argSort(expertIndices)
            let inverseOrder = argSort(order)

            let sortedOutputs = MLXRandom.normal([assignmentCount, hidden]).asType(.bfloat16)
            let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)
            let upstream = MLXRandom.normal([tokens, hidden]).asType(.bfloat16)

            let (expectedOut, expectedGrads) = vjp(
                { inputs in
                    let unsorted = scatterUnsort(
                        x: inputs[0], invOrder: inverseOrder, shape: inputs[1].shape)
                    return [weightedExpertSum(unsorted, inputs[1])]
                },
                primals: [sortedOutputs, weights],
                cotangents: [upstream])

            let (actualOut, actualGrads) = vjp(
                { inputs in
                    [
                        weightedExpertUnsort(
                            sortedOutputs: inputs[0],
                            inverseOrder: inverseOrder,
                            weights: inputs[1])
                    ]
                },
                primals: [sortedOutputs, weights],
                cotangents: [upstream])

            eval(expectedOut, actualOut, expectedGrads, actualGrads)

            XCTAssertTrue(
                allClose(actualOut[0], expectedOut[0], rtol: 0, atol: 0).item(Bool.self),
                "forward mismatch for tokens=\(tokens), hidden=\(hidden)")
            XCTAssertTrue(
                allClose(actualGrads[0], expectedGrads[0], rtol: 0, atol: 0).item(Bool.self),
                "sortedOutputs VJP mismatch for tokens=\(tokens), hidden=\(hidden)")
            XCTAssertTrue(
                allClose(actualGrads[1], expectedGrads[1], rtol: 0, atol: 0).item(Bool.self),
                "weights VJP mismatch for tokens=\(tokens), hidden=\(hidden)")
            XCTAssertGreaterThan(abs(actualGrads[0].asType(.float32)).max().item(Float.self), 0)
            XCTAssertGreaterThan(abs(actualGrads[1].asType(.float32)).max().item(Float.self), 0)
        }
    }

    func testQuantizedSwitchGLUDirectReductionVJPMatchesLegacy() {
        MLXRandom.seed(41)

        let layer = SwitchGLU(inputDims: 64, hiddenDims: 64, numExperts: 8)
        quantize(model: layer, groupSize: 32, bits: 4)
        layer.freeze()

        let tokens = 19
        let input = MLXRandom.normal([tokens, 64]).asType(.bfloat16)
        let indexValues: [UInt32] = (0 ..< tokens * 8).map { index in
            UInt32((index * 5 + index / 8) % 8)
        }
        let indices = MLXArray(indexValues).reshaped(tokens, 8)
        let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)
        let projection = MLXRandom.normal([tokens, 64]).asType(.bfloat16)

        XCTAssertTrue(layer.supportsDirectWeightedReduction(input, indices, weights: weights))

        let (expectedLoss, expectedGrads) = valueAndGrad(
            { (inputs: [MLXArray]) in
                let y = layer.callAndWeightedReduce(
                    inputs[0], indices, weights: inputs[1], fuseSortedReduction: false)
                return [(y * projection).asType(.float32).sum()]
            },
            argumentNumbers: [0, 1])([input, weights])

        let (actualLoss, actualGrads) = valueAndGrad(
            { (inputs: [MLXArray]) in
                let y = layer.callAndWeightedReduce(
                    inputs[0], indices, weights: inputs[1], fuseSortedReduction: true)
                return [(y * projection).asType(.float32).sum()]
            },
            argumentNumbers: [0, 1])([input, weights])

        eval(expectedLoss, actualLoss, expectedGrads, actualGrads)

        XCTAssertTrue(allClose(actualLoss[0], expectedLoss[0], rtol: 0, atol: 0).item(Bool.self))
        // gatherSort's backward pass accumulates 8 expert rows per token via bfloat16 GPU
        // scatter_add, whose atomic reduction order introduces small bfloat16 rounding noise.
        XCTAssertTrue(
            allClose(actualGrads[0], expectedGrads[0], rtol: 2e-2, atol: 1e-2).item(Bool.self))
        XCTAssertTrue(allClose(actualGrads[1], expectedGrads[1], rtol: 0, atol: 0).item(Bool.self))
        XCTAssertGreaterThan(abs(actualGrads[0].asType(.float32)).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(actualGrads[1].asType(.float32)).max().item(Float.self), 0)
    }

    func testWeightedExpertUnsortVJPPartialGradientsAndFloat32Cotangent() {
        MLXRandom.seed(47)

        let tokens = 12
        let hidden = 64
        let assignmentCount = tokens * 8
        let expertIndices = MLXArray((0 ..< assignmentCount).map { UInt32(($0 * 11 + 3) % 17) })
        let inverseOrder = argSort(argSort(expertIndices))
        let sortedOutputs = MLXRandom.normal([assignmentCount, hidden]).asType(.bfloat16)
        let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)
        let proj = MLXRandom.normal([tokens, hidden]).asType(.bfloat16)

        // Differentiate with respect to sortedOutputs only (weights constant).
        let (expectedOutOnly, expectedGradOutOnly) = valueAndGrad({ (inputs: [MLXArray]) in
            let unsorted = scatterUnsort(
                x: inputs[0], invOrder: inverseOrder, shape: weights.shape)
            return [(weightedExpertSum(unsorted, weights) * proj).asType(.float32).sum()]
        })([sortedOutputs])
        let (actualOutOnly, actualGradOutOnly) = valueAndGrad({ (inputs: [MLXArray]) in
            let y = weightedExpertUnsort(
                sortedOutputs: inputs[0], inverseOrder: inverseOrder, weights: weights)
            return [(y * proj).asType(.float32).sum()]
        })([sortedOutputs])

        // Differentiate with respect to weights only (sortedOutputs constant).
        let (expectedWOnly, expectedGradWOnly) = valueAndGrad({ (inputs: [MLXArray]) in
            let unsorted = scatterUnsort(
                x: sortedOutputs, invOrder: inverseOrder, shape: inputs[0].shape)
            return [(weightedExpertSum(unsorted, inputs[0]) * proj).asType(.float32).sum()]
        })([weights])
        let (actualWOnly, actualGradWOnly) = valueAndGrad({ (inputs: [MLXArray]) in
            let y = weightedExpertUnsort(
                sortedOutputs: sortedOutputs, inverseOrder: inverseOrder, weights: inputs[0])
            return [(y * proj).asType(.float32).sum()]
        })([weights])

        // Float32 upstream cotangent should match legacy VJP and keep bfloat16 primal grad dtypes.
        let upstreamFP32 = MLXRandom.normal([tokens, hidden]).asType(.float32)
        let (_, expectedFP32Grads) = vjp(
            { inputs in
                let unsorted = scatterUnsort(
                    x: inputs[0], invOrder: inverseOrder, shape: inputs[1].shape)
                return [weightedExpertSum(unsorted, inputs[1])]
            },
            primals: [sortedOutputs, weights],
            cotangents: [upstreamFP32])
        let (_, actualFP32Grads) = vjp(
            { inputs in
                [
                    weightedExpertUnsort(
                        sortedOutputs: inputs[0],
                        inverseOrder: inverseOrder,
                        weights: inputs[1])
                ]
            },
            primals: [sortedOutputs, weights],
            cotangents: [upstreamFP32])

        eval(
            expectedOutOnly, actualOutOnly, expectedGradOutOnly, actualGradOutOnly,
            expectedWOnly, actualWOnly, expectedGradWOnly, actualGradWOnly,
            expectedFP32Grads, actualFP32Grads)

        XCTAssertTrue(
            allClose(actualOutOnly[0], expectedOutOnly[0], rtol: 0, atol: 0).item(Bool.self))
        XCTAssertTrue(
            allClose(actualGradOutOnly[0], expectedGradOutOnly[0], rtol: 0, atol: 0).item(Bool.self)
        )
        XCTAssertTrue(allClose(actualWOnly[0], expectedWOnly[0], rtol: 0, atol: 0).item(Bool.self))
        XCTAssertTrue(
            allClose(actualGradWOnly[0], expectedGradWOnly[0], rtol: 0, atol: 0).item(Bool.self))
        XCTAssertEqual(actualFP32Grads[0].dtype, .bfloat16)
        XCTAssertEqual(actualFP32Grads[1].dtype, .bfloat16)
        XCTAssertTrue(
            allClose(actualFP32Grads[0], expectedFP32Grads[0], rtol: 0, atol: 0).item(Bool.self))
        XCTAssertTrue(
            allClose(actualFP32Grads[1], expectedFP32Grads[1], rtol: 0, atol: 0).item(Bool.self))
    }

    func testMoERouterTopKTrainingFallbackVJPMatchesChain() {
        MLXRandom.seed(59)

        let k = 8
        let experts = 32
        let upstream = MLXRandom.normal([1, 1, k]).asType(.bfloat16)

        for normalize in [false, true] {
            let gates = softmax(MLXRandom.normal([1, 1, experts]), axis: -1).asType(.bfloat16)
            XCTAssertTrue(supportsFusedRouterTopK(gates, k: k))

            let (expectedOut, expectedGrads) = vjp(
                { inputs in
                    let kth = experts - k
                    let inds = stopGradient(
                        MLX.argPartition(inputs[0], kth: kth, axis: -1)[.ellipsis, (kth)...])
                    var scores = MLX.takeAlong(inputs[0], inds, axis: -1)
                    if normalize {
                        scores = scores / scores.sum(axis: -1, keepDims: true)
                    }
                    return [scores]
                },
                primals: [gates],
                cotangents: [upstream])
            let (actualOut, actualGrads) = vjp(
                { inputs in
                    let (_, scores) = moeRouterTopK(
                        inputs[0], k: k, normalize: normalize, useFusedKernel: false)
                    return [scores]
                },
                primals: [gates],
                cotangents: [upstream])
            eval(expectedOut, actualOut, expectedGrads, actualGrads)

            XCTAssertTrue(
                allClose(actualOut[0], expectedOut[0], rtol: 0, atol: 0).item(Bool.self))
            XCTAssertTrue(
                allClose(actualGrads[0], expectedGrads[0], rtol: 0, atol: 0).item(Bool.self))
            XCTAssertGreaterThan(abs(actualGrads[0].asType(.float32)).max().item(Float.self), 0)
        }
    }

    func testWeightedExpertUnsortWorksInsideCompile() {
        MLXRandom.seed(43)

        let tokens = 8
        let hidden = 64
        let assignmentCount = tokens * 8
        let expertIndices = MLXArray((0 ..< assignmentCount).map { UInt32(($0 * 7) % 16) })
        let order = argSort(expertIndices)
        let inverseOrder = argSort(order)
        let sortedOutputs = MLXRandom.normal([assignmentCount, hidden]).asType(.bfloat16)
        let weights = softmax(MLXRandom.normal([tokens, 8]), axis: -1).asType(.bfloat16)

        let compiled = compile { sortedOutputs, inverseOrder, weights in
            weightedExpertUnsort(
                sortedOutputs: sortedOutputs,
                inverseOrder: inverseOrder,
                weights: weights)
        }

        let expected = weightedExpertUnsort(
            sortedOutputs: sortedOutputs,
            inverseOrder: inverseOrder,
            weights: weights)
        let actual = compiled(sortedOutputs, inverseOrder, weights)
        eval(expected, actual)

        XCTAssertTrue(allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self))
    }
}
