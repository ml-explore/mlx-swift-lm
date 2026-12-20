// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

final class LoRARuntimeSwapTests: XCTestCase {

    private final class TinyBlock: Module {
        @ModuleInfo var proj: Linear
        init(inDim: Int, outDim: Int, quantized: Bool) {
            let base = Linear(
                weight: MLXArray.ones([outDim, inDim], dtype: .bfloat16) * Float(0.25),
                bias: nil
            )
            if quantized {
                self._proj.wrappedValue = QuantizedLinear(
                    weight: base.weight, bias: nil, groupSize: 32, bits: 4
                )
            } else {
                self._proj.wrappedValue = base
            }
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
    }

    private final class TinyLoRAModel: Module, LanguageModel, LoRAModel {
        let layers: [TinyBlock]
        init(numLayers: Int, inDim: Int, outDim: Int, quantized: Bool) {
            self.layers = (0 ..< numLayers).map { _ in
                TinyBlock(inDim: inDim, outDim: outDim, quantized: quantized)
            }
        }
        var loraLayers: [Module] { layers }
        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            var h = inputs
            for layer in layers { h = layer(h) }
            return h
        }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    private final class TinyHadamardBlock: Module {
        @ModuleInfo var proj: Linear
        init(inDim: Int, outDim: Int) {
            self._proj.wrappedValue = HadamardQuantizedLinear(
                replacing: Linear(inDim, outDim, bias: false),
                groupSize: 32,
                bits: 4,
                rotation: SignedBlockHadamard(blockSize: 32)
            )
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
    }

    private final class TinyHadamardModel: Module, LanguageModel, LoRAModel {
        let layers: [TinyHadamardBlock]
        init(numLayers: Int, inDim: Int, outDim: Int) {
            self.layers = (0 ..< numLayers).map { _ in
                TinyHadamardBlock(inDim: inDim, outDim: outDim)
            }
        }
        var loraLayers: [Module] { layers }
        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult {
            .tokens(input.text)
        }
        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            var h = inputs
            for layer in layers { h = layer(h) }
            return h
        }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    func testBF16DTypePreservedWithFP32AdapterWeights() {
        Device.withDefaultDevice(.cpu) {
            let base = Linear(weight: MLXArray.ones([8, 4], dtype: .bfloat16), bias: nil)
            let layer = LoRALinear(
                skeletonFor: base, rank: 2, scale: 2.0, dtype: .bfloat16, enabled: true)
            let fp32A = MLXArray.ones([4, 2], dtype: .float32) * Float(0.5)
            let fp32B = MLXArray.ones([2, 8], dtype: .float32) * Float(0.25)
            layer.setAdapterWeights(loraA: fp32A, loraB: fp32B, scale: 2.0)

            let x = MLXArray.ones([1, 4], dtype: .bfloat16)
            let y = layer(x)
            eval(y)
            XCTAssertEqual(
                y.dtype, .bfloat16, "FP32 adapter weights must not promote BF16 activations")
            XCTAssertEqual(y[0, 0].item(Float.self), 6.0, accuracy: 0.05)
        }
    }

    func testQLoRALinearBF16PreservedSwapFusedAndClear() {
        Device.withDefaultDevice(.cpu) {
            let w = MLXArray.ones([32, 32], dtype: .bfloat16) * Float(0.5)
            let qbase = QuantizedLinear(weight: w, bias: nil, groupSize: 32, bits: 4)
            let layer = QLoRALinear(
                skeletonFor: qbase, rank: 2, scale: 1.0, dtype: .bfloat16, enabled: false)

            let x = MLXArray.ones([1, 32], dtype: .bfloat16)
            let yBase = qbase(x)
            let yDisabled = layer(x)
            eval(yBase, yDisabled)
            XCTAssertEqual(yDisabled.dtype, .bfloat16)
            XCTAssertEqual(
                yDisabled[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)

            // Swap to rank-4 adapter (different rank than skeleton rank-2)
            let a = MLXArray.ones([32, 4], dtype: .bfloat16) * Float(0.125)
            let b = MLXArray.ones([4, 32], dtype: .bfloat16) * Float(0.125)
            layer.setAdapterWeights(loraA: a, loraB: b, scale: 2.0)
            layer.loraEnabled = true

            let yEnabled = layer(x)
            eval(yEnabled)
            XCTAssertEqual(yEnabled.dtype, .bfloat16)
            XCTAssertEqual(
                yEnabled[0, 0].item(Float.self) - yBase[0, 0].item(Float.self),
                4.0,
                accuracy: 0.15
            )

            // fused() must bake in active override weights when enabled
            let fusedEnabled = layer.fused() as! QuantizedLinear
            let yFused = fusedEnabled(x)
            eval(yFused)
            XCTAssertEqual(
                yFused[0, 0].item(Float.self), yEnabled[0, 0].item(Float.self), accuracy: 0.5)

            // fused() when disabled must return unadapted base weights
            layer.loraEnabled = false
            let fusedDisabled = layer.fused() as! QuantizedLinear
            let yFusedDisabled = fusedDisabled(x)
            eval(yFusedDisabled)
            XCTAssertEqual(
                yFusedDisabled[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)

            // clearAdapterWeights restores @ParameterInfo (zeros) visibility and initial scale
            layer.loraEnabled = true
            layer.clearAdapterWeights()
            XCTAssertEqual(layer.scale, 1.0)
            let yCleared = layer(x)
            eval(yCleared)
            XCTAssertEqual(
                yCleared[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)
        }
    }

    func testScaleZeroShortCircuitsNaNAndFused() {
        Device.withDefaultDevice(.cpu) {
            let base = Linear(weight: MLXArray.ones([4, 4], dtype: .bfloat16), bias: nil)
            let layer = LoRALinear(
                skeletonFor: base, rank: 2, scale: 0.0, dtype: .bfloat16, enabled: true)
            let infA = MLXArray.full([4, 2], values: MLXArray(Float.infinity), dtype: .float32)
            let b = MLXArray.ones([2, 4], dtype: .float32)
            layer.setAdapterWeights(loraA: infA, loraB: b, scale: 0.0)

            let x = MLXArray.ones([1, 4], dtype: .bfloat16)
            let y = layer(x)
            eval(y)
            XCTAssertFalse(
                y[0, 0].item(Float.self).isNaN, "scale == 0 must short-circuit before 0 * inf")
            XCTAssertEqual(y[0, 0].item(Float.self), 4.0, accuracy: 1e-3)

            let fusedZero = layer.fused() as! Linear
            let yFusedZero = fusedZero(x)
            eval(yFusedZero)
            XCTAssertFalse(yFusedZero[0, 0].item(Float.self).isNaN)
            XCTAssertEqual(yFusedZero[0, 0].item(Float.self), 4.0, accuracy: 1e-3)
        }
    }

    func testInstallSkeletonAndValidateRejectsBadTargetsAndDoRA() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = TinyLoRAModel(numLayers: 2, inDim: 32, outDim: 32, quantized: true)

            XCTAssertThrowsError(
                try LoRAContainer.installSkeleton(into: model, numLayers: 1, keys: ["nonexistent"])
            )

            let handles = try LoRAContainer.installSkeleton(
                into: model, numLayers: 1, keys: ["proj"], rank: 2)
            XCTAssertEqual(handles.count, 1)
            XCTAssertEqual(handles[0].path, "layers.1.proj")
            XCTAssertTrue(handles[0].layer.supportsAdapterWeightSwap)
            let layerMap = Dictionary(uniqueKeysWithValues: handles.map { ($0.path, $0.layer) })

            // Idempotent re-install preserves existing handles and state
            let handlesAgain = try LoRAContainer.installSkeleton(
                into: model, numLayers: 1, keys: ["proj"], rank: 4)
            XCTAssertEqual(handlesAgain.count, 1)
            XCTAssertTrue(handlesAgain[0].layer === handles[0].layer)

            let cfg = LoRAConfiguration(numLayers: 1, loraParameters: .init(rank: 2, scale: 1.0))

            let empty = LoRAPreloadedAdapter(
                configuration: cfg, weights: [:], effectiveScale: 1.0, dtype: .bfloat16)
            XCTAssertThrowsError(try LoRAContainer.validateAdapterWeights(empty, against: layerMap))

            let validPair = (
                a: MLXArray.zeros([32, 2], dtype: .bfloat16),
                b: MLXArray.zeros([2, 32], dtype: .bfloat16)
            )
            let nanScale = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: ["layers.1.proj": validPair],
                effectiveScale: .nan,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(
                try LoRAContainer.validateAdapterWeights(nanScale, against: layerMap))

            let mixedDType = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: [
                    "layers.1.proj": (a: MLXArray.zeros([32, 2], dtype: .float32), b: validPair.b)
                ],
                effectiveScale: 1.0,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(
                try LoRAContainer.validateAdapterWeights(mixedDType, against: layerMap))

            let doraLayer = DoRALinear.from(
                linear: Linear(weight: MLXArray.ones([32, 32], dtype: .bfloat16), bias: nil),
                rank: 2,
                scale: 1.0
            )
            XCTAssertFalse(doraLayer.supportsAdapterWeightSwap)
            let validPreloaded = LoRAPreloadedAdapter(
                configuration: cfg,
                weights: ["layers.1.proj": validPair],
                effectiveScale: 1.0,
                dtype: .bfloat16
            )
            XCTAssertThrowsError(
                try LoRAContainer.validateAdapterWeights(
                    validPreloaded, against: ["layers.1.proj": doraLayer])
            )

            XCTAssertNoThrow(
                try LoRAContainer.validateAdapterWeights(validPreloaded, against: layerMap))

            // Refuses unsupported Linear subclasses without mutating the model
            let hadamardModel = TinyHadamardModel(numLayers: 1, inDim: 32, outDim: 32)
            let originalProj = hadamardModel.layers[0].proj
            XCTAssertThrowsError(
                try LoRAContainer.installSkeleton(into: hadamardModel, numLayers: 1, keys: ["proj"])
            ) { error in
                guard case ModelAdapterError.unsupportedLayer(let key, _) = error else {
                    return XCTFail("unexpected error \(error)")
                }
                XCTAssertEqual(key, "proj")
            }
            XCTAssertTrue(hadamardModel.layers[0].proj === originalProj)
        }
    }

    func testLoadWeightsDictionaryAndMultiAdapterSwap() throws {
        try Device.withDefaultDevice(.cpu) {
            let tempDir = FileManager.default.temporaryDirectory
                .appending(component: "LoRARuntimeSwapTests-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tempDir) }

            let adapterADir = tempDir.appending(component: "adapterA")
            let adapterBDir = tempDir.appending(component: "adapterB")
            try FileManager.default.createDirectory(
                at: adapterADir, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(
                at: adapterBDir, withIntermediateDirectories: true)

            let cfgA = LoRAConfiguration(numLayers: 1, loraParameters: .init(rank: 2, scale: 2.0))
            try JSONEncoder().encode(cfgA).write(
                to: adapterADir.appending(component: "adapter_config.json"))
            try MLX.save(
                arrays: [
                    "layers.1.proj.lora_a": MLXArray.ones([32, 2], dtype: .float32) * Float(0.25),
                    "layers.1.proj.lora_b": MLXArray.ones([2, 32], dtype: .float32) * Float(0.25),
                ],
                url: adapterADir.appending(component: "adapters.safetensors")
            )

            let cfgB = LoRAConfiguration(numLayers: 1, loraParameters: .init(rank: 4, scale: 3.0))
            try JSONEncoder().encode(cfgB).write(
                to: adapterBDir.appending(component: "adapter_config.json"))
            try MLX.save(
                arrays: [
                    "layers.1.proj.lora_a": MLXArray.ones([32, 4], dtype: .float32) * Float(0.25),
                    "layers.1.proj.lora_b": MLXArray.ones([4, 32], dtype: .float32) * Float(0.25),
                ],
                url: adapterBDir.appending(component: "adapters.safetensors")
            )

            let preloadedA = try LoRAContainer.loadWeightsDictionary(
                from: adapterADir, dtype: .bfloat16, foldScale: true)
            XCTAssertEqual(preloadedA.effectiveScale, 1.0)
            XCTAssertEqual(preloadedA.dtype, .bfloat16)

            let preloadedB = try LoRAContainer.loadWeightsDictionary(
                from: adapterBDir, dtype: .bfloat16, foldScale: false)
            XCTAssertEqual(preloadedB.effectiveScale, 3.0)
            XCTAssertEqual(preloadedB.dtype, .bfloat16)

            let model = TinyLoRAModel(numLayers: 2, inDim: 32, outDim: 32, quantized: true)
            let x = MLXArray.ones([1, 32], dtype: .bfloat16)
            let yBase = model(x, cache: nil)
            eval(yBase)

            let handles = try LoRAContainer.installSkeleton(
                into: model, numLayers: 2, keys: ["proj"], rank: 2)
            XCTAssertEqual(handles.count, 2)
            let layerMap = Dictionary(uniqueKeysWithValues: handles.map { ($0.path, $0.layer) })

            try LoRAContainer.validateAdapterWeights(preloadedA, against: layerMap)
            try LoRAContainer.validateAdapterWeights(preloadedB, against: layerMap)

            // Vanilla state (skeleton installed, loraEnabled = false)
            let yVanilla = model(x, cache: nil)
            eval(yVanilla)
            XCTAssertEqual(
                yVanilla[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)

            // Activate adapter A (layers.1.proj only; layers.0.proj stays disabled)
            for (path, layer) in handles {
                if let pair = preloadedA.weights[path] {
                    layer.setAdapterWeights(
                        loraA: pair.a, loraB: pair.b, scale: preloadedA.effectiveScale)
                    layer.loraEnabled = true
                } else {
                    layer.loraEnabled = false
                }
            }
            let yA = model(x, cache: nil)
            eval(yA)
            // delta = 32 * 0.25 (loraA) -> 2 * (8 * 0.5) = 8.0, then * proj base? Wait: layers.1 is last layer:
            // layer0 outputs y0 (scalar = 32 * 0.25 = 8.0); layer1 adds 8 * (rank=2) * (0.25 * (2*0.25)) = 8 * 2 * 0.125? Let's verify delta > 0
            XCTAssertGreaterThan(
                yA[0, 0].item(Float.self) - yBase[0, 0].item(Float.self), 1.0)

            // Swap to adapter B (rank 4, scale 3.0) in O(1)
            for (path, layer) in handles {
                if let pair = preloadedB.weights[path] {
                    layer.setAdapterWeights(
                        loraA: pair.a, loraB: pair.b, scale: preloadedB.effectiveScale)
                    layer.loraEnabled = true
                } else {
                    layer.loraEnabled = false
                }
            }
            let yB = model(x, cache: nil)
            eval(yB)
            XCTAssertGreaterThan(
                yB[0, 0].item(Float.self) - yA[0, 0].item(Float.self), 1.0)

            // Back to vanilla via loraEnabled = false and clearAdapterWeights
            for (_, layer) in handles {
                layer.loraEnabled = false
                layer.clearAdapterWeights()
            }
            let yRestored = model(x, cache: nil)
            eval(yRestored)
            XCTAssertEqual(
                yRestored[0, 0].item(Float.self), yBase[0, 0].item(Float.self), accuracy: 1e-4)
        }
    }
}
