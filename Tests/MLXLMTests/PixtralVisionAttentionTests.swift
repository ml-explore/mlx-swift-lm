import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXVLM

/// The vision tower Pixtral and Mistral 3 share.
///
/// Both processors accept one image, so the block mask is a single block of zeros. The tower
/// leaves it out and attends through the fused kernel instead of materializing the scores.
@Suite(.serialized)
struct PixtralVisionAttentionTests {

    /// A tower small enough to run quickly: two heads of 64, the head dimension of the real
    /// towers and one the fused kernel covers, patches of 4 pixels, and a position table that
    /// covers 128 patches per side.
    private static func makeConfiguration() throws -> PixtralVisionConfiguration {
        try JSONDecoder().decode(
            PixtralVisionConfiguration.self,
            from: Data(
                """
                {
                  "model_type": "pixtral", "hidden_size": 128, "num_hidden_layers": 2,
                  "num_attention_heads": 2, "intermediate_size": 256,
                  "patch_size": 4, "image_size": 512
                }
                """.utf8))
    }

    /// The GPU's float32 differs from the CPU's in the fourth digit whichever route attention
    /// takes, so compare against the size of the output rather than to a fixed digit.
    private static func expectClose(
        _ actual: MLXArray, _ expected: MLXArray, sourceLocation: SourceLocation = #_sourceLocation
    ) {
        let difference = MLX.abs(actual - expected).max().item(Float.self)
        let scale = MLX.abs(expected).max().item(Float.self)
        #expect(
            difference < 2e-3 * scale, "difference \(difference) of \(scale)",
            sourceLocation: sourceLocation)
    }

    @Test("Attention without a mask matches attention with a mask of zeros")
    func attentionWithoutAMask() throws {
        let config = try Self.makeConfiguration()
        MLXRandom.seed(11)
        let attention = PixtralVision.Attention(config)
        let (height, width) = (6, 9)
        let length = height * width
        let x = MLXRandom.normal([1, length, config.hiddenSize])
        let position = PixtralVision.RotaryEmbedding(config)(
            x,
            positionIds: PixtralVision.positionIdsInMeshgrid(
                patchHeight: height, patchWidth: width,
                maxWidth: config.imageSize / config.patchSize))

        let unmasked = attention(x, positionEmbeddings: position, mask: nil)
        let zeros = attention(
            x, positionEmbeddings: position, mask: MLXArray.zeros([1, 1, length, length]))
        eval(unmasked, zeros)

        #expect(unmasked.shape == [1, length, config.hiddenSize])
        Self.expectClose(unmasked, zeros)
    }

    /// The tower as it ran before: every layer attends through the block mask.
    private static func towerWithBlockMask(
        _ model: PixtralVision.VisionModel, _ pixels: MLXArray
    ) -> MLXArray {
        let inner = model.visionModel
        var patchEmbeds = inner.patchConv(pixels)
        let (height, width) = (patchEmbeds.dim(1), patchEmbeds.dim(2))
        patchEmbeds = inner.lnPre(patchEmbeds.reshaped(1, -1, patchEmbeds.dim(-1)))
        let position = inner.patchPositionalEmbedding(
            patchEmbeds,
            positionIds: PixtralVision.positionIdsInMeshgrid(
                patchHeight: height, patchWidth: width,
                maxWidth: model.config.imageSize / model.config.patchSize))
        let mask = PixtralVision.generateBlockAttentionMask(
            patchCounts: [height * width], batchSize: 1, dtype: patchEmbeds.dtype)
        var hidden = patchEmbeds
        for layer in inner.transformer.layers {
            hidden = layer(hidden, positionEmbeddings: position, mask: mask)
        }
        return hidden
    }

    @Test("A single image gives the same hidden states as the block mask")
    func towerMatchesTheBlockMask() throws {
        let config = try Self.makeConfiguration()
        MLXRandom.seed(12)
        let model = PixtralVision.VisionModel(config)
        // 24 x 36 pixels: a grid of 6 x 9 patches, not square.
        let pixels = MLXRandom.normal([1, 24, 36, 3])

        let (encoded, embeddings, hiddenStates) = model(pixels, outputHiddenStates: true)
        let reference = Self.towerWithBlockMask(model, pixels)
        eval(encoded, reference)

        #expect(encoded.shape == [1, 54, config.hiddenSize])
        #expect(hiddenStates?.count == config.numHiddenLayers + 1)
        #expect(embeddings.shape == encoded.shape)
        Self.expectClose(encoded, reference)
    }

    @Test("A single image does not hold the score matrix")
    func towerDoesNotMaterializeTheScores() throws {
        let config = try Self.makeConfiguration()
        MLXRandom.seed(13)
        let model = PixtralVision.VisionModel(config)
        model.update(parameters: model.parameters().mapValues { $0.asType(.float16) })
        eval(model)

        // 96 x 96 patches: every head's scores are 9216 x 9216 half floats.
        let side = 96 * config.patchSize
        let pixels = MLXRandom.normal([1, side, side, 3]).asType(.float16)
        eval(pixels)
        let scoreBytes = config.numAttentionHeads * 9_216 * 9_216 * MemoryLayout<Float16>.size

        func peakGrowth() -> Int {
            Memory.clearCache()
            let baseline = Memory.activeMemory
            Memory.peakMemory = 0
            let (encoded, _, _) = model(pixels)
            eval(encoded)
            return Memory.peakMemory - baseline
        }
        // The peak is global to the process, and tests running in parallel can raise it, so
        // keep the lowest of a few runs.
        let growth = (0 ..< 3).map { _ in peakGrowth() }.min()!
        #expect(
            growth < scoreBytes / 2,
            "the peak grew by \(growth) bytes; one layer's scores are \(scoreBytes) bytes")
    }
}
