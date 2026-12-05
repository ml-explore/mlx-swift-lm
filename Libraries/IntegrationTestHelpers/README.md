# Integration Test Helpers

`IntegrationTestHelpers` and `BenchmarkHelpers` provide shared test logic for verifying end-to-end model loading, inference, tokenizer performance, and download performance. They are designed to be used by integration packages that supply their own `Downloader` and `TokenizerLoader` implementations.

## Running integration tests locally

The `IntegrationTesting/IntegrationTesting.xcodeproj` Xcode project in this repo uses [Swift Hugging Face](https://github.com/huggingface/swift-huggingface) and [Swift Transformers](https://github.com/huggingface/swift-transformers) via the `MLXHuggingFace` macros to provide `Downloader` and `TokenizerLoader` implementations. Models are downloaded from Hugging Face Hub on first run and cached in `~/.cache/huggingface/`.

To run integration tests, open `IntegrationTesting/IntegrationTesting.xcodeproj` in Xcode and run the test target (`Cmd+U` or via the Test Navigator), or use `xcodebuild`:

```bash
# Run all integration tests (requires macOS with Metal)
xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting \
  -destination 'platform=macOS'

# Run a single test
xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting \
  -destination 'platform=macOS' \
  -only-testing:IntegrationTestingTests/ModelLoadingSuite/ToolCallIntegrationTests/qwen35FormatAutoDetection\(\)

# DeepSeek-OCR (deepseekocr) — cache-gated, or force Hub download
TEST_RUNNER_MLX_RUN_DEEPSEEK_OCR_INTEGRATION=1 xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting \
  -destination 'platform=macOS' \
  -only-testing:IntegrationTestingTests/ModelLoadingSuite/DeepseekOCRIntegrationTests
```

These tests do not run in CI.

The reranker integration tests download BGE v2 M3, Qwen3 Reranker 0.6B, and Jina
Reranker v3 checkpoints. To run only those reference checks:

```bash
xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting \
  -destination 'platform=macOS' \
  -only-testing:IntegrationTestingTests/ModelLoadingSuite/RerankerModelIntegrationTests
```

The decision model tests download LiquidAI d1-3B (6.2 GB), so they are skipped unless
`MLX_RUN_DECISION_INTEGRATION=1`. With `xcodebuild`, prefix the variable with `TEST_RUNNER_`:

```bash
TEST_RUNNER_MLX_RUN_DECISION_INTEGRATION=1 xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting \
  -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  -only-testing:IntegrationTestingTests/DecisionModelIntegrationTests
```

They load d1-3B through `DecisionModelFactory` and check the README examples (a support
ticket and the two cats photo) against its PyTorch reference's probabilities on the same
pinned checkpoint. The photo comes from a pinned Hugging Face dataset. d1-3B runs in
bfloat16, the precision it ships in, and must match to 0.05. swift-transformers before 1.4.0,
which the test project still allows, encodes some d1-3B text differently from Hugging Face
tokenizers, for example a word followed by `"\n\n"`, so the token counts are not compared.

A further test checks that the generic `loadModelContainer` still loads d1-3B as a chat
model.

`Tests/MLXLMTests` also has a gated suite that compares d1-3B with its reference more
tightly, from a local checkpoint and fixture files; see
[Tests/MLXLMTests/README.md](../../Tests/MLXLMTests/README.md).
