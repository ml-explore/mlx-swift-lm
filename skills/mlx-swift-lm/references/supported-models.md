# Supported Models

## Overview

mlx-swift-lm supports a wide range of LLM and VLM architectures through type registries that map `model_type` values from config.json to Swift implementations.

**Note:** Model support changes frequently. Check `LLMTypeRegistry` and `VLMTypeRegistry` in source for the latest list.

## Quick Reference

| Registry | Purpose | File |
|----------|---------|------|
| `LLMTypeRegistry` | LLM model type -> initializer | `MLXLLM/LLMModelFactory.swift` |
| `VLMTypeRegistry` | VLM model type -> initializer | `MLXVLM/VLMModelFactory.swift` |
| `LLMRegistry` | Pre-configured LLM models | `MLXLLM/LLMModelFactory.swift` |
| `VLMRegistry` | Pre-configured VLM models | `MLXVLM/VLMModelFactory.swift` |

## LLM Families

### Llama / Mistral

```swift
// model_type: "llama", "mistral"
LLMRegistry.llama3_2_3B_4bit      // mlx-community/Llama-3.2-3B-Instruct-4bit
LLMRegistry.llama3_2_1B_4bit      // mlx-community/Llama-3.2-1B-Instruct-4bit
LLMRegistry.llama3_8B_4bit        // mlx-community/Meta-Llama-3-8B-Instruct-4bit
LLMRegistry.llama3_1_8B_4bit      // mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
LLMRegistry.mistral7B4bit         // mlx-community/Mistral-7B-Instruct-v0.3-4bit
LLMRegistry.mistralNeMo4bit       // mlx-community/Mistral-Nemo-Instruct-2407-4bit
```

### Qwen

```swift
// model_type: "qwen2", "qwen3", "qwen3_moe"
LLMRegistry.qwen2_5_7b            // mlx-community/Qwen2.5-7B-Instruct-4bit
LLMRegistry.qwen2_5_1_5b          // mlx-community/Qwen2.5-1.5B-Instruct-4bit
LLMRegistry.qwen3_4b_4bit         // mlx-community/Qwen3-4B-4bit
LLMRegistry.qwen3_8b_4bit         // mlx-community/Qwen3-8B-4bit
LLMRegistry.qwen3MoE_30b_a3b_4bit // mlx-community/Qwen3-30B-A3B-4bit
```

### Gemma

```swift
// model_type: "gemma", "gemma2", "gemma3", "gemma3_text", "gemma3n"
LLMRegistry.gemma2bQuantized      // mlx-community/quantized-gemma-2b-it
LLMRegistry.gemma_2_2b_it_4bit    // mlx-community/gemma-2-2b-it-4bit
LLMRegistry.gemma_2_9b_it_4bit    // mlx-community/gemma-2-9b-it-4bit
LLMRegistry.gemma3_1B_qat_4bit    // mlx-community/gemma-3-1b-it-qat-4bit
LLMRegistry.gemma3n_E4B_it_lm_4bit // mlx-community/gemma-3n-E4B-it-lm-4bit
```

### Phi

```swift
// model_type: "phi", "phi3", "phimoe"
LLMRegistry.phi4bit               // mlx-community/phi-2-hf-4bit-mlx
LLMRegistry.phi3_5_4bit           // mlx-community/Phi-3.5-mini-instruct-4bit
LLMRegistry.phi3_5MoE             // mlx-community/Phi-3.5-MoE-instruct-4bit
```

### DeepSeek

```swift
// model_type: "deepseek_v3"
LLMRegistry.deepSeekR1_7B_4bit    // mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit
LLMRegistry.deepseek_r1_4bit      // mlx-community/DeepSeek-R1-4bit
```

### GLM

```swift
// model_type: "glm4", "glm4_moe", "glm4_moe_lite"
LLMRegistry.glm4_9b_4bit          // mlx-community/GLM-4-9B-0414-4bit
// Note: GLM4 uses special tool call format
```

### Raon

```swift
// model_type: "raon1_mini"
// KRAFTON/Raon-1-mini-mlx: 28.8B MoE, 4.3B active, NVFP4 experts
// Note: Raon uses Qwen-style <think> reasoning and .xmlFunction tool calls
```

Set `GenerateParameters.reasoningEffort` to use a native steering level reported by
`ModelContainer.supportedReasoningEfforts`. Leave it unset to use the checkpoint default.
To turn thinking off, set `enable_thinking: false` in the template context and use `.off`
for native steering. Changing the effort does not recompute the cached prefix.

The optional `dflash2/` checkpoint supports greedy speculative decoding. Load it through
`MTPDrafterModelFactory`.
Measure against plain decoding: the speed gain depends on draft acceptance.

Generation uses the full output head by default. Set
`GenerateParameters.logitsAccuracy = .allowApproximate` to use the 2-bit shortlist
when the checkpoint ships `head_stage1_a2g64gm.safetensors`. It rescores 256 candidates
with the full head. Other scores remain approximate, and the shortlist can miss
tokens that the full head would rank higher.

### Mellum

```swift
// model_type: "mellum"
LLMRegistry.mellum2_1_12b_a2_5b_thinking_6bit  // mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit
// Note: Mellum uses Qwen-style <think> reasoning and JSON tool calls
```

### Other Supported LLM Types

| model_type | Description |
|------------|-------------|
| `starcoder2` | StarCoder 2 |
| `cohere` | Cohere models |
| `openelm` | OpenELM |
| `internlm2` | InternLM 2 |
| `granite` | IBM Granite |
| `granitemoehybrid` | Granite MoE |
| `mimo`, `mimo_v2_flash` | MiMo |
| `minimax` | MiniMax |
| `bitnet` | BitNet |
| `smollm3` | SmolLM 3 |
| `ernie4_5` | ERNIE 4.5 |
| `lfm2`, `lfm2_moe` | LFM 2 |
| `lfm3` | LFM 3 |
| `exaone4` | EXAONE 4 |
| `olmo2`, `olmo3`, `olmoe` | OLMo |
| `falcon_h1` | Falcon H1 |
| `jamba` | Jamba |
| `apertus` | Apertus |
| `nanochat` | NanoChat |
| `nemotron_h` | Nemotron H |
| `afmoe` | AfMoE |
| `bailing_moe` | Bailing MoE |
| `gpt_oss` | GPT OSS |
| `minicpm` | MiniCPM |
| `qwen4_exp` | Qwen3.8-Flash-Next text; images through `VLMModelFactory` |
| `qwen4_moe`, `qwen4_moe_text` | Qwen4 MoE (Qwen4-35B-A3B) text; images through `VLMModelFactory` |
| `ricursive` | Ricursive (Ripple-65B Preview) |

### LFM3 tokenizer requirements

LFM3 needs BPE `ignore_merges: true` and regex splitting by Unicode code point.
Swift Transformers 1.3.5 is incompatible. Stable
[1.4.0](https://github.com/huggingface/swift-transformers/releases/tag/1.4.0)
includes both required fixes:
[#397](https://github.com/huggingface/swift-transformers/pull/397) and
[#398](https://github.com/huggingface/swift-transformers/pull/398). The token-ID and
chat/tool-template integration tests pass with 1.4.0. Supply a `TokenizerLoader`
using that release or another compatible implementation. The model rejects known
incompatible tokenization through the generic `BaseLanguageModel.validate(tokenizer:)` hook
at load time. The core package does not depend on Swift Transformers.

Unit tests generate deterministic weights in memory and compare every operator,
layer, and logit against FP32 reference values embedded in Swift. Regenerate those
values with `python tools/lfm3-reference.py`, which pins LiquidAI's source revision.
No model files or downloads are needed to run the unit tests.
For a downloaded official 4-bit checkpoint, `tools/lfm3-checkpoint-reference.py`
exports matching FP32 logits from the original Hugging Face implementation.
`IntegrationTesting/IntegrationTestingTests/LFM3CheckpointTests.swift` reads
`MLX_LFM3_CHECKPOINT` and `MLX_LFM3_REFERENCE_FILE`; set `MLX_ENABLE_TF32=0` in the
test process for that parity check. The same integration class checks
factory rejection of incompatible tokenizers.
`MLX_LFM3_LONG_CONTEXT=1` enables the synthetic 4K/16K/32K cache tests.
The integration project's tokenizer goldens are opt-in with
`MLX_RUN_LFM3_TOKENIZER=1`; `MLX_LFM3_TOKENIZER_DIRECTORY` selects local tokenizer
files instead of downloading them. Set these variables in the test process
(for example, when invoking `xcrun xctest` directly or in Xcode's test scheme).

## VLM Families

### Qwen VL

```swift
// model_type: "qwen2_vl", "qwen2_5_vl", "qwen3_vl"
VLMRegistry.qwen2VL2BInstruct4Bit   // mlx-community/Qwen2-VL-2B-Instruct-4bit
VLMRegistry.qwen2_5VL3BInstruct4Bit // mlx-community/Qwen2.5-VL-3B-Instruct-4bit
VLMRegistry.qwen3VL4BInstruct4Bit   // lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit
```

### Gemma Vision

```swift
// model_type: "gemma3" (VLM context)
VLMRegistry.gemma3_4B_qat_4bit    // mlx-community/gemma-3-4b-it-qat-4bit
VLMRegistry.gemma3_12B_qat_4bit   // mlx-community/gemma-3-12b-it-qat-4bit
VLMRegistry.gemma3_27B_qat_4bit   // mlx-community/gemma-3-27b-it-qat-4bit
```

### PaliGemma

```swift
// model_type: "paligemma"
VLMRegistry.paligemma3bMix448_8bit // mlx-community/paligemma-3b-mix-448-8bit
```

### Other VLM Types

| model_type | Description |
|------------|-------------|
| `idefics3` | IDEFICS 3 |
| `smolvlm` | SmolVLM |
| `fastvlm`, `llava_qwen2` | FastVLM |
| `pixtral` | Pixtral |
| `mistral3` | Mistral 3 VLM |
| `lfm2_vl`, `lfm2-vl` | LFM2 VL |
| `muse_glimmer` | Meta Muse Glimmer (text, image, reasoning, and ATEM tool calls) |
| `qwen4_exp`, `qwen4_moe` | Qwen3.8-Flash-Next and Qwen4 MoE (Qwen4-35B-A3B): text, images, and video with the Qwen3.5 vision tower, which loads on the first image; reasoning and XML tool calls; MTP drafting with `Qwen4MoEMTPDraftModel` (`Qwen4ExpMTPDraftModel` for text targets) |
| `inkling2`, `inkling2_loop` | Thinking Machines Inkling 2 Small and Inkling 2 Mini (text, image, reasoning, and Inkling tool calls; the vision tower loads on the first image; greedy or sampled speculative decoding with the DSpark draft in `mtp.safetensors`) |
| `granite_docling` | IBM Granite Docling V2 (page images to DocLang) |

## Decision Models

Load these with `DecisionModelFactory` from `MLXDecisions`. See [decisions.md](decisions.md).

| model_type | Description |
|------------|-------------|
| `lfm2_vl`, `lfm2-vl` with `auto_map.AutoModel` ending in `D1Model` | LiquidAI d1-3B: decisions about text, JSON, and images. `VLMModelFactory` loads it as a plain LFM2-VL chat model. |
| `modernbert` with GLiDE encoder metadata in `decision_config.json` | `fastino/GLiDE-0.4B` answers questions about text and JSON. Requires `readout.safetensors`. |
| `qwen3_5` with `onejev-slot-v2` in `decision_config.json` | OmniJev OneJev1.6-0.8B for text, JSON and images. |
| `gliner2` with the mDeBERTa-v3-base boundary classifier | fastino/GLiNER2.5-multi-Decide, text and JSON classification. |
| `d1_omni` | LiquidAI d1-omni-600M: decisions about text, JSON, and images or audio. Decisions only. |

LiquidAI's MLX conversions load the same way, for example `LiquidAI/d1-3B-MLX-4bit`, the
d1-3B to use on an iPhone, and `LiquidAI/d1-omni-600M-MLX-8bit`.

## Loading Any Model

Models not in registries can be loaded by ID:

```swift
// Any mlx-community model
let config = ModelConfiguration(id: "mlx-community/SomeModel-4bit")
let container = try await LLMModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    configuration: config
)

// Specific revision
let revisionConfig = ModelConfiguration(
    id: "mlx-community/Model",
    revision: "v1.0"
)

// Local model
let localConfig = ModelConfiguration(
    directory: URL(filePath: "/path/to/model")
)
```

## Model-Specific Configurations

### Extra EOS Tokens

Some models need additional stop tokens:

```swift
// Gemma 3
let config = ModelConfiguration(
    id: "...",
    extraEOSTokens: ["<end_of_turn>"]
)

// Phi 3.5
let config = ModelConfiguration(
    id: "...",
    extraEOSTokens: ["<|end|>"]
)

// Llama 3 (handled automatically via generation_config.json)
```

### Tool Call Formats

```swift
// GLM4 requires special format
let config = ModelConfiguration(
    id: "mlx-community/GLM-4-9B-0414-4bit",
    toolCallFormat: .glm4
)

// LFM2
let config = ModelConfiguration(
    id: "mlx-community/LFM2-1.2B-4bit",
    toolCallFormat: .lfm2
)

// Most models use default .json format (auto-detected)
```

### Tokenizer Overrides

```swift
// Use the tokenizer from a different model (remote id or local directory)
let config = ModelConfiguration(
    id: "model-without-tokenizer",
    tokenizerSource: .id("different-model-with-tokenizer")
)

// From a local tokenizer directory
let localTokenizerConfig = ModelConfiguration(
    id: "model-without-tokenizer",
    tokenizerSource: .directory(URL(filePath: "/path/to/tokenizer"))
)
```

`overrideTokenizer` is gone: the tokenizer *class* is no longer selected by
`ModelConfiguration`. Tokenizer construction is owned by the `TokenizerLoader` passed to
the factory, so supply a custom `TokenizerLoader` instead — see
[tokenizer-chat.md](tokenizer-chat.md#unrecognized-tokenizer-classes).

## Adding New Model Types

Extend the type registry for new architectures:

```swift
// Custom model type — ModelTypeRegistry is an actor, so the call is `await`ed.
// The first parameter is unlabeled and the method is `registerModelType(_:creator:)`.
await LLMTypeRegistry.shared.registerModelType("custom_model") { configData in
    let config = try JSONDecoder().decode(CustomConfig.self, from: configData)
    return CustomModel(config)
}
```

## Checking Supported Types

```swift
// List registered types (via source inspection)
// LLMTypeRegistry.shared supports:
// "llama", "mistral", "qwen2", "qwen3", "gemma", "phi", ...

// VLMTypeRegistry.shared supports:
// "qwen2_vl", "paligemma", "gemma3", "smolvlm", ...
```

## Memory Requirements

Approximate VRAM/RAM usage for quantized models:

| Model Size | 4-bit | 8-bit |
|------------|-------|-------|
| 1B params | ~0.5GB | ~1GB |
| 3B params | ~1.5GB | ~3GB |
| 7B params | ~3.5GB | ~7GB |
| 13B params | ~6.5GB | ~13GB |
| 70B params | ~35GB | ~70GB |

## Notes

- Model support depends on config.json `model_type` matching a registry entry
- Check source files for latest supported types
- MLX community models are pre-quantized and optimized
- Local models must have proper config.json and weights
