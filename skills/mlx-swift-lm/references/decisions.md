# Decision Models

## Overview

A decision model answers typed questions about a state. It returns the
probability of each answer option and generates no tokens. The state can be text, JSON,
images, or audio, depending on the model. Everything is in the `MLXDecisions` library
product. The DocC page `Libraries/MLXDecisions/Documentation.docc/Documentation.md` is the
full reference, with the precision notes.

## Quick Reference

| Type | Purpose |
|------|---------|
| `DecisionModelFactory` | Loads a decision checkpoint (use `.shared`) |
| `DecisionContainer` | Thread-safe model wrapper; validates and runs requests with `predict`; `memory()`, `evict(_:)` |
| `DecisionQuestion` | `.choice`, `.score`, or `.bool` question |
| `DecisionOption` | Choice option: label plus optional description |
| `DecisionState` | `.text(String)` or `.json(DecisionJSON)`; a string literal is text |
| `DecisionJSON` | JSON whose objects keep member order |
| `DecisionRequest` | State, named questions, images, audio |
| `DecisionExecutionOptions` | `tokenBudget` (default 16,384), `mode`, `parameters` |
| `DecisionMode` | A mode name the model defines (string literal); see `capabilities.modes` |
| `DecisionResponse` | `answers` in request order, `inputTokens`, `modelID`, `response["name"]` |
| `DecisionAnswer` | `value`, `probabilities` in option order, `confidence` |
| `DecisionCapabilities` | Question kinds, media, and score level limit of a loaded model |
| `DecisionError` | Validation and model errors |

## Models

| Checkpoint | Inputs | Size |
|------------|--------|------|
| `OmniJev/OneJev1.6-0.8B` (bfloat16) | text, JSON, images | 1.7 GB |
| `LiquidAI/d1-3B` (bfloat16) | text, JSON, images | 6.2 GB |
| `LiquidAI/d1-3B-MLX-4bit` | text, JSON, images | 2.4 GB |
| `LiquidAI/d1-omni-600M` (float32) | text, JSON, images or audio | 2.3 GB |
| `LiquidAI/d1-omni-600M-MLX-8bit` | text, JSON, images or audio | 0.7 GB |
| `fastino/GLiDE-0.4B` (bfloat16) | text, JSON | 0.79 GB |
| `h2oai/h2o-lightning-4b` (bfloat16) | text, JSON, images | 9.3 GB |

- On an iPhone, use `LiquidAI/d1-3B-MLX-4bit`: the bfloat16 d1-3B does not fit in an app's
  memory. d1-omni-600M runs in float32 or 8-bit.
- LiquidAI also publishes `d1-3B-MLX-8bit`, `d1-3B-MLX-fp16` and `d1-omni-600M-MLX-fp16`.
  Avoid 4-bit d1-omni conversions: they change many answers.
- For d1 the factory routes by `config.json`, so any `mlx_vlm.convert` conversion loads.
  `VLMModelFactory` loads d1-3B as a plain LFM2-VL chat model.
- Keep OneJev’s `decision_config.json` beside `config.json` so the factory recognizes it.

## Loading

Add the `MLXDecisions` library product to your target, next to `MLXLMCommon`.

```swift
import HuggingFace
import MLXDecisions
import MLXHuggingFace  // macros: #hubDownloader / #huggingFaceTokenizerLoader
import MLXLMCommon
import Tokenizers

let decider = try await DecisionModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    id: "LiquidAI/d1-3B"
)
let readsAudio = decider.capabilities.media.contains(.audio)  // false for d1-3B
```

`loadContainer(from: directoryURL, using:)` loads a model directory that is already on disk.
`try DecisionModelFactory.shared.supports(directoryURL)` checks `config.json` and the
decision metadata in `decision_config.json` for ModernBERT and Qwen3.5. For Qwen3.5 without
the OneJev marker it checks `serve_config.json` for H2O's contract. Missing decision metadata
returns `false`. A decoding error names the file.

## Asking Questions

```swift
let response = try await decider.predict(
    state: "I was charged twice, please refund one.",
    questions: [
        "refund": .bool("Is the customer asking for a refund?"),
        "team": .choice(
            "Which team should handle this?",
            options: [
                DecisionOption("billing", description: "Charges, refunds"),
                DecisionOption("technical", description: "App faults"),
            ]),
        "urgency": .score(
            "How urgent is this?",
            levels: ["Can wait", "Today", "Blocking the customer now"]),
    ]
)

if case .choice(let team) = response["team"]?.value {
    print(team)  // "billing"
}
```

- Answers keep the order of the `questions:` literal. Names must be unique.
- Choice needs at least 2 options with unique, non-empty labels. Score takes 2 to 10 levels
  for d1, 2 to 255 for GLiDE and H2O-Lightning, or up to 256 on OneJev, lowest first.
- To build questions at run time, pass `DecisionRequest(state:questions:images:audio:)` with an
  array of `DecisionRequest.NamedQuestion` to `predict(_:options:)`.

| Kind | `value` | `probabilities` |
|------|---------|-----------------|
| Choice | Most probable label | One per option, option order |
| Score | Expected level `Σ i × p(i)`, levels from 0 | One per level, lowest first |
| Bool | `p(true) >= 0.5` | `[p(false), p(true)]` |

`confidence` is the largest probability. `inputTokens` counts input positions as the model's
reference counts them.

## States, Images and Audio

- JSON states keep member order, which changes answers:
  `.json(["order": 1042, "message": "The mug arrived broken."])`. A request needs a state,
  images, or audio.
- Images: file or `data:` URLs, `CIImage`, or `MLXArray`. Files are turned upright by their
  EXIF orientation.
- Audio (d1-omni only): a file URL or an `MLXArray` of 16 kHz mono samples. One clip, and not
  together with images. Only the first 30 seconds are used.
- The library does not download media. Download remote files first: other URLs throw
  `invalidImage` or `invalidAudio`.

## Modes and Parameters

Check `decider.capabilities.modes`, `.defaultMode` and `.parameters` for the settings a
model accepts. d1, GLiDE and OneJev define none. H2O-Lightning uses the names from
H2O's serving code.

```swift
let response = try await decider.predict(
    state: ticket, questions: questions,
    options: .mode("decision_index", parameters: ["attention_mode": "causal"]))
```

- Modes: `aa` (default, also `auto`), `decision_index` (no yes/no commit floor or "I don't
  know" rule), `jevbench` (16,000 state tokens, no text re-reads).
- Parameters: `attention_mode` (`"bidirectional"` default, or `"causal"`), `max_state_tokens`
  (positive Int), `calhead` (Bool).
- Two-way reads share the first three layers of the state. Causal reads share all layers.
  A 32K-token two-way read used about 1 GiB above the weights on an M5 Max.

## Memory and Token Budget

- `predict(..., options: DecisionExecutionOptions(tokenBudget: 8_192))` bounds the padded token
  positions in one model batch. A lower budget lowers peak memory for requests with many
  questions, at the cost of more batches. Budgets under a few hundred tokens make long d1-3B
  states slow.
- Set `Memory.cacheLimit` (the example apps use 20 MB) in iOS apps and long-running macOS
  processes. Without a limit, MLX's buffer cache can hold gigabytes of freed memory.
- `try await decider.memory()` returns a `ModelMemory`: the model's tensor buffers, plus each
  on-demand component that has loaded. `DecisionContainer` is a `ModelMemoryReporting`.
- OneJev loads 1.5 GB for text. The first image adds 0.2 GB, released by `await decider.evict([.vision])`.
- H2O-Lightning has 8.41 GB of text weights, including a 1.27 GB embedding table that
  defaults to file-backed storage on Apple platforms. Check `memory.backed` and
  `memory.paged` when sharing memory with another model. Keep the checkpoint unchanged.
- The first image loads a vision tower (0.67 GB for H2O-Lightning, 0.85 GB for 8-bit
  d1-3B). `await decider.evict([.vision])` releases it. The next image loads it again.

## Errors and Concurrency

- `predict` throws `DecisionError`. The container checks the request before the model runs,
  for example `duplicateQuestionName`, `tooFewCriteria`, `missingState`, `unsupportedMedia`,
  or `invalidImage` for a remote URL. The models throw `imagesWithAudio`, `mediaTooLong`,
  `optionsDoNotFit`, and `invalidImage` or `invalidAudio` for media they cannot read.
- Loading a checkpoint that is not a decision model throws `DecisionError.unsupportedModel`.
- `DecisionContainer` is `Sendable`. Share one container across tasks; requests run one at a
  time. `DecisionRequest` is not `Sendable`, and `predict` consumes it.
- Cancelling the calling task stops the request between model batches and throws
  `CancellationError`.

## Precision

Answers can differ from the Python models. See the DocC page for details.

- The models run in the precision of their weights. Against float32, the bfloat16 d1-3B moves
  probabilities by a few hundredths and the 4-bit d1-3B by up to about 0.3.
- swift-transformers before 1.4.0 tokenizes some d1-3B text differently from Python, which
  changes a few answers. Use 1.4.0 or later.
- Images with a color profile other than sRGB are converted to sRGB; Python reads their stored
  values. JPEG decodes a few levels away from Python.
- Audio files at other rates or in stereo are converted by AVFoundation, not as mlx-vlm does.
  For exact parity, pass the 16 kHz mono samples as an `MLXArray`.
