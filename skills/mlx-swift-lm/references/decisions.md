# Decision Models

## Overview

A decision model answers typed questions about a state in one forward pass. It returns the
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
| `DecisionExecutionOptions` | `tokenBudget` (default 16,384) |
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
| `LiquidAI/d1-2B` (bfloat16) | text, JSON | 3.8 GB |
| `LiquidAI/d1-2B-MLX-8bit` | text, JSON | 2.2 GB |
| `LiquidAI/d1-omni-600M` (float32) | text, JSON, images or audio | 2.3 GB |
| `LiquidAI/d1-omni-600M-MLX-8bit` | text, JSON, images or audio | 0.7 GB |
| `fastino/GLiDE-0.4B` (bfloat16) | text, JSON | 0.79 GB |
| `fastino/GLiNER2.5-multi-Decide` (float32) | text, JSON | 1.1 GB |

GLiNER uses the question name as the task and appends the instructions and option
descriptions. It scores all questions together, so they can influence one another.
The batch budget cannot split this sequence. The tokenizer must support Unigram and
added tokens.

- On an iPhone, use `LiquidAI/d1-3B-MLX-4bit`: the bfloat16 d1-3B does not fit in an app's
  memory. d1-omni-600M runs in float32 or 8-bit.
- LiquidAI also publishes `d1-3B-MLX-8bit`, `d1-3B-MLX-fp16`, `d1-2B-MLX-fp16` (3.8 GB),
  `d1-2B-MLX-4bit` (1.4 GB) and `d1-omni-600M-MLX-fp16`. Avoid 4-bit d1-omni conversions:
  they change many answers.
- For d1 the factory routes by `config.json`, so any `mlx_vlm.convert` conversion loads.
  `VLMModelFactory` loads d1-3B as a plain LFM2-VL chat model and throws for d1-2B.
- d1-2B reads text and JSON only for now: images and video are not read yet. It reads up to
  16 questions together in one sequence, in request order, and an answer depends on the
  other questions in its sequence: one score probability was 0.25 with two other questions
  and 0.38 alone.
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
`try DecisionModelFactory.shared.supports(directoryURL)` checks `config.json`, and for
ModernBERT or Qwen3.5 also `decision_config.json`, to tell whether that directory holds a
decision checkpoint the factory loads.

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
  for d1, 2 to 255 for GLiDE, up to 256 for OneJev, or at least 2 for GLiNER, lowest first.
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
- Images (d1-3B and d1-omni only): file or `data:` URLs, `CIImage`, or `MLXArray`. Files are
  turned upright by their EXIF orientation.
- Audio (d1-omni only): a file URL or an `MLXArray` of 16 kHz mono samples. One clip, and not
  together with images. Only the first 30 seconds are used.
- The library does not download media. Download remote files first: other URLs throw
  `invalidImage` or `invalidAudio`.

## Memory and Token Budget

- `predict(..., options: DecisionExecutionOptions(tokenBudget: 8_192))` bounds the padded token
  positions in one model batch. A lower budget lowers peak memory for requests with many
  questions, at the cost of more batches. Budgets under a few hundred tokens make long d1-3B
  states slow. d1-2B does not use the budget.
- Set `Memory.cacheLimit` (the example apps use 20 MB) in iOS apps and long-running macOS
  processes. Without a limit, MLX's buffer cache can hold gigabytes of freed memory.
- `try await decider.memory()` returns a `ModelMemory`: the model's tensor buffers, plus each
  on-demand component that has loaded. `DecisionContainer` is a `ModelMemoryReporting`.
- OneJev loads 1.5 GB for text. The first image adds 0.2 GB, released by `await decider.evict([.vision])`.
- d1-3B reads its vision tower with the first request that has images (0.85 GB on the 8-bit
  checkpoint) and keeps it. `await decider.evict([.vision])` releases it; the next request
  with images reads it again, so keep the checkpoint files in place. d1-2B does not read its
  vision tower.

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
  probabilities by a few hundredths and the 4-bit d1-3B by up to about 0.3. The bfloat16,
  float16 and 8-bit d1-2B move them by up to about 0.01 and the 4-bit d1-2B by up to about
  0.1, so prefer float16 or 8-bit to 4-bit.
- swift-transformers before 1.4.0 tokenizes some d1-3B text differently from Python, which
  changes a few answers, and d1-2B does not load with it. Use 1.4.0 or later.
- Images with a color profile other than sRGB are converted to sRGB; Python reads their stored
  values. JPEG decodes a few levels away from Python.
- Audio files at other rates or in stereo are converted by AVFoundation, not as mlx-vlm does.
  For exact parity, pass the 16 kHz mono samples as an `MLXArray`.
