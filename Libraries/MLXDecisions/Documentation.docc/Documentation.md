# ``MLXDecisions``

Load decision models that answer typed questions without generating tokens.

## Overview

A decision model reads a state and a set of named questions. It returns the probability of
each answer option without generating tokens. The state can be text, JSON, images, or audio,
depending on the model.

``DecisionModelFactory`` reads the checkpoint's configuration and picks the matching
implementation, so the calling code is the same for every supported model. It returns a
``DecisionContainer``, which checks each request against the model's capabilities before the
model runs. Callers also import MLXLMCommon, for `UserInput` media and the downloader and
tokenizer loader protocols.

## Loading A Decision Model

Pass the same downloader and tokenizer loader the other mlx-swift-lm model factories take.
With the MLXHuggingFace macros, these are `#hubDownloader()` and
`#huggingFaceTokenizerLoader()`.

```swift
import Foundation
import MLXDecisions
import MLXLMCommon

let decider = try await DecisionModelFactory.shared.loadContainer(
    from: downloader,
    using: tokenizerLoader,
    id: "LiquidAI/d1-3B"
)
```

To load a model directory that is already on disk, pass its URL:

```swift
let decider = try await DecisionModelFactory.shared.loadContainer(
    from: URL(filePath: "/models/d1-omni-600M"),
    using: tokenizerLoader
)
```

`decider.capabilities` lists the question kinds and media the loaded model accepts.

d1-3B, OneJev and H2O-Lightning load their vision towers on the first request with images.
With `.vision` in `ModelConfiguration.excludedComponents`, the tower stays unloaded.
`capabilities` still lists images, and a request with images throws
`OnDemandComponentError.unavailable(.vision)`.

## Checking A Checkpoint

`supports(_:)` checks `config.json`. For ModernBERT and Qwen3.5 it also checks
`decision_config.json`. For Qwen3.5 without the OneJev marker, it looks for H2O's
contract in `serve_config.json`.

```swift
if try DecisionModelFactory.shared.supports(directory) {
    let decider = try await DecisionModelFactory.shared.loadContainer(
        from: directory, using: tokenizerLoader)
}
```

Plain ModernBERT and Qwen3.5 checkpoints without decision metadata return `false`.
A missing `config.json` or malformed configuration throws an error naming the file.
Loading checks the weights and tokenizer separately. Check the decision factory first
when sorting model folders because `VLMModelFactory` can also load d1-3B, OneJev and H2O-Lightning
as chat models.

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
    print(team)
}
```

Each question has a name, unique within the request. There are three kinds of question:

- **Choice** picks one of at least two options. The option label is the answer. Labels must
  be unique and not empty. An option can also have a description.
- **Score** rates on 2 to 10 levels for d1, 2 to 255 for GLiDE and H2O-Lightning, or 2 to
  256 for OneJev, lowest first. The model reads the level descriptions.
- **Bool** answers yes or no. `whenTrue` and `whenFalse` optionally say what each answer
  means.

d1-3B reads each option's description, or the label with `_` read as a space when there is
no description. d1-omni reads `label: description`, or the label alone. After audio, as in
its training, d1-omni numbers the options and reads each description, or the label when
there is none. It also ignores `whenTrue` and `whenFalse` after audio.

To build questions at run time, create a ``DecisionRequest`` from an array of named questions:

```swift
let labels = ["billing", "technical", "fraud"]
let request = DecisionRequest(
    state: "I was charged twice, please refund one.",
    questions: [
        DecisionRequest.NamedQuestion(
            name: "team",
            question: .choice(
                "Which team should handle this?",
                options: labels.map { DecisionOption($0) }))
    ])
let response = try await decider.predict(request)
```

## States

A state is `.text` or `.json`. A string literal is a text state.

```swift
let state = DecisionState.json([
    "order": 1042,
    "total": 25.0,
    "message": "The mug arrived broken.",
])
```

A `.json` state holds a `DecisionJSON`, whose objects keep their members in the order you
write them, as a Python dict does. Key order changes the answers, so write the keys in the
order the model should read them.

Numbers are written as their case says: `.double(25.0)` as `25.0` and `.int(25)` as `25`.
A JSON `null` counts as no state, and a JSON string is read as text.

A request needs a state, images, or audio. With images or audio, the state is optional.

## Images

```swift
let response = try await decider.predict(
    questions: [
        "cats": .choice("How many cats are there?", options: ["one", "two", "more"])
    ],
    images: [.url(URL(filePath: "cats.png"))]
)
```

Images are read in order. An image can be:

- a file or `data:` URL. Files are turned upright by their EXIF orientation.
- a `CIImage`, read in its color space.
- an `MLXArray`, used as given. Arrays can be `HW`, `HWC`, or `CHW`, with 1 to 4 channels.
  Float arrays whose largest value is at most 1 are scaled by 255.

The library does not download media. Download remote files first: other URLs throw
`invalidImage` before the request waits for the model.

The models read the stored 8-bit pixels of sRGB and untagged images, as transformers'
`load_image` does. Images with another RGB color profile, such as Display P3, Adobe RGB, or a
camera profile, are converted to sRGB first, while `load_image` reads their stored values (see
Precision). d1-3B first scales each image down to at most 1024 × 1024 pixels in area
with Pillow's bicubic filter, as its reference does. Large images are then split into
512-pixel tiles plus a thumbnail, as transformers' LFM2-VL processor does.

## Audio

d1-omni-600M reads one audio clip:

```swift
let response = try await decider.predict(
    questions: ["speaking": .bool("Is anyone speaking in this clip?")],
    audio: .url(URL(filePath: "clip.wav"))
)
```

A clip is either an audio file at a file URL, or an `MLXArray` of 16 kHz mono samples. Other
URLs throw `invalidAudio`. Files are decoded to 16 kHz mono by `UserInput.Audio.asMLXArray`,
which uses AVFoundation. In arrays, `int16` samples are scaled by 1/32768, and other types,
`float64` included, are read as floats. Samples that are NaN or infinite throw `invalidAudio`.
Clips are cut to 30 seconds and padded with silence to 0.5 seconds. A request carries images
or audio, not both.

## Answers

Answers come back in request order. `response["name"]` finds one by its question name.

| Kind | `value` | `probabilities` |
|---|---|---|
| Choice | `.choice(label)`: the most probable option | One per option, in option order |
| Score | `.score(level)`: the expected level, `Σ level × probability`, levels counted from 0 | One per level, lowest first |
| Bool | `.bool(value)`: `true` when the probability of `true` is at least 0.5 | `[P(false), P(true)]` |

`confidence` is the probability of the most probable option. Probabilities are not rounded.
`response.inputTokens` counts input positions as the model's reference counts them. OneJev and d1-3B
count the shared state and images once. H2O-Lightning counts the common prompt prefix
once and excludes re-reads. d1-omni counts the image or audio prefix again for
each question, although it reads a shared prefix once.

## Modes and Parameters

Each model lists its supported modes in ``DecisionCapabilities/modes`` and its settings
in ``DecisionCapabilities/parameters``. Omit the mode to use ``DecisionCapabilities/defaultMode``.
The container rejects mode and parameter names the model does not list.

```swift
let response = try await decider.predict(
    state: ticket,
    questions: questions,
    options: .mode("jevbench", parameters: ["attention_mode": "causal"])
)
```

H2O-Lightning takes the modes and request settings of H2O's shim:

| Mode | Reading |
|---|---|
| `aa` (default), or `auto` | Two-way, the whole state, unsure answers read again, the yes/no commit floor and the "I don't know" rule |
| `decision_index` | `aa` without the commit floor and the "I don't know" rule |
| `jevbench` | `serve_config.json` as shipped: at most 16,000 state tokens, unsure image questions read again, the commit floor |

| Parameter | Values |
|---|---|
| `attention_mode` | `"bidirectional"` (or `"two-way"`, the default) or `"causal"` (or `"one-way"`) |
| `max_state_tokens` | A positive state token limit |
| `calhead` | `false` serves the per-type temperatures instead of the calibration head |

- **Attention.** H2O-Lightning was trained to read prompts two-way: its full-attention layers
  see the whole prompt, and its linear-attention layers stay causal. Two-way reads each
  question with the state again. One-way reads the state once for all questions, as a chat
  model would, and gives slightly different answers.
- **Re-reads.** An unsure yes/no or choice answer (top probability under 0.9) in a request of
  at most 2,000 tokens is read again, with its prompt written twice, and the two reads are
  averaged. An unsure answer about images (under 0.8) is read again with the images at twice
  the pixel budget.
- **Calibration.** Two-way readings serve probabilities through H2O's calibration head when
  the checkpoint has `calhead_4b_yfr.npz`. It sets a temperature per question from the
  answer's probabilities and the model's activations, and never changes the top answer.
  Score questions and choices with more than 26 options always use the per-type temperatures.
- **Commit floor.** A yes/no probability under 0.801 moves up to 0.801 on its own side.
  Benchmarks that score confidence reward it; it makes probabilities less honest, so use
  `decision_index` when you act on them.
- **I don't know.** A choice question's "I don't know" option, when it has one, takes the
  answer when no real option reaches 0.8.

d1-3B, d1-omni, GLiDE and OneJev define no modes.

## Token Budget

`DecisionExecutionOptions.tokenBudget` bounds the padded token positions in one model batch,
media included. The default is 16,384. It must be positive.

```swift
let response = try await decider.predict(
    state: "I was charged twice, please refund one.",
    questions: ["refund": .bool("Is the customer asking for a refund?")],
    options: DecisionExecutionOptions(tokenBudget: 8_192)
)
```

Peak memory grows with the budget. A smaller budget lowers it when a request has many
questions, at the cost of more batches, so use one on devices with less memory. A question
that does not fit the budget on its own still runs, in a batch by itself. Very small budgets
make long states slow.

MLX also keeps freed buffers in a cache, which counts toward the process's memory. Cap it with
`Memory.cacheLimit` in iOS apps and in long-running macOS processes, as the example apps do
with 20 MB.

d1-3B, d1-omni, GLiDE and OneJev batch questions by length. A batch starts with the longest question left,
then takes the next longest ones while they fit the budget and are at least half as long as
the first. So one long question does not pad many short ones. Answers still come back in
request order. In float32 the batch a question runs in changes its probabilities only by
rounding, about 1e-5 for d1-3B, 2e-5 for d1-omni-600M and 1e-6 for GLiDE-0.4B. In bfloat16 it
moves d1-3B probabilities by up to about 0.05, d1-omni-600M probabilities by up to about 0.2,
and GLiDE-0.4B probabilities by up to about 0.01.

d1-3B reads the state and images once, then continues each question from that cached prefix.
When they hold over 2,048 tokens, or more than the budget when it is lower, it reads them in
chunks, which bounds the memory they take.

When several d1-omni questions follow the same image or audio, it reads that media prefix
once per request, then the text of each question. The half-as-long rule then compares text
lengths, but the budget still counts the prefix in every question.

H2O-Lightning reads each prompt one layer at a time in chunks of up to 2,048 positions,
or the budget when it is lower. At each full-attention layer, a two-way read computes
keys and values for the whole prompt before it evaluates any queries. Questions share
the prefix through the first three linear-attention layers. A causal read shares the
prefix through all layers. On an M5 Max, one 32,768-token two-way read of the bfloat16
checkpoint took about 8.5 seconds with 1 GiB of peak active MLX memory above the weights.
This measures one synthetic prompt and excludes tokenization and re-reads.

d1-omni also limits the text of each question: at most 896 tokens after images, 15,360 after
audio, and never more than 16,384 minus the media prefix. It shortens long instructions and
options, and cuts a long state on the right. This happens without an error. d1-3B does not
cut the text.

Requests from several tasks run one at a time. Cancelling a task stops its request between
batches and throws `CancellationError`.

## Model Memory

``DecisionContainer/memory()`` measures the MLX buffers behind the model's tensors. It counts
a shared buffer once and lists each on-demand component that has loaded:

```swift
let memory = try await decider.memory()
print(memory.model, memory.total)
for component in memory.components {
    print(component.kind.name, component.bytes)
}
```

H2O-Lightning holds 8.41 GB of text weights. The decision reader looks up just the
prompt and label rows of its shared embedding table. On Apple platforms it defaults to
file-backed storage for that 1.27 GB table. Keep the checkpoint files unchanged while
the model is in use. Set `ModelConfiguration.embeddingStorage` to `.resident` to keep
all rows in memory.

When budgeting for a second model, `memory.total - memory.backed` gives the tensor
bytes outside the mapping. `memory.paged` reports how much of the mapping is currently
in memory. The system can reclaim those pages. Leave room for activations and the
process-wide MLX buffer cache too.

The first image loads the vision tower, adding 0.2 GB for OneJev, 0.67 GB for H2O-Lightning
or 0.85 GB for 8-bit d1-3B. After the last image, release the tower with ``DecisionContainer/evict(_:)``.
The next request with images loads it again.

```swift
await decider.evict([.vision])
```

Eviction does not clear the MLX buffer cache, and the checkpoint files must stay readable for
the reload. The buffers a request allocates while it runs are not part of `memory()`.

## Errors

`predict` throws `DecisionError`. The container checks these before the model runs:

- `unsupportedMedia`: the model does not read images, or audio.
- `noQuestions`, `duplicateQuestionName`.
- `unsupportedQuestionKind`, `tooFewCriteria`, `tooManyScoreLevels`, `emptyLabel`, `duplicateLabel`.
- `missingState`: there is no state, image, or audio.
- `invalidExecutionOption`: the token budget is not positive.
- `unsupportedMode`, `invalidParameter`: the model lists no such mode or parameter. The model
  throws `invalidParameter` for a value it cannot take.
- `invalidImage`, `invalidAudio`: an image URL is not a file or `data:` URL, or an audio URL
  is not a file URL.

The models can also report the following errors.

- `inputTooLong` means the request exceeds OneJev’s position limits.
- `imagesWithAudio`: d1-omni reads images or audio, not both.
- `mediaTooLong`: the images leave too little room for the text.
- `optionsDoNotFit`: the options of a question do not fit in the context.
- `invalidImage`, `invalidAudio`: an image or clip cannot be read or used.
- `imagePlaceholderInText`: with images, d1-3B reads the text `<image>` in the state, or in
  the only question, as an image.
- `mediaTooLong`, `invalidImage`: H2O-Lightning reads at most 8 images, and needs room in its
  131,072-token context for them at the re-read size.
- `noSingleTokenAlias`, `missingToken`: the tokenizer lacks a token the model needs, such as
  an answer or an image marker.

The container throws `invalidProbabilities` if a model returns malformed probabilities.

Loading throws `DecisionError.unsupportedModel` for a checkpoint that is not a supported
decision model.

## Supported Models

| Checkpoint | `config.json` | Inputs | Weights |
|---|---|---|---|
| [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) | `model_type` `lfm2_vl` with an `auto_map.AutoModel` that ends in `D1Model` | text, JSON, images | bfloat16 |
| [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | `model_type` `d1_omni` | text, JSON, images or audio | float32 |
| [fastino/GLiDE-0.4B](https://huggingface.co/fastino/GLiDE-0.4B) | `modernbert` with GLiDE encoder metadata | text, JSON | bfloat16 |
| [OmniJev/OneJev1.6-0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) | `qwen3_5` with `format_id` set to `onejev-slot-v2` in `decision_config.json` | text, JSON, images | bfloat16 |
| [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) | `model_type` `qwen3_5` with H2O's `serve_config.json` | text, JSON, images | bfloat16 |

All five models answer choice, score, and bool questions.

H2O-Lightning is a Qwen3.5-4B fine-tune. It reads the prompt H2O's shim renders, from
`serve_config.json`: a short system line, the state (JSON written compactly), the
instructions, one `A. text` line per option and "Answer with exactly one letter:". The
answer is the label token the model reads first. Options past Z take the checkpoint's wide
labels, up to 255. Chat control tokens in the text are written as JSON escapes, so a state
cannot close the turn. A state over the reading's limit keeps its first and last halves
around a `...` line. The loader checks the tokenizer against `tokenizer_contract.json`. The
calibration head's weights, `calhead_4b_yfr.npz`, are missing from some snapshots.
Without the manifest or its weights, answers use the per-type temperatures. A malformed
calibration manifest or tokenizer contract fails loading.

GLiDE needs `decision_config.json`, `readout.safetensors` and the root encoder tokenizer.
It renders one prompt per question using the checkpoint's option codes. A prompt over
7,999 tokens keeps the first 1,024 and last 6,973 content tokens between CLS and SEP.
GLiDE supports up to 255 options per question.
Its yes/no question type maps to `.bool`, with probabilities in false, true order.

Keep the OneJev marker file beside `config.json` when copying a checkpoint.

LiquidAI publishes MLX conversions:
`LiquidAI/d1-3B-MLX-4bit`, `LiquidAI/d1-3B-MLX-8bit` and `LiquidAI/d1-3B-MLX-fp16`, and
`LiquidAI/d1-omni-600M-MLX-8bit` and `LiquidAI/d1-omni-600M-MLX-fp16`.

On an iPhone, use `LiquidAI/d1-3B-MLX-4bit` (2.4 GB). The bfloat16 d1-3B (6.2 GB) does not
fit in an app's memory, even with the increased memory limit entitlement. The float32
d1-omni-600M (2.3 GB) runs there; `LiquidAI/d1-omni-600M-MLX-8bit` (0.7 GB) is a smaller
download.

d1-3B is an LFM2.5-VL fine-tune. `VLMModelFactory` loads it as an LFM2-VL model, so it also
works for chat.

## OneJev

Use `OmniJev/OneJev1.6-0.8B` with the same factory and questions shown above.
OneJev reads the label and optional description of each choice. It shares the state and
images across questions and scores just the answer labels at each question’s final token.
The checkpoint uses up to 256 labels per question. The combined state and longest question
can use 32,768 positions, with 65,536 positions across the request.

OneJev keeps the fixed system prompt’s attention and recurrent states after first use.
The cache contains no request text or images. It adds about 23 MB to `memory().model`.
The model reuses it when the prompt starts with the same token IDs and the token budget
fits the header. Splitting a forward pass at that boundary can change probabilities
slightly through rounding.

With automatic embedding storage, OneJev uses file backing for its 509 MB token table.
Only the input and answer rows need to be read. `memory().backed` counts the mapped
table and `memory().paged` reports its current resident pages. Keep the checkpoint in
place while the container is alive. Set `ModelConfiguration.embeddingStorage` to
`.resident` to keep the full table in memory.

Images precede the state by default. To place them inline, include `<image:1>`,
`<image:2>` and so on in the state, once each in order. The processor uses the Qwen
default limit of 1,280 vision tokens per image to bound attention memory. Large images
can therefore give different results from Flide. Video input is unavailable in this API.

## Precision

The models run in the precision of the checkpoint's weights.

- d1-3B ships in bfloat16, which moves probabilities by up to about 0.05 from float32. 8-bit
  conversions stay about as close; 4-bit moves probabilities by up to about 0.3 and changes
  some top answers. For float32, convert it with
  `python -m mlx_vlm convert --hf-path LiquidAI/d1-3B --dtype float32 --mlx-path d1-3B-float32`.
  If it fails with "Permission denied" because the Hugging Face cache is read-only, copy the
  model snapshot to a writable directory, make its files writable with `chmod -R u+w`, and
  pass that directory as `--hf-path`.
- d1-omni-600M ships in float32. float16 and 8-bit move probabilities by up to about 0.15;
  bfloat16 and 4-bit change more top answers, so prefer float16 or 8-bit.
- H2O-Lightning keeps the residual stream in bfloat16 and scores label tokens in float32.
  On the test fixtures, the largest probability differences from the float32 Python
  reference were 0.0066 for text and 0.066 for images. All 36 top answers agreed.
  With both sides in float32, the largest differences were 0.00062 and 0.023.
  The reference runs H2O's shim and calibration head over mlx-vlm's Qwen3.5.
- In float32, on text and on sRGB or untagged PNG images, d1-3B matches its PyTorch reference
  within 1e-5 in probability (2e-6 measured). The tests hold d1-omni-600M to 1e-4 of
  mlx-vlm.
- Images with an RGB color profile other than sRGB are converted to sRGB, while the Python
  references read their stored values, so answers about such photos can differ from Python's.
- JPEG files, MPO and Ultra HDR included, decode through Core Image, up to about 4 levels away
  from libjpeg-turbo, which PIL and transformers use. This can move probabilities by a few
  hundredths. Transparent GIF pixels decode as black, and CMYK images can differ by more than
  100 levels.
- swift-transformers before 1.4.0 encodes some d1-3B text differently from Python's
  `tokenizers`, for example a word followed by a blank line, which every d1-3B choice and
  score prompt contains. This can change answers. Use 1.4.0 or later, which has the fixes
  (huggingface/swift-transformers#397 and #398).
- 16 kHz mono PCM files decode to the samples mlx-vlm reads. Files at other rates are
  resampled by AVFoundation, not scipy, and stereo is mixed by AVFoundation, not averaged.
  On 44.1 and 48 kHz speech this moved probabilities by about 0.005 (median) and at most 0.11,
  about as much as saving the same speech at another rate moves mlx-vlm's own answers. For
  exact parity, pass the 16 kHz mono samples that mlx-vlm reads as an `MLXArray`.
- The d1-omni-600M log-mel front end is numerically unstable on digital silence (all-zero
  samples), so answers about such clips are not reliable. Speech recorded at 8 kHz, such as
  phone calls, is ill-conditioned: tiny changes to the samples move its answers.

## Topics

### Model Loading

- ``DecisionModelFactory``
- ``DecisionContainer``

### Requests

- ``DecisionRequest``
- ``DecisionQuestion``
- ``DecisionQuestionKind``
- ``DecisionOption``
- ``DecisionState``
- ``DecisionJSON``
- ``DecisionMediaKind``
- ``DecisionExecutionOptions``
- ``DecisionMode``

### Answers

- ``DecisionResponse``
- ``DecisionAnswer``
- ``DecisionCapabilities``

### Errors

- ``DecisionError``
