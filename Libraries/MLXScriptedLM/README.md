# MLXScriptedLM

Deterministic stand-ins for tokenizers and language models, so code built on
mlx-swift-lm can run without downloaded weights.  This is most useful
for writing unit tests that require interaction with tokenizers and
models.

Developers can create Tokenizers, LanguageModels and ToolCalls
from a simple script (as in movie script!).  The result will
be objects that can be injected into any place these types are used.
Fully functional language models and related types with no
weight downloads -- perfect for tests.

It is available as a library so that downstream consumers
can make use of it as well.

Status: Tokenizers are built and integrated into the local tests.
Scripted models follow transcripts with text, tool calls, and synthetic
images and video, through a real VLM processor.

Planned: reasoning in transcripts, Harmony tool calls, audio models, and
speculative decoding scenarios.

## Pieces

### Tokenizer and Vocabulary

- `ScriptedTokenizer` — a `Tokenizer` using longest-match encoding over a
  `ScriptedVocabulary`, with specials matched first.
- `VocabularyBuilder` / `ScriptedVocabulary` — a vocabulary built from the
  scenario corpus: a reserved block of atomic specials, 256 byte-fallback
  tokens, then corpus pieces. `decode(encode(s)) == s` for every string.
- `PseudoWordTokenizer` — for random-weight models: every id decodes to a word and
  there is no EOS, so generation runs until `maxTokens`.
  
### Chat Templates
  
- `ScriptedChatTemplate` — the template protocol. A template renders to a
  list of strings, each encoded on its own, and declares the tokens it needs
  (`specialTokens`, `textMarkers`, `corpus`). `ScriptedTokenizer` adds those to
  the vocabulary, so scenarios list only their own text.
- `MinimalChatTemplate` — one marker per role (`<|user|>` … `<|end|>`). Not a
  real family; the default, for mechanics tests where readability matters.
  Give it a `toolCallFormat` to render tool calls as that format's wire text.
- `ScriptedToolCallRenderer` — renders a tool call as `json`, `xmlFunction`,
  `qwen35`, `gemma4`, or `mistral` wire text that the library's parser reads
  back.
- `ChatMLTemplate` — plain ChatML (`<|im_start|>user\n` … `<|im_end|>`). Tools
  and tool calls throw `unsupported` until family variants arrive.
- `MediaPlaceholders` — what a template writes for image, video, and audio
  content parts, such as `.qwenVL` or `.gemma4`. Pass it as `media:` to either
  template. A template without placeholders throws on media rather than
  dropping it.

### Scripted Models

- `Transcript` — the conversation: system, user, assistant, and tool turns.
  Write it as an array or load it from JSON. Each assistant turn ends with EOS
  unless its terminator is `none`. Tool calls are structured; the template's
  format decides their text, so one transcript runs against every format.
  Each tool turn is the result for the next unanswered call. An assistant
  turn can write its calls in another `dialect` and apply `edits` to its text,
  to script the broken output real models produce (see below).
- `ScriptedLogitsModel` — wraps a small random-weight model and raises the
  scripted token above each logits row's maximum. The wrapped model does the
  real cache and prefill work, and samplers still see a full distribution.
  `ScriptedMargin.dominant` keeps the script under any sampler; `.plausible` lets
  processors override it. It is generic in the wrapped model and has the
  capabilities the library checks for, such as `PreparedInputSplitting`, exactly
  when the wrapped model does, so cache reuse follows the real model's path.
- `TurnScripts` — finds the turn and position. Each assistant turn starts
  after the template's generation prompt, and the script is indexed by
  position from there. The prompt's last user message picks the turn, so a
  turn that `ChatSession` drops (empty, cancelled) does not replay. After the
  script, stop tokens, the turn marker, and `blockedTokens` are blocked until
  the turn ends. `ScriptedScenario` blocks the template's special tokens
  (role markers, tool call tags, media placeholders) and its `specials`, so a
  parser never sees an unscripted call and a processor never counts a stray
  image token. A turn past the end of the transcript emits EOS at once.
- `TranscriptKVCache` — the tokens the model has processed, kept as the last
  cache entry. Generation trims and copies it with the rest of the cache, so
  the position stays right after rewinds and speculative rejection.
- `ForwardCallLog` — every call: cache offset, inputs, boosted tokens, and
  any input that differed from the script.
- `ForwardingLanguageModel` — forwards every `LanguageModel` requirement, for
  wrappers that change one behavior. Its parameters are the wrapped model's,
  under the same keys, so weights load and quantize through it.
- `ScriptedScenario` — builds the tokenizer, model, and `ModelContext` from a
  transcript. You supply the wrapped model, sized to the vocabulary. With tool
  calls it also supplies `tools` (inferred from the calls) and a
  `toolDispatcher`, and sets the configuration's `toolCallFormat`.
- `ScriptedToolDispatcher` — answers tool calls from the transcript in order
  and records them. A call that differs from the script still gets the
  scripted result but is listed in `mismatches`; `isComplete` checks that
  every result was used and every call matched.

## Example

```swift
// create the tokenizer from a corpus
let tokenizer = ScriptedTokenizer(
    corpus: ["how are you?", "fine, you?"],
    textMarkers: ["<think>"])

// the tokenizer handles tokens along the lines of a BPE tokenizer
// and has fallback tokens for words that it doesn't know
let prompt = try tokenizer.applyChatTemplate(
    messages: [["role": "user", "content": "how are you doing?"]])
let reply = tokenizer.encode(text: "fine, you?", addSpecialTokens: false)
```

```swift
@_spi(Testing) import MLXLLM

let scenario = try ScriptedScenario(
    transcript: Transcript([.user("hello"), .assistant("hi there")])
) { vocabularySize in
    // any small random-weight model with this vocabulary size
    Gemma3TextModel(.smallConfiguration(vocabularySize: vocabularySize))
}
let session = ChatSession(scenario.context)
let reply = try await session.respond(to: "hello")  // "hi there"
```

```swift
let scenario = try ScriptedScenario(
    transcript: Transcript([
        .user("What time is it?"),
        .assistant(toolCalls: [Transcript.call("time", ["when": "now"])]),
        .tool("11:35am 11/1/2026"),
        .assistant("It is 11:35am."),
    ]),
    template: MinimalChatTemplate(toolCallFormat: .xmlFunction)
) { Gemma3TextModel(.smallConfiguration(vocabularySize: $0)) }

let session = scenario.chatSession()
let reply = try await session.respond(to: "What time is it?")  // "It is 11:35am."
#expect(scenario.toolDispatcher.isComplete)
```

## Media

User turns can carry synthetic media: `ScriptedImage` (solid or gradient, as a
`CIImage`, a PNG file, or an array), `ScriptedVideo` (timed frames), and
`ScriptedAudio` (a tone or silence, as samples or a WAV file). Each is a
description, so the scenario and the test make identical input.

Images and video need a real input processor. Audio does not: the default
`ScriptedInputProcessor` decodes it with the scenario's `processing.audio` and
passes the samples as `LMInput.audio`, so a test can see what reaches the model
before any audio model exists. In-memory samples are used as they are, so set
`processing.audio.sampleRate` to match them.

For images and video, the async `ScriptedScenario` initializer
takes one, with its message generator and an inner model built from the
tokenizer, so the model's media token ids match the vocabulary:

```swift
let scenario = try await ScriptedScenario(
    transcript: Transcript([
        .user("What color is this?", images: [.solid(.red)]),
        .assistant("It is red."),
    ]),
    template: MinimalChatTemplate(media: .qwenVL),
    messageGenerator: Qwen2VLMessageGenerator(),
    processor: { try Qwen25VLProcessor(config, tokenizer: $0) },
    innerModel: { tokenizer in tinyQwen25VL(tokenizer: tokenizer) })

let session = scenario.chatSession()
let reply = try await session.respond(toUserTurn: scenario.transcript.userTurns[0])
```

The scenario's `processing` defaults to no resize. `ChatSession` otherwise
resizes images to 512x512, which changes how many tokens they take, and the
prompt endings are computed with the scenario's setting. `ForwardCall.media`
records the media each prefill received: image, video, and audio shapes, and
each item's `THW` grid in the processor's units (patches for Qwen-VL, pixels
for Gemma 4).

## Damaged output

Real models drift to other dialects, leave tags open, and get cut off. An
assistant turn's `toolCalls` say what the test expects; `dialect` and `edits`
change what the model writes. Edits apply in order to the turn's text (its
`text`, then the rendered calls, without EOS).

```swift
// Qwen3 opening <think> and going straight to a call (PR #707)
.assistant(toolCalls: [call], edits: [.prefix("<think>\n")])
```

| To test | Turn |
|---|---|
| Alternate dialect | `dialect: .gemma4` (or `.mistral`, `.xmlFunction`) |
| Missing close tag | `edits: [.remove("</tool_call>")]` |
| Cut off mid-call | `edits: [.truncateAfter("\"when\":")]` |
| Malformed payload | `edits: [.replace("\"now\"", with: "now")]` |
| Call inside reasoning | `edits: [.prefix("<think>\n"), .suffix("\n</think>")]` |
| Call inside a code fence | `` edits: [.prefix("```\n"), .suffix("\n```")] `` |
| Markerless `name[ARGS]{...}` | `dialect: .mistral, edits: [.remove("[TOOL_CALLS]")]` |
| Bare JSON | `edits: [.remove("<tool_call>\n"), .remove("\n</tool_call>")]` |
| Anything else | `edits: [.rewrite("...")]` |

In a JSON transcript, `dialect` is the format's raw value, not its Swift name:
`"json"`, `"xml_function"`, `"qwen3_5"`, `"gemma4"`, or `"mistral"`.

For an undeclared tool, pass `tools:` to the scenario without it. Set the
recovery and validation policies with `GenerateParameters.toolCallPolicy`. Pass
`specials: ["<think>", "</think>"]` to make reasoning markers single tokens, as
real tokenizers do; make a template's tool tags multi-token with
`nonAtomicMarkers` to move the token boundaries.

`ChatSession` records the call it parsed, so the history it renders next
differs from what the model emitted, as it does with real models. Turn tracking
still works, but the cache is reused only up to the difference, and
`ForwardCallLog.inputMismatches` may report it.

## Implementation Notes

- Words longer than `maxPieceLength` (default 4 bytes) are always multi-token.
- Non-ASCII characters use byte fallback by default, so streaming
  detokenization sees partial UTF-8.
- A marker is atomic (one special token) unless it is registered as a text
  marker, in which case it encodes to two or more ordinary tokens.
- The end-of-turn marker (`<|end|>`, `<|im_end|>`) is the default EOS. So a
  turn's prompt plus its generated tokens is a prefix of the next turn's
  rendering.
- An assistant turn's script is the template's rendering of that turn, so the
  history `ChatSession` renders after a tool call matches the tokens the model
  emitted, and the restart reuses the cache.
