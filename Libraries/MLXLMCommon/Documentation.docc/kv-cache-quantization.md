# KV Cache Quantization

Reduce the memory footprint of long-context generation by compressing the
key/value cache.

## Overview

At long context lengths the KV cache, not the weights, dominates memory. Use
``KVCacheConfiguration`` to select capacity, compression, and compatibility as
one validated value:

```swift
let parameters = GenerateParameters(
    kvCache: KVCacheConfiguration(
        strategy: .turboQuant(.balanced)))
```

The strategy is opaque so new cache implementations can be added without
turning a public enum into an exhaustive client-side switch. The current
strategies are:

- **Affine quantization**: ``KVCacheConfiguration/Strategy/affine(_:)``
  quantizes both K and V with MLX's affine scheme.
- **TurboQuant**: ``KVCacheConfiguration/Strategy/turboQuant(_:)`` rotates
  vectors with a Walsh-Hadamard transform and quantizes them against a
  Lloyd-Max codebook.
  TurboQuant schemes are asymmetric. Keys and values can use different
  precision because attention quality is far more sensitive to key error
  (softmax amplifies it) than to value error (linear averaging smooths it).

The older `maxKVSize`, `kvBits`, `kvGroupSize`, `quantizedKVStart`, and
`kvScheme` fields remain available as a compatibility adapter. Do not combine
them with `kvCache`; unknown legacy scheme strings are rejected when generation
starts.

The standalone legacy ``maybeQuantizeKVCache(cache:kvBits:kvGroupSize:quantizedKVStart:kvScheme:)``
hook leaves custom schemes unchanged; generation APIs reject them.

When the model starts its caches compressed (``KVCacheStart/compressed(headDim:)``)
and an affine or variance-normalized strategy compresses from token 0, the cache
starts compressed and encodes every prefill chunk as it lands, so the
full-precision cache never exists. This moves compression earlier, not only
allocation: each prefill chunk after the first attends over already-compressed
history, where the dynamic path ran the whole first prompt at full precision
before converting. Expect small logit differences between the two, growing with
chunk count and shrinking with more bits.

Otherwise the cache starts in full precision and converts dynamically. An affine
cache then compresses while it prefills, like mlx-lm: the prefill stops right
after the compression start, converts the cache, and writes the rest of the
prompt into it. A long prompt is never held in full precision past the start. On
Qwen3-Reranker-0.6B-4bit with a 32,768-token prompt (M5 Max), the prefill peaked
at 2.4 GB above the weights instead of 4.2 GB, at the same speed.
Each chunk attends to a dequantized copy of the cache, except for head
dimensions the fused kernel does not cover, such as 256, which attend through
quantized matmuls and hold the attention scores. On Qwen3.8-27B-4bit with an
8,192-token prompt that peaked 190 MB higher and ran 10% slower.
Set ``PrefillParameters/cacheCompression`` to
``PrefillParameters/CacheCompression/afterPrefill`` to write the whole prompt
in full precision first and compress it afterwards. Dynamic TurboQuant and
variance-normalized caches always do that: their attention over a compressed
cache is much slower for a prompt chunk and does not use less memory.
TurboQuant compresses on the first decode step and encodes each new token
incrementally afterwards. Compressed caches round-trip through prompt-cache
save/restore either way.

## Capacity and compatibility

A capacity creates rotating caches for model cache factories that support the
generic bounded-cache path. Rotating caches are not compressible, so combining a
capacity with compression can leave no eligible layers. Select the failure
semantics explicitly. Typed configuration defaults to
`.requireAtLeastOneLayer`, preventing a compression request from silently
becoming an all-fp16 no-op:

- `.allowPartial` compresses eligible global layers and retains rotating layers
  as fp16.
- `.requireAtLeastOneLayer` rejects an all-rotating no-op configuration.
- `.requireAllLayers` rejects any uncompressed attention layer.

Compatibility is checked again after prefill, so unsupported realized head
shapes fail according to the selected policy.

Applications that need a hard total-context cap and compression should omit
cache capacity, use `.requireAtLeastOneLayer`, and enforce the total token budget
before inference. A bounded compressed ring cache is not currently implemented.

``ChatSession/cacheStatus()`` is the unified diagnostic surface for legacy and
typed configuration. It reports the normalized request, request source,
planned or realized phase, flattened cache topology, per-layer capacity source,
strategy state, skip reason, allocated bytes, and the container-owned
`processedTokenCount`. Aggregate compressed, pending, skipped, and
capacity-application counts, and the live-layer `memoryBytes`, are available on the
same value.

``KVCacheStatus/checkpoint`` reports the longest saved prefix (`tokens`) and the
cache memory retained by every checkpoint in bytes (`memory`). It is `nil` when no
checkpoint is kept.
The count covers cache tensors, including padding and lengths, rather than total
checkpoint memory. Storage may be shared with the live cache or forks.

``LanguageModel/cacheStatus(parameters:)`` and
``ModelContainer/cacheStatus(parameters:)`` provide the same shape for planned
caches. The lower-level ``kvCacheRuntimeReport(cache:configuration:)`` remains
available when directly applying a typed configuration to a raw cache array.

A realized `ChatSession` cache is bound to its configuration. When parameters
change, a session with a structured transcript rebuilds automatically on the
next response. A restored raw cache has no transcript to replay and rejects an
incompatible request; clear it or create a new session.

## Planning cache memory

``ModelContainer/estimator(parameters:)`` estimates what generation will need
before it starts. Its ``GenerationEstimator/cache`` follows the model's layer
types, sliding windows, recurrent state, the requested capacity and rewind
reserve, and the compression strategy:

```swift
let estimator = try await container.estimator(parameters: parameters)
let bytes = estimator.cache.bytes(tokens: 32_768)
let maxTokens = estimator.cache.maxTokens(fittingIn: budgetBytes)
```

A compressed cache stays in full precision until it holds more than its
compression start. Generation compresses it after the prefill or decode step
that crosses the start, or, for an affine cache that compresses while it
prefills, right after the start. It converts one layer at a time, and the
converting layer holds both copies. ``GenerationEstimator/Cache/bytes(tokens:)``
is what the cache holds once it has compressed, and
``GenerationEstimator/Cache/peakBytes(tokens:promptTokens:)`` includes the
conversion, but not the working memory of converting one layer: variance
normalization computes in float32 and needs more while it converts.
`maxTokens(fittingIn:)` uses the peak. Pass `promptTokens` when the cache
compresses after the prefill and prompts are shorter than the whole context,
for example in a chat, or when a prompt with media cannot stop at the start:

```swift
let peak = estimator.cache.peakBytes(tokens: 32_768, promptTokens: 4_096)
```

The estimate covers the cache, not the activations of a prefill step, which grow
with ``PrefillParameters/stepSize``.

To choose a model before its weights are downloaded, estimate it from its
`config.json`.
``ModelTypeRegistry/estimator(configuration:precision:parameters:)`` builds the
model without weights and traces it as a loaded model is traced, so both give the
same estimate. Nothing is evaluated, so the weights are never allocated:

```swift
let estimator = try await LLMTypeRegistry.shared.estimator(configuration: configData)
let maxTokens = estimator.cache.maxTokens(fittingIn: budgetBytes)
```

The caches hold keys and values in the precision of the weights, which the
configuration declares as `torch_dtype` or `dtype`, at its top level or in its
`text_config`. A configuration that declares none is taken as `bfloat16`. For
quantized weights it is the precision of their scales. Some repositories store
another precision than they declare; pass the stored one as `precision`. Use
`VLMTypeRegistry.shared` for a vision-language model.

A ``ChatSession`` also keeps prompt checkpoints, so a later prompt that rewrites
what followed resumes from one instead of from the start. A checkpoint copies the
layers that cannot trim back to it: sliding windows, recurrent state, a requested
capacity once it evicts, and the incomplete tile of a variance-normalized cache.
``GenerationEstimator/Cache/checkpointBytes(tokens:)`` estimates one checkpoint. A
session keeps up to three, each at a shorter context than the conversation:

```swift
let session = estimator.cache.peakBytes(tokens: 32_768, promptTokens: 4_096)
    + 3 * estimator.cache.checkpointBytes(tokens: 32_768)
```

``KVCacheStatus/memoryBytes`` is the measured counterpart: the bytes a cache
holds now. Each ``GenerationEstimator/Cache/Layer`` has its bytes per token,
fixed bytes, and capacity. Combine layers from several models, such as a target
and its drafter, with ``GenerationEstimator/Cache/init(layers:prefillCompression:)``.

Its ``GenerationEstimator/decode`` reports what one decoded token reads: the
model's weights and the cache it attends to. The weights belong to the model, so
pass the bytes they contribute to a token:

```swift
let perToken = estimator.decode.bytes(tokens: 32_768, weightBytes: weightBytes)
```

The memory bandwidth of the machine divided by that number projects a decode
speed.

## Reusing divergent prefixes

Rotating caches normally discard history beyond their attention window. To reuse
recent prefixes after rotation, opt into a bounded rewind reserve:

```swift
let parameters = GenerateParameters(
    kvCache: KVCacheConfiguration(
        rewind: try .init(maxTokens: 128)))
```

This retains up to 128 additional historical rows per rotating layer without
widening its attention window. Full-attention caches already retain their history.
The default has no reserve and preserves the existing memory bound. Multi-token
prefill can temporarily retain more rows, as it does without a reserve.

For each rotating layer, the extra retained storage is
`batchSize * kvHeads * maxTokens * (keyHeadDim + valueHeadDim) * bytesPerElement`.
For example, 128 reserve tokens with eight KV heads, 64-dimensional keys and values,
and 16-bit storage add 256 KiB per layer at batch size one. This storage stays
bounded as the conversation grows. It is not a limit on total process memory:
prefill, temporary attention buffers, cache copies, and MLX's allocator pool also
consume memory. Attention views slice contiguous rows directly and concatenate
only the selected window when it crosses the ring boundary.

``ChatSession`` checks the requested rewind against every layer's
``KVCache/maxTrimCount``. Recurrent layers do not acquire rewind support from this
option.

For text-only conversations, the default balanced prefill also keeps a checkpoint
before the assistant reply, including any reasoning block supplied by the template.
If a later template drops that reply's reasoning, the session first tries an exact
trim, then the saved checkpoint, then a full rebuild. Reuse requires an exact token
prefix match; it preserves the computation for that prefix rather than changing the
model's reasoning or attention window.
Append-only turns keep the existing checkpoint without splitting prefill again.

A reply to tool results keeps a second checkpoint, taken again at every tool step. A
template can render the call in that reply differently from how the model wrote it,
for example with its arguments in another order, so the next tool step resumes before
the latest reply instead of before the first one. The session restores the longest
checkpoint the new prompt starts with.

The checkpoint copies only rotating and recurrent leaves, including inside composite
caches. Global attention history is trimmed in place. A requested capacity
(``KVCacheConfiguration/capacity``) can span the whole context, so its checkpoint
copies nothing while a trim can still restore it. The first write that would evict a
position copies the checkpoint's prefix first. A checkpoint taken after the capacity
evicts is copied like a sliding window. Variance-normalized caches save
only the incomplete raw tile and reuse the immutable compressed prefix. Crossing a
tile boundary without that saved tail cannot be rewound exactly. Checkpoint storage
is therefore bounded by window, recurrent-state, and raw-tile sizes, plus token-prefix
metadata, rather than a second copy of the full attention history.

Explicit `.unchunked` and `.remainder` prefill schedules keep their original forwards
and do not create these checkpoints. Media, attention masks, draft caches, and unknown
cache implementations retain the conservative rebuild path when exact reuse is unavailable.

For raw caches, use ``canTrimPromptCache(_:numTokens:)`` or
``trimPromptCache(_:numTokens:)``. The latter returns zero without modifying any
layer when an exact rewind is unavailable. Calling ``RotatingKVCache/trim(_:)``
directly can still discard more history than an exact rewind permits; a nonzero
return alone does not establish that the earlier attention context was restored.

The reserve and its retained history survive cache copying and serialization.
Older readers reject the extended rotating-cache metadata rather than restoring
it with the wrong attention window.

## Cache ownership and progress

Generation owns each realized model cache through one shared reference-backed
storage object. This is required because Swift arrays have value semantics while
dynamic compression replaces individual array elements. Iterators, sessions,
and runtime reporting therefore observe the same realized cache topology.

The storage also owns one `processedTokenCount` for the model-wide logical
timeline. Attention caches continue to own their KV storage offsets and RoPE
position state. Recurrent caches continue to own recurrent state, lengths, and
padding metadata. Generation commits progress once after each successful model
evaluation and rolls it back atomically with speculative or prefix trimming.
This avoids duplicating the same mutable counter across every layer and makes
normal session reuse an O(1) comparison. Cache-tree scans remain debug and
adoption-time consistency checks rather than decode-path work.

The legacy raw `[KVCache]` persistence API remains entry-oriented. When a raw
cache is adopted, shared storage infers its initial progress from attention
offsets (or a legacy recurrent offset for recurrent-only caches). Applications
that need exact transcript recovery should persist the corresponding token
prefix and continuation state together with the cache rather than treating raw
cache arrays as a conversation checkpoint.

## Scheme reference

Scheme names read `turbo<K-bits>v<V-bits>`; `0` means keys stay fp16.

| scheme | keys | values | KV compression | character |
|---|---|---|---|---|
| `affine8` | 8-bit affine | 8-bit affine | 1.88x | near-lossless on most models, full decode speed |
| `affine4` | 4-bit affine | 4-bit affine | 3.56x | collapses on some families; validate first |
| `turbo0v4` | fp16 | 4-bit turbo | 1.58x | safest start; beats affine8 quality on most models tested |
| `turbo0v3` | fp16 | 3-bit turbo | 1.66x | light value compression |
| `turbo0v2` | fp16 | 2-bit turbo | 1.58x† | aggressive value compression |
| `turbo8v4` | 8-bit affine | 4-bit turbo | 2.51x | conservative asymmetric |
| `turbo8v3` | 8-bit affine | 3-bit turbo | 2.75x | recommended default |
| `turbo8v2` | 8-bit affine | 2-bit turbo | 2.32x† | memory-bound long context |
| `turbo4`, `turbo3`, `turbo2` | turbo | turbo | up to 3.4x† | maximum compression; key sensitivity varies strongly by family |

† boundary-layer protection auto-engages for fragile schemes (turbo-quantized
keys or 2-bit values): the first and last two attention layers use 8-bit
affine instead of the turbo scheme.

## Choosing a scheme

Start asymmetric and light, verify output quality on your model, then
compress further:

1. `turbo0v4`: keys untouched. If this is not faithful, the model is
   unusually quantization-sensitive; stop here.
2. `turbo8v4`: 8-bit keys are near-lossless at half the key bytes.
3. `turbo8v3`: the sweet spot for most dense models.
4. `turbo8v2`: memory-bound long context, after validating step 3.
5. Symmetric `turbo4`, `turbo3`, `turbo2`: maximum compression. Key
   compression is where models break. Per-dimension key calibration
   (computed automatically from the prefill cache at compression time)
   equalizes post-rotation key variance and recovers most of the gap on
   sensitive families; sensitivity still varies, so validate on your model
   before deploying.

## Family sensitivity (measured)

WikiText-2 decode-time KL divergence against an fp16 cache with identical
weights, so the numbers isolate cache compression from weight quantization:

- Mistral-class models tolerate even symmetric `turbo4` (KLD 0.040 at 2.8x
  on Mistral-7B).
- qk-norm families (Qwen3) and small models are the most sensitive to key
  compression. Per-dimension key calibration recovers most of it: turbo4
  KLD 2.65 to 0.15 on Qwen3-1.7B, 2.76 to 0.036 on Phi-4-mini, 0.62 to
  0.060 on Qwen2.5-7B, all at about 3.3x. The asymmetric family stays
  healthy with or without calibration.
- Qwen2.5-class models carry large key outliers in their first and last
  layers; attention scores are computed in f32 for this reason, and affine8
  is notably weaker on this family (KLD 0.041) than the turbo value schemes
  (turbo0v4 KLD 0.005).
- Phi-family models are unusually affine-friendly (affine8 KLD 0.0004).
- Symmetric key compression improves with model size (KLD 2.7 at 1.7B, 0.6
  at 7B on the same family).

## Performance

TurboQuant decode runs through JIT-compiled Metal kernels; kernels are
compiled once per model shape, not per call. Single-token decode is a
SIMD-parallel flash kernel (packed, raw fp16, or 8-bit affine key scoring
with inline value dequantization). Measured on Qwen3-1.7B (M5 Max, fp16
150 tok/s): turbo8v3 114, turbo4 122, turbo0v4 102. Prefill stays raw
fp16, so prefill throughput is unaffected. Use TurboQuant when memory is
the constraint (long contexts, larger models per machine); use affine8
when exact fp16-parity decode matters more than footprint.

## Limitations

- Rotating and sliding-window cache layers (most Gemma layers) are not
  converted; their storage is already bounded by the window size and their
  eviction layout does not fit the sequential-append compression path. On
  mixed models the global (non-rotating) layers, where cache memory
  actually grows, do compress, and a one-time notice lists the layers that
  kept fp16 rotating caches. Hybrid recurrent layers are likewise left
  untouched.
- A bounded compressed rotating cache is not implemented.
- For memory estimation with wired limits see <doc:wired-memory>; effective
  bytes per element follow from the table above (for example `turbo8v3` is
  about 0.73 bytes per K/V element pair average against 4 for fp16).
