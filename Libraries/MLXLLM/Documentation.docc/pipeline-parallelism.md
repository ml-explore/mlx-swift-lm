# Pipeline Parallelism

Run a model that is too large for one machine across the processes of a distributed group.

## Overview

Pipeline parallelism splits a model's layers into contiguous ranges, one per process of an
`MLXDistributed.Group`. It follows `pipeline(group)` and `sharded_load` in Python mlx-lm:

- Every rank holds the token embedding, the final norm and the output head, and a range of the
  layers. The last rank runs the first layers and rank 0 runs the last ones.
- In each forward pass rank `r` receives the hidden states from rank `r + 1`, runs its layers
  and sends the result to rank `r - 1`. Every rank then receives the output of rank 0, so every
  rank computes the same logits. Prompt prefill chunks skip the final gather because their logits
  are discarded.
- Each rank downloads and reads only the weight files that hold its layers, the embedding, the
  norm and the head.

Llama and Mistral, Qwen2, Qwen3 and Qwen3 MoE models support it. To add another model family,
register a `ModelPipeliner` on `ModelTypeRegistry` that constructs the model with an immutable
`PipelineStage` and conform the model to `PipelineParallelModel`.

## Loading

Start one process per rank. With the ring backend, set `MLX_RANK` and `MLX_HOSTFILE` in each
process, as `mlx.launch` does. Then load this process's part of the model:

```swift
let group = try MLXDistributed.initialize(backend: .ring, strict: true)

let container = try await LLMModelFactory.shared.loadContainer(
    from: downloader,
    using: tokenizerLoader,
    configuration: .init(id: "mlx-community/Llama-3.3-70B-Instruct-6bit"),
    pipeline: group
)
```

The load returns once every rank has loaded its part. `split` sets the number of layers of each
rank, in rank order, for example to give a machine with more memory more layers:

```swift
let container = try await LLMModelFactory.shared.loadContainer(
    from: downloader, using: tokenizerLoader, configuration: configuration,
    pipeline: group, split: [50, 30])
```

## Generating

Every rank runs the same generation, with the same input and the same parameters. The ranks
communicate in every forward pass, so a rank that stops early or skips a step stalls the
others. `estimator(parameters:)` probes only this rank's layers locally without communicating
with peers.

When `GenerateParameters/temperature` is greater than 0 and `GenerateParameters/seed` is `nil`,
`TokenIterator` shares rank 0's random seed across the group at the start of generation so every
rank samples with the same random stream. Pass an explicit `GenerateParameters/seed` for
reproducible runs across separate requests:

```swift
let parameters = GenerateParameters(maxTokens: 256, temperature: 0.7, seed: 42)
for await generation in try await container.generate(input: input, parameters: parameters) {
    if rank == 0, let chunk = generation.chunk {
        print(chunk, terminator: "")
    }
}
```

`ChatSession` coordinates cache trim limits, checkpointing, and rebuild fallbacks across ranks
so hybrid models (for example, Qwen3 models where one rank holds sliding-window layers and
another holds full-attention layers) stay in step across turns.

An application that receives requests on one rank sends each request to the other ranks
before they all generate.

## Limitations

- **Synchronous stage boundaries.** `PipelineStage/receive(like:)` and
  `PipelineStage/send(_:gather:)` evaluate on the CPU so Metal command buffers never wait on a
  peer past the GPU timeout. Because of that evaluation, `compile` and `grad` do not work across
  a pipelined forward pass, and `TokenIterator`'s `asyncEval` only overlaps the final norm,
  output head, and sampling with reading the previous token rather than overlapping across
  stages.
- **Custom samplers and heterogeneous GPUs.** If you pass a custom `LogitSampler` directly to
  `TokenIterator`, it must be deterministic across ranks. Because every rank samples from its
  own logits, GPUs of different generations can theoretically diverge on an exact floating-point
  tie.
- **Unsupported features.** LoRA adapters and training (`LoRAContainer`, `LoRATrain`) and
  speculative decoding (`SpeculativeTokenIterator`, `MTPSpeculativeTokenIterator`) throw
  `PipelineError/unsupportedOperation(_:)` on a pipelined model.

## Errors

A lost peer fails the evaluation that communicates with it, which MLX reports to its error
handler. Run the generation in `withError` to receive it as a Swift error. The ring backend
writes to sockets, so a process that should survive a lost peer ignores `SIGPIPE`, as Python
does:

```swift
signal(SIGPIPE, SIG_IGN)
```
