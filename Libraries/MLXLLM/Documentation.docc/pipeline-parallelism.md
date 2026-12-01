# Pipeline Parallelism

Run a model that is too large for one machine across the processes of a distributed group.

## Overview

Pipeline parallelism splits a model's layers into contiguous ranges, one per process of an
`MLXDistributed.Group`. It follows `pipeline(group)` and `sharded_load` in Python mlx-lm:

- Every rank holds the token embedding, the final norm and the output head, and a range of the
  layers. The last rank runs the first layers and rank 0 runs the last ones.
- In each forward pass rank `r` receives the hidden states from rank `r + 1`, runs its layers
  and sends the result to rank `r - 1`. Every rank then receives the output of rank 0, so every
  rank computes the same logits.
- Each rank downloads and reads only the weight files that hold its layers, the embedding, the
  norm and the head.

Llama and Mistral, Qwen2, Qwen3 and Qwen3 MoE models support it. Other models conform to
`PipelineParallelModel` to add it.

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
others. The same holds for anything else that runs a forward pass, such as
`estimator(parameters:)` on a loaded part. For sampling, set the same `GenerateParameters/seed` on every rank so that all ranks
sample the same tokens:

```swift
let parameters = GenerateParameters(maxTokens: 256, temperature: 0.7, seed: 42)
for await generation in try await container.generate(input: input, parameters: parameters) {
    if rank == 0, let chunk = generation.chunk {
        print(chunk, terminator: "")
    }
}
```

An application that receives requests on one rank sends each request to the other ranks
before they all generate.

## Errors

A lost peer fails the evaluation that communicates with it, which MLX reports to its error
handler. Run the generation in `withError` to receive it as a Swift error. The ring backend
writes to sockets, so a process that should survive a lost peer ignores `SIGPIPE`, as Python
does:

```swift
signal(SIGPIPE, SIG_IGN)
```
