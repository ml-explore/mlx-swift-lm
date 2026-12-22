# Using mlx-swift-lm

How to use mlx-swift-lm in your own tools and applications

## Overview

Using mlx-swift-lm to add LLM, VLM or text embedding capabilities to your own
software is straightforward:

- add a depdendency on `mlx-swift-lm`
- add a dependency on a _Downloader_ and _Tokenizer_
- adapt the API of the Downloader and Tokenizer to conform to the protocols

Then make use of the model:

```swift
import MLXLMCommon
    
let downloader: any Downloader = ...
let tokenizerLoader: any TokenizerLoader = ...

let model = try await loadModel(
    from: downloader,
    using: tokenizerLoader,
    id: "mlx-community/Qwen3-4B-4bit"
)
let session = ChatSession(model)
print(try await session.respond(to: "What are two things to see in San Francisco?"))
print(try await session.respond(to: "How about a great place to eat?"))
```

## Embedding storage

``EmbeddingStoragePolicy/backed`` keeps supported frozen input-only tables in
file-backed storage so unused rows can be reclaimed. Models declare these tables with
``InputOnlyEmbeddingsProviding``. Tensor values and precision are unchanged.
Tied output tables, custom embeddings, and unsupported formats keep normal storage.

The CPU reads the rows, because a GPU read makes the whole table resident. Each forward
pass then waits once for the CPU. On an M6 this adds about 0.17 ms to each decoded token.
``EmbeddingStoragePolicy/automatic``, the default, file-backs the tables only when the
checkpoint files are larger than `GPU.maxRecommendedWorkingSetBytes()`. Models that fit
keep normal storage and do not pay this cost.

Tables at file offsets that are a multiple of their element size map straight from the
checkpoint. Other tables are copied once per load from the checkpoint into temporary files,
which use extra disk space.
Neither way loads the whole table into memory, whatever names the model gives the checkpoint
tensors. A table that the model changes while it prepares the checkpoint is read into memory
first, with a warning.
Select ``EmbeddingStoragePolicy/resident`` to keep normal MLX storage.

> Important: Do not rewrite or truncate checkpoint files while the model is in use.
> Use ``EmbeddingStoragePolicy/resident`` if files must change in place.

MLX allocation counters include the full mapped table. Wiring all MLX buffers can keep
all its pages resident, even when the process footprint is lower.

## Downloaders and Tokenizers

There are 3 general ways to select and use concrete Downloader and Tokenizer implementations:

- implementing protocols
- using an integration package
- using [MLXHuggingFace](MLXHuggingFace) macros

If you are <doc:upgrade> from mlx-swift-lm 2.x the macros will be the
simplest way, but consider <doc:#Integration-Packages> as there are alternate
implementations that may provide features and capabilities that you want.

### Implementing Protocols

The other two methods use exactly this technique to wrap concrete 
implementations in the mlx-swift-lm protocol.  You can do this yourself
if you have custom code or simply wish to see how it works.

mlx-swift-lm requires implementation of at least the two tokenizer protocols:

- ``Downloader`` -- required if you need to download weights.  Not needed if you have local weights.
- ``Tokenizer`` -- adapt the concrete tokenizers to the mlx-swift-lm protocol.
- ``TokenizerLoader`` -- factory for ``Tokenizer`` implementations.

You can look at <doc:#Integration-Packages> implementations for examples
of how to write these -- there are only a few properties and methods
and they typically have trivial mappings to the concrete implementation.

A tokenizer can override ``Tokenizer/makeStreamingDetokenizer()`` to provide its
own incremental decoder. The default returns ``NaiveStreamingDetokenizer``.
Each call must create independent state and preserve special tokens used by tool
and reasoning parsers. Emit only stable text from `next()`; return any remaining
text from ``StreamingDetokenizer/finish()``. Generation flushes the decoder before
finishing downstream parsers, and framed protocols start a fresh decoder for each
payload. A consumer that stops early can discard the remaining state.

This example shows adapting `HuggingFace.HubClient` to the `Downloader` protocol:

```swift
import HuggingFace
import MLXLMCommon

struct HubDownloader: MLXLMCommon.Downloader {
    private let upstream: HubClient

    init(_ upstream: HubClient) {
        self.upstream = upstream
    }
    
    init() {
        self.upstream = HubClient()
    }

    public func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {                        
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw HuggingFaceDownloaderError.invalidRepositoryID(id)
        }
        let revision = revision ?? "main"

        return try await upstream.downloadSnapshot(
            of: repoID,
            revision: revision,
            matching: patterns,
            progressHandler: { @MainActor progress in
                progressHandler(progress)
            }
        )
    }                    
}

// now you can use it
let downloader = HubDownloader()
let tokenizerLoader: any TokenizerLoader = ...

let model = try await loadModel(
    from: downloader,
    using: tokenizerLoader,
    id: "mlx-community/Qwen3-4B-4bit"
)
```

### Integration Packages

Integration packages provide an adapter that encapsulates a concrete
implementation.  Adding a dependency on the adapter will transitively
add a dependency on the implementation.

So which adapter do you chose?

- `huggingface/swift-transformers`
    - this is the package that mlx-swift-lm originally integrated with

No additional integration packages are provided at this time, but feel free to
contribute one!

See <doc:#Xcode-projects> for information about how to hook it up.

### MLXHuggingFace Macros

To provide parity with mlx-swift-lm 2.x there is a built in integration with
the HuggingFace downloader and tokenizer implementations using macros.

Add these dependencies to your project (see <doc:#Xcode-projects>):

- [https://github.com/huggingface/swift-huggingface](https://github.com/huggingface/swift-huggingface)
- [https://github.com/huggingface/swift-transformers](https://github.com/huggingface/swift-transformers)

and add `HuggingFace`, `Tokenizers`, `MLXLLM`, `MLXLMCommon` and `MLXHuggingFace` as libraries that your project links.

You can use the integration like this:

```swift
import MLXLLM
import MLXLMCommon
import MLXHuggingFace

import HuggingFace
import Tokenizers

let modelConfiguration = LLMRegistry.gemma3_1B_qat_4bit

let model = try await #huggingFaceLoadModelContainer(
    configuration: modelConfiguration
)

let session = ChatSession(model)
print(try await session.respond(to: "What are two things to see in San Francisco?"))
print(try await session.respond(to: "How about a great place to eat?"))
```

or if you prefer more explicit downloader and tokenizer loading for more
control:

```swift
import HuggingFace
import Tokenizers

import MLXLLM
import MLXLMCommon
import MLXHuggingFace

let modelConfiguration = LLMRegistry.gemma3_1B_qat_4bit

let model = try await LLMModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    configuration: modelConfiguration
)

let session = ChatSession(model)
print(try await session.respond(to: "What are two things to see in San Francisco?"))
print(try await session.respond(to: "How about a great place to eat?"))
```

`#hubDownloader()` provides an integration just like what is shown in <doc:#Implementing-Protocols> and `#huggingFaceTokenizerLoader()`
provides something similar to load the tokenizers.

See <doc:upgrade> for more information on upgrading from a 2.x release.

## Xcode projects

You can read the [Xcode documentation](https://developer.apple.com/documentation/xcode/adding-package-dependencies-to-your-app).

Click on your project (the top item in the Xcode navigator) and select the **Project** (top item).  Then select **Package Dependencies** and click `+` to add a new dependency.

For all integration methods you will need to add:

- [https://github.com/ml-explore/mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm)

Beyond that, chose one of the 3 integration methods and add either the adapter packages OR the implementation packages if using macros/local implemenentation.  See <doc#Integration-Packages>.

## Package.swift / SwiftPM

In your Package.swift add a reference to mlx-swift-lm, chosing either the `main` branch or something that tracks versions:

```swift
.package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.32.3")),
```

Beyond that, chose one of the 3 integration methods and add either the adapter packages OR the implementation packages if using macros/local implemenentation.  See <doc#Integration-Packages>.

You can use the <doc:#MLXHuggingFace-Macros> like this:

```swift
.package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
.package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
```

```swift
.target(
    name: "YourTargetName",
    dependencies: [
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
        .product(name: "HuggingFace", package: "swift-huggingface"),
        .product(name: "Tokenizers", package: "swift-transformers"),
    ]),
```

## Evicting idle state

Evict a session's inference caches while keeping its conversation, instructions,
tools, and generation settings:

```swift
try await session.evict()
```

Eviction waits for current generation to finish. The next response rebuilds
context from the retained transcript, as a new session initialized with that
history would. It does not preserve exact warm-cache continuation. A session
initialized from a raw cache without a transcript throws
``ChatSessionError/noHistoryAvailable`` and keeps its cache.

Sessions owned by an actor can call `evict()`, `cacheStatus()`, and `synchronize()`
without transferring the session out of that actor. After eviction, `cacheStatus()`
reports `.planned`, with no realized cache progress. This does not mean the
conversation is empty: applications must still budget for replaying its history.
Keep active conversations and pending tool follow-ups warm when possible.

To resume a conversation warm instead, move its cache out and attach it again when
the conversation resumes. Between the two, the cache can live on disk, even across
launches:

```swift
if let promptCache = await session.cache.detach() {
    try savePromptCache(url: fileURL, snapshot: promptCache)
}

try await session.cache.attach(try loadPromptCacheSnapshot(url: fileURL))
```

A new conversation shares only the instructions and the tools with the others.
``ChatSession/PromptCache/preamble()`` copies the cache as it stood after them, so a new
session, also in a later launch, prefills only its messages:

```swift
if let preamble = await session.cache.preamble() {
    try savePromptCache(url: preambleURL, snapshot: preamble)
}

let next = ChatSession(model, instructions: instructions, tools: tools)
try await next.cache.attach(try loadPromptCacheSnapshot(url: preambleURL))
```

``ChatSession/PromptCache/turn()`` copies the cache as it stood before the reply to the last
user message. Every later prompt of the conversation starts there, so a session that holds the
conversation resumes from the copy even when its cache cannot trim, as a rotated sliding window
or a recurrent layer:

```swift
if let turn = await session.cache.turn() {
    try savePromptCache(url: conversationURL, snapshot: turn)
}

let resumed = ChatSession(model, instructions: instructions, history: history)
try await resumed.cache.attach(try loadPromptCacheSnapshot(url: conversationURL))
```

Evict cached on-demand components through their model container:

```swift
let evicted = await model.evict([.vision, .audio])
```

The returned set identifies holders that dropped their cached modules. Existing
users keep their evaluated modules, and subsequent use reloads the component.
Pending loads continue; built-in and excluded components are unchanged.
Checkpoint files must remain readable and unchanged for reloading.

``ModelContext``, `MLXEmbedders.EmbedderModelContainer` and every
`MLXVLM.MultimodalEmbedding` expose the same `evict(_:)` operation. Copies of a
``ModelContext`` share their model, so eviction applies to all of them.
Embedding eviction keeps the text model and supported modalities available.
The shared implementation comes from ``ModelComponentsProviding/evict(_:)``.
Models that declare on-demand components inherit it, including custom component
kinds. Containers and higher-level APIs delegate to it under their own isolation.
A text follow-up that reuses cached media leaves evicted encoders unloaded.
Rebuilding a retained transcript with media reloads the encoders it needs.

Neither operation clears the process-wide allocator cache. After releasing idle
state, call `Memory.clearCache()` if the application wants MLX to return unused
buffers. Other sessions, forks, retained media, and pending computations can
still own memory. Evict selectively: rebuilding a long conversation or reloading
an encoder trades memory for latency.
