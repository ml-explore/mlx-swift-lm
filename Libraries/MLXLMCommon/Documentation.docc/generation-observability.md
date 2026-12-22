# Observing token log probabilities

Compose a token handler to observe generation without changing ordinary text or tool-call events.

## Cached chat sessions

Observe a ``ChatSession`` response while retaining its transcript and KV cache.
The `observe` method accepts a ``GenerationTransformer`` that configures
this request and wraps a fresh text/tool handler for every generation pass:

```swift
let session = ChatSession(modelContainer)
for try await event in session.observe(to: "Explain gravity.", using: .logProbabilities(topCount: 5)) {
    if let generation = event.generation, let text = generation.chunk {
        print(text, terminator: "")
    }
    if let values = event.logProbabilities {
        print(values.chosen.token, values.chosen.logProbability)
    }
}
```

`topCount` is the number of top candidates; `0` reports only the chosen token.
``LogProbabilityGenerationTransformer`` configures a copy of the session's
parameters. This applies to the entire request, including automatic tool restarts,
without changing `generateParameters`, later calls, or forks.

## Model or processed log probabilities

By default the values normalize the logits after the logit processors and before
temperature and sampler filters, as Python MLX-LM does. A repetition or presence
penalty therefore changes them: a token the reply already used looks less likely
than the model thinks it is. Set `source` to ``LogProbabilitySource/model`` to
report the model's logits before any processor:

```swift
let stream = session.observe(
    to: "When was the Eiffel Tower built?",
    using: .logProbabilities(topCount: 5, source: .model))
```

The sampled tokens stay the same. Use ``LogProbabilitySource/model`` to measure
the model's confidence, and ``LogProbabilitySource/processed`` to see the
distribution the sampler draws from before temperature. Without a processor the
two are identical.

## Layer logits

Set `layers` to see how the prediction forms through the network:

```swift
let stream = session.observe(
    to: "When was the Eiffel Tower built?",
    using: .logProbabilities(topCount: 5, source: .model, layers: true))
```

The chosen token and each top candidate then carry
``GenerateTokenLogProbability/layerLogits``: the logit the token gets when the
final norm and the vocabulary projection read the hidden state after each layer
(the "logit lens"). The last value is the model's logit for the token, before any
processor. The hidden states come from the decode step itself, so there is no second
forward pass, and the sampled tokens stay the same.

Compare candidates at the same layer. The values are not normalized over the
vocabulary, so a candidate that leads the others is not always the token the layer
ranks first. Early layers do not write in the space the final norm expects, and their
values are often noise.

``TokenIterator`` reports the layers of Llama, Qwen3 and Qwen3.5 models. For other
models, pipeline stages and speculative iterators, `layerLogits` is `nil`. It is also
`nil` for the first token of a model that scores it in its own prefill, as the vision
Qwen3.5 does. Qwen3.5 normally compiles several layers together. It decodes layer by
layer while they are observed, so the flag costs more there.

## Custom transformers

A transformer's ``GenerationTransformer/configure(_:)`` enables the computation
its handler needs. Its ``GenerationTransformer/makeHandler(wrapping:)`` creates
fresh decoding state for each pass. The output can be any
``GenerationProviding`` type, including custom events unrelated to probabilities.
Observation-only events return `nil` from ``GenerationProviding/generation``.
``TextGenerationTransformer`` passes through the standard handler and parameters.

Wrap the supplied ``TextToolTokenLoopHandler`` and forward each base event exactly
once, in order. Preserve its stop-token properties,
``TokenLoopHandler/canEndForSteering``, dispositions, final output, and completion
metadata. ``GenerationProviding/init(generation:)`` wraps events the session emits
itself, such as steering outcomes. The session uses those events to update its transcript
and cache and dispatch tools. Automatically dispatched tool-call events are
consumed by the session; other transformed events reach the caller unchanged.
Cached-prompt counts are attached before the transformer sees completion events.

Probability events precede the token's decoded events. They include reasoning and
tool syntax and omit excluded stop tokens and unused lookahead. A completion
event ends each pass before automatic tool dispatch starts the next pass, so
observations can be grouped without a separate callback channel.

The ordinary `streamDetails` overload, `respond`, and `streamResponse` retain their
output and handler through the text transformer. Leave `GenerateParameters.logProbabilities` as `nil` when
unused to avoid probability computation and readback.

Speculative decoding reports the same values. The verifier scores every proposal in
one forward pass, and each emitted token is sampled from its own row of those logits,
so a token's values come from the main model, never from the drafter. Rejected
proposals report nothing.

## Overview

``Generation`` and ``TokenGeneration`` keep their existing cases. For token-level
observations, wrap a ``TextToolTokenLoopHandler`` or ``RawTokenLoopHandler`` in
``LogProbabilityTokenLoopHandler`` and pass it to ``generateLoopTask(promptTokenCount:modelConfiguration:tokenizer:iterator:wiredMemoryTicket:includeStopToken:handler:)``.

Enable computation with ``GenerateParameters/logProbabilities`` when constructing
a token iterator: ``TokenIterator``, ``SpeculativeTokenIterator``, or
``MTPSpeculativeTokenIterator``. `nil` disables reporting, `0` reports the selected token,
and a positive value also reports that many top candidates.
``GenerateParameters/logProbabilitySource`` selects the logits they describe. The ordinary
`generate` and `generateTokens` streams do not emit probability events.

```swift
let input = try await modelContainer.prepare(input: UserInput(prompt: "Explain gravity."))
let parameters = GenerateParameters(maxTokens: 128, logProbabilities: 5)

let (events, task) = try await modelContainer.perform(nonSendable: input) { context, input in
    let iterator = try TokenIterator(
        input: input, model: context.model, parameters: parameters)
    let handler = LogProbabilityTokenLoopHandler(
        TextToolTokenLoopHandler(
            tokenizer: context.tokenizer,
            stopStrings: context.configuration.effectiveStopStrings,
            format: context.configuration.toolCallFormat ?? .json))
    return generateLoopTask(
        promptTokenCount: input.text.tokens.size,
        modelConfiguration: context.configuration,
        tokenizer: context.tokenizer, iterator: iterator, handler: handler)
}

for await event in events {
    switch event {
    case .generation(let generation):
        if let text = generation.chunk { print(text, terminator: "") }
    case .probability(let values):
        print(values.chosen.token, values.chosen.logProbability)
    }
}
await task.value
```

Probability events follow individual tokens, including tokens used by reasoning
and tool-call parsers. Text chunks may span multiple tokens. Excluded stop tokens
do not produce probability events. The wrapper preserves the base handler's
stop policy, final output, and completion metadata.

A handler receives each token's values as ``DeferredTokenLogProbabilities``, which
stay on the GPU until the handler calls ``DeferredTokenLogProbabilities/materialize()``.
Only handlers that read them, such as ``LogProbabilityTokenLoopHandler``, pay for the
GPU-to-host copy.

Log probabilities normalize logits after processors and before temperature or
sampling filters, matching Python MLX-LM. They describe the processed token
distribution, rather than confidence that an answer is correct. Top candidates
can include the selected token.

``GenerateTokenLogProbabilities/entropy`` reports the entropy of that distribution
over the whole vocabulary, in nats. The top candidates alone cannot give it: the
probability outside them can spread over many tokens. Masked tokens add nothing.

Reporting adds normalization where the sampler does not already need it, an entropy
reduction, and candidate extraction to each decode step. Keep it disabled when unused.
Speculative iterators normalize the rows a round emits in one batch, after
acceptance, and skip rejected proposals.

``GenerateCompletionInfo`` also reports ``GenerateCompletionInfo/evictedTokenCount``.
Its ``GenerateCompletionInfo/reasoningTokenCount`` and
``GenerateCompletionInfo/answerTokenCount`` are available when a thinking budget
was configured. These counts do not expose internal layer activations.
