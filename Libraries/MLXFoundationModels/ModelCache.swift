// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

// MARK: - Constraint Cache Kind

/// Selects which xgrammar constructor a cached template was compiled
/// with. Used by the constraint cache so a JSON-schema source and a
/// structural-tag source can never alias even if their text collides.
enum ConstraintKind {
    case json
    case structuralTag
}

// MARK: - Tokenizer Bias Cache Entry

/// Tokenizer-derived logit biases, cached per model. Both arrays are pure
/// functions of the tokenizer, so they are identical for a model's lifetime.
/// `@unchecked Sendable`: every field is `let` and read-only after construction
/// (the arrays are only *added* to logits in `GuidedGenerationLoop`, never
/// mutated), and the entry is shared across actors via `ModelCache` — the same
/// pattern as `GrammarTokenizer`/`GrammarConstraint` in `XGrammarBridge.swift`.
final class TokenizerBias: @unchecked Sendable {
    let closing: MLXArray
    let whitespace: MLXArray
    let whitespaceTokenIDs: Set<Int>

    init(closing: MLXArray, whitespace: MLXArray, whitespaceTokenIDs: Set<Int>) {
        self.closing = closing
        self.whitespace = whitespace
        self.whitespaceTokenIDs = whitespaceTokenIDs
    }
}

// MARK: - Model Cache Actor

/// Thread-safe model cache using Swift actor isolation.
/// Prevents race conditions when multiple concurrent requests try to load the model.
/// Supports caching multiple models by their identifiers.
actor ModelCache {
    /// Class wrapper around `Task` so actor-reentrancy supersession guards can
    /// use `===` identity comparison. `Task` is a value type; a wrapper lets us
    /// detect whether `evictAll()` replaced a loading entry mid-flight.
    private final class LoadTask {
        let task: Task<ModelContainer, Error>
        init(_ task: Task<ModelContainer, Error>) { self.task = task }
    }

    private var containers: [String: ModelContainer] = [:]
    private var loadingTasks: [String: LoadTask] = [:]
    /// In-flight loads tagged as a warmup of an already-present model, which
    /// must NOT surface as `.downloading` (there is no user-facing download).
    /// A subset of `loadingTasks`' keys. See `load` and `isDownloading`.
    private var suppressedLoadIDs: Set<String> = []
    private var grammarTokenizers: [String: GrammarTokenizer] = [:]
    /// Compiled grammars keyed by model, kind, fast-forward setting, stop tokens and source.
    /// Each request takes a fresh matcher over one instead of recompiling.
    private var constraintTemplates: [String: GrammarConstraint] = [:]
    /// Template keys from least to most recently used.
    private var constraintTemplateOrder: [String] = []
    /// Default for `maxConstraintTemplates`.
    static let defaultMaxConstraintTemplates = 8
    /// Upper bound on cached templates across all models. Each cached grammar
    /// holds memory that grows with the model's vocabulary and the grammar's
    /// size. Set through `setMaxConstraintTemplates(_:)`.
    private var maxConstraintTemplates = ModelCache.defaultMaxConstraintTemplates
    /// Number of grammars compiled so far. Test seam for the template cache.
    private(set) var constraintCompilationCount = 0
    /// Cached per-model logit biases (closing + whitespace). Pure functions of
    /// the tokenizer, so computed once per model and reused across requests.
    private var tokenizerBiases: [String: TokenizerBias] = [:]
    /// Most recent load error per model. Cleared on a subsequent successful
    /// load. Surfaced through `MLXLanguageModel.availability` so callers can
    /// distinguish "never tried" from "tried and failed".
    private var lastErrors: [String: any Error] = [:]

    /// Gets the cached model container for the given model ID, loading it if necessary.
    /// Concurrent callers for the same model will share the same loading task, preventing duplicate loads.
    ///
    /// The `loader` closure carries the transport types (downloader, tokenizer
    /// loader). Keeping them out of the cache means the cache itself stays
    /// agnostic of how a container is acquired -- first caller wins; later
    /// callers reuse the cached container regardless of which loader they
    /// brought along.
    ///
    /// The loader must honor cancellation while it is suspended: `evictAll()` and
    /// `remove(modelID:)` cancel the registered load task, and a loader that
    /// ignores cancellation keeps running and keeps its awaiter waiting.
    func load(
        modelID: String,
        suppressDownloadingState: Bool = false,
        loader: @Sendable @escaping () async throws -> ModelContainer
    ) async throws -> ModelContainer {
        if let cached = containers[modelID] {
            return cached
        }

        if let existingLoadTask = loadingTasks[modelID] {
            // Coalesced onto an in-flight load: the first caller's
            // classification (downloading vs. suppressed) stands — we do not
            // re-tag. This collision is benign because the suppress decision is
            // conditioned on disk-presence: a warmup and a genuine download for
            // a not-yet-present model both classify as downloading, so they
            // agree; when the model IS present, `availability` resolves to
            // `.available` regardless of the in-flight load.
            return try await existingLoadTask.task.value
        }

        let loadTask = LoadTask(
            Task<ModelContainer, Error> {
                try await loader()
            })
        loadingTasks[modelID] = loadTask
        // Tag a warmup-of-an-already-present model out of the `.downloading`
        // signal (computed by the caller as warmup AND modelExistsOnDisk()).
        if suppressDownloadingState {
            suppressedLoadIDs.insert(modelID)
        }

        do {
            let loaded = try await loadTask.task.value
            // Supersession guard: `evict()`/`evictAll()` may have removed this
            // load while it was suspended (actor reentrancy). If we are no longer
            // the registered task, hand the awaiter its container but do NOT
            // re-populate the cache — ARC frees the weights when the awaiter
            // releases it.
            guard loadingTasks[modelID] === loadTask else { return loaded }
            containers[modelID] = loaded
            loadingTasks[modelID] = nil
            suppressedLoadIDs.remove(modelID)
            lastErrors[modelID] = nil
            return loaded
        } catch {
            // Same guard on the failure path: a superseded load must not re-add a
            // stale lastErrors entry for a model nobody holds.
            if loadingTasks[modelID] === loadTask {
                loadingTasks[modelID] = nil
                suppressedLoadIDs.remove(modelID)
                lastErrors[modelID] = error
            }
            throw error
        }
    }

    /// Whether a *genuine download* is in flight for the given model: a load
    /// task is running and it was not tagged as a warmup of an already-present
    /// model. Drives `availability`'s `.downloading` state, so a background
    /// warmup of an already-downloaded model does not spuriously report
    /// `.downloading`. (A warmup that triggers a real fetch is not tagged and
    /// does report here.)
    func isDownloading(modelID: String) -> Bool {
        loadingTasks[modelID] != nil && !suppressedLoadIDs.contains(modelID)
    }

    /// The most recent load error for the given model, if a previous attempt
    /// failed and no successful load has happened since.
    func lastError(modelID: String) -> (any Error)? {
        lastErrors[modelID]
    }

    /// Gets or creates the cached GrammarTokenizer for a model, declaring the loop's stop tokens.
    /// An entry with other stop tokens is rebuilt, and the model's compiled grammars are dropped.
    func makeGrammarTokenizer(
        modelID: String,
        tokenizer: any Tokenizer,
        configuration: ModelConfiguration
    ) throws -> GrammarTokenizer {
        let eosTokenId = Int32(tokenizer.eosTokenId ?? 0)
        let stopTokenIDs = GuidedGenerationLoop.stopTokenIDs(
            tokenizer: tokenizer, configuration: configuration
        ).sorted()
        if let cached = grammarTokenizers[modelID] {
            let declared = GrammarTokenizer.declaredStopTokenIDs(
                eosTokenId: eosTokenId, stopTokenIds: stopTokenIDs, vocabSize: cached.vocabSize)
            if cached.stopTokenIDs == declared {
                return cached
            }
            constraintTemplates = constraintTemplates.filter { !$0.key.hasPrefix("\(modelID):") }
            constraintTemplateOrder.removeAll { $0.hasPrefix("\(modelID):") }
        }
        let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
        let grammarTokenizer = try GrammarTokenizer(
            vocab: vocabulary.vocab,
            vocabType: vocabulary.vocabType,
            eosTokenId: eosTokenId,
            stopTokenIds: stopTokenIDs
        )
        grammarTokenizers[modelID] = grammarTokenizer
        return grammarTokenizer
    }

    /// Whether an `GrammarTokenizer` is already cached for the given model.
    /// Used by `MLXLanguageModel.hasCachedGrammarTokenizer` so tests can assert
    /// that `warmUp()` pre-created it (a genuine cache hit) rather than only
    /// that a later guided respond happens to succeed.
    func hasCachedGrammarTokenizer(modelID: String) -> Bool {
        grammarTokenizers[modelID] != nil
    }

    /// Gets or creates the cached tokenizer-derived logit biases for a model.
    func makeTokenizerBias(
        modelID: String,
        tokenizer: any Tokenizer
    ) -> TokenizerBias {
        if let cached = tokenizerBiases[modelID] {
            return cached
        }
        let closing = ClosingTokenBias.compute(
            tokenizer: tokenizer,
            eosTokenId: tokenizer.eosTokenId
        )
        let (whitespace, whitespaceTokenIDs) = WhitespaceTokenBias.compute(
            tokenizer: tokenizer
        )
        let bias = TokenizerBias(
            closing: closing,
            whitespace: whitespace,
            whitespaceTokenIDs: whitespaceTokenIDs
        )
        tokenizerBiases[modelID] = bias
        return bias
    }

    /// Gets a constraint at the grammar's initial state, compiling and caching
    /// the grammar on first use.
    ///
    /// Compiling a grammar takes ~5-20ms; a new matcher over a compiled grammar
    /// takes ~0.1ms. The template itself is never handed out, so it never
    /// advances. The cache keeps the `maxConstraintTemplates` most recently
    /// used templates and drops the rest. The key includes the tokenizer's
    /// stop tokens, because a compiled grammar keeps them.
    ///
    /// - Throws: `GrammarError.invalidJSONSchema` for an invalid JSON schema, or
    ///   `GrammarError.constraintCompilationFailed` if compiling the grammar or
    ///   creating a matcher fails.
    func makeConstraint(
        modelID: String,
        kind: ConstraintKind,
        source: String,
        tokenizer: GrammarTokenizer,
        hostTokenizer: any Tokenizer,
        fastForward: Bool
    ) throws -> GrammarConstraint {
        let cacheKey =
            "\(modelID):\(kind):\(fastForward):\(tokenizer.stopTokenIDs):\(source)"
        if let template = constraintTemplates[cacheKey] {
            markConstraintTemplateUsed(cacheKey)
            return try template.freshMatcher()
        }
        let template: GrammarConstraint
        switch kind {
        case .json:
            template = try GrammarConstraint(
                tokenizer: tokenizer,
                jsonSchema: source,
                fastForward: fastForward,
                hostTokenizer: hostTokenizer
            )
        case .structuralTag:
            template = try GrammarConstraint(
                tokenizer: tokenizer,
                structuralTag: source,
                fastForward: fastForward,
                hostTokenizer: hostTokenizer
            )
        }
        constraintCompilationCount += 1
        constraintTemplates[cacheKey] = template
        markConstraintTemplateUsed(cacheKey)
        trimConstraintTemplates()
        return try template.freshMatcher()
    }

    private func markConstraintTemplateUsed(_ cacheKey: String) {
        constraintTemplateOrder.removeAll { $0 == cacheKey }
        constraintTemplateOrder.append(cacheKey)
    }

    /// Sets the template limit, dropping least recently used templates over it.
    func setMaxConstraintTemplates(_ count: Int) {
        maxConstraintTemplates = count
        trimConstraintTemplates()
    }

    private func trimConstraintTemplates() {
        while constraintTemplateOrder.count > maxConstraintTemplates {
            constraintTemplates.removeValue(forKey: constraintTemplateOrder.removeFirst())
        }
    }

    /// Number of cached constraint templates for the model. Test seam.
    func cachedConstraintTemplateCount(modelID: String) -> Int {
        constraintTemplates.keys.filter { $0.hasPrefix("\(modelID):") }.count
    }

    /// Evicts all cached state: model containers, tokenizers, constraint
    /// templates, and per-model tokenizer biases. Cancels every registered load
    /// task, as `remove(modelID:)` does for a single model. No GPU-stream
    /// synchronization is required — in-flight callers retain their own
    /// `ModelContainer` and free it via ARC on completion.
    func evictAll() {
        containers.removeAll()
        for loadTask in loadingTasks.values {
            loadTask.task.cancel()
        }
        loadingTasks.removeAll()
        suppressedLoadIDs.removeAll()
        grammarTokenizers.removeAll()
        constraintTemplates.removeAll()
        constraintTemplateOrder.removeAll()
        tokenizerBiases.removeAll()
        lastErrors.removeAll()
    }

    /// Evicts a single model's state across every per-model cache: its container,
    /// xgrammar tokenizer, all compiled constraint templates, tokenizer bias,
    /// last load error, the suppressed-download tag, and any in-flight load
    /// registration.
    ///
    /// Cancels an in-flight load and drops its registration. A loader that honors
    /// cancellation stops early. The load-completion guard in `load()` is
    /// what prevents any superseded load from re-populating after removal.
    func remove(modelID: String) {
        // `loadingTasks` holds a `LoadTask` box; cancel the wrapped `Task`.
        loadingTasks[modelID]?.task.cancel()
        loadingTasks.removeValue(forKey: modelID)
        suppressedLoadIDs.remove(modelID)
        containers.removeValue(forKey: modelID)
        grammarTokenizers.removeValue(forKey: modelID)
        constraintTemplates = constraintTemplates.filter {
            !$0.key.hasPrefix("\(modelID):")
        }
        constraintTemplateOrder.removeAll { $0.hasPrefix("\(modelID):") }
        tokenizerBiases.removeValue(forKey: modelID)
        lastErrors.removeValue(forKey: modelID)
    }
}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration
