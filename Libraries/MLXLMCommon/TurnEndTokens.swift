// Copyright © 2026 Apple Inc.

/// The tokens that end a reply in a model type's chat format, for checkpoints whose
/// EOS ids do not name them.
///
/// Gemma 1 to 3n end a turn with `<end_of_turn>` and the Phi 3 chat format with
/// `<|end|>`, while `eos_token_id` in `config.json` often names only the end of the
/// sequence. When `generation_config.json` does not list the turn end token either, a
/// reply goes on into the following turns.
package func turnEndTokens(forModelType modelType: String) -> Set<String> {
    switch modelType {
    case "gemma", "gemma2", "gemma3", "gemma3_text", "gemma3n": ["<end_of_turn>"]
    case "phi3": ["<|end|>"]
    default: []
    }
}
