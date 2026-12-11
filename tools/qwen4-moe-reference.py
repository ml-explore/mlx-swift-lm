#!/usr/bin/env python3
"""Generate Swift FP32 reference values for Qwen4 MoE image prompts.

Runs mlx-lm's qwen4_exp model with image input (ml-explore/mlx-lm#2141) on the CPU in
float32. Run from the repository root with that branch installed:
    pip install "git+https://github.com/ml-explore/mlx-lm.git@9e1accb772d0"
    python tools/qwen4-moe-reference.py

Weights follow the sorted checkpoint names of the Python model, as in
Qwen4MoETests.referenceCheckpoint(); the file lists those names and shapes, so the Swift
test loads the same checkpoint through `prepareCheckpoint`. The image values are a formula
both sides compute.
"""

import json
import math
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.models import qwen4_exp
from mlx_lm.models.cache import make_prompt_cache

COMMIT = "9e1accb772d0"
OUTPUT = Path(__file__).resolve().parents[1] / "Tests/MLXLMTests/Qwen4MoEReferenceValues.swift"

# tools/qwen4-exp-reference.py's text model as Qwen4 MoE saves it, with a small vision tower.
# The indexer budget (8) is below the prompt length, so QSA picks blocks after the image.
CONFIG = {
    "model_type": "qwen4_moe",
    "image_token_id": 99,
    "video_token_id": 96,
    "vision_start_token_id": 98,
    "text_config": {
        "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 10000, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
        "num_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "hc_count": 4,
        "hc_lowrank": 16, "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
        "indexer_budget": 8, "indexer_compress_ratio": 4, "ngram_size": 3,
        "heads_per_ngram": 2, "ngram_vocab_size_base": 101, "ple_embed_dim": 128,
        "ple_layer_ids": [1, 2], "eos_token_id": [1, 2], "output_gate_type": "sigmoid",
        "rope_parameters": {
            "rope_theta": 10000000, "partial_rotary_factor": 0.5,
            "mrope_section": [11, 11, 10], "mrope_interleaved": True,
        },
    },
    "vision_config": {
        "model_type": "qwen4_moe_vision", "depth": 2, "hidden_size": 32,
        "intermediate_size": 64, "num_heads": 4, "out_hidden_size": 64,
        "num_position_embeddings": 16, "patch_size": 16, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "in_channels": 3,
    },
}

# A 64 x 96 image: a 2 x 3 grid of merged patches, six image tokens.
IMAGE_SHAPE = (3, 64, 96)
IMAGE_TOKENS = 6
TOKENS = [5, 6, 98] + [99] * IMAGE_TOKENS + [97] + [(i * 37 + 11) % 10000 for i in range(20)]
# Before the image, after it, and the decoded tokens.
POSITIONS = [1, 2, 10, 15, 20, 24, 25, 26, 27, 28, 29]
PREFILL = 25
VOCAB_SLICE = 64


def wrapped(items, indent, width=100):
    """`items` as swift-format wraps an array literal: as many per line as fit."""
    lines, line = [], ""
    for item in items:
        candidate = f"{line} {item}," if line else f"{indent}{item},"
        if len(candidate) > width:
            lines.append(line)
            candidate = f"{indent}{item},"
        line = candidate
    return lines + [line]


def weight(index, shape):
    """Exactly representable values; 1-D `.weight` tensors are norms, centred on 1."""
    count = math.prod(shape)
    values = ((mx.arange(count) * 7 + index * 13) % 97 - 48).astype(mx.float32) / 256
    return values.reshape(shape)


def image():
    count = math.prod(IMAGE_SHAPE)
    values = ((mx.arange(count) * 13) % 101 - 50).astype(mx.float32) / 64
    return values.reshape(IMAGE_SHAPE)


def main():
    mx.set_default_device(mx.cpu)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(CONFIG))
    parameters = sorted(tree_flatten(model.parameters()))
    weights = []
    for i, (name, parameter) in enumerate(parameters):
        value = weight(i, parameter.shape)
        if parameter.ndim == 1 and name.endswith(".weight"):
            value = value + 1
        weights.append((name, value))
    model.load_weights(weights)
    mx.eval(model.parameters())

    tokens = mx.array([TOKENS])
    pixels = image()
    embeddings = model.embed_inputs(tokens[0], pixel_values=[pixels])
    full = model(tokens, input_embeddings=embeddings[None])

    # Prefill in two chunks, then decode, against the full forward.
    cache = make_prompt_cache(model)
    embeddings = model.embed_inputs(tokens[0, :PREFILL], pixel_values=[pixels])
    steps = [
        model(tokens[:, :5], cache=cache, input_embeddings=embeddings[None, :5]),
        model(tokens[:, 5:PREFILL], cache=cache, input_embeddings=embeddings[None, 5:]),
    ]
    steps += [model(tokens[:, i : i + 1], cache=cache) for i in range(PREFILL, len(TOKENS))]
    error = mx.abs(mx.concatenate(steps, axis=1) - full).max().item()
    assert error < 1e-4, f"Reference cached/uncached mismatch: {error}"

    outputs = {
        "logits": full[:, POSITIONS, :VOCAB_SLICE],
        "logsumexp": mx.logsumexp(full[:, POSITIONS], axis=-1),
        "vision": model.model.vision_tower(pixels),
    }

    lines = [
        "// Generated by tools/qwen4-moe-reference.py; do not edit values by hand.",
        f"// mlx-lm {COMMIT} (ml-explore/mlx-lm#2141); MLX {mx.__version__} CPU FP32.",
        "",
        "enum Qwen4MoEReferenceValues {",
        '    static let configuration = """',
        *["        " + line for line in json.dumps(CONFIG, indent=2).splitlines()],
        '        """',
        "",
        "    /// The Python model's checkpoint names and shapes, sorted.",
        "    static let parameters: [(String, [Int])] = [",
        *[f'        ("{name}", {list(p.shape)}),' for name, p in parameters],
        "    ]",
        "",
        f"    static let imageShape = {list(IMAGE_SHAPE)}",
        "    static let tokens: [Int32] = [",
        *wrapped(TOKENS, " " * 8),
        "    ]",
        f"    static let positions = {json.dumps(POSITIONS)}",
        f"    static let prefill = {PREFILL}",
        f"    static let vocabularySlice = {VOCAB_SLICE}",
        "",
        "    static let outputs: [String: [Float]] = [",
    ]
    for name, array in sorted(outputs.items()):
        lines.append(f'        "{name}": [')
        lines += wrapped([f"{v:.9e}" for v in array.flatten().tolist()], " " * 12)
        lines.append("        ],")
    lines.extend(["    ]", "}", ""])
    OUTPUT.write_text("\n".join(lines))
    print(f"Reference cached/uncached maximum absolute error: {error:.9g}")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
