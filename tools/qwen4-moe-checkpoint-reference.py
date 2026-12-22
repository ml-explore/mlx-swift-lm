#!/usr/bin/env python3
"""Export reference outputs for the mlx-community Qwen4-35B-A3B-4bit checkpoint.

Runs mlx-lm's qwen4_exp model with image input (ml-explore/mlx-lm#2141, the branch that
converted the checkpoint) on the GPU over the same quantized weights the Swift tests load.
Uses about 35 GB of memory. Run it on its own, then run Qwen4MoECheckpointTests with
MLX_QWEN4_MOE_CHECKPOINT and MLX_QWEN4_MOE_REFERENCE_FILE set in the test process environment.

Use mlx 0.32.4, the mlx core mlx-swift 0.33.0 builds: with it, the Swift text model matches
this reference bit for bit through the first 7 layers of the chat prompt, and the image prompt
through all 40 layers when both sides take the same image rows. The vision tower runs in bf16
and its kernels round differently, so the image rows differ by bf16 rounding.

The gated delta recurrence takes the route of MLXLMCommon's `gatedDeltaUpdate` for this head
layout: `mx.fast.gated_delta_update` with float32 q, k and beta, where mlx-lm runs its own
kernel in the input dtype.

The 3000-token prompt is longer than `indexer_budget`, so the QSA indexer picks blocks there.
The image prompt holds a 448 x 320 synthetic image; the output keeps its pixel values, so
the Swift test can feed the model the same input as the processor check.

python tools/qwen4-moe-checkpoint-reference.py /path/to/checkpoint /tmp/qwen4-moe-reference.safetensors
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm import load
from mlx_lm.layers.recurrent import compute_g
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import layers as qwen4_layers
from mlx_lm.models.qwen4_exp.processor import Processor

REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
# The weight bytes of that revision, as its model.safetensors.index.json records them.
CHECKPOINT_SIZE = 32154633936
MLX_LM_REVISION = "9e1accb772d0"
MLX_VERSION = "0.32.4"
PREFILL_STEP = 127
DECODE_STEPS = 16
CHAT_STEPS = 48
PROMPT = "What is the capital of France? Answer in one short sentence."
IMAGE_PROMPT = "What shapes and colors are in this image? Answer in one short sentence."


def swift_gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, **_):
    """MLXLMCommon `gatedDeltaUpdate` for layouts `MLXFast.gatedDeltaUpdate` supports."""
    if mask is not None:
        raise ValueError("The reference prompts are not padded")
    beta = mx.sigmoid(b).astype(mx.float32)
    g = compute_g(A_log, a, dt_bias)
    if state is None:
        B, _, _, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    y, state = mx.fast.gated_delta_update(
        q.astype(mx.float32), k.astype(mx.float32), v, g, beta, state.astype(mx.float32))
    return y.astype(q.dtype), state


def synthetic_image():
    """A 320 x 448 RGB image: a red disc, a blue square and a green bar on light gray."""
    h, w = 320, 448
    y, x = np.mgrid[0:h, 0:w]
    image = np.full((h, w, 3), 235, dtype=np.uint8)
    image[(y - 110) ** 2 + (x - 110) ** 2 < 70**2] = (220, 30, 30)
    image[60:180, 260:380] = (30, 60, 220)
    image[240:280, 60:390] = (40, 170, 60)
    return image


def greedy(model, tokens, steps, embeddings=None):
    """Last-position logits of a prefill in `PREFILL_STEP` chunks, then `steps` greedy tokens
    and the logits after each of them."""
    cache = make_prompt_cache(model)
    for start in range(0, tokens.size, PREFILL_STEP):
        chunk = tokens[None, start : start + PREFILL_STEP]
        if embeddings is None:
            logits = model(chunk, cache=cache)
        else:
            rows = embeddings[:, start : start + PREFILL_STEP]
            logits = model(chunk, cache=cache, input_embeddings=rows)
        mx.eval(logits)
    logits = logits[:, -1].astype(mx.float32)
    prefill_logits = logits
    generated, decoded = [], []
    for _ in range(steps):
        token = mx.argmax(logits, axis=-1)
        generated.append(token.item())
        logits = model(token[None], cache=cache)[:, -1].astype(mx.float32)
        mx.eval(logits)
        decoded.append(logits)
    return prefill_logits, mx.array(generated, dtype=mx.int32), mx.concatenate(decoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if mx.__version__ != MLX_VERSION:
        raise ValueError(f"Expected mlx {MLX_VERSION}, found {mx.__version__}")
    if f"g{MLX_LM_REVISION[:9]}" not in mlx_lm.__version__:
        raise ValueError(f"Expected mlx-lm {MLX_LM_REVISION}, found {mlx_lm.__version__}")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    if index["metadata"]["total_size"] != CHECKPOINT_SIZE:
        raise ValueError(f"Expected the weights of revision {REVISION}")
    qwen4_layers.gated_delta_update = swift_gated_delta_update

    start = time.monotonic()
    model, tokenizer = load(str(args.checkpoint))
    mx.eval(model.parameters())
    print(f"load: {time.monotonic() - start:.1f}s, active={mx.get_active_memory() / 2**30:.1f} GiB")
    config = json.loads((args.checkpoint / "config.json").read_text())
    vocab = config["text_config"]["vocab_size"]

    outputs = {}
    for length in [19, 257, 3000]:
        tokens = mx.array([(i * 7 + 3) % vocab for i in range(length)], dtype=mx.int32)
        start = time.monotonic()
        logits, generated, decoded = greedy(model, tokens, DECODE_STEPS)
        outputs[f"tokens_{length}"] = tokens
        outputs[f"logits_{length}"] = logits
        outputs[f"greedy_{length}"] = generated
        outputs[f"decode_logits_{length}"] = decoded
        print(f"{length} tokens: {time.monotonic() - start:.1f}s, top1={mx.argmax(logits).item()}")

    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True, enable_thinking=False)
    tokens = mx.array(chat, dtype=mx.int32)
    logits, generated, _ = greedy(model, tokens, CHAT_STEPS)
    outputs["tokens_chat"] = tokens
    outputs["logits_chat"] = logits
    outputs["greedy_chat"] = generated
    print("chat:", repr(tokenizer.decode(generated.tolist())))

    image = synthetic_image()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>" + IMAGE_PROMPT}],
        add_generation_prompt=True, enable_thinking=False, tokenize=False)
    text, extra = Processor.from_config(config)(text, images=[image])
    tokens = mx.array(tokenizer.encode(text, add_special_tokens=False), dtype=mx.int32)
    pixels = extra["pixel_values"][0]
    embeddings = model.embed_inputs(tokens[None], pixel_values=[pixels])
    logits, generated, _ = greedy(model, tokens, CHAT_STEPS, embeddings)
    outputs["image"] = mx.array(image)
    outputs["pixels_image"] = pixels
    outputs["vision_image"] = model.model.vision_tower(pixels.astype(mx.bfloat16)).astype(mx.float32)
    outputs["tokens_image"] = tokens
    outputs["logits_image"] = logits
    outputs["greedy_image"] = generated
    print("image:", repr(tokenizer.decode(generated.tolist())))
    print(f"peak={mx.get_peak_memory() / 2**30:.1f} GiB")

    mx.save_safetensors(str(args.output), outputs, metadata={
        "checkpoint_revision": REVISION,
        "mlx_lm_revision": MLX_LM_REVISION,
        "mlx_version": MLX_VERSION,
        "gated_delta": "mx.fast.gated_delta_update, float32 q/k/beta",
        "prompt": PROMPT,
        "image_prompt": IMAGE_PROMPT,
    })


if __name__ == "__main__":
    main()
