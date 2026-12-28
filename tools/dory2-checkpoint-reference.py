#!/usr/bin/env python3
r"""Export FP32 reference outputs for a published Dory 2.0 MLX checkpoint.

Requires mlx-lm==0.32.2, mlx and huggingface_hub, and about 9 GB of memory for an 8-bit checkpoint.
Runs NetProjects' mlx-lm model file and tokenizer on the checkpoint's own weights. They are
downloaded at a pinned revision, and the model file's sha256 digest is checked. Download the
checkpoint separately. Tested with:

- netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit, cf2d5f1968c34d62e5359e719acfa1775aea02c5
- nativ-community/NVIDIA-Nemotron-Labs-Dory2.0-4B-8bit, df47e7c9f773b17141b7574edaac66a538b2a679

MLX_ENABLE_TF32=0 python tools/dory2-checkpoint-reference.py \
    /path/to/checkpoint /tmp/dory2-reference.safetensors
Then run Dory2CheckpointTests with MLX_DORY2_CHECKPOINT, MLX_DORY2_REFERENCE_FILE
and MLX_ENABLE_TF32=0 set in the test process environment.
"""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model, load_tokenizer

REPOSITORY = "netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit"
REVISION = "cf2d5f1968c34d62e5359e719acfa1775aea02c5"
# transformers rejects "mlp" in `layer_types`, so a config with that key can't load its tokenizer.
# This repository's config uses `block_types`.
TOKENIZER_FILES = [
    "LICENSE", "chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json"]
SHA256 = "e528b7a6567ef0efa68430bdb4950d0ce8cd8100bb73c9ea30027b454f45ff2e"
TOKENS = 256
REPLY_TOKENS = 48
PROMPT = "What is 17 times 23? Think briefly."


def load_classes(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"dory2.py: sha256 {digest}, expected {SHA256}")
    spec = importlib.util.spec_from_file_location("dory2_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model(module.Model):
        def sanitize(self, weights):
            # mlx-vlm's conversions put every name under `language_model.`.
            return super().sanitize(
                {name.removeprefix("language_model."): value for name, value in weights.items()})

    return Model, module.ModelArgs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        raise SystemExit("Set MLX_ENABLE_TF32=0 to export IEEE FP32 outputs")

    source = Path(snapshot_download(
        REPOSITORY, revision=REVISION, allow_patterns=["dory2.py", *TOKENIZER_FILES]))
    # Without "model_file", mlx-lm uses these classes and not the checkpoint's own code.
    model, _ = load_model(
        args.checkpoint, model_config={"model_file": None},
        get_model_classes=lambda config: load_classes(source / "dory2.py"))
    model.set_dtype(mx.float32)
    model.clear_loop_cache()

    tokenizer = load_tokenizer(source)
    text = tokenizer.encode((source / "LICENSE").read_text())[:TOKENS]
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True)
    text, chat = mx.array(text, dtype=mx.int32), mx.array(chat, dtype=mx.int32)
    outputs = {"tokens_text": text, "tokens_chat": chat}

    for loops in range(1, 5):
        model.set_loops(loops)
        outputs[f"logits_{loops}"] = model(text[None], cache=make_prompt_cache(model))[0]
        cache = make_prompt_cache(model)
        token = mx.argmax(model(chat[None], cache=cache)[0, -1])
        reply = []
        for _ in range(REPLY_TOKENS):
            reply.append(token.item())
            token = mx.argmax(model(token.reshape(1, 1), cache=cache)[0, -1])
        outputs[f"reply_{loops}"] = mx.array(reply, dtype=mx.int32)
        mx.eval(outputs)
        print(f"{loops} loops: {tokenizer.decode(reply)!r}")

    mx.save_safetensors(str(args.output), outputs)


if __name__ == "__main__":
    main()
