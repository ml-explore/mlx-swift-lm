#!/usr/bin/env python3
"""Generate Swift FP32 reference values for ModernBertTests from transformers' ModernBERT.

Requires torch and transformers==5.17.0.
Run from the repository root: python tools/modernbert-reference.py
Runs on the CPU in float32 with eager attention. Weights are generated in sorted
parameter-name order, as in ModernBertTests.deterministicWeights(for:).
"""

import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers
from safetensors import safe_open
from transformers import AutoConfig, ModernBertConfig, ModernBertForMaskedLM, ModernBertModel

OUTPUT = Path(__file__).resolve().parents[1] / "Tests/MLXLMTests/ModernBertReferenceValues.swift"

BASE = {
    "vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 4,
    "num_attention_heads": 2, "max_position_embeddings": 64, "local_attention": 8,
    "global_attn_every_n_layers": 3, "norm_eps": 1e-5, "norm_bias": False,
    "attention_bias": False, "mlp_bias": False, "pad_token_id": 0, "bos_token_id": 1,
    "cls_token_id": 1, "eos_token_id": 2, "sep_token_id": 2, "classifier_pooling": "cls",
}
# tiny-silu: a transformers 4 config.json with the Granite 97M's activation and RoPE bases,
# keys without prefix. tiny-gelu: the config.json transformers 5 writes for a
# ModernBertForMaskedLM, with ModernBERT-base's activation. Its RoPE bases are not the defaults,
# so the parity test also fails if Swift stops reading `rope_parameters`.
SILU = {
    "model_type": "modernbert", "architectures": ["ModernBertModel"], **BASE,
    "hidden_activation": "silu", "global_rope_theta": 150000.0, "local_rope_theta": 160000.0,
}
GELU = {
    **BASE, "hidden_activation": "gelu", "global_rope_theta": 80000.0,
    "local_rope_theta": 20000.0, "architectures": ["ModernBertForMaskedLM"],
}


def text(length, offset):
    return [1] + [3 + (offset + 7 * i) % 61 for i in range(length - 2)] + [2]


# "long" is wider than the local window (4 + 1 + 4 tokens). The batch is right-padded.
INPUTS = {
    "long": [text(16, 0)],
    "short": [text(5, 20)],
    "batch": [text(16, 40), text(9, 11) + [0] * 7],
}


def float_literal(value):
    """The shortest decimal that reads back as the same float32."""
    for digits in range(6, 10):
        literal = f"{value:.{digits}g}"
        if struct.pack("<f", float(literal)) == struct.pack("<f", value):
            return literal
    raise AssertionError(value)


def deterministic_weights(model):
    with torch.no_grad():
        for i, (name, parameter) in enumerate(sorted(model.named_parameters())):
            values = (torch.arange(parameter.numel()).reshape(parameter.shape) + i * 3) % 17
            parameter.copy_((values.float() - 8) / 32)
            if parameter.ndim == 1:
                assert name.endswith("norm.weight"), name
                parameter.add_(1)
    return [name for name, _ in sorted(model.named_parameters())]


def states(model, ids, mask):
    """Embedding output, every layer, the final norm and the normalized CLS vector."""
    outputs, masks, hooks = {}, {}, []

    def keep(name):
        def hook(_module, _args, result):
            outputs[name] = (result[0] if isinstance(result, tuple) else result).detach()
        return hook

    def grab(index):
        def hook(_module, _args, kwargs):
            masks[index] = kwargs.get("attention_mask")
        return hook

    hooks.append(model.embeddings.register_forward_hook(keep("emb")))
    for index, layer in enumerate(model.layers):
        hooks.append(layer.register_forward_hook(keep(f"layer.{index:02d}")))
        hooks.append(layer.attn.register_forward_pre_hook(grab(index), with_kwargs=True))
    hooks.append(model.final_norm.register_forward_hook(keep("final")))
    with torch.no_grad():
        last = model(input_ids=ids, attention_mask=mask).last_hidden_state
    for handle in hooks:
        handle.remove()
    assert torch.equal(last, outputs["final"])
    outputs["cls"] = torch.nn.functional.normalize(last[:, 0], dim=-1)

    # Each layer saw the window rule the Swift tests check: |i - j| <= local_attention / 2
    # on local layers, every real key on global ones.
    config = model.config
    position = torch.arange(ids.shape[1])
    band = (position[:, None] - position[None, :]).abs() <= config.local_attention // 2
    for index, received in masks.items():
        is_global = config.layer_types[index] == "full_attention"
        expected = mask.bool()[:, None, None, :] & (band | is_global)[None, None]
        if received is None:
            allowed = torch.ones_like(expected)
        elif received.dtype == torch.bool:
            allowed = received
        else:
            allowed = received > torch.finfo(received.dtype).min / 2
        assert torch.equal(allowed.expand_as(expected), expected), f"layer {index} mask"
    return outputs


def encoder(config):
    config._attn_implementation = "eager"
    model = ModernBertModel(config).float().eval()
    assert model.config._attn_implementation == "eager"
    return model


def main():
    torch.set_num_threads(4)
    assert transformers.__version__ == "5.17.0", transformers.__version__
    configurations, references, head_shapes, names = {}, {}, {}, None
    with TemporaryDirectory(prefix="modernbert-reference-") as directory:
        silu = Path(directory) / "tiny-silu"
        silu.mkdir()
        (silu / "config.json").write_text(json.dumps(SILU, indent=2))
        gelu = Path(directory) / "tiny-gelu"
        ModernBertForMaskedLM(ModernBertConfig(**GELU)).save_pretrained(gelu)
        with safe_open(gelu / "model.safetensors", "pt") as checkpoint:
            for key in sorted(checkpoint.keys()):
                if not key.startswith("model."):
                    head_shapes[key] = list(checkpoint.get_slice(key).get_shape())

        for name, path in [("tiny-silu", silu), ("tiny-gelu", gelu)]:
            configurations[name] = (path / "config.json").read_text()
            saved = json.loads(configurations[name])
            if name == "tiny-gelu":
                assert "layer_types" in saved and "rope_parameters" in saved, sorted(saved)
            config = AutoConfig.from_pretrained(path)
            assert config.layer_types == [
                "full_attention", "sliding_attention", "sliding_attention", "full_attention"
            ]
            model = encoder(config)
            model_names = deterministic_weights(model)
            assert names in (None, model_names)
            names = model_names
            for case, rows in INPUTS.items():
                ids = torch.tensor(rows)
                mask = (ids != 0).long()
                result = states(model, ids, mask)
                kept = result if case == "long" else {k: result[k] for k in ["final", "cls"]}
                for state, tensor in kept.items():
                    # Padded positions differ by implementation and are not compared.
                    if state != "cls":
                        tensor = tensor * mask[..., None]
                    references[f"{name}.{case}.{state}"] = tensor

            # Each row of the padded batch matches the same row run alone.
            ids = torch.tensor(INPUTS["batch"])
            batch = states(model, ids, (ids != 0).long())["final"]
            for row in range(ids.shape[0]):
                length = int((ids[row] != 0).sum())
                single_ids = ids[row:row + 1, :length]
                single = states(model, single_ids, torch.ones_like(single_ids))["final"]
                error = (batch[row, :length] - single[0]).norm() / single[0].norm()
                assert error <= 1e-5, f"{name} row {row}: {error}"

    lines = [
        "// Generated by tools/modernbert-reference.py; do not edit values by hand.",
        f"// transformers {transformers.__version__}, torch {torch.__version__.split('+')[0]};"
        " CPU FP32, eager attention.",
        "",
        "enum ModernBertReferenceValues {",
        "    /// The `config.json` of each tiny checkpoint.",
        "    static let configurations: [String: String] = [",
    ]
    for name, config_json in configurations.items():
        lines.append(f'        "{name}": """')
        lines.extend("        " + line for line in config_json.strip().splitlines())
        lines.append('        """,')
    lines += [
        "    ]",
        "",
        "    /// The encoder parameters, in the order the weights are generated.",
        "    static let parameterNames = [",
        *[f'        "{name}",' for name in names],
        "    ]",
        "",
        "    /// The masked-LM head that tiny-gelu's checkpoint holds next to the encoder.",
        "    static let maskedLMHeadShapes: [String: [Int]] = [",
        *[f'        "{key}": {shape},' for key, shape in head_shapes.items()],
        "    ]",
        "",
        "    /// Token ids; 0 is padding.",
        "    static let inputs: [String: [[Int32]]] = [",
    ]
    for case, rows in INPUTS.items():
        # swift-format drops the trailing comma of a one-element array.
        comma = "," if len(rows) > 1 else ""
        row_lines = [f"            {row}{comma}" for row in rows]
        lines += [f'        "{case}": [', *row_lines, "        ],"]
    lines += [
        "    ]",
        "",
        "    /// Row-major float32 states, keyed by checkpoint, input and state. Padded positions",
        "    /// are zero.",
        "    static let states: [String: [Float]] = [",
    ]
    for key, tensor in references.items():
        lines.append(f'        "{key}": [')
        line = "           "
        for literal in map(float_literal, tensor.flatten().tolist()):
            if len(line) + len(literal) + 2 > 100:
                lines.append(line)
                line = "           "
            line += f" {literal},"
        lines += [line, "        ],"]
    lines += ["    ]", "}", ""]
    OUTPUT.write_text("\n".join(lines))
    count = sum(tensor.numel() for tensor in references.values())
    print(f"Wrote {OUTPUT} ({count} reference values)")


if __name__ == "__main__":
    main()
