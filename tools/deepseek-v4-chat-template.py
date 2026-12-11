#!/usr/bin/env python3
"""Check the DeepSeek-V4 chat template against DeepSeek's encoder and write the Swift fixture.

Requires jinja2 and huggingface_hub. Run from the repository root:
    python3 tools/deepseek-v4-chat-template.py [--encoding-dir <local copy of encoding/>]

Reads the template from Libraries/MLXLLM/Models/DeepseekV4ChatTemplate.swift and
renders every case with Python's Jinja in the environment Hugging Face transformers
uses (trim_blocks, lstrip_blocks). Each rendering must equal what DeepSeek's own
`encode_messages` from encoding/encoding_dsv4.py (deepseek-ai/DeepSeek-V4-Flash,
pinned below by revision and sha256) returns for the same conversation. The encoder
is downloaded to a temporary directory, not vendored.

It then writes tools/deepseek-v4-chat-template.json, which
IntegrationTesting/IntegrationTestingTests/DeepseekV4ChatTemplateTests.swift renders
again through swift-transformers. The fixture's contexts and expected strings use
sorted dictionary keys: Swift dictionaries have no order, and swift-jinja sorts keys
when it reads a context, so a Swift caller always renders JSON with sorted keys. The
encoder comparison uses the contexts as written, so key order is checked there.

Known divergences from the encoder, which the cases avoid:
- developer messages render as user turns and are merged with adjacent user turns;
  the encoder renders each as its own `<｜User｜>` turn and drops earlier ones in
  thinking mode;
- system messages after the first are hoisted into the leading system prompt;
  the encoder renders them in place;
- tool results stay in message order; the encoder re-sorts them by
  `tool_call_id` to match the preceding call order;
- any `tool` message keeps earlier reasoning in thinking mode (`has_tool_calls`);
  the encoder keeps it only when tools are declared;
- Swift callers render object keys in alphabetical order (see above); the encoder
  keeps insertion order.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Libraries/MLXLLM/Models/DeepseekV4ChatTemplate.swift"
OUTPUT = ROOT / "tools/deepseek-v4-chat-template.json"
BOS = "<｜begin▁of▁sentence｜>"
REPO = "deepseek-ai/DeepSeek-V4-Flash"
REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"
ENCODER_SHA256 = "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "units": {"type": "object"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_alerts",
            "description": "Active weather alerts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOL_CONVERSATION = [
    {"role": "system", "content": "You are a weather assistant."},
    {"role": "user", "content": "Weather in Zürich for 3 days?"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "The user wants a forecast; call get_weather.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": {
                        "city": "Zürich",
                        "days": 3,
                        "units": {"temperature": "celsius", "wind": ["km/h", "m/s"]},
                    },
                },
            },
            {"type": "function", "function": {"name": "list_alerts", "arguments": {}}},
        ],
    },
    {"role": "tool", "content": '{"high": 21, "low": 12}'},
    {"role": "tool", "content": "[]"},
]

CASES = [
    {
        "name": "chat by default",
        "context": {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How are you?"},
            ],
        },
    },
    {
        "name": "thinking_mode thinking drops earlier reasoning",
        "context": {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4", "reasoning_content": "Add them."},
                {"role": "user", "content": "And 3 + 3?"},
            ],
            "thinking_mode": "thinking",
        },
    },
    {
        "name": "tool calls with thinking",
        "context": {
            "messages": TOOL_CONVERSATION,
            "tools": TOOLS,
            "thinking_mode": "thinking",
        },
    },
    {
        "name": "tool calls in chat mode",
        "context": {
            "messages": TOOL_CONVERSATION,
            "tools": TOOLS,
            "thinking_mode": "chat",
            "enable_thinking": True,
        },
    },
    {
        "name": "llama.cpp thinking flag wins",
        "context": {
            "messages": [{"role": "user", "content": "Plan a trip."}],
            "thinking": True,
            "thinking_mode": "chat",
            "reasoning_effort": "max",
        },
    },
    {
        "name": "enable_thinking false",
        "context": {
            "messages": [{"role": "user", "content": "Plan a trip."}],
            "enable_thinking": False,
        },
    },
]


def template_source():
    """The string literal's value: Swift strips the closing delimiter's indentation."""
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index('#"""\n') + len('#"""\n')
    closing = re.compile(r'\n( *)"""#').search(text, start)
    indent = closing.group(1)
    lines = text[start : closing.start()].split("\n")
    for line in lines:
        if line and not line.startswith(indent):
            raise ValueError(f"line not indented like the closing delimiter: {line!r}")
    return "\n".join(line[len(indent) :] for line in lines)


def sorted_keys(value):
    if isinstance(value, dict):
        return {key: sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [sorted_keys(item) for item in value]
    if isinstance(value, float):
        raise ValueError("floats format differently in Python and Swift")
    return value


def load_encoder(directory):
    path = directory / "encoding_dsv4.py"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != ENCODER_SHA256:
        raise SystemExit(f"{path} has sha256 {sha}, expected {ENCODER_SHA256}")
    spec = importlib.util.spec_from_file_location("encoding_dsv4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def thinking_mode(context):
    """The encoder's mode for the flags the template reads, in the template's order."""
    if "thinking" in context:
        return "thinking" if context["thinking"] else "chat"
    if "thinking_mode" in context:
        return context["thinking_mode"]
    return "thinking" if context.get("enable_thinking") else "chat"


def encode(encoder, context):
    """The conversation in the encoder's input format.

    The encoder takes tools on the system message and tool-call arguments as a
    JSON string; the template takes `tools` in the context and arguments as an object.
    """
    messages = copy.deepcopy(context["messages"])
    if context.get("tools"):
        assert messages[0]["role"] == "system", "the encoder renders tools on a system message"
        messages[0]["tools"] = context["tools"]
    for message in messages:
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.dumps(
                call["function"]["arguments"], ensure_ascii=False)
    return encoder.encode_messages(
        messages, thinking_mode=thinking_mode(context),
        reasoning_effort=context.get("reasoning_effort"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoding-dir", type=Path, help="local copy of encoding/ to use")
    directory = parser.parse_args().encoding_dir
    with TemporaryDirectory(prefix="deepseek-v4-encoding-") as download:
        if directory is None:
            from huggingface_hub import snapshot_download
            snapshot_download(REPO, revision=REVISION, allow_patterns=["encoding/*"],
                              local_dir=download)
            directory = Path(download) / "encoding"
        encoder = load_encoder(directory.resolve())

    source = template_source()
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = environment.from_string(source)

    cases = []
    for case in CASES:
        context = dict(case["context"], bos_token=BOS, add_generation_prompt=True)
        rendered = template.render(**context)
        expected = encode(encoder, case["context"])
        if rendered != expected:
            raise SystemExit(
                f"{case['name']}: the template renders\n{rendered!r}\n"
                f"but DeepSeek's encoder returns\n{expected!r}")

        swift_context = sorted_keys(context)
        cases.append({
            "name": case["name"],
            "context": swift_context,
            "expected": template.render(**swift_context),
        })

    fixture = {"template": source, "cases": cases}
    OUTPUT.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
