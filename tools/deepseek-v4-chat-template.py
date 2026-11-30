#!/usr/bin/env python3
"""Render DeepSeek-V4 conversations with Python's Jinja for the Swift comparison.

Requires jinja2. Run from the repository root:
    python3 tools/deepseek-v4-chat-template.py

Reads the template from Libraries/MLXLLM/Models/DeepseekV4ChatTemplate.swift and
writes tools/deepseek-v4-chat-template.json, which
IntegrationTesting/IntegrationTestingTests/DeepseekV4ChatTemplateTests.swift renders
again with swift-jinja. The environment matches the one Hugging Face transformers
renders chat templates with: trim_blocks, lstrip_blocks, and a `tojson` that is
`json.dumps(ensure_ascii=False)`. Dictionary keys are sorted because swift-jinja
sorts them when it reads a context, so the comparison checks the template, not
key order.
"""

import json
import re
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Libraries/MLXLLM/Models/DeepseekV4ChatTemplate.swift"
OUTPUT = ROOT / "tools/deepseek-v4-chat-template.json"
BOS = "<｜begin▁of▁sentence｜>"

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


def main():
    source = template_source()
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    environment.filters["from_json"] = json.loads
    template = environment.from_string(source)

    cases = []
    for case in CASES:
        context = sorted_keys(case["context"])
        context.update(bos_token=BOS, add_generation_prompt=True)
        cases.append(
            {"name": case["name"], "context": context, "expected": template.render(**context)}
        )

    fixture = {"template": source, "cases": cases}
    OUTPUT.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
