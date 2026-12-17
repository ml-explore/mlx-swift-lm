// Copyright © 2026 Apple Inc.

// The template is ported from llama.cpp's models/templates/deepseek-ai-DeepSeek-V4.jinja
// (https://github.com/ggml-org/llama.cpp, commit db503b89fd11c25da678f22c029c3872f8ce1509;
// the file last changed in 0ef6e55edb306fcbcf73e6f1f41923cccb9cf7f8), which follows
// DeepSeek's encoding/encoding_dsv4.py. One change: it also reads DeepSeek's string
// `thinking_mode` ("thinking" / "chat"), which ReasoningConfig.deepseekV4 passes; llama.cpp's
// `thinking` and `enable_thinking` still work and `thinking` wins.
//
// llama.cpp is distributed under the MIT License:
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

/// The chat template DeepSeek-V4 uses unless the caller passes one.
///
/// The official checkpoint ships no Jinja template and the mlx-community
/// conversions ship one without tools. This one renders tools, DSML tool calls,
/// tool results and reasoning. `tools/deepseek-v4-chat-template.py` renders the
/// same conversations with Python's Jinja for the IntegrationTesting comparison.
///
/// JSON (tool schemas, `response_format` and non-string tool-call arguments) is
/// written by the template's own `dsv4_json` macro, not by `tojson`, so every
/// swift-jinja that swift-transformers 1.3 or later accepts renders the same
/// text. swift-jinja before 2.5.0 implements `tojson` with `JSONEncoder`, which
/// writes `{"a":1}` instead of Python's `{"a": 1}` and escapes non-ASCII text,
/// and swift-transformers 1.3.0 through 1.3.5 can resolve to those versions.
/// The macro writes `json.dumps(value, ensure_ascii=False)` for the values chat
/// requests carry: strings, integers, booleans, `null`, arrays and objects.
/// Strings escape the quote, backslash, newline, carriage return and tab; other
/// control characters are written as they are, and floats print as each
/// engine's `str`.
///
/// A tool call's `function.arguments` must be an object, as `Chat.Message`
/// renders it (`argumentsObject`), not a JSON string.
public enum DeepseekV4ChatTemplate {
    public static let jinja = #"""
        {%- macro dsv4_json(value) -%}
          {%- if value is none -%}
            {{- 'null' -}}
          {%- elif value is boolean -%}
            {%- if value -%}
              {{- 'true' -}}
            {%- else -%}
              {{- 'false' -}}
            {%- endif -%}
          {%- elif value is string -%}
            {{- '"' + (value | replace('\\', '\\\\') | replace('"', '\\"') | replace('\n', '\\n') | replace('\r', '\\r') | replace('\t', '\\t')) + '"' -}}
          {%- elif value is mapping -%}
            {{- '{' -}}
            {%- for key, item in value.items() -%}
              {{- dsv4_json(key) + ': ' + dsv4_json(item) -}}
              {%- if not loop.last -%}
                {{- ', ' -}}
              {%- endif -%}
            {%- endfor -%}
            {{- '}' -}}
          {%- elif value is iterable -%}
            {{- '[' -}}
            {%- for item in value -%}
              {{- dsv4_json(item) -}}
              {%- if not loop.last -%}
                {{- ', ' -}}
              {%- endif -%}
            {%- endfor -%}
            {{- ']' -}}
          {%- else -%}
            {{- value -}}
          {%- endif -%}
        {%- endmacro -%}
        {%- if not add_generation_prompt is defined -%}
          {%- set add_generation_prompt = false -%}
        {%- endif -%}
        {%- if not thinking is defined -%}
          {%- if thinking_mode is defined -%}
            {%- set thinking = thinking_mode == 'thinking' -%}
          {%- elif enable_thinking is defined -%}
            {%- set thinking = enable_thinking -%}
          {%- else -%}
            {%- set thinking = false -%}
          {%- endif -%}
        {%- endif -%}
        {%- if not drop_thinking is defined -%}
          {%- set drop_thinking = true -%}
        {%- endif -%}
        {%- set dsml_token = '｜DSML｜' -%}
        {%- set thinking_start_token = '<think>' -%}
        {%- set thinking_end_token = '</think>' -%}
        {%- set reasoning_effort_max = 'Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n' -%}
        {%- set response_format_template = '## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n' -%}
        {%- set has_tools = false -%}
        {%- set tools_header = '## Tools\n\nYou have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<' + dsml_token + 'tool_calls>" block like the following:\n\n<' + dsml_token + 'tool_calls>\n<' + dsml_token + 'invoke name="$TOOL_NAME">\n<' + dsml_token + 'parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</' + dsml_token + 'parameter>\n...\n</' + dsml_token + 'invoke>\n<' + dsml_token + 'invoke name="$TOOL_NAME2">\n...\n</' + dsml_token + 'invoke>\n</' + dsml_token + 'tool_calls>\n\nString parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\nIf thinking_mode is enabled (triggered by ' + thinking_start_token + '), you MUST output your complete reasoning inside ' + thinking_start_token + '...' + thinking_end_token + ' BEFORE any tool calls or final response.\n\nOtherwise, output directly after ' + thinking_end_token + ' with tool calls or final response.\n\n### Available Tool Schemas\n\n' -%}
        {%- set tools_footer = '\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n' -%}
        {%- set ns = namespace(system_prompt='', is_first_sp=true, has_tool_calls=false) -%}
        {%- for message in messages -%}
          {%- if message['role'] == 'system' -%}
            {%- if ns.is_first_sp -%}
              {%- set ns.system_prompt = ns.system_prompt + (message['content'] or '') -%}
              {%- set ns.is_first_sp = false -%}
            {%- else -%}
              {%- set ns.system_prompt = ns.system_prompt + '\n\n' + (message['content'] or '') -%}
            {%- endif -%}
          {%- endif -%}
        {%- endfor -%}
        {%- if tools is defined and tools -%}
          {%- set has_tools = true -%}
          {%- set ts = namespace(schemas='') -%}
          {%- for tool in tools -%}
            {%- if tool['type'] == 'function' -%}
              {%- set ts.schemas = ts.schemas + dsv4_json(tool['function']) + '\n' -%}
            {%- endif -%}
          {%- endfor -%}
          {%- if ns.system_prompt -%}
            {%- set ns.system_prompt = ns.system_prompt + '\n\n' + tools_header + ts.schemas + tools_footer -%}
          {%- else -%}
            {%- set ns.system_prompt = tools_header + ts.schemas + tools_footer -%}
          {%- endif -%}
        {%- endif -%}
        {%- if response_format is defined -%}
          {%- if ns.system_prompt -%}
            {%- set ns.system_prompt = ns.system_prompt + '\n\n' -%}
          {%- endif -%}
          {%- set ns.system_prompt = ns.system_prompt + response_format_template + dsv4_json(response_format) -%}
        {%- endif -%}
        {{- bos_token -}}
        {%- if messages and thinking and reasoning_effort is defined and reasoning_effort == 'max' -%}
          {{- reasoning_effort_max -}}
        {%- endif -%}
        {{- ns.system_prompt -}}
        {%- set last_user_idx = namespace(value=-1) -%}
        {%- for message in messages -%}
          {%- if message['role'] == 'user' or message['role'] == 'developer' or message['role'] == 'tool' -%}
            {%- set last_user_idx.value = loop.index0 -%}
          {%- endif -%}
        {%- endfor -%}
        {%- set state = namespace(in_user=false) -%}
        {%- for message in messages -%}
          {%- if message['role'] == 'tool' -%}
            {%- set ns.has_tool_calls = true -%}
          {%- endif -%}
        {%- endfor -%}
        {%- for message in messages -%}
          {%- if message['role'] == 'user' or message['role'] == 'developer' -%}
            {%- if state.in_user -%}
              {{- '\n\n' -}}
            {%- else -%}
              {{- '<｜User｜>' -}}
              {%- set state.in_user = true -%}
            {%- endif -%}
            {{- message['content'] or '' -}}
          {%- elif message['role'] == 'tool' -%}
            {%- if state.in_user -%}
              {{- '\n\n' -}}
            {%- else -%}
              {{- '<｜User｜>' -}}
              {%- set state.in_user = true -%}
            {%- endif -%}
            {{- '<tool_result>' + (message['content'] or '') + '</tool_result>' -}}
          {%- elif message['role'] == 'assistant' -%}
            {%- set state.in_user = false -%}
            {{- '<｜Assistant｜>' -}}
            {%- set is_after_last_user = loop.index0 > last_user_idx.value -%}
            {%- set keep_reasoning = thinking and ((not drop_thinking) or has_tools or is_after_last_user or ns.has_tool_calls) -%}
            {%- if keep_reasoning -%}
              {{- thinking_start_token -}}
              {%- if message['reasoning_content'] is defined and message['reasoning_content'] -%}
                {{- message['reasoning_content'] -}}
              {%- endif -%}
              {{- thinking_end_token -}}
            {%- else -%}
              {{- thinking_end_token -}}
            {%- endif -%}
            {%- if message['content'] is defined and message['content'] -%}
              {{- message['content'] -}}
            {%- endif -%}
            {%- if message['tool_calls'] -%}
              {{- '\n\n<' + dsml_token + 'tool_calls>\n' -}}
              {%- for tool in message['tool_calls'] -%}
                {%- set func = tool['function'] -%}
                {{- '<' + dsml_token + 'invoke name="' + func['name'] + '">\n' -}}
                {%- set args = func['arguments'] -%}
                {%- for key, val in args.items() -%}
                  {%- if val is string -%}
                    {{- '<' + dsml_token + 'parameter name="' + key + '" string="true">' + val + '</' + dsml_token + 'parameter>\n' -}}
                  {%- else -%}
                    {{- '<' + dsml_token + 'parameter name="' + key + '" string="false">' + dsv4_json(val) + '</' + dsml_token + 'parameter>\n' -}}
                  {%- endif -%}
                {%- endfor -%}
                {%- if not args -%}
                  {{- '\n' -}}
                {%- endif -%}
                {{- '</' + dsml_token + 'invoke>\n' -}}
              {%- endfor -%}
              {{- '</' + dsml_token + 'tool_calls>' -}}
            {%- endif -%}
            {{- '<｜end▁of▁sentence｜>' -}}
          {%- endif -%}
        {%- endfor -%}
        {%- if add_generation_prompt -%}
          {{- '<｜Assistant｜>' -}}
          {%- if thinking -%}
            {{- thinking_start_token -}}
          {%- else -%}
            {{- thinking_end_token -}}
          {%- endif -%}
        {%- endif -%}
        """#
}
