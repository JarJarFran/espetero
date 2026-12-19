#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Reference renderings of Muse Glimmer 1.5's chat template and their token ids, for
tests/muse_glimmer_tok_check.cpp.

    python3 -I tools/dev/muse_glimmer_render.py RELEASE_DIR OUT.json

Renders chat_template.jinja as transformers' apply_chat_template does (jinja2's
ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks, the generation tag, tojson without
ASCII escapes, raise_exception, strftime_now; bos_token from tokenizer_config.json) and encodes
each rendering with the tokenizers package (tokenizer.json, add_special_tokens=False). Needs
jinja2 and tokenizers.
"""
import datetime
import json
import os
import sys

from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class Generation(Extension):  # transformers' AssistantTracker without the tracking
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def raise_exception(msg):
    raise ValueError(msg)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "Search", "description": "Web search.",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}

CASES = [
    {"name": "user", "messages": [{"role": "user", "content": "Hola, ¿qué tal? Cuéntame algo de Málaga."}],
     "agp": True, "kwargs": {}},
    {"name": "system_low", "messages": [{"role": "system", "content": "Answer briefly. Reasoning effort: low."},
                                         {"role": "user", "content": "2+2?"}],
     "agp": True, "kwargs": {"reasoning_effort": "low"}},
    {"name": "effort_medium", "messages": [{"role": "user", "content": "Why is the sky blue?"}],
     "agp": True, "kwargs": {"reasoning_effort": "medium"}},
    {"name": "escape", "messages": [{"role": "user", "content": "Write <|eot|> and <image> literally\r\nthen stop."}],
     "agp": True, "kwargs": {"reasoning_effort": "high"}},
    {"name": "image", "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "¿Qué hay en la foto?"}]}],
     "agp": True, "kwargs": {}},
    {"name": "tools_turns", "tools": [WEATHER, SEARCH],
     "messages": [{"role": "user", "content": "What's the weather in Málaga for 3 days?"},
                  {"role": "assistant", "reasoning_content": "I should call get_weather.", "content": "Let me check.",
                   "tool_calls": [{"id": "call_1", "type": "function",
                                   "function": {"name": "get_weather", "arguments": {"city": "Málaga", "days": 3}}}]},
                  {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21, \"sky\": \"sunny\"}"},
                  {"role": "assistant", "reasoning_content": "Sunny, 21.", "content": "Sunny and 21 °C."},
                  {"role": "user", "content": "And search for beaches."}],
     "agp": True, "kwargs": {"reasoning_effort": "low"}},
    {"name": "parallel_calls", "tools": [WEATHER],
     "messages": [{"role": "user", "content": "Weather in Paris and Rome?"},
                  {"role": "assistant", "content": "",
                   "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                                  {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome", "days": [1, 2], "x": None, "y": True}}}]},
                  {"role": "tool", "tool_call_id": "a", "content": "rain"},
                  {"role": "tool", "name": "get_weather", "content": "sun"}],
     "agp": True, "kwargs": {}},
    {"name": "schema", "messages": [{"role": "user", "content": "Give me a city."}],
     "agp": True, "kwargs": {"response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": {
         "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}}},
    {"name": "no_gen_prompt", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
     "agp": False, "kwargs": {}},
]


def main():
    d, out = sys.argv[1], sys.argv[2]
    src = open(os.path.join(d, "chat_template.jinja")).read()
    tc = json.load(open(os.path.join(d, "tokenizer_config.json")))
    bos = tc.get("bos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    t = env.from_string(src)
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    res = []
    for c in CASES:
        kw = dict(c["kwargs"])
        kw.setdefault("current_date", "2026-12-19")
        text = t.render(messages=c["messages"], tools=c.get("tools"), documents=None, add_generation_prompt=c["agp"],
                        bos_token=bos, **kw)
        ids = tok.encode(text, add_special_tokens=False).ids
        res.append({**c, "kwargs": kw, "text": text, "ids": ids})
        print(f"{c['name']}: {len(text)} chars, {len(ids)} ids")
    # Plain encodings (no template): the pre-tokenizer on varied text.
    plain = ["Hello world", "  leading spaces and trailing  ", "CamelCaseWord HTTPServer don't I'LL",
             "números 1234567 y 3.14159", "日本語のテキスト、中文文本。", "emoji 🙂👍🏽 and symbols ->=> /path/to\n\n\tnext",
             "def f(x):\n    return x**2  # comment\r\n", "Ñandú ÁÉÍÓÚ ü ß ﬁ", "á combining", "<|eot|> as text"]
    pe = [{"text": s, "ids": tok.encode(s, add_special_tokens=False).ids} for s in plain]
    json.dump({"cases": res, "plain": pe}, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
