#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""MiniCPM5-15B-A2.5B chat prompts as transformers tokenizes them, for tests/minicpm_test.cpp.

    python3 tests/ref/minicpm5_ref.py MODEL_DIR tests/ref/minicpm5_prompt_ids.json

MODEL_DIR holds the model's tokenizer.json, tokenizer_config.json and chat_template.jinja
(openbmb/MiniCPM5-15B-A2.5B; its tokenizer class is PreTrainedTokenizerFast, no remote code).
Each case: the messages, tools and template arguments, and the ids of
apply_chat_template(..., tokenize=True), which renders the template and encodes the text with
add_special_tokens=False (the template writes the BOS token itself). The conversations hold no
added-token text of their own: transformers reads added tokens in the request's text too, which
Espetero does not (chat.cpp reads it as plain text).
"""
import json
import sys

from transformers import PreTrainedTokenizerFast

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city, in °C — or °F on request.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. Zürich"},
        "days": {"type": "integer"}, "units": {"type": "string", "enum": ["C", "F"]}},
        "required": ["city"]}}}
TRIP = {"type": "function", "function": {
    "name": "book_trip", "description": "Book a trip (日本語 ok).",
    "parameters": {"type": "object", "properties": {
        "origin": {"type": "object", "properties": {"name": {"type": "string"}}},
        "budget": {"type": "number"}, "flex": {"type": "boolean"}, "legs": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"}, "zip": {"type": "string"}}}}}


def cases():
    out = []

    def add(name, messages, tools=None, agp=True, **kwargs):
        out.append({"name": name, "messages": messages, "tools": tools, "agp": agp, "kwargs": kwargs})

    u = lambda c: {"role": "user", "content": c}
    s = lambda c: {"role": "system", "content": c}
    a = lambda c, **k: dict({"role": "assistant", "content": c}, **k)
    t = lambda c: {"role": "tool", "content": c}
    call = lambda name, args, cid: {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}

    add("user", [u("Hello")])
    add("user_no_think", [u("Hello")], enable_thinking=False)
    add("user_think_true", [u("Hello")], enable_thinking=True)
    add("system_user", [s("You are a helpful assistant."), u("What is 2+2?")])
    add("text_mix", [u("Prices: 1234567 and 3.14159, 2026-12-12; 日本語のテキスト 😀👍🏽 «quotes» \t tab  \n\n  spaced 42\n")])
    add("code", [u("```python\ndef f(x):\n    return x**2  # 100\n```\nExplain   it.")])
    add("multi_turn_plain", [u("Hi"), a("Hello! How can I help?"), u("Tell me a joke.")])
    add("multi_turn_think_in_content",
        [u("Hi"), a("<think>\nThe user greets.\n</think>\n\nHello there."), u("And again?")])
    add("multi_turn_reasoning_content", [u("Hi"), a("Hello.", reasoning_content="Greeting back."), u("Why?")])
    add("multi_turn_no_think", [u("Hi"), a("Hello."), u("Bye")], enable_thinking=False)
    add("ends_assistant", [u("Hi"), a("Hello.")], agp=False)
    add("tools_user", [u("Weather in Oslo?")], [WEATHER])
    add("tools_system_user", [s("Be brief."), u("Weather in Oslo?")], [WEATHER, TRIP])
    add("tools_def_sep", [s("You are a helper.\n<tool_def_sep>\nAnswer in Spanish."), u("¿Tiempo en Oslo?")], [WEATHER])
    add("tool_round", [
        u("Weather in Oslo and Lyon, then book."),
        a("", reasoning_content="Two lookups.", tool_calls=[
            call("get_weather", {"city": "Oslo", "days": 2}, "c1"),
            call("get_weather", {"city": "Lyon", "units": "C"}, "c2")]),
        t('{"temp": -3}'), t("12 degrees"),
        a("Checking prices.", tool_calls=[call("book_trip", {
            "origin": {"name": "A<B"}, "budget": 1500.5, "flex": False, "legs": ["OSL", "LYS"],
            "note": "line 1\nline 2 & more", "zip": "007"}, "c3")]),
        t([{"type": "text", "text": "booked"}]),
        u("Thanks! Anything else?"),
    ], [WEATHER, TRIP])
    add("tool_multi_step", [
        u("Weather in Oslo?"),
        a("", reasoning_content="Call the tool.", tool_calls=[call("get_weather", {"city": "Oslo"}, "c1")]),
        t("cold, -3"),
    ], [WEATHER])
    add("tool_multi_step_no_think", [
        u("Weather in Oslo?"),
        a("", tool_calls=[call("get_weather", {"city": "Oslo"}, "c1")]),
        t("cold"),
    ], [WEATHER], enable_thinking=False)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tok = PreTrainedTokenizerFast.from_pretrained(sys.argv[1])
    out = []
    for c in cases():
        kw = dict(c["kwargs"])
        text = tok.apply_chat_template(c["messages"], tools=c["tools"], add_generation_prompt=c["agp"], tokenize=False, **kw)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        direct = tok.apply_chat_template(c["messages"], tools=c["tools"], add_generation_prompt=c["agp"], tokenize=True,
                                         return_dict=False, **kw)
        if list(direct) != ids:
            sys.exit("%s: apply_chat_template(tokenize=True) differs from encode(add_special_tokens=False)" % c["name"])
        if ids.count(tok.bos_token_id) != 1 or ids[0] != tok.bos_token_id:
            sys.exit("%s: expected exactly one BOS, first" % c["name"])
        out.append(dict(c, ids=ids))
    with open(sys.argv[2], "w") as f:
        f.write('{"cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in out))
        f.write("\n]}\n")
    print("%d cases, %d ids -> %s" % (len(out), sum(len(c["ids"]) for c in out), sys.argv[2]))


if __name__ == "__main__":
    main()
