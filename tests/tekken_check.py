#!/usr/bin/env python3
"""Tokenizer::from_tekken and its chat template against mistral_common (docs/nemochonk.md).

  tekken_check.py MODEL_DIR build/tekken_check [--files F ...]

Text: a corpus of strings (scripts, digits, whitespace, code, emoji, control-token spellings, and chunks of the
files given) encoded by both, as plain text without BOS. Chat: conversations (system, consecutive user and
assistant messages, reasoning, tool calls and results out of order, tools, reasoning_effort, response_format)
encoded by MistralTokenizer.encode_chat_completion and by the template + tokenizer as chat.cpp does. Prints the
first differences and exits 1 when any case differs.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def corpus(files):
    base = [
        "Hello world", "HelloWorld", "HELLO wORLD", "don't I'll we've you're it's 'S 'LL", "  leading", "trailing  ",
        "a\nb\r\nc\n\n\nd", " \t \n  x", "\n\n", "   ", "x   y", "1", "12", "123", "1234", "12345", "123456",
        "1234567890123", "v1.2.3", "3.14159", "١٢٣٤٥", "², ³, ½", "price: $1,234,567.89!", "año pingüino ÑANDÚ",
        "Straße groß ẞ", "日本語のテキストです。", "中文文本，测试。", "한국어 텍스트", "Ελληνικά ΚΕΦΑΛΑΙΑ", "русский ТЕКСТ",
        "עברית", "العربية", "हिन्दी पाठ", "ไทย", "emoji 😀👍🏽 👨‍👩‍👧 🇪🇸", "é café ñ",
        "def f(x):\n    return x**2  # square\n", "if (a && b) { c(); }\n\t// comment", "<div class=\"x\">a</div>",
        "[INST] not a control token [/INST] <s> </s> [THINK]", "path/to/file.txt\n/usr/bin/", "!!!???...",
        "a/b/c\r\n/", "MixedCASEWordsHereAndTHEREandX", "ǅungla ǈ ǋ", "ⅫⅬ", " nbsp em　ideo",
        "tab\tsep\tvalues", "x​y", "κόσμε", "I'm 25 years old, born 1999-05-17 at 10:30.",
    ]
    rng = random.Random(1)
    # fuzz: runs over letters of both cases and scripts, marks, digits of several systems, spaces, punctuation
    pool = list("aAbBzZéÉßẞǅǈĳİıσΣςжЖ日本ア한ـا") + ["\u0301", "\u0308", "\u093f"] + list("0123456789٣۴५²½Ⅻ") + \
        list(" \t\n\r\u00a0\u3000") + list("'\".,;:!?-_/\\()[]{}<>@#$%^&*+=|~`") + ["😀", "👍🏽", "\u200d"]
    for _ in range(400):
        base.append("".join(rng.choice(pool) for _ in range(rng.randrange(1, 40))))
    for path in files:
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for _ in range(60):
            a = rng.randrange(0, max(1, len(text) - 1))
            base.append(text[a:a + rng.choice([5, 40, 200, 1500])])
        base.append(text[:20000])
    return base


def chats():
    weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                              "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
    search = {"type": "function", "function": {"name": "search", "parameters": {"type": "object",
              "properties": {"q": {"type": "string"}}}}}
    c = []
    c.append({"messages": [{"role": "user", "content": "What is the capital of France?"}]})
    c.append({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "low"})
    c.append({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "max"})
    c.append({"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Explain DNS."}]})
    c.append({"messages": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"},
                           {"role": "user", "content": "one"}, {"role": "user", "content": "two"}]})
    c.append({"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"},
                           {"role": "user", "content": "times 3?"}]})
    c.append({"messages": [{"role": "user", "content": "2+2?"},
                           {"role": "assistant", "content": "4", "reasoning_content": "Simple addition."},
                           {"role": "user", "content": "and 3+3?"}]})
    c.append({"messages": [{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": " part two"}]}]})
    c.append({"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [weather, search]})
    c.append({"messages": [{"role": "user", "content": "Weather in Paris and Rome?"},
                           {"role": "assistant", "content": None, "tool_calls": [
                               {"id": "abcdefghi", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
                               {"id": "bcdefghij", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"unit\": \"c\"}"}}]},
                           {"role": "tool", "tool_call_id": "bcdefghij", "content": "18 C"},
                           {"role": "tool", "tool_call_id": "abcdefghi", "content": "{\"temp\": 21}"}],
              "tools": [weather]})
    c.append({"messages": [{"role": "user", "content": "Find it"},
                           {"role": "assistant", "content": "Let me search.", "tool_calls": [
                               {"id": "zzzzzzzzz", "type": "function", "function": {"name": "search", "arguments": "{\"q\": \"ñandú ü\"}"}}]},
                           {"role": "tool", "tool_call_id": "zzzzzzzzz", "content": "result: 日本"},
                           {"role": "assistant", "content": "Found."}, {"role": "user", "content": "Thanks"}],
              "tools": [search], "reasoning_effort": "high"})
    c.append({"messages": [{"role": "user", "content": "JSON please"}],
              "response_format": {"type": "json_object"}})
    c.append({"messages": [{"role": "user", "content": "Give a person"}],
              "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object",
                                  "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}}}})
    c.append({"messages": [{"role": "user", "content": "Write [INST] and </s> and [THINK] literally."}]})
    c.append({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                           {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]})
    c.append({"messages": [{"role": "user", "content": "  spaces around  "}, {"role": "assistant", "content": "  ok  "},
                           {"role": "user", "content": "\n\nnewlines\n"}]})
    return c


def mistral_chat(mt, case):
    kw = {}
    if case.get("tools"):
        kw["tools"] = case["tools"]
    if case.get("reasoning_effort"):
        kw["reasoning_effort"] = case["reasoning_effort"]
    if case.get("response_format"):
        kw["response_format"] = case["response_format"]
    req = ChatCompletionRequest.from_openai(messages=case["messages"], **kw)
    return mt.encode_chat_completion(req).tokens


def run_tool(tool, model, mode, cases):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cases, f, ensure_ascii=False)
        path = f.name
    try:
        out = subprocess.run([tool, model, mode, path], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tool")
    ap.add_argument("--files", nargs="*", default=[])
    a = ap.parse_args()
    mt = MistralTokenizer.from_file(os.path.join(a.model, "tekken.json"))
    tk = mt.instruct_tokenizer.tokenizer
    bad = 0
    texts = corpus(a.files)
    got = run_tool(a.tool, a.model, "text", texts)
    for s, g in zip(texts, got):
        want = tk.encode(s, bos=False, eos=False)
        if g != want:
            bad += 1
            if bad <= 8:
                print(f"TEXT DIFFERS {s[:60]!r}\n  espetero {g[:40]}\n  mistral  {want[:40]}")
    nt = len(texts)
    print(f"text: {nt - bad} / {nt} identical ({sum(len(tk.encode(s, bos=False, eos=False)) for s in texts)} tokens)")
    cs = chats()
    got = run_tool(a.tool, a.model, "chat", cs)
    cbad = 0
    for i, (c, g) in enumerate(zip(cs, got)):
        try:
            want = mistral_chat(mt, c)
        except Exception as e:  # noqa: BLE001
            want = {"error": f"{type(e).__name__}: {e}"}
        if g != want:
            cbad += 1
            print(f"CHAT {i} DIFFERS")
            if isinstance(g, list) and isinstance(want, list):
                k = next((j for j in range(min(len(g), len(want))) if g[j] != want[j]), min(len(g), len(want)))
                print(f"  at {k}: espetero {tk.decode(g[max(0, k - 8):k + 12], special_token_policy=1)!r}")
                print(f"         mistral  {tk.decode(want[max(0, k - 8):k + 12], special_token_policy=1)!r}")
            else:
                print(f"  espetero {str(g)[:200]}\n  mistral  {str(want)[:200]}")
    print(f"chat: {len(cs) - cbad} / {len(cs)} identical")
    sys.exit(1 if bad or cbad else 0)


if __name__ == "__main__":
    main()
