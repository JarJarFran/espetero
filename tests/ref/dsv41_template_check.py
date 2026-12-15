#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""DeepSeek-V4.1 GGUF chat template against DeepSeek's encoding/encoding.py (docs/deepseek_v41.md §10): each
golden case of encoding/tests (system prompt, tools, tool results, reasoning effort, both thinking modes) through a
running `espetero serve` of the GGUF (POST /apply-template, the chat route's prompt decoded) and through
encoding.py's encode_case. Prompts must be identical.

    python3 -I tests/ref/dsv41_template_check.py --port 18431 --encoding SNAPSHOT/encoding
"""
import argparse
import glob
import json
import os
import sys
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18431)
    ap.add_argument("--encoding", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.encoding)
    import encoding as enc  # DeepSeek's reference (pure python)

    bad = 0
    files = sorted(glob.glob(os.path.join(a.encoding, "tests", "test_input_*.json")))
    for f in files:
        raw = json.load(open(f))
        raws = raw if isinstance(raw, list) and raw and "messages" in raw[0] else [raw]
        for ci, (case, r) in enumerate(zip(enc.load_cases(f), raws)):
            msgs = r["messages"] if isinstance(r, dict) else r
            odd = sorted({m["role"] for m in msgs} - {"system", "user", "assistant", "tool", "developer"})
            urls = [b for m in msgs if isinstance(m.get("content"), list) for b in m["content"]
                    if isinstance(b, dict) and b.get("type") == "image_url" and not str(b["image_url"].get("url", "")).startswith("data:")]
            if odd or urls:  # outside the OpenAI API (DeepSeek's own roles, image files by path): not a template question
                print(f"{os.path.basename(f)}[{ci}]: skipped ({'roles ' + ', '.join(odd) if odd else 'images by URL'})")
                continue
            for tm in ("chat", "thinking"):
                if case.get("thinking_mode") and case["thinking_mode"] != tm:
                    continue
                c = dict(case, thinking_mode=tm)
                want, _ = enc.encode_case(c, thinking_mode=tm)
                body = {"messages": r["messages"] if isinstance(r, dict) else r,
                        "chat_template_kwargs": {"thinking_mode": tm}}
                if isinstance(r, dict) and r.get("tools"):
                    body["tools"] = r["tools"]
                if case.get("reasoning_effort") is not None:
                    body["chat_template_kwargs"]["reasoning_effort"] = case["reasoning_effort"]
                    body["reasoning_effort"] = case["reasoning_effort"]
                req = urllib.request.Request(f"http://127.0.0.1:{a.port}/apply-template", json.dumps(body).encode(),
                                             {"content-type": "application/json"})
                try:
                    got = json.load(urllib.request.urlopen(req))["prompt"]
                except urllib.error.HTTPError as e:
                    got = f"HTTP {e.code}: {e.read().decode()[:300]}"
                name = f"{os.path.basename(f)}[{ci}] {tm}"
                if got == want:
                    print(f"{name}: identical ({len(want)} chars)")
                    continue
                bad += 1
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                print(f"{name}: DIFFERENT at {i}: espetero {got[max(0, i - 60):i + 80]!r}\n{'':>{len(name) + 2}}encoding.py {want[max(0, i - 60):i + 80]!r}")
    print("FAIL" if bad else "OK")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
