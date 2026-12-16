#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Qwen4 GGUF served by Espetero: greedy chat, the template's reasoning efforts (xhigh, high, low, off), one
tool call and one synthetic image (a red circle and a blue square; needs the mmproj). Standard library only.
Exit 0 when every check passes; each reply is printed and written to OUT/NAME.json.

  python3 tests/qwen4_gguf_smoke.py http://127.0.0.1:PORT OUT [--no-image]"""
import base64
import json
import os
import re
import struct
import sys
import time
import urllib.request
import zlib


def post(url, body, timeout=900):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    out["_seconds"] = round(time.time() - t0, 2)
    return out


def png(w=448, h=448):
    """White canvas, a red disc on the left, a blue square on the right (PNG, no PIL)."""
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if (x - 130) ** 2 + (y - 210) ** 2 <= 90 ** 2:
                row += bytes((220, 20, 20))
            elif 260 <= x <= 400 and 140 <= y <= 280:
                row += bytes((20, 40, 220))
            else:
                row += bytes((255, 255, 255))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def main():
    url, out = sys.argv[1].rstrip("/"), sys.argv[2]
    image = "--no-image" not in sys.argv
    os.makedirs(out, exist_ok=True)
    results, ok_all = {}, True

    def run(name, body, check):
        nonlocal ok_all
        body = {"temperature": 0, "max_tokens": 1024, **body}
        try:
            r = post(url, body)
        except Exception as e:  # noqa: BLE001 (any failure is a failed check)
            r = {"error": repr(e)}
        msg = (r.get("choices") or [{}])[0].get("message", {})
        text = msg.get("content") or ""
        reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
        ok = bool(check(text, reason, msg)) if "error" not in r else False
        ok_all &= ok
        results[name] = {"ok": ok, "usage": r.get("usage"), "seconds": r.get("_seconds"), "content": text,
                         "reasoning_chars": len(reason), "tool_calls": msg.get("tool_calls"), "error": r.get("error")}
        with open(os.path.join(out, name + ".json"), "w") as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {r.get('_seconds')} s, usage {r.get('usage')}, reasoning "
              f"{len(reason)} chars\n    {text.strip()[:300]!r}" + (f"\n    tool_calls {msg.get('tool_calls')}"
                                                                     if msg.get("tool_calls") else ""), flush=True)

    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
    run("chat_greedy", {"messages": [{"role": "user", "content": "Name the capital of France and of Japan, in one "
                                      "short sentence."}], "chat_template_kwargs": {"enable_thinking": False}},
        lambda t, r, m: re.search(r"Paris", t) and re.search(r"Tokyo", t))
    for eff in ("xhigh", "high", "low"):
        run(f"effort_{eff}", {"messages": q, "reasoning_effort": eff, "max_tokens": 4096},
            lambda t, r, m: "391" in t and r and "</think>" not in t)
    run("effort_off", {"messages": q, "chat_template_kwargs": {"enable_thinking": False}},
        lambda t, r, m: "391" in t and not r and "</think>" not in t)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    run("tool_call", {"messages": [{"role": "user", "content": "What's the weather like in Madrid right now?"}],
                      "tools": tools, "chat_template_kwargs": {"enable_thinking": False}},
        lambda t, r, m: any(c.get("function", {}).get("name") == "get_weather" and
                            "madrid" in c.get("function", {}).get("arguments", "").lower()
                            for c in (m.get("tool_calls") or [])))
    if image:
        uri = "data:image/png;base64," + base64.b64encode(png()).decode()
        run("image", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": "Which geometric shapes are in this image, and what colour is each? One sentence."}]}],
            "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False}},
            lambda t, r, m: re.search(r"red", t, re.I) and re.search(r"circle|disc|disk", t, re.I) and
            re.search(r"blue", t, re.I) and re.search(r"square", t, re.I))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("smoke", "ok" if ok_all else "FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
