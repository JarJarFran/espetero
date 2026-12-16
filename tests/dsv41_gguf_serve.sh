#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# DeepSeek-V4.1 GGUF through `espetero serve` (docs/deepseek_v41.md §10): the server loads the model with the
# tokenizer and chat template embedded in the GGUF, then answers a chat request, a thinking request, a tool call
# (DSML) and, with MMPROJ set, an image. Prints each reply. Run it inside a GPU job:
#
#   gputurn -s --mem 8 -- tests/dsv41_gguf_serve.sh MODEL.gguf [PORT]
#   MMPROJ=mmproj.gguf IMAGES="carrots.png corn.png" gputurn -s ... tests/dsv41_gguf_serve.sh MODEL.gguf
#   ENCODING=SNAPSHOT/encoding ...: the template checked against DeepSeek's encoding.py first (ref/dsv41_template_check.py)
#
# With the synthetic model (tests/ref/dsv41_gguf_fake.py --tokenizer --template) the replies are noise: the check
# is that every request is answered (HTTP 200), not what it says. MAX_TOKENS (default 24) per reply.
set -u
MODEL=${1:?usage: dsv41_gguf_serve.sh MODEL.gguf [PORT]}
PORT=${2:-18431}
MAX=${MAX_TOKENS:-24}
BIN=${ESPETERO:-$(cd "$(dirname "$0")/.." && pwd)/build/espetero}
LOG=$(mktemp -t dsv41serve)
EXTRA=()
[ -n "${MMPROJ:-}" ] && EXTRA+=(--mmproj "$MMPROJ")
if [ -n "${ENCODING:-}" ]; then  # llama-server mode: its /apply-template shows the rendered prompts
  "$BIN" llama-server -m "$MODEL" --port "$PORT" -c 16384 -np 2 ${EXTRA[@]+"${EXTRA[@]}"} >"$LOG" 2>&1 &
else
  "$BIN" serve --model "$MODEL" --port "$PORT" --users 2 --context 8192 --no-webui ${EXTRA[@]+"${EXTRA[@]}"} >"$LOG" 2>&1 &
fi
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for _ in $(seq 1 1800); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  kill -0 $PID 2>/dev/null || { echo "server exited:"; cat "$LOG"; exit 1; }
  sleep 1
done
grep -E "deepseek_v41|loaded|error" "$LOG" | head -20
fail=0
if [ -n "${ENCODING:-}" ]; then  # DeepSeek's encoding/ directory: the template against encoding.py
  python3 -I "$(dirname "$0")/ref/dsv41_template_check.py" --port "$PORT" --encoding "$ENCODING" || fail=1
fi
ask() {  # name, json body
  local out code
  out=$(curl -s -w '\n%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d "$2")
  code=$(tail -n1 <<<"$out")
  echo "== $1: HTTP $code"
  sed '$d' <<<"$out" | python3 -I -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("  (not JSON)"); sys.exit()
if "error" in d:
    print("  error:", d["error"]); sys.exit()
m = d["choices"][0]["message"]
if m.get("reasoning_content"): print("  reasoning:", repr(m["reasoning_content"][:400]))
print("  content:", repr((m.get("content") or "")[:600]))
if m.get("tool_calls"): print("  tool_calls:", json.dumps(m["tool_calls"])[:400])
print("  finish:", d["choices"][0].get("finish_reason"), " usage:", d.get("usage"))'
  [ "$code" = 200 ] || fail=1
}
for p in "What is the capital of France? Answer in one word." \
         "Write a haiku about the sea." \
         "If I have 3 apples and eat one, how many are left? Answer with a number."; do
  ask "chat: $p" "$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"chat_template_kwargs":{"thinking_mode":"chat"}}))' "$p" "$MAX")"
  ask "thinking: $p" "$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2])*8,"temperature":0,"chat_template_kwargs":{"thinking_mode":"thinking"},"reasoning_effort":"low"}))' "$p" "$MAX")"
done
ask "tool call" "$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":"What is the weather in Madrid right now? Use the tool."}],"max_tokens":int(sys.argv[1])*8,"temperature":0,"chat_template_kwargs":{"thinking_mode":"chat"},"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]}))' "$MAX")"
for img in ${IMAGES:-}; do
  ask "image $img" "$(python3 -I -c '
import base64, json, sys
b = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
q = sys.argv[3]
print(json.dumps({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}},{"type":"text","text":q}]}],"max_tokens":int(sys.argv[2])*4,"temperature":0,"chat_template_kwargs":{"thinking_mode":"chat"}}))' "$img" "$MAX" "${QUESTION:-What is in this image? Which part of the plant is it?}")"
done
grep -iE "error|warn" "$LOG" | head -10
exit $fail
