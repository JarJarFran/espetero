#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# NemoChonk through `espetero serve` (docs/nemochonk.md): the consolidated checkpoint with its tekken.json and the
# chat template mistral_common generates for it. Asks a chat question at two reasoning efforts, a tool call, a
# forced call, a tool result turn and a json_schema reply; prints each reply. Run it inside a GPU job:
#
#   gputurn submit -s --host here --mem 66 -- tests/nemochonk_serve.sh MODEL_DIR [PORT]
#
# MAX_TOKENS (default 768) per reply. IMAGES="a.png b.jpg": also describe each image, then all of them in one
# message; MC_PY=python-with-mistral_common: print each image request's prompt tokens as mistral_common counts
# them beside the server's usage. ONLY_IMAGES=1: the image requests alone.
set -u
MODEL=${1:?usage: nemochonk_serve.sh MODEL_DIR [PORT]}
PORT=${2:-18432}
MAX=${MAX_TOKENS:-768}
BIN=${ESPETERO:-$(cd "$(dirname "$0")/.." && pwd)/build/espetero}
LOG=$(mktemp -t nemochonkserve)
"$BIN" serve --model "$MODEL" --port "$PORT" --users 2 --context 8192 --no-webui >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for _ in $(seq 1 1800); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  kill -0 $PID 2>/dev/null || { echo "server exited:"; cat "$LOG"; exit 1; }
  sleep 1
done
grep -E "nemochonk|loaded|error" "$LOG" | head -20
fail=0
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
if m.get("reasoning_content"): print("  reasoning:", repr(m["reasoning_content"][:500]))
print("  content:", repr((m.get("content") or "")[:700]))
if m.get("tool_calls"): print("  tool_calls:", json.dumps(m["tool_calls"])[:500])
print("  finish:", d["choices"][0].get("finish_reason"), " usage:", d.get("usage"), " timings:", json.dumps(d.get("timings", {}))[:300])'
  [ "$code" = 200 ] || fail=1
}
J() { python3 -I -c "import json,sys; print(json.dumps($1))" "${@:2}"; }
TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]'
IMGREQ() {  # prompt, files...: one user message with the images, then the prompt
  python3 -I -c '
import base64, json, mimetypes, sys
parts = []
for f in sys.argv[3:]:
    mime = mimetypes.guess_type(f)[0] or "image/png"
    parts.append({"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, base64.b64encode(open(f, "rb").read()).decode())}})
parts.append({"type": "text", "text": sys.argv[1]})
print(json.dumps({"messages": [{"role": "user", "content": parts}], "max_tokens": int(sys.argv[2]), "temperature": 0, "reasoning_effort": "low"}))' "$1" "$MAX" "${@:2}"
}
MCCOUNT() {  # the same request's prompt tokens by mistral_common
  [ -n "${MC_PY:-}" ] || return 0
  "$MC_PY" -I -c '
import json, sys
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
d = json.load(sys.stdin)
mt = MistralTokenizer.from_file(sys.argv[1] + "/tekken.json")
req = ChatCompletionRequest.from_openai(messages=d["messages"], reasoning_effort=d.get("reasoning_effort"))
print("  mistral_common prompt tokens:", len(mt.encode_chat_completion(req).tokens))' "$MODEL"
}
if [ -n "${IMAGES:-}" ]; then
  for img in $IMAGES; do
    body=$(IMGREQ "Describe this image in one sentence." "$img")
    ask "image $(basename "$img")" "$body"
    MCCOUNT <<<"$body"
  done
  body=$(IMGREQ "How many images did I send, and what does each show? One short line per image." $IMAGES)
  ask "all images" "$body"
  MCCOUNT <<<"$body"
fi
[ "${ONLY_IMAGES:-0}" = 1 ] && exit $fail
for p in "What is the capital of France? Answer in one word." \
         "If I have 3 apples and eat one, how many are left? Answer with a number." \
         "Write a haiku about the sea."; do
  ask "low: $p" "$(J '{"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"reasoning_effort":"low"}' "$p" "$MAX")"
done
ask "high: 17*23" "$(J '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":int(sys.argv[1])*2,"temperature":0}' "$MAX")"
ask "system + spanish" "$(J '{"messages":[{"role":"system","content":"Responde siempre en español, en una sola frase."},{"role":"user","content":"Why is the sky blue?"}],"max_tokens":int(sys.argv[1]),"temperature":0,"reasoning_effort":"low"}' "$MAX")"
ask "tool call" "$(J '{"messages":[{"role":"user","content":"What is the weather in Madrid right now?"}],"max_tokens":int(sys.argv[1]),"temperature":0,"reasoning_effort":"low","tools":json.loads(sys.argv[2])}' "$MAX" "$TOOLS")"
ask "forced call" "$(J '{"messages":[{"role":"user","content":"Madrid please"}],"max_tokens":128,"temperature":0,"tools":json.loads(sys.argv[1]),"tool_choice":{"type":"function","function":{"name":"get_weather"}}}' "$TOOLS")"
ask "tool result" "$(J '{"messages":[{"role":"user","content":"What is the weather in Madrid right now?"},{"role":"assistant","content":None,"tool_calls":[{"id":"abc123def","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Madrid\"}"}}]},{"role":"tool","tool_call_id":"abc123def","content":"{\"temp_c\": 31, \"sky\": \"clear\"}"}],"max_tokens":int(sys.argv[1]),"temperature":0,"reasoning_effort":"low","tools":json.loads(sys.argv[2])}' "$MAX" "$TOOLS")"
ask "json_schema" "$(J '{"messages":[{"role":"user","content":"Give me a fictional person."}],"max_tokens":int(sys.argv[1]),"temperature":0,"reasoning_effort":"low","response_format":{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}}}}' "$MAX")"
grep -iE "error|warn" "$LOG" | head -10
exit $fail
