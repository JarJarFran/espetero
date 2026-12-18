#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# NemoChonk MTP drafts through `espetero serve`: each prompt greedy without and with speculation (the per-request
# "speculative" switch), the two replies must be the same; prints decode speed, passes and draft acceptance.
# Run it inside a GPU job:
#
#   gputurn submit -s --host here --mem 66 -- tests/nemochonk_mtp.sh MODEL_DIR [PORT]
#
# MAX_TOKENS (default 256) per reply; SERVE_ARGS: extra `espetero serve` flags (e.g. "--draft 3 --speculation on");
# PROMPTS: the names to run (default all); KEEP_LOG=FILE: keep the server's log (with ESPETERO_TRACE=1, per pass);
# EXTRA=1: also a sampled request (keyed draws), each image of IMAGES="a.png ..." and two requests at once.
set -u
MODEL=${1:?usage: nemochonk_mtp.sh MODEL_DIR [PORT]}
PORT=${2:-18433}
MAX=${MAX_TOKENS:-256}
BIN=${ESPETERO:-$(cd "$(dirname "$0")/.." && pwd)/build/espetero}
LOG=$(mktemp -t nemochonkmtp)
# shellcheck disable=SC2086
"$BIN" serve --model "$MODEL" --port "$PORT" --users 2 --context 8192 --no-webui ${SERVE_ARGS:-} >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
for _ in $(seq 1 1800); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  kill -0 $PID 2>/dev/null || { echo "server exited:"; cat "$LOG"; exit 1; }
  sleep 1
done
grep -E "nemochonk|mtp|MTP|draft|error" "$LOG" | head -10
fail=0
run() {  # name, prompt
  local a b
  [ -n "${PROMPTS:-}" ] && [[ " $PROMPTS " != *" $1 "* ]] && return 0
  a=$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"speculative":False}))' "$2" "$MAX" |
      curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @-)
  b=$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"speculative":True}))' "$2" "$MAX" |
      curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @-)
  python3 -I -c '
import json, sys
name, a, b = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
def text(d):
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
def tm(d):
    t = d.get("timings", {})
    return "%s tok/s, %s passes, acceptance %s, depths %s" % (t.get("decode_tokens_per_s"), t.get("passes"), t.get("draft_acceptance"), json.dumps(t.get("depth", t.get("draft_depth", "")))[:160])
for d in (a, b):
    if "error" in d:
        print("==", name, "error:", d["error"]); sys.exit(1)
same = text(a) == text(b)
print("==", name, "same" if same else "DIFFERENT", " tokens", a["usage"]["completion_tokens"], b["usage"]["completion_tokens"])
print("   plain:", tm(a))
print("   mtp:  ", tm(b))
if not same:
    ta, tb = text(a), text(b)
    i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
    print("   first difference at char", i, repr(ta[max(0, i - 60):i + 60]), "|", repr(tb[max(0, i - 60):i + 60]))
    sys.exit(1)
print("   reply:", repr(text(b).replace("\x00", " | ")[:200]))' "$1" "$a" "$b" || fail=1
}
pair() {  # name, json body without "speculative": the reply without and with speculation must be the same
  local a b
  a=$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); d["speculative"]=False; print(json.dumps(d))' "$2" |
      curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @-)
  b=$(python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); d["speculative"]=True; print(json.dumps(d))' "$2" |
      curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @-)
  python3 -I -c '
import json, sys
name, a, b = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
for d in (a, b):
    if "error" in d:
        print("==", name, "error:", d["error"]); sys.exit(1)
ta = [c["message"].get("content") or "" for c in a["choices"]]
tb = [c["message"].get("content") or "" for c in b["choices"]]
t = b.get("timings", {})
print("==", name, "same" if ta == tb else "different", " tokens", a["usage"]["completion_tokens"], b["usage"]["completion_tokens"],
      " acceptance", t.get("draft_acceptance"), " reply:", repr(tb[0][:120]))
sys.exit(0 if ta == tb or name.startswith("sampled") else 1)' "$1" "$a" "$b" || fail=1
}
if [ -n "${EXTRA:-}" ]; then
  # sampled (keyed draws: the same reply when the drafts are verified exactly), an image, two at once
  pair sampled '{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":120,"temperature":0.8,"top_k":20,"top_p":0.95,"seed":7,"reasoning_effort":"none"}'
  for img in ${IMAGES:-}; do
    body=$(python3 -I -c '
import base64, json, mimetypes, sys
mime = mimetypes.guess_type(sys.argv[1])[0] or "image/png"
print(json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, base64.b64encode(open(sys.argv[1], "rb").read()).decode())}}, {"type": "text", "text": "Describe the image in two sentences."}]}], "max_tokens": 150, "temperature": 0}))' "$img")
    pair "image $(basename "$img")" "$body"
  done
  # two requests at once with speculation, each against its reply alone without it
  q1='{"messages":[{"role":"user","content":"Count from 1 to 40 in words."}],"max_tokens":160,"temperature":0}'
  q2='{"messages":[{"role":"user","content":"Name ten European capitals and their countries."}],"max_tokens":160,"temperature":0}'
  solo() { python3 -I -c 'import json,sys; d=json.loads(sys.argv[1]); d["speculative"]=(sys.argv[2]=="1"); print(json.dumps(d))' "$1" "$2" |
           curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @-; }
  s1=$(solo "$q1" 0); s2=$(solo "$q2" 0)
  solo "$q1" 1 >"$LOG.c1" &
  c1=$!
  solo "$q2" 1 >"$LOG.c2" &
  c2=$!
  wait $c1 $c2
  python3 -I -c '
import json, sys
s1, s2 = json.loads(sys.argv[1]), json.loads(sys.argv[2])
c1, c2 = json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
t = lambda d: d["choices"][0]["message"].get("content") or ""
ok = t(s1) == t(c1) and t(s2) == t(c2)
print("== concurrent", "same" if ok else "DIFFERENT", " acceptance", c1.get("timings", {}).get("draft_acceptance"), c2.get("timings", {}).get("draft_acceptance"))
sys.exit(0 if ok else 1)' "$s1" "$s2" "$LOG.c1" "$LOG.c2" || fail=1
fi
run code "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and type hints."
run prose "Explain in three paragraphs why the sky is blue."
run list "List the first 30 prime numbers separated by commas."
run spanish "Resume en cinco frases la historia de la imprenta."
grep -E "error|fail" "$LOG" | head -5
[ -n "${KEEP_LOG:-}" ] && cp "$LOG" "$KEEP_LOG"
exit $fail
