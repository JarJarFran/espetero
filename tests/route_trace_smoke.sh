#!/usr/bin/env bash
# ESPETERO_ROUTE_TRACE smoke (research/route-capture): the same greedy requests,
# sent one at a time, on a fresh `espetero serve` with the routing trace off,
# then on. The answers and the /v1/stats expert counters (picks, hits, loads)
# must be identical, and tools/route_trace_read.py --check must pass on the
# trace (its picks and hits equal to the server's). GPU job: run it through
# gputurn, e.g. `gputurn -s --mem 53 -- bash tests/route_trace_smoke.sh`.
#   tests/route_trace_smoke.sh [model dir] [--mtp none|own]   (default: Flash-Next, the model's own MTP)
# Requests go one at a time: how concurrent requests share passes is not
# repeatable across server restarts. PYTHON: a python3 with numpy for the reader.
set -euo pipefail
cd "$(dirname "$0")/.."
FN=${1:-$HOME/.cache/huggingface/hub/models--Jundot--Qwen3.8-Flash-Next-oQ4e-mtp/snapshots/2615fc0e976e65c2f3b55daca3a948f1cdc5b9f8}
shift || true
EXTRA=("$@")
PY=${PYTHON:-python3}
PORT=${PORT:-18097}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/route_trace_smoke.XXXXXX")
echo "out: $OUT"
[ -x build/espetero ] || { echo "build/espetero missing"; exit 2; }
"$PY" -c 'import numpy' || { echo "$PY has no numpy (set PYTHON)"; exit 2; }

cat > "$OUT/client.py" <<'EOF'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
P = ["Explain in three sentences why the sky looks blue during the day.",
     "Write a short Python function that returns the n-th Fibonacci number, then explain it briefly.",
     "List five uses of a paperclip other than holding paper.",
     "Summarize the water cycle for a ten-year-old.",
     "What are the trade-offs between arrays and linked lists?",
     "Give three tips for writing clear commit messages."]
res = []
for p in P:  # one at a time
    body = json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 64, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"content-type": "application/json"})
    r = json.load(urllib.request.urlopen(rq, timeout=900))
    c = r["choices"][0]
    res.append({"content": c["message"]["content"], "finish": c.get("finish_reason"),
                "completion_tokens": r["usage"]["completion_tokens"]})
json.dump(res, open(out, "w"), indent=1)
EOF

run() {  # $1 name, $2 trace path or ""
  local d="$OUT/$1"; mkdir -p "$d"
  if [ -n "$2" ]; then export ESPETERO_ROUTE_TRACE="$2"; else unset ESPETERO_ROUTE_TRACE; fi
  build/espetero serve --model "$FN" --port "$PORT" --host 127.0.0.1 --expert-cache-gb 33.5 --prefix-dir none \
    ${EXTRA[@]+"${EXTRA[@]}"} > "$d/serve.log" 2>&1 &
  local sp=$!
  unset ESPETERO_ROUTE_TRACE
  local ok=0
  for _ in $(seq 1 900); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 0 ]; then echo "$1: server did not start"; tail -20 "$d/serve.log"; kill $sp 2>/dev/null || true; return 1; fi
  python3 "$OUT/client.py" "$PORT" "$d/answers.json"
  sleep 2
  curl -sf "http://127.0.0.1:$PORT/v1/stats" > "$d/stats.json"
  kill -INT $sp
  wait $sp || true
}

run off ""
run on "$OUT/route.urt"
rc=0
cmp -s "$OUT/off/answers.json" "$OUT/on/answers.json" && echo "ANSWERS IDENTICAL (off vs on)" || { echo "ANSWERS DIFFER (off vs on)"; rc=1; }
x() { python3 -c 'import json,sys; x=json.load(open(sys.argv[1]))["experts"]; print(x["picks"], x["hits"], x["loads"])' "$1"; }
echo "experts picks hits loads: off $(x "$OUT/off/stats.json"), on $(x "$OUT/on/stats.json")"
[ "$(x "$OUT/off/stats.json")" = "$(x "$OUT/on/stats.json")" ] || { echo "EXPERT COUNTERS DIFFER"; rc=1; }
ls -l "$OUT/route.urt"
"$PY" tools/route_trace_read.py --check --stats "$OUT/on/stats.json" "$OUT/route.urt" || rc=1
exit $rc
