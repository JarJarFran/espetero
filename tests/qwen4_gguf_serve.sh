#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
# A Qwen4 GGUF under `build/espetero serve`, checked by tests/qwen4_gguf_smoke.py (greedy chat, reasoning
# efforts, a tool call, an image when an mmproj*.gguf sits beside the model), then stopped. Run it under gputurn:
#   gputurn -s --host studio --sync-tree -- tests/qwen4_gguf_serve.sh MODEL.gguf OUT [PORT] [-- serve args...]
# The server's log is OUT/server.log, its memory figures OUT/stats.json.
set -u
cd "$(dirname "$0")/.." || exit 2
MODEL=${1:?model .gguf (the first shard of a split)} OUT=${2:?output directory}
PORT=${3:-18431}
shift 2; [ $# -gt 0 ] && [ "$1" != "--" ] && shift
[ "${1:-}" = "--" ] && shift
mkdir -p "$OUT"
make -j"$(sysctl -n hw.ncpu)" build/espetero > "$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 2; }
build/espetero serve --model "$MODEL" --port "$PORT" --no-webui "$@" > "$OUT/server.log" 2>&1 &
sp=$!
for _ in $(seq 1 900); do
  curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
  kill -0 $sp 2>/dev/null || { tail -40 "$OUT/server.log"; echo "server died while loading"; exit 1; }
  sleep 1
done
grep -E "loading|mtp|vision|n-gram|loaded|experts|GB" "$OUT/server.log" | head -20
img=; ls "$(dirname "$MODEL")"/mmproj*.gguf > /dev/null 2>&1 || img=--no-image
for a in "$@"; do  # --mmproj PATH adds vision, --mmproj none removes it
  [ "${prev:-}" = "--mmproj" ] && { [ "$a" = "none" ] && img=--no-image || img=; }
  prev=$a
done
python3 tests/qwen4_gguf_smoke.py "http://127.0.0.1:$PORT" "$OUT" $img
rc=$?
curl -s -m 10 "http://127.0.0.1:$PORT/v1/stats" > "$OUT/stats.json" 2>/dev/null
kill $sp 2>/dev/null; wait $sp 2>/dev/null
echo "peak RSS / footprint (server.log):"; grep -i -E "peak|footprint" "$OUT/server.log" | tail -3
exit $rc
