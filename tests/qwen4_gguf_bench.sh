#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
# Speed of a Qwen4 checkpoint (a GGUF or an MLX directory) as docs/qwen4_exp.md 11.8 measures it: bench_native
# (prefill, one-sequence and batched decode on random tokens), bench_native --long 1024,8192,32768, and
# `espetero batch` on PROMPTS (served defaults: MTP drafts when the model has a head, one request at a time).
# Peak memory: /usr/bin/time -l of each step. One exclusive gputurn job per checkpoint, the same --group:
#   gputurn -x --host studio --group G --sync-tree -- tests/qwen4_gguf_bench.sh MODEL OUT PROMPTS.jsonl
set -u
cd "$(dirname "$0")/.." || exit 2
M=${1:?model} S=${2:?output directory} P=${3:?prompts.jsonl}
PY=${PY:-$HOME/Qwen38/.venv-mlxspark/bin/python}
mkdir -p "$S"
make -j"$(sysctl -n hw.ncpu)" build/espetero build/bench_native > "$S/build.log" 2>&1 || { tail -30 "$S/build.log"; exit 2; }
bad=0
peak() { grep -E "peak memory footprint|maximum resident" "$1" | awk '{printf "%s %.1f GB  ", $3" "$4, $1/1e9}'; echo; }
echo "== bench_native $M"
/usr/bin/time -l build/bench_native "$M" > "$S/bench.txt" 2> "$S/bench.err" || bad=1
head -40 "$S/bench.txt"; peak "$S/bench.err"
echo "== bench_native --long 1024,8192,32768"
/usr/bin/time -l build/bench_native "$M" --long 1024,8192,32768 > "$S/long.txt" 2> "$S/long.err" || bad=1
tail -12 "$S/long.txt"; peak "$S/long.err"
echo "== espetero batch, served defaults"
rm -f "$S/batch.jsonl.part"
if /usr/bin/time -l build/espetero batch --model "$M" --input "$P" --output "$S/batch.jsonl.part" --batch-concurrency 1 \
    --max-ctx 4096 --slots 4 --kv-gb 2 > "$S/batch.log" 2>&1; then
  mv "$S/batch.jsonl.part" "$S/batch.jsonl"
else
  tail -20 "$S/batch.log"; bad=1
fi
peak "$S/batch.log"
[ -f "$S/batch.jsonl" ] && "$PY" -I - "$S/batch.jsonl" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
tps, acc, tok, dms = [], [], 0, 0.0
for r in rows:
    t = r["response"]["body"].get("timings", {})
    if t.get("decode_tokens_per_s"): tps.append(t["decode_tokens_per_s"])
    if t.get("draft_acceptance") is not None: acc.append(t["draft_acceptance"])
    tok += r["response"]["body"]["usage"]["completion_tokens"]; dms += t.get("decode_ms", 0)
tps.sort()
print(f"prompts {len(rows)}  decode tok/s median {tps[len(tps)//2]:.1f} (min {tps[0]:.1f}, max {tps[-1]:.1f})  "
      f"overall {1000 * tok / dms:.1f}  draft acceptance mean {sum(acc)/max(1,len(acc)):.3f}")
PYEOF
exit $bad
