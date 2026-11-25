#!/bin/bash
# Layer-repetition parity (docs/loops.md rule), Qwen3.5-9B bf16, one gputurn -s job:
#   tests/ref/loop_parity.sh eng|ref OUTDIR [N_WINDOWS]
# eng: build/loop_nll for none, none --nofuse, block:12-15:0.5, block:12-15:0:2
#      (canary first: 1 window of none + loop, checked, then the full set);
# ref: tests/ref/loop_ref.py ref for none and block:12-15:0.5.
set -euo pipefail
MODE=$1 OUT=$2 N=${3:-16}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}
WIN=${WIN:-$HOME/bucle/data/h128.npy}
PY=${PY:-$HOME/Qwen38/.venv-mlxspark/bin/python}
mkdir -p "$OUT"
cd "$HERE"
echo "[loop_parity] $MODE start $(date '+%Y-%m-%d %H:%M:%S') commit $(git rev-parse --short HEAD) host $(hostname -s)"
need() { [ -s "$1" ] || { echo "[loop_parity] missing output $1"; exit 3; }; }
if [ "$MODE" = eng ]; then
  B=build/loop_nll
  [ -x $B ] || { echo "no $B"; exit 2; }
  # canary: one window, both configs, must produce finite numbers
  $B "$SNAP" "$WIN" "$OUT/canary_none.json" --windows 1
  $B "$SNAP" "$WIN" "$OUT/canary_loop.json" --windows 1 --loop block:12-15:0.5
  need "$OUT/canary_none.json"; need "$OUT/canary_loop.json"
  "$PY" -I -c "
import json, math, sys
for f in sys.argv[1:]:
    d = json.load(open(f)); w = d['windows'][0]
    for m in ('tree', 'decode'):
        v = w[m]['nll']; assert len(v) == d['len'] and all(math.isfinite(x) for x in v), (f, m)
        print(f, m, 'mean nll %.4f' % (sum(v) / len(v)))
" "$OUT/canary_none.json" "$OUT/canary_loop.json"
  $B "$SNAP" "$WIN" "$OUT/eng_none.json" --windows "$N"
  $B "$SNAP" "$WIN" "$OUT/eng_none_nofuse.json" --windows "$N" --modes tree --nofuse
  $B "$SNAP" "$WIN" "$OUT/eng_loop.json" --windows "$N" --loop block:12-15:0.5
  $B "$SNAP" "$WIN" "$OUT/eng_a0.json" --windows "$N" --modes tree --loop block:12-15:0:2
  for f in eng_none eng_none_nofuse eng_loop eng_a0; do need "$OUT/$f.json"; done
elif [ "$MODE" = ref ]; then
  "$PY" -I tests/ref/loop_ref.py ref --model "$SNAP" --windows "$WIN" --cfg none --n "$N" --out "$OUT/ref_none.json"
  "$PY" -I tests/ref/loop_ref.py ref --model "$SNAP" --windows "$WIN" --cfg block:12-15:0.5 --n "$N" --out "$OUT/ref_loop.json"
  need "$OUT/ref_none.json"; need "$OUT/ref_loop.json"
else
  echo "mode eng|ref"; exit 2
fi
echo "[loop_parity] $MODE done $(date '+%Y-%m-%d %H:%M:%S')"
