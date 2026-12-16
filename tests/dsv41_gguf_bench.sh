#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# DeepSeek-V4.1 GGUF kernel timings (docs/deepseek_v41.md §10) on a model of the real sizes and few layers
# (tests/ref/dsv41_gguf_fake.py --real 4): a prompt of N random tokens prefilled twice (the first warms the expert
# cache with every expert) then G greedy tokens, for the prefill variants: half tiles (default), fp32 tiles
# (ESPETERO_DS4_GGUF_F32TILES=1) and the GEMVs (ESPETERO_DS4_GGUF_GEMV=1). Timings: gputurn -x.
#
#   gputurn -x --host studio -- tests/dsv41_gguf_bench.sh MODEL.gguf [N] [G]
set -u
MODEL=$1 N=${2:-4500} G=${3:-32}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
make -C "$ROOT" -j8 build/dsv4_run >/dev/null  # incremental: the kernels are in the binary
IDS=$(python3 -I -c 'import random, sys; random.seed(3); print(",".join(str(random.randrange(3, 2048)) for _ in range(int(sys.argv[1]))))' "$N")
for v in tiles_half tiles_fp32 gemv; do
  case $v in
    tiles_half) E=() ;;
    tiles_fp32) E=(ESPETERO_DS4_GGUF_F32TILES=1) ;;
    gemv) E=(ESPETERO_DS4_GGUF_GEMV=1) ;;
  esac
  echo "== $v"
  env ${E[@]+"${E[@]}"} ESPETERO_DS4_WARM=0 DS4_RUN_REPEAT=2 DS4_RUN_SUM=1 "$ROOT/build/dsv4_run" "$MODEL" "$IDS" "$G" 2>&1 |
    python3 -I -c '
import json, re, sys
for line in sys.stdin:
    line = line.rstrip()
    if line.startswith("{"):
        d = json.loads(line)
        print("   gpu_ms %.0f  forward_ms %.0f  expert hits %d misses %d  read %.1f GB in %.0f ms  stream %.1f GB" % (
            d.get("gpu_ms", 0), d.get("forward_ms", 0), d.get("expert_hits", 0), d.get("expert_misses", 0),
            d.get("expert_read_gb", 0), d.get("expert_read_ms", 0), d.get("stream_gb", 0)))
    elif line.startswith(("prefill", "deepseek_v41", "generated", "decode", "sum", "steps")) or "tok/s" in line:
        print(line[:300])
'
done
