#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# Per-kernel GPU times of a DeepSeek-V4.1 GGUF prefill of N random tokens (the second of two, warm expert cache) and
# two decode steps (ESPETERO_DS4_PROFILE=1: every dispatch timed alone). In a GPU job:
#
#   gputurn -x --host studio -- tests/dsv41_gguf_profile.sh MODEL.gguf [N]
MODEL=$1; N=${2:-1024}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
make -C "$ROOT" -j8 build/dsv4_run >/dev/null  # incremental: the kernels are in the binary
IDS=$(python3 -I -c 'import random, sys; random.seed(3); print(",".join(str(random.randrange(3, 2048)) for _ in range(int(sys.argv[1]))))' "$N")
env ESPETERO_DS4_WARM=0 ESPETERO_DS4_PROFILE=1 DS4_RUN_REPEAT=2 "$ROOT/build/dsv4_run" "$MODEL" "$IDS" 2 2>&1 | python3 -I -c '
import json, sys
for line in sys.stdin:
    if line.startswith("step") and "{" in line:
        print(line[:line.index("{")].strip())
        line = line[line.index("{"):]
    if line.startswith("{"):
        d = json.loads(line)
        k = d.get("kernels_ms") or d.get("kernels") or {}
        n = d.get("kernels_n") or {}
        print("gpu_ms", d.get("gpu_ms"), "forward_ms", d.get("forward_ms"))
        for name, v in sorted(k.items(), key=lambda x: -x[1])[:25]:
            print("   %-28s %9.1f ms  x%s" % (name, v, n.get(name)))
    elif line.startswith("prefill"):
        print(line.strip()[:120])
'
