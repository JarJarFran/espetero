#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# DeepSeek-V4.1 vision through the GGUF path against the safetensors path (docs/deepseek_v41.md §10): the same image
# preprocessed and encoded (ViT, aligner, start / newline / end rows) by build/dsv4_run from the safetensors
# checkpoint and from a deepseek41 GGUF whose mmproj holds the same tower (tests/ref/dsv41_mmproj_from_hf.py, or
# llama.cpp's). The run embeddings must be identical. In a GPU job:
#
#   gputurn -s --mem 24 -- tests/dsv41_gguf_vision_parity.sh SAFETENSORS_DIR MODEL.gguf IMAGE OUT_DIR
set -eu
NATIVE=$1 GGUF=$2 IMG=$3 OUT=$4
ROOT=$(cd "$(dirname "$0")/.." && pwd)
make -C "$ROOT" -j8 build/dsv4_run >/dev/null  # incremental: the kernels are in the binary
mkdir -p "$OUT/native" "$OUT/gguf"
(cd "$OUT/native" && env DS4_RUN_IMAGE="$IMG" ESPETERO_EXPERT_CACHE_GB=2 ESPETERO_DS4_WARM=0 "$ROOT/build/dsv4_run" "$NATIVE" 0 0 2>&1 | grep -E "image|vision|deepseek")
(cd "$OUT/gguf" && env DS4_RUN_IMAGE="$IMG" ESPETERO_DS4_CACHE_MB=500 ESPETERO_DS4_WARM=0 "$ROOT/build/dsv4_run" "$GGUF" 0 0 2>&1 | grep -E "image|vision|deepseek")
python3 -I - "$OUT" <<'EOF'
import array, sys, os
o = sys.argv[1]
for f in ("ds4_img_pixels.f32", "ds4_img_emb.f32"):
    a, b = (open(os.path.join(o, d, f), "rb").read() for d in ("native", "gguf"))
    if a == b:
        print(f"{f}: identical ({len(a) // 4} floats)")
        continue
    x, y = array.array("f", a), array.array("f", b)
    n = min(len(x), len(y))
    d = max(abs(x[i] - y[i]) for i in range(n))
    print(f"{f}: DIFFERENT (sizes {len(x)} / {len(y)}, max |d| {d:.3e})")
    sys.exit(1)
EOF
