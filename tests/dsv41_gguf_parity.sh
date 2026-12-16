#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
#
# DeepSeek-V4.1 GGUF parity on a synthetic model (docs/deepseek_v41.md §10): tests/ref/dsv41_gguf_fake.py writes a
# 6-layer deepseek41 GGUF in the block types of the Mix-256G build (IQ2_S / IQ3_XXS / IQ3_S / MXFP4 experts, Q5_K /
# Q8_0 dense, IQ4_NL Engram table), build/dsv4_run runs it with per-layer dumps, tools/dsv4_ref.py dequantizes it
# with llama.cpp's gguf-py and runs the reference with Espetero's routes, tests/ref/dsv41_gguf_compare.py compares.
#
#   GGUF_PY=~/llama.cpp/gguf-py gputurn -s --mem 6 -- tests/dsv41_gguf_parity.sh [WORK_DIR]
#
# Four runs: 12 tokens (decode GEMVs, exact: < 1e-5), 300 tokens through the GEMVs (ESPETERO_DS4_GGUF_GEMV=1,
# exact), through the fp32 prefill tiles (ESPETERO_DS4_GGUF_F32TILES=1, exact) and through the default half tiles
# (llama.cpp's mul_mm numerics: < 5e-3), the last three from the split files with an expert cache of half the
# experts (evictions, three reads per expert).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-${TMPDIR:-/tmp}/dsv41-gguf-parity}
: "${GGUF_PY:?set GGUF_PY to the gguf-py directory of llama.cpp b13263}"
export GGUF_PY
mkdir -p "$W"
[ -f "$W/one/dsv41-fake.gguf" ] || python3 -I "$ROOT/tests/ref/dsv41_gguf_fake.py" "$W/one" >/dev/null
[ -f "$W/split/dsv41-fake-00001-of-00003.gguf" ] || python3 -I "$ROOT/tests/ref/dsv41_gguf_fake.py" "$W/split" --split >/dev/null
make -C "$ROOT" -j8 build/dsv4_run >/dev/null  # incremental: the kernels are in the binary
ids() {  # N SEED: N random token ids
  python3 -I -c 'import random, sys; random.seed(int(sys.argv[2])); print(",".join(str(random.randrange(3, 2048)) for _ in range(int(sys.argv[1]))))' "$1" "$2"
}
fail=0
run() {  # name, model, ids, max-rel, full-layers, env...
  local name=$1 model=$2 tok=$3 tol=$4 full=$5
  shift 5
  local d="$W/$name"
  rm -rf "$d" && mkdir -p "$d/esp" "$d/ref"
  env "$@" ESPETERO_DS4_DUMP="$d/esp" ESPETERO_DS4_WARM=0 DS4_RUN_PLOGITS="$d/esp/plogits.f32" \
    "$ROOT/build/dsv4_run" "$model" "$tok" 1 >"$d/esp.log" 2>&1
  python3 -I "$ROOT/tools/dsv4_ref.py" "$model" --tokens "$tok" --out "$d/ref" --force-routes "$d/esp" >"$d/ref.log" 2>&1
  local n=${tok//[^,]/}
  n=$((${#n} + 1))
  echo "== $name ($n tokens)"
  python3 -I "$ROOT/tests/ref/dsv41_gguf_compare.py" "$d/ref" "$d/esp" "$n" --logits "$d/esp/plogits.f32" --max-rel "$tol" \
    --full-layers "$full" --last-rows 44 || fail=1
}
run short "$W/one/dsv41-fake.gguf" "$(ids 12 1)" 1e-5 5
run long_gemv "$W/split/dsv41-fake-00002-of-00003.gguf" "$(ids 300 7)" 1e-5 4 ESPETERO_DS4_GGUF_GEMV=1 ESPETERO_DS4_CACHE_MB=20
run long_tiles32 "$W/split/dsv41-fake-00002-of-00003.gguf" "$(ids 300 7)" 1e-5 4 ESPETERO_DS4_GGUF_F32TILES=1 ESPETERO_DS4_CACHE_MB=20
run long_tiles "$W/split/dsv41-fake-00002-of-00003.gguf" "$(ids 300 7)" 5e-3 4 ESPETERO_DS4_CACHE_MB=20
exit $fail
