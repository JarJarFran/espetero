#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
# The c64 KLD of a Qwen4-35B-A3B GGUF run by Espetero (docs/qwen4_exp.md 11.11): build/kld_dump over the 64 windows
# of the BF16 reference (4,096 tokens, the first 64 skipped), the final hidden states scored by
# tools/lingsante_kld_score.py with HEAD's lm_head (a directory holding lm_head.safetensors, fp32: a rival store of
# tools/qwen4_rival.py, or tests/ref/gguf_head.py's output). Run it under gputurn on the Mac holding the vault:
#   gputurn -s --host studio --sync-tree -- tests/qwen4_gguf_kld.sh NAME MODEL.gguf HEAD_DIR
# Environment: K (the KLD directory), PY (a python with numpy and mlx).
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 2
NAME=${1:?name} MODEL=${2:?model .gguf} HEAD=${3:?directory with lm_head.safetensors}
K=${K:-/Volumes/Almacen/kld/qwen4-35b-a3b}
PY=${PY:-$HOME/Qwen38/.venv-mlxspark/bin/python}
REF=$K/ref-bf16-c4k-64
H=$K/dumps/esp-gguf-$NAME-c64.f16
S=esp-gguf-$NAME-c64
test -f /Volumes/Almacen/.almacen-id || { echo "vault not mounted"; exit 3; }
test -f "$HEAD/lm_head.safetensors" || { echo "no $HEAD/lm_head.safetensors"; exit 2; }
mkdir -p "$K/dumps" "$K/scores"
make -j"$(sysctl -n hw.ncpu)" build/kld_dump > "$K/dumps/$S.build.log" 2>&1 || { tail -30 "$K/dumps/$S.build.log"; exit 2; }
if [ ! -f "$H" ]; then
  /usr/bin/time -l build/kld_dump "$MODEL" "$REF/windows.npy" "$H.part" --skip 64 > "$K/dumps/$S.log" 2>&1 \
    && mv "$H.part" "$H" || { tail -30 "$K/dumps/$S.log"; echo "kld_dump failed"; exit 1; }
  grep -E "loaded|windows|tok/s|peak memory|maximum resident" "$K/dumps/$S.log" | tail -6
fi
"$PY" -I tools/lingsante_kld_score.py score "$REF" "$H" "$HEAD" --name "$S" --out "$K/scores" > "$K/scores/$S.log" 2>&1 \
  || { tail -20 "$K/scores/$S.log"; exit 1; }
"$PY" -I -c 'import json, sys; j = json.load(open(sys.argv[1])); print({k: j[k] for k in ("name", "kld_mean", "kld_median", "kld_p99", "top1", "ppl_ratio", "tokens")})' \
  "$K/scores/$S.json"
