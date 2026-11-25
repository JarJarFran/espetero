#!/bin/bash
# Engram read-ahead identity check (ESPETERO_DS4_ENGRAM_PREFETCH=1 against the default and the
# synchronous ESPETERO_DS4_ENGRAM_BG=0 path): logits hashes of the prefill and 16 greedy steps,
# a chunked prefill (several passes), the GPU-driven decode, and DSpark chains.
#   tests/dsv4_engram_pf_check.sh MODEL_DIR OUT_DIR   (through gputurn -s)
# Prompts: tests/dsv4_engram_pf_ids.txt (line 1 prose, line 2 code; BOS first).
set -euo pipefail
M=$1
OUT=$2
cd "$(dirname "$0")/.."
make build/dsv4_run >/dev/null
mkdir -p "$OUT"
PROSE=$(sed -n 1p tests/dsv4_engram_pf_ids.txt)
CODE=$(sed -n 2p tests/dsv4_engram_pf_ids.txt)
# a private HOME: the runs' small expert cache must not replace the shared warm-start file
H=$(mktemp -d /tmp/engpf-home.XXXXXX)
# the exact-comparison settings (docs/deepseek_v41.md, Determinism): no expert prefetch, no pipelined MoE
COMMON=(env HOME="$H" ESPETERO_DS4_WARM=0 ESPETERO_EXPERT_CACHE_GB="${ENGPF_CACHE_GB:-16}" DS4_RUN_HASH=1
  ESPETERO_DS4_PREFETCH=0 ESPETERO_DS4_PIPE=0 ESPETERO_DS4_GEMM_MIN=1000000)
run() {  # name ids gen [env ...]
  local name=$1 ids=$2 gen=$3
  shift 3
  echo "== $name $(date '+%H:%M:%S') $*" >&2
  "${COMMON[@]}" "$@" build/dsv4_run "$M" "$ids" "$gen" >"$OUT/$name.txt" 2>"$OUT/$name.err"
  test -s "$OUT/$name.txt"
}
for P in prose code; do
  IDS=$PROSE
  [ "$P" = code ] && IDS=$CODE
  run "$P-sync" "$IDS" 16 ESPETERO_DS4_ENGRAM_BG=0
  run "$P-off" "$IDS" 16
  run "$P-on" "$IDS" 16 ESPETERO_DS4_ENGRAM_PREFETCH=1
  run "$P-chunk-off" "$IDS" 16 ESPETERO_DS4_ROWS=32
  run "$P-chunk-on" "$IDS" 16 ESPETERO_DS4_ROWS=32 ESPETERO_DS4_ENGRAM_PREFETCH=1
done
run code-drive-off "$CODE" 16 ESPETERO_DS4_DRIVE=1
run code-drive-on "$CODE" 16 ESPETERO_DS4_DRIVE=1 ESPETERO_DS4_ENGRAM_PREFETCH=1
run prose-spec-off "$PROSE" 32 ESPETERO_DS4_SPEC=1 DS4_RUN_CHAIN=8
run prose-spec-on "$PROSE" 32 ESPETERO_DS4_SPEC=1 DS4_RUN_CHAIN=8 ESPETERO_DS4_ENGRAM_PREFETCH=1
run code-spec-off "$CODE" 32 ESPETERO_DS4_SPEC=1 DS4_RUN_CHAIN=8
run code-spec-on "$CODE" 32 ESPETERO_DS4_SPEC=1 DS4_RUN_CHAIN=8 ESPETERO_DS4_ENGRAM_PREFETCH=1
rm -rf "$H"
echo "done $(date '+%H:%M:%S')" >&2
