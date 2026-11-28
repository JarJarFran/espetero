#!/bin/bash
# Benchmark B (Engram read-ahead in DeepSeek-V4.1-Flash): lives of build/dsv4_engram_bench, one process each.
#   tests/dsv4_engram_bench.sh MODEL_DIR OUT_DIR BLOCK
# BLOCK: gate1  (G-B1: arm D, plain decode, 3 consecutive generations in one process; then one long-prefill life of D)
#        decode (4 arms x {plain, DSpark} x 3 lives, Latin square per mode)
#        prefill (S, D, P x 3 lives of the ~32K prompt in 8192-row passes, Latin square)
#        prefillW (block W, hub amendment 2: the prefill block without ESPETERO_DS4_ENGRAM_NC, reads through the
#                 page cache; first one discarded life 0 of arm D, warmup0-prefill-D-r0, to put the rows in the cache)
# Arms: S ESPETERO_DS4_ENGRAM_BG=0, D the default, P ESPETERO_DS4_ENGRAM_PREFETCH=1, Z ESPETERO_DS4_NO_ENGRAM=1.
# Every life: ESPETERO_DS4_ENGRAM_NC=1 (Engram rows read cold), ESPETERO_DS4_WARM=0, a private HOME, the
# engine's default expert cache. Prompts: tests/dsv4_engram_bench_ids.txt (1: 512 ids of docs/kernel-guidelines.md,
# 2: 32768 ids of docs/*.md, 3: a short warm-up prompt for the prefill lives).
# Each life writes OUT/<block>-<mode>-<arm>-r<round>.jsonl (+ .err); rep 0 is the discarded warm-up.
set -euo pipefail
M=$1
OUT=$2
BLOCK=$3
cd "$(dirname "$0")/.."
make build/dsv4_engram_bench >/dev/null
mkdir -p "$OUT"
IDS=tests/dsv4_engram_bench_ids.txt
T=$(mktemp -d /tmp/benchB.XXXXXX)
sed -n 1p $IDS >"$T/dec.txt"
sed -n 2p $IDS >"$T/long.txt"
sed -n 3p $IDS >"$T/warm.txt"
H="$T/home"
mkdir -p "$H"
NC=ESPETERO_DS4_ENGRAM_NC=1
[ "$BLOCK" = prefillW ] && NC=DS4_BENCH_NC=0
git rev-parse HEAD >"$OUT/$BLOCK-commit.txt" 2>/dev/null || true
arm_env() {  # arm -> env assignments
  case $1 in
    S) echo ESPETERO_DS4_ENGRAM_BG=0 ;;
    D) echo DS4_BENCH_ARM=D ;;
    P) echo ESPETERO_DS4_ENGRAM_PREFETCH=1 ;;
    Z) echo ESPETERO_DS4_NO_ENGRAM=1 ;;
  esac
}
life() {  # name arm mode(plain|spec|prefill) reps
  local name=$1 arm=$2 mode=$3 reps=$4
  local extra="" bm=$mode ids="$T/dec.txt" gen=128 warm=""
  case $mode in
    spec) extra="ESPETERO_DS4_SPEC=1" bm=chain ;;
    prefill) extra="ESPETERO_DS4_ROWS=8192" ids="$T/long.txt" gen=0 warm="$T/warm.txt" ;;
  esac
  echo "== $name $(date '+%Y-%m-%d %H:%M:%S') arm=$arm mode=$mode $(arm_env "$arm") $extra $NC" >&2
  # shellcheck disable=SC2046,SC2086
  env HOME="$H" ESPETERO_DS4_WARM=0 $NC $(arm_env "$arm") $extra \
    build/dsv4_engram_bench "$M" "$ids" "$bm" "$gen" "$reps" $warm >"$OUT/$name.jsonl" 2>"$OUT/$name.err"
  local n
  n=$(grep -c '"rep"' "$OUT/$name.jsonl" || true)
  echo "   $name done $(date '+%H:%M:%S') lines=$n" >&2
}
case $BLOCK in
  gate1)
    life gate1-plain-D-r1 D plain 3
    life gate1-prefill-D-r1 D prefill 2
    ;;
  decode)
    for mode in plain spec; do
      r=0
      for row in "S D P Z" "P Z S D" "Z S D P"; do
        r=$((r + 1))
        for a in $row; do life "decode-$mode-$a-r$r" "$a" "$mode" 2; done
      done
    done
    ;;
  prefill)
    r=0
    for row in "S D P" "P S D" "D P S"; do
      r=$((r + 1))
      for a in $row; do life "prefill-prefill-$a-r$r" "$a" prefill 2; done
    done
    ;;
  prefillW)
    life warmup0-prefill-D-r0 D prefill 2
    r=0
    for row in "S D P" "P S D" "D P S"; do
      r=$((r + 1))
      for a in $row; do life "prefill-prefill-$a-r$r" "$a" prefill 2; done
    done
    ;;
  *) echo "unknown block $BLOCK" >&2; exit 2 ;;
esac
if [ -n "${GPUTURN_REPORT:-}" ] && [ -f "$GPUTURN_REPORT" ]; then cp "$GPUTURN_REPORT" "$OUT/$BLOCK-gputurn-report.json"; fi
echo "GPUTURN_REPORT=${GPUTURN_REPORT:-unset}" >"$OUT/$BLOCK-report-path.txt"
rm -rf "$T"
echo "done $(date '+%Y-%m-%d %H:%M:%S')" >&2
