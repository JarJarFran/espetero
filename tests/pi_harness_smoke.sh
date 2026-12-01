#!/usr/bin/env bash
# `espetero harness` smoke with Pi (the pi coding agent, its default harness): the server, then Pi through
# Espetero's provider extension, in print mode, twice: an answer through the default (no --harness) with
# Pi's default thinking level, then a tool call with --harness pi and thinking off (Pi's write tool
# creates hello.txt in a scratch directory). Pi gets a scratch config
# dir (PI_CODING_AGENT_DIR) and PI_OFFLINE=1: nothing in ~/.pi is read or written, and Pi makes no
# network request besides this server. GPU job: run it through gputurn, e.g.
#   gputurn -s --mem 10 -- bash tests/pi_harness_smoke.sh [model dir]   (default: Qwen3.5-4B MLX 4-bit)
# Needs pi on PATH (npm install -g @earendil-works/pi-coding-agent). Exit 0 when both checks pass.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
M=${1:-$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3}
PORT=${PORT:-18098}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/pi_harness_smoke.XXXXXX")
echo "out: $OUT"
[ -x build/espetero ] || { echo "build/espetero missing"; exit 2; }
command -v pi >/dev/null || { echo "pi is not on PATH"; exit 2; }
[ -d "$M" ] || { echo "no model at $M"; exit 2; }
echo "pi $(pi --version </dev/null 2>/dev/null || echo '?'), model $M"
mkdir -p "$OUT/agent" "$OUT/work"
export PI_OFFLINE=1 PI_CODING_AGENT_DIR="$OUT/agent"
fail=0
run() {  # NAME PI_ARGS...: espetero harness ($H: empty for the default, or --harness pi) running pi in print
         # mode, stdin closed, in $OUT/work
  local name=$1 rc=0
  shift
  (cd "$OUT/work" && perl -e 'alarm shift; exec @ARGV' 900 "$ROOT/build/espetero" harness --model "$M" $H \
    --port "$PORT" --harness-log "$OUT/$name.server.log" -- pi --no-session "$@" </dev/null >"$OUT/$name.out" \
    2>"$OUT/$name.err") || rc=$?
  echo "[$name] rc $rc; harness line: $(grep -m1 '\[espetero\] harness pi:' "$OUT/$name.err" || echo none)"
  sed "s/^/[$name] | /" "$OUT/$name.out" | tail -5
  return $rc
}
H=; run answer -p "In one short sentence: what is the capital of France?" || fail=1
grep -qi 'paris' "$OUT/answer.out" && echo "[answer] PASS: names Paris" || { echo "[answer] FAIL: no Paris"; fail=1; }
H="--harness pi"; run tool --thinking off -p "Use your write tool to create the file hello.txt containing exactly the word espetero. Then reply DONE." || fail=1
if [ -f "$OUT/work/hello.txt" ] && grep -q 'espetero' "$OUT/work/hello.txt"; then
  echo "[tool] PASS: hello.txt holds '$(head -c 80 "$OUT/work/hello.txt")'"
else
  echo "[tool] FAIL: no hello.txt with 'espetero' in $OUT/work"; fail=1
fi
ext=$HOME/.cache/espetero/pi/espetero.ts
[ -f "$ext" ] && echo "extension: $ext ($(wc -c <"$ext" | tr -d ' ') bytes)" || { echo "FAIL: no $ext"; fail=1; }
echo "pi_harness_smoke: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
