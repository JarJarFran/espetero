#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
# One profiled decode step of a Qwen4 checkpoint (bench_native --q4 N --profile: every dispatch timed alone),
# its plain decode timings and the profile's JSON in OUT.
#   gputurn -x --host studio -- tests/qwen4_gguf_prof.sh MODEL OUT
cd "$(dirname "$0")/.." || exit 2
M=${1:?model} OUT=${2:?output file}
make -j"$(sysctl -n hw.ncpu)" build/bench_native > /dev/null 2>&1 || exit 2
build/bench_native "$M" --q4 32 --ctx 128 --profile > "$OUT" 2> "$OUT.err"; rc=$?
grep -v "decode profile" "$OUT" | tail -6
exit $rc
