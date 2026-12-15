#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Espetero's per-layer residuals (ESPETERO_DS4_DUMP, prefill pass p0) against tools/dsv4_ref.py's, for the
DeepSeek-V4.1 GGUF parity checks (docs/deepseek_v41.md §10):

    python3 -I tests/ref/dsv41_gguf_compare.py REF_DIR DUMP_DIR T [--logits FILE] [--max-rel 1e-3]

Per layer: the relative error ||esp - ref|| / ||ref|| over the [T, 4, D] streams and the worst row's. The causal
encoder-decoder runs the decoder layers' MoE over the rows the next layers need only, so the last layers are compared
on the last row (and, with --logits, the logits of the last position: DS4_RUN_LOGITS's first row). Exit 1 when a
relative error passes --max-rel or the argmax differs.
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("dump")
    ap.add_argument("T", type=int)
    ap.add_argument("--logits", default="")
    ap.add_argument("--max-rel", type=float, default=1e-3)
    ap.add_argument("--last-rows", type=int, default=1, help="rows compared in the decoder layers after the last KV source")
    ap.add_argument("--full-layers", type=int, default=-1, help="layers compared on every row (default: all whose dump exists)")
    a = ap.parse_args()
    bad = False
    l = 0
    while os.path.exists(os.path.join(a.ref, f"h{l}.f32")):
        r = np.fromfile(os.path.join(a.ref, f"h{l}.f32"), np.float32).reshape(a.T, 4, -1)
        f = os.path.join(a.dump, f"p0_h{l}.f32")
        if not os.path.exists(f):
            print(f"layer {l}: no dump")
            bad = True
            break
        e = np.fromfile(f, np.float32)[: r.size].reshape(r.shape)
        last = not os.path.exists(os.path.join(a.ref, f"h{l + 1}.f32")) and os.path.exists(os.path.join(a.ref, "logits.f32"))
        n = 1 if last else a.last_rows  # the last layer's MoE runs over the read-out row only
        rows = slice(0, a.T) if (a.full_layers < 0 or l < a.full_layers) and not last else slice(a.T - n, a.T)
        d = e[rows] - r[rows]
        rel = np.linalg.norm(d) / max(np.linalg.norm(r[rows]), 1e-30)
        worst = max(np.linalg.norm(d[t]) / max(np.linalg.norm(r[rows][t]), 1e-30) for t in range(d.shape[0]))
        print(f"layer {l}: rows {rows.start}..{rows.stop - 1}  rel {rel:.3e}  worst row {worst:.3e}  |h| {np.abs(r[rows]).mean():.3f}")
        bad |= not (rel <= a.max_rel)
        l += 1
    if a.logits and os.path.exists(os.path.join(a.ref, "logits.f32")):
        r = np.fromfile(os.path.join(a.ref, "logits.f32"), np.float32)
        e = np.fromfile(a.logits, np.float32)[: r.size]
        rel = np.linalg.norm(e - r) / np.linalg.norm(r)
        print(f"logits: rel {rel:.3e}  max |d| {np.abs(e - r).max():.3e}  argmax esp {int(e.argmax())} ref {int(r.argmax())}  "
              f"top5 esp {np.argsort(-e)[:5].tolist()} ref {np.argsort(-r)[:5].tolist()}")
        bad |= int(e.argmax()) != int(r.argmax()) or not (rel <= a.max_rel)
    print("FAIL" if bad else "OK")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
