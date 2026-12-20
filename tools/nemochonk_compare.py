#!/usr/bin/env python3
"""Compare build/nemochonk_run's dumps with tools/nemochonk_ref.py --dump (docs/nemochonk.md).

  nemochonk_compare.py REF_DIR OUT_DIR [--blocks N]

Per block: the residual streams' worst row error relative to the row's norm; then the logits (max abs diff,
argmax agreement) and, when both dumped them, the MTP logits.
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    a = ap.parse_args()
    b = 0
    worst = 0.0
    while os.path.exists(os.path.join(a.ref, f"block{b:02d}.npy")) and os.path.exists(os.path.join(a.out, f"h{b}.f32")):
        r = np.load(os.path.join(a.ref, f"block{b:02d}.npy")).astype(np.float64)
        e = np.fromfile(os.path.join(a.out, f"h{b}.f32"), np.float32).astype(np.float64).reshape(r.shape)
        rel = np.linalg.norm(e - r, axis=-1) / np.maximum(np.linalg.norm(r, axis=-1), 1e-30)
        worst = max(worst, rel.max())
        print(f"block {b:2d}: worst row {rel.max():.3e} mean {rel.mean():.3e}")
        b += 1
    if b == 0:
        sys.exit("no common block dumps")
    for name, ref_name in (("logits.f32", "logits.npy"), ("mtp_logits.f32", "mtp_logits.npy")):
        rp, ep = os.path.join(a.ref, ref_name), os.path.join(a.out, name)
        if not (os.path.exists(rp) and os.path.exists(ep)):
            continue
        r = np.load(rp).astype(np.float64)
        e = np.fromfile(ep, np.float32).astype(np.float64)
        e = e.reshape(-1, r.shape[-1])[-r.shape[0]:]
        n = min(len(r), len(e))
        r, e = r[-n:], e[-n:]
        agree = (r.argmax(-1) == e.argmax(-1)).mean()
        print(f"{name}: max abs diff {np.abs(e - r).max():.4e}, rows {n}, argmax agreement {agree:.4f}")
    print(f"worst block row error {worst:.3e}")


if __name__ == "__main__":
    main()
