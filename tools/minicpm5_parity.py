#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Compare Espetero's MiniCPM5 logits and residual rows with tools/minicpm5_ref.py's float32 reference.

    python3 -I tools/minicpm5_parity.py --ref REFDIR --engine OUT.json [--case 0] [--dump DIR] [--prompt-len P]

REFDIR: minicpm5_ref.py's output for the case's ids (tokens.i32, logits.f32, h<l>.f32).
OUT.json: build/logits_dump's output for a cases file whose case 0 (or --case) has those ids.
Each engine readout row (prefill, decode, tree, verify, split) is matched to its reference row and
reported as: argmax agreement (and the reference's top-2 margin where they differ), the log-sum-exp
difference, the largest |logit difference| over the engine's top entries, and the KL divergence
KL(ref || engine) over the reference's top 64 tokens (each engine log-probability from its top list;
a token missing there is counted at the engine's smallest listed logit, an upper bound).
--dump DIR: the engine's ESPETERO_MCP5_DUMP rows of the prefill (P1_h<l>.f32, [P, D]) against h<l>.f32.
"""
import argparse
import json
import os

import numpy as np


def ref_rows(ref, V):
    lg = np.fromfile(os.path.join(ref, "logits.f32"), dtype=np.float32)
    return lg.reshape(-1, V)


def lse(x):
    m = x.max()
    return float(m + np.log(np.exp(x.astype(np.float64) - m).sum()))


def compare_row(r, e):
    top = e["top"]
    eid = np.array([t[0] for t in top])
    elg = np.array([t[1] for t in top], dtype=np.float64)
    e_lse = e["lse"]
    r_lse = lse(r)
    out = {"argmax_ok": int(np.argmax(r)) == e["argmax"], "dlse": e_lse - r_lse,
           "dlogit": float(np.abs(elg - r[eid]).max())}
    srt = np.argsort(-r)
    out["margin"] = float(r[srt[0]] - r[srt[1]])
    rp = np.exp(r[srt[:64]].astype(np.float64) - r_lse)
    lut = dict(zip(eid.tolist(), elg.tolist()))
    floor = elg.min()
    ep = np.array([lut.get(int(i), floor) for i in srt[:64]]) - e_lse
    out["kl"] = float((rp * (np.log(rp) - ep)).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, help="the case's P (default: the ids less the engine's decode rows)")
    ap.add_argument("--dump")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.ref, "meta.json")))
    V, D = meta["V"], meta["D"]
    R = ref_rows(a.ref, V)
    eng = json.load(open(a.engine))
    cs = eng["cases"][a.case]
    P = a.prompt_len or cs.get("prompt_len") or len(meta["tokens"]) - len(cs.get("decode", []))
    rows = []  # (pass, ref row, engine row)
    if "prefill" in cs:
        rows.append(("prefill", P - 1, cs["prefill"]))
    for j, e in enumerate(cs.get("decode", [])):
        rows.append((f"decode{j}", P + j, e))
    for j, e in enumerate(cs.get("tree", [])):
        rows.append((f"tree{j}", P - 1 + j, e))
    for j, e in enumerate(cs.get("verify", [])):
        rows.append((f"verify{j}", P + j, e))
    for j, e in enumerate(cs.get("split", [])):
        rows.append((f"split{j}", P - 1 + j, e))
    worst = {"kl": 0.0, "dlogit": 0.0, "dlse": 0.0}
    bad = []
    for name, ri, e in rows:
        if ri >= R.shape[0]:
            continue
        c = compare_row(R[ri], e)
        for k in worst:
            worst[k] = max(worst[k], abs(c[k]))
        if not c["argmax_ok"]:
            bad.append((name, ri, c["margin"]))
        print(f"{name:10s} row {ri:4d}  argmax {'ok ' if c['argmax_ok'] else 'DIFF'}  margin {c['margin']:.4f}  "
              f"dlse {c['dlse']:+.2e}  max|dlogit| {c['dlogit']:.3e}  KL {c['kl']:.2e}")
    print(f"rows {len(rows)}  argmax differences {len(bad)} {bad}  worst KL {worst['kl']:.3e}  "
          f"worst |dlogit| {worst['dlogit']:.3e}  worst |dlse| {worst['dlse']:.3e}")
    if a.dump:
        for l in range(meta["layers"]):
            ef = os.path.join(a.dump, f"P1_h{l}.f32")
            if not os.path.exists(ef):
                break
            eh = np.fromfile(ef, dtype=np.float32).reshape(-1, D)
            rh = np.fromfile(os.path.join(a.ref, f"h{l}.f32"), dtype=np.float32).reshape(-1, D)[: eh.shape[0]]
            d = eh - rh
            print(f"layer {l:2d}  max|ref| {np.abs(rh).max():9.3f}  max|diff| {np.abs(d).max():.3e}  "
                  f"rel rms {np.sqrt((d * d).mean() / (rh * rh).mean()):.3e}")


if __name__ == "__main__":
    main()
