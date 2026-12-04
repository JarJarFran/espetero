#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""LingSante KLD scoring of Espetero's hidden states against the MLX BF16 reference
(tools/lingsante_mlx_ref.py --save-ref, stream_kld's RefStore layout).

  score    REF_DIR HIDDEN.f16 CKPT --name NAME --out DIR
           HIDDEN.f16: build/kld_dump over REF_DIR/windows.npy (fp16 [n][ctx - skip][hidden], final-normed).
           The candidate's own LM head (MLX affine, or bf16) gives its logits; it is dequantized exactly in
           numpy fp32 (q * s + b with the stored bf16 scales and biases; no mx.dequantize). Reference logits:
           REF_DIR/hidden.npy x REF_DIR/lm_head (fp32). Writes DIR/NAME.json (per source and overall: mean /
           median / p99 KL(ref || cand) over the full vocabulary, top-1 agreement, PPL ratio; text GB and bpw
           of the checkpoint's stored text tensors, vision excluded) and DIR/NAME.win.npz (per window: KL sum,
           positions, source tag).
  compare  DIR A B  R = KLD(A) / KLD(B), the ratio of window-summed KLDs, per source and overall, with a
           paired window bootstrap (10,000 draws, numpy default_rng(20261124); overall stratified by source)
           and its 95 % percentile interval; the share of windows where A's mean KLD is below B's.
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

SKIP = ("model.visual.", "linear_proj.")
SEED = 20261124


def tensors(ckpt):
    """name -> (file, data offset, entry), through the index when there is one."""
    ckpt = Path(ckpt)
    heads = {}
    for f in sorted(ckpt.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            heads[f.name] = (f, 8 + n, json.loads(fh.read(n)))
    idx = ckpt / "model.safetensors.index.json"
    out = {}
    if idx.exists():
        for k, fn in json.loads(idx.read_text())["weight_map"].items():
            f, base, h = heads[fn]
            out[k] = (f, base, h[k])
    else:
        for f, base, h in heads.values():
            for k, e in h.items():
                if k != "__metadata__":
                    out[k] = (f, base, e)
    return out


def read_np(t):
    f, base, e = t
    a, b = e["data_offsets"]
    with open(f, "rb") as fh:
        fh.seek(base + a)
        raw = fh.read(b - a)
    dt = e["dtype"]
    if dt == "BF16":
        u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(e["shape"])
    return np.frombuffer(raw, {"F16": np.float16, "F32": np.float32, "U32": np.uint32, "I8": np.int8}[dt]).reshape(e["shape"])


def head_f32(ts, D):
    """The checkpoint's lm_head as fp32 [V][D]: bf16 as stored, or MLX affine dequantized exactly. Named lm_head.*
    (LingSante) or language_model.lm_head.* (Qwen4's MLX names)."""
    p = next((p for p in ("lm_head.", "language_model.lm_head.") if p + "weight" in ts), None)
    if p is None:
        raise SystemExit("the checkpoint has no lm_head.weight nor language_model.lm_head.weight")
    w = read_np(ts[p + "weight"])
    if p + "scales" not in ts:
        return np.ascontiguousarray(w, np.float32)
    s, b = read_np(ts[p + "scales"]), read_np(ts[p + "biases"])
    bits = w.shape[-1] * 32 // D
    if 32 % bits:
        raise SystemExit(f"{p}weight: {bits}-bit codes cross 32-bit words; only 2, 4 and 8 bits are unpacked here")
    g = D // s.shape[-1]
    V = w.shape[0]
    per = 32 // bits
    q = np.empty((V, D), np.float32)
    for j in range(per):  # MLX packs little-endian: value j of a word in bits [j * bits, (j + 1) * bits)
        q[:, j::per] = ((w >> np.uint32(j * bits)) & np.uint32((1 << bits) - 1)).astype(np.float32)
    q = q.reshape(V, D // g, g)
    return (q * s[:, :, None] + b[:, :, None]).reshape(V, D).astype(np.float32)


def text_bytes(ts):
    return sum(e["data_offsets"][1] - e["data_offsets"][0] for k, (_, _, e) in ts.items() if not k.startswith(SKIP))


def summary(kl_list, top1, nll, nllr, n):
    kl = np.concatenate(kl_list)
    return {"kld_mean": float(kl.mean()), "kld_median": float(np.median(kl)), "kld_p99": float(np.percentile(kl, 99)),
            "top1": top1 / n, "ppl_ratio": float(np.exp((nll - nllr) / n)), "tokens": int(n)}


def cmd_score(a):
    import mlx.core as mx
    d = Path(a.ref)
    meta = json.loads((d / "meta.json").read_text())
    ctx, skip, D = meta["ctx"], meta["skip"], meta["hidden"]
    W = np.load(d / "windows.npy")
    T = ctx - skip
    hc = np.memmap(a.hidden, np.float16, "r")
    n = hc.size // (T * D)
    if n != len(W):
        raise SystemExit(f"{a.hidden}: {n} windows, the reference has {len(W)}")
    hc = hc.reshape(n, T, D)
    hr = np.load(d / "hidden.npy", mmap_mode="r")
    ts_ref = tensors(d)
    ts = tensors(a.ckpt)
    # host copies first, then the GPU (no lazy disk reads inside GPU work); fp32 matmuls only
    Wr = mx.array(np.ascontiguousarray(read_np(ts_ref["weight"]), np.float32))
    Wc = mx.array(head_f32(ts, D))
    mx.eval(Wr, Wc)
    tags = meta["tags"][:n]
    acc = {t: {"kl": [], "top1": 0, "nll": 0.0, "nllr": 0.0, "n": 0} for t in set(tags)}
    win_kl, win_n = np.zeros(n), np.zeros(n, np.int64)
    t0 = time.time()
    for wi in range(n):
        tgt = mx.array(W[wi, skip + 1:ctx + 1].astype(np.int32))
        lr = mx.array(np.ascontiguousarray(hr[wi], np.float32)) @ Wr.T
        lc = mx.array(np.asarray(hc[wi]).astype(np.float32)) @ Wc.T
        lpr = lr - mx.logsumexp(lr, axis=-1, keepdims=True)
        lpc = lc - mx.logsumexp(lc, axis=-1, keepdims=True)
        kl = (mx.exp(lpr) * (lpr - lpc)).sum(-1)
        t1 = (mx.argmax(lc, -1) == mx.argmax(lr, -1)).sum()
        nl = -mx.take_along_axis(lpc, tgt[:, None], axis=-1).sum()
        nr = -mx.take_along_axis(lpr, tgt[:, None], axis=-1).sum()
        mx.eval(kl, t1, nl, nr)
        k = np.array(kl, np.float64)
        s = acc[tags[wi]]
        s["kl"].append(k)
        s["top1"] += int(t1)
        s["nll"] += float(nl)
        s["nllr"] += float(nr)
        s["n"] += T
        win_kl[wi], win_n[wi] = k.sum(), T
        if wi % 16 == 15:
            print(f"window {wi + 1}/{n}  {time.time() - t0:.0f} s", flush=True)
    allk = [x for s in acc.values() for x in s["kl"]]
    row = {"name": a.name, **summary(allk, sum(s["top1"] for s in acc.values()), sum(s["nll"] for s in acc.values()),
                                      sum(s["nllr"] for s in acc.values()), sum(s["n"] for s in acc.values())),
           "by_source": {t: summary(acc[t]["kl"], acc[t]["top1"], acc[t]["nll"], acc[t]["nllr"], acc[t]["n"]) for t in sorted(acc)},
           "text_gb": text_bytes(ts) / 1e9, "bpw": 8 * text_bytes(ts) / meta["ref_text_params"],
           "engine": "espetero (kld_dump, fp16 activations)", "head": "exact numpy fp32 dequantization",
           "ckpt": a.ckpt, "hidden": a.hidden, "ref": a.ref, "date": time.strftime("%Y-%m-%d %H:%M")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(row, indent=1))
    np.savez(out / f"{a.name}.win.npz", kl=win_kl, n=win_n, tag=np.array(tags))
    print(json.dumps({k: v for k, v in row.items() if k != "by_source"}))


def cmd_compare(a):
    d = Path(a.dir)
    A, B = np.load(d / f"{a.a}.win.npz"), np.load(d / f"{a.b}.win.npz")
    if list(A["tag"]) != list(B["tag"]) or not np.array_equal(A["n"], B["n"]):
        raise SystemExit("the two runs did not score the same windows")
    tags = np.array(A["tag"])
    rng = np.random.default_rng(SEED)
    out = {"a": a.a, "b": a.b, "draws": a.draws, "seed": SEED}
    groups = {t: np.flatnonzero(tags == t) for t in sorted(set(tags))}
    for name, idx in [*groups.items(), ("overall", None)]:
        if idx is None:
            ka, kb = A["kl"], B["kl"]
            draws = np.empty(a.draws)
            for i in range(a.draws):  # stratified: each source's windows resampled within the source
                pick = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups.values()])
                draws[i] = ka[pick].sum() / kb[pick].sum()
            share = float(np.mean(ka / A["n"] < kb / B["n"]))
        else:
            ka, kb = A["kl"][idx], B["kl"][idx]
            draws = np.empty(a.draws)
            for i in range(a.draws):
                pick = rng.choice(len(idx), size=len(idx), replace=True)
                draws[i] = ka[pick].sum() / kb[pick].sum()
            share = float(np.mean(ka < kb))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[name] = {"R": float(ka.sum() / kb.sum()), "ci95": [float(lo), float(hi)], "windows": int(len(ka)),
                     "share_a_better": share}
    ja, jb = json.loads((d / f"{a.a}.json").read_text()), json.loads((d / f"{a.b}.json").read_text())
    out["size_ratio"] = ja["text_gb"] / jb["text_gb"]  # text tensors as stored (hub, 24 Nov: on every result line)
    out["text_gb"] = [ja["text_gb"], jb["text_gb"]]
    print(json.dumps(out, indent=1))
    for name in [*groups, "overall"]:
        r = out[name]
        print(f"{name:8s} R {r['R']:.4f}  95 % [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]  {a.a} better on "
              f"{100 * r['share_a_better']:.0f} % of {r['windows']} windows  (size ratio {out['size_ratio']:.4f})")
    (d / f"compare-{a.a}-vs-{a.b}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("ref")
    s.add_argument("hidden")
    s.add_argument("ckpt")
    s.add_argument("--name", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("dir")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    (cmd_score if a.cmd == "score" else cmd_compare)(a)


if __name__ == "__main__":
    main()
