#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Spark-X2.5 / X2.6 (spark2_5) reference forward in numpy, for Espetero's GGUF parity checks.

A transcription of XHToken's modeling_spark.py (Spark2_5ForCausalLM.forward, batch 1, no cache,
no padding) in float32 throughout, on a llama.cpp spark2_5 GGUF's own tensors dequantized with
gguf-py: the reference runs on the very weights the engine loads, so the comparison measures the
engine (its block conversion, kernels and fp16 activations), not the quantization.

    python3 -I tools/spark_ref.py MODEL.gguf --tokens 0,1,2,... --out DIR
    python3 -I tools/spark_ref.py MODEL.gguf --random 700 --seed 1 --out DIR

Each layer: x = x + out_proj(attn(rmsnorm(x)) * sigmoid(g_proj(rmsnorm(x))) per query head), then
x = x + down(gelu_erf(gate(h)) * up(h)) with h = rmsnorm(x) (post_attention_layernorm). Sliding
layers see the last `sliding_window` positions (q - k < window) and rotate all head dims at
rope.freq_base_swa; full layers rotate the first rope.dimension_count dims (NeoX halves) at
rope.freq_base. Writes DIR/tokens.i32, DIR/meta.json, DIR/logits.f32 ([T, V]) and DIR/h<l>.f32
(the residual after layer l, [T, D]) with --hidden; tools/minicpm5_parity.py compares them with
build/logits_dump's readout of the same ids. Needs numpy and gguf-py (`pip install gguf`, or GGUF_PY=dir
holding its gguf package).
"""
import argparse
import math
import os
import sys
import time

import numpy as np


def load(path):
    if os.environ.get("GGUF_PY"):
        sys.path.insert(0, os.environ["GGUF_PY"])
    from gguf import GGUFReader
    from gguf.quants import dequantize

    r = GGUFReader(path)
    kv = {}
    for f in r.fields.values():
        if not f.types:
            continue
        v = f.contents()
        kv[f.name] = v
    if kv.get("general.architecture") != "spark2_5":
        sys.exit(f"{path}: general.architecture is {kv.get('general.architecture')!r}, not spark2_5")
    tensors = {t.name: t for t in r.tensors}

    def get(name):
        t = tensors[name]
        shape = [int(x) for x in reversed(t.shape.tolist())]  # ggml dims innermost first
        a = dequantize(t.data, t.tensor_type).astype(np.float32)
        return a.reshape(shape)

    return kv, tensors, get


def rms(x, w, eps):
    v = (x.astype(np.float64) ** 2).mean(-1, keepdims=True)
    return (x / np.sqrt(v + eps)).astype(np.float32) * w


def gelu_erf(x):
    try:
        from scipy.special import erf
    except ImportError:
        erf = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * x * (1.0 + erf(x.astype(np.float64) / math.sqrt(2.0)))).astype(np.float32)


def rope(x, pos, rot, theta):
    # x: [T, heads, HD]; NeoX halves of the first `rot` dims (modeling_spark.apply_rotary_pos_emb).
    inv = 1.0 / (theta ** (np.arange(0, rot, 2, dtype=np.float64) / rot))
    f = np.outer(pos.astype(np.float64), inv)
    c = np.cos(np.concatenate([f, f], -1)).astype(np.float32)[:, None, :]
    s = np.sin(np.concatenate([f, f], -1)).astype(np.float32)[:, None, :]
    xr, xp = x[..., :rot], x[..., rot:]
    half = rot // 2
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], -1)
    return np.concatenate([xr * c + rh * s, xp], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tokens", help="comma-separated token ids")
    ap.add_argument("--random", type=int, default=0, help="this many random ids (from 1000 to vocab - 1000)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", type=int, default=0, help="run this many layers only (no logits)")
    ap.add_argument("--hidden", action="store_true", help="also write each layer's residual")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    kv, tensors, get = load(a.model)
    A = "spark2_5."
    D = int(kv[A + "embedding_length"])
    L = int(kv[A + "block_count"])
    H = int(kv[A + "attention.head_count"])
    Hkv = int(kv[A + "attention.head_count_kv"])
    HD = int(kv[A + "attention.key_length"])
    eps = float(kv[A + "attention.layer_norm_rms_epsilon"])
    window = int(kv[A + "attention.sliding_window"])
    swa = [bool(x) for x in kv[A + "attention.sliding_window_pattern"]]
    theta_g = float(kv[A + "rope.freq_base"])
    theta_s = float(kv[A + "rope.freq_base_swa"])
    rot_g = int(kv[A + "rope.dimension_count"])
    rot_s = int(kv[A + "rope.dimension_count_swa"])

    emb = get("token_embd.weight")  # [V, D]
    V = emb.shape[0]
    if a.tokens:
        ids = np.array([int(x) for x in a.tokens.split(",")], dtype=np.int32)
    else:
        rng = np.random.default_rng(a.seed)
        ids = rng.integers(1000, V - 1000, size=a.random).astype(np.int32)
    T = len(ids)
    os.makedirs(a.out, exist_ok=True)
    ids.tofile(os.path.join(a.out, "tokens.i32"))
    import json
    with open(os.path.join(a.out, "meta.json"), "w") as f:  # what tools/minicpm5_parity.py reads
        json.dump({"V": int(V), "D": D, "layers": L, "tokens": ids.tolist()}, f)
    pos = np.arange(T)
    qpos, kpos = pos[:, None], pos[None, :]
    full_mask = np.where(kpos <= qpos, 0.0, -np.inf).astype(np.float32)
    swa_mask = np.where((kpos <= qpos) & (qpos - kpos < window), 0.0, -np.inf).astype(np.float32)

    x = emb[ids].copy()
    G = H // Hkv
    n = a.layers or L
    t0 = time.time()
    for li in range(n):
        p = f"blk.{li}."
        h = rms(x, get(p + "attn_norm.weight"), eps)
        qkv = h @ get(p + "attn_qkv.weight").T
        q = qkv[:, : H * HD].reshape(T, H, HD)
        k = qkv[:, H * HD: H * HD + Hkv * HD].reshape(T, Hkv, HD)
        v = qkv[:, H * HD + Hkv * HD:].reshape(T, Hkv, HD)
        gate = 1.0 / (1.0 + np.exp(-(h @ get(p + "attn_gate.weight").T)))  # [T, H]
        rot, theta = (rot_s, theta_s) if swa[li] else (rot_g, theta_g)
        q = rope(q, pos, rot, theta)
        k = rope(k, pos, rot, theta)
        mask = swa_mask if swa[li] else full_mask
        o = np.empty((T, H, HD), dtype=np.float32)
        for hh in range(H):
            kh, vh = k[:, hh // G], v[:, hh // G]
            s = (q[:, hh] @ kh.T) / math.sqrt(HD) + mask
            s = s - s.max(-1, keepdims=True)
            w = np.exp(s.astype(np.float64))
            w = (w / w.sum(-1, keepdims=True)).astype(np.float32)
            o[:, hh] = w @ vh
        o = o * gate[:, :, None]
        x = x + o.reshape(T, H * HD) @ get(p + "attn_output.weight").T
        h = rms(x, get(p + "ffn_norm.weight"), eps)
        m = gelu_erf(h @ get(p + "ffn_gate.weight").T) * (h @ get(p + "ffn_up.weight").T)
        x = x + m @ get(p + "ffn_down.weight").T
        if a.hidden:
            x.astype(np.float32).tofile(os.path.join(a.out, f"h{li}.f32"))
        print(f"layer {li} done ({time.time() - t0:.1f} s)", file=sys.stderr)
    if n < L:
        return
    x = rms(x, get("output_norm.weight"), eps)
    head = get("output.weight") if "output.weight" in tensors else emb
    logits = (x @ head.T).astype(np.float32)
    logits.tofile(os.path.join(a.out, "logits.f32"))
    print(f"T={T} V={V} argmax(last)={int(np.argmax(logits[-1]))} ({time.time() - t0:.1f} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
