#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""MiniCPM5 MoE (minicpm5_moe, MiniCPM5-15B-A2.5B) reference forward in numpy, for Espetero's parity checks.

A transcription of transformers' modeling_minicpm5_moe.py (MiniCPM5MoeForCausalLM.forward, batch 1, no
cache, no padding), read as a specification and never run:
  * every layer: RMSNorm (weight * x, no +1), gated GQA attention, residual, RMSNorm, MLP, residual;
  * attention: the checkpoint's q_proj is transformers' q_gate_proj, [2 H HD, D], per head [q HD | gate HD];
    k_proj / v_proj [Hkv HD, D]; no q/k norm; RoPE rotate_half over the whole head (theta rope_theta);
    causal softmax in float32 at scale HD^-0.5; out = attn * sigmoid(gate), then o_proj;
  * layers < first_k_dense_replace: a SwiGLU MLP (intermediate_size);
  * the others: fp32 router logits, scores = sigmoid, chosen by scores + e_score_correction_bias
    (n_group groups, topk_group of them, each scored by the sum of its top 2), top num_experts_per_tok,
    weights = the chosen scores / (their sum + 1e-20) * routed_scaling_factor; the routed SwiGLU experts
    (moe_intermediate_size) plus one ungated shared expert (moe_intermediate_size * n_shared_experts);
  * final RMSNorm, lm_head (untied unless tie_word_embeddings).
Weights are the checkpoint's bf16 tensors, run in float32 throughout.

    python3 -I tools/minicpm5_ref.py SNAPSHOT_DIR (--tokens 1,2,3 | --text "..." [--chat]) [--layers N] [--out DIR]

Writes DIR/tokens.i32, DIR/h<l>.f32 (residual stream after layer l, [T, D]), DIR/route<l>.i32 ([T, k],
each row's routed experts sorted ascending; MoE layers) and, with all layers, DIR/logits.f32 ([T, V]).
Needs numpy (and the tokenizers package for --text).
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np


class Ckpt:
    def __init__(self, d):
        idx_path = os.path.join(d, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx_path))["weight_map"].values())) if os.path.exists(idx_path) else ["model.safetensors"]
        self.loc, self.maps = {}, {}
        for f in files:
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            self.maps[f] = np.memmap(path, dtype=np.uint8, mode="r")
            for k, v in h.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.loc[k] = (f, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])

    def has(self, name):
        return name in self.loc

    def raw(self, name):
        f, a, b, dt, shape = self.loc[name]
        return self.maps[f][a:b], dt, shape

    def get(self, name):
        buf, dt, shape = self.raw(name)
        if dt == "BF16":
            x = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            x = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            x = np.frombuffer(buf, dtype=np.float32).copy()
        else:
            raise SystemExit(f"{name}: unexpected dtype {dt}")
        return x.reshape(shape)

    def rows(self, name, ids):  # rows of a [N, D] matrix (the embedding) without reading the rest
        buf, dt, shape = self.raw(name)
        if dt != "BF16":
            return self.get(name)[ids]
        m = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return (m[ids].astype(np.uint32) << 16).view(np.float32)


def rmsnorm(x, w, eps):
    v = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(v + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def swiglu(ck, p, x):
    g = x @ ck.get(p + "gate_proj.weight").T
    u = x @ ck.get(p + "up_proj.weight").T
    return (silu(g) * u) @ ck.get(p + "down_proj.weight").T


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def attention(ck, p, x, cfg, cos, sin):
    T = x.shape[0]
    H, Hkv, HD = cfg["H"], cfg["Hkv"], cfg["HD"]
    qg = (x @ ck.get(p + "self_attn.q_proj.weight").T).reshape(T, H, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:].reshape(T, H * HD)
    k = (x @ ck.get(p + "self_attn.k_proj.weight").T).reshape(T, Hkv, HD)
    v = (x @ ck.get(p + "self_attn.v_proj.weight").T).reshape(T, Hkv, HD)
    q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
    k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    G = H // Hkv
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
    out = np.empty((T, H, HD), dtype=np.float32)
    scale = HD ** -0.5
    for h in range(H):
        kv = h // G
        s = (q[:, h, :] @ k[:, kv, :].T) * scale + mask
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s)
        a = e / e.sum(axis=-1, keepdims=True)
        out[:, h, :] = a @ v[:, kv, :]
    o = out.reshape(T, H * HD) * sigmoid(gate)
    return o @ ck.get(p + "self_attn.o_proj.weight").T


def moe(ck, p, x, cfg):
    T, D = x.shape
    E, k = cfg["E"], cfg["k"]
    logits = x.astype(np.float32) @ ck.get(p + "mlp.gate.weight").astype(np.float32).T
    scores = sigmoid(logits)
    choice = scores + ck.get(p + "mlp.gate.e_score_correction_bias").astype(np.float32)[None, :]
    ng, tg = cfg["n_group"], cfg["topk_group"]
    if ng > 1:
        gs = np.sort(choice.reshape(T, ng, E // ng), axis=-1)[..., -2:].sum(-1)
        keep = np.argsort(-gs, axis=-1, kind="stable")[:, :tg]
        gm = np.zeros((T, ng), dtype=bool)
        np.put_along_axis(gm, keep, True, axis=1)
        choice = np.where(np.repeat(gm, E // ng, axis=1), choice, -np.inf)
    idx = np.argsort(-choice, axis=-1, kind="stable")[:, :k]
    w = np.take_along_axis(scores, idx, axis=1)
    w = w / (w.sum(-1, keepdims=True) + 1e-20) * cfg["route_scale"]
    y = np.zeros((T, D), dtype=np.float32)
    for e in np.unique(idx):
        rows, slots = np.nonzero(idx == e)
        y[rows] += swiglu(ck, f"{p}mlp.experts.{e}.", x[rows]) * w[rows, slots][:, None]
    y += swiglu(ck, p + "mlp.shared_experts.", x)
    return y, np.sort(idx, axis=-1).astype(np.int32)


def read_cfg(d):
    c = json.load(open(os.path.join(d, "config.json")))
    t = c.get("text_config") or c
    assert t.get("model_type", c.get("model_type")) == "minicpm5_moe", "not a minicpm5_moe checkpoint"
    assert t.get("use_gated_attention", True) and not t.get("attention_bias", False) and t.get("norm_topk_prob", True)
    rp = t.get("rope_parameters") or t.get("rope_scaling") or {}
    assert rp.get("rope_type", rp.get("type", "default")) == "default", "RoPE type"
    n_dense = t.get("first_k_dense_replace", 1)
    if "mlp_layer_types" in t and "first_k_dense_replace" not in t:
        n_dense = 0
        while n_dense < len(t["mlp_layer_types"]) and t["mlp_layer_types"][n_dense] == "dense":
            n_dense += 1
    H = t["num_attention_heads"]
    return dict(D=t["hidden_size"], L=t["num_hidden_layers"], H=H, Hkv=t["num_key_value_heads"],
                HD=t.get("head_dim", t["hidden_size"] // H), V=t["vocab_size"], eps=t.get("rms_norm_eps", 1e-6),
                E=t["n_routed_experts"], k=t["num_experts_per_tok"], n_group=t.get("n_group", 1),
                topk_group=t.get("topk_group", 1), route_scale=t.get("routed_scaling_factor", 3.66),
                n_dense=n_dense, theta=rp.get("rope_theta", t.get("rope_theta", 5e6)),
                tie=t.get("tie_word_embeddings", c.get("tie_word_embeddings", False)))


def encode(d, text, chat):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    if chat:  # the template's rendering of one user turn, thinking on (chat_template.jinja)
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return tok.encode(text, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tokens", help="comma-separated token ids")
    ap.add_argument("--text", help="text to encode with the checkpoint's tokenizer.json")
    ap.add_argument("--chat", action="store_true", help="--text as one user turn of the chat template")
    ap.add_argument("--layers", type=int, default=0, help="first N layers (default: all)")
    ap.add_argument("--out", default="minicpm5_ref_out")
    a = ap.parse_args()
    cfg = read_cfg(a.model)
    ck = Ckpt(a.model)
    if a.tokens:
        ids = [int(x) for x in a.tokens.split(",") if x.strip()]
    elif a.text is not None:
        ids = encode(a.model, a.text, a.chat)
    else:
        raise SystemExit("--tokens or --text")
    os.makedirs(a.out, exist_ok=True)
    np.asarray(ids, dtype=np.int32).tofile(os.path.join(a.out, "tokens.i32"))
    T, HD = len(ids), cfg["HD"]
    nl = a.layers or cfg["L"]
    inv = cfg["theta"] ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    fr = np.outer(np.arange(T, dtype=np.float64), inv)
    emb = np.concatenate([fr, fr], axis=-1)
    cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
    h = ck.rows("model.embed_tokens.weight", np.asarray(ids))
    h.astype(np.float32).tofile(os.path.join(a.out, "emb.f32"))
    t0 = time.time()
    for l in range(nl):
        p = f"model.layers.{l}."
        x = rmsnorm(h, ck.get(p + "input_layernorm.weight"), cfg["eps"])
        h = h + attention(ck, p, x, cfg, cos, sin)
        x = rmsnorm(h, ck.get(p + "post_attention_layernorm.weight"), cfg["eps"])
        if l < cfg["n_dense"]:
            h = h + swiglu(ck, p + "mlp.", x)
        else:
            y, r = moe(ck, p, x, cfg)
            r.tofile(os.path.join(a.out, f"route{l}.i32"))
            h = h + y
        h.astype(np.float32).tofile(os.path.join(a.out, f"h{l}.f32"))
        print(f"[ref] layer {l}: |h| max {np.abs(h).max():.4g} ({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
    if nl == cfg["L"]:
        x = rmsnorm(h, ck.get("model.norm.weight"), cfg["eps"])
        head = ck.get("model.embed_tokens.weight" if cfg["tie"] or not ck.has("lm_head.weight") else "lm_head.weight")
        logits = (x @ head.T).astype(np.float32)
        logits.tofile(os.path.join(a.out, "logits.f32"))
        print("[ref] argmax:", ",".join(str(int(i)) for i in logits.argmax(-1)), file=sys.stderr)
    json.dump({"tokens": ids, "layers": nl, **{k: v for k, v in cfg.items()}}, open(os.path.join(a.out, "meta.json"), "w"))


if __name__ == "__main__":
    main()
