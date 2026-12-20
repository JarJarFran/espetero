#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Muse Glimmer 1.5 (muse_glimmer) reference forward in numpy, for Espetero's parity checks.

A transcription of transformers' modeling_muse_glimmer.py (MuseGlimmerForConditionalGeneration.forward,
batch 1, no cache, no padding, text only), read as a specification and never run:
  * embeddings: the embed_tokens rows through a weightless RMSNorm (x * (mean(x^2) + eps)^-0.5);
  * every layer: h += post_attention_layernorm(attn(input_layernorm(h)));
                 h += post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h)));
    the four norms are centred RMSNorms, x * rsqrt(mean(x^2) + eps) * (1 + w), the two post-norms with
    post_norm_eps, the others with rms_norm_eps;
  * attention: q, k, v projections (no bias); a weightless per-head RMSNorm of q and k (rms_norm_eps), q
    times qk_scale_factor; RoPE (rotate_half over the whole head, rope_theta) where layer_rope_theta is
    non-zero, none where it is 0 (NoPE); causal softmax in float32 at scale head_dim^-0.5, sliding layers
    limited to keys with i - j < sliding_window; out = attn * sigmoid(gate_proj(x)), then o_proj;
  * MLP: down(silu(gate(x)) * up(x));
  * final norm: a plain RMSNorm (x * w), lm_head (untied), logits * output_multiplier, then
    final_logit_softcapping * tanh(logits / final_logit_softcapping).
Weights are the checkpoint's bf16 tensors, run in float32 throughout.

    python3 -I tools/muse_glimmer_ref.py SNAPSHOT_DIR (--tokens 1,2,3 | --text "..." [--chat]) [--layers N] [--out DIR]

Writes DIR/tokens.i32, DIR/emb.f32 (the normed embeddings, [T, D]), DIR/h<l>.f32 (residual stream after
layer l, [T, D]) and, with all layers, DIR/logits.f32 ([T, V]). Needs numpy (and the tokenizers package
for --text).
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


def rms(x, eps):  # MuseGlimmerRMSNorm without a scale
    return x * np.power(np.mean(x * x, axis=-1, keepdims=True) + eps, -0.5)


def centred(x, w, eps):  # MuseGlimmerTextCenteredRMSNorm
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (1.0 + w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def attention(ck, p, x, cfg, cos, sin, sliding):
    T = x.shape[0]
    H, Hkv, HD = cfg["H"], cfg["Hkv"], cfg["HD"]
    a = p + "self_attn."
    q = (x @ ck.get(a + "q_proj.weight").T).reshape(T, H, HD)
    k = (x @ ck.get(a + "k_proj.weight").T).reshape(T, Hkv, HD)
    v = (x @ ck.get(a + "v_proj.weight").T).reshape(T, Hkv, HD)
    q = rms(q, cfg["eps"]) * cfg["qk_scale"]
    k = rms(k, cfg["eps"])
    if cos is not None:
        q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
        k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    G = H // Hkv
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    vis = j <= i
    if sliding:
        vis &= (i - j) < cfg["window"]
    mask = np.where(vis, 0.0, -np.inf).astype(np.float32)
    out = np.empty((T, H, HD), dtype=np.float32)
    scale = HD ** -0.5
    for h in range(H):
        kv = h // G
        s = (q[:, h, :] @ k[:, kv, :].T) * scale + mask
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s)
        out[:, h, :] = (e / e.sum(axis=-1, keepdims=True)) @ v[:, kv, :]
    o = out.reshape(T, H * HD) * sigmoid(x @ ck.get(a + "gate_proj.weight").T)
    return o @ ck.get(a + "o_proj.weight").T


def mlp(ck, p, x):
    g = x @ ck.get(p + "mlp.gate_proj.weight").T
    u = x @ ck.get(p + "mlp.up_proj.weight").T
    return (silu(g) * u) @ ck.get(p + "mlp.down_proj.weight").T


def read_cfg(d):
    c = json.load(open(os.path.join(d, "config.json")))
    t = c.get("text_config") or c
    assert t.get("model_type", c.get("model_type")) in ("muse_glimmer_text", "muse_glimmer"), "not a muse_glimmer checkpoint"
    rp = t.get("rope_parameters") or {}
    assert rp.get("rope_type", "default") == "default", "RoPE type"
    theta = rp.get("rope_theta", 500000.0)
    L = t.get("num_hidden_layers", 52)
    types = t.get("layer_types") or ["full_attention" if (L - 1 - i) % 4 == 0 else "sliding_attention" for i in range(L)]
    thetas = t.get("layer_rope_theta") or [0 if (L - 1 - i) % 4 == 0 else theta for i in range(L)]
    H = t.get("num_attention_heads", 32)
    return dict(D=t["hidden_size"], L=L, H=H, Hkv=t.get("num_key_value_heads", 2), HD=t.get("head_dim", 128),
                V=t["vocab_size"], eps=t.get("rms_norm_eps", 1e-5), post_eps=t.get("post_norm_eps", 1e-8),
                qk_scale=t.get("qk_scale_factor", 3.87), mult=t.get("output_multiplier", 0.19611613513818404),
                cap=t.get("final_logit_softcapping", 20.0), window=t.get("sliding_window", 2048),
                types=types, thetas=thetas, tie=t.get("tie_word_embeddings", False))


def encode(d, text, chat):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    if chat:  # one user turn of chat_template.jinja (no system text of the caller), generation prompt
        sys_text = ("You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                    "Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n"
                    "Use the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                    "including messages sent to the user before or between tool calls.\n"
                    "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
                    "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
                    "\n# Valid recipients: \"self\", \"commentary\", \"user\".")
        text = (f"<|begin_of_text|><|start|>system<|message|>{sys_text}<|eot|>"
                f"<|start|>user<|message|>{text}<|eot|><|start|>assistant")
    return tok.encode(text, add_special_tokens=False).ids


def prefix(ck):
    return "model.language_model." if ck.has("model.language_model.embed_tokens.weight") else "model."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tokens", help="comma-separated token ids")
    ap.add_argument("--text", help="text to encode with the checkpoint's tokenizer.json")
    ap.add_argument("--chat", action="store_true", help="--text as one user turn of the chat template (effort low)")
    ap.add_argument("--layers", type=int, default=0, help="first N layers (default: all)")
    ap.add_argument("--out", default="muse_glimmer_ref_out")
    a = ap.parse_args()
    cfg = read_cfg(a.model)
    ck = Ckpt(a.model)
    pre = prefix(ck)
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
    h = rms(ck.rows(pre + "embed_tokens.weight", np.asarray(ids)), cfg["eps"])
    h.astype(np.float32).tofile(os.path.join(a.out, "emb.f32"))
    tables = {}

    def rope(theta):
        if theta not in tables:
            inv = theta ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
            fr = np.outer(np.arange(T, dtype=np.float64), inv)
            emb = np.concatenate([fr, fr], axis=-1)
            tables[theta] = (np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32))
        return tables[theta]

    t0 = time.time()
    for l in range(nl):
        p = f"{pre}layers.{l}."
        th = cfg["thetas"][l]
        cos, sin = rope(th) if th else (None, None)
        sliding = cfg["types"][l] == "sliding_attention"
        x = centred(h, ck.get(p + "input_layernorm.weight"), cfg["eps"])
        y = attention(ck, p, x, cfg, cos, sin, sliding)
        h = h + centred(y, ck.get(p + "post_attention_layernorm.weight"), cfg["post_eps"])
        x = centred(h, ck.get(p + "pre_feedforward_layernorm.weight"), cfg["eps"])
        h = h + centred(mlp(ck, p, x), ck.get(p + "post_feedforward_layernorm.weight"), cfg["post_eps"])
        h.astype(np.float32).tofile(os.path.join(a.out, f"h{l}.f32"))
        print(f"[ref] layer {l} ({'sliding' if sliding else 'global'}): |h| max {np.abs(h).max():.4g} "
              f"({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
    if nl == cfg["L"]:
        x = rms(h, cfg["eps"]) * ck.get(pre + "norm.weight")
        head = ck.get(pre + "embed_tokens.weight" if cfg["tie"] else "lm_head.weight")
        logits = (x @ head.T) * cfg["mult"]
        logits = (cfg["cap"] * np.tanh(logits / cfg["cap"])).astype(np.float32)
        logits.tofile(os.path.join(a.out, "logits.f32"))
        print("[ref] argmax:", ",".join(str(int(i)) for i in logits.argmax(-1)), file=sys.stderr)
    meta = {k: v for k, v in cfg.items() if k not in ("types", "thetas")}
    json.dump({"tokens": ids, "layers": nl, **meta}, open(os.path.join(a.out, "meta.json"), "w"))


if __name__ == "__main__":
    main()
