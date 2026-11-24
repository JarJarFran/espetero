#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""LingSante-3.1-air-VL (bailing_moe_v3_vl) text reference forward in numpy, for Espetero's parity checks.

A transcription of the repository's modeling_bailing_moe_v3_vl.py (BailingMoeV3Model.forward, batch 1,
no cache, no padding), read as a specification and never run, with these decisions
(docs/lingsante.md, spec notes of 2026-11-23):
  * attention is always causal (vLLM / SGLang; the HF sdpa path may drop the mask);
  * KDA (fla's kimi delta attention): gate g = lb * sigmoid(exp(A_log) * (f + dt_bias)), lb = -5,
    in every mode; q, k L2-normed (eps 1e-6 under the sqrt), q scaled by 128^-0.5; per step decay,
    delta rule with beta = sigmoid(b), o = S^T q; output RMSNorm per head * w * sigmoid(g_proj x);
  * MLA (DeepSeek-V3 shape, no q_lora): q 192 = nope 128 + rope 64, latent 512 + rope key 64,
    kv_b -> k_nope 128 + v 128, interleaved-pair RoPE on the 64 rope dims, scale 192^-0.5,
    a head-wise sigmoid gate (g_proj) before the output projection;
  * multimodal RoPE: positions [3, T] (t, h, w); with mrope_section [T, H, W] the first H+W of the 32
    frequencies alternate h (even) / w (odd) and the last T use t. Text-only rows are equal, so it
    reduces to plain RoPE;
  * MoE: fp32 sigmoid router, expert_bias for the selection only, 8 groups of 64 (group score = sum of
    its top-2), top-4 groups, top-8 experts, weights = unbiased scores normalised * 2.5, plus an
    ungated shared expert; SwiGLU limit L (0 = none): silu(gate).clamp(max=L) * up.clamp(-L, L).
Weights are the checkpoint's bf16 tensors, run in float32 throughout.

    python3 -I tools/lingsante_ref.py SNAPSHOT_DIR --tokens 1,2,3 [--layers N] [--out DIR]

Writes DIR/h<l>.f32 (residual stream after layer l, [T, D]), DIR/a<l>.f32 and DIR/f<l>.f32 (attention
and MLP outputs), DIR/route<l>.i32 ([T, 8], MoE layers) and, with all layers, DIR/logits.f32 ([T, V]).
--names lists the checkpoint's tensor names under a layer and exits (for the MLA names, which the
spec reading did not see). Needs numpy only.
"""
import argparse
import json
import re
import os
import struct
import sys
import time

import numpy as np


class Ckpt:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.loc, self.maps = {}, {}
        for f in sorted(set(idx.values())):
            path = os.path.join(d, f)
            if not os.path.exists(path):
                continue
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

    def get(self, name):
        if name not in self.loc:
            raise KeyError(f"{name}: not in the checkpoint")
        f, a, b, dt, shape = self.loc[name]
        r = self.maps[f][a:b]
        if dt == "BF16":
            return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F32":
            return np.array(r.view(np.float32).reshape(shape))
        if dt == "F16":
            return r.view(np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"{name}: dtype {dt}")


class MlxCkpt(Ckpt):
    """tools/lingsante_convert.py output read back as fp32: affine-quantized matrices dequantized by
    mlx.core.dequantize on the CPU (group and bits from config["quantization"], per-path overrides first),
    and the stacked experts (mlp.switch_mlp.*_proj [E, out, in]) served under the BF16 names
    mlp.experts.<e>.*_proj.weight, one expert at a time. So the reference runs on exactly the weights the
    engine serves, and its distance to the BF16 reference is the quantization's alone."""

    EXP = re.compile(r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")

    def __init__(self, d):
        super().__init__(d)
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        self.mx = mx
        q = json.load(open(os.path.join(d, "config.json"))).get("quantization") or {}
        self.qdef = (q.get("group_size", 64), q.get("bits", 4))
        self.qover = {k: (v["group_size"], v["bits"]) for k, v in q.items() if isinstance(v, dict)}

    def has(self, name):
        return name in self.loc or self.EXP.match(name) is not None

    def raw(self, name, e=None):
        # e: one expert of a stacked [E, ...] tensor (its bytes only)
        f, a, b, dt, shape = self.loc[name]
        if e is not None:
            n = (b - a) // shape[0]
            a, b, shape = a + e * n, a + (e + 1) * n, shape[1:]
        return np.array(self.maps[f][a:b]), dt, shape

    def mxa(self, name, e=None):
        r, dt, shape = self.raw(name, e)
        mx = self.mx
        if dt == "U32":
            x = mx.array(r.view(np.uint32).reshape(shape))
        elif dt == "BF16":
            x = mx.array(r.view(np.uint16).reshape(shape)).view(mx.bfloat16)
        else:
            raise ValueError(f"{name}: dtype {dt}")
        return x

    def deq(self, base, sl=None):
        # mx.dequantize returns the scales' dtype: with the file's bf16 scales the weights would come out
        # bf16-rounded (4e-3 relative error per weight). Scales and biases go in as float32, so the weights are
        # the exact dequantization. LINGSANTE_REF_DEQ_BF16=1 restores the old bf16 output (refq6-full, 23 Nov).
        g, bits = self.qover.get(base, self.qdef)
        mx = self.mx
        s, b = self.mxa(base + ".scales", sl), self.mxa(base + ".biases", sl)
        if os.environ.get("LINGSANTE_REF_DEQ_BF16") != "1":
            s, b = s.astype(mx.float32), b.astype(mx.float32)
        w = mx.dequantize(self.mxa(base + ".weight", sl), s, b, group_size=g, bits=bits)
        return np.array(w.astype(mx.float32))

    def get(self, name):
        m = self.EXP.match(name)
        if m:
            return self.deq(f"{m.group(1)}.switch_mlp.{m.group(3)}_proj", int(m.group(2)))
        if name.endswith(".weight") and name[:-7] + ".scales" in self.loc:
            return self.deq(name[:-7])
        return super().get(name)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def silu(x):
    return (x * sigmoid(x)).astype(np.float32)


def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(eps))
    return (y if w is None else w * y).astype(np.float32)


def softmax(x, axis=-1):
    m = x.max(axis, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis, keepdims=True)).astype(np.float32)


class Ref:
    def __init__(self, d, mlx=False):
        self.ck = MlxCkpt(d) if mlx else Ckpt(d)
        root = json.load(open(os.path.join(d, "config.json")))
        tc = root.get("text_config", root)
        self.root, self.c = root, tc
        self.D, self.L, self.eps = tc["hidden_size"], tc["num_hidden_layers"], tc["rms_norm_eps"]
        g = tc.get("layer_group_size", 6)
        # modeling: attention if (i+1) % g == 0 or i >= L // g * g, else linear (KDA)
        self.mla = [(i + 1) % g == 0 or i >= self.L // g * g for i in range(self.L)]
        self.moe = [i >= tc.get("first_k_dense_replace", 0) for i in range(self.L)]
        self.H = tc["num_attention_heads"]
        self.NOPE, self.ROPE, self.VD = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
        self.KVR = tc["kv_lora_rank"]
        self.kH, self.kD = self.H, tc.get("head_dim", 128)  # KDA: 32 heads of 128 (q/k/v_proj 2560 -> 4096)
        self.lb = tc.get("kda_lower_bound", -5.0)
        self.E, self.K = tc["num_experts"], tc["num_experts_per_tok"]
        self.ng, self.tg, self.rs = tc.get("n_group", 1), tc.get("topk_group", 1), tc["routed_scaling_factor"]
        n = self.L
        self.lim_e = (tc.get("expert_swiglu_limit_list") or [0] * n)
        self.lim_s = (tc.get("share_expert_swiglu_limit_list") or [0] * n)
        assert len(self.lim_e) == n and len(self.lim_s) == n, "swiglu limit lists must have one entry per layer"
        self.theta = tc.get("rope_theta", 6e6)
        self.msec = root.get("mrope_section") or tc.get("mrope_section") or [self.ROPE // 2, 0, 0]
        assert sum(self.msec) == self.ROPE // 2, f"mrope_section {self.msec} must sum to {self.ROPE // 2}"
        self.pfx = "model."
        self.force_routes = None  # a directory with route<l>.i32: the MoE layers use those experts

    def v(self, name):
        return self.ck.get(name).astype(np.float32)

    def lin(self, x, name, bias=False):
        y = x.astype(np.float32) @ self.v(name + ".weight").T
        if bias:
            y = y + self.v(name + ".bias")
        return y.astype(np.float32)

    def P(self, l):
        return f"{self.pfx}layers.{l}."

    # ---- KDA
    def kda(self, x, l):
        p = self.P(l) + "attention."
        T = x.shape[0]
        H, Dk = self.kH, self.kD

        def conv(z, name):  # depthwise causal conv, kernel W, no bias, then SiLU
            w = self.v(p + name + ".weight").reshape(z.shape[1], -1)  # [C, W]
            W = w.shape[1]
            zp = np.concatenate([np.zeros((W - 1, z.shape[1]), np.float32), z], 0)
            out = sum(zp[i:i + T] * w[:, i] for i in range(W))
            return silu(out.astype(np.float32))

        q = conv(self.lin(x, p + "q_proj"), "q_conv1d").reshape(T, H, Dk)
        k = conv(self.lin(x, p + "k_proj"), "k_conv1d").reshape(T, H, Dk)
        v = conv(self.lin(x, p + "v_proj"), "v_conv1d").reshape(T, H, Dk)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6))
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
        q = (q * np.float32(Dk ** -0.5)).astype(np.float32)
        f = self.lin(x, p + "f_proj").reshape(T, H, Dk) + self.v(p + "dt_bias").reshape(H, Dk)
        A = np.exp(self.v(p + "A_log").reshape(H))
        g = (np.float32(self.lb) * sigmoid(A[None, :, None] * f)).astype(np.float32)  # [T, H, Dk]
        beta = sigmoid(self.lin(x, p + "b_proj"))  # [T, H]
        S = np.zeros((H, Dk, Dk), np.float32)
        o = np.zeros((T, H, Dk), np.float32)
        for t in range(T):
            S = S * np.exp(g[t])[:, :, None]
            kv = np.einsum("hkv,hk->hv", S, k[t])
            S = S + k[t][:, :, None] * ((v[t] - kv) * beta[t][:, None])[:, None, :]
            o[t] = np.einsum("hkv,hk->hv", S, q[t])
        z = self.lin(x, p + "g_proj").reshape(T, H, Dk)
        out = rmsnorm(o, self.v(p + "o_norm.weight"), 1e-6) * sigmoid(z)
        return self.lin(out.reshape(T, H * Dk), p + "o_proj")

    # ---- RoPE on interleaved pairs, with the multimodal frequency map
    def rope(self, x, pos3):
        """x [T, h, 64]; pos3 [3, T] (t, h, w)."""
        R = self.ROPE
        inv = 1.0 / (self.theta ** (np.arange(0, R, 2, dtype=np.float64) / R))  # [32]
        st, sh, sw = self.msec
        row = np.zeros(R // 2, np.int64)
        sp = sh + sw
        row[:sp] = np.where(np.arange(sp) % 2 == 0, 1, 2)  # even -> h, odd -> w
        row[sp:] = 0  # t
        ang = pos3[row, :].T.astype(np.float64) * inv[None, :]  # [T, 32]
        c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
        xe, xo = x[..., 0::2], x[..., 1::2]
        y = np.empty_like(x)
        y[..., 0::2] = xe * c - xo * s
        y[..., 1::2] = xo * c + xe * s
        return y

    # ---- MLA
    def mla_attn(self, x, l, pos3):
        p = self.P(l) + "attention."
        T, H, NOPE, ROPE, VD = x.shape[0], self.H, self.NOPE, self.ROPE, self.VD
        q = self.lin(x, p + "q_proj").reshape(T, H, NOPE + ROPE)
        kva = self.lin(x, p + "kv_a_proj_with_mqa")  # [T, 512 + 64]
        c = rmsnorm(kva[:, :self.KVR], self.v(p + "kv_a_layernorm.weight"), self.eps)
        kr = self.rope(kva[:, None, self.KVR:], pos3)  # [T, 1, 64]
        kv = (c @ self.v(p + "kv_b_proj.weight").T).reshape(T, H, NOPE + VD)
        qn, qr = q[..., :NOPE], self.rope(q[..., NOPE:], pos3)
        kn, vv = kv[..., :NOPE], kv[..., NOPE:]
        s = (np.einsum("thd,jhd->htj", qn, kn) + np.einsum("thd,jd->htj", qr, kr[:, 0])) * np.float32((NOPE + ROPE) ** -0.5)
        s = s + np.triu(np.full((T, T), -np.inf, np.float32), 1)[None]
        o = np.einsum("htj,jhd->thd", softmax(s, -1), vv)  # [T, H, VD]
        o = o * sigmoid(self.lin(x, p + "g_proj"))[:, :, None]  # head-wise gate
        return self.lin(o.reshape(T, H * VD), p + "dense")

    # ---- MLPs
    def mlp(self, x, p, lim):
        g = silu(self.lin(x, p + "gate_proj"))
        u = self.lin(x, p + "up_proj")
        if lim:
            g = np.minimum(g, np.float32(lim))
            u = np.clip(u, -lim, lim)
        return self.lin(g * u, p + "down_proj")

    def route(self, x, p):
        logits = (x.astype(np.float32) @ self.v(p + "gate.weight").T).astype(np.float32)  # [T, E]
        s = sigmoid(logits)
        choice = s + self.v(p + "gate.expert_bias")
        T = x.shape[0]
        if self.ng > 1:
            gs = np.sort(choice.reshape(T, self.ng, -1), -1)[..., -2:].sum(-1)  # [T, ng]: sum of the top 2
            keep = np.argsort(-gs, -1, kind="stable")[:, :self.tg]
            m = np.zeros((T, self.ng), bool)
            np.put_along_axis(m, keep, True, -1)
            choice = np.where(np.repeat(m, self.E // self.ng, -1), choice, -np.inf)
        r = np.argsort(-choice, -1, kind="stable")[:, :self.K].astype(np.int32)
        w = np.take_along_axis(s, r, -1)
        w = w / (w.sum(-1, keepdims=True) + np.float32(1e-20)) * np.float32(self.rs)
        return r, w

    def moe_block(self, x, l):
        p = self.P(l) + "mlp."
        r, w = self.route(x, p)
        if self.force_routes:  # given experts per row (route<l>.i32 of an earlier run); weights from these logits
            r = np.fromfile(os.path.join(self.force_routes, f"route{l}.i32"), np.int32).reshape(-1, self.K)[:x.shape[0]]
            w = np.take_along_axis(sigmoid((x.astype(np.float32) @ self.v(p + "gate.weight").T).astype(np.float32)), r, -1)
            w = w / (w.sum(-1, keepdims=True) + np.float32(1e-20)) * np.float32(self.rs)
        y = np.zeros_like(x)
        for e in np.unique(r):
            rows, slots = np.nonzero(r == e)
            y[rows] += self.mlp(x[rows], p + f"experts.{e}.", self.lim_e[l]) * w[rows, slots][:, None]
        return (y + self.mlp(x, p + "shared_experts.", self.lim_s[l])).astype(np.float32), r

    # ---- forward
    def forward(self, ids, layers, out, pos3=None, embeds=None):
        ids = np.asarray(ids, np.int64)
        T = len(ids)
        if pos3 is None:
            pos3 = np.repeat(np.arange(T, dtype=np.int64)[None], 3, 0)
        h = self.ck.get(self.pfx + "word_embeddings.weight")[ids].astype(np.float32)
        if embeds is not None:  # (row indices, [n, D]) vision rows scattered at the image placeholders
            h[embeds[0]] = embeds[1]
        for l in range(layers):
            t0 = time.time()
            p = self.P(l)
            x = rmsnorm(h, self.v(p + "input_layernorm.weight"), self.eps)
            y = self.mla_attn(x, l, pos3) if self.mla[l] else self.kda(x, l)
            y.tofile(os.path.join(out, f"a{l}.f32"))
            h = h + y
            x = rmsnorm(h, self.v(p + "post_attention_layernorm.weight"), self.eps)
            if self.moe[l]:
                y, r = self.moe_block(x, l)
                r.tofile(os.path.join(out, f"route{l}.i32"))
            else:
                y = self.mlp(x, p + "mlp.", 0)
            y.tofile(os.path.join(out, f"f{l}.f32"))
            h = (h + y).astype(np.float32)
            h.tofile(os.path.join(out, f"h{l}.f32"))
            print(f"layer {l} ({'MLA' if self.mla[l] else 'KDA'}, {'MoE' if self.moe[l] else 'dense'}): "
                  f"{time.time() - t0:.1f} s, |h| rms {np.sqrt((h * h).mean()):.4g}", file=sys.stderr)
        if layers == self.L:
            hn = rmsnorm(h, self.v(self.pfx + "norm.weight"), self.eps)
            logits = (hn @ self.v("lm_head.weight").T).astype(np.float32)
            logits.tofile(os.path.join(out, "logits.f32"))
            return logits
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tokens", help="comma-separated token ids")
    ap.add_argument("--layers", type=int, default=0, help="first N layers (default: all)")
    ap.add_argument("--out", default="lingsante_ref_out")
    ap.add_argument("--names", type=int, metavar="LAYER", help="list the tensor names of one layer and exit")
    ap.add_argument("--mlx", action="store_true", help="MODEL is tools/lingsante_convert.py output: dequantize it (mlx.core)")
    ap.add_argument("--force-routes", metavar="DIR", help="use the routed experts in DIR/route<l>.i32 (weights from "
                    "this run's router logits at those experts), as ESPETERO_LING_FORCE_ROUTES does in the engine")
    a = ap.parse_args()
    r = Ref(a.model, mlx=a.mlx)
    r.force_routes = a.force_routes
    if a.names is not None:
        pre = r.P(a.names)
        for k in sorted(x for x in r.ck.loc if x.startswith(pre) and ".experts." not in x):
            print(k, r.ck.loc[k][3], r.ck.loc[k][4])
        return
    ids = [int(x) for x in a.tokens.split(",")]
    os.makedirs(a.out, exist_ok=True)
    json.dump({"ids": ids, "layers": a.layers or r.L, "mla_layers": [i for i, m in enumerate(r.mla) if m]},
              open(os.path.join(a.out, "case.json"), "w"))
    print(f"{len(ids)} tokens; MLA layers {[i for i, m in enumerate(r.mla) if m]}", file=sys.stderr)
    r.forward(ids, a.layers or r.L, a.out)


if __name__ == "__main__":
    main()
