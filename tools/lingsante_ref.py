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
        self.qmode = {k: v.get("mode", "affine") for k, v in q.items() if isinstance(v, dict)}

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

    def deq_eq(self, base, sl=None):
        # An EQ matrix (espetero quantize, docs/eq.md "Layout") in numpy: B-bit codes q (a little-endian bit
        # stream per row), an int8 sub-scale c per 16 inputs (sub-block 4 (k // 64) + (k % 8) // 2), an fp16
        # super-scale d per 256; s = half(d c). Uniform: w = s (q - 2^(B-1)); codebook (eqc, one fp16 table per
        # expert): w = half(s cb[q]), the product rounded to fp16 as the GPU's kernels form it.
        _, bits = self.qover[base]
        r, _, shape = self.raw(base + ".weight", sl)
        N = int(np.prod(shape[:-1]))
        K = shape[-1] * 32 // bits
        bitsarr = np.unpackbits(r.view(np.uint8).reshape(N, -1), axis=1, bitorder="little")[:, :K * bits].reshape(N, K, bits)
        q = (bitsarr.astype(np.int32) << np.arange(bits, dtype=np.int32)).sum(-1)
        sc = self.raw(base + ".scales", sl)[0].view(np.int8).reshape(N, -1).astype(np.float32)
        d = self.raw(base + ".super", sl)[0].view(np.float16).reshape(N, -1).astype(np.float32)
        k = np.arange(K)
        s = (d[:, k // 256] * sc[:, 4 * (k // 64) + (k % 8) // 2]).astype(np.float16).astype(np.float32)
        if self.qmode[base] == "eq":
            return (s * (q - 2 ** (bits - 1))).reshape(*shape[:-1], K)
        cb = self.raw(base + ".codebook", sl)[0].view(np.float16).astype(np.float32)
        if cb.size != 2 ** bits:
            raise ValueError(f"{base}: one codebook per matrix or expert expected")
        return (s * cb[q]).astype(np.float16).astype(np.float32).reshape(*shape[:-1], K)

    def deq_affine_np(self, base, sl=None):
        # MLX affine in numpy: B-bit codes (a little-endian bit stream per row), w = q s + b in fp32 with the
        # stored bf16 scales and biases taken exactly. The same numbers as deq's exact mx path (bit-identical on
        # the 6-bit file's experts, 24 Nov), with no mx.dequantize (hub, 24 Nov: none in any reference).
        g, bits = self.qover.get(base, self.qdef)
        r, _, shape = self.raw(base + ".weight", sl)
        N = int(np.prod(shape[:-1]))
        K = shape[-1] * 32 // bits
        bb = np.unpackbits(r.view(np.uint8).reshape(N, -1), axis=1, bitorder="little")[:, :K * bits].reshape(N, K, bits)
        q = (bb.astype(np.int32) << np.arange(bits, dtype=np.int32)).sum(-1).astype(np.float32)
        f32 = lambda n: (self.raw(n, sl)[0].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, -1)
        s, b = f32(base + ".scales"), f32(base + ".biases")
        return (q.reshape(N, K // g, g) * s[:, :, None] + b[:, :, None]).reshape(*shape[:-1], K)

    def deq(self, base, sl=None):
        if self.qmode.get(base) in ("eq", "eqc"):
            return self.deq_eq(base, sl)
        if os.environ.get("LINGSANTE_REF_DEQ_MX") != "1" and os.environ.get("LINGSANTE_REF_DEQ_BF16") != "1":
            return self.deq_affine_np(base, sl)  # (LINGSANTE_REF_DEQ_MX=1: the mx path below, as refq6x ran)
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


CLAMP_COUNT = {} if os.environ.get("LINGSANTE_REF_CLAMP_COUNT") == "1" else None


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
            if CLAMP_COUNT is not None:  # LINGSANTE_REF_CLAMP_COUNT=1: how often the limit bites, per MLP kind
                kind = "experts" if ".experts." in p else "shared" if "shared" in p else "dense"
                c = CLAMP_COUNT.setdefault(kind, [0, 0, 0])
                c[0] += int((g > lim).sum()); c[1] += int((np.abs(u) > lim).sum()); c[2] += g.size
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



# ---- vision (docs/lingsante.md 2; --image / --vision-pixels)
def layernorm(x, w, b, eps):
    x = x.astype(np.float32)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def gelu_tanh(x):
    x = x.astype(np.float32)
    return (0.5 * x * (1.0 + np.tanh(np.float32(np.sqrt(2.0 / np.pi)) * (x + np.float32(0.044715) * x * x * x)))).astype(np.float32)


_erf = np.vectorize(__import__("math").erf, otypes=[np.float64])


def gelu_erf(x):
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + _erf(x64 / np.sqrt(2.0)))).astype(np.float32)


def bf16(a):
    u = np.asarray(a, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000  # round to nearest even
    return u.view(np.float32)


def torch_linspace(end, n):
    """torch.linspace(0, end, n) in float32 (the first half from the start, the second from the end)."""
    out = np.zeros(n, np.float32)
    step = np.float32(end) / np.float32(n - 1) if n > 1 else np.float32(0)
    for i in range(n):
        out[i] = step * np.float32(i) if i < n // 2 else np.float32(end) - step * np.float32(n - 1 - i)
    return out


def smart_resize(h, w, factor=32, min_pixels=4096, max_pixels=4194304):
    """image_processing_bailingmm2.smart_resize (Python's round: half to even)."""
    import math
    if max(h, w) / min(h, w) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def preprocess(path, pre, max_pixels):
    """BailingMM2ImageProcessor._preprocess for one still image (transformers' numpy path: PIL bicubic resize of
    the uint8 RGB image, rescale in float64 then float32, normalize, the frame repeated to temporal_patch_size,
    patches in the merge-window order). Returns (patch rows float32 [P, C * T * p * p], (t, gh, gw))."""
    from PIL import Image
    p, tp, m = pre["patch_size"], pre["temporal_patch_size"], pre["merge_size"]
    lo = pre.get("size", {}).get("shortest_edge", pre.get("min_pixels", 4096))
    hi = min(pre.get("size", {}).get("longest_edge", pre.get("max_pixels", 4194304)), max_pixels)
    im = Image.open(path).convert("RGB")
    W, H = im.size
    rh, rw = smart_resize(H, W, p * m, min(lo, hi), hi)
    im = im.resize((rw, rh), resample=Image.BICUBIC)
    x = (np.asarray(im).astype(np.float64) * (1 / 255)).astype(np.float32)  # [H, W, 3]
    mean, std = np.array(pre["image_mean"], np.float32), np.array(pre["image_std"], np.float32)
    x = ((x - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]  # [1, 3, H, W]
    x = np.concatenate([x] * tp, 0)  # [tp, 3, H, W]
    gt, gh, gw = 1, rh // p, rw // p
    x = x.reshape(gt, tp, 3, gh // m, m, p, gw // m, m, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, 3 * tp * p * p)), (gt, gh, gw)


class Vision:
    """BailingMoeV3VLVisionModel + linear_proj (modeling_bailing_moe_v3_vl.py), fp32 on the bf16 weights.
    The position-table weights are rounded to bf16 as the reference casts them to the table's dtype."""

    def __init__(self, ck, root):
        vc = root["vision_config"]
        self.ck, self.pfx = ck, "model.visual."
        self.depth, self.D, self.heads = vc["depth"], vc["hidden_size"], vc["num_heads"]
        self.hd, self.m = self.D // self.heads, vc["spatial_merge_size"]
        self.side = int(round(vc["num_position_embeddings"] ** 0.5))
        assert vc.get("disable_merger_proj") and not vc.get("deepstack_visual_indexes")

    def v(self, name):
        return self.ck.get(name).astype(np.float32)

    def lin(self, x, name):
        return (x.astype(np.float32) @ self.v(name + ".weight").reshape(-1, x.shape[-1]).T + self.v(name + ".bias")).astype(np.float32)

    def pos_embed(self, grids):
        S, m, tab, outs = self.side, self.m, self.v(self.pfx + "pos_embed.weight"), []
        for t, h, w in grids:
            hi, wi = torch_linspace(S - 1, h), torch_linspace(S - 1, w)
            hf, wf = hi.astype(np.int64), wi.astype(np.int64)
            hc, wc = np.minimum(hf + 1, S - 1), np.minimum(wf + 1, S - 1)
            dh, dw = (hi - hf).astype(np.float32), (wi - wf).astype(np.float32)
            DH, DW = np.meshgrid(dh, dw, indexing="ij")
            w11 = (DH * DW).astype(np.float32)
            w10 = (DH - w11).astype(np.float32)
            w01 = (DW - w11).astype(np.float32)
            w00 = ((np.float32(1) - DH) - w01).astype(np.float32)
            HF, WF = np.meshgrid(hf, wf, indexing="ij")
            HC, WC = np.meshgrid(hc, wc, indexing="ij")
            idx = [(HF * S + WF), (HF * S + WC), (HC * S + WF), (HC * S + WC)]
            e = sum(tab[i.reshape(-1)] * bf16(wt.reshape(-1, 1)) for i, wt in zip(idx, (w00, w01, w10, w11)))
            e = e.reshape(h // m, m, w // m, m, -1).transpose(0, 2, 1, 3, 4).reshape(-1, e.shape[-1])
            outs.append(np.concatenate([e] * t, 0))
        return np.concatenate(outs, 0).astype(np.float32)

    def rot(self, grids):
        m, hd, outs = self.m, self.hd, []
        for t, h, w in grids:
            hp = np.broadcast_to(np.arange(h)[:, None], (h, w)).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).ravel()
            wp = np.broadcast_to(np.arange(w)[None, :], (h, w)).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).ravel()
            outs.append(np.tile(np.stack([hp, wp], -1), (t, 1)))
        pos = np.concatenate(outs, 0)
        rd = hd // 2
        inv = (1.0 / (10000.0 ** (np.arange(0, rd, 2, dtype=np.float32) / np.float32(rd)))).astype(np.float32)
        ang = np.concatenate([pos[:, :1] * inv[None], pos[:, 1:] * inv[None]], 1).astype(np.float32)  # [P, hd / 2]
        ang = np.concatenate([ang, ang], 1)  # [P, hd]
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    def attn(self, x, b, cos, sin, segs):
        P, H, hd = x.shape[0], self.heads, self.hd
        qkv = self.lin(x, b + "attn.qkv")
        q, k, v = (qkv[:, i * self.D:(i + 1) * self.D].reshape(P, H, hd) for i in range(3))
        def rope(z):
            half = hd // 2
            rz = np.concatenate([-z[..., half:], z[..., :half]], -1)
            return (z * cos[:, None] + rz * sin[:, None]).astype(np.float32)
        q, k = rope(q), rope(k)
        o = np.zeros((P, H, hd), np.float32)
        for a, e in segs:
            s = np.einsum("qhd,khd->hqk", q[a:e], k[a:e]) * np.float32(hd ** -0.5)
            o[a:e] = np.einsum("hqk,khd->qhd", softmax(s), v[a:e])
        return self.lin(o.reshape(P, self.D), b + "attn.proj")

    def forward(self, pixels, grids, out=None):
        """pixels [P, C * T * p * p] float32, grids [(t, gh, gw)]: the projector's rows [P / 4, out]."""
        dump = (lambda n, a: a.astype(np.float32).tofile(os.path.join(out, n))) if out else (lambda n, a: None)
        x = self.lin(pixels, self.pfx + "patch_embed.proj") + self.pos_embed(grids)
        dump("V_x.f32", x)
        cos, sin = self.rot(grids)
        segs, a = [], 0
        for t, h, w in grids:
            for _ in range(t):
                segs.append((a, a + h * w))
                a += h * w
        for i in range(self.depth):
            t0 = time.time()
            b = f"{self.pfx}blocks.{i}."
            x = x + self.attn(layernorm(x, self.v(b + "norm1.weight"), self.v(b + "norm1.bias"), 1e-6), b, cos, sin, segs)
            y = layernorm(x, self.v(b + "norm2.weight"), self.v(b + "norm2.bias"), 1e-6)
            x = (x + self.lin(gelu_tanh(self.lin(y, b + "mlp.linear_fc1")), b + "mlp.linear_fc2")).astype(np.float32)
            dump(f"V_b{i}.f32", x)
            print(f"vision block {i}: {time.time() - t0:.1f} s", file=sys.stderr)
        n = layernorm(x, self.v(self.pfx + "merger.norm.weight"), self.v(self.pfx + "merger.norm.bias"), 1e-6)
        dump("V_norm.f32", n)
        mid = gelu_erf(self.lin(n.reshape(-1, 4 * self.D), "linear_proj.0"))
        dump("V_mid.f32", mid)
        y = self.lin(mid, "linear_proj.2")
        dump("V_out.f32", y)
        return y


def rope_index(ids, grids, image_id, merge=2):
    """BailingMoeV3VLModel.get_rope_index for images (body-diagonal: t = s + 2 a, h / w centred on t; the text
    after an image continues at max(t) + 1). Returns pos3 [3, T] int64."""
    ids, out, st, last_t = list(ids), [], 0, None
    for t, h, w in grids:
        ed = ids.index(image_id, st)
        gh, gw = h // merge, w // merge
        st_idx = last_t + 1 if last_t is not None else 0
        text = np.arange(ed - st) + st_idx
        if len(text):
            out.append(np.stack([text] * 3))
        ti = np.repeat(np.arange(t) * 2, gh * gw) + (ed - st) + st_idx
        hi = np.tile(np.repeat(np.arange(gh), gw), t) - (gh - 1) // 2 + ti
        wi = np.tile(np.arange(gw), t * gh) - (gw - 1) // 2 + ti
        out.append(np.stack([ti, hi, wi]))
        last_t = int(ti.max())
        st = ed + t * gh * gw
    if st < len(ids):
        st_idx = last_t + 1 if last_t is not None else 0
        text = np.arange(len(ids) - st) + st_idx
        out.append(np.stack([text] * 3))
    return np.concatenate(out, 1).astype(np.int64) if out else np.repeat(np.arange(len(ids))[None], 3, 0)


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
    ap.add_argument("--image", action="append", default=[], metavar="FILE",
                    help="an image, preprocessed here (PIL bicubic, the processor's settings); repeat for more")
    ap.add_argument("--vision-pixels", metavar="DIR",
                    help="the engine's dumped patch rows (ESPETERO_VIT_DUMP: DIR/V<n>_pixels.f32 and V<n>_grid.txt, n = "
                         "--vision-pass) in place of --image, so the tower is checked on the engine's own input")
    ap.add_argument("--vision-pass", type=int, default=1)
    ap.add_argument("--image-pixels", type=int, default=1003520, help="the pixel budget (the engine's default)")
    ap.add_argument("--vision-only", action="store_true", help="run the tower (V_*.f32 dumps) and stop")
    a = ap.parse_args()
    r = Ref(a.model, mlx=a.mlx)
    r.force_routes = a.force_routes
    if a.names is not None:
        pre = r.P(a.names)
        for k in sorted(x for x in r.ck.loc if x.startswith(pre) and ".experts." not in x):
            print(k, r.ck.loc[k][3], r.ck.loc[k][4])
        return
    os.makedirs(a.out, exist_ok=True)
    rows = grids = None
    if a.image or a.vision_pixels:
        if a.vision_pixels:
            pfx = os.path.join(a.vision_pixels, f"V{a.vision_pass}_")
            grids = [tuple(int(v) for v in ln.split()[2:5]) for ln in open(pfx + "grid.txt") if ln.strip()]
            pd = 3 * r.root["vision_config"]["temporal_patch_size"] * r.root["vision_config"]["patch_size"] ** 2
            pix = np.fromfile(pfx + "pixels.f32", np.float32).reshape(-1, pd)
        else:
            pre = json.load(open(os.path.join(a.model, "preprocessor_config.json")))
            got = [preprocess(f, pre, a.image_pixels) for f in a.image]
            pix, grids = np.concatenate([g[0] for g in got], 0), [g[1] for g in got]
            pix.tofile(os.path.join(a.out, "pixels_ref.f32"))
            open(os.path.join(a.out, "grid_ref.txt"), "w").write("".join(f"{t} {h} {w}\n" for t, h, w in grids))
        print(f"vision: {pix.shape[0]} patch rows, grids {grids}", file=sys.stderr)
        rows = Vision(r.ck, r.root).forward(pix, grids, a.out)
        if a.vision_only:
            return
    ids = [int(x) for x in a.tokens.split(",")]
    json.dump({"ids": ids, "layers": a.layers or r.L, "mla_layers": [i for i, m in enumerate(r.mla) if m]},
              open(os.path.join(a.out, "case.json"), "w"))
    print(f"{len(ids)} tokens; MLA layers {[i for i, m in enumerate(r.mla) if m]}", file=sys.stderr)
    pos3 = embeds = None
    if rows is not None:
        img = r.root["image_token_id"]
        where = np.nonzero(np.asarray(ids) == img)[0]
        assert len(where) == rows.shape[0], f"{len(where)} image placeholders for {rows.shape[0]} vision rows"
        pos3 = rope_index(ids, grids, img, r.root["vision_config"]["spatial_merge_size"])
        pos3.astype(np.int32).tofile(os.path.join(a.out, "pos3.i32"))
        embeds = (where, rows)
    r.forward(ids, a.layers or r.L, a.out, pos3=pos3, embeds=embeds)
    if CLAMP_COUNT is not None:  # [gate values above the limit, |up| above it, values] per MLP kind
        json.dump(CLAMP_COUNT, open(os.path.join(a.out, "clamp_count.json"), "w"))
        print("clamp hits (gate > L, |up| > L, values):", CLAMP_COUNT, file=sys.stderr)


if __name__ == "__main__":
    main()
