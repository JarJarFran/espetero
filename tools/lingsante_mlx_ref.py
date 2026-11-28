#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""LingSante-3.1-air-VL (bailing_moe_v3_vl) BF16 reference in MLX: fp32 activations, layer-streamed, batched.

The text forward of tools/lingsante_ref.py (class Ref: kda, rope, mla_attn, mlp, route, moe_block, forward) is
the specification; this is its port to MLX on the GPU, batched over windows. Layer-major: a layer's tensors
are read from the BF16 safetensors shards with os.pread into host memory (numpy), handed to MLX as arrays and
widened bf16 -> fp32 exactly (bits << 16), every window's hidden state goes through the layer, then the layer
is dropped (the next layer is read by a thread meanwhile). Every matmul is fp32 x fp32. No quantized path, no
mx.dequantize, no repository code, no transformers (the tokenizer is tokenizer.json through `tokenizers`).

Validation (lingsante_ref.py's text dumps, file for file):
    python3 -I tools/lingsante_mlx_ref.py MODEL --tokens ID,ID,... --out DIR
        [--pos3 pos3.i32] [--embeds V_out.f32 [--embeds-rows R,R,...]] [--force-routes DIR] [--layers N]
  DIR/a<l>.f32, f<l>.f32, h<l>.f32 (fp32 [T, D]: attention output, MLP output, residual after layer l),
  route<l>.i32 ([T, 8], MoE layers), logits.f32 ([T, V], with all layers), case.json.
  --pos3: int32 [3][T] (rows t, h, w), lingsante_ref.py's pos3.i32. --embeds: fp32 [n_img][D] rows (its
  V_out.f32) written over the embeddings of the rows where ids == image_token_id, or of --embeds-rows.
  --force-routes DIR: the routed experts of DIR/route<l>.i32, weights from this run's router logits.

KLD reference (stream_kld.py's RefStore, read by stream_kld --ref-dir and flashnext/score_espetero.py):
    python3 -I tools/lingsante_mlx_ref.py MODEL --data file:A+file:B --windows N --save-ref DIR
        [--ctx 2048] [--skip 64] [--top 1024] [--batch 32] [--layers N]
  Each source tokenized whole (add_special_tokens False), cut into windows of ctx + 1 tokens, N of them at
  picks i * (n // N) (stream_kld.windows_from with no calibration windows). DIR/meta.json, windows.npy
  (int32 [n][ctx + 1]), calib.npy (int32 [0][ctx]), hidden.npy (fp32 [n][ctx - skip][D], the final-normed
  hidden state at positions skip..ctx-1), lm_head.safetensors ({"weight": the BF16 head as stored}),
  top_idx.npy / top_lp.npy ([n][ctx - skip][top], fp32 log-probs of hidden @ head.T in fp32, descending),
  nll.npy ([n][ctx - skip], NLL of the token at t + 1). meta.json last: its presence marks a complete store.
  --batch B: windows per group inside a layer (memory); --layers N: stop after N layers (smoke test).

    python3 -I tools/lingsante_mlx_ref.py --selftest [DIR]
  CPU only: a tiny random checkpoint (KDA + MLA, dense + MoE with groups and SwiGLU limits, M-RoPE, image
  rows), lingsante_ref.Ref and this port on the same weights; prints the relative difference per layer.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

mx = None  # mlx.core, imported by init_mx (after the device choice)
_TOOL = os.path.abspath(__file__)


def init_mx(cpu=False, cache_gb=4.0):
    global mx
    import mlx.core as _mx
    mx = _mx
    if cpu:
        mx.set_default_device(mx.cpu)
    if cache_gb is not None:
        mx.set_cache_limit(int(cache_gb * 2 ** 30))
    return mx


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def gb(x):
    return x / 2 ** 30


def rss_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def vault_guard(path):
    if path and os.path.realpath(path).startswith("/Volumes/Almacen") and not os.path.exists("/Volumes/Almacen/.almacen-id"):
        sys.exit(f"{path}: /Volumes/Almacen/.almacen-id missing (the vault is not mounted): not writing")


def tool_info():
    info = {"tool": "tools/lingsante_mlx_ref.py", "tool_md5": hashlib.md5(open(_TOOL, "rb").read()).hexdigest()}
    try:
        info["git"] = subprocess.run(["git", "-C", os.path.dirname(_TOOL), "rev-parse", "--short", "HEAD"],
                                     capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        info["git"] = None
    info["mlx"] = mx.__version__ if mx is not None else None
    info["numpy"] = np.__version__
    return info


# ---------------------------------------------------------------- weights: pread from the BF16 shards

def bf16_to_f32_np(u16):
    return (np.asarray(u16, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_to_f32_mx(u16):
    return mx.left_shift(u16.astype(mx.uint32), 16).view(mx.float32)


def to_f32(raw, dt, shape):
    if dt == "BF16":
        return bf16_to_f32_np(raw.view(np.uint16)).reshape(shape)
    if dt == "F32":
        return raw.view(np.float32).reshape(shape)
    if dt == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    raise ValueError(f"dtype {dt}")


class Shards:
    """The checkpoint's tensors by name, read with os.pread / os.preadv into host buffers (not a memory map:
    mapped shard pages count in the process footprint, and the GPU never sees a disk-backed array)."""

    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.loc, self.fds, self.lock = {}, {}, threading.Lock()
        for f in sorted(set(idx.values())):
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.loc[k] = (path, 8 + n + a, b - a, v["dtype"], v["shape"])
        miss = [k for k in idx if k not in self.loc]
        if miss:
            raise SystemExit(f"{d}: {len(miss)} indexed tensors missing from the shards, e.g. {miss[:3]}")

    def _fd(self, path):
        with self.lock:
            if path not in self.fds:
                self.fds[path] = os.open(path, os.O_RDONLY)
            return self.fds[path]

    def read_into(self, name, buf):
        path, off, nb, dt, shape = self.loc[name]
        mv = memoryview(buf).cast("B")
        if len(mv) != nb:
            raise ValueError(f"{name}: {nb} bytes into a {len(mv)}-byte buffer")
        fd, got = self._fd(path), 0
        while got < nb:
            if hasattr(os, "preadv"):
                r = os.preadv(fd, [mv[got:]], off + got)
            else:
                b = os.pread(fd, nb - got, off + got)
                mv[got:got + len(b)] = b
                r = len(b)
            if r <= 0:
                raise IOError(f"{name}: short read at {got} of {nb} bytes")
            got += r

    def raw(self, name):
        _, _, nb, dt, shape = self.loc[name]
        buf = np.empty(nb, np.uint8)
        self.read_into(name, buf)
        return buf, dt, shape

    def f32(self, name):
        return to_f32(*self.raw(name))

    def u16(self, name):
        raw, dt, shape = self.raw(name)
        if dt != "BF16":
            raise ValueError(f"{name}: {dt}, BF16 expected")
        return raw.view(np.uint16).reshape(shape)

    def storage(self):
        """(text bits, text params, vision params): stream_kld.text_storage's count from the headers, with the
        vision tower (model.visual.*) and its projector (linear_proj.*) left out."""
        bits = numel = vis = 0
        for k, (_, _, nb, dt, shape) in self.loc.items():
            n = int(np.prod(shape)) if shape else 1
            if "visual" in k or k.startswith("linear_proj.") or "mtp" in k:
                vis += n
                continue
            bits += 8 * nb
            numel += n
        return bits, numel, vis


# ---------------------------------------------------------------- math (lingsante_ref.py's, in MLX fp32)

def sigmoid(x):
    return 1.0 / (1.0 + mx.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rmsnorm(x, w, eps):
    y = x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return y if w is None else w * y


def softmax(x):
    m = mx.max(x, axis=-1, keepdims=True)
    e = mx.exp(x - m)
    return e / mx.sum(e, axis=-1, keepdims=True)


def swiglu(x, wg, wu, wd, lim):
    g = silu(x @ wg.T)
    u = x @ wu.T
    if lim:
        g = mx.minimum(g, lim)
        u = mx.clip(u, -lim, lim)
    return (g * u) @ wd.T


def rope(x, c, s):
    """Interleaved pairs; c, s [T, 1, R / 2] broadcast over [B, T, h, R]."""
    xe, xo = x[..., 0::2], x[..., 1::2]
    return mx.stack([xe * c - xo * s, xo * c + xe * s], axis=-1).reshape(x.shape)


def _kda_step(S, kq, v, e, k, beta, qk):
    """One step of the per-channel-decay delta rule for all (window, head) pairs.
    S [B, H, Dk, Dv]; kq [B, H, 2, Dk] = (k * e, q * e); v [B, H, Dv]; e = exp(g), k [B, H, Dk]; beta, qk [B, H].
    lingsante_ref: S <- S * e; kv = S^T k; S <- S + k (beta (v - kv))^T; o = S^T q. Here kv = (k e)^T S_old and
    o = (q e)^T S_old + (q . k) u, the same sums, so S is read once for both."""
    r = kq @ S
    u = (v - r[:, :, 0, :]) * beta[..., None]
    o = r[:, :, 1, :] + qk[..., None] * u
    S = S * e[..., None] + k[..., None] * u[..., None, :]
    return S, o


class Model:
    def __init__(self, d, kda_every=64, prefetch=True):
        self.d, self.sh = d, Shards(d)
        root = json.load(open(os.path.join(d, "config.json")))
        tc = root.get("text_config", root)
        self.root, self.c = root, tc
        if root.get("model_type") not in (None, "bailing_moe_v3_vl"):
            log(f"warning: model_type {root.get('model_type')}")
        # config reading as lingsante_ref.Ref.__init__
        self.D, self.L, self.eps = tc["hidden_size"], tc["num_hidden_layers"], tc["rms_norm_eps"]
        g = tc.get("layer_group_size", 6)
        self.mla = [(i + 1) % g == 0 or i >= self.L // g * g for i in range(self.L)]
        self.moe = [i >= tc.get("first_k_dense_replace", 0) for i in range(self.L)]
        self.H = tc["num_attention_heads"]
        self.NOPE, self.ROPE, self.VD = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
        self.KVR = tc["kv_lora_rank"]
        self.kH, self.kD = self.H, tc.get("head_dim", 128)
        self.lb = tc.get("kda_lower_bound", -5.0)
        self.E, self.K = tc["num_experts"], tc["num_experts_per_tok"]
        self.ng, self.tg, self.rs = tc.get("n_group", 1), tc.get("topk_group", 1), tc["routed_scaling_factor"]
        n = self.L
        self.lim_e = tc.get("expert_swiglu_limit_list") or [0] * n
        self.lim_s = tc.get("share_expert_swiglu_limit_list") or [0] * n
        assert len(self.lim_e) == n and len(self.lim_s) == n, "swiglu limit lists must have one entry per layer"
        self.theta = tc.get("rope_theta", 6e6)
        self.msec = root.get("mrope_section") or tc.get("mrope_section") or [self.ROPE // 2, 0, 0]
        assert sum(self.msec) == self.ROPE // 2, f"mrope_section {self.msec} must sum to {self.ROPE // 2}"
        self.image_id = root.get("image_token_id", tc.get("image_patch_token", 157157))
        self.V = tc["vocab_size"]
        self.kda_every = kda_every
        self.prefetch = prefetch
        self._step = mx.compile(_kda_step)
        self.by_layer = {}
        for k in self.sh.loc:
            if k.startswith("model.layers."):
                self.by_layer.setdefault(int(k.split(".")[2]), []).append(k)
        self.t = {}

    def P(self, l):
        return f"model.layers.{l}."

    def kind(self, l):
        return f"{'MLA' if self.mla[l] else 'KDA'}, {'MoE' if self.moe[l] else 'dense'}"

    # ---- weights of one layer: host bytes (thread), then MLX fp32 arrays (main thread)
    def fetch(self, l):
        t0 = time.time()
        p = self.P(l)
        small, big, nbytes = {}, {}, 0
        for k in sorted(self.by_layer.get(l, [])):
            if ".mlp.experts." in k:
                continue
            small[k[len(p):]] = self.sh.raw(k)
            nbytes += small[k[len(p):]][0].nbytes
        if self.moe[l]:
            for proj in ("gate", "up", "down"):
                names = [f"{p}mlp.experts.{e}.{proj}_proj.weight" for e in range(self.E)]
                shape = self.sh.loc[names[0]][4]
                buf = np.empty((self.E, *shape), np.uint16)
                for e, nm in enumerate(names):
                    _, _, _, dt, sh = self.sh.loc[nm]
                    if dt != "BF16" or sh != shape:
                        raise ValueError(f"{nm}: {dt} {sh}, BF16 {shape} expected")
                    self.sh.read_into(nm, buf[e])
                big[proj] = buf
                nbytes += buf.nbytes
        return small, big, time.time() - t0, nbytes

    def upload(self, small, big):
        W = {}
        for k in list(small):
            W[k] = mx.array(to_f32(*small.pop(k)))
        mx.eval(list(W.values()))
        for proj in ("gate", "up", "down"):
            if proj in big:
                u = mx.array(big.pop(proj))  # a host copy, then exact widening on the device
                W["experts." + proj] = bf16_to_f32_mx(u)
                mx.eval(W["experts." + proj])
                del u
        return W

    # ---- KDA
    def kda(self, x, W):
        B, T, D = x.shape
        H, Dk = self.kH, self.kD
        x2 = x.reshape(B * T, D)
        a = "attention."

        def conv(proj, cw):  # depthwise causal conv per window (kernel W, no bias), then SiLU
            z = (x2 @ W[a + proj + ".weight"].T).reshape(B, T, -1)
            C = z.shape[-1]
            w = W[a + cw + ".weight"].reshape(C, -1)
            KW = w.shape[1]
            zp = mx.concatenate([mx.zeros((B, KW - 1, C), mx.float32), z], axis=1)
            out = zp[:, 0:T] * w[:, 0]
            for i in range(1, KW):
                out = out + zp[:, i:i + T] * w[:, i]
            return silu(out)

        q = conv("q_proj", "q_conv1d").reshape(B, T, H, Dk)
        k = conv("k_proj", "k_conv1d").reshape(B, T, H, Dk)
        v = conv("v_proj", "v_conv1d").reshape(B, T, H, Dk)
        q = q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k / mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        q = q * (Dk ** -0.5)
        f = (x2 @ W[a + "f_proj.weight"].T).reshape(B, T, H, Dk) + W[a + "dt_bias"].reshape(H, Dk)
        A = mx.exp(W[a + "A_log"].reshape(H))
        g = self.lb * sigmoid(A.reshape(1, 1, H, 1) * f)
        beta = sigmoid(x2 @ W[a + "b_proj.weight"].T).reshape(B, T, H)
        e = mx.exp(g)

        def tm(t):  # time-major, contiguous
            return mx.contiguous(mx.swapaxes(t, 0, 1))

        KQ = tm(mx.stack([k * e, q * e], axis=3))  # [T, B, H, 2, Dk]
        QK = tm(mx.sum(q * k, axis=-1))  # [T, B, H]
        Et, Kt, Vt, Bt = tm(e), tm(k), tm(v), tm(beta)
        del q, k, v, f, g, e, beta
        mx.eval(KQ, QK, Et, Kt, Vt, Bt)
        t0 = time.time()
        S = mx.zeros((B, H, Dk, Vt.shape[-1]), mx.float32)
        outs, last = [], 0
        for t in range(T):
            S, o = self._step(S, KQ[t], Vt[t], Et[t], Kt[t], Bt[t], QK[t])
            outs.append(o)
            if t + 1 - last >= self.kda_every or t == T - 1:
                mx.eval(S, *outs[last:])
                last = t + 1
        del KQ, QK, Et, Kt, Vt, Bt, S
        o = mx.swapaxes(mx.stack(outs), 0, 1)  # [B, T, H, Dv]
        del outs
        mx.eval(o)
        self.t["scan"] = self.t.get("scan", 0) + time.time() - t0
        z = (x2 @ W[a + "g_proj.weight"].T).reshape(B, T, H, Dk)
        out = rmsnorm(o, W[a + "o_norm.weight"], 1e-6) * sigmoid(z)
        return (out.reshape(B * T, H * Dk) @ W[a + "o_proj.weight"].T).reshape(B, T, D)

    # ---- RoPE tables (float64 angles, as lingsante_ref.rope)
    def rope_tables(self, pos3):
        """pos3 [3, T] (t, h, w) -> cos, sin fp32 [T, 1, R / 2]."""
        R = self.ROPE
        inv = 1.0 / (self.theta ** (np.arange(0, R, 2, dtype=np.float64) / R))
        st, sh, sw = self.msec
        row = np.zeros(R // 2, np.int64)
        sp = sh + sw
        row[:sp] = np.where(np.arange(sp) % 2 == 0, 1, 2)  # even -> h, odd -> w
        row[sp:] = 0  # t
        ang = np.asarray(pos3)[row, :].T.astype(np.float64) * inv[None, :]
        return mx.array(np.cos(ang).astype(np.float32)[:, None, :]), mx.array(np.sin(ang).astype(np.float32)[:, None, :])

    # ---- MLA
    def mla_attn(self, x, W, cs):
        B, T, D = x.shape
        H, NOPE, ROPE, VD = self.H, self.NOPE, self.ROPE, self.VD
        c_, s_ = cs
        x2 = x.reshape(B * T, D)
        a = "attention."
        q = (x2 @ W[a + "q_proj.weight"].T).reshape(B, T, H, NOPE + ROPE)
        kva = (x2 @ W[a + "kv_a_proj_with_mqa.weight"].T).reshape(B, T, -1)
        c = rmsnorm(kva[..., :self.KVR], W[a + "kv_a_layernorm.weight"], self.eps)
        kr = rope(kva[..., None, self.KVR:], c_, s_)  # [B, T, 1, R]
        kv = (c.reshape(B * T, self.KVR) @ W[a + "kv_b_proj.weight"].T).reshape(B, T, H, NOPE + VD)
        qn, qr = q[..., :NOPE], rope(q[..., NOPE:], c_, s_)
        kn, vv = kv[..., :NOPE], kv[..., NOPE:]
        mx.eval(qn, qr, kr, kn, vv)
        del q, kva, c, kv
        scale = (NOPE + ROPE) ** -0.5
        mask = mx.array(np.triu(np.full((T, T), -np.inf, np.float32), 1))
        outs = []
        for b in range(B):
            s = (mx.swapaxes(qn[b], 0, 1) @ mx.transpose(kn[b], (1, 2, 0))
                 + mx.swapaxes(qr[b], 0, 1) @ kr[b, :, 0, :].T) * scale  # [H, T, T]
            o = softmax(s + mask) @ mx.swapaxes(vv[b], 0, 1)  # [H, T, VD]
            outs.append(mx.swapaxes(o, 0, 1))
            mx.eval(outs[-1])
        o = mx.stack(outs)  # [B, T, H, VD]
        o = o * sigmoid(x2 @ W[a + "g_proj.weight"].T).reshape(B, T, H, 1)  # head-wise gate
        return (o.reshape(B * T, H * VD) @ W[a + "dense.weight"].T).reshape(B, T, D)

    # ---- router and experts
    def route(self, choice):
        """lingsante_ref.route's selection: top-tg groups by the sum of their top 2, then the top K experts,
        each with ties to the lower index (numpy's stable argsort of -choice), as successive argmaxes."""
        n, E = choice.shape
        if self.ng > 1:
            gs = mx.sum(mx.topk(choice.reshape(n, self.ng, E // self.ng), 2, axis=-1), axis=-1)  # [n, ng]
            ar = mx.arange(self.ng, dtype=mx.int32)[None]
            keep = mx.zeros((n, self.ng), mx.bool_)
            for _ in range(self.tg):
                hit = ar == mx.argmax(gs, axis=-1).astype(mx.int32)[:, None]
                keep = keep | hit
                gs = mx.where(hit, -mx.inf, gs)
            choice = mx.where(mx.repeat(keep, E // self.ng, axis=-1), choice, -mx.inf)
        ar = mx.arange(E, dtype=mx.int32)[None]
        r = []
        for _ in range(self.K):
            i = mx.argmax(choice, axis=-1).astype(mx.int32)
            r.append(i)
            choice = mx.where(ar == i[:, None], -mx.inf, choice)
        return mx.stack(r, axis=-1)

    def moe_block(self, x2, W, l, force=None):
        n = x2.shape[0]
        logits = x2 @ W["mlp.gate.weight"].T
        s = sigmoid(logits)
        if force:  # route<l>.i32 of an earlier run; weights from these logits at those experts
            r_np = np.fromfile(os.path.join(force, f"route{l}.i32"), np.int32).reshape(-1, self.K)[:n]
            r = mx.array(r_np)
        else:
            r = self.route(s + W["mlp.gate.expert_bias"])
            mx.eval(r)
            r_np = np.array(r)
        w = mx.take_along_axis(s, r, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * self.rs
        # pairs sorted by expert (stable: rows ascending, as np.nonzero(r == e)); per expert in increasing id,
        # y[rows] += mlp_e(x[rows]) * w (rows unique within an expert), as lingsante_ref.moe_block
        flat = r_np.reshape(-1)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=self.E)
        rows_all = mx.array((order // self.K).astype(np.int32))
        w_all = w.reshape(-1)[mx.array(order.astype(np.int32))]
        Wg, Wu, Wd = W["experts.gate"], W["experts.up"], W["experts.down"]
        lim = self.lim_e[l]
        Y = mx.zeros((n, self.D), mx.float32)
        off = done = 0
        for e in range(self.E):
            cnt = int(counts[e])
            if not cnt:
                continue
            rows, we = rows_all[off:off + cnt], w_all[off:off + cnt]
            off += cnt
            Y = Y.at[rows].add(swiglu(x2[rows], Wg[e], Wu[e], Wd[e], lim) * we[:, None])
            done += 1
            if done % 32 == 0:
                mx.eval(Y)
        p = "mlp.shared_experts."
        Y = Y + swiglu(x2, W[p + "gate_proj.weight"], W[p + "up_proj.weight"], W[p + "down_proj.weight"], self.lim_s[l])
        return Y, r_np

    # ---- the layer-major forward
    def embed(self, ids, emb):
        return bf16_to_f32_np(emb[ids])

    def run(self, ids, cs, nl, batch, embeds=None, dump=None, force=None):
        """ids int [n, T]; cs the RoPE tables; embeds (row indices, fp32 [m, D]) for window 0; dump: a
        directory for lingsante_ref.py's per-layer files (window 0). Returns the residuals, [b, T, D] per group."""
        n, T = ids.shape
        t0 = time.time()
        emb = self.sh.u16("model.word_embeddings.weight")
        H = []
        for b0 in range(0, n, batch):
            e = self.embed(ids[b0:b0 + batch], emb)
            if embeds is not None and b0 == 0:
                e[0, embeds[0]] = embeds[1]
            H.append(mx.array(e))
            mx.eval(H[-1])
            del e
        del emb
        log(f"[mlxref] {n} windows x {T} tokens in {len(H)} groups of <= {batch}; embeddings {time.time() - t0:.1f} s, "
            f"residual {gb(n * T * self.D * 4):.2f} GB")
        pool = ThreadPoolExecutor(1) if self.prefetch else None
        fut = pool.submit(self.fetch, 0) if pool else None
        t_start = time.time()
        for l in range(nl):
            tl = time.time()
            got = fut.result() if pool else self.fetch(l)
            t_wait = time.time() - tl
            if pool and l + 1 < nl:
                fut = pool.submit(self.fetch, l + 1)
            small, big, t_read, nbytes = got
            del got
            t1 = time.time()
            W = self.upload(small, big)
            t_up = time.time() - t1
            self.t = {}
            ta = tm = 0.0
            for bi in range(len(H)):
                h = H[bi]
                t2 = time.time()
                x = rmsnorm(h, W["input_layernorm.weight"], self.eps)
                y = self.mla_attn(x, W, cs) if self.mla[l] else self.kda(x, W)
                mx.eval(y)
                if dump and bi == 0:
                    np.array(y[0]).astype(np.float32).tofile(os.path.join(dump, f"a{l}.f32"))
                h = h + y
                del x, y
                mx.eval(h)
                t3 = time.time()
                ta += t3 - t2
                x = rmsnorm(h, W["post_attention_layernorm.weight"], self.eps)
                b_, T_, D_ = x.shape
                if self.moe[l]:
                    y, r = self.moe_block(x.reshape(b_ * T_, D_), W, l, force)
                    y = y.reshape(b_, T_, D_)
                    if dump and bi == 0:
                        r.reshape(b_, T_, self.K)[0].astype(np.int32).tofile(os.path.join(dump, f"route{l}.i32"))
                else:
                    p = "mlp."
                    y = swiglu(x.reshape(b_ * T_, D_), W[p + "gate_proj.weight"], W[p + "up_proj.weight"],
                               W[p + "down_proj.weight"], 0).reshape(b_, T_, D_)
                mx.eval(y)
                if dump and bi == 0:
                    np.array(y[0]).astype(np.float32).tofile(os.path.join(dump, f"f{l}.f32"))
                h = h + y
                del x, y
                mx.eval(h)
                H[bi] = h
                if dump and bi == 0:
                    np.array(h[0]).astype(np.float32).tofile(os.path.join(dump, f"h{l}.f32"))
                del h
                tm += time.time() - t3
            del W
            mx.clear_cache()
            done = time.time() - t_start
            rms = math.sqrt(sum(float(mx.sum(h_ * h_)) for h_ in H) / (n * T * self.D))
            extra = f", scan {self.t['scan']:.1f} s" if "scan" in self.t else ""
            log(f"[mlxref] layer {l + 1}/{nl} ({self.kind(l)}): {time.time() - tl:.1f} s = read {t_read:.1f} s "
                f"({gb(nbytes):.2f} GB, waited {t_wait:.1f} s), upload {t_up:.1f} s, attention {ta:.1f} s{extra}, "
                f"mlp {tm:.1f} s; |h| rms {rms:.4g}; mlx active {gb(mx.get_active_memory()):.1f} GB, "
                f"peak {gb(mx.get_peak_memory()):.1f} GB, rss peak {gb(rss_peak()):.1f} GB; "
                f"elapsed {done:.0f} s, eta {done / (l + 1) * (nl - l - 1):.0f} s")
        if pool:
            pool.shutdown()
        return H

    def head_u16(self):
        return self.sh.u16("lm_head.weight")


# ---------------------------------------------------------------- modes

def validate(a):
    m = Model(a.model, kda_every=a.kda_every, prefetch=not a.no_prefetch)
    os.makedirs(a.out, exist_ok=True)
    ids = np.asarray([int(t) for t in a.tokens.split(",")], np.int64)
    T = len(ids)
    if a.pos3:
        pos3 = np.fromfile(a.pos3, np.int32)
        if pos3.size != 3 * T:
            raise SystemExit(f"{a.pos3}: {pos3.size} values for 3 x {T} positions")
        pos3 = pos3.reshape(3, T).astype(np.int64)  # lingsante_ref.py's pos3.i32: [3][T]
        pos3.astype(np.int32).tofile(os.path.join(a.out, "pos3.i32"))
    else:
        pos3 = np.repeat(np.arange(T, dtype=np.int64)[None], 3, 0)
    embeds = None
    if a.embeds:
        vals = np.fromfile(a.embeds, np.float32).reshape(-1, m.D)
        rows = (np.asarray([int(r) for r in a.embeds_rows.split(",")]) if a.embeds_rows
                else np.nonzero(ids == m.image_id)[0])
        if len(rows) != vals.shape[0]:
            raise SystemExit(f"{len(rows)} image rows for {vals.shape[0]} embedding rows in {a.embeds}")
        embeds = (rows, vals)
    nl = a.layers or m.L
    t0 = time.time()
    log(f"[mlxref] validation: {T} tokens, {nl} layers, MLA layers {[i for i, x in enumerate(m.mla) if x]}, "
        f"device {mx.default_device()}" + (f", {len(embeds[0])} image rows" if embeds else "")
        + (f", forced routes {a.force_routes}" if a.force_routes else ""))
    H = m.run(ids[None], m.rope_tables(pos3), nl, 1, embeds=embeds, dump=a.out, force=a.force_routes)
    if nl == m.L:
        hn = rmsnorm(H[0][0], mx.array(m.sh.f32("model.norm.weight")), m.eps)
        logits = hn @ bf16_to_f32_mx(mx.array(m.head_u16())).T
        mx.eval(logits)
        np.array(logits).astype(np.float32).tofile(os.path.join(a.out, "logits.f32"))
    json.dump({"ids": [int(t) for t in ids], "layers": nl, "mla_layers": [i for i, x in enumerate(m.mla) if x],
               "engine": "lingsante_mlx_ref (MLX fp32)", "device": str(mx.default_device()),
               "pos3": a.pos3, "embeds": a.embeds, "force_routes": a.force_routes,
               "seconds": round(time.time() - t0, 1), **tool_info()},
              open(os.path.join(a.out, "case.json"), "w"))
    log(f"[mlxref] done in {time.time() - t0:.0f} s: {a.out}")


def source_text(src):
    if src.startswith("file:"):
        return open(src[5:], encoding="utf-8", errors="replace").read()
    raise SystemExit(f"{src}: only file:PATH sources here")


def windows_from(tok, data, ctx, N):
    """stream_kld.windows_from(model, data, ctx, N, 0): N windows of ctx + 1 tokens per source, picks i * (n // N)."""
    ev, info = [], {}
    for src in data.split("+"):
        ids = tok.encode(source_text(src), add_special_tokens=False).ids
        n = len(ids) // (ctx + 1)
        if n < N:
            raise SystemExit(f"{src}: {len(ids)} tokens: {n} windows, need {N}")
        picks = [i * (n // N) for i in range(N)]
        tag = src.rsplit("/", 1)[-1]
        ev += [(tag, ids[p * (ctx + 1):(p + 1) * (ctx + 1)]) for p in picks]
        info[tag] = {"tokens": len(ids), "windows_available": n, "picks": picks}
    return ev, info


def kld_ref(a):
    from tokenizers import Tokenizer
    from numpy.lib.format import open_memmap
    vault_guard(a.save_ref)
    t0 = time.time()
    m = Model(a.model, kda_every=a.kda_every, prefetch=not a.no_prefetch)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    ev, info = windows_from(tok, a.data, a.ctx, a.windows)
    win = np.array([w for _, w in ev], np.int32)
    tags = [t for t, _ in ev]
    n, ctx, skip, D = len(ev), a.ctx, a.skip, m.D
    T = ctx - skip
    top = min(a.top, m.V)
    nl = a.layers or m.L
    picks = ", ".join("%s %s" % (t, v["picks"]) for t, v in info.items())
    log(f"[mlxref] KLD reference: {n} windows ({picks}), ctx {ctx}, skip {skip}, top {top}, {nl} layers, "
        f"batch {a.batch}, device {mx.default_device()}")
    cs = m.rope_tables(np.repeat(np.arange(ctx, dtype=np.int64)[None], 3, 0))
    H = m.run(win[:, :ctx], cs, nl, a.batch)
    t1 = time.time()
    d = a.save_ref
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "meta.json")):
        os.remove(os.path.join(d, "meta.json"))
    np.save(os.path.join(d, "windows.npy"), win)
    np.save(os.path.join(d, "calib.npy"), np.zeros((0, ctx), np.int32))
    hid = open_memmap(os.path.join(d, "hidden.npy"), "w+", np.float32, (n, T, D))
    tix = open_memmap(os.path.join(d, "top_idx.npy"), "w+", np.int32, (n, T, top))
    tlp = open_memmap(os.path.join(d, "top_lp.npy"), "w+", np.float32, (n, T, top))
    nll = open_memmap(os.path.join(d, "nll.npy"), "w+", np.float32, (n, T))
    head_u16 = m.head_u16()
    hw = mx.array(head_u16)
    mx.save_safetensors(os.path.join(d, "lm_head.safetensors"), {"weight": hw.view(mx.bfloat16)})
    head = bf16_to_f32_mx(hw)
    normw = mx.array(m.sh.f32("model.norm.weight"))
    mx.eval(head, normw)
    del head_u16, hw
    nll_sum = {t: 0.0 for t in tags}
    ntok = {t: 0 for t in tags}
    wi = 0
    for bi in range(len(H)):
        for j in range(H[bi].shape[0]):
            x = rmsnorm(H[bi][j], normw, m.eps)[skip:]  # the LM head's input
            lg = x @ head.T
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            tgt = mx.array(win[wi, skip + 1:ctx + 1].astype(np.int32))
            idx = mx.argpartition(-lp, top - 1, axis=-1)[:, :top]
            v = mx.take_along_axis(lp, idx, axis=-1)
            o = mx.argsort(-v, axis=-1)
            idx, v = mx.take_along_axis(idx, o, axis=-1), mx.take_along_axis(v, o, axis=-1)
            nl_ = -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
            mx.eval(x, idx, v, nl_)
            hid[wi] = np.array(x)
            tix[wi] = np.array(idx.astype(mx.int32))
            tlp[wi] = np.array(v)
            nll[wi] = np.array(nl_)
            nll_sum[tags[wi]] += float(np.sum(nll[wi], dtype=np.float64))
            ntok[tags[wi]] += T
            wi += 1
            del x, lg, lp, idx, v, o, nl_
        H[bi] = None
        mx.clear_cache()
    for mm in (hid, tix, tlp, nll):
        mm.flush()
    del hid, tix, tlp, nll
    t_head = time.time() - t1
    bits, numel, vis = m.sh.storage()
    ppl = {t: float(np.exp(nll_sum[t] / ntok[t])) for t in sorted(set(tags))}
    meta = {"model": os.path.abspath(a.model), "data": a.data, "ctx": ctx, "skip": skip, "windows": a.windows,
            "calib_windows": 0, "layers": nl, "ref_ppl": ppl, "tags": tags, "calib_tags": [], "top": top,
            "hidden": D, "ref_text_params": numel, "ref_text_bits": bits, "ple_table_bits": None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0),
            "engine": "lingsante_mlx_ref: MLX fp32 activations, BF16 weights widened to fp32, layer-streamed",
            "device": str(mx.default_device()), "batch": a.batch, "head_seconds": round(t_head),
            "ref_text_params_excludes": "model.visual.* (vision tower) and linear_proj.* (projector)",
            "ref_vision_params": vis, "sources": info,
            "ref_ppl_all": float(np.exp(sum(nll_sum.values()) / sum(ntok.values()))), **tool_info()}
    with open(os.path.join(d, "meta.json"), "w") as f:
        f.write(json.dumps(meta, indent=1))
    log(f"[mlxref] reference stored in {d}: ppl {ppl}; head {t_head:.0f} s, total {time.time() - t0:.0f} s; "
        f"mlx peak {gb(mx.get_peak_memory()):.1f} GB, rss peak {gb(rss_peak()):.1f} GB")


# ---------------------------------------------------------------- selftest (CPU, tiny random checkpoint)

def _bf16_bits(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)  # round to nearest even


def _write_st(path, tensors):
    header, off, blobs = {}, 0, []
    for k, (dt, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def make_tiny(d, seed=0):
    """A 4-layer bailing_moe_v3_vl: KDA (dense MLP), MLA (MoE), KDA (MoE, shared limit), MLA (MoE, both limits);
    16 experts in 4 groups, top-2 groups, top-4 experts; mrope [2, 1, 1]; two shards; a WordLevel tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    rng = np.random.default_rng(seed)
    D, L, H, kD, NOPE, ROPE, VD, KVR = 64, 4, 4, 16, 16, 8, 16, 32
    E, K, I, Idn, V = 16, 4, 24, 96, 300
    tc = {"hidden_size": D, "num_hidden_layers": L, "rms_norm_eps": 1e-6, "layer_group_size": 2,
          "first_k_dense_replace": 1, "num_attention_heads": H, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE,
          "v_head_dim": VD, "kv_lora_rank": KVR, "head_dim": kD, "kda_lower_bound": -5.0, "num_experts": E,
          "num_experts_per_tok": K, "n_group": 4, "topk_group": 2, "routed_scaling_factor": 2.5,
          "expert_swiglu_limit_list": [0, 0, 0, 0.3], "share_expert_swiglu_limit_list": [0, 0, 0.4, 0.5],
          "rope_theta": 10000, "vocab_size": V, "intermediate_size": Idn, "moe_intermediate_size": I,
          "moe_shared_expert_intermediate_size": I}
    root = {"model_type": "bailing_moe_v3_vl", "text_config": tc, "mrope_section": [2, 1, 1], "image_token_id": V - 1}
    g = tc["layer_group_size"]
    mla = [(i + 1) % g == 0 or i >= L // g * g for i in range(L)]
    Tn = {}

    def bf(name, shape, scale, offset=0.0):
        Tn[name] = ("BF16", _bf16_bits(rng.standard_normal(shape) * scale + offset))

    def f32(name, arr):
        Tn[name] = ("F32", np.asarray(arr, np.float32))

    bf("model.word_embeddings.weight", (V, D), 1.0)
    for l in range(L):
        p = f"model.layers.{l}."
        bf(p + "input_layernorm.weight", (D,), 0.1, 1.0)
        bf(p + "post_attention_layernorm.weight", (D,), 0.1, 1.0)
        a = p + "attention."
        if mla[l]:
            bf(a + "q_proj.weight", (H * (NOPE + ROPE), D), D ** -0.5)
            bf(a + "kv_a_proj_with_mqa.weight", (KVR + ROPE, D), D ** -0.5)
            bf(a + "kv_a_layernorm.weight", (KVR,), 0.1, 1.0)
            bf(a + "kv_b_proj.weight", (H * (NOPE + VD), KVR), KVR ** -0.5)
            bf(a + "g_proj.weight", (H, D), D ** -0.5)
            bf(a + "dense.weight", (D, H * VD), (H * VD) ** -0.5)
        else:
            for nm in ("q", "k", "v", "f", "g"):
                bf(a + f"{nm}_proj.weight", (H * kD, D), D ** -0.5)
            bf(a + "b_proj.weight", (H, D), D ** -0.5)
            bf(a + "o_proj.weight", (D, H * kD), (H * kD) ** -0.5)
            for nm in ("q", "k", "v"):
                bf(a + f"{nm}_conv1d.weight", (H * kD, 1, 4), 0.5)
            f32(a + "A_log", np.log(rng.uniform(0.5, 8.0, H)))
            f32(a + "dt_bias", rng.standard_normal(H * kD) * 0.5)
            bf(a + "o_norm.weight", (kD,), 0.1, 1.0)
        mp = p + "mlp."
        if l >= tc["first_k_dense_replace"]:
            bf(mp + "gate.weight", (E, D), D ** -0.5)
            f32(mp + "gate.expert_bias", rng.standard_normal(E) * 0.05)
            for e in range(E):
                bf(mp + f"experts.{e}.gate_proj.weight", (I, D), D ** -0.5)
                bf(mp + f"experts.{e}.up_proj.weight", (I, D), D ** -0.5)
                bf(mp + f"experts.{e}.down_proj.weight", (D, I), I ** -0.5)
            bf(mp + "shared_experts.gate_proj.weight", (I, D), D ** -0.5)
            bf(mp + "shared_experts.up_proj.weight", (I, D), D ** -0.5)
            bf(mp + "shared_experts.down_proj.weight", (D, I), I ** -0.5)
        else:
            bf(mp + "gate_proj.weight", (Idn, D), D ** -0.5)
            bf(mp + "up_proj.weight", (Idn, D), D ** -0.5)
            bf(mp + "down_proj.weight", (D, Idn), Idn ** -0.5)
    bf("model.norm.weight", (D,), 0.1, 1.0)
    bf("lm_head.weight", (V, D), D ** -0.5)
    bf("model.visual.patch_embed.proj.weight", (8, 4), 0.1)  # left out of the text parameter count
    bf("linear_proj.0.weight", (D, 8), 0.1)
    os.makedirs(d, exist_ok=True)
    names = list(Tn)
    shards = {"model-00001-of-00002.safetensors": names[:len(names) // 2],
              "model-00002-of-00002.safetensors": names[len(names) // 2:]}
    wm = {}
    for f, ks in shards.items():
        _write_st(os.path.join(d, f), {k: Tn[k] for k in ks})
        wm.update({k: f for k in ks})
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(root, open(os.path.join(d, "config.json"), "w"))
    vocab = {f"w{i}": i for i in range(V - 1)}
    vocab["<img>"] = V - 1
    tk = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.save(os.path.join(d, "tokenizer.json"))
    return tc, root


def _rel(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))


def selftest(base, parser):
    import importlib.util
    import tempfile
    init_mx(cpu=True)
    base = base or tempfile.mkdtemp(prefix="lingsante-mlxref-selftest-")
    os.makedirs(base, exist_ok=True)
    ck = os.path.join(base, "ckpt")
    tc, root = make_tiny(ck)
    spec = importlib.util.spec_from_file_location("lingsante_ref", os.path.join(os.path.dirname(_TOOL), "lingsante_ref.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    L, D, V, img = tc["num_hidden_layers"], tc["hidden_size"], tc["vocab_size"], root["image_token_id"]
    rng = np.random.default_rng(1)
    worst, lines, fails = 0.0, [], []

    def check(tag, val, lim=1e-5):
        nonlocal worst
        worst = max(worst, val)
        if not val <= lim:
            fails.append(f"{tag} {val:.3g}")

    def compare(case, dn, dm, routes_too=True):
        r = Ref(ck)
        mla = r.mla
        lines.append(f"  {case}: layer  kind          rel a      rel f      rel h      routes differing")
        for l in range(L):
            a_ = _rel(np.fromfile(f"{dm}/a{l}.f32", np.float32), np.fromfile(f"{dn}/a{l}.f32", np.float32))
            f_ = _rel(np.fromfile(f"{dm}/f{l}.f32", np.float32), np.fromfile(f"{dn}/f{l}.f32", np.float32))
            h_ = _rel(np.fromfile(f"{dm}/h{l}.f32", np.float32), np.fromfile(f"{dn}/h{l}.f32", np.float32))
            rd = "-"
            if os.path.exists(f"{dn}/route{l}.i32"):
                rn, rm = np.fromfile(f"{dn}/route{l}.i32", np.int32), np.fromfile(f"{dm}/route{l}.i32", np.int32)
                rd = int((rn != rm).sum())
                if rd:
                    fails.append(f"{case} route{l} {rd} differ")
            for t_, v_ in (("a", a_), ("f", f_), ("h", h_)):
                check(f"{case} {t_}{l}", v_)
            kind = f"{'MLA' if mla[l] else 'KDA'}+{'MoE' if r.moe[l] else 'dense'}"
            lines.append(f"  {case}: {l:5d}  {kind:12s}  {a_:.3e}  {f_:.3e}  {h_:.3e}  {rd}")
        lg = _rel(np.fromfile(f"{dm}/logits.f32", np.float32), np.fromfile(f"{dn}/logits.f32", np.float32))
        check(f"{case} logits", lg)
        lines.append(f"  {case}: logits rel {lg:.3e}")

    def Ref(d):
        return ref.Ref(d)

    # bf16 widening: numpy and MLX bit-exact
    u = rng.integers(0, 2 ** 16, 4096, dtype=np.uint16)
    u = u[(u & 0x7F80) != 0x7F80]  # finite only
    same = np.array_equal(bf16_to_f32_np(u).view(np.uint32), np.array(bf16_to_f32_mx(mx.array(u))).view(np.uint32))
    lines.append(f"  bf16 -> fp32 widening, numpy vs MLX bit-exact: {same}")
    if not same:
        fails.append("bf16 widening")

    # A: one sequence with an image (3 rows from a 1 x 2 x 6 grid), M-RoPE positions, KDA eval every 5 steps
    T = 20
    ids = rng.integers(1, V - 1, T)
    ids[6:9] = img
    grids = [(1, 2, 6)]
    pos3 = ref.rope_index(list(ids), grids, img, 2)
    rows = np.nonzero(ids == img)[0]
    vals = rng.standard_normal((len(rows), D)).astype(np.float32)
    dA = os.path.join(base, "A")
    os.makedirs(dA, exist_ok=True)
    pos3.astype(np.int32).tofile(os.path.join(dA, "pos3.i32"))
    vals.tofile(os.path.join(dA, "embeds.f32"))
    tok_s = ",".join(map(str, ids))
    dn, dm = os.path.join(dA, "numpy"), os.path.join(dA, "mlx")
    os.makedirs(dn, exist_ok=True)
    Ref(ck).forward(ids, L, dn, pos3=pos3, embeds=(rows, vals))
    validate(parser.parse_args([ck, "--tokens", tok_s, "--pos3", os.path.join(dA, "pos3.i32"), "--embeds",
                                os.path.join(dA, "embeds.f32"), "--out", dm, "--kda-every", "5", "--cpu"]))
    compare("A", dn, dm)

    # B: the same with forced routes (the numpy run's own route<l>.i32)
    dBn, dBm = os.path.join(base, "B", "numpy"), os.path.join(base, "B", "mlx")
    os.makedirs(dBn, exist_ok=True)
    r = Ref(ck)
    r.force_routes = dn
    r.forward(ids, L, dBn, pos3=pos3, embeds=(rows, vals))
    validate(parser.parse_args([ck, "--tokens", tok_s, "--pos3", os.path.join(dA, "pos3.i32"), "--embeds",
                                os.path.join(dA, "embeds.f32"), "--out", dBm, "--force-routes", dn, "--cpu"]))
    compare("B", dBn, dBm)

    # C: KLD reference, 2 sources x 3 windows of 17 tokens, groups of 2 windows (2 + 1 per source tail)
    dC = os.path.join(base, "C")
    os.makedirs(dC, exist_ok=True)
    srcs = []
    for s_, nw in (("src1.txt", 200), ("src2.txt", 130)):
        pth = os.path.join(dC, s_)
        open(pth, "w").write(" ".join(f"w{i}" for i in rng.integers(1, V - 1, nw)))
        srcs.append("file:" + pth)
    ctx, skip, top, N = 16, 4, 40, 3
    store = os.path.join(dC, "ref")
    kld_ref(parser.parse_args([ck, "--data", "+".join(srcs), "--windows", str(N), "--ctx", str(ctx), "--skip", str(skip),
                               "--top", str(top), "--batch", "2", "--save-ref", store, "--kda-every", "7", "--cpu"]))
    meta = json.load(open(os.path.join(store, "meta.json")))
    win = np.load(os.path.join(store, "windows.npy"))
    hid, tix = np.load(os.path.join(store, "hidden.npy")), np.load(os.path.join(store, "top_idx.npy"))
    tlp, nll = np.load(os.path.join(store, "top_lp.npy")), np.load(os.path.join(store, "nll.npy"))
    exp_w = []
    for s_ in srcs:
        words = [int(w[1:]) for w in open(s_[5:]).read().split()]
        nwin = len(words) // (ctx + 1)
        exp_w += [words[p * (ctx + 1):(p + 1) * (ctx + 1)] for p in [i * (nwin // N) for i in range(N)]]
    ok_w = np.array_equal(win, np.array(exp_w, np.int32))
    if not ok_w:
        fails.append("C windows")
    lines.append(f"  C: windows.npy {win.shape} as stream_kld.windows_from picks: {ok_w}; calib "
                 f"{np.load(os.path.join(store, 'calib.npy')).shape}; text params {meta['ref_text_params']}")
    rn = Ref(ck)
    nw_np = rn.ck.get("model.norm.weight").astype(np.float32)
    nll_np = {}
    lines.append("  C: window  rel hidden  rel logprob(top)  max|d nll|  top_idx differing")
    for wi in range(len(win)):
        dw = os.path.join(dC, f"np{wi}")
        os.makedirs(dw, exist_ok=True)
        lg = rn.forward(win[wi, :ctx], L, dw)[skip:].astype(np.float64)
        hl = np.fromfile(os.path.join(dw, f"h{L - 1}.f32"), np.float32).reshape(ctx, D)
        hn = ref.rmsnorm(hl, nw_np, tc["rms_norm_eps"])[skip:]
        lp = lg - (lg.max(-1, keepdims=True) + np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1, keepdims=True)))
        order = np.argsort(-lp, -1, kind="stable")[:, :top]
        tgt = win[wi, skip + 1:ctx + 1]
        nl_np = -lp[np.arange(ctx - skip), tgt]
        nll_np.setdefault(meta["tags"][wi], []).append(nl_np)
        rh = _rel(hid[wi], hn)
        rl = _rel(tlp[wi], np.take_along_axis(lp, tix[wi].astype(np.int64), -1))
        dnl = float(np.abs(nll[wi] - nl_np).max())
        ti = int((tix[wi] != order).sum())
        check(f"C hidden{wi}", rh)
        check(f"C lp{wi}", rl)
        check(f"C nll{wi}", dnl)
        if ti:
            fails.append(f"C top_idx{wi} {ti} differ")
        lines.append(f"  C: {wi:6d}  {rh:.3e}   {rl:.3e}        {dnl:.3e}   {ti}")
    for t_, v_ in nll_np.items():
        pp = float(np.exp(np.concatenate(v_).mean()))
        check(f"C ppl {t_}", abs(meta["ref_ppl"][t_] / pp - 1))
        lines.append(f"  C: ppl {t_}: store {meta['ref_ppl'][t_]:.6f}, numpy {pp:.6f}")
    print("\n".join(["selftest (CPU, fp32 vs fp32; rel = max |mlx - numpy| / max |numpy|):"] + lines))
    print(f"selftest: worst {worst:.3e}; {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)} ({base})")
    return 0 if not fails else 1


# ---------------------------------------------------------------- main

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="the BF16 snapshot (config.json, model.safetensors.index.json, shards)")
    v = ap.add_argument_group("validation")
    v.add_argument("--tokens", help="comma-separated token ids (one sequence)")
    v.add_argument("--pos3", metavar="FILE", help="int32 [3][T] positions (t, h, w), lingsante_ref.py's pos3.i32")
    v.add_argument("--embeds", metavar="FILE", help="fp32 [n_img][D] rows for the image placeholders (V_out.f32)")
    v.add_argument("--embeds-rows", metavar="R,R,...", help="the rows --embeds replaces (default: ids == image_token_id)")
    v.add_argument("--force-routes", metavar="DIR", help="route<l>.i32 of an earlier run: those experts, weights "
                   "from this run's router logits (lingsante_ref.py --force-routes)")
    v.add_argument("--out", metavar="DIR", help="dump directory")
    k = ap.add_argument_group("KLD reference")
    k.add_argument("--data", help="sources separated by +, each file:PATH")
    k.add_argument("--windows", type=int, default=16, help="windows per source (default 16)")
    k.add_argument("--ctx", type=int, default=2048)
    k.add_argument("--skip", type=int, default=64)
    k.add_argument("--top", type=int, default=1024, help="top log-probs kept per position")
    k.add_argument("--save-ref", metavar="DIR", help="the RefStore directory")
    k.add_argument("--batch", type=int, default=32, help="windows per group inside a layer (default 32)")
    ap.add_argument("--layers", type=int, default=0, help="stop after N layers (default: all)")
    ap.add_argument("--kda-every", type=int, default=64, help="KDA recurrence: evaluate every N steps")
    ap.add_argument("--no-prefetch", action="store_true", help="do not read the next layer while this one runs")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (debugging)")
    ap.add_argument("--cache-gb", type=float, default=4.0, help="MLX buffer cache limit (GB)")
    ap.add_argument("--selftest", nargs="?", const="", metavar="DIR", help="CPU selftest on a tiny random checkpoint")
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.selftest is not None:
        sys.exit(selftest(a.selftest, ap))
    if not a.model:
        ap.error("MODEL is required")
    init_mx(cpu=a.cpu, cache_gb=a.cache_gb)
    if a.data:
        if not a.save_ref:
            ap.error("--data needs --save-ref DIR")
        if a.tokens or a.force_routes or a.embeds or a.pos3:
            ap.error("--data excludes --tokens / --force-routes / --embeds / --pos3")
        kld_ref(a)
    elif a.tokens:
        if not a.out:
            ap.error("--tokens needs --out DIR")
        vault_guard(a.out)
        validate(a)
    else:
        ap.error("give --tokens (validation) or --data (KLD reference)")


if __name__ == "__main__":
    main()
