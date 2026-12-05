#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Qwen4 (qwen4_moe = qwen4_exp math; Qwen/Qwen4-35B-A3B) BF16 reference in MLX: fp32 activations, layer-streamed.

The specification is transformers' modeling_qwen4_exp.py (main = 5.26.0; qwen4_moe only subclasses it), text
path, batch 1 per window, no cache, no padding (docs/qwen4_exp.md has the formulas). Layer-major: a layer's
tensors are read from the BF16 safetensors shards with os.pread into host memory, handed to MLX and widened
bf16 -> fp32 exactly (bits << 16); every window's residual goes through the layer, then the layer is dropped
(the next one is read by a thread meanwhile). Every matmul is fp32 x fp32. No quantized path, no mx.dequantize,
no repository code, no transformers at run time (the tokenizer, for --text / --data only, is tokenizer.json
through `tokenizers`). Official HF names: model.language_model.*, lm_head.weight, mtp.*; fused experts
mlp.experts.gate_up_proj [E, 2I, D] (gate first) / down_proj [E, D, I]; the n-gram table
...ple.ple_embedding.ngram_embedding.shard_<k>.weight, whose rows are read one by one (never loaded whole).

What it computes (transformers' Qwen4ExpTextModel.forward):
  embedding, 4 hyper-connection streams (hidden.repeat(1, 1, hc_count)); per layer: PLE (n-gram hashing,
  pread rows, gate, three grouped norms, dilated depthwise conv) at the ple_layer_ids layers, the attention HC
  block (grouped hc_norm, silu/sigmoid low-rank mix, 2 sigmoid(./hc) injection), Gated DeltaNet in its
  recurrent form (fp32 state, causal conv, FLA l2norm, sigmoid output gate) or QSA (q/gate split, q_norm,
  k_norm, partial interleaved M-RoPE, GQA, indexer selection: blocks of 4, top budget/4 blocks, the tail;
  ties to the lowest block index, transformers' `deterministic=True` rule and Espetero's), the MoE HC block,
  MoE (softmax router, top-k, norm_topk_prob, sigmoid-gated shared expert); final mixer; lm_head.
  Rows with n <= budget + ratio - 1 visible tokens (2051) are dense causal, exactly (docs 4.3).
  RoPE as transformers: fp32 inv_freq, fp32 angle = position * inv_freq, cos / sin of it.

Validation dumps:
    python3 -I tools/qwen4_mlx_ref.py MODEL (--tokens ID,ID,... | --text "...") --out DIR
        [--ref-json FILE] [--npz FILE] [--logits all|last] [--layers N] [--pos3 pos3.i32]
        [--mtp [--mtp-norm grouped|global]] [--qsa-bf16]
  DIR/h<l>.f32   fp32 [T][4 D] the residual streams after layer l (stream-major: (s, c) at s D + c), the layout
                 of Espetero's ESPETERO_Q4_DUMP P<pass>_H<l>.f32 and of glm5_ref.py's h<l>.f32
  DIR/a<l>.f32, f<l>.f32   fp32 [T][D] the token mixer's (GDN / QSA) and the MoE's outputs (before injection)
  DIR/route<l>.i32         int32 [T][K] routed experts, descending probability
  DIR/sel<l>.i32           QSA layers, when some row is sparse: int32 [T][budget / 4] selected block ids,
                           ascending, -1 padded (dense rows list all their complete blocks); the tail
                           4 nb .. t is always attended
  DIR/ngram_rows.i32, ngram_e.f32   PLE layer: int32 [T][16] global n-gram table rows, fp32 [T][ple_embed_dim]
                           the concatenated rows (Espetero: P<pass>_e16.f16)
  DIR/logits.f32           fp32 [T][V] (--logits last: [1][V]), with all layers
  DIR/mtp_logits.f32, mtp_h.f32   --mtp: the MTP head teacher-forced over the prompt: row i takes token i + 1
                           (the last row the argmax of the last logits) and the trunk's pre-mixer residual of
                           row i, at position i; [T][V] and the head's pre-mixer residual [T][4 D]
  DIR/case.json
  --ref-json FILE: parity_test --ref format ({"backend", "cases": [{"text", "ids", "last_logits"}]}); an
    existing FILE gets this case added (a case with the same ids replaced): build/parity_test MODEL --ref FILE.
  --npz FILE: q4_parity_layers.py's reference (flashnext_trace.py --dump layout: ids, prompt_len, last_logits,
    H00.. [T][4 D] fp32), written layer by layer: q4_parity_layers.py --ultra Q4DUMP --ref FILE --width 8192.

KLD reference (stream_kld.py's RefStore, as tools/lingsante_mlx_ref.py writes it):
    python3 -I tools/qwen4_mlx_ref.py MODEL --data file:A+file:B --windows N --save-ref DIR
        [--ctx 2048] [--skip 64] [--top 1024] [--batch 32] [--layers N]
  hidden.npy holds the mixer's output (the LM head's input). Text bits / params leave out the vision tower, mtp.*
  and the n-gram table (its bits are meta.json's ple_table_bits).

    python3 -I tools/qwen4_mlx_ref.py --selftest [DIR]
  CPU only: a tiny random qwen4_moe checkpoint in the official layout; transformers' Qwen4MoeForCausalLM (fp32,
  eager, `select_topk_indices(deterministic=True)`) and this tool on it; relative difference per layer.
"""
import argparse
import hashlib
import json
import math
import os
import re
import resource
import struct
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

mx = None  # mlx.core, imported by init_mx (after the device choice)
_TOOL = os.path.abspath(__file__)
ATTN_CHUNK = 512  # query rows per attention block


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
    info = {"tool": "tools/qwen4_mlx_ref.py", "tool_md5": hashlib.md5(open(_TOOL, "rb").read()).hexdigest()}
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

    def pread_into(self, path, off, mv):
        fd, got, nb = self._fd(path), 0, len(mv)
        while got < nb:
            if hasattr(os, "preadv"):
                r = os.preadv(fd, [mv[got:]], off + got)
            else:
                b = os.pread(fd, nb - got, off + got)
                mv[got:got + len(b)] = b
                r = len(b)
            if r <= 0:
                raise IOError(f"{path}: short read at {off + got}")
            got += r

    def read_into(self, name, buf):
        path, off, nb, dt, shape = self.loc[name]
        mv = memoryview(buf).cast("B")
        if len(mv) != nb:
            raise ValueError(f"{name}: {nb} bytes into a {len(mv)}-byte buffer")
        self.pread_into(path, off, mv)

    def raw(self, name):
        _, _, nb, dt, shape = self.loc[name]
        buf = np.empty(nb, np.uint8)
        self.read_into(name, buf)
        return buf, dt, shape

    def f32(self, name):
        return to_f32(*self.raw(name))

    def i64(self, name):
        raw, dt, shape = self.raw(name)
        if dt != "I64":
            raise ValueError(f"{name}: {dt}, I64 expected")
        return raw.view("<i8").reshape(shape)

    def u16(self, name):
        raw, dt, shape = self.raw(name)
        if dt != "BF16":
            raise ValueError(f"{name}: {dt}, BF16 expected")
        return raw.view(np.uint16).reshape(shape)


# ---------------------------------------------------------------- config and n-gram constants (transformers')

_M64 = (1 << 64) - 1
_SM_GAMMA, _SM_M1, _SM_M2, _PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def _splitmix64(v):
    v = (v + _SM_GAMMA) & _M64
    v = ((v ^ (v >> 30)) * _SM_M1) & _M64
    v = ((v ^ (v >> 27)) * _SM_M2) & _M64
    return (v ^ (v >> 31)) & _M64


def _is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def ngram_consts(vocab, ngram_size, heads, base, divisor, seed, pli):
    """transformers' Qwen4ExpTextNGramEmbedding constants for PLE layer pli: (multipliers [ngram_size],
    prime vocab sizes [heads], offsets [heads], padded row count). Head h gets the (g+1)-th prime >= base,
    g = pli * heads + h; multipliers 2 (splitmix64(seed + 10007 pli + gamma (i+1)) mod half) + 1."""
    mmax = ((1 << 63) - 1) // max(vocab, 1)
    half = max(1, mmax // 2)
    bseed = seed + _PRIME_1 * pli
    mult = [2 * (_splitmix64((bseed + _SM_GAMMA * (i + 1)) & _M64) % half) + 1 for i in range(ngram_size)]
    need = pli * heads + heads
    primes, p = [], base - 1
    while len(primes) < need:
        p += 1
        if _is_prime(p):
            primes.append(p)
    sizes = primes[pli * heads:need]
    offs = [int(x) for x in np.concatenate([[0], np.cumsum(sizes)[:-1]])]
    total = int(sum(sizes))
    padded = -(-total // divisor) * divisor
    return mult, sizes, offs, padded


class Cfg:
    """text_config fields with Qwen4MoeTextConfig's defaults (transformers 5.26)."""

    def __init__(self, root):
        tc = root.get("text_config", root)
        self.root, self.tc = root, tc
        g = tc.get
        self.D, self.L, self.eps, self.V = tc["hidden_size"], tc["num_hidden_layers"], g("rms_norm_eps", 1e-6), tc["vocab_size"]
        lt = g("layer_types")
        if lt is None:
            iv = g("full_attention_interval", 4)
            lt = ["linear_attention" if (i + 1) % iv else "indexed_attention" for i in range(self.L)]
        bad = set(lt) - {"linear_attention", "full_attention", "indexed_attention", "qwen_sparse_attention"}
        if bad or len(lt) != self.L:
            raise SystemExit(f"layer_types: unsupported {sorted(bad)} or {len(lt)} entries for {self.L} layers")
        self.qsa = [t != "linear_attention" for t in lt]
        if g("hidden_act", "silu") != "silu":
            raise SystemExit(f"hidden_act {g('hidden_act')}: only silu")
        self.H, self.KVH = tc["num_attention_heads"], tc["num_key_value_heads"]
        self.hd = g("head_dim") or self.D // self.H
        rp = g("rope_parameters") or {}
        self.theta = float(rp.get("rope_theta", g("rope_theta", 1e7)))
        self.prf = float(rp.get("partial_rotary_factor", g("partial_rotary_factor", 1.0)))
        self.rot = int(self.hd * self.prf)
        self.msec = list(rp.get("mrope_section", [11, 11, 10]))
        rt = rp.get("rope_type", rp.get("type", "default"))
        if rt != "default":
            raise SystemExit(f"rope_type {rt}: only default")
        if sum(self.msec) != self.rot // 2:
            raise SystemExit(f"mrope_section {self.msec} must sum to {self.rot // 2}")
        self.nk, self.nv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        self.dk, self.dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        self.gate_act = g("output_gate_type") or g("hidden_act", "silu")
        if self.gate_act not in ("sigmoid", "silu"):
            raise SystemExit(f"output_gate_type {self.gate_act}")
        self.E, self.K = tc["num_experts"], tc["num_experts_per_tok"]
        self.I, self.Ish = tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
        self.norm_topk = g("norm_topk_prob", True)
        self.S, self.R = g("hc_count", 4), g("hc_lowrank", 320)
        self.W = self.S * self.D
        self.ih, self.ikv, self.idim = g("indexer_n_heads", 4), g("indexer_kv_heads", 1), g("indexer_head_dim", 256)
        self.budget, self.ratio = g("indexer_budget", 2048), g("indexer_compress_ratio", 4)
        if self.ikv != 1 or self.budget % self.ratio or self.rot > self.idim:
            raise SystemExit("indexer: kv heads must be 1, budget a multiple of the ratio, rotary dims <= head dim")
        self.topb = self.budget // self.ratio
        self.t_sparse = self.ratio * (self.topb + 1) - 1  # first 0-based row whose nb exceeds topb (2051)
        self.ple_ids = sorted(set(g("ple_layer_ids") or []))
        self.ple_layers = {pid - 1: i for i, pid in enumerate(self.ple_ids)}  # layer index -> ple_layer_index
        self.pdim = g("ple_embed_dim") or self.D
        self.pconv, self.ngram, self.hpn = g("ple_conv_kernel_size", 4), g("ngram_size", 3), g("heads_per_ngram", 8)
        self.nheads = (self.ngram - 1) * self.hpn
        self.nbase, self.ndiv = g("ngram_vocab_size_base", 20_000_000), g("make_ngram_vocab_size_divisible_by", 128)
        self.seed = g("seed", 1234)
        eos = g("eos_token_id")
        self.eos = eos[0] if isinstance(eos, list) else eos
        if self.ple_ids and self.eos is None:
            raise SystemExit("eos_token_id must be set with PLE layers")
        self.mtp_layers = g("mtp_num_hidden_layers") or g("num_mtp_layers") or 0


# ---------------------------------------------------------------- math (transformers', in MLX fp32)

def silu(x):
    return x * mx.sigmoid(x)


def softplus(x):  # torch F.softplus(beta=1, threshold=20)
    return mx.where(x > 20, x, mx.log1p(mx.exp(mx.minimum(x, 20.0))))


def rms(x, eps):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)


def rms_grouped(x, w1, S, D, eps):
    """Qwen4 grouped RMSNorm over [..., S D]: per D-slice, times the (1 + w) of the whole width."""
    sh = x.shape
    return (rms(x.reshape(*sh[:-1], S, D), eps) * w1.reshape(S, D)).reshape(sh)


def softmax(x):
    m = mx.max(x, axis=-1, keepdims=True)
    e = mx.exp(x - m)
    return e / mx.sum(e, axis=-1, keepdims=True)


def rope(x, c, s):
    """rotate_half RoPE on the first c.shape[-1] dims (pairs i, i + r/2); c, s broadcast against x[..., :r]."""
    r = c.shape[-1]
    xr = x[..., :r]
    rh = mx.concatenate([-xr[..., r // 2:], xr[..., :r // 2]], axis=-1)
    out = xr * c + rh * s
    return out if r == x.shape[-1] else mx.concatenate([out, x[..., r:]], axis=-1)


def round_bf16(x):
    return x.astype(mx.bfloat16).astype(mx.float32)


def fake_quant(w, gs, bits=8):
    """w (fp32 holding bf16 values, or bf16 bits as uint16) -> fp32: MLX's affine quantization of the bf16 tensor
    along its last axis in groups of gs (bf16 scales and biases, as `espetero quantize` writes them, which equals
    mx.quantize up to one-step ties), dequantized in fp32. Groups lie within rows, so a slice of rows quantizes as
    in the whole tensor."""
    wb = w.view(mx.bfloat16) if w.dtype == mx.uint16 else w.astype(mx.bfloat16)
    shape = wb.shape
    q, sc, bi = mx.quantize(wb.reshape(-1, shape[-1]), group_size=gs, bits=bits)
    return mx.dequantize(q, sc.astype(mx.float32), bi.astype(mx.float32), group_size=gs, bits=bits).reshape(shape)


def _gdn_step(S, q, k, v, dec, beta):
    """transformers' torch_recurrent_gated_delta_rule step. S [B, H, Dk, Dv]; q, k [B, H, Dk]; v [B, H, Dv];
    dec = exp(g), beta [B, H]."""
    S = S * dec[..., None, None]
    kv = (k[..., None, :] @ S)[..., 0, :]
    u = (v - kv) * beta[..., None]
    S = S + k[..., :, None] * u[..., None, :]
    o = (q[..., None, :] @ S)[..., 0, :]
    return S, o


def shift_right_ignore_eos(th, s, eos):
    """transformers' _shift_right_ignore_eos for one row of the token history."""
    if s == 0:
        return th
    n = th.shape[0]
    pos = np.arange(n, dtype=np.int64)
    eos_pos = np.where(th == eos, pos, -1)
    prev = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
    in_seg = pos - (prev + 1)
    src = pos - s
    shifted = th[np.clip(src, 0, None)]
    return np.where((in_seg >= s) & (src >= 0), shifted, eos)


class Model:
    def __init__(self, d, gdn_every=64, prefetch=True, qsa_bf16=False, mtp_norm="grouped", fake_q8=False):
        self.d, self.sh = d, Shards(d)
        self.fq = fake_q8
        root = json.load(open(os.path.join(d, "config.json")))
        if root.get("model_type") not in (None, "qwen4_moe", "qwen4_exp", "qwen4_moe_text", "qwen4_exp_text"):
            log(f"warning: model_type {root.get('model_type')}")
        self.c = c = Cfg(root)
        loc = self.sh.loc
        self.pre = next((p for p in ("model.language_model.", "model.", "language_model.model.")
                         if p + "embed_tokens.weight" in loc), None)
        if self.pre is None:
            raise SystemExit("no embed_tokens.weight under model.language_model. / model. / language_model.model.")
        self.head_name = next((h for h in ("lm_head.weight", "language_model.lm_head.weight") if h in loc), None)
        if self.head_name is None:
            raise SystemExit("no lm_head.weight (tied embeddings are not Qwen4's)")
        self.mtp_pre = next((p for p in ("mtp.", "model.mtp.", "language_model.mtp.") if p + "fc_hidden.weight" in loc), None)
        self.gdn_every, self.prefetch, self.qsa_bf16, self.mtp_norm = gdn_every, prefetch, qsa_bf16, mtp_norm
        self._step = mx.compile(_gdn_step)
        self.by_layer = {}
        lp = self.pre + "layers."
        for k in loc:
            if k.startswith(lp):
                self.by_layer.setdefault(int(k[len(lp):].split(".")[0]), []).append(k)
        # n-gram tables and constants
        self.ple = {}
        for l, pli in c.ple_layers.items():
            p = f"{self.P(l)}ple.ple_embedding."
            shards = sorted(((int(m.group(1)), k) for k in self.by_layer.get(l, [])
                             if (m := re.fullmatch(re.escape(p) + r"ngram_embedding\.shard_(\d+)\.weight", k))))
            names = [k for _, k in shards] or ([p + "ngram_embedding.weight"] if p + "ngram_embedding.weight" in loc else [])
            if not names or [i for i, _ in shards] != list(range(len(shards))):
                raise SystemExit(f"layer {l}: n-gram shards missing or not 0..K-1")
            width = loc[names[0]][4][1]
            if any(loc[n][3] != "BF16" or loc[n][4][1] != width for n in names):
                raise SystemExit(f"layer {l}: n-gram shards must be BF16 [rows, {width}]")
            if width * c.nheads != c.pdim:
                raise SystemExit(f"layer {l}: row width {width} x {c.nheads} heads != ple_embed_dim {c.pdim}")
            rows = [loc[n][4][0] for n in names]
            mult, sizes, offs, padded = ngram_consts(c.V, c.ngram, c.nheads, c.nbase, c.ndiv, c.seed, pli)
            check = {}
            for nm, want in (("layer_multipliers", mult), ("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", offs)):
                if p + nm in loc:
                    got = [int(x) for x in self.sh.i64(p + nm)]
                    check[nm] = got == [int(x) for x in want]
                    if got != [int(x) for x in want]:
                        raise SystemExit(f"layer {l}: {nm} in the file {got[:4]}... != computed {want[:4]}...")
            if sum(rows) != padded:
                raise SystemExit(f"layer {l}: n-gram table has {sum(rows)} rows, {padded} computed")
            self.ple[l] = {"pli": pli, "names": names, "starts": np.concatenate([[0], np.cumsum(rows)]).astype(np.int64),
                           "width": width, "mult": [int(x) for x in mult], "sizes": np.asarray(sizes, np.int64),
                           "offs": np.asarray(offs, np.int64), "rows": int(padded), "buffers_checked": check}
        self.need_rows = {}
        self.t = {}
        self.last_ties = []

    def P(self, l):
        return f"{self.pre}layers.{l}."

    def kind(self, l):
        return ("QSA" if self.c.qsa[l] else "GDN") + ("+PLE" if l in self.c.ple_layers else "")

    def rb(self, x):
        return round_bf16(x) if self.qsa_bf16 else x

    # ---- --fake-q8: the weights as Espetero's q8 holds them (`quantize --fmt "*=affine:8:64" --ple-bits 8`):
    # every matrix (2-D weight, the fused experts, embeddings, lm_head) affine 8-bit in groups of 64 along the input
    # axis, the n-gram table in groups of 32; norms, conv1d, A_log and dt_bias stay BF16.
    def wq(self, w):
        """fp32 matrix -> itself, or its q8 value with --fake-q8 (2-D only; vectors and conv kernels stay)."""
        return fake_quant(w, 64) if self.fq and w.ndim == 2 else w

    def wx(self, bits):
        """an expert's bf16 bits -> fp32 (already fp32 with --fake-q8: upload() quantized the stack)."""
        return bits if bits.dtype == mx.float32 else bf16_to_f32_mx(bits)

    # ---- n-gram rows (host)
    def ngram_rows(self, ids, l):
        """ids int [n, T] -> global n-gram table rows int64 [n, T, heads] (transformers' hashing, no cache)."""
        c, pl = self.c, self.ple[l]
        M, sizes, offs = pl["mult"], pl["sizes"], pl["offs"]
        out = []
        for row in np.asarray(ids, np.int64):
            th = np.concatenate([np.full(c.ngram - 1, c.eos, np.int64), row])
            sh = [shift_right_ignore_eos(th, s, c.eos) for s in range(c.ngram)]
            blocks = []
            for ng in range(2, c.ngram + 1):
                st = (ng - 2) * c.hpn
                mixed = sh[0] * np.int64(M[0])
                for p in range(1, ng):
                    mixed = np.bitwise_xor(mixed, sh[p] * np.int64(M[p]))
                blocks.append(np.remainder(mixed[:, None], sizes[None, st:st + c.hpn]) + offs[None, st:st + c.hpn])
            out.append(np.concatenate(blocks, axis=-1)[c.ngram - 1:])
        return np.stack(out)

    def prepare_ngram(self, ids):
        self.need_rows = {}
        for l in self.ple:
            r = self.ngram_rows(ids, l)
            u, inv = np.unique(r, return_inverse=True)
            self.need_rows[l] = (r, u, inv.reshape(r.shape))

    def read_rows(self, l, u):
        """Rows u (sorted, unique) of layer l's n-gram table -> uint16 [len(u), width], by pread (adjacent rows
        coalesced, a few threads: the table may sit on a spinning disk)."""
        pl = self.ple[l]
        width, starts = pl["width"], pl["starts"]
        out = np.empty((len(u), width), np.uint16)
        k = np.searchsorted(starts, u, side="right") - 1
        runs, i = [], 0
        while i < len(u):
            j = i + 1
            while j < len(u) and k[j] == k[i] and u[j] == u[j - 1] + 1 and j - i < 4096:
                j += 1
            runs.append((i, j))
            i = j

        def job(chunk):
            for i0, i1 in chunk:
                path, off, _, _, _ = self.sh.loc[pl["names"][k[i0]]]
                local = int(u[i0] - starts[k[i0]])
                self.sh.pread_into(path, off + local * width * 2, memoryview(out[i0:i1]).cast("B"))

        nt = 8
        with ThreadPoolExecutor(nt) as ex:
            list(ex.map(job, [runs[t::nt] for t in range(nt)]))
        return out

    # ---- weights of one block: host bytes (thread), then MLX arrays (main thread)
    def fetch(self, prefix, names, rows_layer=None):
        t0 = time.time()
        small, big, nbytes = {}, {}, 0
        for k in sorted(names):
            s = k[len(prefix):]
            if s in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                _, _, nb, dt, shape = self.sh.loc[k]
                if dt != "BF16":
                    raise ValueError(f"{k}: {dt}, BF16 expected")
                buf = np.empty(shape, np.uint16)
                self.sh.read_into(k, buf)
                big[s] = buf
                nbytes += buf.nbytes
                continue
            if "ngram_embedding." in s or s.endswith(("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")):
                continue
            small[s] = self.sh.raw(k)
            nbytes += small[s][0].nbytes
        if not all(n in big for n in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
            raise SystemExit(f"{prefix}: fused experts mlp.experts.gate_up_proj / down_proj expected")
        if rows_layer is not None and rows_layer in self.need_rows:
            u = self.need_rows[rows_layer][1]
            big["ngram_rows"] = self.read_rows(rows_layer, u)
            nbytes += big["ngram_rows"].nbytes
        return small, big, time.time() - t0, nbytes

    def fetch_layer(self, l):
        return self.fetch(self.P(l), self.by_layer.get(l, []), rows_layer=l if l in self.ple else None)

    def upload(self, small, big):
        W = {}
        for k in list(small):
            W[k] = self.wq(mx.array(to_f32(*small.pop(k))))
        mx.eval(list(W.values()))
        for k in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
            W[k] = mx.array(big.pop(k))  # bf16 bits on the device; one expert widened at a time
            if self.fq:
                W[k] = fake_quant(W[k], 64)  # the whole stack in fp32 (3.2 GB a layer)
            mx.eval(W[k])
        if "ngram_rows" in big:
            W["ngram_rows"] = mx.array(bf16_to_f32_np(big.pop("ngram_rows")))
            if self.fq:
                W["ngram_rows"] = fake_quant(W["ngram_rows"], 32)
            mx.eval(W["ngram_rows"])
        return W

    # ---- RoPE tables (transformers: fp32 inv_freq, fp32 angles)
    def rope_tables(self, pos3):
        """pos3 [3, T] (t, h, w) -> cos, sin fp32 [T, rot] (interleaved M-RoPE recomposition, cat(f, f))."""
        c = self.c
        half = c.rot // 2
        e = np.arange(0, c.rot, 2, dtype=np.float32) / np.float32(c.rot)
        inv = (np.float32(1.0) / (np.float64(c.theta) ** e.astype(np.float64)).astype(np.float32)).astype(np.float32)
        sel = np.zeros(half, np.int64)
        sel[1:c.msec[1] * 3:3] = 1
        sel[2:c.msec[2] * 3:3] = 2
        pos3 = np.asarray(pos3, np.int64)
        ang = pos3[sel, :].T.astype(np.float32) * inv[None, :]  # [T, half], fp32 products
        cos = np.cos(ang.astype(np.float64)).astype(np.float32)
        sin = np.sin(ang.astype(np.float64)).astype(np.float32)
        return mx.array(np.concatenate([cos, cos], -1)), mx.array(np.concatenate([sin, sin], -1))

    # ---- hyper-connections (Qwen4ExpTextGatedResidual)
    def hc(self, h, W, p, combine=True):
        c = self.c
        sh = h.shape
        h2 = h.reshape(-1, c.W)
        N = rms_grouped(h2, 1.0 + W[p + "hc_norm.weight"], c.S, c.D, c.eps)
        a = silu((N @ W[p + "input_mix_weight_down.weight"].T) / c.S)
        m = mx.sigmoid(a @ W[p + "input_mix_weight_up.weight"].T).reshape(-1, c.S, c.D)
        x = mx.mean(m * N.reshape(-1, c.S, c.D), axis=-2).reshape(*sh[:-1], c.D)
        if not combine:
            return x
        inj = (2 * mx.sigmoid((N @ W[p + "block_inject_weight.weight"].T) / c.S)).reshape(*sh[:-1], c.S)
        return x, inj

    def inject(self, h, inj, y):
        c = self.c
        return h + (y[..., None, :] * inj[..., None]).reshape(h.shape)

    # ---- PLE (Qwen4ExpTextPLELayer) at the ple_layer_ids layers
    def ple_block(self, h, W, e):
        c = self.c
        B, T, _ = h.shape
        e2 = e.reshape(B * T, -1)
        Kp = rms_grouped(e2 @ W["ple.key_proj.weight"].T, 1.0 + W["ple.norm_key.weight"], c.S, c.D, c.eps).reshape(-1, c.S, c.D)
        Vp = e2 @ W["ple.value_proj.weight"].T
        Q = rms_grouped(h.reshape(B * T, c.W), 1.0 + W["ple.norm_query.weight"], c.S, c.D, c.eps).reshape(-1, c.S, c.D)
        g = mx.sum(Kp * Q, axis=-1, keepdims=True) / math.sqrt(c.D)
        g = mx.sqrt(mx.maximum(mx.abs(g), 1e-6)) * mx.sign(g)
        G = (mx.sigmoid(g) * Vp[:, None, :]).reshape(B, T, c.W)
        Gn = rms_grouped(G, 1.0 + W["ple.norm_conv.weight"], c.S, c.D, c.eps)
        w = W["ple.conv1d.weight"].reshape(c.W, -1)
        k, dil = w.shape[1], c.ngram
        pad = (k - 1) * dil
        gp = mx.concatenate([mx.zeros((B, pad, c.W), mx.float32), Gn], axis=1)
        conv = gp[:, 0:T] * w[:, 0]
        for j in range(1, k):
            conv = conv + gp[:, j * dil:j * dil + T] * w[:, j]
        return G + silu(conv)

    # ---- Gated DeltaNet (recurrent form)
    def gdn(self, x, W):
        c = self.c
        B, T, D = x.shape
        x2 = x.reshape(B * T, D)
        a_ = "linear_attn."
        kd, vd = c.nk * c.dk, c.nv * c.dv
        C = 2 * kd + vd
        p = (x2 @ W[a_ + "in_proj_qkv.weight"].T).reshape(B, T, C)
        z = (x2 @ W[a_ + "in_proj_z.weight"].T).reshape(B, T, c.nv, c.dv)
        bb = (x2 @ W[a_ + "in_proj_b.weight"].T).reshape(B, T, c.nv)
        aa = (x2 @ W[a_ + "in_proj_a.weight"].T).reshape(B, T, c.nv)
        w = W[a_ + "conv1d.weight"].reshape(C, -1)
        kw = w.shape[1]
        pp = mx.concatenate([mx.zeros((B, kw - 1, C), mx.float32), p], axis=1)
        cv = pp[:, 0:T] * w[:, 0]
        for i in range(1, kw):
            cv = cv + pp[:, i:i + T] * w[:, i]
        cv = silu(cv)
        q = cv[..., :kd].reshape(B, T, c.nk, c.dk)
        k = cv[..., kd:2 * kd].reshape(B, T, c.nk, c.dk)
        v = cv[..., 2 * kd:].reshape(B, T, c.nv, c.dv)
        r = c.nv // c.nk
        if r > 1:  # value head j reads key head j // r (repeat_interleave)
            q, k = mx.repeat(q, r, axis=2), mx.repeat(k, r, axis=2)
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)  # FLA l2norm
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        q = q / (c.dk ** 0.5)
        beta = mx.sigmoid(bb)
        g = -mx.exp(W[a_ + "A_log"]) * softplus(aa + W[a_ + "dt_bias"])
        dec = mx.exp(g)

        def tm(t):
            return mx.contiguous(mx.swapaxes(t, 0, 1))

        Qt, Kt, Vt, Dt, Bt = tm(q), tm(k), tm(v), tm(dec), tm(beta)
        del q, k, v, dec, beta, g, cv, pp, p
        mx.eval(Qt, Kt, Vt, Dt, Bt)
        t0 = time.time()
        S = mx.zeros((B, c.nv, c.dk, c.dv), mx.float32)
        outs, last = [], 0
        for t in range(T):
            S, o = self._step(S, Qt[t], Kt[t], Vt[t], Dt[t], Bt[t])
            outs.append(o)
            if t + 1 - last >= self.gdn_every or t == T - 1:
                mx.eval(S, *outs[last:])
                last = t + 1
        del Qt, Kt, Vt, Dt, Bt, S
        o = mx.swapaxes(mx.stack(outs), 0, 1)  # [B, T, nv, dv]
        del outs
        mx.eval(o)
        self.t["scan"] = self.t.get("scan", 0) + time.time() - t0
        act = mx.sigmoid(z) if c.gate_act == "sigmoid" else silu(z)
        on = rms(o, c.eps) * W[a_ + "norm.weight"] * act
        return (on.reshape(B * T, vd) @ W[a_ + "out_proj.weight"].T).reshape(B, T, D)

    # ---- QSA: indexer selection, then attention over the selection
    def indexer(self, x2, W, cs, B, T):
        """Per window: {row t: ascending selected block ids} for the sparse rows (t >= t_sparse), else None.
        self.last_ties: per window, the sparse rows whose budget/4-th and next scores are equal (the tie rule
        decides their selection)."""
        c = self.c
        self.last_ties = [[] for _ in range(B)]
        if T <= c.t_sparse:
            return [None] * B
        rb, a_ = self.rb, "self_attn.indexer."
        cos, sin = cs
        qk = rb(x2 @ W[a_ + "index_qk_proj.weight"].T)
        iq = qk[:, :c.ih * c.idim].reshape(B, T, c.ih, c.idim)
        kr = qk[:, c.ih * c.idim:].reshape(B, T, c.idim)
        iq = rb(rms(iq, c.eps) * (1.0 + W[a_ + "q_layernorm.weight"]))
        iq = rb(rope(iq, cos[:, None, :], sin[:, None, :]))
        G = -(-T // c.ratio)
        if G * c.ratio > T:
            kr = mx.concatenate([kr, mx.zeros((B, G * c.ratio - T, c.idim), mx.float32)], axis=1)
        km = rb(mx.mean(kr.reshape(B, G, c.ratio, c.idim), axis=2))  # fp32 mean of the 4 raw keys
        K = rb(rms(km, c.eps) * (1.0 + W[a_ + "k_layernorm.weight"]))
        K = rb(rope(K, cos[0::c.ratio][:G], sin[0::c.ratio][:G]))  # at the block's first token
        mx.eval(iq, K)
        sel = []
        for b in range(B):
            sb = {}
            for r0 in range(c.t_sparse, T, 512):
                r1 = min(T, r0 + 512)
                s = mx.maximum(iq[b, r0:r1].reshape(-1, c.idim) @ K[b].T, 0.0).reshape(r1 - r0, c.ih, G)
                s = mx.sum(s, axis=1) / math.sqrt(c.idim)
                sn = np.array(s)
                for t in range(r0, r1):
                    nb = (t + 1) // c.ratio
                    row = sn[t - r0, :nb]
                    # ties to the lowest block: a stable sort of the negated scores (transformers'
                    # select_topk_indices(deterministic=True); Espetero's qsa_select)
                    order = np.argsort(-row, kind="stable")
                    sb[t] = np.sort(order[:c.topb])
                    if row[order[c.topb - 1]] == row[order[c.topb]]:
                        self.last_ties[b].append(t)
            sel.append(sb)
        return sel

    def attn_mask(self, r0, r1, selb):
        c = self.c
        allowed = np.arange(r1)[None, :] <= np.arange(r0, r1)[:, None]
        if selb is not None:
            for t in range(max(r0, c.t_sparse), r1):
                nb = (t + 1) // c.ratio
                bm = np.zeros(nb, bool)
                bm[selb[t]] = True
                allowed[t - r0, :nb * c.ratio] = np.repeat(bm, c.ratio)
        return mx.array(np.where(allowed, np.float32(0), np.float32(-np.inf)))

    def qsa(self, x, W, cs):
        c = self.c
        B, T, D = x.shape
        H, KVH, hd = c.H, c.KVH, c.hd
        x2 = x.reshape(B * T, D)
        cos, sin = cs
        c3, s3 = cos[:, None, :], sin[:, None, :]
        a_ = "self_attn."
        qg = (x2 @ W[a_ + "q_proj.weight"].T).reshape(B, T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(B, T, H * hd)
        q = rope(rms(q, c.eps) * (1.0 + W[a_ + "q_norm.weight"]), c3, s3)
        k = rope(rms((x2 @ W[a_ + "k_proj.weight"].T).reshape(B, T, KVH, hd), c.eps) * (1.0 + W[a_ + "k_norm.weight"]), c3, s3)
        v = (x2 @ W[a_ + "v_proj.weight"].T).reshape(B, T, KVH, hd)
        mx.eval(q, k, v, gate)
        sel = self.indexer(x2, W, cs, B, T)
        scale = hd ** -0.5
        rep = H // KVH
        outs = []
        for b in range(B):
            ob = []
            for r0 in range(0, T, ATTN_CHUNK):
                r1 = min(T, r0 + ATTN_CHUNK)
                mask = self.attn_mask(r0, r1, sel[b])
                qh = mx.transpose(q[b, r0:r1], (1, 0, 2)).reshape(KVH, rep, r1 - r0, hd)
                kh = mx.transpose(k[b, :r1], (1, 2, 0))[:, None]
                vh = mx.transpose(v[b, :r1], (1, 0, 2))[:, None]
                p = softmax((qh @ kh) * scale + mask)
                o = (p @ vh).reshape(H, r1 - r0, hd)
                ob.append(mx.transpose(o, (1, 0, 2)))
                mx.eval(ob[-1])
            outs.append(mx.concatenate(ob, axis=0))
        o = mx.stack(outs).reshape(B, T, H * hd) * mx.sigmoid(gate)
        y = (o.reshape(B * T, H * hd) @ W[a_ + "o_proj.weight"].T).reshape(B, T, D)
        return y, sel

    # ---- MoE (Qwen4ExpTextSparseMoeBlock)
    def moe(self, x2, W):
        c = self.c
        n = x2.shape[0]
        p = softmax(x2 @ W["mlp.gate.weight"].T)  # fp32 softmax of the router logits
        mx.eval(p)
        pn = np.array(p)
        r = np.argsort(-pn, axis=-1, kind="stable")[:, :c.K].astype(np.int32)  # top-k, ties to the lower id
        w = np.take_along_axis(pn, r, axis=-1)
        if c.norm_topk:
            w = w / w.sum(-1, keepdims=True)
        flat = r.reshape(-1)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=c.E)
        rows_all = mx.array((order // c.K).astype(np.int32))
        w_all = mx.array(w.reshape(-1)[order].astype(np.float32))
        Wgu, Wdn = W["mlp.experts.gate_up_proj"], W["mlp.experts.down_proj"]
        Y = mx.zeros((n, c.D), mx.float32)
        off = done = 0
        for e in range(c.E):  # increasing expert id, as transformers' index_add_ loop
            cnt = int(counts[e])
            if not cnt:
                continue
            rows, we = rows_all[off:off + cnt], w_all[off:off + cnt]
            off += cnt
            gu = x2[rows] @ self.wx(Wgu[e]).T
            hmid = silu(gu[:, :c.I]) * gu[:, c.I:]
            Y = Y.at[rows].add((hmid @ self.wx(Wdn[e]).T) * we[:, None])
            done += 1
            if done % 32 == 0:
                mx.eval(Y)
        sp = "mlp.shared_expert."
        ysh = (silu(x2 @ W[sp + "gate_proj.weight"].T) * (x2 @ W[sp + "up_proj.weight"].T)) @ W[sp + "down_proj.weight"].T
        Y = Y + mx.sigmoid(x2 @ W["mlp.shared_expert_gate.weight"].T) * ysh
        return Y, r

    # ---- one decoder layer (Qwen4ExpTextDecoderLayer)
    def layer(self, h, W, qsa, cs, e=None):
        """h [B, T, 4 D] -> (h', a, f, routes [B T, K], sel)."""
        B, T, _ = h.shape
        if e is not None:
            h = h + self.ple_block(h, W, e)
        x, inj = self.hc(h, W, "attn_hyper_connection.")
        sel = None
        if qsa:
            a, sel = self.qsa(x, W, cs)
        else:
            a = self.gdn(x, W)
        mx.eval(a)
        h = self.inject(h, inj, a)
        mx.eval(h)
        x, inj = self.hc(h, W, "mlp_hyper_connection.")
        f, r = self.moe(x.reshape(B * T, self.c.D), W)
        f = f.reshape(B, T, self.c.D)
        mx.eval(f)
        h = self.inject(h, inj, f)
        mx.eval(h)
        return h, a, f, r, sel

    def sel_array(self, selb, T):
        c = self.c
        out = np.full((T, c.topb), -1, np.int32)
        for t in range(T):
            nb = (t + 1) // c.ratio
            blocks = selb[t] if (selb is not None and t in selb) else np.arange(min(nb, c.topb))
            out[t, :len(blocks)] = blocks
        return out

    # ---- the layer-major forward
    def embed_rows(self, ids, emb):
        if self.fq:
            return np.array(fake_quant(mx.array(emb[np.asarray(ids)]), 64))
        return bf16_to_f32_np(emb[np.asarray(ids)])

    def run(self, ids, cs, nl, batch, dump=None):
        """ids int [n, T]; cs the RoPE tables; dump: a Dump for window 0. Returns the residual streams after nl
        layers, [b, T, 4 D] per group of <= batch windows."""
        c = self.c
        n, T = ids.shape
        t0 = time.time()
        self.prepare_ngram(ids)
        emb = self.sh.u16(self.pre + "embed_tokens.weight")
        H = []
        for b0 in range(0, n, batch):
            e = self.embed_rows(ids[b0:b0 + batch], emb)
            H.append(mx.array(np.tile(e, (1, 1, c.S))))  # hidden_states.repeat(1, 1, hc_count)
            mx.eval(H[-1])
            del e
        del emb
        log(f"[qwen4ref] {n} windows x {T} tokens in {len(H)} groups of <= {batch}; embeddings {time.time() - t0:.1f} s, "
            f"residual {gb(n * T * c.W * 4):.2f} GB")
        sfx = {l: ("" if len(self.ple) == 1 else str(l)) for l in self.ple}  # ngram_rows<l> with several PLE layers
        if dump is not None:
            for l, (r, _, _) in self.need_rows.items():
                dump.ngram_rows(sfx[l], r[0])
        pool = ThreadPoolExecutor(1) if self.prefetch else None
        fut = pool.submit(self.fetch_layer, 0) if pool else None
        t_start = time.time()
        for l in range(nl):
            tl = time.time()
            got = fut.result() if pool else self.fetch_layer(l)
            t_wait = time.time() - tl
            if pool and l + 1 < nl:
                fut = pool.submit(self.fetch_layer, l + 1)
            small, big, t_read, nbytes = got
            del got
            t1 = time.time()
            W = self.upload(small, big)
            t_up = time.time() - t1
            self.t = {}
            for bi in range(len(H)):
                e = None
                if l in self.need_rows:
                    inv = self.need_rows[l][2][bi * batch:bi * batch + H[bi].shape[0]]
                    e = W["ngram_rows"][mx.array(inv.astype(np.int32))].reshape(inv.shape[0], T, -1)
                    if dump is not None and bi == 0:
                        dump.ngram_e(sfx[l], np.array(e[0]))
                h, a, f, r, sel = self.layer(H[bi], W, c.qsa[l], cs, e)
                H[bi] = h
                if dump is not None and bi == 0:
                    dump.layer(l, np.array(h[0]), np.array(a[0]), np.array(f[0]), r.reshape(-1, T, c.K)[0],
                               self.sel_array(sel[0], T) if (sel is not None and sel[0] is not None) else None)
                    if sel is not None and sel[0] is not None:
                        dump.ties[l] = [int(t) for t in self.last_ties[0]]
                del h, a, f, e
            del W
            mx.clear_cache()
            done = time.time() - t_start
            rms_ = math.sqrt(sum(float(mx.sum(h_ * h_)) for h_ in H) / (n * T * c.W))
            extra = f", scan {self.t['scan']:.1f} s" if "scan" in self.t else ""
            log(f"[qwen4ref] layer {l + 1}/{nl} ({self.kind(l)}): {time.time() - tl:.1f} s = read {t_read:.1f} s "
                f"({gb(nbytes):.2f} GB, waited {t_wait:.1f} s), upload {t_up:.1f} s{extra}; |H| rms {rms_:.4g}; "
                f"mlx active {gb(mx.get_active_memory()):.1f} GB, peak {gb(mx.get_peak_memory()):.1f} GB, "
                f"rss peak {gb(rss_peak()):.1f} GB; elapsed {done:.0f} s, eta {done / (l + 1) * (nl - l - 1):.0f} s")
        if pool:
            pool.shutdown()
        return H

    def mixer_weights(self, prefix):
        names = [k for k in self.sh.loc if k.startswith(prefix + "hyper_connection_mixer.")]
        return {k[len(prefix):]: self.wq(mx.array(self.sh.f32(k))) for k in names}

    def final(self, h, Wm=None):
        """The mixer (use_combine=False): [.., 4 D] -> [.., D], the LM head's input."""
        Wm = Wm or self.mixer_weights(self.pre)
        return self.hc(h, Wm, "hyper_connection_mixer.", combine=False)

    def head(self):
        return self.wq(bf16_to_f32_mx(mx.array(self.sh.u16(self.head_name))))

    # ---- MTP head (transformers 5.26 MtpLayerHC; mlx-vlm's Qwen4ExpMTPDraftModel with --mtp-norm global)
    def mtp(self, Hlast, ids_next, cs, head):
        """Hlast [1, T, 4 D] the trunk's pre-mixer residual; ids_next [T] the tokens i + 1. Returns the MTP's
        logits [T, V] and its pre-mixer residual [T, 4 D]."""
        c = self.c
        if self.mtp_pre is None:
            raise SystemExit("--mtp: no mtp.* tensors in this checkpoint")
        p = self.mtp_pre
        names = [k for k in self.sh.loc if k.startswith(p + "layers.0.")]
        small, big, _, _ = self.fetch(p + "layers.0.", names)
        W = self.upload(small, big)
        Wm = self.mixer_weights(p)
        T = Hlast.shape[1]
        e = mx.array(self.embed_rows(ids_next, self.sh.u16(self.pre + "embed_tokens.weight")))
        E = (rms(e, c.eps) * (1.0 + mx.array(self.sh.f32(p + "pre_fc_norm_embedding.weight")))) @ self.wq(mx.array(self.sh.f32(p + "fc_embedding.weight"))).T
        w1 = 1.0 + mx.array(self.sh.f32(p + "pre_fc_norm_hidden.weight"))
        h2 = Hlast.reshape(T, c.W)
        if self.mtp_norm == "grouped":  # transformers MtpLayerHC.hnorm: group_size = hidden_size
            Hn = rms_grouped(h2, w1, c.S, c.D, c.eps)
        else:  # mlx-vlm: one RMS over all streams
            Hn = rms(h2, c.eps) * w1
        U = Hn.reshape(T, c.S, c.D) @ self.wq(mx.array(self.sh.f32(p + "fc_hidden.weight"))).T + E[:, None, :]
        hm, _, _, _, _ = self.layer(U.reshape(1, T, c.W), W, True, cs)
        x = self.final(hm, Wm)[0]
        logits = x @ head.T
        mx.eval(logits, hm)
        return logits, hm[0]


# ---------------------------------------------------------------- dumps

class NpzWriter:
    """An .npz written entry by entry (np.load reads it), so the per-layer arrays never sit in memory at once."""

    def __init__(self, path):
        vault_guard(path)
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.zf = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True)

    def add(self, name, arr):
        with self.zf.open(name + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asarray(arr), allow_pickle=False)

    def close(self):
        self.zf.close()


class Dump:
    def __init__(self, out, npz=None):
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.npz = NpzWriter(npz) if npz else None
        self.sel_layers = []
        self.ties = {}

    def f(self, name):
        return os.path.join(self.out, name)

    def ngram_rows(self, sfx, r):
        r.astype(np.int32).tofile(self.f(f"ngram_rows{sfx}.i32"))

    def ngram_e(self, sfx, e):
        e.astype(np.float32).tofile(self.f(f"ngram_e{sfx}.f32"))

    def layer(self, l, h, a, f, r, sel):
        h.astype(np.float32).tofile(self.f(f"h{l}.f32"))
        a.astype(np.float32).tofile(self.f(f"a{l}.f32"))
        f.astype(np.float32).tofile(self.f(f"f{l}.f32"))
        r.astype(np.int32).tofile(self.f(f"route{l}.i32"))
        if sel is not None:
            sel.astype(np.int32).tofile(self.f(f"sel{l}.i32"))
            self.sel_layers.append(l)
        if self.npz:
            self.npz.add(f"H{l:02d}", h.astype(np.float32))


# ---------------------------------------------------------------- modes

def tokenizer_path(model, given):
    for p in ([given] if given else []) + [os.path.join(model, "tokenizer.json"),
                                            os.path.join(model, "tokenizer-compat", "tokenizer.json")]:
        if p and os.path.exists(p):
            return p
    raise SystemExit(f"{model}: no tokenizer.json (nor tokenizer-compat/tokenizer.json); pass --tokenizer")


def write_ref_json(path, model, label, ids, last):
    vault_guard(path)
    ref = {"model": os.path.abspath(model), "backend": "qwen4_mlx_ref (MLX fp32 activations, BF16 weights)", "cases": []}
    if os.path.exists(path):
        old = json.load(open(path))
        ref["cases"] = [cs for cs in old.get("cases", []) if cs.get("ids") != ids]
    ref["cases"].append({"text": label, "ids": ids, "last_logits": [float(x) for x in np.asarray(last, np.float32)]})
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ref, f)
    os.replace(tmp, path)


def validate(a):
    m = Model(a.model, gdn_every=a.gdn_every, prefetch=not a.no_prefetch, qsa_bf16=a.qsa_bf16, mtp_norm=a.mtp_norm,
              fake_q8=a.fake_q8)
    c = m.c
    os.makedirs(a.out, exist_ok=True)
    if a.text is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer_path(a.model, a.tokenizer))
        ids = np.asarray(tok.encode(a.text, add_special_tokens=False).ids, np.int64)
    else:
        ids = np.asarray([int(t) for t in a.tokens.split(",")], np.int64)
    T = len(ids)
    if a.pos3:
        pos3 = np.fromfile(a.pos3, np.int32)
        if pos3.size != 3 * T:
            raise SystemExit(f"{a.pos3}: {pos3.size} values for 3 x {T} positions")
        pos3 = pos3.reshape(3, T).astype(np.int64)
    else:
        pos3 = np.repeat(np.arange(T, dtype=np.int64)[None], 3, 0)
    nl = a.layers or c.L
    t0 = time.time()
    sparse_rows = max(0, T - c.t_sparse)
    log(f"[qwen4ref] validation: {T} tokens, {nl} layers, QSA layers {[i for i, x in enumerate(c.qsa) if x]}, "
        f"PLE layers {sorted(c.ple_layers)}, {sparse_rows} sparse QSA rows, device {mx.default_device()}")
    dump = Dump(a.out, a.npz)
    cs = m.rope_tables(pos3)
    H = m.run(ids[None], cs, nl, 1, dump=dump)
    info = {}
    if nl == c.L:
        x = m.final(H[0])[0]  # [T, D]
        head = m.head()
        mx.eval(x, head)
        rows = range(0, T, 1024) if a.logits == "all" else [T - 1]
        with open(os.path.join(a.out, "logits.f32"), "wb") as f:
            for r0 in rows:
                r1 = min(T, r0 + 1024)
                lg = x[r0:r1] @ head.T
                mx.eval(lg)
                lg = np.array(lg).astype(np.float32)
                lg.tofile(f)
        last = lg[-1]
        info["argmax_last"] = int(np.argmax(last))
        if a.npz:
            dump.npz.add("ids", ids.astype(np.int32))
            dump.npz.add("prompt_len", np.asarray(T))
            dump.npz.add("last_logits", last)
        if a.ref_json:
            write_ref_json(a.ref_json, a.model, a.label or (a.text[:40] if a.text else f"{T} tokens"),
                           [int(t) for t in ids], last)
        if a.mtp:
            nxt = np.concatenate([ids[1:], [int(np.argmax(last))]])
            lg, hm = m.mtp(H[0], nxt, cs, head)
            np.array(lg).astype(np.float32).tofile(os.path.join(a.out, "mtp_logits.f32"))
            np.array(hm).astype(np.float32).tofile(os.path.join(a.out, "mtp_h.f32"))
            info["mtp"] = {"norm": a.mtp_norm, "next_ids": [int(t) for t in nxt[-4:]], "positions": "0..T-1 (row i at i)"}
    if dump.npz:
        dump.npz.close()
    json.dump({"ids": [int(t) for t in ids], "tokens": T, "layers": nl, "layers_total": c.L,
               "qsa_layers": [i for i, x in enumerate(c.qsa) if x], "ple_layers": sorted(c.ple_layers),
               "hidden": c.D, "streams": c.S, "width": c.W, "vocab": c.V, "experts_per_token": c.K,
               "qsa": {"budget": c.budget, "ratio": c.ratio, "blocks": c.topb, "first_sparse_row": c.t_sparse,
                       "sparse_rows": sparse_rows, "sel_layers": dump.sel_layers, "ties": "lowest block index",
                       "threshold_tie_rows": {str(l): v for l, v in dump.ties.items()},
                       "indexer_bf16_rounding": a.qsa_bf16, "fake_q8": a.fake_q8},
               "ngram": {str(l): {"rows": pl["rows"], "width": pl["width"], "multipliers": pl["mult"],
                                  "buffers_match": pl["buffers_checked"]} for l, pl in m.ple.items()},
               "logits": a.logits if nl == c.L else None, "pos3": a.pos3, "text": a.text,
               "engine": "qwen4_mlx_ref (MLX fp32 activations, " + ("q8 weights: --fake-q8)" if a.fake_q8 else
                                                                     "BF16 weights widened exactly)"),
               "device": str(mx.default_device()), "seconds": round(time.time() - t0, 1), **info, **tool_info()},
              open(os.path.join(a.out, "case.json"), "w"), indent=1)
    log(f"[qwen4ref] done in {time.time() - t0:.0f} s: {a.out}")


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


def storage(m):
    """(text bits, text params, vision + mtp params, n-gram table bits), from the headers."""
    bits = numel = vis = ple = 0
    for k, (_, _, nb, dt, shape) in m.sh.loc.items():
        n = int(np.prod(shape)) if shape else 1
        if "ngram_embedding." in k:
            ple += 8 * nb
            continue
        if "visual" in k or k.startswith(("mtp.", "model.mtp.", "language_model.mtp.")):
            vis += n
            continue
        bits += 8 * nb
        numel += n
    return bits, numel, vis, ple


def kld_ref(a):
    from tokenizers import Tokenizer
    from numpy.lib.format import open_memmap
    vault_guard(a.save_ref)
    t0 = time.time()
    m = Model(a.model, gdn_every=a.gdn_every, prefetch=not a.no_prefetch, qsa_bf16=a.qsa_bf16, fake_q8=a.fake_q8)
    c = m.c
    tok = Tokenizer.from_file(tokenizer_path(a.model, a.tokenizer))
    ev, info = windows_from(tok, a.data, a.ctx, a.windows)
    win = np.array([w for _, w in ev], np.int32)
    tags = [t for t, _ in ev]
    n, ctx, skip, D = len(ev), a.ctx, a.skip, c.D
    T = ctx - skip
    top = min(a.top, c.V)
    nl = a.layers or c.L
    picks = ", ".join("%s %s" % (t, v["picks"]) for t, v in info.items())
    log(f"[qwen4ref] KLD reference: {n} windows ({picks}), ctx {ctx}, skip {skip}, top {top}, {nl} layers, "
        f"batch {a.batch}, device {mx.default_device()}")
    cs = m.rope_tables(np.repeat(np.arange(ctx, dtype=np.int64)[None], 3, 0))
    H = m.run(win[:, :ctx].astype(np.int64), cs, nl, a.batch)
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
    hw = mx.array(m.sh.u16(m.head_name))
    mx.save_safetensors(os.path.join(d, "lm_head.safetensors"), {"weight": hw.view(mx.bfloat16)})
    head = m.wq(bf16_to_f32_mx(hw))
    Wm = m.mixer_weights(m.pre)
    mx.eval(head)
    del hw
    nll_sum = {t: 0.0 for t in tags}
    ntok = {t: 0 for t in tags}
    wi = 0
    for bi in range(len(H)):
        for j in range(H[bi].shape[0]):
            x = m.final(H[bi][j], Wm)[skip:]  # the LM head's input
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
    bits, numel, vis, ple = storage(m)
    ppl = {t: float(np.exp(nll_sum[t] / ntok[t])) for t in sorted(set(tags))}
    meta = {"model": os.path.abspath(a.model), "data": a.data, "ctx": ctx, "skip": skip, "windows": a.windows,
            "calib_windows": 0, "layers": nl, "ref_ppl": ppl, "tags": tags, "calib_tags": [], "top": top,
            "hidden": D, "ref_text_params": numel, "ref_text_bits": bits, "ple_table_bits": ple,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0),
            "engine": "qwen4_mlx_ref: MLX fp32 activations, BF16 weights widened to fp32, layer-streamed",
            "device": str(mx.default_device()), "batch": a.batch, "head_seconds": round(t_head),
            "ref_text_params_excludes": "model.visual.* (vision tower), mtp.* and the n-gram table (ple_table_bits)",
            "ref_vision_params": vis, "sources": info, "hidden_is": "hyper_connection_mixer output (lm_head input)",
            "ref_ppl_all": float(np.exp(sum(nll_sum.values()) / sum(ntok.values()))), **tool_info()}
    with open(os.path.join(d, "meta.json"), "w") as f:
        f.write(json.dumps(meta, indent=1))
    log(f"[qwen4ref] reference stored in {d}: ppl {ppl}; head {t_head:.0f} s, total {time.time() - t0:.0f} s; "
        f"mlx peak {gb(mx.get_peak_memory()):.1f} GB, rss peak {gb(rss_peak()):.1f} GB")


# ---------------------------------------------------------------- selftest (CPU, tiny random checkpoint)

# Qwen4-35B-A3B's n-gram constants (REFERENCE-DIFF.md 2.2, checked there against the file's I64 buffers).
REAL_NGRAM = {
    "mult": [23703573157769, 20109073645365, 8052911324071],
    "sizes": [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
              10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
    "offs": [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
             80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747],
    "padded": 160003584,
}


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
    h = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


TINY_TC = {
    "vocab_size": 512, "hidden_size": 64, "num_hidden_layers": 4, "full_attention_interval": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "attention_bias": False,
    "attention_dropout": 0.0, "hidden_act": "silu", "rms_norm_eps": 1e-6, "initializer_range": 0.02,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "partial_rotary_factor": 0.25, "max_position_embeddings": 32768,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "output_gate_type": "sigmoid",
    "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 24, "shared_expert_intermediate_size": 24,
    "hc_count": 4, "hc_lowrank": 64,
    "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
    "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 96, "split_ngram_parts": 12,
    "eos_token_id": 500, "bos_token_id": 500, "pad_token_id": None, "tie_word_embeddings": False, "use_cache": True,
    "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1, "rope_theta": 10000000},
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
    "model_type": "qwen4_moe_text", "dtype": "bfloat16",
}


def make_tiny(d, seed=0):
    """A tiny qwen4_moe checkpoint in the official HF layout: 4 layers (GDN, GDN + PLE, GDN, QSA), D 64, 4 streams,
    hc_lowrank 64, 8 experts top-2, a 12-shard n-gram table (16 heads x 4, primes > 999), the 31-tensor mtp.*
    head, one vision tensor; the I64 buffers from transformers' own Qwen4MoeTextNGramEmbedding. Three shards."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as MM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    rng = np.random.default_rng(seed)
    tc = dict(TINY_TC)
    root = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": tc,
            "vision_config": {"model_type": "qwen4_moe_vision", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
                              "num_heads": 2, "out_hidden_size": 64, "patch_size": 4, "spatial_merge_size": 2,
                              "temporal_patch_size": 2, "num_position_embeddings": 16},
            "image_token_id": 510, "video_token_id": 511, "vision_start_token_id": 508, "vision_end_token_id": 509,
            "tie_word_embeddings": False, "transformers_version": "5.26.0"}
    D, V, S, R = tc["hidden_size"], tc["vocab_size"], tc["hc_count"], tc["hc_lowrank"]
    W = S * D
    H, KVH, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    nk, nv, dk, dv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    E, I, Ish = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    ih, idim = tc["indexer_n_heads"], tc["indexer_head_dim"]
    Tn = {}
    pre = "model.language_model."

    def bf(name, shape, scale, offset=0.0):
        Tn[name] = ("BF16", _bf16_bits(rng.standard_normal(shape) * scale + offset))

    def hc(p):
        bf(p + "hc_norm.weight", (W,), 0.1)
        bf(p + "input_mix_weight_down.weight", (R, W), W ** -0.5)
        bf(p + "input_mix_weight_up.weight", (W, R), R ** -0.5)
        if not p.endswith("hyper_connection_mixer."):
            bf(p + "block_inject_weight.weight", (S, W), W ** -0.5)

    def qsa(p):
        bf(p + "self_attn.q_proj.weight", (H * hd * 2, D), D ** -0.5)
        bf(p + "self_attn.k_proj.weight", (KVH * hd, D), D ** -0.5)
        bf(p + "self_attn.v_proj.weight", (KVH * hd, D), D ** -0.5)
        bf(p + "self_attn.o_proj.weight", (D, H * hd), (H * hd) ** -0.5)
        bf(p + "self_attn.q_norm.weight", (hd,), 0.1)
        bf(p + "self_attn.k_norm.weight", (hd,), 0.1)
        bf(p + "self_attn.indexer.index_qk_proj.weight", ((ih + 1) * idim, D), D ** -0.5)
        bf(p + "self_attn.indexer.q_layernorm.weight", (idim,), 0.1)
        bf(p + "self_attn.indexer.k_layernorm.weight", (idim,), 0.1)

    def moe(p):
        bf(p + "mlp.gate.weight", (E, D), 3 * D ** -0.5)
        bf(p + "mlp.experts.gate_up_proj", (E, 2 * I, D), D ** -0.5)
        bf(p + "mlp.experts.down_proj", (E, D, I), I ** -0.5)
        bf(p + "mlp.shared_expert.gate_proj.weight", (Ish, D), D ** -0.5)
        bf(p + "mlp.shared_expert.up_proj.weight", (Ish, D), D ** -0.5)
        bf(p + "mlp.shared_expert.down_proj.weight", (D, Ish), Ish ** -0.5)
        bf(p + "mlp.shared_expert_gate.weight", (1, D), D ** -0.5)

    bf(pre + "embed_tokens.weight", (V, D), 1.0)
    for l in range(tc["num_hidden_layers"]):
        p = f"{pre}layers.{l}."
        hc(p + "attn_hyper_connection.")
        hc(p + "mlp_hyper_connection.")
        if tc["layer_types"][l] == "linear_attention":
            a = p + "linear_attn."
            bf(a + "in_proj_qkv.weight", (2 * nk * dk + nv * dv, D), D ** -0.5)
            bf(a + "in_proj_z.weight", (nv * dv, D), D ** -0.5)
            bf(a + "in_proj_a.weight", (nv, D), D ** -0.5)
            bf(a + "in_proj_b.weight", (nv, D), D ** -0.5)
            bf(a + "conv1d.weight", (2 * nk * dk + nv * dv, 1, 4), 0.5)
            Tn[a + "A_log"] = ("BF16", _bf16_bits(np.log(rng.uniform(0.5, 4.0, nv))))
            bf(a + "dt_bias", (nv,), 0.5, 1.0)
            bf(a + "norm.weight", (dv,), 0.1, 1.0)
            bf(a + "out_proj.weight", (D, nv * dv), (nv * dv) ** -0.5)
        else:
            qsa(p)
        moe(p)
    # PLE at layer index 1 (ple_layer_ids [2])
    cfg = Qwen4MoeTextConfig(**{k: v for k, v in tc.items() if k not in ("model_type", "dtype")})
    ng = MM.Qwen4MoeTextNGramEmbedding(cfg, tc["ple_embed_dim"], 1, 0)
    p = f"{pre}layers.1.ple."
    rows_total, width = ng.ngram_embedding.weight.shape
    parts = tc["split_ngram_parts"]
    for k in range(parts):
        bf(p + f"ple_embedding.ngram_embedding.shard_{k}.weight", (rows_total // parts, width), 1.0)
    for nm in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        Tn[p + "ple_embedding." + nm] = ("I64", getattr(ng, nm).numpy().astype("<i8"))
    bf(p + "key_proj.weight", (W, tc["ple_embed_dim"]), tc["ple_embed_dim"] ** -0.5)
    bf(p + "value_proj.weight", (D, tc["ple_embed_dim"]), tc["ple_embed_dim"] ** -0.5)
    for nm in ("norm_key", "norm_query", "norm_conv"):
        bf(p + nm + ".weight", (W,), 0.1)
    bf(p + "conv1d.weight", (W, 1, tc["ple_conv_kernel_size"]), 0.3)
    hc(pre + "hyper_connection_mixer.")
    bf("lm_head.weight", (V, D), D ** -0.5)
    # MTP head (31 tensors) and one vision tensor (both ignored by the trunk)
    bf("mtp.pre_fc_norm_embedding.weight", (D,), 0.1)
    bf("mtp.pre_fc_norm_hidden.weight", (W,), 0.1)
    bf("mtp.fc_embedding.weight", (D, D), D ** -0.5)
    bf("mtp.fc_hidden.weight", (D, D), D ** -0.5)
    hc("mtp.hyper_connection_mixer.")
    hc("mtp.layers.0.attn_hyper_connection.")
    hc("mtp.layers.0.mlp_hyper_connection.")
    qsa("mtp.layers.0.")
    moe("mtp.layers.0.")
    bf("model.visual.pos_embed.weight", (16, 16), 0.1)
    os.makedirs(d, exist_ok=True)
    names = list(Tn)
    k3 = len(names) // 3
    groups = [names[:k3], names[k3:2 * k3], names[2 * k3:]]
    wm = {}
    for i, ks in enumerate(groups):
        f = f"model-{i + 1:05d}-of-00003.safetensors"
        _write_st(os.path.join(d, f), {k: Tn[k] for k in ks})
        wm.update({k: f for k in ks})
    total = sum(np.asarray(Tn[k][1]).nbytes for k in names)
    json.dump({"metadata": {"total_size": total}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(root, open(os.path.join(d, "config.json"), "w"), indent=1)
    del torch
    return tc, root, Tn


def _rel(x, y):
    x, y = np.asarray(x, np.float64).reshape(-1), np.asarray(y, np.float64).reshape(-1)
    if x.size != y.size:
        raise ValueError(f"sizes {x.size} != {y.size}")
    return float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))


class TF:
    """transformers' Qwen4MoeForCausalLM on the tiny checkpoint, fp32, eager attention, with
    select_topk_indices(deterministic=True) (QSA ties to the lowest group); hooks collect per-layer outputs."""

    patched = False

    def __init__(self, ck):
        import torch
        from transformers.models.qwen4_moe import modeling_qwen4_moe as MM
        from transformers.models.qwen4_exp import modeling_qwen4_exp as ME
        self.torch, self.MM = torch, MM
        if not TF.patched:
            for mod in (MM, ME):
                orig = mod.select_topk_indices
                mod.select_topk_indices = (lambda o: lambda s, b, deterministic=False: o(s, b, deterministic=True))(orig)
            TF.patched = True
        self.model, self.info = MM.Qwen4MoeForCausalLM.from_pretrained(
            ck, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
        self.model.eval()

    def run(self, ids):
        torch = self.torch
        mdl = self.model.model
        rec, hooks = {}, []

        def hook(name, pick=lambda o: o):
            def f(mod, inp, out):
                rec[name] = pick(out).detach().float().numpy().copy()
            return f

        for l, layer in enumerate(mdl.layers):
            hooks.append(layer.register_forward_hook(hook(f"h{l}")))
            if layer.layer_type == "linear_attention":
                hooks.append(layer.linear_attn.register_forward_hook(hook(f"a{l}")))
            else:
                hooks.append(layer.self_attn.register_forward_hook(hook(f"a{l}", lambda o: o[0])))
                hooks.append(layer.self_attn.indexer.register_forward_hook(hook(f"sel{l}")))
            hooks.append(layer.mlp.register_forward_hook(hook(f"f{l}")))
            hooks.append(layer.mlp.gate.register_forward_hook(hook(f"route{l}", lambda o: o[2])))
            if layer.ple is not None:
                hooks.append(layer.ple.ple_embedding.register_forward_hook(hook("ngram_e")))
        hooks.append(mdl.hyper_connection_mixer.register_forward_hook(hook("final")))
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([list(ids)], dtype=torch.long), use_cache=False)
        for hk in hooks:
            hk.remove()
        rec["logits"] = out.logits[0].float().numpy()
        return rec

    def mtp(self, ids, next_ids, h_last):
        """transformers 5.26's MtpModel (MtpLayerHC) loaded from the checkpoint, one layer, at positions 0..T-1."""
        torch = self.torch
        from transformers.modeling_layers import MtpModel
        if not hasattr(self, "mtp_model"):
            self.mtp_model = MtpModel.from_pretrained(self.model)
            self.mtp_model.eval()
        mm = self.mtp_model
        T = len(ids)
        rec = {}
        hk = mm.layers[0].mtp_block.register_forward_hook(
            lambda mod, inp, out: rec.__setitem__("h", out.detach().float().numpy().copy()))
        pos = torch.arange(T)[None]
        with torch.no_grad():
            x = mm.forward_layer(0, torch.tensor(h_last)[None], pos[None].expand(4, 1, T), None,
                                 input_ids=torch.tensor([list(next_ids)], dtype=torch.long))
            logits = mm._project_to_logits(x)
        hk.remove()
        return logits[0].float().numpy(), rec["h"][0]


def selftest(base, parser):
    import tempfile
    init_mx(cpu=True)
    import torch
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    base = base or tempfile.mkdtemp(prefix="qwen4-mlxref-selftest-")
    os.makedirs(base, exist_ok=True)
    ck = os.path.join(base, "ckpt")
    tc, root, Tn = make_tiny(ck)
    L, D, V, K = tc["num_hidden_layers"], tc["hidden_size"], tc["vocab_size"], tc["num_experts_per_tok"]
    Wd = tc["hc_count"] * D
    eos = tc["eos_token_id"]
    rng = np.random.default_rng(1)
    worst, lines, fails = 0.0, [], []

    def check(tag, val, lim=1e-4):
        nonlocal worst
        worst = max(worst, val)
        if not val <= lim:
            fails.append(f"{tag} {val:.3g}")

    # 0. integer constants of the real checkpoint (REFERENCE-DIFF 2.2) and bf16 widening
    mult, sizes, offs, padded = ngram_consts(248320, 3, 16, 10_000_000, 512, 1234, 0)
    ok = (mult == REAL_NGRAM["mult"] and list(sizes) == REAL_NGRAM["sizes"] and offs == REAL_NGRAM["offs"]
          and padded == REAL_NGRAM["padded"])
    lines.append(f"  Qwen4-35B-A3B n-gram constants (3 multipliers, 16 primes, 16 offsets, {padded} rows) as "
                 f"REFERENCE-DIFF 2.2: {ok}")
    if not ok:
        fails.append("real n-gram constants")
    u = rng.integers(0, 2 ** 16, 4096, dtype=np.uint16)
    u = u[(u & 0x7F80) != 0x7F80]
    same = np.array_equal(bf16_to_f32_np(u).view(np.uint32), np.array(bf16_to_f32_mx(mx.array(u))).view(np.uint32))
    lines.append(f"  bf16 -> fp32 widening, numpy vs MLX bit-exact: {same}")
    if not same:
        fails.append("bf16 widening")

    # 1. transformers loads the official layout: no missing keys, tensors equal to the file's
    tf = TF(ck)
    miss, unexp = tf.info["missing_keys"], tf.info["unexpected_keys"]
    sd = tf.model.state_dict()
    pre = "model.language_model."
    cmp_ok = True
    for k, (dt, arr) in Tn.items():
        if dt != "BF16" or not k.startswith(pre) or "ngram_embedding.shard_" in k:
            continue
        tk = "model." + k[len(pre):]
        if tk not in sd or not np.array_equal(sd[tk].numpy(), bf16_to_f32_np(arr)):
            cmp_ok = False
            fails.append(f"tf tensor {tk}")
    shards = [k for k in Tn if "ngram_embedding.shard_" in k]
    shards.sort(key=lambda k: int(re.search(r"shard_(\d+)", k).group(1)))
    cat = np.concatenate([bf16_to_f32_np(Tn[k][1]) for k in shards])
    ng_ok = np.array_equal(sd["model.layers.1.ple.ple_embedding.ngram_embedding.weight"].numpy(), cat)
    lines.append(f"  transformers {__import__('transformers').__version__} Qwen4MoeForCausalLM.from_pretrained: missing "
                 f"{len(miss)}, unexpected {sorted(set(re.sub(r'[.][0-9]+[.]', '.N.', x).split('.')[0] for x in unexp))}; "
                 f"tensors = file: {cmp_ok}; n-gram table = shards 0..{len(shards) - 1} in numeric order: {ng_ok}")
    if miss:
        fails.append(f"missing keys {list(miss)[:3]}")
    if not ng_ok:
        fails.append("n-gram shard order")

    def run_case(case, ckd, ids, extra=(), mtp=False):
        d = os.path.join(base, case)
        ref = TF(ckd) if ckd != ck else tf
        r = ref.run(ids)
        out = os.path.join(d, "mlx")
        args = [ckd, "--tokens", ",".join(map(str, ids)), "--out", out, "--cpu", "--npz", os.path.join(d, "ref.layers.npz"),
                "--ref-json", os.path.join(d, "ref.json")] + list(extra)
        if mtp:
            args += ["--mtp"]
        validate(parser.parse_args(args))
        T = len(ids)
        cfg = json.load(open(os.path.join(ckd, "config.json")))["text_config"]
        ratio, topb = cfg["indexer_compress_ratio"], cfg["indexer_budget"] // cfg["indexer_compress_ratio"]
        lines.append(f"  {case}: {T} tokens, budget {cfg['indexer_budget']}; layer kind      rel a      rel f      rel h"
                     f"      routes differing  selection rows differing")
        for l in range(L):
            def ld(nm):
                return np.fromfile(os.path.join(out, f"{nm}{l}.f32"), np.float32)
            ra, rf, rh = _rel(ld("a"), r[f"a{l}"]), _rel(ld("f"), r[f"f{l}"]), _rel(ld("h"), r[f"h{l}"])
            for t_, v_ in (("a", ra), ("f", rf), ("h", rh)):
                check(f"{case} {t_}{l}", v_)
            rm = np.sort(np.fromfile(os.path.join(out, f"route{l}.i32"), np.int32).reshape(T, K), -1)
            rt = np.sort(r[f"route{l}"].reshape(T, K), -1)
            rd = int((rm != rt).any(-1).sum())
            if rd:
                fails.append(f"{case} route{l} {rd} rows differ")
            sd_ = "-"
            if f"sel{l}" in r:
                tsel = r[f"sel{l}"][0]
                sp = os.path.join(out, f"sel{l}.i32")
                msel = np.fromfile(sp, np.int32).reshape(T, topb) if os.path.exists(sp) else None
                bad = 0
                for t in range(T):
                    want = set(int(j) for j in tsel[t] if j >= 0)
                    nb = (t + 1) // ratio
                    if msel is None:
                        got = set(range(t + 1))
                    else:
                        got = set(int(b) * ratio + o for b in msel[t] if b >= 0 for o in range(ratio))
                        got |= set(range(nb * ratio, t + 1))
                    bad += got != want
                sd_ = f"{bad} of {T}" + ("" if msel is not None else " (all dense)")
                if bad:
                    fails.append(f"{case} sel{l} {bad} rows differ")
            kind = ("QSA" if cfg["layer_types"][l] != "linear_attention" else "GDN") + ("+PLE" if l + 1 in cfg["ple_layer_ids"] else "")
            lines.append(f"  {case}: {l:5d} {kind:8s}  {ra:.3e}  {rf:.3e}  {rh:.3e}  {rd:<17d} {sd_}")
        lg = np.fromfile(os.path.join(out, "logits.f32"), np.float32).reshape(T, V)
        rl = _rel(lg, r["logits"])
        re_ = _rel(np.fromfile(os.path.join(out, "ngram_e.f32"), np.float32), r["ngram_e"])
        check(f"{case} logits", rl)
        check(f"{case} ngram_e", re_)
        ties = json.load(open(os.path.join(out, "case.json")))["qsa"]["threshold_tie_rows"]
        lines.append(f"  {case}: n-gram rows rel {re_:.3e}; logits rel {rl:.3e}; argmax differing "
                     f"{int((lg.argmax(-1) != r['logits'].argmax(-1)).sum())} of {T}; sparse rows with a tie at the "
                     f"top-k threshold (decided by the lowest-index rule) {({k: len(v) for k, v in ties.items()})}")
        # the parity_test / q4_parity_layers outputs
        rj = json.load(open(os.path.join(d, "ref.json")))
        z = np.load(os.path.join(d, "ref.layers.npz"))
        fmt_ok = (rj["cases"][-1]["ids"] == list(map(int, ids))
                  and np.array_equal(np.asarray(rj["cases"][-1]["last_logits"], np.float32), lg[-1])
                  and all(np.array_equal(z[f"H{l:02d}"], np.fromfile(os.path.join(out, f"h{l}.f32"), np.float32).reshape(T, Wd))
                          for l in range(L))
                  and np.array_equal(z["last_logits"], lg[-1]) and list(z["ids"]) == list(ids) and int(z["prompt_len"]) == T)
        lines.append(f"  {case}: ref.json (parity_test --ref) and ref.layers.npz (q4_parity_layers --ref, H00..H{L - 1:02d} "
                     f"[{T}][{Wd}]) consistent with the dumps: {fmt_ok}")
        if not fmt_ok:
            fails.append(f"{case} ref.json / npz")
        if mtp:
            nxt = list(ids[1:]) + [int(np.argmax(r["logits"][-1]))]
            tl, th = ref.mtp(ids, nxt, r[f"h{L - 1}"][0])
            ml = np.fromfile(os.path.join(out, "mtp_logits.f32"), np.float32).reshape(T, V)
            mh = np.fromfile(os.path.join(out, "mtp_h.f32"), np.float32).reshape(T, Wd)
            r1, r2 = _rel(mh, th), _rel(ml, tl)
            check(f"{case} mtp h", r1)
            check(f"{case} mtp logits", r2)
            lines.append(f"  {case}: MTP (grouped hnorm) vs transformers MtpModel.forward_layer: rel h {r1:.3e}, "
                         f"logits {r2:.3e}")
            og = os.path.join(d, "mlx-mtp-global")
            validate(parser.parse_args(args[:4] + [og, "--cpu", "--mtp", "--mtp-norm", "global", "--logits", "last"]))
            gl = np.fromfile(os.path.join(og, "mtp_logits.f32"), np.float32).reshape(T, V)
            lines.append(f"  {case}: (info) --mtp-norm global (mlx-vlm's drafter) against transformers' grouped head: "
                         f"rel logits {_rel(gl, tl):.3e}, argmax differing {int((gl.argmax(-1) != tl.argmax(-1)).sum())} of {T}")
        return r

    # A: 48 tokens with EOS runs (n-gram segments), dense QSA, MTP head
    ids = rng.integers(0, eos, 48)
    ids[[0, 9, 20, 21, 33]] = eos
    run_case("A", ck, [int(t) for t in ids], mtp=True)

    # B: the same weights with indexer_budget 32 (8 blocks): 150 tokens, rows >= 35 sparse; MTP too
    ckb = os.path.join(base, "ckpt-budget32")
    os.makedirs(ckb, exist_ok=True)
    for f in os.listdir(ck):
        if f.endswith(".safetensors") or f.endswith(".index.json"):
            dst = os.path.join(ckb, f)
            if not os.path.exists(dst):
                os.symlink(os.path.join(ck, f), dst)
    rb_ = json.loads(json.dumps(root))
    rb_["text_config"]["indexer_budget"] = 32
    json.dump(rb_, open(os.path.join(ckb, "config.json"), "w"), indent=1)
    ids = rng.integers(0, eos, 150)
    ids[[40, 41, 100]] = eos
    rB = run_case("B", ckb, [int(t) for t in ids], mtp=True)
    ob = os.path.join(base, "B", "mlx-qsa-bf16")
    validate(parser.parse_args([ckb, "--tokens", ",".join(map(str, ids)), "--out", ob, "--cpu", "--qsa-bf16"]))
    sb = np.fromfile(os.path.join(ob, "sel3.i32"), np.int32).reshape(len(ids), 8)
    sf = np.fromfile(os.path.join(base, "B", "mlx", "sel3.i32"), np.int32).reshape(len(ids), 8)
    lines.append(f"  B: (info) --qsa-bf16 (indexer rounded to bf16 as Espetero's kernels): selection rows differing from "
                 f"fp32 {int((sb != sf).any(-1).sum())} of {len(ids)}; logits rel to transformers fp32 "
                 f"{_rel(np.fromfile(os.path.join(ob, 'logits.f32'), np.float32), rB['logits']):.3e}")

    # C: the real budget (2048 = 512 blocks) past the dense range: 2100 tokens, rows >= 2051 sparse
    ids = rng.integers(0, eos, 2100)
    ids[rng.integers(0, 2100, 20)] = eos
    run_case("C", ck, [int(t) for t in ids], extra=["--gdn-every", "128"])

    # D: KLD store, 2 sources x 2 windows of 33 tokens, groups of 3 windows
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {f"w{i}": i for i in range(V)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.save(os.path.join(ck, "tokenizer.json"))
    dD = os.path.join(base, "D")
    os.makedirs(dD, exist_ok=True)
    srcs = []
    for s_, nw in (("src1.txt", 200), ("src2.txt", 140)):
        pth = os.path.join(dD, s_)
        open(pth, "w").write(" ".join(f"w{i}" for i in rng.integers(0, V, nw)))
        srcs.append("file:" + pth)
    ctx, skip, top, N = 32, 8, 20, 2
    store = os.path.join(dD, "ref")
    kld_ref(parser.parse_args([ck, "--data", "+".join(srcs), "--windows", str(N), "--ctx", str(ctx), "--skip", str(skip),
                               "--top", str(top), "--batch", "3", "--save-ref", store, "--cpu"]))
    meta = json.load(open(os.path.join(store, "meta.json")))
    win = np.load(os.path.join(store, "windows.npy"))
    hid, tix = np.load(os.path.join(store, "hidden.npy")), np.load(os.path.join(store, "top_idx.npy"))
    tlp, nll = np.load(os.path.join(store, "top_lp.npy")), np.load(os.path.join(store, "nll.npy"))
    lines.append(f"  D: KLD store {win.shape} windows, text params {meta['ref_text_params']}, n-gram table bits "
                 f"{meta['ple_table_bits']}; window  rel hidden  rel logprob(top)  max|d nll|  top_idx differing")
    for wi in range(len(win)):
        r = tf.run([int(t) for t in win[wi, :ctx]])
        lg = r["logits"][skip:].astype(np.float64)
        lp = lg - (lg.max(-1, keepdims=True) + np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1, keepdims=True)))
        order = np.argsort(-lp, -1, kind="stable")[:, :top]
        nl_t = -lp[np.arange(ctx - skip), win[wi, skip + 1:ctx + 1]]
        rh = _rel(hid[wi], r["final"][0][skip:])
        rl = _rel(tlp[wi], np.take_along_axis(lp, tix[wi].astype(np.int64), -1))
        dnl = float(np.abs(nll[wi] - nl_t).max())
        ti = int((tix[wi] != order).sum())
        check(f"D hidden{wi}", rh)
        check(f"D lp{wi}", rl)
        check(f"D nll{wi}", dnl)
        if ti:
            fails.append(f"D top_idx{wi} {ti} differ")
        lines.append(f"  D: {wi:6d}  {rh:.3e}   {rl:.3e}        {dnl:.3e}   {ti}")

    # E: --text through tokenizer.json, --logits last
    words = [int(w) for w in rng.integers(0, V, 16)]
    oe = os.path.join(base, "E")
    validate(parser.parse_args([ck, "--text", " ".join(f"w{i}" for i in words), "--out", oe, "--cpu", "--logits", "last"]))
    le = np.fromfile(os.path.join(oe, "logits.f32"), np.float32)
    ce = json.load(open(os.path.join(oe, "case.json")))
    rl = _rel(le, tf.run(words)["logits"][-1])
    check("E last logits", rl)
    ok_e = ce["ids"] == words and le.size == V
    if not ok_e:
        fails.append("E --text ids / --logits last")
    lines.append(f"  E: --text (tokenizer.json) ids as written: {ce['ids'] == words}; --logits last [{le.size}] rel {rl:.3e}")

    print("\n".join(["selftest (CPU, fp32 vs transformers fp32; rel = max |mlx - tf| / max |tf|, pass <= 1e-4):"] + lines))
    print(f"selftest: worst {worst:.3e}; {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)} ({base})")
    return 0 if not fails else 1


# ---------------------------------------------------------------- main

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="the BF16 snapshot (config.json, model.safetensors.index.json, shards)")
    v = ap.add_argument_group("validation")
    v.add_argument("--tokens", help="comma-separated token ids (one sequence)")
    v.add_argument("--text", help="text, tokenized with tokenizer.json (add_special_tokens False)")
    v.add_argument("--tokenizer", help="tokenizer.json (default MODEL/tokenizer.json or MODEL/tokenizer-compat/)")
    v.add_argument("--pos3", metavar="FILE", help="int32 [3][T] M-RoPE positions (t, h, w); default (i, i, i)")
    v.add_argument("--out", metavar="DIR", help="dump directory")
    v.add_argument("--logits", choices=("all", "last"), default="all", help="logits.f32 rows (default all)")
    v.add_argument("--ref-json", metavar="FILE", help="add this case to a parity_test --ref file")
    v.add_argument("--label", help="the case's \"text\" in --ref-json (default: the text or the token count)")
    v.add_argument("--npz", metavar="FILE", help="q4_parity_layers.py reference: ids, prompt_len, last_logits, H<ll>")
    v.add_argument("--mtp", action="store_true", help="also run the mtp.* head over the prompt (mtp_logits/mtp_h)")
    v.add_argument("--mtp-norm", choices=("grouped", "global"), default="grouped",
                   help="pre_fc_norm_hidden per stream (transformers 5.26 MtpLayerHC, default) or over all streams "
                        "(mlx-vlm's drafter)")
    k = ap.add_argument_group("KLD reference")
    k.add_argument("--data", help="sources separated by +, each file:PATH")
    k.add_argument("--windows", type=int, default=16, help="windows per source (default 16)")
    k.add_argument("--ctx", type=int, default=2048)
    k.add_argument("--skip", type=int, default=64)
    k.add_argument("--top", type=int, default=1024, help="top log-probs kept per position")
    k.add_argument("--save-ref", metavar="DIR", help="the RefStore directory")
    k.add_argument("--batch", type=int, default=32, help="windows per group inside a layer (default 32)")
    ap.add_argument("--layers", type=int, default=0, help="stop after N layers (default: all)")
    ap.add_argument("--qsa-bf16", action="store_true", help="round the indexer's projections, normed / roped queries, "
                    "pooled means and keys to bf16 where Espetero's qsa kernels do (default: fp32 throughout)")
    ap.add_argument("--fake-q8", action="store_true", help="quantize every matrix as Espetero's q8 does (affine 8-bit, "
                    "groups of 64; the n-gram table in groups of 32) and compute with the dequantized fp32 values: "
                    "the reference for telling engine error from quantization error")
    ap.add_argument("--gdn-every", type=int, default=64, help="GDN recurrence: evaluate every N steps")
    ap.add_argument("--no-prefetch", action="store_true", help="do not read the next layer while this one runs")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (debugging)")
    ap.add_argument("--cache-gb", type=float, default=4.0, help="MLX buffer cache limit (GB)")
    ap.add_argument("--selftest", nargs="?", const="", metavar="DIR", help="CPU selftest against transformers")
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
        if a.tokens or a.text or a.pos3 or a.mtp:
            ap.error("--data excludes --tokens / --text / --pos3 / --mtp")
        kld_ref(a)
    elif a.tokens or a.text is not None:
        if not a.out:
            ap.error("--tokens / --text needs --out DIR")
        if a.tokens and a.text is not None:
            ap.error("give --tokens or --text, not both")
        vault_guard(a.out)
        validate(a)
    else:
        ap.error("give --tokens / --text (validation) or --data (KLD reference)")


if __name__ == "__main__":
    main()
