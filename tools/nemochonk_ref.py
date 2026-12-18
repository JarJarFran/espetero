#!/usr/bin/env python3
"""Numpy reference for NemoChonk (Mistral 5 Nano / Flash: the "Mistral Large 5" architecture).

A transcription of the vLLM fork that Mistral publishes as the model's reference implementation
(github.com/mistral/Mistral5-NemoChonk-Preview, commit 16916ca):
  vllm/models/mistral/mistral_large5/nvidia/model.py        blocks, wide residual, weight names
  vllm/models/mistral/mistral_large5/nvidia/wide_residual.py read / write of the residual streams
  vllm/models/mistral/mistral_large5/nvidia/gdp.py          Gated DeltaProduct (Gated DeltaNet, Householder steps)
  vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py, indexer.py   sparse MQA (DSA) + lightning indexer
  vllm/models/mistral/mistral_large5/nvidia/moe.py, mlp.py  shortcut latent MoE, clamped squared ReLU
  vllm/models/mistral/mistral_large5/nvidia/mtp.py          the MTP head
  vllm/transformers_utils/configs/mistral.py                params.json fields
It reads Mistral's consolidated safetensors directly (memory-mapped), in fp32 throughout. MXFP8 linears are the
BF16 weights quantized with their qscale_weight as vLLM does at load (BF16 / scale -> e4m3, clamped); MXFP4
experts are dequantized (E2M1 pairs, low nibble first, E8M0 scales per 32). --quant also rounds the inputs of the
MXFP8 / MXFP4 matmuls to MXFP8 (e4m3 with a power-of-two scale per 32, as the checkpoint's qdynamic_act asks).

  nemochonk_ref.py MODEL --tokens 1,2,3 [--blocks N] [--dump DIR] [--quant] [--nll] [--mtp] [--generate N]
"""

import argparse
import json
import os
import struct
import sys

import numpy as np


# ---------------------------------------------------------------- checkpoint
class Ckpt:
    def __init__(self, d):
        self.d = d
        idx = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
        self.loc, self.maps = {}, {}
        for f in sorted(set(idx.values())):
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            self.maps[f] = np.memmap(path, dtype=np.uint8, mode="r")
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.loc[k] = (f, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])

    def has(self, name):
        return name in self.loc

    def raw(self, name):
        f, a, b, dt, shape = self.loc[name]
        return self.maps[f][a:b], dt, shape

    def get(self, name):
        r, dt, shape = self.raw(name)
        if dt == "BF16":
            return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F32":
            return np.array(r.view(np.float32).reshape(shape))
        raise ValueError(f"{name}: {dt}")


def _e4m3():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        x = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            x = float("nan")
        t[b] = -x if s else x
    return t


E4M3 = _e4m3()
E8M0 = np.array([2.0 ** (b - 127) for b in range(256)], np.float32)
FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
FP4_PAIRS = np.stack([FP4[np.arange(256) & 15], FP4[np.arange(256) >> 4]], -1)  # byte -> (lo, hi)
NIBBLE_HI_FIRST = False


def round_e4m3(v):
    a = np.minimum(np.abs(v), 448.0).astype(np.float32)
    sub = a < 2.0 ** -6
    e = np.floor(np.log2(np.where(sub, 1.0, a)))
    step = np.where(sub, 2.0 ** -9, 2.0 ** (e - 3)).astype(np.float32)
    return np.copysign(np.rint(a / step) * step, v).astype(np.float32)


def pow2_ceil(x):
    m, e = np.frexp(x)
    e = np.where(m == 0.5, e - 1, e)
    return np.ldexp(np.float32(1.0), e).astype(np.float32)


QUANT = False


def act_quant(x, block=32):
    """Dynamic MXFP8 of an activation (per_token_group_fp8_quant, use_ue8m0): quantize-dequantize."""
    if not QUANT:
        return x
    s = x.reshape(*x.shape[:-1], -1, block)
    amax = np.maximum(np.abs(s).max(-1, keepdims=True), 1e-10)
    sc = pow2_ceil((amax / np.float32(448.0)).astype(np.float32))
    return (round_e4m3(np.clip(s / sc, -448, 448)) * sc).reshape(x.shape).astype(np.float32)


class W:
    """Dequantized weights, cached per name (the trunk), or built on demand (the experts)."""

    def __init__(self, ck):
        self.ck = ck
        self.cache = {}
        self.mxfp8_inexact = 0

    def dense(self, p):
        """`p.weight`, MXFP8-quantized with `p.qscale_weight` when the checkpoint has one."""
        if p in self.cache:
            return self.cache[p]
        w = self.ck.get(p + ".weight").astype(np.float32)
        if self.ck.has(p + ".qscale_weight"):
            s = self.ck.get(p + ".qscale_weight")
            N, K = w.shape
            sb = np.repeat(np.repeat(s, N // s.shape[0], 0), K // s.shape[1], 1)
            q = round_e4m3(np.clip(w / sb, -448, 448)) * sb
            self.mxfp8_inexact += int(np.count_nonzero(q != w))
            w = q
        self.cache[p] = w
        return w

    def is_mx(self, p):
        return self.ck.has(p + ".qscale_weight")

    def lin(self, x, p):
        w = self.dense(p)
        if self.is_mx(p):
            x = act_quant(x)
        return (x.astype(np.float32) @ w.T).astype(np.float32)

    def expert(self, p):
        """An MXFP4 expert matrix `p.weight` [N, K/2] u8 + `p.weight_scale` [N, K/32] E8M0 -> [N, K] fp32."""
        r, dt, shape = self.ck.raw(p + ".weight")
        N, K2 = shape
        pairs = FP4_PAIRS[:, ::-1] if NIBBLE_HI_FIRST else FP4_PAIRS
        w = pairs[np.asarray(r).reshape(N, K2)].reshape(N, 2 * K2)
        s, _, sshape = self.ck.raw(p + ".weight_scale")
        s = E8M0[np.asarray(s).reshape(sshape)]
        return (w * np.repeat(s, 32, 1)).astype(np.float32)

    def drop(self, prefix):
        for k in [k for k in self.cache if k.startswith(prefix)]:
            del self.cache[k]


# ---------------------------------------------------------------- numerics
def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    return (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * w).astype(np.float32)


def layernorm(x, w, b, eps):
    x = x.astype(np.float32)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps) * w + b).astype(np.float32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def silu(x):
    return (x * sigmoid(x)).astype(np.float32)


def softplus(x):
    x = x.astype(np.float64)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(np.float32)


def l2norm(x, eps=1e-6):
    return (x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)).astype(np.float32)


def clamped_relu2(x, scale):
    c = (scale * np.tanh(x.astype(np.float64) / scale)).astype(np.float32)
    return (np.maximum(c, 0) ** 2).astype(np.float32)


# ---------------------------------------------------------------- config
MIXERS = {"M": "gdp", "*": "attn"}
FFNS = {"-": "dense", "E": "moe"}


class Cfg:
    def __init__(self, d):
        p = json.load(open(os.path.join(d, "params.json")))
        self.p = p
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.vocab = p["vocab_size"]
        self.n_heads, self.head_dim = p["n_heads"], p["head_dim"]
        assert p["n_kv_heads"] == 1 and p["nope"] == "nope"
        pat = p["hybrid_layer_pattern"]
        assert len(pat) == p["n_layers"]
        self.blocks = []  # (mixer, ffn, mixer sublayer index, ffn sublayer index or None)
        for i, c in enumerate(pat):
            if c in MIXERS:
                self.blocks.append([MIXERS[c], None, i, None])
            else:
                assert c in FFNS and self.blocks and self.blocks[-1][1] is None, pat
                self.blocks[-1][1], self.blocks[-1][3] = FFNS[c], i
        g = p["gdp"]
        assert g["n_qk_heads"] == g["n_v_heads"] and g["output_gate"] == "mamba2"
        assert g["decay"]["activation"] == "softplus"
        self.g_heads, self.g_k, self.g_v = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"]
        self.g_conv, self.g_house = g["conv_kernel_size"], g["num_householder"]
        self.g_lower = g["decay"].get("lower_bound")
        wr = p["residual"]["wide_residual"]
        self.streams, self.max_forget = wr["num_residuals"], float(wr["retention"]["max_forget"])
        m = p["moe"]
        assert m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["num_expert_groups"] == 1
        assert m["shortcut_moe_pos1"] and m["expert_latent_rms_norm"]
        self.n_exp, self.top_k, self.routed_scale = m["num_experts"], m["num_experts_per_tok"], float(m["routed_scale"])
        self.bias_space = m.get("router_bias_space", "score")
        self.clamp = float(p["squared_relu_tanh_clamp_scale"])
        d = p["dsa"]
        self.idx_topk, self.idx_heads, self.idx_dim, self.idx_eps = d["topk"], d["n_heads"], d["head_dim"], d["norm_eps"]
        self.mtp_shortcut = bool((p.get("mtp") or {}).get("shortcut_moe", False))
        sharing = d.get("sharing")
        self.sharing = sharing.split(",") if sharing else None


# ---------------------------------------------------------------- model
class Ref:
    def __init__(self, d):
        self.cfg = Cfg(d)
        self.ck = Ckpt(d)
        self.w = W(self.ck)
        self.dumps = {}

    def g(self, name):
        return self.ck.get(name).astype(np.float32)

    # wide residual
    def read(self, streams, logit_name):
        f = sigmoid(self.g(logit_name))
        S = streams.reshape(streams.shape[0], self.cfg.streams, self.cfg.dim)
        return np.einsum("s,tsd->td", f, S).astype(np.float32)

    def write(self, streams, update, pre):
        c = self.cfg
        wr = 2.0 * sigmoid(self.g(pre + ".writer.write_logit"))
        ret = 1.0 - c.max_forget * sigmoid(-self.g(pre + ".writer.discount.retention_logit"))
        S = streams.reshape(streams.shape[0], c.streams, c.dim)
        S = S * ret[None, :, None] + update[:, None, :] * wr[None, :, None]
        return S.reshape(streams.shape).astype(np.float32)

    # Gated DeltaProduct
    def gdp(self, x, p, state=None):
        c, w = self.cfg, self.w
        T = x.shape[0]
        H, K, V, J = c.g_heads, c.g_k, c.g_v, c.g_house
        q = w.lin(x, p + ".wq")
        k = w.lin(x, p + ".wk")
        v = w.lin(x, p + ".wv")
        gate = w.lin(x, p + ".wo_gate")
        decay = w.lin(x, p + ".w_decay")
        beta = sigmoid(w.lin(x, p + ".w_beta")).reshape(T, H, J)
        conv_in = np.concatenate([q, k, v], -1)
        cw = np.concatenate([self.g(p + ".q_conv1d.weight"), self.g(p + ".k_conv1d.weight"),
                             self.g(p + ".v_conv1d.weight")], 0)  # [C, width], last column = current token
        width = cw.shape[1]
        prev = np.zeros((width - 1, conv_in.shape[1]), np.float32) if state is None else state["conv"]
        xs = np.concatenate([prev, conv_in], 0)
        conv = np.zeros_like(conv_in)
        for j in range(width):
            conv += xs[j:j + T] * cw[None, :, j]
        conv = silu(conv)
        new_conv = xs[-(width - 1):].copy()
        qd, kd = H * K, H * J * K
        q = l2norm(conv[:, :qd].reshape(T, H, K)) * np.float32(K ** -0.5)
        k = l2norm(conv[:, qd:qd + kd].reshape(T, H, J, K))
        v = conv[:, qd + kd:].reshape(T, H, J, V)
        a_log, dt_bias = self.g(p + ".decay.A_log"), self.g(p + ".decay.dt_bias")
        lg = -np.exp(a_log)[None] * softplus(decay + dt_bias[None])
        if c.g_lower is not None:
            lg = np.maximum(lg, c.g_lower)
        S = np.zeros((H, V, K), np.float64) if state is None else state["S"]
        out = np.zeros((T, H, V), np.float32)
        for t in range(T):
            S = S * np.exp(lg[t].astype(np.float64))[:, None, None]
            for j in range(J):
                kj, vj = k[t, :, j].astype(np.float64), v[t, :, j].astype(np.float64)
                Sk = np.einsum("hvk,hk->hv", S, kj)
                S = S + beta[t, :, j, None, None] * (vj - Sk)[:, :, None] * kj[:, None, :]
            out[t] = np.einsum("hvk,hk->hv", S, q[t].astype(np.float64))
        # RMSNormGated: norm_before_gate=False, group = one value head, silu gate
        y = out * silu(gate).reshape(T, H, V)
        y = y / np.sqrt(np.mean(y * y, -1, keepdims=True) + c.eps)
        y = (y.reshape(T, H * V) * self.g(p + ".o_norm.weight")).astype(np.float32)
        return w.lin(y, p + ".wo"), {"conv": new_conv, "S": S}

    # sparse MQA + lightning indexer (NoPE)
    def attention(self, x, p, cache=None):
        """x: normed input of the new tokens. cache: dict of k, v, idx_k of earlier tokens (decode), or None."""
        c, w = self.cfg, self.w
        T = x.shape[0]
        q = w.lin(x, p + ".wq").reshape(T, c.n_heads, c.head_dim)
        k = w.lin(x, p + ".wk")
        v = w.lin(x, p + ".wv")
        ik = layernorm(w.lin(x, p + ".indexer.wk"), self.g(p + ".indexer.k_norm.weight"),
                       self.g(p + ".indexer.k_norm.bias"), c.idx_eps)
        if cache is not None:
            k = np.concatenate([cache["k"], k], 0)
            v = np.concatenate([cache["v"], v], 0)
            ik = np.concatenate([cache["ik"], ik], 0)
        S = k.shape[0]
        start = S - T
        scores = np.einsum("thd,sd->hts", q, k) * np.float32(c.head_dim ** -0.5)
        pos = np.arange(start, S)
        mask = np.arange(S)[None, :] <= pos[:, None]  # [T, S]
        if S > c.idx_topk:
            iq = w.lin(layernorm(x, self.g(p + ".indexer.q_input_norm.weight"),
                                 self.g(p + ".indexer.q_input_norm.bias"), c.idx_eps),
                       p + ".indexer.wq_b").reshape(T, c.idx_heads, c.idx_dim)
            iw = w.lin(x, p + ".indexer.weights_proj") * np.float32(c.idx_dim ** -0.5 * c.idx_heads ** -0.5)
            isc = (np.maximum(np.einsum("thd,sd->ths", iq, ik), 0) * iw[:, :, None]).sum(1)  # [T, S]
            isc = np.where(mask, isc, -np.inf)
            keep = np.zeros_like(mask)
            for t in range(T):
                n = int(mask[t].sum())
                if n <= c.idx_topk:
                    keep[t] = mask[t]
                else:
                    keep[t, np.argpartition(-isc[t], c.idx_topk)[:c.idx_topk]] = True
            mask = mask & keep
        scores = np.where(mask[None], scores, -np.inf)
        scores = scores - scores.max(-1, keepdims=True)
        pr = np.exp(scores)
        pr = pr / pr.sum(-1, keepdims=True)
        o = np.einsum("hts,sd->thd", pr, v).reshape(T, c.n_heads * c.head_dim)
        return w.lin(o.astype(np.float32), p + ".wo"), {"k": k, "v": v, "ik": ik}

    def mlp(self, x, p):
        return self.w.lin(clamped_relu2(self.w.lin(x, p + ".w1"), self.cfg.clamp), p + ".w2")

    def moe(self, ffn_in, shortcut, p):
        """Routed experts read the normed shortcut (the block input); the shared expert reads ffn_in."""
        c, w = self.cfg, self.w
        T = shortcut.shape[0]
        logits = (shortcut.astype(np.float32) @ self.g(p + ".gate.weight").T).astype(np.float32)
        scores = sigmoid(logits)
        bias = self.g(p + ".router_biases")
        keys = logits + bias if c.bias_space == "logit" else scores + bias
        top = np.argsort(-keys, -1, kind="stable")[:, :c.top_k]
        tw = np.take_along_axis(scores, top, -1)
        tw = tw / tw.sum(-1, keepdims=True) * np.float32(c.routed_scale)
        routed_in = w.lin(shortcut, p + ".routed_expert_down_proj")
        rin = act_quant(routed_in)
        out = np.zeros_like(routed_in)
        for e in np.unique(top):
            rows, slot = np.nonzero(top == e)
            ep = f"{p}.experts.{e}"
            h = clamped_relu2(rin[rows] @ w.expert(ep + ".w1").T, c.clamp)
            out[rows] += (act_quant(h) @ w.expert(ep + ".w2").T) * tw[rows, slot][:, None]
        routed = w.lin(rmsnorm(out, self.g(p + ".routed_expert_norm.weight"), c.eps), p + ".routed_expert_up_proj")
        shared = self.mlp(ffn_in, p + ".shared_experts")
        self.last_routes = top
        return routed + shared

    def block(self, b, streams, caches):
        c = self.cfg
        mixer, ffn, mi, fi = c.blocks[b]
        # The consolidated checkpoint numbers sublayers; a MoE block's FFN weights (experts included) sit under its
        # mixer's index, a dense block's under the FFN's own index.
        mp = f"layers.{mi}"
        fp = None
        if fi is not None:
            fp = f"layers.{fi}" if self.ck.has(f"layers.{fi}.ffn_norm.weight") else mp
        # reads of the block input
        x = rmsnorm(self.read(streams, mp + ".attention_connection.reader.read_logit"),
                    self.g(mp + ".attention_norm.weight"), c.eps)
        shortcut = None
        if ffn == "moe":
            shortcut = rmsnorm(self.read(streams, fp + ".shortcut_moe_reader.read_logit"),
                               self.g(fp + ".shortcut_moe_pre_norm.weight"), c.eps)
        if mixer == "gdp":
            upd, caches[b] = self.gdp(x, mp + ".attention", caches.get(b))
        else:
            upd, caches[b] = self.attention(x, mp + ".attention", caches.get(b))
        streams = self.write(streams, upd, mp + ".attention_connection")
        if ffn is not None:
            fx = rmsnorm(self.read(streams, fp + ".ffn_connection.reader.read_logit"),
                         self.g(fp + ".ffn_norm.weight"), c.eps)
            upd = self.moe(fx, shortcut, fp) if ffn == "moe" else self.mlp(fx, fp + ".ffn.ffn")
            streams = self.write(streams, upd, fp + ".ffn_connection")
        return streams

    def forward(self, tokens, n_blocks=None, caches=None, dump=None, free=False):
        c = self.cfg
        caches = {} if caches is None else caches
        emb = self.embed(tokens)
        streams = np.tile(emb, (1, c.streams)).astype(np.float32)
        nb = len(c.blocks) if n_blocks is None else n_blocks
        for b in range(nb):
            streams = self.block(b, streams, caches)
            if dump is not None:
                np.save(os.path.join(dump, f"block{b:02d}.npy"), streams)
            if free:
                self.w.drop(f"layers.{c.blocks[b][2]}.")
                if c.blocks[b][3] is not None:
                    self.w.drop(f"layers.{c.blocks[b][3]}.")
            print(f"block {b:2d} {c.blocks[b][0]:4s}+{str(c.blocks[b][1]):5s} |streams| {np.abs(streams).mean():.4f}",
                  file=sys.stderr, flush=True)
        if nb < len(c.blocks):
            return streams, None, caches
        h = rmsnorm(self.read(streams, "wide_residual_readout.read_logit"), self.g("norm.weight"), c.eps)
        return h, self.unembed(h), caches

    def unembed(self, h):
        if "output" not in self.w.cache:
            self.w.cache["output"] = np.ascontiguousarray(self.g("output.weight").T)
        return (h.astype(np.float32) @ self.w.cache["output"]).astype(np.float32)

    def embed(self, tokens):
        r, _, shape = self.ck.raw("tok_embeddings.weight")
        rows = np.asarray(r).view(np.uint16).reshape(shape)[np.asarray(tokens)]
        return (rows.astype(np.uint32) << 16).view(np.float32).astype(np.float32)

    # MTP head (one step): x = mtp_linear([norm_e(emb(next)), norm_h(h)]); attention + shortcut MoE block; mtp_norm
    def mtp(self, h, next_tokens, cache=None):
        c, w = self.cfg, self.w
        e = rmsnorm(self.embed(next_tokens), self.g("mtp_norm_e.weight"), c.eps)
        hh = rmsnorm(h, self.g("mtp_norm_h.weight"), c.eps)
        x = w.lin(np.concatenate([e, hh], -1), "mtp_linear")
        p = "mtp_layers.0"
        res = x
        a, cache = self.attention(rmsnorm(x, self.g(p + ".attention_norm.weight"), c.eps), p + ".attention", cache)
        shortcut = rmsnorm(res, self.g(p + ".shortcut_moe_pre_norm.weight"), c.eps) if c.mtp_shortcut else None
        res = res + a
        ffn_in = rmsnorm(res, self.g(p + ".ffn_norm.weight"), c.eps)
        out = self.moe(ffn_in, ffn_in if shortcut is None else shortcut, p)
        hm = rmsnorm(out + res, self.g("mtp_norm.weight"), c.eps)
        return hm, self.unembed(hm), cache


def log_softmax(z):
    z = z.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def main():
    global QUANT, NIBBLE_HI_FIRST
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", required=True, help="comma-separated ids, or @file with ids")
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--quant", action="store_true")
    ap.add_argument("--nibble-hi-first", action="store_true")
    ap.add_argument("--nll", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--free", action="store_true", help="drop each block's weights after it (memory)")
    a = ap.parse_args()
    QUANT, NIBBLE_HI_FIRST = a.quant, a.nibble_hi_first
    src = open(a.tokens[1:]).read() if a.tokens.startswith("@") else a.tokens
    toks = [int(t) for t in src.replace("\n", ",").split(",") if t.strip()]
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    r = Ref(a.model)
    h, logits, caches = r.forward(toks, a.blocks, dump=a.dump, free=a.free and not a.generate)
    print(f"mxfp8 weights not exact in e4m3 after /scale: {r.w.mxfp8_inexact}", file=sys.stderr)
    if logits is None:
        return
    if a.dump:
        np.save(os.path.join(a.dump, "logits.npy"), logits)
        np.save(os.path.join(a.dump, "hidden.npy"), h)
    top = np.argsort(-logits[-1])[:10]
    print("last top10:", ",".join(map(str, top)), "logit", f"{logits[-1, top[0]]:.4f}")
    print("argmax per position:", ",".join(map(str, logits.argmax(-1))))
    if a.nll and len(toks) > 1:
        lp = log_softmax(logits[:-1])
        nll = -lp[np.arange(len(toks) - 1), toks[1:]]
        top1 = float((logits[:-1].argmax(-1) == np.asarray(toks[1:])).mean())
        print(f"nll {nll.mean():.5f} ppl {np.exp(nll.mean()):.4f} top1 {top1:.4f} over {len(nll)} tokens")
    if a.mtp and len(toks) > 1:
        hm, ml, _ = r.mtp(h[:-1], toks[1:])
        if a.dump:
            np.save(os.path.join(a.dump, "mtp_logits.npy"), ml)
        if len(toks) > 2:
            acc = float((ml[:-1].argmax(-1) == np.asarray(toks[2:])).mean())
            print(f"mtp step-1 top1 vs the next-next token {acc:.4f} over {len(toks) - 2}")
    if a.generate:
        out = list(toks)
        nxt = int(logits[-1].argmax())
        gen = []
        for _ in range(a.generate):
            gen.append(nxt)
            out.append(nxt)
            if nxt == 2:
                break
            h, logits, caches = r.forward([nxt], caches=caches)
            nxt = int(logits[-1].argmax())
        print("generated:", ",".join(map(str, gen)))


if __name__ == "__main__":
    main()
