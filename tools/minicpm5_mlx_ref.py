#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""MiniCPM5 MoE (minicpm5_moe) BF16 reference in MLX: fp32 activations, layer-streamed, batched over windows.

tools/minicpm5_ref.py (numpy, one sequence) is the specification; this is its port to MLX on the GPU for the
KLD reference, on lingsante_mlx_ref.py's machinery (Shards: os.pread of the BF16 shards; exact bf16 -> fp32
widening; a layer read by a thread while the previous one runs; the RefStore layout). Every matmul is fp32 x
fp32; attention is mx.fast.scaled_dot_product_attention in fp32 (causal). No quantized path, no repository
code, no transformers (the tokenizer is tokenizer.json through `tokenizers`).

Validation (against minicpm5_ref.py's dumps, file for file):
    python3 -I tools/minicpm5_mlx_ref.py MODEL --tokens ID,ID,... --out DIR [--layers N]
  DIR/h<l>.f32 (fp32 [T, D], residual after layer l), route<l>.i32 ([T, k], sorted per row; MoE layers),
  logits.f32 ([T, V], with all layers), case.json.

KLD reference (stream_kld.py's RefStore, read by build/kld_dump and tools/lingsante_kld_score.py):
    python3 -I tools/minicpm5_mlx_ref.py MODEL --data file:A+file:B --windows N --save-ref DIR
        [--ctx 4096] [--skip 64] [--top 1024] [--batch 16] [--layers N]
  As lingsante_mlx_ref.py --save-ref: windows.npy, calib.npy, hidden.npy (the final-normed hidden state at
  positions skip..ctx-1), lm_head.safetensors (the BF16 head as stored), top_idx.npy / top_lp.npy, nll.npy,
  meta.json last.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lingsante_mlx_ref as LM  # noqa: E402  (Shards, windows_from, bf16 widening, math helpers)

mx = None
_TOOL = os.path.abspath(__file__)
log, gb, rss_peak, vault_guard = LM.log, LM.gb, LM.rss_peak, LM.vault_guard


def tool_info():
    info = {"tool": "tools/minicpm5_mlx_ref.py", "tool_md5": hashlib.md5(open(_TOOL, "rb").read()).hexdigest()}
    try:
        info["git"] = subprocess.run(["git", "-C", os.path.dirname(_TOOL), "rev-parse", "--short", "HEAD"],
                                     capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        info["git"] = None
    info["mlx"] = mx.__version__ if mx is not None else None
    info["numpy"] = np.__version__
    return info


def rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Model:
    def __init__(self, d, prefetch=True):
        self.d, self.sh = d, LM.Shards(d)
        root = json.load(open(os.path.join(d, "config.json")))
        tc = root.get("text_config", root)
        if tc.get("model_type", root.get("model_type")) != "minicpm5_moe":
            raise SystemExit(f"{d}: not a minicpm5_moe checkpoint")
        assert tc.get("use_gated_attention", True) and not tc.get("attention_bias", False) and tc.get("norm_topk_prob", True)
        rp = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        assert rp.get("rope_type", rp.get("type", "default")) == "default", "RoPE type"
        self.D, self.L, self.eps = tc["hidden_size"], tc["num_hidden_layers"], tc.get("rms_norm_eps", 1e-6)
        self.H, self.Hkv = tc["num_attention_heads"], tc["num_key_value_heads"]
        self.HD = tc.get("head_dim", self.D // self.H)
        nd = tc.get("first_k_dense_replace", 1)
        if "mlp_layer_types" in tc and "first_k_dense_replace" not in tc:
            nd = 0
            while nd < self.L and tc["mlp_layer_types"][nd] == "dense":
                nd += 1
        self.moe = [i >= nd for i in range(self.L)]
        self.E, self.K = tc["n_routed_experts"], tc["num_experts_per_tok"]
        self.ng, self.tg = tc.get("n_group", 1), tc.get("topk_group", 1)
        self.rs = tc.get("routed_scaling_factor", 3.66)
        self.theta = rp.get("rope_theta", tc.get("rope_theta", 5e6))
        self.V = tc["vocab_size"]
        self.tie = tc.get("tie_word_embeddings", root.get("tie_word_embeddings", False))
        self.prefetch = prefetch
        self.by_layer = {}
        for k in self.sh.loc:
            if k.startswith("model.layers."):
                self.by_layer.setdefault(int(k.split(".")[2]), []).append(k)

    def P(self, l):
        return f"model.layers.{l}."

    def fetch(self, l):  # host bytes of one layer (a thread)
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
            W[k] = mx.array(LM.to_f32(*small.pop(k)))
        mx.eval(list(W.values()))
        for proj in ("gate", "up", "down"):
            if proj in big:
                u = mx.array(big.pop(proj))
                W["experts." + proj] = LM.bf16_to_f32_mx(u)
                mx.eval(W["experts." + proj])
                del u
        return W

    def rope_tables(self, T):
        inv = self.theta ** (-np.arange(0, self.HD, 2, dtype=np.float64) / self.HD)
        fr = np.outer(np.arange(T, dtype=np.float64), inv)
        emb = np.concatenate([fr, fr], axis=-1)
        return mx.array(np.cos(emb).astype(np.float32)[:, None, :]), mx.array(np.sin(emb).astype(np.float32)[:, None, :])

    def attn(self, x, W, cs):
        B, T, _ = x.shape
        H, Hkv, HD = self.H, self.Hkv, self.HD
        qg = (x @ W["self_attn.q_proj.weight"].T).reshape(B, T, H, 2 * HD)
        q, g = qg[..., :HD], qg[..., HD:].reshape(B, T, H * HD)
        k = (x @ W["self_attn.k_proj.weight"].T).reshape(B, T, Hkv, HD)
        v = (x @ W["self_attn.v_proj.weight"].T).reshape(B, T, Hkv, HD)
        c, s = cs[0][:T], cs[1][:T]
        q = q * c + rotate_half(q) * s
        k = k * c + rotate_half(k) * s
        o = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
                                                 scale=HD ** -0.5, mask="causal")
        o = o.transpose(0, 2, 1, 3).reshape(B, T, H * HD) * LM.sigmoid(g)
        return o @ W["self_attn.o_proj.weight"].T

    def route(self, choice):  # minicpm5_ref.moe's selection: ties to the lower index
        n, E = choice.shape
        if self.ng > 1:
            gs = mx.sum(mx.topk(choice.reshape(n, self.ng, E // self.ng), 2, axis=-1), axis=-1)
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

    def moe_block(self, x2, W):
        n = x2.shape[0]
        s = LM.sigmoid(x2 @ W["mlp.gate.weight"].T)
        r = self.route(s + W["mlp.gate.e_score_correction_bias"])
        mx.eval(r)
        r_np = np.array(r)
        w = mx.take_along_axis(s, r, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * self.rs
        flat = r_np.reshape(-1)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=self.E)
        rows_all = mx.array((order // self.K).astype(np.int32))
        w_all = w.reshape(-1)[mx.array(order.astype(np.int32))]
        Wg, Wu, Wd = W["experts.gate"], W["experts.up"], W["experts.down"]
        Y = mx.zeros((n, self.D), mx.float32)
        off = done = 0
        for e in range(self.E):
            cnt = int(counts[e])
            if not cnt:
                continue
            rows, we = rows_all[off:off + cnt], w_all[off:off + cnt]
            off += cnt
            Y = Y.at[rows].add(LM.swiglu(x2[rows], Wg[e], Wu[e], Wd[e], 0) * we[:, None])
            done += 1
            if done % 32 == 0:
                mx.eval(Y)
        p = "mlp.shared_experts."
        Y = Y + LM.swiglu(x2, W[p + "gate_proj.weight"], W[p + "up_proj.weight"], W[p + "down_proj.weight"], 0)
        return Y, r_np

    def run(self, ids, nl, batch, dump=None):
        n, T = ids.shape
        t0 = time.time()
        emb = self.sh.u16("model.embed_tokens.weight")
        cs = self.rope_tables(T)
        H = []
        for b0 in range(0, n, batch):
            H.append(mx.array(LM.bf16_to_f32_np(emb[ids[b0:b0 + batch]])))
            mx.eval(H[-1])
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
            W = self.upload(small, big)
            ta = tm = 0.0
            for bi in range(len(H)):
                h = H[bi]
                t2 = time.time()
                h = h + self.attn(LM.rmsnorm(h, W["input_layernorm.weight"], self.eps), W, cs)
                mx.eval(h)
                t3 = time.time()
                ta += t3 - t2
                x = LM.rmsnorm(h, W["post_attention_layernorm.weight"], self.eps)
                b_, T_, D_ = x.shape
                if self.moe[l]:
                    y, r = self.moe_block(x.reshape(b_ * T_, D_), W)
                    y = y.reshape(b_, T_, D_)
                    if dump and bi == 0:
                        np.sort(r.reshape(b_, T_, self.K)[0], axis=-1).astype(np.int32).tofile(os.path.join(dump, f"route{l}.i32"))
                else:
                    p = "mlp."
                    y = LM.swiglu(x.reshape(b_ * T_, D_), W[p + "gate_proj.weight"], W[p + "up_proj.weight"],
                                  W[p + "down_proj.weight"], 0).reshape(b_, T_, D_)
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
            log(f"[mlxref] layer {l + 1}/{nl} ({'MoE' if self.moe[l] else 'dense'}): {time.time() - tl:.1f} s = read "
                f"{t_read:.1f} s ({gb(nbytes):.2f} GB, waited {t_wait:.1f} s), attention {ta:.1f} s, mlp {tm:.1f} s; "
                f"|h| rms {rms:.4g}; mlx peak {gb(mx.get_peak_memory()):.1f} GB, rss peak {gb(rss_peak()):.1f} GB; "
                f"elapsed {done:.0f} s, eta {done / (l + 1) * (nl - l - 1):.0f} s")
        if pool:
            pool.shutdown()
        return H

    def head_u16(self):
        return self.sh.u16("model.embed_tokens.weight" if self.tie else "lm_head.weight")


def validate(a):
    m = Model(a.model, prefetch=not a.no_prefetch)
    os.makedirs(a.out, exist_ok=True)
    ids = np.asarray([int(t) for t in a.tokens.split(",")], np.int64)
    nl = a.layers or m.L
    t0 = time.time()
    H = m.run(ids[None], nl, 1, dump=a.out)
    if nl == m.L:
        hn = LM.rmsnorm(H[0][0], mx.array(m.sh.f32("model.norm.weight")), m.eps)
        logits = hn @ LM.bf16_to_f32_mx(mx.array(m.head_u16())).T
        mx.eval(logits)
        np.array(logits).astype(np.float32).tofile(os.path.join(a.out, "logits.f32"))
    json.dump({"ids": [int(t) for t in ids], "layers": nl, "engine": "minicpm5_mlx_ref (MLX fp32)",
               "device": str(mx.default_device()), "seconds": round(time.time() - t0, 1), **tool_info()},
              open(os.path.join(a.out, "case.json"), "w"))
    log(f"[mlxref] done in {time.time() - t0:.0f} s: {a.out}")


def kld_ref(a):
    from tokenizers import Tokenizer
    from numpy.lib.format import open_memmap
    vault_guard(a.save_ref)
    t0 = time.time()
    m = Model(a.model, prefetch=not a.no_prefetch)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    ev, info = LM.windows_from(tok, a.data, a.ctx, a.windows)
    win = np.array([w for _, w in ev], np.int32)
    tags = [t for t, _ in ev]
    n, ctx, skip, D = len(ev), a.ctx, a.skip, m.D
    T = ctx - skip
    top = min(a.top, m.V)
    nl = a.layers or m.L
    picks = ", ".join("%s %s" % (t, v["picks"]) for t, v in info.items())
    log(f"[mlxref] KLD reference: {n} windows ({picks}), ctx {ctx}, skip {skip}, top {top}, {nl} layers, "
        f"batch {a.batch}, device {mx.default_device()}")
    H = m.run(win[:, :ctx], nl, a.batch)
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
    hw = mx.array(m.head_u16())
    mx.save_safetensors(os.path.join(d, "lm_head.safetensors"), {"weight": hw.view(mx.bfloat16)})
    head = LM.bf16_to_f32_mx(hw)
    normw = mx.array(m.sh.f32("model.norm.weight"))
    mx.eval(head, normw)
    del hw
    nll_sum = {t: 0.0 for t in tags}
    ntok = {t: 0 for t in tags}
    wi = 0
    for bi in range(len(H)):
        for j in range(H[bi].shape[0]):
            x = LM.rmsnorm(H[bi][j], normw, m.eps)[skip:]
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
            "engine": "minicpm5_mlx_ref: MLX fp32 activations, BF16 weights widened to fp32, layer-streamed",
            "device": str(mx.default_device()), "batch": a.batch, "head_seconds": round(t_head), "sources": info,
            "ref_ppl_all": float(np.exp(sum(nll_sum.values()) / sum(ntok.values()))), **tool_info()}
    with open(os.path.join(d, "meta.json"), "w") as f:
        f.write(json.dumps(meta, indent=1))
    log(f"[mlxref] reference stored in {d}: ppl {ppl}; head {t_head:.0f} s, total {time.time() - t0:.0f} s; "
        f"mlx peak {gb(mx.get_peak_memory()):.1f} GB, rss peak {gb(rss_peak()):.1f} GB")


def main(argv=None):
    global mx
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the BF16 snapshot (config.json, model.safetensors.index.json, shards)")
    ap.add_argument("--tokens", help="validation: comma-separated token ids (one sequence)")
    ap.add_argument("--out", metavar="DIR", help="validation dump directory")
    ap.add_argument("--data", help="KLD reference: sources separated by +, each file:PATH")
    ap.add_argument("--windows", type=int, default=16, help="windows per source (default 16)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--top", type=int, default=1024, help="top log-probs kept per position")
    ap.add_argument("--save-ref", metavar="DIR", help="the RefStore directory")
    ap.add_argument("--batch", type=int, default=16, help="windows per group inside a layer (default 16)")
    ap.add_argument("--layers", type=int, default=0, help="stop after N layers (default: all)")
    ap.add_argument("--no-prefetch", action="store_true", help="do not read the next layer while this one runs")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (debugging)")
    ap.add_argument("--cache-gb", type=float, default=4.0, help="MLX buffer cache limit (GB)")
    a = ap.parse_args(argv)
    mx = LM.init_mx(cpu=a.cpu, cache_gb=a.cache_gb)
    if a.data:
        if not a.save_ref:
            ap.error("--data needs --save-ref DIR")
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
