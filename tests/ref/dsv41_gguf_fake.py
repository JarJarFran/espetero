#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""A small DeepSeek-V4.1 GGUF (llama.cpp's deepseek41 layout, conversion/deepseek41.py of b13263) with random
weights in the block types of orcarouter's Mix-256G build, for Espetero's GGUF parity test (docs/deepseek_v41.md §10):

    GGUF_PY=~/llama.cpp/gguf-py python3 -I tests/ref/dsv41_gguf_fake.py OUT_DIR [--split]

Six layers (compress ratios 0 0 2 2 1 1, KV sources 2 and 4, index sources 2 4 5, Engram at 1 and 3), 16 experts of
4 per token. Routed experts in IQ2_S, IQ3_XXS, IQ3_S and MXFP4 (a type per layer and projection, gate and up of
different types in layer 4), attention and shared experts in Q5_K and Q8_0 (shared gate and up of different types in
layer 1), compressor, indexer keys and weights bf16, routers, hyper-connections, sinks, norms and the Engram gate F32,
the Engram table one per_layer_token_embd in IQ4_NL, token_embd Q6_K, output Q8_0. Every block is random bytes with
its scale fields set so that weights stay O(1 / sqrt(K)): any bytes are valid blocks, so the decoders are exercised
on every code. --split writes the tensors in 3 parts (X-0000n-of-00003.gguf), the Engram table and layer 4's down experts in the
second (layer 4's gate and up in the third).
--tokenizer DIR (a DeepSeek-V4.1 snapshot's tokenizer.json) writes its vocabulary the way llama.cpp's converter does
(gpt2 BPE, pre deepseek-v3) and sizes the model for it; --template FILE adds a chat template: a model `espetero serve`
loads end to end (its replies are noise).
"""
import argparse
import os
import sys

import numpy as np

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q, GGUFValueType as VT  # noqa: E402

ARCH = "deepseek41"
D, L, V, H, HD, RD, QR, OR, OG, WIN = 1024, 6, 2048, 8, 512, 64, 512, 256, 8, 128
E, K, IE, IH, IHD, ITOPK = 16, 4, 256, 8, 128, 512
RATIOS = [0, 0, 2, 2, 1, 1]
KV_SRC, IDX_SRC, CAND = [2, 4], [2, 4, 5], 4
ENG_LAYERS, ENG_HEADS, ENG_HD, ENG_N = [1, 3], 8, 256, 4
EXPERT_TYPES = [  # gate, up, down per layer (Mix-256G: IQ2_S / IQ3_XXS / IQ3_S, MXFP4 in some layers)
    (Q.IQ2_S, Q.IQ2_S, Q.IQ3_XXS),
    (Q.IQ3_S, Q.IQ3_S, Q.IQ3_XXS),
    (Q.MXFP4, Q.MXFP4, Q.MXFP4),
    (Q.IQ3_XXS, Q.IQ3_XXS, Q.MXFP4),
    (Q.IQ3_S, Q.IQ3_XXS, Q.IQ3_S),
    (Q.MXFP4, Q.MXFP4, Q.IQ2_S),
]

rng = np.random.default_rng(1214)


def f16(x):
    return np.asarray(x, np.float16).view(np.uint8).reshape(*np.shape(x), 2)


def blocks(qt, rows, k, amp):
    """rows x k values of type qt as random blocks, values within ~amp."""
    bs, tb = gguf.GGML_QUANT_SIZES[qt]
    assert k % bs == 0, (qt, k)
    nb = rows * (k // bs)
    b = rng.integers(0, 256, size=(nb, tb), dtype=np.uint8)
    u = lambda: rng.uniform(0.5, 1.0, nb)  # noqa: E731
    if qt == Q.Q8_0:
        b[:, 0:2] = f16(amp / 127 * u())
    elif qt == Q.Q5_K:
        b[:, 0:2] = f16(amp / (63 * 31) * u())
        b[:, 2:4] = f16(amp / (63 * 31) * 0.5 * u())
    elif qt == Q.Q6_K:
        b[:, 208:210] = f16(amp / (127 * 32) * u())
    elif qt == Q.IQ2_S:
        b[:, 0:2] = f16(amp / (16 * 43 / 4) * u())
    elif qt == Q.IQ3_XXS:
        b[:, 0:2] = f16(amp / (16 * 62 / 2) * u())
    elif qt == Q.IQ3_S:
        b[:, 0:2] = f16(amp / (31 * 15) * u())
    elif qt == Q.IQ4_NL:
        b[:, 0:2] = f16(amp / 127 * u())
    elif qt == Q.MXFP4:
        b[:, 0] = np.clip(np.round(128 + np.log2(amp / 12 * u())), 2, 254).astype(np.uint8)
    else:
        raise ValueError(qt)
    return b.reshape(rows, (k // bs) * tb)


class W:
    def __init__(self, path_of):
        self.writers = {}
        self.path_of = path_of

    def put(self, name, arr, raw=None, part=0):
        w = self.writers[part]
        w.add_tensor(name, arr, raw_dtype=raw)


def mat(w, name, n, k, qt, part=0, amp=None):
    amp = amp if amp is not None else 2.0 / np.sqrt(k)
    if qt == Q.F32:
        w.put(name, (rng.standard_normal((n, k)) * amp / 2).astype(np.float32), part=part)
    elif qt == Q.BF16:
        x = (rng.standard_normal((n, k)) * amp / 2).astype(np.float32)
        w.put(name, (x.view(np.uint32) >> 16).astype(np.uint16), raw=Q.BF16, part=part)
    else:
        w.put(name, blocks(qt, n, k, amp), raw=qt, part=part)


def vec(w, name, n, mean=1.0, sd=0.1, part=0):
    w.put(name, (mean + sd * rng.standard_normal(n)).astype(np.float32), part=part)


def primes_from(start, count, seen):
    out, c = [], start
    while len(out) < count:
        c += 1
        if c in seen or c < 2 or any(c % d == 0 for d in range(2, int(c ** 0.5) + 1)):
            continue
        seen.add(c)
        out.append(c)
    return out


def add_vocab(g, tok_dir, template):
    """tokenizer.json -> tokenizer.ggml.* as llama.cpp's _set_vocab_gpt2 writes them; returns the vocabulary size."""
    import json
    t = json.load(open(os.path.join(tok_dir, "tokenizer.json"), encoding="utf-8"))
    vocab = dict(t["model"]["vocab"])
    added = {a["id"]: a for a in t.get("added_tokens", [])}
    for i, a in added.items():
        vocab[a["content"]] = i
    n = max(vocab.values()) + 1
    cfg = os.path.join(tok_dir, "config.json")
    if os.path.exists(cfg):
        n = max(n, json.load(open(cfg)).get("vocab_size", n))
    rev = {i: s for s, i in vocab.items()}
    toks, types = [], []
    for i in range(n):
        if i not in rev:
            toks.append(f"[PAD{i}]"), types.append(gguf.TokenType.UNUSED)
        elif i in added:
            toks.append(rev[i]), types.append(gguf.TokenType.CONTROL if added[i].get("special") else gguf.TokenType.USER_DEFINED)
        else:
            toks.append(rev[i]), types.append(gguf.TokenType.NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre("deepseek-v3")
    g.add_token_list(toks)
    g.add_token_types(types)
    g.add_token_merges(merges)
    if template:
        g.add_chat_template(open(template, encoding="utf-8").read())
    return n


def main():
    global V, D
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--template", default="")
    ap.add_argument("--dim", type=int, default=D, help="hidden size (5120: the real one, for the vision checks)")
    ap.add_argument("--real", type=int, default=0, metavar="L",
                    help="L layers of the real model's sizes (384 experts of 2304, 64 heads, ...): kernel timings")
    a = ap.parse_args()
    D = a.dim
    if a.real:
        global L, H, QR, OR, E, K, IE, IH, RATIOS, KV_SRC, IDX_SRC, CAND, ENG_LAYERS, EXPERT_TYPES
        D, H, QR, OR, E, K, IE, IH = 5120, 64, 1280, 1024, 384, 6, 2304, 32
        L = a.real
        RATIOS = ([0, 0] + [2] * 18 + [1] * 20)[:L] if L > 4 else [0, 0, 2, 1][:L]
        KV_SRC = [l for l in range(L) if RATIOS[l] and (l == 0 or RATIOS[l - 1] != RATIOS[l])]
        IDX_SRC = KV_SRC
        CAND = -1
        ENG_LAYERS = [1] if L > 1 else []
        mix = [(Q.IQ2_S, Q.IQ2_S, Q.IQ3_XXS), (Q.IQ3_XXS, Q.IQ3_XXS, Q.IQ3_S), (Q.MXFP4, Q.MXFP4, Q.MXFP4),
               (Q.IQ3_S, Q.IQ3_S, Q.MXFP4)]
        EXPERT_TYPES = [mix[l % 4] for l in range(L)]
    os.makedirs(a.out, exist_ok=True)
    nparts = 3 if a.split else 1
    names = [os.path.join(a.out, f"dsv41-fake-{i + 1:05d}-of-{nparts:05d}.gguf") if a.split else os.path.join(a.out, "dsv41-fake.gguf")
             for i in range(nparts)]
    w = W(names)
    for i, n in enumerate(names):
        w.writers[i] = gguf.GGUFWriter(n, ARCH if i == 0 else ARCH)
    g = w.writers[0]
    if a.split:
        for i in range(nparts):
            w.writers[i].add_uint16("split.no", i)
            w.writers[i].add_uint16("split.count", nparts)
    A = ARCH + "."
    if a.tokenizer:
        V = add_vocab(g, a.tokenizer, a.template)
    g.add_uint32(A + "block_count", L)
    g.add_uint32(A + "context_length", 65536)
    g.add_uint32(A + "embedding_length", D)
    g.add_uint32(A + "vocab_size", V)
    g.add_uint32(A + "attention.head_count", H)
    g.add_uint32(A + "attention.head_count_kv", 1)
    g.add_uint32(A + "attention.key_length", HD)
    g.add_uint32(A + "attention.value_length", HD)
    g.add_uint32(A + "rope.dimension_count", RD)
    g.add_float32(A + "rope.freq_base", 10000.0)
    g.add_string(A + "rope.scaling.type", "yarn")
    g.add_float32(A + "rope.scaling.factor", 16.0)
    g.add_uint32(A + "rope.scaling.original_context_length", 65536)
    g.add_float32(A + "rope.scaling.yarn_beta_fast", 32.0)
    g.add_float32(A + "rope.scaling.yarn_beta_slow", 1.0)
    g.add_float32(A + "attention.layer_norm_rms_epsilon", 1e-20)
    g.add_uint32(A + "attention.q_lora_rank", QR)
    g.add_uint32(A + "attention.sliding_window", WIN)
    g.add_uint32(A + "expert_count", E)
    g.add_uint32(A + "expert_used_count", K)
    g.add_uint32(A + "expert_feed_forward_length", IE)
    g.add_uint32(A + "expert_shared_count", 1)
    g.add_float32(A + "expert_weights_scale", 1.5)
    g.add_bool(A + "expert_weights_norm", True)
    g.add_uint32(A + "expert_gating_func", 4)
    g.add_key_value(A + "swiglu_clamp_exp", [10.0] * L, VT.ARRAY, VT.FLOAT32)
    g.add_key_value(A + "swiglu_clamp_shexp", [10.0] * L, VT.ARRAY, VT.FLOAT32)
    g.add_uint32(A + "attention.indexer.head_count", IH)
    g.add_uint32(A + "attention.indexer.key_length", IHD)
    g.add_uint32(A + "attention.indexer.top_k", ITOPK)
    g.add_uint32(A + "attention.output_group_count", OG)
    g.add_uint32(A + "attention.output_lora_rank", OR)
    g.add_key_value(A + "attention.compress_ratios", RATIOS, VT.ARRAY, VT.UINT32)
    g.add_float32(A + "attention.compress_rope_freq_base", 160000.0)
    g.add_uint32(A + "hyper_connection.count", 4)
    g.add_uint32(A + "hyper_connection.sinkhorn_iterations", 20)
    g.add_float32(A + "hyper_connection.epsilon", 1e-6)
    g.add_uint32(A + "hash_layer_count", 0)
    g.add_key_value(A + "attention.kv_source_layers", KV_SRC, VT.ARRAY, VT.UINT32)
    g.add_key_value(A + "attention.indexer.source_layers", IDX_SRC, VT.ARRAY, VT.UINT32)
    if CAND >= 0:
        g.add_int32(A + "attention.indexer.candidate_source_layer", CAND)
    g.add_uint32(A + "attention.indexer.candidate_top_k_blocks", 4)
    g.add_uint32(A + "attention.indexer.candidate_block_size", 8)
    # Engram: primes per (layer, n-gram order, head), never reused; absolute offsets into the one table
    seen = set()
    primes = []
    for li in range(len(ENG_LAYERS)):
        for o in range(ENG_N - 1):
            primes += primes_from(211 + 97 * (li * (ENG_N - 1) + o), ENG_HEADS, seen)
    offsets = [int(sum(primes[:i])) for i in range(len(primes))]
    cv = 1500
    token_map = [int(x) for x in rng.integers(0, cv, V)]
    token_map[0] = 0
    mult = [int(x) * 2 + 1 for x in rng.integers(0, (2 ** 63 - 1) // cv // 2, len(ENG_LAYERS) * ENG_N)]
    g.add_key_value(A + "ple.layers", ENG_LAYERS, VT.ARRAY, VT.UINT32)
    g.add_uint32(A + "ple.ngram_size", ENG_N)
    g.add_uint32(A + "ple.heads_per_ngram", ENG_HEADS)
    g.add_uint32(A + "embedding_length_per_layer_input", ENG_HD)
    g.add_key_value(A + "ple.layer_multipliers", mult, VT.ARRAY, VT.UINT64)
    g.add_key_value(A + "ple.head_offsets", offsets, VT.ARRAY, VT.UINT64)
    g.add_key_value(A + "ple.head_vocab_sizes", primes, VT.ARRAY, VT.UINT64)
    g.add_uint32(A + "engram.pad_token_id", 2)
    g.add_key_value(A + "engram.token_map", token_map, VT.ARRAY, VT.UINT32)
    g.add_uint32("tokenizer.ggml.bos_token_id", 0)
    g.add_uint32("tokenizer.ggml.eos_token_id", 1)
    if a.tokenizer:
        g.add_uint32("tokenizer.ggml.padding_token_id", 2)
        g.add_bool("tokenizer.ggml.add_bos_token", True)
    g.add_uint32("general.file_type", 38)  # MOSTLY_MXFP4_MOE (only informative)

    # tensors
    last = nparts - 1
    mat(w, "token_embd.weight", V, D, Q.Q6_K, amp=1.0)
    vec(w, "output_norm.weight", D)
    mat(w, "output.weight", V, D, Q.Q8_0, part=last)
    nrows = int(sum(primes))
    w.put("per_layer_token_embd.weight", blocks(Q.IQ4_NL, nrows, ENG_HD, 0.5), raw=Q.IQ4_NL, part=1 if a.split else 0)
    dense = [Q.Q5_K, Q.Q8_0]
    for l in range(L):
        p = f"blk.{l}."
        part = 0 if l < 3 or not a.split else last
        t0, t1 = dense[l % 2], dense[(l + 1) % 2]
        vec(w, p + "attn_norm.weight", D, part=part)
        vec(w, p + "ffn_norm.weight", D, part=part)
        for hc in ("hc_attn", "hc_ffn"):
            w.put(p + hc + "_fn.weight", (rng.standard_normal((24, 4 * D)) * 0.02).astype(np.float32), part=part)
            w.put(p + hc + "_base.weight", (rng.standard_normal(24) * 0.5).astype(np.float32), part=part)
            w.put(p + hc + "_scale.weight", np.array([0.5, 0.5, 0.5], np.float32), part=part)
        vec(w, p + "attn_q_a_norm.weight", QR, part=part)
        vec(w, p + "attn_kv_a_norm.weight", HD, part=part)
        vec(w, p + "attn_sinks.weight", H, mean=0.0, sd=1.0, part=part)
        mat(w, p + "attn_q_a.weight", QR, D, t0, part)
        mat(w, p + "attn_q_b.weight", H * HD, QR, t1, part)
        mat(w, p + "attn_kv.weight", HD, D, t0, part)
        mat(w, p + "attn_output_a.weight", OG * OR, H * HD // OG, t1, part)
        mat(w, p + "attn_output_b.weight", D, OG * OR, t0, part)
        mat(w, p + "ffn_gate_inp.weight", E, D, Q.F32, part, amp=8.0 / np.sqrt(D))
        vec(w, p + "exp_probs_b.bias", E, mean=0.0, sd=0.05, part=part)
        mat(w, p + "ffn_gate_shexp.weight", IE, D, t0, part)
        mat(w, p + "ffn_up_shexp.weight", IE, D, t1 if l == 1 else t0, part)
        mat(w, p + "ffn_down_shexp.weight", D, IE, t1, part)
        gt, ut, dt = EXPERT_TYPES[l]
        w.put(p + "ffn_gate_exps.weight", np.stack([blocks(gt, IE, D, 2 / np.sqrt(D)) for _ in range(E)]), raw=gt, part=part)
        w.put(p + "ffn_up_exps.weight", np.stack([blocks(ut, IE, D, 2 / np.sqrt(D)) for _ in range(E)]), raw=ut, part=part)
        dpart = 1 if a.split and l == 4 else part  # a layer whose expert tensors lie in two parts
        w.put(p + "ffn_down_exps.weight", np.stack([blocks(dt, D, IE, 2 / np.sqrt(IE)) for _ in range(E)]), raw=dt, part=dpart)
        if l in KV_SRC:
            mat(w, p + "attn_compressor_kv.weight", HD, D, Q.BF16, part)
            if RATIOS[l] > 1:
                mat(w, p + "attn_compressor_gate.weight", HD, D, Q.BF16, part)
            vec(w, p + "attn_compressor_norm.weight", HD, part=part)
            mat(w, p + "indexer.attn_k.weight", IHD, HD, Q.BF16, part)
            vec(w, p + "indexer.k_norm.weight", IHD, part=part)
        if l in IDX_SRC:
            mat(w, p + "indexer.attn_q_b.weight", IH * IHD, QR, Q.Q8_0, part)
            mat(w, p + "indexer.proj.weight", IH, D, Q.BF16, part)
        if l in ENG_LAYERS:
            mat(w, p + "engram_kv.weight", D * 5, (ENG_N - 1) * ENG_HEADS * ENG_HD, t0, part)
            w.put(p + "engram_gate.weight", (1.0 + 0.1 * rng.standard_normal((4, D))).astype(np.float32), part=part)
    for i in range(nparts):
        wr = w.writers[i]
        wr.write_header_to_file()
        wr.write_kv_data_to_file()
        wr.write_tensors_to_file()
        wr.close()
    print("wrote", ", ".join(names))


if __name__ == "__main__":
    main()
