#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""A tiny random Muse Glimmer 1.5 checkpoint (BF16, transformers' names) with the release's attention
geometry (32 query heads of 128, 2 KV heads, three sliding layers then a NoPE global one), for the
parity checks of docs/muse_glimmer.md 4 against tools/muse_glimmer_ref.py.

    python3 -I tools/dev/muse_glimmer_tiny.py OUT_DIR --tokenizer RELEASE_DIR [--layers 8] [--window 32]
        [--hidden 256] [--inter 512] [--seed 0]

The tokenizer files (tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json)
are copied from RELEASE_DIR; the vocabulary is the release's.
"""
import argparse
import json
import os
import shutil
import struct

import numpy as np


def bf16(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path, tensors):
    header, off, blobs = {}, 0, []
    for k in sorted(tensors):
        b = bf16(tensors[k]).tobytes()
        header[k] = {"dtype": "BF16", "shape": list(tensors[k].shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--inter", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    D, I, L, H, Hkv, HD, V = a.hidden, a.inter, a.layers, 32, 2, 128, 202048
    theta = 500000.0
    types = ["full_attention" if (L - 1 - i) % 4 == 0 else "sliding_attention" for i in range(L)]
    tc = {"model_type": "muse_glimmer_text", "hidden_size": D, "intermediate_size": I, "num_hidden_layers": L,
          "num_attention_heads": H, "num_key_value_heads": Hkv, "head_dim": HD, "hidden_activation": "silu",
          "vocab_size": V, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
          "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0, "sliding_window": a.window,
          "rope_parameters": {"rope_theta": theta, "rope_type": "default"}, "layer_types": types,
          "layer_rope_theta": [theta if t == "sliding_attention" else 0 for t in types], "attention_bias": False,
          "tie_word_embeddings": False, "bos_token_id": 200000, "eos_token_id": 200001, "pad_token_id": 200018,
          "max_position_embeddings": 1048576}
    cfg = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer", "dtype": "bfloat16",
           "image_token_id": 200092, "video_token_id": 200091, "text_config": tc}
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(a.tokenizer, f)):
            shutil.copy(os.path.join(a.tokenizer, f), os.path.join(a.out, f))

    def mat(o, i, s=1.0):
        return (rng.standard_normal((o, i), dtype=np.float32) * (s / np.sqrt(i))).astype(np.float32)

    def norm(s=0.2):
        return (rng.standard_normal(D, dtype=np.float32) * s).astype(np.float32)

    t = {}
    pre = "model.language_model."
    t[pre + "embed_tokens.weight"] = rng.standard_normal((V, D), dtype=np.float32) * 0.05
    t[pre + "norm.weight"] = 1.0 + norm(0.1)
    t["lm_head.weight"] = mat(V, D, 2.0)
    for l in range(L):
        p = f"{pre}layers.{l}."
        t[p + "self_attn.q_proj.weight"] = mat(H * HD, D)
        t[p + "self_attn.k_proj.weight"] = mat(Hkv * HD, D)
        t[p + "self_attn.v_proj.weight"] = mat(Hkv * HD, D)
        t[p + "self_attn.gate_proj.weight"] = mat(H * HD, D)
        t[p + "self_attn.o_proj.weight"] = mat(D, H * HD)
        t[p + "mlp.gate_proj.weight"] = mat(I, D)
        t[p + "mlp.up_proj.weight"] = mat(I, D)
        t[p + "mlp.down_proj.weight"] = mat(D, I)
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            t[p + n + ".weight"] = norm()
    write_safetensors(os.path.join(a.out, "model.safetensors"), t)
    print(f"wrote {a.out}: {L} layers, D {D}, I {I}, window {a.window}")


if __name__ == "__main__":
    main()
