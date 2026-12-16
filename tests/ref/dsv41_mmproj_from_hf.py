#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""A deepseek41v mmproj from a DeepSeek-V4.1 safetensors checkpoint, numpy only, with the names, layout and types of
llama.cpp b13263's converter (conversion/deepseek41.py DeepseekV41VisionModel over conversion/deepseek.py
DeepseekV4FlashVisionModel: the patch embedding as a [VD, 3, p, p] conv, the fused SwiGLU w1 split into gate | up,
aligner.w1 / w2 -> mm.1 / mm.2, the sentinel rows under v.*): matrices BF16 as stored, vectors F32. For the vision
parity check of Espetero's GGUF path against its safetensors path (docs/deepseek_v41.md §10):

    GGUF_PY=~/llama.cpp/gguf-py python3 -I tests/ref/dsv41_mmproj_from_hf.py MODEL_DIR OUT.gguf
"""
import json
import os
import struct
import sys

import numpy as np

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
import gguf  # noqa: E402


def tensors(d):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    want = sorted(n for n in idx if n.startswith(("vision.", "aligner.", "image_")))
    out = {}
    for f in sorted({idx[n] for n in want}):
        path = os.path.join(d, f)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for k, v in h.items():
            if k in want:
                a, b = v["data_offsets"]
                out[k] = (np.asarray(mm[8 + n + a: 8 + n + b]), v["dtype"], v["shape"])
    return out


def main():
    d, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(d, "config.json")))
    vc = cfg["vision_config"]
    T = tensors(d)
    w = gguf.GGUFWriter(out, "clip")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "deepseek41v")
    w.add_uint32("clip.vision.block_count", vc["num_hidden_layers"])
    w.add_uint32("clip.vision.embedding_length", vc["hidden_size"])
    w.add_uint32("clip.vision.feed_forward_length", vc["intermediate_size"])
    w.add_uint32("clip.vision.attention.head_count", vc["num_attention_heads"])
    w.add_uint32("clip.vision.patch_size", vc["patch_size"])
    w.add_uint32("clip.vision.image_size", vc["patch_size"] * vc["downsample_ratio"] * 16)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_bool("clip.use_silu", True)
    w.add_uint32("clip.vision.projector.scale_factor", vc["downsample_ratio"])
    w.add_uint32("clip.vision.image_min_pixels", vc["min_pixels"])
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])

    def put(name, raw, dtype, shape):
        if dtype == "BF16" and len(shape) >= 2:
            w.add_tensor(name, raw.view(np.uint16).reshape(shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            f = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else raw.view(np.float32)
            w.add_tensor(name, f.reshape(shape).astype(np.float32))

    p = vc["patch_size"]
    for k in sorted(T):
        raw, dt, shape = T[k]
        if k == "vision.patch_embed.proj.weight":
            put("v.patch_embd.weight", raw, dt, [shape[0], 3, p, p])
        elif k == "vision.patch_embed.proj.bias":
            put("v.patch_embd.bias", raw, dt, shape)
        elif k.startswith("vision.blocks."):
            b, rest = k.split(".")[2], ".".join(k.split(".")[3:])
            m = {"norm1.weight": "ln1.weight", "norm2.weight": "ln2.weight", "attn.wqkv.weight": "attn_qkv.weight",
                 "attn.wqkv.bias": "attn_qkv.bias", "attn.wo.weight": "attn_out.weight", "attn.wo.bias": "attn_out.bias",
                 "mlp.w2.weight": "ffn_down.weight"}
            if rest == "mlp.w1.weight":  # fused SwiGLU: gate rows, then up rows
                half = shape[0] // 2
                rows = raw.view(np.uint16).reshape(shape)
                w.add_tensor(f"v.blk.{b}.ffn_gate.weight", rows[:half], raw_dtype=gguf.GGMLQuantizationType.BF16)
                w.add_tensor(f"v.blk.{b}.ffn_up.weight", rows[half:], raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                put(f"v.blk.{b}.{m[rest]}", raw, dt, shape)
        elif k == "vision.norm.weight":
            put("v.post_ln.weight", raw, dt, shape)
        elif k.startswith("aligner.w"):
            put("mm." + k[len("aligner.w"):], raw, dt, shape)
        elif k == "image_newline":
            put("v.image_newline", raw, dt, shape)
        elif k == "image_start":
            put("v.token_embd.img_start", raw, dt, shape)
        elif k == "image_end":
            put("v.token_embd.img_end", raw, dt, shape)
        else:
            raise ValueError(k)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", out, len(T), "source tensors")


if __name__ == "__main__":
    main()
