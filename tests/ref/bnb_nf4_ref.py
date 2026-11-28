#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Reference data for tests/bnb_nf4_test.mm: one bitsandbytes NF4 matrix cut
from a real checkpoint with HTTP range reads (no full download), written as a
one-matrix Hugging Face directory (config.json, model.safetensors), plus its
weights dequantized here with numpy the way bitsandbytes dequantize_4bit does
(double-quantized absmax: nested_quant_map[code] * nested_absmax[block / 256]
+ nested_offset; weight = quant_map[nibble] * absmax[block], the first weight
of a byte in its high nibble).

    python3 tests/ref/bnb_nf4_ref.py OUT_DIR [--repo unsloth/Qwen3.8-27B-unsloth-bnb-4bit]
        [--tensor model.language_model.layers.3.self_attn.k_proj.weight]

OUT_DIR gets config.json, model.safetensors and ref.f32 (rows x cols float32).
"""
import argparse
import json
import os
import struct
import urllib.request

import numpy as np


def get(url, start=None, end=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"} if start is not None else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="unsloth/Qwen3.8-27B-unsloth-bnb-4bit")
    ap.add_argument("--file", default="model.safetensors")
    ap.add_argument("--tensor", default="model.language_model.layers.3.self_attn.k_proj.weight")
    a = ap.parse_args()
    base = f"https://huggingface.co/{a.repo}/resolve/main/"
    url = base + a.file
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    hdr = json.loads(get(url, 8, 8 + n - 1))
    data0 = 8 + n
    parts = [k for k in hdr if k == a.tensor or k.startswith(a.tensor + ".")]
    raw = {}
    for k in parts:
        s, e = hdr[k]["data_offsets"]
        raw[k] = get(url, data0 + s, data0 + e - 1)
    os.makedirs(a.out, exist_ok=True)
    # a one-matrix safetensors file with the same tensors
    meta, blobs, off = {}, [], 0
    for k in sorted(parts):
        meta[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + len(raw[k])]}
        blobs.append(raw[k])
        off += len(raw[k])
    h = json.dumps(meta).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(a.out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    with open(os.path.join(a.out, "config.json"), "wb") as f:
        f.write(get(base + "config.json"))
    # numpy dequantization
    st = json.loads(raw[a.tensor + ".quant_state.bitsandbytes__nf4"])
    rows, cols = st["shape"]
    codes = np.frombuffer(raw[a.tensor], np.uint8)
    qmap = np.frombuffer(raw[a.tensor + ".quant_map"], np.float32)
    if a.tensor + ".nested_absmax" in raw:
        am = np.frombuffer(raw[a.tensor + ".absmax"], np.uint8)
        nab = np.frombuffer(raw[a.tensor + ".nested_absmax"], np.float32)
        nqm = np.frombuffer(raw[a.tensor + ".nested_quant_map"], np.float32)
        nb = st.get("nested_blocksize", 256)
        absmax = (nqm[am] * np.repeat(nab, nb)[: am.size]).astype(np.float32) + np.float32(st["nested_offset"])
    else:
        absmax = np.frombuffer(raw[a.tensor + ".absmax"], np.float32)
    nib = np.empty(codes.size * 2, np.uint8)
    nib[0::2] = codes >> 4
    nib[1::2] = codes & 0xF
    w = (qmap[nib] * np.repeat(absmax, st["blocksize"])).astype(np.float32).reshape(rows, cols)
    w.tofile(os.path.join(a.out, "ref.f32"))
    # A LoRA adapter for the same matrix as PEFT writes it (r 8, alpha 16, bf16-free fp32 tensors),
    # and the merged matrix W + alpha / r B A (lora.h).
    rng = np.random.default_rng(20261126)
    r, alpha = 8, 16
    A = (rng.standard_normal((r, cols)) * 0.01).astype(np.float32)
    B = (rng.standard_normal((rows, r)) * 0.01).astype(np.float32)
    ld = os.path.join(a.out, "lora")
    os.makedirs(ld, exist_ok=True)
    mod = "base_model.model." + a.tensor[: -len(".weight")]
    tens = {mod + ".lora_A.weight": A, mod + ".lora_B.weight": B}
    meta, blobs, off = {}, [], 0
    for k, v in tens.items():
        b = v.tobytes()
        meta[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(meta).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(ld, "adapter_model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    with open(os.path.join(ld, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "target_modules": ["k_proj"], "use_rslora": False,
                   "use_dora": False}, f)
    (w + np.float32(alpha / r) * (B @ A)).astype(np.float32).tofile(os.path.join(ld, "ref.f32"))
    print(f"{a.tensor}: {rows} x {cols}, max |w| {np.abs(w).max():.4g}, {sum(len(v) for v in raw.values()) / 1e6:.1f} MB read")


if __name__ == "__main__":
    main()
