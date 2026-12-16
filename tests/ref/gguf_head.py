#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""A GGUF's LM head (output.weight, or token_embd.weight when tied) dequantized exactly in fp32 by gguf-py, written
as OUT/lm_head.safetensors (lm_head.weight F32 [V, D]): the head tools/lingsante_kld_score.py applies to an
Espetero hidden-state dump of that GGUF (tests/qwen4_gguf_kld.sh), as tools/qwen4_rival.py's stores hold.

  python3 tests/ref/gguf_head.py MODEL.gguf OUT_DIR --gguf-py GGUF_PY_DIR"""
import argparse
import json
import os
import struct
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--gguf-py", default=None)
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(a.model, "r")
    t = {x.name: x for x in r.tensors}
    w = t.get("output.weight") or t["token_embd.weight"]
    V, D = int(w.shape[1]), int(w.shape[0])
    raw = np.asarray(w.data).reshape(V, -1)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "lm_head.safetensors")
    head = json.dumps({"lm_head.weight": {"dtype": "F32", "shape": [V, D], "data_offsets": [0, V * D * 4]},
                       "__metadata__": {"source": os.path.abspath(a.model), "tensor": w.name,
                                        "type": w.tensor_type.name}}).encode()
    head += b" " * (-len(head) % 8)
    with open(path + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for i in range(0, V, 8192):
            f.write(np.ascontiguousarray(dequantize(raw[i:i + 8192], w.tensor_type), np.float32).reshape(-1, D).tobytes())
    os.replace(path + ".part", path)
    print(f"{w.name} {w.tensor_type.name} [{V}, {D}] -> {path}")


if __name__ == "__main__":
    main()
