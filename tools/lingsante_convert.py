#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""LingSante-3.1-air-VL (bailing_moe_v3_vl): BF16 checkpoint -> MLX affine files for Espetero.

Reads the safetensors shards directly (no transformers, no repository code) and writes MLX's
layout (docs/lingsante.md 3):
  * routed experts stacked per layer as mlp.switch_mlp.{gate,up,down}_proj [E, out, in], affine
    --expert-bits (default 4), group --group (64);
  * the other projections (KDA q/k/v/f/g/o, MLA q / kv_a / dense, dense MLPs, shared experts,
    embeddings, lm_head) affine --bits (default 8), listed as overrides in config["quantization"];
  * kept as stored (bf16 / fp32): norms, convolutions, A_log, dt_bias, the router and its expert_bias,
    MLA kv_b_proj (absorbed at load) and g_proj, KDA b_proj, the vision tower and linear_proj.
Quantization is mlx.core.quantize on the CPU stream. The tokenizer, template and processor files are
copied as data (no .py file is run).

    python3 tools/lingsante_convert.py SNAPSHOT_DIR OUT_DIR [--expert-bits 4] [--bits 8] [--group 64]
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
import time

import numpy as np


def read_index(d):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    loc = {}
    for f in sorted(set(idx.values())):
        path = os.path.join(d, f)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                loc[k] = (path, 8 + n + a, b - a, v["dtype"], v["shape"])
    return loc


class Reader:
    def __init__(self, d):
        self.loc = read_index(d)
        self.maps = {}

    def raw(self, name):
        # pread, not a memory map: mapped shard pages count in the process footprint (peak 118 GB on studio,
        # gputurn #3702); read copies are freed with the arrays
        path, off, nb, dt, shape = self.loc[name]
        if path not in self.maps:
            self.maps[path] = os.open(path, os.O_RDONLY)
        return np.frombuffer(os.pread(self.maps[path], nb, off), np.uint8), dt, shape


KEEP = [  # names kept as stored
    r"norm\.weight$", r"layernorm\.weight$", r"_conv1d\.weight$", r"\.A_log$", r"\.dt_bias$",
    r"mlp\.gate\.weight$", r"mlp\.gate\.expert_bias$", r"attention\.kv_b_proj\.weight$", r"attention\.b_proj\.weight$",
    r"^model\.visual\.", r"^linear_proj\.",
]
EXPERT = re.compile(r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--expert-bits", type=int, default=4)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--shard-gb", type=float, default=5.0)
    a = ap.parse_args()
    import mlx.core as mx
    mx.set_default_device(mx.cpu)

    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tc = cfg.get("text_config", cfg)
    if cfg.get("model_type") != "bailing_moe_v3_vl":
        sys.exit(f"model_type {cfg.get('model_type')}: bailing_moe_v3_vl expected")
    if os.path.exists(a.out) and os.listdir(a.out):
        sys.exit(f"{a.out}: not empty")
    os.makedirs(a.out, exist_ok=True)
    rd = Reader(a.src)
    names = sorted(rd.loc)
    E = tc["num_experts"]

    def arr(name):
        b, dt, shape = rd.raw(name)
        if dt == "BF16":
            return mx.array(np.asarray(b).view(np.uint16).reshape(shape)).view(mx.bfloat16)
        if dt == "F32":
            return mx.array(np.asarray(b).view(np.float32).reshape(shape))
        if dt == "F16":
            return mx.array(np.asarray(b).view(np.float16).reshape(shape))
        raise ValueError(f"{name}: dtype {dt}")

    quant = {"group_size": a.group, "bits": a.expert_bits}
    shard, shard_bytes, n_shard, weight_map = {}, 0, 0, {}
    limit = int(a.shard_gb * 1e9)

    def flush():
        nonlocal shard, shard_bytes, n_shard
        if not shard:
            return
        n_shard += 1
        f = f"model-{n_shard:05d}.safetensors"
        mx.save_safetensors(os.path.join(a.out, f), shard, metadata={"format": "mlx"})
        for k in shard:
            weight_map[k] = f
        shard, shard_bytes = {}, 0

    def put(k, v):
        nonlocal shard_bytes
        mx.eval(v)
        shard[k] = v
        shard_bytes += v.nbytes
        if shard_bytes >= limit:
            flush()

    def qput(prefix, w, bits):
        if w.shape[-1] % a.group:
            raise ValueError(f"{prefix}: in-dim {w.shape[-1]} not a multiple of the group {a.group}")
        lead = w.shape[:-1]
        q, s, b = mx.quantize(w.reshape(-1, w.shape[-1]), group_size=a.group, bits=bits)
        put(prefix + ".weight", q.reshape(*lead, -1))
        put(prefix + ".scales", s.reshape(*lead, -1))
        put(prefix + ".biases", b.reshape(*lead, -1))

    t0 = time.time()
    experts = {}  # layer mlp prefix -> {proj: [names by expert]}
    for k in names:
        m = EXPERT.match(k)
        if m:
            experts.setdefault(m.group(1), {}).setdefault(m.group(3), {})[int(m.group(2))] = k
    for k in names:
        if EXPERT.match(k):
            continue
        if any(re.search(p, k) for p in KEEP) or not k.endswith(".weight") or len(rd.loc[k][4]) != 2:
            put(k, arr(k))
        else:
            qput(k[:-len(".weight")], arr(k), a.bits)
            quant[k[:-len(".weight")]] = {"group_size": a.group, "bits": a.bits}
    print(f"non-expert tensors: {time.time() - t0:.0f} s", file=sys.stderr)
    for mp in sorted(experts, key=lambda s: int(s.split(".")[2])):
        t1 = time.time()
        for proj in ("gate", "up", "down"):
            by = experts[mp][proj]
            if sorted(by) != list(range(E)):
                sys.exit(f"{mp} {proj}: experts {len(by)} of {E}")
            w = mx.stack([arr(by[e]) for e in range(E)])
            qput(f"{mp}.switch_mlp.{proj}_proj", w, a.expert_bits)
            del w
        print(f"{mp}: {time.time() - t1:.0f} s", file=sys.stderr)
    flush()
    total = sum(os.path.getsize(os.path.join(a.out, f)) for f in set(weight_map.values()))
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    cfg["quantization"] = quant
    cfg["quantization_config"] = quant
    cfg["espetero_convert"] = {"tool": "tools/lingsante_convert.py", "expert_bits": a.expert_bits, "bits": a.bits,
                               "group_size": a.group, "source": os.path.abspath(a.src)}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in sorted(os.listdir(a.src)):  # data files only
        if f.endswith((".json", ".jinja", ".txt", ".model")) and f not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(os.path.join(a.src, f), os.path.join(a.out, f))
    print(f"done: {n_shard} shards, {total / 1e9:.2f} GB, {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
