#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero
"""Muse Glimmer 1.5 perception encoder in numpy, for Espetero's vision parity checks.

A transcription of transformers' modeling_muse_glimmer.py (MuseGlimmerVisionModel, MuseGlimmerVisionAdapter,
vision_projection and perception_emb_norm; one image, batch 1), read as a specification and never run:
  * patch rows (temporal, channel, y, x) @ patch_embedding^T, plus the position table sampled bilinearly at
    each patch (grid_sample, align_corners=False, zeros outside: (k + 0.5) * side / n - 0.5 per axis); with
    use_ij_pos_encoding (1.5) the table's rows follow the patch rows, without it (1.0, and transformers'
    code as of this writing) the sample grid is gw x gh laid over the raster order;
  * ln_pre; rows in window order (windows of pos_emb_height patches, row-major, raster inside);
  * 2D RoPE: positions (column + 1, row + 1), inv_freq theta^(-2i / (HD / 2)), angles
    [col * inv, row * inv] repeated twice, rotate_half over the whole head;
  * blocks: x += proj(attn(norm1(x))) with q / k / v biases, softmax at HD^-0.5 inside each window
    (window_attention) or the whole image (full_attention); x += fc2(gelu(fc1(norm2(x)))) (erf GELU);
  * raster order again, ln_post, the 2 x 2 pixel shuffle (block rows (0,0) (0,1) (1,0) (1,1); feature
    d * 4 + k), adapter fc2(gelu(fc1)) + GELU, vision_projection; perception_emb_norm is the weightless
    RMSNorm the decoder's embedding norm applies.
Weights are the checkpoint's bf16 tensors (model.vision_* in the release, vision_* as espetero quantize
writes them), run in float32.

    python3 -I tools/muse_glimmer_vision_ref.py MODEL_DIR --dump DIR [--pass N] [--xy] [--local]
        [--pixels f32|f16|bf16] [--half] [--from-x] [--save OUT.npy] [--against OUT.npy]

reads Espetero's ESPETERO_VIT_DUMP files of pass N (V<N>_grid.txt, V<N>_pixels.f32: the processor's rows;
V<N>_x.f32, V<N>_b<i>.f32, V<N>_out.f32: the tower's rows in its window order) and prints the relative error
and row cosines of each against this forward (the first image of the pass). --local runs each block on
Espetero's input to it (the error a block adds); the tower amplifies its input's rounding in a few rows of a
photo, so compare the accumulated rows with --pixels f16 (as Espetero feeds the patch embedding) and measure
the reference's own sensitivity with --save / --against. Needs numpy.
"""
import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np


class Ckpt:
    def __init__(self, d):
        idx_path = os.path.join(d, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx_path))["weight_map"].values())) if os.path.exists(idx_path) else ["model.safetensors"]
        self.loc, self.maps = {}, {}
        for f in files:
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            self.maps[f] = np.memmap(path, dtype=np.uint8, mode="r")
            for k, v in h.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.loc[k] = (f, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])

    def has(self, name):
        return name in self.loc

    def get(self, name):
        f, a, b, dt, shape = self.loc[name]
        buf = self.maps[f][a:b]
        if dt == "BF16":
            x = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            x = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            x = np.frombuffer(buf, dtype=np.float32).copy()
        else:
            raise SystemExit(f"{name}: unexpected dtype {dt}")
        return x.reshape(shape)


def erf(x):  # Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), in float64
    x = x.astype(np.float64)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):  # erf GELU
    return (0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def layernorm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def pos_taps(gh, gw, side, ij):
    lh, lw = (gh, gw) if ij else (gw, gh)

    def axis(n):
        g = (np.arange(n, dtype=np.float32) + np.float32(0.5)) * np.float32(side / n) - np.float32(0.5)
        f = np.floor(g)
        return f.astype(np.int64), (g - f).astype(np.float32)

    hl, hf = axis(lh)
    wl, wf = axis(lw)
    sq = np.arange(gh * gw)
    a, b = (sq // gw, sq % gw) if ij else (sq // gh, sq % gh)
    y0, x0, dh, dw = hl[a], wl[b], hf[a], wf[b]
    idx, wts = [], []
    for yy, xx, w in ((y0, x0, (1 - dh) * (1 - dw)), (y0, x0 + 1, (1 - dh) * dw), (y0 + 1, x0, dh * (1 - dw)), (y0 + 1, x0 + 1, dh * dw)):
        ok = (yy >= 0) & (yy < side) & (xx >= 0) & (xx < side)
        idx.append(np.clip(yy, 0, side - 1) * side + np.clip(xx, 0, side - 1))
        wts.append(np.where(ok, w, np.float32(0)).astype(np.float32))
    return np.stack(idx, 1), np.stack(wts, 1)


def hf_windows(gh, gw, ws):  # raster index of each row in window order, and the windows' row counts
    order, lens = [], []
    for wy in range(0, gh, ws):
        for wx in range(0, gw, ws):
            rows = [i * gw + j for i in range(wy, min(wy + ws, gh)) for j in range(wx, min(wx + ws, gw))]
            order += rows
            lens.append(len(rows))
    return np.asarray(order), lens


def engine_rows(gh, gw, ws):  # Espetero's window order (vision.h prepare_images_muse): blocks inside windows
    order, dst = [], []
    for wy in range(0, gh, ws):
        for wx in range(0, gw, ws):
            for bh in range(wy, min(wy + ws, gh), 2):
                for bw in range(wx, min(wx + ws, gw), 2):
                    dst.append((bh // 2) * (gw // 2) + bw // 2)
                    order += [(bh + mh) * gw + bw + mw for mh in (0, 1) for mw in (0, 1)]
    return np.asarray(order), np.asarray(dst)


def report(tag, got, ref):
    err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30)
    cos = (got * ref).sum(-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-30)
    print(f"{tag:>8}: max |diff| / max |ref| {err:.3e}, row cosine worst {cos.min():.7f} median {np.median(cos):.7f}, "
          f"|ref| max {np.abs(ref).max():.4g}")
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--dump", required=True, help="ESPETERO_VIT_DUMP directory")
    ap.add_argument("--pass", dest="pass_", type=int, default=1)
    ap.add_argument("--xy", action="store_true", help="sample the position table as use_ij_pos_encoding false does")
    ap.add_argument("--local", action="store_true", help="run each block on Espetero's input to it (its dump of the "
                    "block before): the error each block adds, not the accumulated one")
    ap.add_argument("--half", action="store_true", help="round the matmul inputs to float16 as Espetero stores them "
                    "(the norms' outputs, the attention output, the MLP activation): how much the tower itself "
                    "amplifies that rounding")
    ap.add_argument("--from-x", action="store_true", help="start the blocks from Espetero's input to block 0 (its "
                    "x dump) and run the rest as the reference: separates the embedding's share of the error")
    ap.add_argument("--pixels", choices=("f32", "f16", "bf16"), default="f32",
                    help="round the pixel values first: f16 as Espetero feeds them to the patch embedding, bf16 as "
                    "transformers does when the model runs in bfloat16")
    ap.add_argument("--save", help="write the reference's output rows (raster order of the merged tokens) to this .npy")
    ap.add_argument("--against", help="also compare with output rows saved by --save (another reference run)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    vc = cfg["vision_config"]
    ck = Ckpt(a.model)
    pre = "model." if ck.has("model.vision_tower.ln_pre.weight") else ""
    vt = pre + "vision_tower."
    D, H = vc["hidden_size"], vc["num_attention_heads"]
    HD, side, eps = D // H, vc["pos_emb_height"], vc.get("layer_norm_eps", 1e-5)
    theta = (vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)
    ij = bool(vc.get("use_ij_pos_encoding", False)) and not a.xy
    V = f"V{a.pass_}_"
    line = open(os.path.join(a.dump, V + "grid.txt")).readline().split()
    p0, P, gt, gh, gw = (int(x) for x in line)
    pd = 3 * vc["patch_temporal"] * vc["patch_size"] ** 2
    pix = np.fromfile(os.path.join(a.dump, V + "pixels.f32"), dtype=np.float32)[: P * pd].reshape(P, pd)
    if a.pixels == "f16":
        pix = pix.astype(np.float16).astype(np.float32)
    elif a.pixels == "bf16":  # round to nearest even on the upper 16 bits
        u = pix.view(np.uint32).astype(np.uint64)
        pix = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
    print(f"image {gh} x {gw} patches ({P} rows), {'ij' if ij else 'xy'} position grid", file=sys.stderr)
    t0 = time.time()
    hr = (lambda z: z.astype(np.float16).astype(np.float32)) if a.half else (lambda z: z)
    x = pix @ ck.get(vt + "patch_embedder.patch_embedding.weight").T
    idx, wts = pos_taps(gh, gw, side, ij)
    tab = ck.get(vt + "patch_embedder.position_embedding_table.weight")
    x = x + (tab[idx] * wts[:, :, None]).sum(1)
    x = layernorm(x, ck.get(vt + "ln_pre.weight"), ck.get(vt + "ln_pre.bias"), eps)
    worder, wlens = hf_windows(gh, gw, side)
    eorder, edst = engine_rows(gh, gw, side)
    inv = theta ** (-np.arange(0, HD // 2, 2, dtype=np.float64) / (HD // 2))
    rows, cols = np.divmod(np.arange(gh * gw), gw)
    fr = np.concatenate([np.outer(cols + 1, inv), np.outer(rows + 1, inv)], axis=-1)
    emb = np.concatenate([fr, fr], axis=-1)
    cos, sin = np.cos(emb).astype(np.float32)[:, None, :], np.sin(emb).astype(np.float32)[:, None, :]

    def load(tag):  # Espetero's rows of a dump, in raster order (None when absent)
        f = os.path.join(a.dump, V + tag + ".f32")
        if not os.path.exists(f):
            return None
        got = np.fromfile(f, dtype=np.float32)[: P * D].reshape(P, D)
        rast = np.empty_like(got)
        rast[eorder] = got
        return rast

    def cmp(tag, xr):  # xr in raster order
        got = load(tag)
        if got is not None:
            report(tag, got, xr)

    cmp("x", x)
    if a.from_x:
        x = load("x")
    xw = x[worder]
    cw, sw = cos[worder], sin[worder]
    bounds_w = np.cumsum([0] + wlens)
    for l, kind in enumerate(vc["layer_types"]):
        p = f"{vt}layers.{l}."
        if a.local:
            prev = load("x" if l == 0 else f"b{l - 1}")
            if prev is None:
                sys.exit(f"--local: no dump of the input to block {l}")
            xw = prev[worder]
        y = hr(layernorm(xw, ck.get(p + "norm1.weight"), ck.get(p + "norm1.bias"), eps))
        q = (y @ ck.get(p + "attn.q_proj.weight").T + ck.get(p + "attn.q_proj.bias")).reshape(P, H, HD)
        k = (y @ ck.get(p + "attn.k_proj.weight").T + ck.get(p + "attn.k_proj.bias")).reshape(P, H, HD)
        v = (y @ ck.get(p + "attn.v_proj.weight").T + ck.get(p + "attn.v_proj.bias")).reshape(P, H, HD)
        q = q * cw + rotate_half(q) * sw
        k = k * cw + rotate_half(k) * sw
        o = np.empty_like(q)
        bounds = bounds_w if kind == "window_attention" else np.asarray([0, P])
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            qs, ks, vs = q[s:e].transpose(1, 0, 2), k[s:e].transpose(1, 0, 2), v[s:e].transpose(1, 0, 2)
            sc = (qs @ ks.transpose(0, 2, 1)) * (HD ** -0.5)
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            o[s:e] = (sc @ vs).transpose(1, 0, 2)
        xw = xw + hr(o.reshape(P, D)) @ ck.get(p + "attn.proj.weight").T + ck.get(p + "attn.proj.bias")
        y = hr(layernorm(xw, ck.get(p + "norm2.weight"), ck.get(p + "norm2.bias"), eps))
        hmid = hr(gelu(y @ ck.get(p + "mlp.fc1.weight").T + ck.get(p + "mlp.fc1.bias")))
        xw = xw + hmid @ ck.get(p + "mlp.fc2.weight").T + ck.get(p + "mlp.fc2.bias")
        xr = np.empty_like(xw)
        xr[worder] = xw
        cmp(f"b{l}", xr)
        print(f"[ref] block {l} ({kind}): |x| max {np.abs(xw).max():.4g} ({time.time() - t0:.1f} s)", file=sys.stderr, flush=True)
    x = np.empty_like(xw)
    x[worder] = xw
    x = layernorm(x, ck.get(vt + "ln_post.weight"), ck.get(vt + "ln_post.bias"), eps)
    sh = np.arange(gh * gw).reshape(gh // 2, 2, gw // 2, 2).transpose(0, 2, 1, 3).reshape(-1)
    xs = x[sh].reshape(-1, 4, D).transpose(0, 2, 1).reshape(-1, 4 * D)
    h = gelu(xs @ ck.get(pre + "vision_adapter.fc1.weight").T)
    h = gelu(h @ ck.get(pre + "vision_adapter.fc2.weight").T)
    out = h @ ck.get(pre + "vision_projection.weight").T
    if a.save:
        np.save(a.save, out)
    if a.against:
        other = np.load(a.against)
        report("vs-saved", out, other)
        c = (out * other).sum(-1) / (np.linalg.norm(out, axis=-1) * np.linalg.norm(other, axis=-1) + 1e-30)
        print(f"          rows under cosine 0.999: {(c < 0.999).sum()}, under 0.99: {(c < 0.99).sum()} of {len(c)}")
    f = os.path.join(a.dump, V + "out.f32")
    if os.path.exists(f):
        got = np.fromfile(f, dtype=np.float32).reshape(P // 4, -1)
        rast = np.empty_like(got)
        rast[edst] = got
        report("out", rast, out)
        c = (rast * out).sum(-1) / (np.linalg.norm(rast, axis=-1) * np.linalg.norm(out, axis=-1) + 1e-30)
        print(f"          rows under cosine 0.999: {(c < 0.999).sum()}, under 0.99: {(c < 0.99).sum()} of {len(c)}")
        nr = lambda z: z / np.sqrt((z.astype(np.float64) ** 2).mean(-1, keepdims=True) + cfg["text_config"].get("rms_norm_eps", 1e-5))
        report("normed", nr(rast), nr(out))


if __name__ == "__main__":
    main()
