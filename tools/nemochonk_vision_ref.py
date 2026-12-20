#!/usr/bin/env python3
"""NumPy reference of NemoChonk's vision tower (Pixtral architecture with a patch merger, docs/nemochonk.md):

  nemochonk_vision_ref.py MODEL_DIR IMAGE OUT_DIR [--pixels FILE]

The image goes through mistral_common's ImageEncoder (OpenCV INTER_AREA resize to a grid of 28-pixel cells, sides
at most max_image_size, CLIP normalization) unless --pixels gives the patch rows ([N][3 * 14 * 14] float32, raster
order, columns (channel, y, x)) with OUT_DIR/grid.i32 (patch rows, patch columns) beside them. The tower, in
float32 from the bf16 weights:

  patch_conv (14 x 14, stride 14, no bias) -> ln_pre (RMSNorm) -> 30 x [x + wo(attn(rope2d(wq, wk), wv)(norm(x)));
  x + w2(silu(w1 h) * w3 h) with h = norm(x)] -> pre_mm_projector_norm -> patch merger (2 x 2 unfold, channel
  major, raster blocks; merging_layer) -> vision_language_adapter (w_in, tanh GELU, w_out)

Attention: 16 heads of 128, bidirectional over the image, softmax scale 1 / sqrt(128); the 2D rotary on interleaved
pairs (2k, 2k + 1) as complex numbers: pairs 0..31 turn by the patch row times theta^(-4k / 128), pairs 32..63 by
the patch column times theta^(-(4(k - 32) + 2) / 128) (vLLM / mistral-inference precompute_freqs_cis_2d).
Writes pixels.f32, grid.i32, tokens.i32 (the image's token run) and emb.f32 ([tokens of [IMG]][3072]).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nemochonk_ref import Ckpt, rmsnorm  # noqa: E402


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--pixels")
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (development)")
    ap.add_argument("--stats", action="store_true", help="per layer: max |x|, |attention out|, |SwiGLU out|")
    ap.add_argument("--dump", action="store_true", help="each layer's output rows to OUT/v<layer>.f32")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = json.load(open(os.path.join(a.model, "params.json")))
    vc = p["vision_encoder"]
    P, D, H, M = vc["patch_size"], vc["hidden_size"], vc["num_attention_heads"], vc["spatial_merge_size"]
    HD = D // H
    eps = 1e-5
    if a.pixels:
        gh, gw = np.fromfile(os.path.join(a.out, "grid.i32"), dtype=np.int32)[:2]
        rows = np.fromfile(a.pixels, dtype=np.float32).reshape(gh * gw, 3 * P * P)
        toks = None
    else:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.protocol.instruct.chunk import ImageChunk
        from PIL import Image

        mt = MistralTokenizer.from_file(os.path.join(a.model, "tekken.json"))
        enc = mt.instruct_tokenizer.image_encoder
        img = Image.open(a.image)
        r = enc(ImageChunk(image=img))
        im = r.image.astype(np.float32)  # (3, H, W)
        gh, gw = im.shape[1] // P, im.shape[2] // P
        rows = im.reshape(3, gh, P, gw, P).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 3 * P * P)
        toks = np.array(r.tokens, dtype=np.int32)
        toks.tofile(os.path.join(a.out, "tokens.i32"))
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    rows.tofile(os.path.join(a.out, "pixels.f32"))
    np.array([gh, gw], dtype=np.int32).tofile(os.path.join(a.out, "grid.i32"))
    print(f"grid {gh} x {gw} patches, {gh * gw // (M * M)} image tokens", file=sys.stderr)
    ck = Ckpt(a.model)
    g = lambda n: ck.get(n)  # noqa: E731
    conv = g("vision_encoder.patch_conv.weight").reshape(D, 3 * P * P)
    x = rows @ conv.T
    x = rmsnorm(x, g("vision_encoder.ln_pre.weight"), eps)
    # 2D rotary angles per patch, per pair
    theta = vc.get("rope_theta", 10000.0)
    freqs = 1.0 / (theta ** (np.arange(0, HD, 2, dtype=np.float64) / HD))  # 64
    ii, jj = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    ang = np.concatenate([np.outer(ii, freqs[::2]), np.outer(jj, freqs[1::2])], axis=1).astype(np.float32)  # [N][64]
    cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rope(t):  # t [N][H][HD], pairs (2k, 2k+1)
        a0, a1 = t[..., 0::2], t[..., 1::2]
        out = np.empty_like(t)
        out[..., 0::2] = a0 * cs - a1 * sn
        out[..., 1::2] = a0 * sn + a1 * cs
        return out

    N = x.shape[0]
    L = a.layers or vc["num_hidden_layers"]
    for layer in range(L):
        pre = f"vision_encoder.transformer.layers.{layer}."
        h = rmsnorm(x, g(pre + "attention_norm.weight"), eps)
        q = (h @ g(pre + "attention.wq.weight").T).reshape(N, H, HD)
        k = (h @ g(pre + "attention.wk.weight").T).reshape(N, H, HD)
        v = (h @ g(pre + "attention.wv.weight").T).reshape(N, H, HD)
        q, k = rope(q), rope(k)
        o = np.empty((N, H, HD), dtype=np.float32)
        for hh in range(H):
            s = (q[:, hh] @ k[:, hh].T) / np.sqrt(HD)
            s = np.exp(s - s.max(-1, keepdims=True))
            o[:, hh] = (s / s.sum(-1, keepdims=True)) @ v[:, hh]
        x = x + o.reshape(N, D) @ g(pre + "attention.wo.weight").T
        h = rmsnorm(x, g(pre + "ffn_norm.weight"), eps)
        f = silu(h @ g(pre + "feed_forward.w1.weight").T) * (h @ g(pre + "feed_forward.w3.weight").T)
        x = (x + f @ g(pre + "feed_forward.w2.weight").T).astype(np.float32)
        if a.dump:
            x.tofile(os.path.join(a.out, f"v{layer}.f32"))
        if a.stats:
            print(f"layer {layer}: |x| {np.abs(x).max():.1f}  |o| {np.abs(o).max():.2f}  |swiglu| {np.abs(f).max():.1f}", file=sys.stderr)
        if layer % 5 == 4:
            print(f"layer {layer + 1} / {L}", file=sys.stderr)
    x.tofile(os.path.join(a.out, "tower.f32"))
    if vc.get("add_pre_mm_projector_layer_norm"):
        x = rmsnorm(x, g("pre_mm_projector_norm.weight"), eps)
    # patch merger: [gh][gw][D] -> blocks (bi, bj) raster, features c * 4 + ki * 2 + kj
    grid = x.reshape(gh // M, M, gw // M, M, D).transpose(0, 2, 4, 1, 3).reshape((gh // M) * (gw // M), D * M * M)
    x = grid @ g("patch_merger.merging_layer.weight").T
    x = gelu_tanh(x @ g("vision_language_adapter.w_in.weight").T)
    x = (x @ g("vision_language_adapter.w_out.weight").T).astype(np.float32)
    x.tofile(os.path.join(a.out, "emb.f32"))
    print(f"emb {x.shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
