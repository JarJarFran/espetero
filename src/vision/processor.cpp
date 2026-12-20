// SPDX-License-Identifier: MIT AND Apache-2.0
// Copyright (c) 2026 Francisco José García Barbero
//
// smart_resize is translated from Hugging Face transformers
// (models/qwen2_vl/image_processing_qwen2_vl.py, Copyright 2024 The Qwen team,
// Alibaba Group and the HuggingFace Inc. team) and gemma_resize from
// get_aspect_ratio_preserving_size (models/gemma4/image_processing_gemma4.py,
// Copyright 2026 the HuggingFace Team); Apache License 2.0, see THIRD_PARTY_NOTICES.md.

// Qwen2/3-VL image processor: smart_resize, rescale + normalise, temporal
// duplication and patch rows in merge-window order; image token expansion
// and M-RoPE positions. Mirrors jevfire/metal/vision.py. Gemma 4: the
// aspect-preserving resize of transformers' Gemma4ImageProcessor and its
// raster-order patch rows (gemma_resize, patchify_gemma).
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <tuple>
#include <sstream>

#include "../util/json.h"
#include "vision.h"

// numpy evaluates x * (1/255), - mean, / std as separate float32 operations;
// a fused multiply-subtract would round differently.
#pragma clang fp contract(off)

namespace espetero::vision {

// ---- spec -------------------------------------------------------------------

Spec spec_from_config(const json::Value& cfg, const json::Value* pre, int64_t max_pixels) {
  Spec s;
  s.set_budget(max_pixels);
  const json::Value* vcp = cfg.get("vision_config");
  // Gemma 4 unified (gemma4_unified_vision): the same processor; its
  // embedder takes each 3 x 3 block of these patches as one 48-pixel patch.
  const std::string mt = cfg.get_string("model_type", "");
  const std::string vmt = vcp && vcp->is_object() ? vcp->get_string("model_type", "") : "";
  if (mt == "gemma4" || mt == "gemma4_unified" || vmt == "gemma4_vision" || vmt == "gemma4_unified_vision") {
    s.set_gemma4(max_pixels, vcp && vcp->is_object() ? int(vcp->get_int("patch_size", 16)) : 16,
                 vcp && vcp->is_object() ? int(vcp->get_int("pooling_kernel_size", 3)) : 3);
    s.image_token_id = int32_t(cfg.get_int("image_token_id", 258880));
    s.vision_start_id = int32_t(cfg.get_int("boi_token_id", 255999));
    s.vision_end_id = int32_t(cfg.get_int("eoi_token_id", 258882));
    return s;
  }
  if (const json::Value* vc = cfg.get("vision_config"); vc && vc->is_object()) {
    s.patch = int(vc->get_int("patch_size", s.patch));
    s.temporal = int(vc->get_int("temporal_patch_size", s.temporal));
    s.merge = int(vc->get_int("spatial_merge_size", s.merge));
  }
  s.image_token_id = int32_t(cfg.get_int("image_token_id", s.image_token_id));
  s.vision_start_id = int32_t(cfg.get_int("vision_start_token_id", s.vision_start_id));
  s.vision_end_id = int32_t(cfg.get_int("vision_end_token_id", s.vision_end_id));
  if (pre && pre->is_object()) {
    const json::Value* pc = pre->get("image_processor");
    if (!pc || !pc->is_object()) pc = pre;
    auto triple = [](const json::Value* v, float out[3]) {
      if (!v || !v->is_array() || v->size() != 3) return;
      // Python floats rounded to float32, as np.asarray(..., dtype=float32).
      for (int i = 0; i < 3; i++) out[i] = float((*v)[i].as_double());
    };
    triple(pc->get("image_mean"), s.mean);
    triple(pc->get("image_std"), s.std);
  }
  if (mt == "bailing_moe_v3_vl") {  // LingSante: its processor's pixel bounds (min 4096, max 4194304), the budget's cap
    s.centred = true;
    const json::Value* pc = pre && pre->is_object() ? pre->get("image_processor") : nullptr;
    if (!pc || !pc->is_object()) pc = pre;
    if (pc && pc->is_object()) {
      const json::Value* sz = pc->get("size");
      int64_t lo = pc->get_int("min_pixels", 0), hi = pc->get_int("max_pixels", 0);
      if (sz && sz->is_object()) {
        lo = sz->get_int("shortest_edge", lo);
        hi = sz->get_int("longest_edge", hi);
      }
      if (hi > 0) s.max_pixels = std::min(s.max_pixels, hi);
      if (lo > 0) s.min_pixels = std::min(lo, s.max_pixels);
    }
  }
  return s;
}

static bool read_text(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

Spec spec_from_model_dir(const std::string& dir, int64_t max_pixels) {
  std::string text;
  if (!read_text(dir + "/config.json", text))
    throw std::runtime_error("vision: cannot read " + dir + "/config.json");
  const json::Value cfg = json::parse(text);
  for (const char* name : {"preprocessor_config.json", "processor_config.json"}) {
    if (!read_text(dir + "/" + name, text)) continue;
    const json::Value pre = json::parse(text);
    return spec_from_config(cfg, &pre, max_pixels);
  }
  return spec_from_config(cfg, nullptr, max_pixels);
}

// ---- smart_resize -----------------------------------------------------------------

std::pair<int, int> smart_resize(int height, int width, int factor, int64_t min_pixels,
                                 int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0)
    throw std::invalid_argument("smart_resize: sizes must be positive");
  if (double(std::max(height, width)) / double(std::min(height, width)) > 200)
    throw std::invalid_argument("absolute aspect ratio must be smaller than 200");
  // Python's round() is round-half-to-even, like nearbyint in the default mode.
  int64_t h_bar = int64_t(std::nearbyint(double(height) / factor)) * factor;
  int64_t w_bar = int64_t(std::nearbyint(double(width) / factor)) * factor;
  const double area = double(int64_t(height) * width);  // exact below 2^53
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(area / double(max_pixels));
    h_bar = std::max<int64_t>(factor, int64_t(std::floor(height / beta / factor)) * factor);
    w_bar = std::max<int64_t>(factor, int64_t(std::floor(width / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / area);
    h_bar = int64_t(std::ceil(height * beta / factor)) * factor;
    w_bar = int64_t(std::ceil(width * beta / factor)) * factor;
  }
  if (h_bar <= 0 || w_bar <= 0 || h_bar > (1 << 20) || w_bar > (1 << 20))
    throw std::invalid_argument("smart_resize: resulting size out of range");
  return {int(h_bar), int(w_bar)};
}

// ---- Gemma 4 resize ----------------------------------------------------------------

std::pair<int, int> gemma_resize(int height, int width, const Spec& spec) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("gemma_resize: sizes must be positive");
  const int64_t max_patches = int64_t(spec.soft_tokens) * spec.merge * spec.merge;
  const double target_px = double(max_patches) * spec.patch * spec.patch;
  const double factor = std::sqrt(target_px / (double(height) * double(width)));
  const int side = spec.merge * spec.patch;
  int64_t th = int64_t(std::floor(factor * height / side)) * side;
  int64_t tw = int64_t(std::floor(factor * width / side)) * side;
  if (th == 0 && tw == 0) throw std::invalid_argument("Attempting to resize to a 0 x 0 image");
  const int64_t max_side = (max_patches / (spec.merge * spec.merge)) * side;
  if (th == 0) {
    th = side;
    tw = std::min<int64_t>(int64_t(std::floor(double(width) / height)) * side, max_side);
  } else if (tw == 0) {
    tw = side;
    th = std::min<int64_t>(int64_t(std::floor(double(height) / width)) * side, max_side);
  }
  if (double(th) * double(tw) > target_px)
    throw std::invalid_argument("Resizing exceeds the image's patch budget");
  return {int(th), int(tw)};
}

// Patch rows in raster order (row-major over the patch grid), each row the
// patch's pixels as (y, x, channel), rescaled like numpy: byte * float32(1/255).
static Prepared patchify_gemma(const RGBImage& img, const Spec& spec) {
  const int ps = spec.patch, side = spec.patch * spec.merge;
  const int h = img.height, w = img.width;
  if (h <= 0 || w <= 0 || h % side || w % side)
    throw std::invalid_argument("preprocess: image size is not a multiple of patch * pooling");
  float lut[256];
  const float inv255 = float(1 / 255.0);
  for (int v = 0; v < 256; v++) lut[v] = float(v) * inv255;
  Prepared out;
  out.grid_t = 1;
  out.grid_h = h / ps;
  out.grid_w = w / ps;
  const size_t dim = size_t(3) * ps * ps;
  out.pixels.resize(size_t(out.grid_h) * out.grid_w * dim);
  struct Ctx {
    const RGBImage* img;
    const float* lut;
    float* dst;
    int ps, gw, w;
    size_t dim;
  } ctx{&img, lut, out.pixels.data(), ps, out.grid_w, w, dim};
  const int n_rows = out.grid_h * out.grid_w;
  auto rows = [](const Ctx& c, int r0, int r1) {
    const uint8_t* src = c.img->rgb.data();
    for (int r = r0; r < r1; r++) {
      const int ph = r / c.gw, pw = r % c.gw;
      float* row = c.dst + size_t(r) * c.dim;
      for (int py = 0; py < c.ps; py++) {
        const uint8_t* s = src + (size_t(ph * c.ps + py) * c.w + size_t(pw) * c.ps) * 3;
        float* d = row + size_t(py) * c.ps * 3;
        for (int k = 0; k < c.ps * 3; k++) d[k] = c.lut[s[k]];
      }
    }
  };
  const int chunks = n_rows >= 256 ? std::min(16, n_rows / 64) : 1;
  if (chunks <= 1) {
    rows(ctx, 0, n_rows);
  } else {
    struct Job {
      Ctx* ctx;
      decltype(rows)* fn;
      int n, chunks;
    } job{&ctx, &rows, n_rows, chunks};
    dispatch_apply_f(size_t(chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job,
                     [](void* p, size_t i) {
                       auto* j = static_cast<Job*>(p);
                       (*j->fn)(*j->ctx, int(int64_t(j->n) * i / j->chunks),
                                int(int64_t(j->n) * (i + 1) / j->chunks));
                     });
  }
  out.digest = digest(out.pixels.data(), out.pixels.size(), out.grid());
  return out;
}

// ---- Muse Glimmer --------------------------------------------------------------------

namespace {

// CPython 3.8+'s hash of a tuple of two non-negative ints (tuplehash: xxHash's
// primes and rotation; an int hashes to itself below 2^61 - 1).
uint64_t py_pair_hash(int64_t a, int64_t b) {
  constexpr uint64_t P1 = 11400714785074694791ULL, P2 = 14029467366897019727ULL, P5 = 2870177450012600261ULL;
  uint64_t acc = P5;
  for (const int64_t x : {a, b}) {
    acc += uint64_t(x) * P2;
    acc = (acc << 31) | (acc >> 33);
    acc *= P1;
  }
  acc += uint64_t(2) ^ (P5 ^ 3527539ULL);
  return acc == ~uint64_t(0) ? 1546275796ULL : acc;
}

// list(set(items)) for at most 4 distinct pairs: a fresh set's 8 slots, slot
// hash & 7, collisions by CPython's perturbation (its linear probes need
// i + 9 <= mask, never with 8 slots), no resize below 5 entries.
std::vector<std::pair<int, int>> py_set_order(const std::vector<std::pair<int, int>>& items) {
  std::array<int, 8> slot;
  slot.fill(-1);
  std::vector<std::pair<int, int>> seen;
  for (const auto& it : items) {
    if (std::find(seen.begin(), seen.end(), it) != seen.end()) continue;
    const uint64_t h = py_pair_hash(it.first, it.second);
    uint64_t perturb = h;
    size_t i = size_t(h & 7);
    while (slot[i] >= 0) {
      perturb >>= 5;
      i = size_t((i * 5 + 1 + perturb) & 7);
    }
    slot[i] = int(seen.size());
    seen.push_back(it);
  }
  std::vector<std::pair<int, int>> out;
  for (const int s : slot)
    if (s >= 0) out.push_back(seen[size_t(s)]);
  return out;
}

// MuseGlimmerImageProcessor's patchify after rescale_and_normalize (the torchvision
// backend fuses them: (x - mean / rescale) / (std / rescale) in float32): rows in
// raster order, columns (temporal, channel, y, x), the frame repeated per temporal slot.
Prepared patchify_muse(const RGBImage& img, const Spec& spec) {
  const int ps = spec.patch, tps = spec.temporal, f = spec.factor();
  const int h = img.height, w = img.width;
  if (ps <= 0 || tps <= 0 || h <= 0 || w <= 0 || h % f || w % f)
    throw std::invalid_argument("preprocess: image size is not a multiple of patch * merge");
  const int gh = h / ps, gw = w / ps;
  const size_t dim = size_t(3) * tps * ps * ps;
  float lut[3][256];
  for (int c = 0; c < 3; c++) {
    const float m = float(double(spec.mean[c]) * 255.0), s = float(double(spec.std[c]) * 255.0);
    for (int v = 0; v < 256; v++) lut[c][v] = (float(v) - m) / s;
  }
  Prepared out;
  out.grid_t = 1;
  out.grid_h = gh;
  out.grid_w = gw;
  out.pixels.resize(size_t(gh) * gw * dim);
  struct Ctx {
    float* dst;
    const uint8_t* src;
    const float (*lut)[256];
    int gw, w, ps, tps;
    size_t dim;
  } ctx{out.pixels.data(), img.rgb.data(), lut, gw, w, ps, tps, dim};
  dispatch_apply_f(size_t(gh), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, [](void* p, size_t i) {
    const Ctx& k = *static_cast<const Ctx*>(p);
    const size_t ps = size_t(k.ps);
    for (int j = 0; j < k.gw; ++j) {
      float* row = k.dst + (i * size_t(k.gw) + size_t(j)) * k.dim;
      for (size_t c = 0; c < 3; ++c)
        for (size_t y = 0; y < ps; ++y)
          for (size_t x = 0; x < ps; ++x) {
            const float v = k.lut[c][k.src[((i * ps + y) * size_t(k.w) + size_t(j) * ps + x) * 3 + c]];
            for (size_t t = 0; t < size_t(k.tps); ++t) row[((t * 3 + c) * ps + y) * ps + x] = v;
          }
    }
  });
  out.digest = digest(out.pixels.data(), out.pixels.size(), out.grid());
  return out;
}

}  // namespace

std::pair<int, int> muse_resize(int height, int width, const Spec& spec) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("image: height and width must be positive");
  const int f = spec.factor();
  const double max_tokens = double(spec.max_tokens);
  double ih = double(height) / f, iw = double(width) / f;
  const double ratio = ih > 0 ? iw / ih : 1.0;
  if (ih * iw > max_tokens) {
    ih = std::pow(max_tokens / ratio, 0.5);  // Python's ** 0.5 (C pow)
    iw = ih * ratio;
  }
  const int fh = int(std::floor(ih)), ch = int(std::ceil(ih)), fw = int(std::floor(iw)), cw = int(std::ceil(iw));
  std::vector<std::pair<int, int>> cand;
  for (const auto& g : py_set_order({{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}}))
    if (g.first >= 1 && g.second >= 1 && double(g.first) * g.second <= max_tokens) cand.push_back(g);
  if (cand.empty())
    cand.push_back({std::max(1, int(std::nearbyint(ih))), std::max(1, int(std::nearbyint(iw)))});  // round(): half to even
  const double want = double(height) / double(width);
  std::pair<int, int> best = cand[0];
  double bd = std::fabs(double(best.first) / double(best.second) - want);
  for (size_t k = 1; k < cand.size(); ++k) {
    const double d = std::fabs(double(cand[k].first) / double(cand[k].second) - want);
    if (d < bd) bd = d, best = cand[k];
  }
  return {best.first * f, best.second * f};
}

// ---- normalise + patchify ---------------------------------------------------------

Prepared patchify(const RGBImage& img, const Spec& spec) {
  if (spec.kind == Spec::kGemma4) return patchify_gemma(img, spec);
  if (spec.kind == Spec::kMuse) return patchify_muse(img, spec);
  const int ps = spec.patch, tps = spec.temporal, ms = spec.merge;
  if (ps <= 0 || tps <= 0 || ms <= 0) throw std::invalid_argument("preprocess: bad spec");
  const int h = img.height, w = img.width;
  if (h % (ps * ms) || w % (ps * ms) || h <= 0 || w <= 0)
    throw std::invalid_argument("preprocess: image size is not a multiple of patch * merge");
  const int gh = h / ps, gw = w / ps;
  const size_t dim = size_t(3) * tps * ps * ps;

  // Every value is lut[c][byte]: (byte * float32(1/255) - mean) / std, each
  // step rounded to float32 exactly as numpy does it.
  float lut[3][256];
  const float inv255 = float(1 / 255.0);
  for (int c = 0; c < 3; c++)
    for (int v = 0; v < 256; v++) {
      const float x = float(v) * inv255;
      const float y = x - spec.mean[c];
      lut[c][v] = y / spec.std[c];
    }

  Prepared out;
  out.grid_t = 1;
  out.grid_h = gh;
  out.grid_w = gw;
  out.pixels.resize(size_t(gh) * gw * dim);

  // Row order (gh/ms, gw/ms, ms, ms); columns (C, T, ps, ps), T copies equal.
  const int bw_n = gw / ms;
  const int n_rows = gh * gw;
  struct Ctx {
    const RGBImage* img;
    const float (*lut)[256];
    float* dst;
    int ps, tps, ms, bw_n, w;
    size_t dim;
  } ctx{&img, lut, out.pixels.data(), ps, tps, ms, bw_n, w, dim};
  auto rows = [](const Ctx& c, int r0, int r1) {
    const uint8_t* src = c.img->rgb.data();
    const size_t block = size_t(c.ps) * c.ps;
    for (int r = r0; r < r1; r++) {
      const int mw = r % c.ms, mh = (r / c.ms) % c.ms, win = r / (c.ms * c.ms);
      const int bw = win % c.bw_n, bh = win / c.bw_n;
      const int ph = bh * c.ms + mh, pw = bw * c.ms + mw;
      float* row = c.dst + size_t(r) * c.dim;
      for (int ch = 0; ch < 3; ch++) {
        float* o = row + size_t(ch) * c.tps * block;
        const float* lut = c.lut[ch];
        for (int py = 0; py < c.ps; py++) {
          const uint8_t* s = src + (size_t(ph * c.ps + py) * c.w + size_t(pw) * c.ps) * 3 + ch;
          float* d = o + size_t(py) * c.ps;
          for (int px = 0; px < c.ps; px++) d[px] = lut[s[3 * px]];
        }
        for (int t = 1; t < c.tps; t++) std::memcpy(o + t * block, o, block * sizeof(float));
      }
    }
  };
  const int chunks = n_rows >= 256 ? std::min(16, n_rows / 64) : 1;
  if (chunks <= 1) {
    rows(ctx, 0, n_rows);
  } else {
    struct Job {
      Ctx* ctx;
      decltype(rows)* fn;
      int n, chunks;
    } job{&ctx, &rows, n_rows, chunks};
    dispatch_apply_f(size_t(chunks), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job,
                     [](void* p, size_t i) {
                       auto* j = static_cast<Job*>(p);
                       (*j->fn)(*j->ctx, int(int64_t(j->n) * i / j->chunks),
                                int(int64_t(j->n) * (i + 1) / j->chunks));
                     });
  }
  out.digest = digest(out.pixels.data(), out.pixels.size(), out.grid());
  return out;
}

Prepared preprocess(const RGBImage& image, const Spec& spec) {
  if (spec.kind == Spec::kMuse) {
    const auto [h, w] = muse_resize(image.height, image.width, spec);
    if (w == image.width && h == image.height) return patchify(image, spec);
    return patchify(resize_lanczos(image, w, h), spec);
  }
  const auto [h, w] = spec.kind == Spec::kGemma4
                          ? gemma_resize(image.height, image.width, spec)
                          : smart_resize(image.height, image.width, spec.factor(), spec.min_pixels, spec.max_pixels);
  if (w == image.width && h == image.height) return patchify(image, spec);
  return patchify(resize_bicubic(image, w, h), spec);
}

// ---- DeepSeek images -----------------------------------------------------------------

namespace {

// Python's round(): half to even.
long py_round(double x) { return long(std::nearbyint(x)); }

int64_t ds_tokens(int64_t lh, int64_t lw) { return lh * (lw + 1) + 2; }

std::pair<int64_t, int64_t> ds_llm_grid(int64_t best_h, int64_t best_w, int patch, int down) {
  return {int64_t(std::ceil(double(best_h / patch) / down)), int64_t(std::ceil(double(best_w / patch) / down))};
}

}  // namespace

std::array<int, 4> deepseek_plan(int width, int height, int patch, int down, int max_tokens, int64_t min_pixels) {
  if (width <= 0 || height <= 0 || patch <= 0 || down <= 0) throw std::invalid_argument("image: bad size");
  int64_t w = width, h = height;
  if (w * h < min_pixels) {  // plan_image_grid: scale small images up
    const double ratio = std::sqrt(double(min_pixels) / double(w * h));
    w = int64_t(double(w) * ratio), h = int64_t(double(h) * ratio);
  }
  int64_t best_w = int64_t(std::ceil(double(w) / patch)) * patch, best_h = int64_t(std::ceil(double(h) / patch)) * patch;
  auto [lh, lw] = ds_llm_grid(best_h, best_w, patch, down);
  if (ds_tokens(lh, lw) > max_tokens) {  // solve_resize_ratio
    const double r = double(h) / double(w);
    const double max_w = std::sqrt((max_tokens - 2) / r + 0.25) - 0.5, max_h = max_w * r;
    const int64_t cell = int64_t(patch) * down;
    if (max_w < 1.0) {
      best_h = (max_tokens - 2) / 2 * cell, best_w = cell;
    } else if (max_h < 1.0) {
      best_h = cell, best_w = (max_tokens - 3) * cell;
    } else {
      const double beta = std::min(std::floor(max_w) * double(cell) / double(w), std::floor(max_h) * double(cell) / double(h));
      best_h = int64_t(std::floor(double(h) * beta / patch)) * patch;
      best_w = int64_t(std::floor(double(w) * beta / patch)) * patch;
    }
    std::tie(lh, lw) = ds_llm_grid(best_h, best_w, patch, down);
    if (ds_tokens(lh, lw) > max_tokens || best_h <= 0 || best_w <= 0) throw std::invalid_argument("image: no plan fits the token budget");
  }
  return {int(best_h), int(best_w), int(lh), int(lw)};
}

Prepared preprocess_deepseek(const RGBImage& image, int patch, int down, int max_tokens, int64_t min_pixels) {
  const auto plan = deepseek_plan(image.width, image.height, patch, down, max_tokens, min_pixels);
  const int H = plan[0], W = plan[1];
  // ImageOps.pad(image, (W, H), BICUBIC, color=(127, 127, 127), centering=(0.5, 0.5))
  RGBImage canvas;
  canvas.width = W, canvas.height = H;
  canvas.rgb.assign(size_t(W) * size_t(H) * 3, 127);
  const double im_ratio = double(image.width) / double(image.height), dest = double(W) / double(H);
  if (im_ratio == dest) {
    canvas = (image.width == W && image.height == H) ? image : resize_bicubic(image, W, H);
  } else {
    int nw = W, nh = H, x = 0, y = 0;
    if (im_ratio > dest) {
      nh = int(py_round(double(image.height) / double(image.width) * W));
      y = int(py_round((H - nh) * 0.5));
    } else {
      nw = int(py_round(double(image.width) / double(image.height) * H));
      x = int(py_round((W - nw) * 0.5));
    }
    nw = std::max(nw, 1), nh = std::max(nh, 1);
    const RGBImage r = (nw == image.width && nh == image.height) ? image : resize_bicubic(image, nw, nh);
    for (int yy = 0; yy < nh; ++yy) {
      const int ty = y + yy;
      if (ty < 0 || ty >= H) continue;
      for (int xx = 0; xx < nw; ++xx) {
        const int tx = x + xx;
        if (tx < 0 || tx >= W) continue;
        std::memcpy(&canvas.rgb[(size_t(ty) * size_t(W) + size_t(tx)) * 3], &r.rgb[(size_t(yy) * size_t(nw) + size_t(xx)) * 3], 3);
      }
    }
  }
  Prepared out;
  const int gh = H / patch, gw = W / patch, K = 3 * patch * patch;
  out.grid_t = 1, out.grid_h = gh, out.grid_w = gw;
  out.pixels.resize(size_t(gh) * size_t(gw) * size_t(K));
  auto bf16 = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
  };
  for (int py = 0; py < gh; ++py)
    for (int px = 0; px < gw; ++px) {
      float* o = out.pixels.data() + (size_t(py) * size_t(gw) + size_t(px)) * size_t(K);
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < patch; ++i)
          for (int j = 0; j < patch; ++j) {
            const uint8_t v = canvas.rgb[((size_t(py) * patch + size_t(i)) * size_t(W) + size_t(px) * patch + size_t(j)) * 3 + size_t(c)];
            const float x = float(v) / 255.0f;
            o[(size_t(c) * patch + size_t(i)) * patch + size_t(j)] = bf16((x - 0.5f) / 0.5f);
          }
    }
  out.digest = digest(out.pixels.data(), out.pixels.size(), out.grid());
  return out;
}

// ---- Pixtral images ------------------------------------------------------------------

namespace {
template <class F>
void par_for(size_t n, F& fn) {
  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn, [](void* p, size_t i) { (*static_cast<F*>(p))(i); });
}
}  // namespace

std::array<int, 2> pixtral_plan(int width, int height, int patch, int merge, int max_side, int64_t max_pixels) {
  if (width <= 0 || height <= 0 || patch <= 0 || merge <= 0 || max_side <= 0) throw std::invalid_argument("image: bad size");
  long w = width, h = height;
  double ratio = std::max(double(h) / max_side, double(w) / max_side);
  if (max_pixels > 0) ratio = std::max(ratio, std::sqrt(double(w) * double(h) / double(max_pixels)));
  if (ratio > 1) {
    w = std::max(py_round(double(w) / ratio), 1L);
    h = std::max(py_round(double(h) / ratio), 1L);
  }
  const long cell = long(patch) * merge;
  return {int((h - 1) / cell + 1), int((w - 1) / cell + 1)};
}

std::vector<float> resize_area(const float* src, int sw, int sh, int cn, int dw, int dh) {
  std::vector<float> dst(size_t(dw) * size_t(dh) * size_t(cn));
  if (sw == dw && sh == dh) {
    std::memcpy(dst.data(), src, dst.size() * 4);
    return dst;
  }
  const double inv_x = double(dw) / sw, inv_y = double(dh) / sh;
  const double scale_x = 1.0 / inv_x, scale_y = 1.0 / inv_y;
  if (scale_x >= 1 && scale_y >= 1) {
    // resizeArea_: separable tables (computeResizeAreaTab), rows of x sums weighted per destination row
    struct Tab {
      int d, s;
      float a;
    };
    auto tabs = [](int ss, int ds, double scale) {
      std::vector<Tab> t;
      for (int dx = 0; dx < ds; ++dx) {
        const double f1 = dx * scale, f2 = f1 + scale;
        const double cw = std::min(scale, ss - f1);
        int s1 = int(std::ceil(f1)), s2 = int(std::floor(f2));
        s2 = std::min(s2, ss - 1);
        s1 = std::min(s1, s2);
        if (s1 - f1 > 1e-3) t.push_back({dx, s1 - 1, float((s1 - f1) / cw)});
        for (int s = s1; s < s2; ++s) t.push_back({dx, s, float(1.0 / cw)});
        if (f2 - s2 > 1e-3) t.push_back({dx, s2, float(std::min(std::min(f2 - s2, 1.0), cw) / cw)});
      }
      return t;
    };
    const std::vector<Tab> xt = tabs(sw, dw, scale_x), yt = tabs(sh, dh, scale_y);
    // yt is ordered by destination row: split it into per-row ranges and fill rows in parallel
    std::vector<size_t> ystart(size_t(dh) + 1, yt.size());
    for (size_t k = yt.size(); k-- > 0;) ystart[size_t(yt[k].d)] = k;
    for (int d = dh - 1; d >= 0; --d) ystart[size_t(d)] = std::min(ystart[size_t(d)], ystart[size_t(d) + 1]);
    auto row = [&](size_t dy) {
      std::vector<float> buf(size_t(dw) * size_t(cn)), sum(size_t(dw) * size_t(cn), 0.0f);
      bool first = true;
      for (size_t j = ystart[dy]; j < ystart[dy + 1]; ++j) {
        std::fill(buf.begin(), buf.end(), 0.0f);
        const float* S = src + size_t(yt[j].s) * size_t(sw) * size_t(cn);
        for (const Tab& x : xt)
          for (int c = 0; c < cn; ++c) buf[size_t(x.d) * size_t(cn) + size_t(c)] += S[size_t(x.s) * size_t(cn) + size_t(c)] * x.a;
        const float b = yt[j].a;
        for (size_t i = 0; i < buf.size(); ++i) sum[i] = first ? buf[i] * b : sum[i] + buf[i] * b;
        first = false;
      }
      std::memcpy(dst.data() + dy * size_t(dw) * size_t(cn), sum.data(), sum.size() * 4);
    };
    par_for(size_t(dh), row);
    return dst;
  }
  // resizeGeneric_ with INTER_LINEAR coefficients in area mode (one or both sides grow)
  std::vector<int> xo(static_cast<size_t>(dw)), yo(static_cast<size_t>(dh));
  std::vector<float> xa(static_cast<size_t>(dw)), ya(static_cast<size_t>(dh));
  for (int dx = 0; dx < dw; ++dx) {
    int sx = int(std::floor(dx * scale_x));
    float fx = float((dx + 1) - (sx + 1) * inv_x);
    fx = fx <= 0 ? 0.0f : fx - std::floor(fx);
    if (sx >= sw - 1) fx = 0, sx = sw - 1;
    xo[size_t(dx)] = sx, xa[size_t(dx)] = fx;
  }
  for (int dy = 0; dy < dh; ++dy) {
    const int sy = int(std::floor(dy * scale_y));
    float fy = float((dy + 1) - (sy + 1) * inv_y);
    fy = fy <= 0 ? 0.0f : fy - std::floor(fy);
    yo[size_t(dy)] = sy, ya[size_t(dy)] = fy;
  }
  auto row = [&](size_t dy) {
    const int r0 = std::clamp(yo[dy], 0, sh - 1), r1 = std::clamp(yo[dy] + 1, 0, sh - 1);
    const float b1 = ya[dy], b0 = 1.0f - b1;
    const float* S0 = src + size_t(r0) * size_t(sw) * size_t(cn);
    const float* S1 = src + size_t(r1) * size_t(sw) * size_t(cn);
    float* D = dst.data() + dy * size_t(dw) * size_t(cn);
    for (int dx = 0; dx < dw; ++dx) {
      const int sx = xo[size_t(dx)];
      const float a1 = xa[size_t(dx)], a0 = 1.0f - a1;
      const size_t i0 = size_t(sx) * size_t(cn), i1 = size_t(std::min(sx + 1, sw - 1)) * size_t(cn);
      for (int c = 0; c < cn; ++c) {
        const float h0 = sx >= sw - 1 ? S0[i0 + size_t(c)] : S0[i0 + size_t(c)] * a0 + S0[i1 + size_t(c)] * a1;
        const float h1 = sx >= sw - 1 ? S1[i0 + size_t(c)] : S1[i0 + size_t(c)] * a0 + S1[i1 + size_t(c)] * a1;
        D[size_t(dx) * size_t(cn) + size_t(c)] = h0 * b0 + h1 * b1;
      }
    }
  };
  par_for(size_t(dh), row);
  return dst;
}

Prepared preprocess_pixtral(const RGBImage& image, int patch, int merge, int max_side, int64_t max_pixels) {
  const auto plan = pixtral_plan(image.width, image.height, patch, merge, max_side, max_pixels);
  const int W = plan[1] * patch * merge, H = plan[0] * patch * merge;
  std::vector<float> f(image.rgb.size());
  for (size_t i = 0; i < f.size(); ++i) f[i] = float(image.rgb[i]);
  const std::vector<float> r = resize_area(f.data(), image.width, image.height, 3, W, H);
  static const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  Prepared out;
  const int gh = H / patch, gw = W / patch, K = 3 * patch * patch;
  out.grid_t = 1, out.grid_h = gh, out.grid_w = gw;
  out.pixels.resize(size_t(gh) * size_t(gw) * size_t(K));
  for (int py = 0; py < gh; ++py)
    for (int px = 0; px < gw; ++px) {
      float* o = out.pixels.data() + (size_t(py) * size_t(gw) + size_t(px)) * size_t(K);
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < patch; ++i)
          for (int j = 0; j < patch; ++j) {
            const float v = r[((size_t(py) * patch + size_t(i)) * size_t(W) + size_t(px) * patch + size_t(j)) * 3 + size_t(c)];
            float x = v / 255.0f;  // np.divide(img, float32(255)), then -= mean, /= std (float32)
            x -= mean[c];
            x /= stdv[c];
            o[(size_t(c) * patch + size_t(i)) * patch + size_t(j)] = x;
          }
    }
  out.digest = digest(out.pixels.data(), out.pixels.size(), out.grid());
  return out;
}

// ---- tokens and positions ---------------------------------------------------------

int image_tokens(std::array<int, 3> grid, int merge) {
  return grid[0] * grid[1] * grid[2] / (merge * merge);
}

std::array<int, 3> grid_for(int height, int width, const Spec& spec) {
  if (spec.patch <= 0) throw std::invalid_argument("preprocess: bad spec");
  if (spec.kind == Spec::kMuse) {
    const auto [mh, mw] = muse_resize(height, width, spec);
    return {1, mh / spec.patch, mw / spec.patch};
  }
  const auto [h, w] = spec.kind == Spec::kGemma4
                          ? gemma_resize(height, width, spec)
                          : smart_resize(height, width, spec.factor(), spec.min_pixels, spec.max_pixels);
  return {1, h / spec.patch, w / spec.patch};  // patchify's grid_t, grid_h, grid_w
}

std::vector<int32_t> expand_image_tokens(const std::vector<int32_t>& ids,
                                         const std::vector<std::array<int, 3>>& grids,
                                         const Spec& spec) {
  std::vector<int32_t> out;
  out.reserve(ids.size());
  size_t g = 0;
  for (int32_t t : ids) {
    if (t != spec.image_token_id) {
      out.push_back(t);
      continue;
    }
    if (g >= grids.size()) throw std::invalid_argument("Image placeholders and images differ in number");
    const bool wrap = spec.kind == Spec::kGemma4 || spec.kind == Spec::kMuse;
    if (wrap) out.push_back(spec.vision_start_id);
    out.insert(out.end(), size_t(std::max(0, image_tokens(grids[g], spec.merge))), t);
    if (wrap) out.push_back(spec.vision_end_id);
    g++;
  }
  if (g != grids.size()) throw std::invalid_argument("Image placeholders and images differ in number");
  return out;
}

std::vector<std::array<int32_t, 3>> mrope_positions(const std::vector<int32_t>& ids,
                                                    const std::vector<std::array<int, 3>>& grids,
                                                    const Spec& spec, int start, int* next_pos) {
  std::vector<std::array<int32_t, 3>> pos(ids.size());
  int64_t nxt = start;
  size_t i = 0, g = 0;
  const size_t n = ids.size();
  while (i < n) {
    if (ids[i] != spec.image_token_id) {
      const int32_t p = int32_t(nxt);
      pos[i] = {p, p, p};
      nxt++;
      i++;
      continue;
    }
    if (g >= grids.size()) throw std::invalid_argument("more image blocks than grids");
    const auto [t, h, w] = grids[g];
    const int gh = h / spec.merge, gw = w / spec.merge;
    const int64_t count = int64_t(t) * gh * gw;
    if (t <= 0 || gh <= 0 || gw <= 0)  // numpy: max() of an empty block raises
      throw std::invalid_argument("image grid is empty");
    if (i + size_t(count) > n) throw std::invalid_argument("image token run does not match its grid");
    for (size_t k = 0; k < size_t(count); k++)
      if (ids[i + k] != spec.image_token_id)
        throw std::invalid_argument("image token run does not match its grid");
    size_t k = i;
    if (spec.centred) {  // LingSante (the reference's get_rope_index): t = s + 2 a, h / w centred on it
      const int64_t ch = (gh - 1) / 2, cw = (gw - 1) / 2;
      for (int tt = 0; tt < t; tt++)
        for (int hh = 0; hh < gh; hh++)
          for (int ww = 0; ww < gw; ww++) {
            const int64_t ti = nxt + 2 * tt;
            pos[k++] = {int32_t(ti), int32_t(ti + hh - ch), int32_t(ti + ww - cw)};
          }
      nxt += 2 * (t - 1) + 1;
      i += size_t(count);
      g++;
      continue;
    }
    for (int tt = 0; tt < t; tt++)
      for (int hh = 0; hh < gh; hh++)
        for (int ww = 0; ww < gw; ww++)
          pos[k++] = {int32_t(nxt + tt), int32_t(nxt + hh), int32_t(nxt + ww)};
    nxt += std::max({t - 1, gh - 1, gw - 1}) + 1;
    i += size_t(count);
    g++;
  }
  if (g != grids.size()) throw std::invalid_argument("fewer image blocks than grids");
  if (next_pos) *next_pos = int(nxt);
  return pos;
}

std::vector<int> image_rows(const std::vector<int32_t>& ids,
                            const std::vector<std::array<int, 3>>& grids, const Spec& spec) {
  std::vector<int> rows;
  size_t i = 0;
  while (i < ids.size()) {
    if (ids[i] != spec.image_token_id) {
      i++;
      continue;
    }
    if (rows.size() >= grids.size())
      throw std::invalid_argument("image placeholders and images differ in number");
    rows.push_back(int(i));
    // Like the reference, a run always advances by the grid's token count
    // (at least one token so a degenerate grid cannot stall the scan).
    i += size_t(std::max(1, image_tokens(grids[rows.size() - 1], spec.merge)));
  }
  if (rows.size() != grids.size())
    throw std::invalid_argument("image placeholders and images differ in number");
  return rows;
}

std::string Prepared::digest_hex() const {
  static const char* hex = "0123456789abcdef";
  std::string s;
  for (uint8_t b : digest) {
    s += hex[b >> 4];
    s += hex[b & 15];
  }
  return s;
}

}  // namespace espetero::vision
