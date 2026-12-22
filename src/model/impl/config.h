// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Qwen3.5-family geometry (hybrid Gated DeltaNet + gated full attention,
// Qwen3-VL vision tower), read from an MLX config.json or GGUF metadata.
// The kernels are specialized to this family: head dim 256 with a 64-dim
// partial (M-)RoPE, 128-dim delta-rule heads, causal conv width 4. Anything
// else fails at load with a message instead of running incorrectly.
#pragma once

#include "gguf.h"
#include "../../util/model_family.h"

namespace espetero::native {

struct Config {
  int D = 0, I = 0, L = 0, H = 0, Hkv = 0, HD = 256;
  int Hk = 0, Hv = 0, Dk = 128, Dv = 128, conv_k = 4, V = 0;
  float eps = 1e-6f;
  double theta = 1e7;
  int rot = 64;
  bool tie = true;
  std::vector<bool> linear;
  int n_full = 0, n_linear = 0;
  int rope_sel[32] = {0};  // M-RoPE component (0 t, 1 h, 2 w) per frequency
  // Delta-rule value heads: grouped (HF/MLX: head v uses key head v / (Hv/Hk))
  // or tiled (llama.cpp GGUF: v % Hk, with every value-head tensor reordered).
  bool tiled_heads = false;
  int eos_token_id = -1;
  // Mixture of experts (qwen3_5_moe; E = 0: dense MLPs): E experts of width
  // Ie, k per token, plus a shared expert of width I_shared. Which layers are
  // MoE is read from the checkpoint's tensors by the loader.
  int E = 0, k = 0, Ie = 0, I_shared = 0;
  // Qwen4-Exp (`qwen4_exp`, Qwen3.8-Flash-Next; docs/qwen4_exp.md): a residual of
  // hc streams of D values mixed by gated hyper-connections instead of the
  // pre-norms, a sigmoid-gated DeltaNet output with FLA l2 q/k normalization,
  // Qwen sparse attention (an indexer selects idx_budget / idx_ratio blocks of
  // idx_ratio tokens; dense below the budget) and an n-gram embedding added
  // before layer ple_layer. Every layer is MoE.
  bool q4 = false;
  int hc = 1, hc_rank = 0;
  int idx_heads = 0, idx_hd = 0, idx_kv = 0, idx_ratio = 0, idx_budget = 0;
  int ple_layer = -1, ngram = 0, ngram_heads = 0, ple_conv_k = 0;
  int ple_dim = 0;  // ple_embed_dim, the width of a token's 2 * ngram_heads n-gram rows (0: D)
  bool gate_sigmoid = false;  // DeltaNet output gate sigma(z) (else silu(z))
  float qk_eps = 1e-6f;       // DeltaNet q/k norm as the kernels apply it: x * rsqrt(mean(x^2) + qk_eps)
  // Gemma 4 (`gemma4`, `gemma4_text`; gemma.h): an attention-only
  // decoder. Sliding-window layers (swa[i]: head dim HD, Hkv heads, the last
  // `window` positions, RoPE theta `theta` over all HD dims) interleave with
  // global layers (head dim HDg, Hkv_g heads, proportional RoPE over the first
  // rot_g / 2 frequency pairs with theta_g; K and V from one projection when
  // k_eq_v). Four RMSNorms and a scalar per layer, a GeGLU MLP (plus, in MoE
  // layers, k of E experts of width Ie beside it), embeddings times
  // embed_scale, logits soft-capped at softcap (tanh). linear[] is all false:
  // n_full counts the global layers, n_swa the sliding ones.
  bool gemma = false;
  int HDg = 0, Hkv_g = 0, window = 0, rot_g = 0, n_swa = 0;
  double theta_g = 1e6, rope_factor_g = 1.0;
  bool k_eq_v = false;
  float softcap = 0.0f, embed_scale = 1.0f;
  std::vector<bool> swa;
  std::vector<int> eos_ids;  // every end-of-turn id the checkpoint names (Gemma: <eos>, <turn|>, <|tool_response>)
  // Qwen3-Omni thinker (`qwen3_omni_moe`; qwen3_omni.h): full attention in
  // every layer (head dim HD, rotated whole by interleaved M-RoPE, q/k
  // RMSNorms), E experts of width Ie, k per token, no shared expert;
  // DeepStack features of the vision tower added after the first layers.
  bool q3moe = false;
  // LFM2 (`lfm2`, the text_config of `lfm2_vl`; lfm2.h): gated short
  // convolutions (linear[i]: in_proj rows [B | C | x] of D each, a causal
  // depthwise conv of conv_k taps over B * x, times C, out_proj) interleaved
  // with GQA attention (head dim HD, RoPE theta over every dim, per-head q/k
  // RMSNorms, no output gate), SwiGLU MLPs, no delta-rule heads (Hk = Hv = 0).
  bool lfm2 = false;
  // Spark-X2.5 / X2.6 (`spark2_5`; gemma.h with spark set): the Gemma 4
  // layer loop with plain pre-norm residuals (input / post-attention RMSNorm
  // only), fused q_k_v_proj without q/k/v norms, attention scale 1/sqrt(HD),
  // a sigmoid gate per query head (g_proj: H scalars per row, computed by the
  // gate kernel from the layer input) on the attention output, exact-erf
  // GeGLU MLPs, no embedding scale and no soft cap. Both layer kinds have head
  // dim HD = HDg and Hkv = Hkv_g heads; sliding layers rotate all HD dims
  // (theta), global ones the first rot_g in (d, d + rot_g / 2) pairs (theta_g).
  bool spark = false;
  // LingSante-3.1-air-VL (`bailing_moe_v3_vl`, docs/lingsante.md): Kimi delta
  // attention in linear[i] layers (Hk = Hv heads of Dk = Dv; separate q / k / v
  // short convs, the bounded gate kda_lb * sigmoid(exp(A_log) (f + dt_bias)),
  // beta = sigmoid(b), output RMSNorm * sigmoid(g)) and DeepSeek-V3-shaped MLA in
  // the others (H heads, q = nope | rope, a latent of mla_rank plus a shared rope
  // key, kv_b -> k_nope | v, interleaved-pair M-RoPE over rot dims, a sigmoid gate
  // per head). The first n_dense layers have dense MLPs; the rest route k of E
  // experts by sigmoid scores + bias in n_group groups (top-2 sums, topk_group
  // kept), weights times route_scale, plus an ungated shared expert. SwiGLU
  // limits per layer (0: none): silu(g) clamped above, u clamped both sides.
  bool ling = false;
  int mla_rank = 0, nope = 0, vd = 0, n_dense = 0, n_group = 1, topk_group = 1;
  float route_scale = 1.0f, kda_lb = -5.0f;
  std::vector<float> lim_e, lim_s;
  // MiniCPM5 MoE (`minicpm5_moe`, MiniCPM5-15B-A2.5B; minicpm5.h): gated GQA
  // attention in every layer (head dim HD rotated whole, RoPE theta, no q / k
  // norms, the output times sigmoid of the gate half of each head's q_gate_proj
  // rows); the first n_dense layers a dense SwiGLU MLP of width I, the others
  // k of E experts routed as LingSante's (sigmoid scores + correction bias in
  // n_group groups, renormalized, times route_scale) plus an ungated shared
  // expert of width I_shared. Runs on the Qwen3-Omni path: q3moe is set too.
  bool mcp5 = false;
  // Muse Glimmer 1.5 (`muse_glimmer`, `muse_glimmer_text`; gemma.h with muse
  // set, docs/muse_glimmer.md): Gemma 4's layer loop (gemma is set too) with
  // both layer kinds at head dim HD = HDg and Hkv = Hkv_g heads: sliding
  // layers (the last `window` positions, RoPE theta over all HD dims,
  // rotate-half pairs) and global ones without RoPE. A weightless per-head
  // RMSNorm of q and k (eps), q times qk_scale / sqrt(HD), the attention
  // output times sigmoid of gate_proj (one gate per output column), four
  // centred RMSNorms per layer (1 + w, folded at load; the two post-norms with
  // post_eps), SwiGLU MLPs, embeddings through a weightless RMSNorm (eps),
  // logits times logit_mult, then soft-capped at softcap.
  bool muse = false;
  float post_eps = 1e-8f, qk_scale = 1.0f, logit_mult = 1.0f;

  int W() const { return hc * D; }  // residual width per token
  int C() const { return lfm2 ? D : 2 * Hk * Dk + Hv * Dv; }  // conv channels
  int Vd() const { return Hv * Dv; }
  int kv_dim() const { return ling ? (mla_rank + rot) / 2 : Hkv * HD; }  // ling: the MLA entry (latent | rope key) as K + V halves
  int lin_ld() const { return lfm2 ? 3 * D : ling ? C() + 2 * Vd() + Hv : C() + Vd() + 2 * Hv; }  // ling: q k v | f | g | b
  int full_ld() const {
    if (ling) return H * HD + mla_rank + rot + H;  // MLA: q (H * (nope + rot)) | kv_a (rank + rot) | head gates (H)
    return lfm2 ? H * HD + 2 * kv_dim() : H * HD * 2 + 2 * kv_dim();
  }
  // Gemma 4: the KV width of the global layers (the paged pool) and the
  // projection rows of a sliding / global layer ([q; k; v], no v when k_eq_v).
  int kv_dim_g() const { return Hkv_g * HDg; }
  int g4_ld(bool sliding) const {
    if (muse) return 2 * H * HD + 2 * kv_dim();  // [q; k; v; gate]
    if (spark) return H * HD + 2 * kv_dim();  // [q; k; v] (the head gates: sp_head_gate)
    return sliding ? H * HD + 2 * kv_dim() : H * HDg + (k_eq_v ? 1 : 2) * kv_dim_g();
  }
  int proj_ld() const {
    if (gemma) return std::max({g4_ld(true), g4_ld(false), D});
    if (lfm2) return std::max(lin_ld(), full_ld());
    return std::max(lin_ld(), full_ld());
  }

  void set_mrope(const std::vector<int64_t>& sec, bool interleaved) {
    if (sec.size() < 3) return;
    const int s0 = int(sec[0]), s1 = int(sec[1]), s2 = int(sec[2]);
    for (int f = 0; f < rot / 2 && f < 32; ++f) {
      if (interleaved) rope_sel[f] = (f % 3 == 1 && f < 3 * s1) ? 1 : ((f % 3 == 2 && f < 3 * s2) ? 2 : 0);
      else rope_sel[f] = f < s0 ? 0 : (f < s0 + s1 ? 1 : 2);
    }
  }

  void set_layers(int interval, const json::Value* types) {
    // Layers layer_types does not name follow the interval (every interval-th is full attention).
    if (interval <= 0 && !(types && types->is_array() && types->size() >= size_t(std::max(L, 0))))
      fail("full_attention_interval " + std::to_string(interval) + ": must be at least 1");
    linear.clear();
    n_full = n_linear = 0;
    for (int i = 0; i < L; ++i) {
      const bool lin = types && types->is_array() && size_t(i) < types->size()
                           ? (*types)[size_t(i)].as_string() == "linear_attention"
                           : ((i + 1) % interval != 0);
      linear.push_back(lin);
      lin ? ++n_linear : ++n_full;
    }
  }

  void validate() const {
    if (ling) {
      // The kernels this port adds (docs/lingsante.md 3): KDA heads of 128 with conv 4, MLA 128 + 64 / 128 over
      // a 512 latent, <= 8 of <= 512 experts in equal groups.
      if (!D || !I || !L || !H || !V || !E || !k || !Ie) fail("incomplete bailing_moe_v3_vl configuration");
      if (Dk != 128 || Dv != 128 || conv_k != 4) fail("unsupported bailing_moe_v3_vl KDA geometry (heads of 128, conv 4)");
      if (nope != 128 || rot != 64 || vd != 128 || mla_rank != 512)
        fail("unsupported bailing_moe_v3_vl MLA geometry (nope 128, rope 64, v 128, latent 512)");
      if (E > 512 || k > 8 || n_group < 1 || E % n_group || topk_group < 1 || topk_group > n_group)
        fail("unsupported bailing_moe_v3_vl router (<= 8 of <= 512 experts, equal groups)");
      if (D % 64 || I % 64 || Ie % 64 || (I_shared && I_shared % 64)) fail("unsupported bailing_moe_v3_vl widths");
      if (n_dense < 0 || n_dense > L) fail("bailing_moe_v3_vl: first_k_dense_replace out of range");
      return;
    }
    if (lfm2) {
      // The attention kernels exist for 64-dim heads and groups of 1-8 (lfm2.h).
      if (!D || !I || !L || !H || !Hkv || !V) fail("incomplete LFM2 configuration");
      if (H % Hkv || HD != 64 || rot != HD) fail("unsupported LFM2 attention geometry (head dim 64)");
      const int G = H / Hkv;
      if (G != 1 && G != 2 && G != 4 && G != 8) fail("unsupported LFM2 GQA group " + std::to_string(G));
      if (conv_k != 3 || D % 64 || I % 64) fail("unsupported LFM2 geometry (conv of 3 taps, widths multiples of 64)");
      if (E) fail("LFM2 mixture-of-experts models are not supported");
      return;
    }
    if (muse) {
      // Gemma 4's forest kernels at 128-dim heads (g4_attention128_g1-8, _g8s2) for both layer kinds.
      if (!D || !I || !L || !H || !Hkv || !V || !window) fail("incomplete muse_glimmer configuration");
      if (HD != 128 || HDg != HD || Hkv_g != Hkv || k_eq_v) fail("unsupported muse_glimmer head size (128)");
      if (H % Hkv) fail("unsupported muse_glimmer head grouping");
      const int G = H / Hkv;
      if (G != 1 && G != 2 && G != 4 && G != 8 && G != 16) fail("unsupported muse_glimmer GQA group " + std::to_string(G));
      if (D % 64 || I % 64 || E) fail("unsupported muse_glimmer geometry (widths multiples of 64, dense MLPs)");
      return;
    }
    if (spark) {
      // gemma.h's 256-dim attention kernels for both layer kinds; sp_attn_prep's rotary widths.
      if (!D || !I || !L || !H || !Hkv || !V || !window) fail("incomplete Spark configuration");
      if (HD != 256 || HDg != HD || Hkv_g != Hkv || k_eq_v) fail("unsupported Spark head size (256)");
      if (H % Hkv) fail("unsupported Spark head grouping");
      const int G = H / Hkv;
      if (G != 1 && G != 2 && G != 4 && G != 8) fail("unsupported Spark GQA group " + std::to_string(G));
      if (D % 64 || I % 64 || E) fail("unsupported Spark geometry");
      for (int r : {rot, rot_g})
        if (r != 16 && r != 32 && r != 64 && r != 128 && r != 256) fail("unsupported Spark rotary width " + std::to_string(r));
      return;
    }
    if (gemma) {
      // The attention kernels exist for these head sizes and groups (gemma.h).
      if (!D || !I || !L || !H || !Hkv || !Hkv_g || !V || !window) fail("incomplete Gemma 4 configuration");
      if (HD != 256 || HDg != 512) fail("unsupported Gemma 4 head sizes (sliding 256, global 512)");
      if (H % Hkv || H % Hkv_g) fail("unsupported Gemma 4 head grouping");
      const int Gs = H / Hkv, Gg = H / Hkv_g;
      if (Gs != 1 && Gs != 2 && Gs != 4 && Gs != 8) fail("unsupported Gemma 4 sliding GQA group " + std::to_string(Gs));
      if (Gg != 2 && Gg != 4 && Gg != 8 && Gg != 16) fail("unsupported Gemma 4 global GQA group " + std::to_string(Gg));
      if (D % 64 || I % 64 || rot_g < 2 || rot_g > HDg || rot_g % 2) fail("unsupported Gemma 4 geometry");
      if (E && (E > 1024 || k < 1 || k > 16 || Ie % 64))
        fail("unsupported Gemma 4 mixture-of-experts geometry (experts <= 1024, k <= 16, expert width a multiple of 64)");
      return;
    }
    if (!D || (!I && !E) || !L || !H || !Hkv || !Hk || !Hv || !V) fail("incomplete Qwen3.5 configuration");
    if (E && (E > 1024 || k < 1 || k > 16 || Ie % 64 || D % 64 || !I_shared))
      fail("unsupported mixture-of-experts geometry (experts <= 1024, k <= 16, expert width a multiple of 64, shared expert)");
    if (HD != 256 || Dk != 128 || Dv != 128 || conv_k != 4 || rot != 64)
      fail("unsupported Qwen3.5 geometry (head dim 256, rotary 64, delta heads 128, conv 4)");
    if (H % Hkv || Hv % Hk) fail("unsupported head grouping");
    const int G = H / Hkv;
    if (G != 1 && G != 2 && G != 3 && G != 4 && G != 6 && G != 8 && !(q4 && G == 12))
      fail("unsupported GQA group " + std::to_string(G));
    if (q4 && (ngram_heads < 1 || ngram_heads > 64))
      fail("unsupported Qwen4 n-gram heads per n-gram " + std::to_string(ngram_heads) + " (1 to 64)");
    if (q4 && (hc != 4 || hc_rank % 64 || !E || ple_layer < 0 || ple_layer >= L || ngram != 3 || ple_conv_k != 4 ||
               idx_ratio != 4 || idx_hd != 128 || idx_kv != 1))
      fail("unsupported Qwen4 geometry (4 residual streams, low rank a multiple of 64, MoE, n-gram 3 with conv 4, "
           "indexer blocks of 4 with one 128-wide key head)");
    if (q4 && G != 8 && G != 12)  // flash_attention_qsa_g4s2 / _g6s2 (45_qsa.metal, forest.h attn_hsplit)
      fail("unsupported Qwen4 GQA group " + std::to_string(G) + " (8 or 12)");
    // The QSA kernels' constants (45_qsa.metal QSA_IH, QSA_TOPK = budget / ratio) and the PLE
    // GEMM, which reads a token's n-gram rows as one D-wide vector (forest.h).
    if (q4 && (idx_heads != 4 || idx_budget != 2048))
      fail("unsupported Qwen4 indexer (4 query heads, a budget of 2048 tokens)");
    if (q4 && (ple_dim ? ple_dim : D) != D)
      fail("unsupported Qwen4 n-gram width (ple_embed_dim " + std::to_string(ple_dim) + " != hidden_size)");
    if (q4 && (D % (2 * ngram_heads) || (D / (2 * ngram_heads)) % 32))
      fail("unsupported Qwen4 n-gram rows (hidden_size / (2 x heads_per_ngram) a multiple of 32)");
  }
};

// The decoder layers run in run_forest's shared per-layer loop (forest.h).
// Gemma 4, the Qwen3-Omni thinker, LFM2 and LingSante run their own layer code
// instead, which the pieces built into the shared loop never reach (layer
// repetition's save and mix, the fused-norm GEMVs, the split-K norm fold): a
// family with its own layer code is added here, once.
inline bool shared_layer_loop(const Config& c) { return !c.gemma && !c.q3moe && !c.lfm2 && !c.ling; }

// Layer repetition (loop.h, docs/loops.md): the Qwen3.5/3.6 text path, i.e. the
// shared layer loop without Qwen4-Exp's or Spark's own pieces.
inline bool loop_supported(const Config& c) { return shared_layer_loop(c) && !c.q4 && !c.spark; }

// The vision tower: Qwen3-VL's (LayerNorm blocks, learned interpolated
// position table, 2x2 merger) or Gemma 4's (`gemma`: RMSNorm blocks with
// q / k / v norms and a GeGLU MLP, two learned position tables (column, row)
// of n_pos entries, 2D RoPE, pool x pool average pooling, standardization
// and the embed_vision projection; gemma_vision.h). For Gemma `merge` is the
// pooling kernel (3) and `tps` 1, so patch_dim() is a patch's 3 * patch^2
// pixels and a grid's tokens are its patches / merge^2.
struct VisionConfig {
  bool present = false;
  bool gemma = false;
  int depth = 0, D = 0, I = 0, heads = 0, hd = 0, out = 0;
  int patch = 16, tps = 2, merge = 2, in_ch = 3, n_pos = 0, side = 0;
  float eps = 1e-6f;
  double rope_theta = 100.0;  // Gemma 4: the 2D RoPE base
  bool standardize = false;   // Gemma 4: (x - std_bias) * std_scale after pooling
  // Gemma 4 unified (gemma4_unified_vision; gemma_vision.h): no tower. Each
  // soft token is one merge x merge block of patches (48 x 48 pixels) through
  // LayerNorm, a dense projection to D = mm_embed_dim, LayerNorm, the
  // factorized position table (n_pos = mm_posemb_size entries per axis),
  // LayerNorm (ln_eps each), then the RMSNorm (eps) and the embed_vision
  // projection. `patch` and `merge` keep the processor's 16-pixel patches
  // and its 3 x 3 grouping, so grids and token counts are Gemma 4's.
  bool unified = false;
  float ln_eps = 1e-5f;
  bool chw = false;  // unified: a token's pixels by (channel, y, x), as llama.cpp's gemma4uv weights take them

  std::vector<int> deepstack;  // blocks whose output feeds a DeepStack merger (Qwen3-Omni), in order
  // SigLIP2 NaFlex (LFM2-VL; vision.h): one temporal patch, patch rows
  // (py, px, channel), no rotary; the position table is resized to each
  // image's patch grid, and the projector after the 2x2 unshuffle is
  // linear(4 D -> proj) -> GELU -> linear(proj -> out).
  bool siglip = false;
  int proj = 0;
  // MiniCPM-OCR (minicpm_ocr, downsample_mode 4x; minicpm_load.h): the SigLIP
  // tower above with a Conv2d patch embedding, the position table looked up
  // at each patch's nearest bucket (no interpolation), post_layernorm on
  // every patch and a LayerNorm over each 2x2 merged row (4 D) before the
  // projector (proj = 4 D, GELU, then out).
  bool minicpm = false;
  // LingSante (bailing_moe_v3_vl, vision_from_ling): the Qwen3-VL tower above without a merger MLP
  // (disable_merger_proj: the 2x2 merged rows of merger.norm are the output) and the language model's
  // projector linear_proj (4 D -> proj, GELU (erf), proj -> out) in the merger's place; the position
  // table's taps and weights as the reference computes them (torch.linspace, w00 = 1 - dh - w01).
  bool ling = false;
  // Muse Glimmer 1.5 (muse_glimmer; vision_from_muse, muse_glimmer_load.h): the Qwen3-VL tower above with
  // patch rows (temporal, channel, y, x), the position table sampled bilinearly at each patch (grid_sample,
  // align_corners=False, zero outside the table; muse_ij false: the 1.0 checkpoints' swapped grid), ln_pre
  // on the embedded rows, q / k / v biases, erf GELU, attention inside window x window patch windows in the
  // blocks whose `full` entry is 0, ln_post (the merger norm) on every patch, the 2 x 2 pixel shuffle, then
  // the adapter's fc1 (4 D -> proj) + GELU, fc2 (proj -> proj) + GELU and vision_projection (proj -> out).
  // The decoder's embedding norm is the output's perception_emb_norm (forest.h).
  bool muse = false, muse_ij = true;
  int window = 0;
  std::vector<uint8_t> full;
  int patch_dim() const { return in_ch * tps * patch * patch; }
  int unified_dim() const { return in_ch * patch * patch * merge * merge; }
  int Ip() const { return (I + 63) / 64 * 64; }
  int merger_hidden() const { return siglip || ling || muse ? proj : 4 * D; }

  void validate(int text_hidden) {
    if (unified) {
      if (!gemma || tps != 1 || merge < 1 || D % 64 || D > 4096 || unified_dim() % 64 || out != text_hidden || n_pos < 1)
        fail("unsupported Gemma 4 unified vision geometry");
      hd = 0;
      return;
    }
    hd = heads ? D / heads : 0;
    if (hd != 64 && hd != 72 && hd != 80 && hd != 96) fail("unsupported vision head size " + std::to_string(hd));
    if (gemma) {
      if (merge < 1 || tps != 1 || D % 64 || I % 8 || out != text_hidden || n_pos < 1 || hd % 4 || depth < 1)
        fail("unsupported Gemma 4 vision geometry");
      // g4v_pool stages one row of D floats in threadgroup memory (float4 row[512]).
      if (D > 2048) fail("unsupported Gemma 4 vision width " + std::to_string(D) + " (at most 2048)");
      return;
    }
    side = int(std::lround(std::sqrt(double(n_pos))));
    if (merge != 2 || side * side != n_pos || D % 64 || out != text_hidden || tps != (siglip ? 1 : 2) ||
        (siglip && (proj % 64 || (!minicpm && patch_dim() % 64))) || (ling && (siglip || proj % 64 || proj < 64)))
      fail("unsupported vision geometry");
    if (muse && (proj % 64 || proj < 64 || window < 2 || window % 2 || int(full.size()) != depth || in_ch != 3))
      fail("unsupported Muse Glimmer vision geometry");
    for (size_t j = 0; j < deepstack.size(); ++j)
      if (deepstack[j] < 0 || deepstack[j] >= depth || (j > 0 && deepstack[j] <= deepstack[j - 1]))
        fail("unsupported vision geometry (deepstack_visual_indexes)");
  }
};

// ---------------------------------------------------------------- MLX
inline Config config_from_mlx(const json::Value& root0) {
  const json::Value* bcp = root0.get("backbone_config");
  const json::Value& root = bcp && bcp->is_object() ? *bcp : root0;
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.D = int(tc.get_int("hidden_size", 0));
  c.I = int(tc.get_int("intermediate_size", 0));
  c.E = int(tc.get_int("num_experts", 0));
  if (c.E) {
    c.k = int(tc.get_int("num_experts_per_tok", 0));
    c.Ie = int(tc.get_int("moe_intermediate_size", 0));
    c.I_shared = int(tc.get_int("shared_expert_intermediate_size", 0));
  }
  c.L = int(tc.get_int("num_hidden_layers", 0));
  c.H = int(tc.get_int("num_attention_heads", 0));
  c.Hkv = int(tc.get_int("num_key_value_heads", 0));
  c.HD = int(tc.get_int("head_dim", 256));
  c.Hk = int(tc.get_int("linear_num_key_heads", 0));
  c.Hv = int(tc.get_int("linear_num_value_heads", 0));
  c.Dk = int(tc.get_int("linear_key_head_dim", 128));
  c.Dv = int(tc.get_int("linear_value_head_dim", 128));
  c.conv_k = int(tc.get_int("linear_conv_kernel_dim", 4));
  c.V = int(tc.get_int("vocab_size", 0));
  c.eps = float(tc.get_double("rms_norm_eps", 1e-6));
  const json::Value* rp = tc.get("rope_parameters");
  if (!rp || !rp->is_object()) rp = tc.get("rope_scaling");
  if (rp && !rp->is_object()) rp = nullptr;
  c.theta = rp ? rp->get_double("rope_theta", tc.get_double("rope_theta", 1e7)) : tc.get_double("rope_theta", 1e7);
  const double prf = rp ? rp->get_double("partial_rotary_factor", tc.get_double("partial_rotary_factor", 0.25))
                        : tc.get_double("partial_rotary_factor", 0.25);
  c.rot = int(c.HD * prf);
  if (rp) {
    if (const json::Value* sec = rp->get("mrope_section"); sec && sec->is_array()) {
      std::vector<int64_t> s;
      for (const auto& n : sec->as_array()) s.push_back(n.as_int());
      c.set_mrope(s, rp->get_bool("mrope_interleaved", false));
    }
  }
  const json::Value* tie = bcp && bcp->is_object() ? root0.get("tie_word_embeddings") : nullptr;
  if (!tie || tie->is_null()) tie = tc.get("tie_word_embeddings");
  if (!tie || tie->is_null()) tie = root.get("tie_word_embeddings");
  c.tie = tie && tie->is_bool() ? tie->as_bool() : false;
  c.set_layers(int(tc.get_int("full_attention_interval", 4)), tc.get("layer_types"));
  if (const json::Value* e = tc.get("eos_token_id"); e && e->is_int()) c.eos_token_id = int(e->as_int());
  const std::string mt = tc.get_string("model_type", root.get_string("model_type", ""));
  if (family::qwen4_type(mt)) {  // Qwen3.8-Flash-Next (qwen4_exp) or Qwen4-35B-A3B (qwen4_moe)
    c.q4 = true;
    c.hc = int(tc.get_int("hc_count", 4));
    c.hc_rank = int(tc.get_int("hc_lowrank", 0));
    c.idx_heads = int(tc.get_int("indexer_n_heads", 0));
    c.idx_hd = int(tc.get_int("indexer_head_dim", 0));
    c.idx_kv = int(tc.get_int("indexer_kv_heads", 0));
    c.idx_ratio = int(tc.get_int("indexer_compress_ratio", 0));
    c.idx_budget = int(tc.get_int("indexer_budget", 0));
    if (const json::Value* p = tc.get("ple_layer_ids"); p && p->is_array() && p->size() == 1)
      c.ple_layer = int((*p)[0].as_int()) - 1;  // one-indexed in the config
    c.ngram = int(tc.get_int("ngram_size", 0));
    c.ngram_heads = int(tc.get_int("heads_per_ngram", 0));
    c.ple_dim = int(tc.get_int("ple_embed_dim", c.D));
    c.ple_conv_k = int(tc.get_int("ple_conv_kernel_size", 0));
    c.gate_sigmoid = tc.get_string("output_gate_type", "silu") == "sigmoid";
    // FLA l2norm: x / sqrt(sum(x^2) + 1e-6) = x * rsqrt(mean(x^2) + 1e-6 / Dk) / sqrt(Dk);
    // the kernels compute x * rsqrt(mean + eps) and fold the 1/sqrt(Dk) query scale.
    c.qk_eps = 1e-6f / float(c.Dk);
  }
  return c;
}

// LingSante-3.1-air-VL: config.json of a bailing_moe_v3_vl checkpoint (the
// repository's configuration class; spec decisions in docs/lingsante.md 0).
inline bool is_ling_type(const std::string& t) { return t == "bailing_moe_v3_vl"; }

inline Config config_from_ling(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.ling = true;
  c.D = int(tc.get_int("hidden_size", 0));
  c.I = int(tc.get_int("intermediate_size", 0));
  c.L = int(tc.get_int("num_hidden_layers", 0));
  c.V = int(tc.get_int("vocab_size", 0));
  c.eps = float(tc.get_double("rms_norm_eps", 1e-6));
  c.E = int(tc.get_int("num_experts", 0));
  c.k = int(tc.get_int("num_experts_per_tok", 0));
  c.Ie = int(tc.get_int("moe_intermediate_size", 0));
  c.I_shared = int(tc.get_int("moe_shared_expert_intermediate_size", 0));
  c.n_dense = int(tc.get_int("first_k_dense_replace", 0));
  c.n_group = int(tc.get_int("n_group", 1));
  c.topk_group = int(tc.get_int("topk_group", 1));
  c.route_scale = float(tc.get_double("routed_scaling_factor", 1.0));
  c.H = int(tc.get_int("num_attention_heads", 0));
  c.Hkv = c.H;
  c.mla_rank = int(tc.get_int("kv_lora_rank", 0));
  c.nope = int(tc.get_int("qk_nope_head_dim", 0));
  c.rot = int(tc.get_int("qk_rope_head_dim", 0));
  c.vd = int(tc.get_int("v_head_dim", 0));
  c.HD = c.nope + c.rot;
  c.Hk = c.Hv = c.H;  // KDA: as many heads as the attention (q / k / v_proj D -> H * 128)
  c.Dk = c.Dv = int(tc.get_int("head_dim", 128));
  c.conv_k = int(tc.get_int("short_conv_kernel_size", 4));
  c.kda_lb = float(tc.get_double("kda_lower_bound", -5.0));
  c.theta = tc.get_double("rope_theta", 6e6);
  c.tie = root.get_bool("tie_word_embeddings", tc.get_bool("tie_word_embeddings", false));
  if (const json::Value* e = tc.get("eos_token_id"); e && e->is_int()) c.eos_token_id = int(e->as_int());
  // layers: MLA where (i + 1) % group == 0 or past the last whole group, KDA elsewhere
  const int g = int(tc.get_int("layer_group_size", 6));
  if (g < 1) fail("bailing_moe_v3_vl: layer_group_size < 1");
  c.linear.clear();
  c.n_full = c.n_linear = 0;
  for (int i = 0; i < c.L; ++i) {
    const bool mla = (i + 1) % g == 0 || i >= c.L / g * g;
    c.linear.push_back(!mla);
    mla ? ++c.n_full : ++c.n_linear;
  }
  auto lims = [&](const char* key) {
    std::vector<float> v(size_t(c.L), 0.0f);
    if (const json::Value* a = tc.get(key); a && a->is_array()) {
      if (a->size() != size_t(c.L)) fail(std::string("bailing_moe_v3_vl: ") + key + " has not one entry per layer");
      for (size_t i = 0; i < a->size(); ++i) v[i] = float((*a)[i].as_double());
    }
    return v;
  };
  c.lim_e = lims("expert_swiglu_limit_list");
  c.lim_s = lims("share_expert_swiglu_limit_list");
  // M-RoPE: the checkpoint's [t, h, w] (top level; the HF text config never receives it), h / w
  // alternating over the first h + w frequencies (even h, odd w), t over the rest (docs/lingsante.md 0)
  std::vector<int64_t> sec;
  for (const json::Value* s : {root.get("mrope_section"), tc.get("mrope_section")})
    if (s && s->is_array() && sec.empty())
      for (const auto& n : s->as_array()) sec.push_back(n.as_int());
  if (sec.size() != 3) sec = {int64_t(c.rot / 2), 0, 0};
  if (sec[0] + sec[1] + sec[2] != c.rot / 2) fail("bailing_moe_v3_vl: mrope_section does not sum to qk_rope_head_dim / 2");
  const int sp = int(sec[1] + sec[2]);
  for (int f = 0; f < c.rot / 2 && f < 32; ++f) c.rope_sel[f] = f < sp ? (f % 2 == 0 ? 1 : 2) : 0;
  if (tc.get_string("score_function", "sigmoid") != "sigmoid") fail("bailing_moe_v3_vl: score_function is not sigmoid");
  if (!tc.get_bool("moe_router_enable_expert_bias", true)) fail("bailing_moe_v3_vl: router without expert bias");
  if (!tc.get_bool("no_kda_lora", true) || tc.get_bool("use_kda_lora", false))
    fail("bailing_moe_v3_vl: KDA LoRA gates are not supported");
  if (tc.get_bool("use_nGPT", false) || tc.get_bool("value_norm", false) || tc.get_bool("up_proj_norm", false) ||
      tc.get_bool("scale_router_input", false) || tc.get_bool("use_mla_nope", false))
    fail("bailing_moe_v3_vl: an unsupported variant flag is set");
  if (int(tc.get_int("num_nextn_predict_layers", 0)) != 0) fail("bailing_moe_v3_vl: MTP layers are not supported yet");
  c.qk_eps = 1e-6f / float(c.Dk);  // FLA's l2 norm (eps 1e-6 under the sqrt) as conv_prep applies it
  c.gate_sigmoid = true;            // KDA output: RMSNorm * sigmoid(g)
  return c;
}

// Spark-X2.5 / X2.6: config.json of a spark2_5 checkpoint, read as mlx-lm
// 0.32's spark2_5.ModelArgs reads it (exact GELU, sigmoid head-wise gates,
// RoPE per layer type from rope_parameters).
inline bool is_spark_type(const std::string& t) { return t == "spark2_5"; }

inline Config config_from_spark(const json::Value& cfg) {
  Config c;
  c.gemma = c.spark = true;
  c.D = int(cfg.get_int("hidden_size", 0));
  c.I = int(cfg.get_int("intermediate_size", 0));
  c.L = int(cfg.get_int("num_hidden_layers", 0));
  c.H = int(cfg.get_int("num_attention_heads", 0));
  c.Hkv = c.Hkv_g = int(cfg.get_int("num_key_value_heads", 0));
  c.HD = c.HDg = int(cfg.get_int("head_dim", 256));
  c.V = int(cfg.get_int("vocab_size", 0));
  c.eps = float(cfg.get_double("rms_norm_eps", 1e-6));
  c.window = int(cfg.get_int("sliding_window", 0));
  c.Hk = c.Hv = 0;
  c.tie = cfg.get_bool("tie_word_embeddings", true);
  if (cfg.get_string("hidden_act", "gelu") != "gelu") fail("unsupported Spark activation " + cfg.get_string("hidden_act", ""));
  if (!cfg.get_bool("headwise_attn_output_gate", true) || cfg.get_string("gate_attn_act_mode", "sigmoid") != "sigmoid")
    fail("unsupported Spark attention gate (sigmoid head-wise gates only)");
  if (cfg.get_bool("attention_bias", false) || cfg.get_bool("mlp_bias", false)) fail("Spark projections with biases are not supported");
  const json::Value* rp = cfg.get("rope_parameters");
  auto rope_of = [&](const char* key, double& theta, int& rot) {
    const json::Value* r = rp && rp->is_object() ? rp->get(key) : nullptr;
    if (!r || !r->is_object()) fail(std::string("Spark config: rope_parameters.") + key + " missing");
    const std::string type = r->get_string("rope_type", "default");
    if (type != "default") fail("unsupported Spark RoPE type " + type);
    theta = r->get_double("rope_theta", 10000.0);
    rot = int(double(c.HD) * r->get_double("partial_rotary_factor", 1.0));
  };
  rope_of("sliding_attention", c.theta, c.rot);
  rope_of("full_attention", c.theta_g, c.rot_g);
  const json::Value* types = cfg.get("layer_types");
  c.linear.assign(size_t(c.L), false);
  c.swa.clear();
  c.n_full = c.n_swa = 0;
  for (int i = 0; i < c.L; ++i) {
    bool s = i % 4 != 3;  // spark2_5.ModelArgs: three sliding layers, then one full
    if (types && types->is_array() && size_t(i) < types->size()) {
      const std::string t = (*types)[size_t(i)].as_string();
      if (t != "sliding_attention" && t != "full_attention") fail("unsupported Spark layer type " + t);
      s = t == "sliding_attention";
    }
    c.swa.push_back(s);
    s ? ++c.n_swa : ++c.n_full;
  }
  if (const json::Value* e = cfg.get("eos_token_id")) {
    if (e->is_int()) c.eos_ids.push_back(int(e->as_int()));
    else if (e->is_array())
      for (const auto& x : e->as_array())
        if (x.is_int()) c.eos_ids.push_back(int(x.as_int()));
  }
  c.eos_token_id = c.eos_ids.empty() ? -1 : c.eos_ids[0];
  return c;
}

// Muse Glimmer 1.5: config.json of a muse_glimmer checkpoint (its
// text_config) or of a muse_glimmer_text one, with MuseGlimmerTextConfig's
// defaults. RoPE (default type, rope_parameters.rope_theta) exactly in the
// sliding layers: layer_rope_theta names it per layer (0: NoPE), and the
// engine rotates the sliding layers at one theta and none of the global ones.
inline bool is_muse_type(const std::string& t) { return t == "muse_glimmer" || t == "muse_glimmer_text"; }

inline Config config_from_muse(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.gemma = c.muse = true;
  c.D = int(tc.get_int("hidden_size", 0));
  c.I = int(tc.get_int("intermediate_size", 0));
  c.L = int(tc.get_int("num_hidden_layers", 52));
  c.H = int(tc.get_int("num_attention_heads", 32));
  c.Hkv = c.Hkv_g = int(tc.get_int("num_key_value_heads", 2));
  c.HD = c.HDg = int(tc.get_int("head_dim", 128));
  c.rot = c.HD;
  c.rot_g = 0;
  c.V = int(tc.get_int("vocab_size", 0));
  c.eps = float(tc.get_double("rms_norm_eps", 1e-5));
  c.post_eps = float(tc.get_double("post_norm_eps", 1e-8));
  c.qk_scale = float(tc.get_double("qk_scale_factor", 3.87));
  c.logit_mult = float(tc.get_double("output_multiplier", 0.19611613513818404));
  c.softcap = float(tc.get_double("final_logit_softcapping", 20.0));
  c.window = int(tc.get_int("sliding_window", 2048));
  c.Hk = c.Hv = 0;
  c.tie = tc.get_bool("tie_word_embeddings", root.get_bool("tie_word_embeddings", false));
  if (tc.get_string("hidden_activation", "silu") != "silu")
    fail("muse_glimmer: unsupported activation " + tc.get_string("hidden_activation", ""));
  if (tc.get_bool("attention_bias", false)) fail("muse_glimmer: attention biases are not supported");
  const json::Value* rp = tc.get("rope_parameters");
  if (rp && rp->is_object()) {
    const std::string type = rp->get_string("rope_type", "default");
    if (type != "default") fail("muse_glimmer: unsupported RoPE type " + type);
    c.theta = rp->get_double("rope_theta", 500000.0);
  } else {
    c.theta = tc.get_double("rope_theta", 500000.0);
  }
  const json::Value* types = tc.get("layer_types");
  const json::Value* thetas = tc.get("layer_rope_theta");
  c.linear.assign(size_t(c.L), false);
  c.swa.clear();
  c.n_full = c.n_swa = 0;
  for (int i = 0; i < c.L; ++i) {
    bool s = (c.L - 1 - i) % 4 != 0;  // MuseGlimmerTextConfig: full attention every 4th layer from the last
    if (types && types->is_array() && size_t(i) < types->size()) {
      const std::string t = (*types)[size_t(i)].as_string();
      if (t != "sliding_attention" && t != "full_attention") fail("muse_glimmer: unsupported layer type " + t);
      s = t == "sliding_attention";
    }
    if (thetas && thetas->is_array() && size_t(i) < thetas->size()) {
      const double th = (*thetas)[size_t(i)].as_double();
      if (s ? th != c.theta : th != 0.0)
        fail("muse_glimmer: layer " + std::to_string(i) + " has RoPE theta " + std::to_string(th) +
             " (supported: rope_theta in the sliding layers, none in the global ones)");
    }
    c.swa.push_back(s);
    s ? ++c.n_swa : ++c.n_full;
  }
  auto eos_of = [&](const json::Value* e) {
    if (!e) return;
    if (e->is_int()) c.eos_ids.push_back(int(e->as_int()));
    else if (e->is_array())
      for (const auto& x : e->as_array())
        if (x.is_int()) c.eos_ids.push_back(int(x.as_int()));
  };
  eos_of(tc.get("eos_token_id"));
  if (c.eos_ids.empty()) eos_of(root.get("eos_token_id"));
  c.eos_token_id = c.eos_ids.empty() ? -1 : c.eos_ids[0];
  return c;
}

// Gemma 4: config.json of a gemma4 (text_config) or gemma4_text
// checkpoint, read as mlx-lm 0.32's gemma4_text.ModelArgs reads it (its
// defaults where a key is missing). Per-layer input embeddings and KV-shared
// layers (the E2B/E4B models) are refused here: the decoder does not run them.
// gemma4_unified (the 12B with the encoder-free vision embedder) has the
// same decoder; its config may give the global layers' geometry as
// transformers 5.17's per_layer_config instead of global_head_dim.
inline bool is_gemma4_type(const std::string& t) {
  return t == "gemma4" || t == "gemma4_text" || t == "gemma4_unified" || t == "gemma4_unified_text";
}

inline Config config_from_gemma(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.gemma = true;
  c.tie = true;
  c.D = int(tc.get_int("hidden_size", 1536));
  c.I = int(tc.get_int("intermediate_size", 6144));
  c.L = int(tc.get_int("num_hidden_layers", 35));
  c.H = int(tc.get_int("num_attention_heads", 8));
  c.Hkv = int(tc.get_int("num_key_value_heads", 1));
  c.HD = int(tc.get_int("head_dim", 256));
  // global_head_dim: 512 when absent (the ModelArgs default), head_dim when null or 0.
  const json::Value* ghv = tc.get("global_head_dim");
  const int64_t ghd = !ghv ? 512 : (ghv->is_number() ? int64_t(ghv->as_double()) : 0);
  c.HDg = ghd > 0 ? int(ghd) : c.HD;
  c.k_eq_v = tc.get_bool("attention_k_eq_v", false);
  const json::Value* gkv = tc.get("num_global_key_value_heads");
  c.Hkv_g = c.k_eq_v && gkv && gkv->is_int() ? int(gkv->as_int()) : c.Hkv;
  // The vocabulary: the top level's (gemma4.ModelArgs copies it into text_config).
  c.V = int(root.get_int("vocab_size", tc.get_int("vocab_size", 262144)));
  c.eps = float(tc.get_double("rms_norm_eps", 1e-6));
  c.window = int(tc.get_int("sliding_window", 512));
  c.Hk = c.Hv = 0;  // no linear-attention layers
  if (const json::Value* fc = tc.get("final_logit_softcapping"); fc && fc->is_number()) c.softcap = float(fc->as_double());
  // mlx-lm multiplies the bf16 embedding by hidden_size ** 0.5 (a Python float).
  c.embed_scale = float(std::sqrt(double(c.D)));
  if (const json::Value* t = tc.get("tie_word_embeddings"); t && t->is_bool()) c.tie = t->as_bool();
  else if (const json::Value* t2 = root.get("tie_word_embeddings"); t2 && t2->is_bool()) c.tie = t2->as_bool();
  const std::string act = tc.get_string("hidden_activation", "gelu_pytorch_tanh");
  if (act != "gelu_pytorch_tanh") fail("unsupported Gemma 4 activation " + act);
  if (tc.get_int("hidden_size_per_layer_input", 0) > 0)
    fail("Gemma 4 models with per-layer input embeddings (E2B, E4B) are not supported yet");
  if (tc.get_int("num_kv_shared_layers", 0) > 0) fail("Gemma 4 models with KV-shared layers (E2B, E4B) are not supported yet");
  if (tc.get_bool("enable_moe_block", false)) {
    c.E = int(tc.get_int("num_experts", 0));
    c.k = int(tc.get_int("top_k_experts", 0));
    c.Ie = int(tc.get_int("moe_intermediate_size", 0));
  }
  // RoPE: sliding layers rotate every dim ("default": mlx-lm ignores any partial
  // factor there); global layers use the proportional RoPE of the first
  // partial_rotary_factor * head_dim dims (rope_utils.ProportionalRoPE).
  double theta_s = 10000.0, theta_g = 1e6, prf_g = 0.25, factor_g = 1.0;
  if (const json::Value* rp = tc.get("rope_parameters"); rp && rp->is_object()) {
    auto rope_of = [&](const char* key, bool global) {
      const json::Value* r = rp->get(key);
      if (!r || !r->is_object()) return;
      const std::string type = r->get_string("rope_type", r->get_string("type", "default"));
      if (global) {
        if (type != "proportional" && type != "default") fail("unsupported Gemma 4 global RoPE type " + type);
        theta_g = r->get_double("rope_theta", 10000.0);
        prf_g = type == "proportional" ? r->get_double("partial_rotary_factor", 1.0) : 1.0;
        factor_g = type == "proportional" ? r->get_double("factor", 1.0) : 1.0;
      } else {
        if (type != "default") fail("unsupported Gemma 4 sliding RoPE type " + type);
        theta_s = r->get_double("rope_theta", 10000.0);
      }
    };
    rope_of("sliding_attention", false);
    rope_of("full_attention", true);
  }
  c.theta = theta_s;
  c.theta_g = theta_g;
  c.rope_factor_g = factor_g;
  c.rot = c.HD;
  c.rot_g = int(double(c.HDg) * prf_g) / 2 * 2;
  // Layer types: the config's list, else the pattern (sliding_window_pattern - 1 sliding, then one global).
  const json::Value* types = tc.get("layer_types");
  const int pattern = int(tc.get_int("sliding_window_pattern", 5));
  c.linear.assign(size_t(c.L), false);
  c.swa.clear();
  c.n_full = c.n_swa = 0;
  for (int i = 0; i < c.L; ++i) {
    bool s;
    if (types && types->is_array() && size_t(i) < types->size()) {
      const std::string t = (*types)[size_t(i)].as_string();
      if (t != "sliding_attention" && t != "full_attention") fail("unsupported Gemma 4 layer type " + t);
      s = t == "sliding_attention";
    } else {
      s = pattern <= 0 || (i % pattern) != pattern - 1;
    }
    c.swa.push_back(s);
    s ? ++c.n_swa : ++c.n_full;
  }
  // per_layer_config {"5": {"head_dim": 512, "num_key_value_heads": 1}, ...}:
  // the global layers' head size and KV heads (one geometry for all of them;
  // the sliding layers keep head_dim and num_key_value_heads).
  if (const json::Value* plc = tc.get("per_layer_config"); plc && plc->is_object() && plc->size()) {
    int hd = 0, hkv = 0;
    const json::Object& o = plc->as_object();
    for (size_t e = 0; e < o.size(); ++e) {
      const std::string& key = o.keys[e];
      const json::Value& v = o.vals[e];
      int li = -1;
      try {
        li = std::stoi(key);
      } catch (...) {
      }
      if (li < 0 || li >= c.L || !v.is_object()) fail("Gemma 4 per_layer_config: invalid entry '" + key + "'");
      if (c.swa[size_t(li)]) fail("Gemma 4 per_layer_config: overrides of sliding layers are not supported");
      const int h = int(v.get_int("head_dim", c.HD)), k = int(v.get_int("num_key_value_heads", c.Hkv));
      if ((hd && h != hd) || (hkv && k != hkv)) fail("Gemma 4 per_layer_config: global layers of different geometry");
      hd = h;
      hkv = k;
    }
    c.HDg = hd;
    c.Hkv_g = hkv;
    c.rot_g = int(double(c.HDg) * prf_g) / 2 * 2;
  }
  // End tokens: config.json's eos_token_id (a list for the instruction-tuned models) and text_config's.
  auto add_eos = [&](const json::Value* e) {
    if (!e) return;
    if (e->is_int()) c.eos_ids.push_back(int(e->as_int()));
    else if (e->is_array())
      for (const auto& x : e->as_array())
        if (x.is_int()) c.eos_ids.push_back(int(x.as_int()));
  };
  add_eos(root.get("eos_token_id"));
  add_eos(tc.get("eos_token_id"));
  if (const json::Value* gc = root.get("generation_config"); gc && gc->is_object()) add_eos(gc->get("eos_token_id"));
  std::sort(c.eos_ids.begin(), c.eos_ids.end());
  c.eos_ids.erase(std::unique(c.eos_ids.begin(), c.eos_ids.end()), c.eos_ids.end());
  c.eos_token_id = int(tc.get_int("eos_token_id", 1));
  return c;
}

// LFM2 / LFM2-VL: config.json of an lfm2 checkpoint or the text_config of
// an lfm2_vl one, read as transformers' Lfm2Config reads it.
inline bool is_lfm2_type(const std::string& t) { return t == "lfm2" || t == "lfm2_vl"; }

inline Config config_from_lfm2(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.lfm2 = true;
  c.D = int(tc.get_int("hidden_size", 0));
  c.L = int(tc.get_int("num_hidden_layers", 0));
  c.H = int(tc.get_int("num_attention_heads", 0));
  c.Hkv = int(tc.get_int("num_key_value_heads", 0));
  c.HD = c.H ? int(tc.get_int("head_dim", c.D / c.H)) : 0;
  c.rot = c.HD;
  c.Hk = c.Hv = 0;
  // The MLP width as Lfm2MLP sizes it (block_auto_adjust_ff_dim: 2/3, times the
  // multiplier, up to a multiple of block_multiple_of); the loader checks it
  // against the tensors.
  int I = int(tc.get_int("intermediate_size", tc.get_int("block_ff_dim", 0)));
  if (tc.get_bool("block_auto_adjust_ff_dim", false)) {
    I = int(2 * I / 3);
    if (const json::Value* mlt = tc.get("block_ffn_dim_multiplier"); mlt && mlt->is_number())
      I = int(mlt->as_double() * I);
    const int mo = int(tc.get_int("block_multiple_of", 256));
    I = mo * ((I + mo - 1) / mo);
  }
  c.I = I;
  c.V = int(tc.get_int("vocab_size", 0));
  c.eps = float(tc.get_double("norm_eps", 1e-5));
  const json::Value* rp = tc.get("rope_parameters");
  c.theta = rp && rp->is_object() ? rp->get_double("rope_theta", 1e6) : tc.get_double("rope_theta", 1e6);
  if (rp && rp->is_object() && rp->get_string("rope_type", "default") != "default")
    fail("unsupported LFM2 RoPE type " + rp->get_string("rope_type", ""));
  c.conv_k = int(tc.get_int("conv_L_cache", 3));
  if (tc.get_bool("conv_bias", false)) fail("LFM2 convolutions with a bias are not supported");
  const json::Value* tie = tc.get("tie_word_embeddings");
  if (!tie || !tie->is_bool()) tie = root.get("tie_word_embeddings");
  c.tie = !tie || !tie->is_bool() || tie->as_bool();
  // Layer types: the config's list, else full_attn_idxs.
  c.linear.assign(size_t(c.L), true);
  if (const json::Value* types = tc.get("layer_types"); types && types->is_array() && types->size() == size_t(c.L)) {
    for (int i = 0; i < c.L; ++i) {
      const std::string t = (*types)[size_t(i)].as_string();
      if (t != "conv" && t != "full_attention") fail("unsupported LFM2 layer type " + t);
      c.linear[size_t(i)] = t == "conv";
    }
  } else if (const json::Value* fa = tc.get("full_attn_idxs"); fa && fa->is_array()) {
    for (const json::Value& x : fa->as_array())
      if (x.is_int() && x.as_int() >= 0 && x.as_int() < c.L) c.linear[size_t(x.as_int())] = false;
  } else {
    fail("LFM2 config without layer_types");
  }
  c.n_full = c.n_linear = 0;
  for (bool lin : c.linear) lin ? ++c.n_linear : ++c.n_full;
  auto add_eos = [&](const json::Value* e) {
    if (!e) return;
    if (e->is_int()) c.eos_ids.push_back(int(e->as_int()));
    else if (e->is_array())
      for (const auto& x : e->as_array())
        if (x.is_int()) c.eos_ids.push_back(int(x.as_int()));
  };
  add_eos(root.get("eos_token_id"));
  add_eos(tc.get("eos_token_id"));
  std::sort(c.eos_ids.begin(), c.eos_ids.end());
  c.eos_ids.erase(std::unique(c.eos_ids.begin(), c.eos_ids.end()), c.eos_ids.end());
  c.eos_token_id = c.eos_ids.empty() ? -1 : c.eos_ids[0];
  return c;
}

// LFM2-VL's SigLIP2 NaFlex tower and projector (no layer norm before it).
inline VisionConfig vision_from_lfm2(const json::Value& root) {
  VisionConfig v;
  const json::Value* vcp = root.get("vision_config");
  if (!vcp || !vcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (vc.get_string("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh")
    fail("unsupported vision activation " + vc.get_string("hidden_act", ""));
  if (root.get_string("projector_hidden_act", "gelu") != "gelu")
    fail("unsupported projector activation " + root.get_string("projector_hidden_act", ""));
  if (root.get_bool("projector_use_layernorm", false)) fail("LFM2-VL projectors with a layer norm are not supported yet");
  if (!root.get_bool("projector_bias", true)) fail("LFM2-VL projectors without biases are not supported");
  if (root.get_int("vision_feature_layer", -1) != -1) fail("LFM2-VL: only the last vision layer's features are supported");
  const json::Value* tcp = root.get("text_config");
  v.siglip = true;
  v.depth = int(vc.get_int("num_hidden_layers", 0));
  v.D = int(vc.get_int("hidden_size", 0));
  v.I = int(vc.get_int("intermediate_size", 0));
  v.heads = int(vc.get_int("num_attention_heads", 0));
  v.patch = int(vc.get_int("patch_size", 16));
  v.in_ch = int(vc.get_int("num_channels", 3));
  v.n_pos = int(vc.get_int("num_patches", 256));
  v.eps = float(vc.get_double("layer_norm_eps", 1e-6));
  v.tps = 1;
  v.merge = int(root.get_int("downsample_factor", 2));
  v.proj = int(root.get_int("projector_hidden_size", 0));
  v.out = tcp && tcp->is_object() ? int(tcp->get_int("hidden_size", 0)) : 0;
  v.present = v.depth > 0;
  return v;
}

// LingSante's vision_config (qwen3_moe_vit): a dense Qwen3-VL tower with disable_merger_proj and no
// DeepStack mergers; the projector (linear_proj) maps 4 D to the text width through a hidden of the
// text width (docs/lingsante.md 2).
inline VisionConfig vision_from_ling(const json::Value& root) {
  VisionConfig v;
  const json::Value* vcp = root.get("vision_config");
  const json::Value* tcp = root.get("text_config");
  if (!vcp || !vcp->is_object() || !tcp || !tcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (vc.get_string("model_type", "") != "qwen3_moe_vit") fail("LingSante: vision model_type is not qwen3_moe_vit");
  if (!vc.get_bool("disable_merger_proj", false)) fail("LingSante: towers with a merger MLP are not supported");
  if (const json::Value* ds = vc.get("deepstack_visual_indexes"); ds && ds->is_array() && ds->size())
    fail("LingSante: towers with DeepStack mergers are not supported");
  if (vc.get_string("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh")
    fail("unsupported vision activation " + vc.get_string("hidden_act", ""));
  v.ling = true;
  v.depth = int(vc.get_int("depth", 0));
  v.D = int(vc.get_int("hidden_size", 0));
  v.I = int(vc.get_int("intermediate_size", 0));
  v.heads = int(vc.get_int("num_heads", 0));
  v.patch = int(vc.get_int("patch_size", 16));
  v.tps = int(vc.get_int("temporal_patch_size", 2));
  v.merge = int(vc.get_int("spatial_merge_size", 2));
  v.in_ch = int(vc.get_int("in_channels", 3));
  v.n_pos = int(vc.get_int("num_position_embeddings", 0));
  v.out = int(tcp->get_int("hidden_size", 0));
  v.proj = v.out;  // linear_proj.0: [text hidden][4 D] (checked against the tensor at load)
  v.present = v.depth > 0;
  return v;
}

// Muse Glimmer 1.5's perception encoder (transformers' MuseGlimmerVisionModel, MuseGlimmerVisionAdapter
// and vision_projection; VisionConfig::muse): config.json's vision_config, out_hidden_size and projector_*.
// Video (patch_temporal frames per group, video_compression_ratio pooling) is not read: images only.
inline VisionConfig vision_from_muse(const json::Value& root) {
  VisionConfig v;
  const json::Value* vcp = root.get("vision_config");
  const json::Value* tcp = root.get("text_config");
  if (!vcp || !vcp->is_object() || !tcp || !tcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (vc.get_string("hidden_act", "gelu") != "gelu" || root.get_string("projector_hidden_act", "gelu") != "gelu")
    fail("Muse Glimmer: unsupported vision activation (gelu expected)");
  v.muse = true;
  v.depth = int(vc.get_int("num_hidden_layers", 0));
  v.D = int(vc.get_int("hidden_size", 0));
  v.I = int(vc.get_int("intermediate_size", 0));
  v.heads = int(vc.get_int("num_attention_heads", 0));
  v.patch = int(vc.get_int("patch_size", 14));
  v.tps = int(vc.get_int("patch_temporal", 2));
  v.merge = int(vc.get_int("merge_size", 2));
  v.eps = float(vc.get_double("layer_norm_eps", 1e-5));
  const int ph = int(vc.get_int("pos_emb_height", 32)), pw = int(vc.get_int("pos_emb_width", 32));
  if (ph != pw) fail("Muse Glimmer: non-square vision position tables are not supported");
  v.n_pos = ph * pw;
  v.window = ph;  // window_size = pos_emb_height * patch_size pixels
  v.muse_ij = vc.get_bool("use_ij_pos_encoding", false);
  v.rope_theta = 10000.0;
  if (const json::Value* rp = vc.get("rope_parameters"); rp && rp->is_object()) v.rope_theta = rp->get_double("rope_theta", 10000.0);
  v.proj = int(root.get_int("projector_hidden_size", 0));
  v.out = int(tcp->get_int("hidden_size", 0));
  if (root.get_int("out_hidden_size", 0) != int64_t(v.D) * v.merge * v.merge)
    fail("Muse Glimmer: out_hidden_size differs from the pixel shuffle's width (merge_size^2 x hidden_size)");
  if (v.merge != 2) fail("Muse Glimmer: only merge_size 2 is supported");
  const json::Value* lt = vc.get("layer_types");
  if (!lt || !lt->is_array()) fail("Muse Glimmer: vision_config.layer_types missing");
  for (const json::Value& t : lt->as_array()) {
    const std::string k = t.as_string();
    if (k != "full_attention" && k != "window_attention") fail("Muse Glimmer: unknown vision layer type " + k);
    v.full.push_back(k == "full_attention" ? 1 : 0);
  }
  v.present = v.depth > 0;
  return v;
}

// MiniCPM-OCR's tower and merger (transformers' MiniCPMOcrVisionModel and
// MiniCPMOcrMerger with downsample_mode "4x": the ViT window merger after
// insert_layer_id is skipped, one 2x2 merge round).
inline VisionConfig vision_from_minicpm(const json::Value& root) {
  VisionConfig v;
  const json::Value* vcp = root.get("vision_config");
  if (!vcp || !vcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (vc.get_string("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh")
    fail("unsupported vision activation " + vc.get_string("hidden_act", ""));
  if (root.get_string("downsample_mode", "16x") != "4x")
    fail("MiniCPM-OCR: only downsample_mode \"4x\" is supported (the window-attention merger of \"16x\" is not)");
  if (root.get_int("merger_times", 1) != 1) fail("MiniCPM-OCR: only one merge round (merger_times 1) is supported");
  if (const json::Value* k = root.get("merge_kernel_size"); k && k->is_array() &&
      (k->size() != 2 || (*k)[0].as_int() != 2 || (*k)[1].as_int() != 2))
    fail("MiniCPM-OCR: only a 2x2 merge kernel is supported");
  const json::Value* tcp = root.get("text_config");
  v.siglip = v.minicpm = true;
  v.depth = int(vc.get_int("num_hidden_layers", 0));
  v.D = int(vc.get_int("hidden_size", 0));
  v.I = int(vc.get_int("intermediate_size", 0));
  v.heads = int(vc.get_int("num_attention_heads", 0));
  v.patch = int(vc.get_int("patch_size", 14));
  v.in_ch = int(vc.get_int("num_channels", 3));
  const int side = int(vc.get_int("image_size", 980)) / v.patch;
  v.n_pos = side * side;
  v.eps = float(vc.get_double("layer_norm_eps", 1e-6));
  v.tps = 1;
  v.merge = 2;
  v.proj = 4 * v.D;
  v.out = tcp && tcp->is_object() ? int(tcp->get_int("hidden_size", 0)) : 0;
  v.present = v.depth > 0;
  return v;
}

// deepstack: the decoder adds DeepStack features (qwen3_omni.h); other
// families refuse towers that have them.
inline VisionConfig vision_from_mlx(const json::Value& root0, bool deepstack = false) {
  VisionConfig v;
  const json::Value* bcp = root0.get("backbone_config");
  const json::Value& root = bcp && bcp->is_object() ? *bcp : root0;
  const json::Value* vcp = root.get("vision_config");
  if (!vcp || !vcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (const json::Value* ds = vc.get("deepstack_visual_indexes"); ds && ds->is_array() && ds->size()) {
    if (!deepstack) fail("vision towers with deepstack features are not supported");
    for (const auto& n : ds->as_array()) v.deepstack.push_back(int(n.as_int()));
  }
  const std::string act = vc.get_string("hidden_act", "gelu_pytorch_tanh");
  if (act != "gelu_pytorch_tanh") fail("unsupported vision activation " + act);
  v.depth = int(vc.get_int("depth", 0));
  v.D = int(vc.get_int("hidden_size", 0));
  v.I = int(vc.get_int("intermediate_size", 0));
  v.heads = int(vc.get_int("num_heads", 0));
  v.out = int(vc.get_int("out_hidden_size", 0));
  v.patch = int(vc.get_int("patch_size", 16));
  v.tps = int(vc.get_int("temporal_patch_size", 2));
  v.merge = int(vc.get_int("spatial_merge_size", 2));
  v.in_ch = int(vc.get_int("in_channels", 3));
  v.n_pos = int(vc.get_int("num_position_embeddings", 0));
  v.present = v.depth > 0;
  return v;
}

// Gemma 4 unified's vision_config (gemma4_unified_vision): transformers'
// defaults where a key is missing. model_patch_size must be patch_size x
// pooling_kernel_size (as transformers checks).
inline VisionConfig vision_from_gemma_unified(const json::Value& vc, int text_hidden) {
  VisionConfig v;
  v.gemma = v.unified = true;
  v.patch = int(vc.get_int("patch_size", 16));
  v.merge = int(vc.get_int("pooling_kernel_size", 3));
  v.tps = 1;
  if (vc.get_int("model_patch_size", int64_t(v.patch) * v.merge) != int64_t(v.patch) * v.merge)
    fail("Gemma 4 unified vision: model_patch_size is not patch_size x pooling_kernel_size");
  v.D = int(vc.get_int("mm_embed_dim", 3840));
  if (vc.get_int("output_proj_dims", v.D) != v.D) fail("Gemma 4 unified vision: output_proj_dims differs from mm_embed_dim");
  v.n_pos = int(vc.get_int("mm_posemb_size", 1120));
  v.eps = float(vc.get_double("rms_norm_eps", 1e-6));
  v.out = text_hidden;
  v.present = true;
  return v;
}

// Gemma 4's vision_config (gemma4_vision): mlx-vlm's VisionConfig defaults
// where a key is missing.
inline VisionConfig vision_from_gemma(const json::Value& root, int text_hidden) {
  VisionConfig v;
  const json::Value* vcp = root.get("vision_config");
  if (!vcp || !vcp->is_object()) return v;
  const json::Value& vc = *vcp;
  if (vc.get_string("model_type", "") == "gemma4_unified_vision" || root.get_string("model_type", "") == "gemma4_unified")
    return vision_from_gemma_unified(vc, text_hidden);
  const std::string act = vc.get_string("hidden_activation", vc.get_string("hidden_act", "gelu_pytorch_tanh"));
  if (act != "gelu_pytorch_tanh") fail("unsupported Gemma 4 vision activation " + act);
  if (vc.get_bool("use_clipped_linears", false))
    fail("Gemma 4 vision towers with clipped linears (use_clipped_linears) are not supported");
  v.gemma = true;
  v.depth = int(vc.get_int("num_hidden_layers", 16));
  v.D = int(vc.get_int("hidden_size", 768));
  v.I = int(vc.get_int("intermediate_size", 3072));
  v.heads = int(vc.get_int("num_attention_heads", 12));
  if (vc.get_int("num_key_value_heads", v.heads) != v.heads) fail("Gemma 4 vision: grouped KV heads are not supported");
  if (const json::Value* hd = vc.get("head_dim"); hd && hd->is_int() && hd->as_int() * v.heads != v.D)
    fail("Gemma 4 vision: head_dim x heads differs from the hidden size");
  v.out = text_hidden;
  v.patch = int(vc.get_int("patch_size", 16));
  v.tps = 1;
  v.merge = int(vc.get_int("pooling_kernel_size", 3));
  v.n_pos = int(vc.get_int("position_embedding_size", 10240));
  v.eps = float(vc.get_double("rms_norm_eps", 1e-6));
  v.standardize = vc.get_bool("standardize", false);
  if (const json::Value* rp = vc.get("rope_parameters"); rp && rp->is_object()) v.rope_theta = rp->get_double("rope_theta", 100.0);
  v.present = v.depth > 0;
  return v;
}

// ---------------------------------------------------------------- GGUF
inline Config config_from_gguf(const GGUFFile& f) {
  const std::string arch = f.get_string("general.architecture", "qwen35");
  const std::string a = arch + ".";
  Config c;
  c.D = int(f.get_int(a + "embedding_length", 0));
  c.I = int(f.get_int(a + "feed_forward_length", 0));
  if (arch == "qwen35moe" || arch == "qwen4exp") {
    c.E = int(f.get_int(a + "expert_count", 0));
    c.k = int(f.get_int(a + "expert_used_count", 0));
    c.Ie = int(f.get_int(a + "expert_feed_forward_length", 0));
    c.I_shared = int(f.get_int(a + "expert_shared_feed_forward_length", 0));
  }
  // Trailing next-token-prediction (MTP) blocks are not decoder layers.
  c.L = int(f.get_int(a + "block_count", 0) - f.get_int(a + "nextn_predict_layers", 0));
  c.H = int(f.get_int(a + "attention.head_count", 0));
  c.Hkv = int(f.get_int(a + "attention.head_count_kv", 0));
  c.HD = int(f.get_int(a + "attention.key_length", 256));
  c.eps = float(f.get_float(a + "attention.layer_norm_rms_epsilon", 1e-6));
  c.theta = f.get_float(a + "rope.freq_base", 1e7);
  c.rot = int(f.get_int(a + "rope.dimension_count", 64));
  c.conv_k = int(f.get_int(a + "ssm.conv_kernel", 4));
  const int state = int(f.get_int(a + "ssm.state_size", 128));
  c.Dk = c.Dv = state;
  c.Hk = int(f.get_int(a + "ssm.group_count", 0));
  c.Hv = int(f.get_int(a + "ssm.time_step_rank", 0));
  if (state && f.get_int(a + "ssm.inner_size", 0) != int64_t(c.Hv) * state)
    fail("GGUF: ssm.inner_size does not match value heads x state size");
  const GGUFFile::Tensor* emb = f.find("token_embd.weight");
  if (!emb || emb->dims.size() != 2) fail("GGUF: token_embd.weight missing");
  c.V = int(emb->dims[1]);
  c.tie = f.find("output.weight") == nullptr;
  c.tiled_heads = true;
  // llama.cpp runs qwen35 with interleaved M-RoPE (imrope).
  c.set_mrope(f.get_ints(a + "rope.dimension_sections"), true);
  c.set_layers(int(f.get_int(a + "full_attention_interval", 4)), nullptr);
  c.eos_token_id = int(f.get_int("tokenizer.ggml.eos_token_id", -1));
  if (arch == "qwen4exp") {
    // llama.cpp's qwen4exp keys (conversion/qwen4exp.py); the output gate is
    // sigmoid in every Qwen4-Exp checkpoint and the indexer has one key head.
    c.q4 = true;
    c.hc = int(f.get_int(a + "hyper_connection.count", 0));
    c.hc_rank = int(f.get_int(a + "hyper_connection.low_rank", 0));
    c.idx_heads = int(f.get_int(a + "attention.indexer.head_count", 0));
    c.idx_hd = int(f.get_int(a + "attention.indexer.key_length", 0));
    c.idx_budget = int(f.get_int(a + "attention.indexer.top_k", 0));
    for (int64_t r : f.get_ints(a + "attention.compress_ratios"))
      if (r > 0) c.idx_ratio = int(r);
    if (const GGUFFile::Tensor* k = f.find("blk.3.indexer.k_proj.weight"); k && k->dims.size() == 2 && c.idx_hd)
      c.idx_kv = int(k->dims[1] / c.idx_hd);
    const std::vector<int64_t> ple = f.get_ints(a + "ple.layers");
    if (ple.size() == 1) c.ple_layer = int(ple[0]);  // zero-indexed here
    c.ngram = int(f.get_int(a + "ple.ngram_size", 0));
    c.ngram_heads = int(f.get_int(a + "ple.heads_per_ngram", 0));
    c.ple_conv_k = int(f.get_int(a + "ple.conv_kernel", 0));
    // The n-gram hash restarts on this id (the MLX text config's eos_token_id).
    c.eos_token_id = int(f.get_int(a + "ple.eos_token_id", c.eos_token_id));
    c.gate_sigmoid = true;
    c.qk_eps = 1e-6f / float(c.Dk);
    const std::vector<int64_t> ratios = f.get_ints(a + "attention.compress_ratios");
    if (int(ratios.size()) >= c.L) {  // full-attention layers carry the indexer's ratio
      c.linear.clear();
      c.n_full = c.n_linear = 0;
      for (int i = 0; i < c.L; ++i) {
        const bool l = ratios[size_t(i)] == 0;
        c.linear.push_back(l);
        l ? ++c.n_linear : ++c.n_full;
      }
    }
  }
  return c;
}

// Gemma 4 from llama.cpp's gemma4 GGUF metadata: per-layer KV head
// counts and sliding flags, the two head sizes and RoPE bases, and the
// global layers' rope_freqs factors (1 for rotated pairs, 1e30 for the
// others: their count gives the proportional RoPE's rotated dims).
inline Config config_from_gemma_gguf(const GGUFFile& f) {
  const std::string a = "gemma4.";
  Config c;
  c.gemma = true;
  c.tie = f.find("output.weight") == nullptr;
  c.D = int(f.get_int(a + "embedding_length", 0));
  c.I = int(f.get_int(a + "feed_forward_length", 0));
  c.L = int(f.get_int(a + "block_count", 0));
  c.H = int(f.get_int(a + "attention.head_count", 0));
  c.HD = int(f.get_int(a + "attention.key_length_swa", 256));
  c.HDg = int(f.get_int(a + "attention.key_length", 512));
  if (f.get_int(a + "attention.value_length_swa", c.HD) != c.HD || f.get_int(a + "attention.value_length", c.HDg) != c.HDg)
    fail("GGUF gemma4: value heads of another width than the keys are not supported");
  c.eps = float(f.get_float(a + "attention.layer_norm_rms_epsilon", 1e-6));
  c.window = int(f.get_int(a + "attention.sliding_window", 0));
  c.theta = f.get_float(a + "rope.freq_base_swa", 1e4);
  c.theta_g = f.get_float(a + "rope.freq_base", 1e6);
  c.softcap = float(f.get_float(a + "final_logit_softcapping", 0.0));
  c.embed_scale = float(std::sqrt(double(c.D)));
  if (f.get_int(a + "embedding_length_per_layer_input", 0) > 0 || f.get_int(a + "attention.shared_kv_layers", 0) > 0)
    fail("Gemma 4 models with per-layer input embeddings or KV-shared layers (E2B, E4B) are not supported yet");
  c.E = int(f.get_int(a + "expert_count", 0));
  if (c.E) {
    c.k = int(f.get_int(a + "expert_used_count", 0));
    c.Ie = int(f.get_int(a + "expert_feed_forward_length", 0));
  }
  const std::vector<int64_t> kv = f.get_ints(a + "attention.head_count_kv");
  const std::vector<int64_t> pattern = f.get_ints(a + "attention.sliding_window_pattern");
  if (int(pattern.size()) != c.L) fail("GGUF gemma4: attention.sliding_window_pattern does not list every layer");
  c.linear.assign(size_t(c.L), false);
  c.n_full = c.n_swa = 0;
  for (int i = 0; i < c.L; ++i) {
    const bool s = pattern[size_t(i)] != 0;
    c.swa.push_back(s);
    s ? ++c.n_swa : ++c.n_full;
    const int h = kv.size() == size_t(c.L) ? int(kv[size_t(i)]) : int(f.get_int(a + "attention.head_count_kv", 0));
    int& want = s ? c.Hkv : c.Hkv_g;
    if (want && want != h) fail("GGUF gemma4: KV head counts differ between layers of one kind");
    want = h;
  }
  // K = V: the global layers have no value projection.
  for (int i = 0; i < c.L; ++i)
    if (!c.swa[size_t(i)]) {
      c.k_eq_v = f.find("blk." + std::to_string(i) + ".attn_v.weight") == nullptr;
      break;
    }
  c.rot = c.HD;
  c.rot_g = c.HDg;
  if (const GGUFFile::Tensor* rf = f.find("rope_freqs.weight"); rf && rf->type == 0 && rf->dims.size() == 1) {
    const float* x = reinterpret_cast<const float*>(f.data(*rf));
    int n = 0;
    while (n < int(rf->dims[0]) && x[n] < 1e10f) ++n;
    for (int i = n; i < int(rf->dims[0]); ++i)
      if (x[i] < 1e10f) fail("GGUF gemma4: rope_freqs rotates pairs after an unrotated one");
    for (int i = 0; i < n; ++i)
      if (x[i] != 1.0f) fail("GGUF gemma4: rope_freqs scales a rotated pair (not the proportional RoPE)");
    c.rot_g = 2 * n;
  }
  const GGUFFile::Tensor* emb = f.find("token_embd.weight");
  if (!emb || emb->dims.size() != 2) fail("GGUF: token_embd.weight missing");
  c.V = int(emb->dims[1]);
  c.eos_token_id = int(f.get_int("tokenizer.ggml.eos_token_id", -1));
  // End of turn ids as the HF configs list them (the Gemma 4 vocabulary's
  // <eos>, <turn|> and <|tool_response>, which ends a turn that wrote a call).
  c.eos_ids = {1, 106, 50};
  if (c.eos_token_id >= 0 && std::find(c.eos_ids.begin(), c.eos_ids.end(), c.eos_token_id) == c.eos_ids.end())
    c.eos_ids.push_back(c.eos_token_id);
  std::sort(c.eos_ids.begin(), c.eos_ids.end());
  return c;
}

// Spark-X2.5 / X2.6 from llama.cpp's spark2_5 GGUF metadata (XHToken's
// Spark-X2.6-1.7B-GGUF and -4B-GGUF): the checkpoint config_from_spark
// reads from config.json. rope.freq_base / dimension_count are the full
// layers' (theta_g, rot_g), the _swa keys the sliding layers' (theta, rot);
// the norms are stored as they are (no Gemma +1) and attn_qkv stays fused.
inline Config config_from_spark_gguf(const GGUFFile& f) {
  const std::string a = "spark2_5.";
  Config c;
  c.gemma = c.spark = true;
  c.D = int(f.get_int(a + "embedding_length", 0));
  c.I = int(f.get_int(a + "feed_forward_length", 0));
  c.L = int(f.get_int(a + "block_count", 0));
  c.H = int(f.get_int(a + "attention.head_count", 0));
  c.Hkv = c.Hkv_g = int(f.get_int(a + "attention.head_count_kv", 0));
  c.HD = c.HDg = int(f.get_int(a + "attention.key_length", 256));
  if (f.get_int(a + "attention.value_length", c.HD) != c.HD) fail("GGUF spark2_5: value heads of another width than the keys");
  c.eps = float(f.get_float(a + "attention.layer_norm_rms_epsilon", 1e-6));
  c.window = int(f.get_int(a + "attention.sliding_window", 0));
  c.Hk = c.Hv = 0;
  c.theta_g = f.get_float(a + "rope.freq_base", 1e4);
  c.theta = f.get_float(a + "rope.freq_base_swa", c.theta_g);
  c.rot_g = int(f.get_int(a + "rope.dimension_count", c.HD));
  c.rot = int(f.get_int(a + "rope.dimension_count_swa", c.HD));
  c.tie = f.find("output.weight") == nullptr;
  for (const char* k : {"attn_q.weight", "attn_q_norm.weight", "attn_qkv.bias", "ffn_up.bias"})
    if (f.find(std::string("blk.0.") + k)) fail(std::string("GGUF spark2_5: unexpected tensor blk.0.") + k);
  const std::vector<int64_t> pattern = f.get_ints(a + "attention.sliding_window_pattern");
  if (int(pattern.size()) != c.L) fail("GGUF spark2_5: attention.sliding_window_pattern does not list every layer");
  c.linear.assign(size_t(c.L), false);
  c.swa.clear();
  c.n_full = c.n_swa = 0;
  for (int i = 0; i < c.L; ++i) {
    const bool s = pattern[size_t(i)] != 0;
    c.swa.push_back(s);
    s ? ++c.n_swa : ++c.n_full;
  }
  const GGUFFile::Tensor* emb = f.find("token_embd.weight");
  if (!emb || emb->dims.size() != 2) fail("GGUF: token_embd.weight missing");
  c.V = int(emb->dims[1]);
  c.eos_token_id = int(f.get_int("tokenizer.ggml.eos_token_id", -1));
  if (c.eos_token_id >= 0) c.eos_ids.push_back(c.eos_token_id);
  return c;
}

// Gemma 4's mmproj (llama.cpp clip, projector gemma4v; gemma4uv: the
// unified 12B's embedder, which has no blocks).
inline VisionConfig vision_from_gemma_gguf(const GGUFFile& f, int text_hidden) {
  VisionConfig v;
  if (!f.get_int("clip.has_vision_encoder", 0)) return v;
  if (f.get_string("clip.vision.projector_type", "") == "gemma4uv") {
    v.gemma = v.unified = v.chw = true;
    v.D = int(f.get_int("clip.vision.embedding_length", 0));
    v.out = int(f.get_int("clip.vision.projection_dim", 0));
    if (v.out != text_hidden) fail("mmproj: projection width differs from the model's hidden size");
    v.patch = int(f.get_int("clip.vision.patch_size", 16));
    v.tps = 1;
    v.merge = 3;  // the HF configs' pooling_kernel_size: 48-pixel patches
    v.eps = float(f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6));
    const GGUFFile::Tensor* pos = f.find("v.position_embd.weight");
    if (!pos || pos->dims.size() != 3 || pos->dims[2] != 2) fail("mmproj: Gemma 4 unified position table missing");
    v.n_pos = int(pos->dims[1]);
    v.present = true;
    return v;
  }
  v.gemma = true;
  v.depth = int(f.get_int("clip.vision.block_count", 0));
  v.D = int(f.get_int("clip.vision.embedding_length", 0));
  v.I = int(f.get_int("clip.vision.feed_forward_length", 0));
  v.heads = int(f.get_int("clip.vision.attention.head_count", 0));
  v.out = int(f.get_int("clip.vision.projection_dim", 0));
  if (v.out != text_hidden) fail("mmproj: projection width differs from the model's hidden size");
  v.patch = int(f.get_int("clip.vision.patch_size", 16));
  v.tps = 1;
  v.merge = 3;  // llama.cpp's gemma4v pools 3 x 3 patches (the HF configs' pooling_kernel_size)
  v.eps = float(f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6));
  const GGUFFile::Tensor* pos = f.find("v.position_embd.weight");
  if (!pos || pos->dims.size() != 3 || pos->dims[2] != 2) fail("mmproj: Gemma 4 position tables missing");
  v.n_pos = int(pos->dims[1]);
  v.standardize = f.find("v.std_bias") != nullptr;
  v.present = v.depth > 0;
  return v;
}

inline VisionConfig vision_from_gguf(const GGUFFile& f) {
  VisionConfig v;
  if (!f.get_int("clip.has_vision_encoder", 0)) return v;
  for (int64_t flag : f.get_ints("clip.vision.is_deepstack_layers"))
    if (flag) fail("mmproj with deepstack features is not supported");
  v.depth = int(f.get_int("clip.vision.block_count", 0));
  v.D = int(f.get_int("clip.vision.embedding_length", 0));
  v.I = int(f.get_int("clip.vision.feed_forward_length", 0));
  v.heads = int(f.get_int("clip.vision.attention.head_count", 0));
  v.out = int(f.get_int("clip.vision.projection_dim", 0));
  v.patch = int(f.get_int("clip.vision.patch_size", 16));
  v.merge = int(f.get_int("clip.vision.spatial_merge_size", 2));
  v.eps = float(f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6));
  v.tps = f.find("v.patch_embd.weight.1") ? 2 : 1;
  const GGUFFile::Tensor* pos = f.find("v.position_embd.weight");
  if (!pos || pos->dims.size() != 2) fail("mmproj: position embedding missing");
  v.n_pos = int(pos->dims[1]);
  if (!f.get_int("clip.use_gelu", 1)) fail("mmproj: unsupported vision activation");
  v.present = v.depth > 0;
  return v;
}

}  // namespace espetero::native
