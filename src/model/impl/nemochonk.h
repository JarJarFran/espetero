// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// NemoChonk (mistralai/NemoChonk-Nano-95B-A7B-Preview and NemoChonk-Flash-422B-A24B-Preview: Mistral's "Mistral
// Large 5" architecture): the configuration read from params.json and what the loader has to know about the
// consolidated checkpoint (docs/nemochonk.md). The model itself is nemochonk_model.h.
//
// params.json, not config.json: hybrid_layer_pattern spells the decoder as sublayers, a mixer (M: Gated
// DeltaProduct, *: sparse MQA) followed by an optional FFN (-: dense, E: MoE); a mixer and its FFN make one
// block. The consolidated tensors are numbered by sublayer (`layers.<sublayer>.`): a mixer's weights under its
// own index, a dense FFN's under its own, a MoE's (router, latent projections, shared and routed experts) under
// its mixer's index.
#pragma once

#include <cmath>

#include "dsv4.h"  // ds4::Ckpt: the safetensors index, pread; TInfo

namespace espetero::native::nemochonk {

enum Mixer : int { kGdp = 0, kAttn = 1 };
enum Ffn : int { kNone = 0, kDense = 1, kMoe = 2 };

struct Block {
  int mixer = kGdp, ffn = kNone;
  int mi = -1, fi = -1;  // sublayers of the mixer and the FFN
  int fw = -1;           // the sublayer whose index holds the FFN's weights
};

struct Cfg {
  int D = 3072, V = 262144, n_sub = 72;
  float eps = 1e-5f;
  std::vector<Block> blocks;
  // wide residual: S streams, retention 1 - max_forget * sigmoid(-logit)
  int S = 3;
  float max_forget = 0.1f;
  // Gated DeltaProduct: gH heads of gK-wide q / k and gV-wide v, gJ Householder steps per token
  int gH = 24, gK = 128, gV = 64, gJ = 3, conv = 4;
  float g_lb = -INFINITY;  // log-decay lower bound (decay.lower_bound; none: -inf)
  // sparse MQA (NoPE, one KV head) and its lightning indexer
  int H = 16, HD = 256, IH = 4, IHD = 128, ITOPK = 2048;
  float idx_eps = 1e-6f;
  // FFNs: dense, shared expert, routed experts in the latent space
  int I_dense = 12288, E = 512, K = 10, LAT = 768, IE = 4096, NSH = 1;
  float route_scale = 3.16f, clamp = 16.0f;
  bool logit_bias = false;  // router_bias_space "logit" (Flash): the bias is added to the logits, not the scores
  // the MTP head (a sparse-MQA + MoE block on one residual stream)
  int n_mtp = 1, mtp_depth = 3;
  bool mtp_shortcut = false;  // mtp.shortcut_moe (Nano): the MTP block's routed experts read its normed input, else the FFN input
  // vision (Pixtral's encoder, the patch merger, the adapter)
  bool vision = false;
  int v_layers = 30, v_D = 2048, v_I = 6144, v_heads = 16, v_patch = 14, v_max = 1540, v_merge = 2, v_ch = 3;
  float v_theta = 10000.0f;
  int img_tok = 10, img_break = 12, img_end = 13;
  int bos = 1, eos = 2, pad = 11;

  int count(int mixer) const {
    int n = 0;
    for (const Block& b : blocks) n += b.mixer == mixer;
    return n;
  }
  int n_moe() const {
    int n = 0;
    for (const Block& b : blocks) n += b.ffn == kMoe;
    return n;
  }
};

inline Cfg read_cfg(const json::Value& p) {
  Cfg c;
  auto need = [&](const json::Value* v, const char* what) -> const json::Value& {
    if (!v || !v->is_object()) fail(std::string("nemochonk: params.json has no ") + what);
    return *v;
  };
  c.D = int(p.get_int("dim", c.D));
  c.V = int(p.get_int("vocab_size", c.V));
  c.eps = float(p.get_double("norm_eps", c.eps));
  c.H = int(p.get_int("n_heads", c.H));
  c.HD = int(p.get_int("head_dim", c.HD));
  c.I_dense = int(p.get_int("hidden_dim", c.I_dense));
  if (p.get_int("n_kv_heads", 1) != 1) fail("nemochonk: n_kv_heads != 1 (the sparse MQA has one KV head)");
  if (p.get_string("nope", "nope") != "nope") fail("nemochonk: attention with RoPE is not supported (nope)");
  if (p.get_string("ffn_type", "squared_relu") != "squared_relu") fail("nemochonk: ffn_type is not squared_relu");
  c.clamp = float(p.get_double("squared_relu_tanh_clamp_scale", c.clamp));
  // the blocks
  const std::string pat = p.get_string("hybrid_layer_pattern", "");
  c.n_sub = int(p.get_int("n_layers", int(pat.size())));
  if (pat.empty() || int(pat.size()) != c.n_sub) fail("nemochonk: hybrid_layer_pattern does not match n_layers");
  for (int i = 0; i < int(pat.size()); ++i) {
    const char ch = pat[size_t(i)];
    if (ch == 'M' || ch == '*') {
      Block b;
      b.mixer = ch == 'M' ? kGdp : kAttn;
      b.mi = i;
      c.blocks.push_back(b);
    } else if (ch == '-' || ch == 'E') {
      if (c.blocks.empty() || c.blocks.back().ffn != kNone) fail("nemochonk: an FFN sublayer without its mixer in the pattern");
      Block& b = c.blocks.back();
      b.ffn = ch == '-' ? kDense : kMoe;
      b.fi = i;
      b.fw = ch == '-' ? i : b.mi;
    } else {
      fail(std::string("nemochonk: unknown sublayer '") + ch + "' in hybrid_layer_pattern");
    }
  }
  // Gated DeltaProduct
  const json::Value& g = need(p.get("gdp"), "gdp");
  c.gH = int(g.get_int("n_qk_heads", c.gH));
  if (g.get_int("n_v_heads", c.gH) != c.gH) fail("nemochonk: gdp n_v_heads != n_qk_heads");
  c.gK = int(g.get_int("qk_head_dim", c.gK));
  c.gV = int(g.get_int("v_head_dim", c.gV));
  c.gJ = int(g.get_int("num_householder", c.gJ));
  c.conv = int(g.get_int("conv_kernel_size", c.conv));
  if (c.gK != 128 || c.gV > 128 || c.gV % 32 || c.conv != 4) fail("nemochonk: gdp geometry not supported (qk 128, v <= 128, conv 4)");
  if (g.get_string("output_gate", "mamba2") != "mamba2") fail("nemochonk: gdp output_gate is not mamba2");
  if (const json::Value* d = g.get("decay"); d && d->is_object()) {
    if (d->get_string("activation", "softplus") != "softplus") fail("nemochonk: gdp decay activation is not softplus");
    if (const json::Value* lb = d->get("lower_bound"); lb && lb->is_number()) c.g_lb = float(lb->as_double());
  }
  // wide residual
  const json::Value& r = need(p.get("residual"), "residual");
  const json::Value& wr = need(r.get("wide_residual"), "residual.wide_residual");
  c.S = int(wr.get_int("num_residuals", c.S));
  if (wr.get_bool("wide_embedding", false)) fail("nemochonk: wide_embedding is not supported");
  if (const json::Value* rt = wr.get("retention"); rt && rt->is_object()) c.max_forget = float(rt->get_double("max_forget", c.max_forget));
  if (c.S < 1 || c.S > 8) fail("nemochonk: num_residuals out of range");
  // sparse MQA indexer
  const json::Value& d = need(p.get("dsa"), "dsa");
  c.ITOPK = int(d.get_int("topk", c.ITOPK));
  c.IH = int(d.get_int("n_heads", c.IH));
  c.IHD = int(d.get_int("head_dim", c.IHD));
  c.idx_eps = float(d.get_double("norm_eps", c.idx_eps));
  if (d.get_int("rope_head_dim", 0) != 0) fail("nemochonk: indexer with RoPE is not supported");
  if (c.IH > 32 || c.IHD != 128) fail("nemochonk: indexer geometry not supported (<= 32 heads of 128)");
  if (c.HD != 256) fail("nemochonk: attention head_dim != 256 (the latent attention kernel holds [k 256 | v 256])");
  // MoE
  const json::Value& m = need(p.get("moe"), "moe");
  c.E = int(m.get_int("num_experts", c.E));
  c.K = int(m.get_int("num_experts_per_tok", c.K));
  c.route_scale = float(m.get_double("routed_scale", c.route_scale));
  c.IE = int(m.get_int("expert_hidden_dim", c.IE));
  c.LAT = int(m.get_int("expert_latent_dim", c.LAT));
  c.NSH = int(m.get_int("num_shared_experts", c.NSH));
  c.logit_bias = m.get_string("router_bias_space", "score") == "logit";
  if (m.get_string("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID") fail("nemochonk: moe renorm_strategy is not NORMALIZED_SIGMOID");
  if (m.get_int("num_expert_groups", 1) != 1) fail("nemochonk: grouped routing is not supported");
  if (!m.get_bool("shortcut_moe_pos1", true) || !m.get_bool("expert_latent_rms_norm", true))
    fail("nemochonk: only the shortcut latent MoE with its latent RMSNorm is supported");
  if (!m.get_bool("use_load_balancing_bias", true)) fail("nemochonk: a router without load-balancing bias is not supported");
  if (c.E > 512 || c.K > 16) fail("nemochonk: more than 512 experts or 16 per token");
  // MTP
  if (const json::Value* t = p.get("mtp"); t && t->is_object()) {
    c.n_mtp = int(t->get_int("n_layers", c.n_mtp));
    c.mtp_depth = int(t->get_int("depth", c.mtp_depth));
    if (t->get_string("norm_strategy", "megatron") != "megatron") fail("nemochonk: mtp norm_strategy is not megatron");
    if (!t->get_bool("is_moe", true)) fail("nemochonk: an MTP block without MoE is not supported");
    c.mtp_shortcut = t->get_bool("shortcut_moe", false);
    if (const json::Value* md = t->get("dsa"); md && md->is_object())
      if (md->get_int("n_heads", c.IH) != c.IH || md->get_int("head_dim", c.IHD) != c.IHD || md->get_int("topk", c.ITOPK) != c.ITOPK)
        fail("nemochonk: the MTP block's indexer differs from the trunk's");
  } else {
    c.n_mtp = 0;
  }
  // vision
  if (const json::Value* v = p.get("vision_encoder"); v && v->is_object()) {
    c.vision = true;
    c.v_layers = int(v->get_int("num_hidden_layers", c.v_layers));
    c.v_D = int(v->get_int("hidden_size", c.v_D));
    c.v_I = int(v->get_int("intermediate_size", c.v_I));
    c.v_heads = int(v->get_int("num_attention_heads", c.v_heads));
    c.v_patch = int(v->get_int("patch_size", c.v_patch));
    c.v_max = int(v->get_int("max_image_size", c.v_max));
    c.v_merge = int(v->get_int("spatial_merge_size", c.v_merge));
    c.v_ch = int(v->get_int("num_channels", c.v_ch));
    c.v_theta = float(v->get_double("rope_theta", c.v_theta));
    c.img_tok = int(v->get_int("image_token_id", c.img_tok));
    c.img_break = int(v->get_int("image_break_token_id", c.img_break));
    c.img_end = int(v->get_int("image_end_token_id", c.img_end));
  }
  return c;
}

inline std::string sub_prefix(int sub) { return "layers." + std::to_string(sub) + "."; }

// The checkpoint: params.json and the consolidated shards.
struct Index {
  ds4::Ckpt ck;
  Cfg c;
  void open(const std::string& dir) {
    c = read_cfg(json::parse(read_file(dir + "/params.json")));
    ck.open(dir, false, "consolidated.safetensors.index.json");
  }
};

}  // namespace espetero::native::nemochonk
