// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// MiniCPM5 MoE checkpoints (`minicpm5_moe`: openbmb/MiniCPM5-15B-A2.5B) under
// transformers' names (model.embed_tokens, model.layers.N.{input_layernorm,
// post_attention_layernorm, self_attn.{q,k,v,o}_proj, mlp.*}, model.norm,
// lm_head): the BF16 release, whose per-expert tensors HFSource stacks into
// mlp.switch_mlp.{gate,up,down}_proj [E, out, in], or an EQ / MLX affine
// conversion of it (espetero quantize keeps those names). q_proj holds
// transformers' q_gate_proj rows ([q | gate] per head, 2 H HD); the router
// (mlp.gate.weight) and its e_score_correction_bias stay as the source holds
// them. The forward pass is in minicpm5.h; semantics of transformers'
// models/minicpm5_moe (Apache 2.0, see THIRD_PARTY_NOTICES.md).
#pragma once

namespace espetero::native {

inline bool is_minicpm5_type(const std::string& t) { return t == "minicpm5_moe"; }

// config.json of a minicpm5_moe checkpoint with MiniCPM5MoeConfig's defaults
// where a key is missing; variants the kernels do not run fail here.
inline Config config_from_minicpm5(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Config c;
  c.q3moe = c.mcp5 = true;
  c.D = int(tc.get_int("hidden_size", 2048));
  c.I = int(tc.get_int("intermediate_size", 8192));
  c.L = int(tc.get_int("num_hidden_layers", 28));
  c.H = int(tc.get_int("num_attention_heads", 32));
  c.Hkv = int(tc.get_int("num_key_value_heads", 2));
  c.HD = int(tc.get_int("head_dim", c.H ? c.D / c.H : 0));
  c.V = int(tc.get_int("vocab_size", 130560));
  c.eps = float(tc.get_double("rms_norm_eps", 1e-6));
  c.E = int(tc.get_int("n_routed_experts", tc.get_int("num_local_experts", 160)));
  c.k = int(tc.get_int("num_experts_per_tok", 16));
  c.Ie = int(tc.get_int("moe_intermediate_size", 512));
  c.I_shared = int(tc.get_int("n_shared_experts", 1)) * c.Ie;
  c.n_group = int(tc.get_int("n_group", 1));
  c.topk_group = int(tc.get_int("topk_group", 1));
  c.route_scale = float(tc.get_double("routed_scaling_factor", 3.66));
  // Dense layers: mlp_layer_types when given (a run of "dense" then "sparse"), else first_k_dense_replace.
  c.n_dense = int(tc.get_int("first_k_dense_replace", 1));
  if (const json::Value* lt = tc.get("mlp_layer_types"); lt && lt->is_array()) {
    if (lt->size() != size_t(c.L)) fail("minicpm5_moe: mlp_layer_types has not one entry per layer");
    int nd = 0;
    while (nd < c.L && (*lt)[size_t(nd)].as_string() == "dense") ++nd;
    for (int i = nd; i < c.L; ++i)
      if ((*lt)[size_t(i)].as_string() != "sparse") fail("minicpm5_moe: dense layers after the first sparse one are not supported");
    c.n_dense = nd;
  }
  c.Hk = c.Hv = 0;  // no linear-attention layers
  c.rot = c.HD;     // RoPE over every dim of the head
  const json::Value* rp = tc.get("rope_parameters");
  if (!rp || !rp->is_object()) rp = tc.get("rope_scaling");
  if (rp && !rp->is_object()) rp = nullptr;
  c.theta = rp ? rp->get_double("rope_theta", tc.get_double("rope_theta", 5e6)) : tc.get_double("rope_theta", 5e6);
  if (rp) {
    const std::string type = rp->get_string("rope_type", rp->get_string("type", "default"));
    if (type != "default") fail("minicpm5_moe: unsupported RoPE type " + type);
  }
  const json::Value* tie = tc.get("tie_word_embeddings");
  if (!tie || tie->is_null()) tie = root.get("tie_word_embeddings");
  c.tie = tie && tie->is_bool() ? tie->as_bool() : false;
  c.linear.assign(size_t(c.L), false);
  c.n_full = c.L;
  c.n_linear = 0;
  if (const json::Value* e = tc.get("eos_token_id"); e) {
    if (e->is_int()) c.eos_ids.push_back(int(e->as_int()));
    else if (e->is_array())
      for (const auto& x : e->as_array())
        if (x.is_int()) c.eos_ids.push_back(int(x.as_int()));
  }
  c.eos_token_id = c.eos_ids.empty() ? -1 : c.eos_ids[0];
  if (!tc.get_bool("norm_topk_prob", true)) fail("minicpm5_moe: routers without norm_topk_prob are not supported");
  if (tc.get_bool("attention_bias", false)) fail("minicpm5_moe: attention biases are not supported");
  if (!tc.get_bool("use_gated_attention", true)) fail("minicpm5_moe: attention without the output gate is not supported");
  if (tc.get_string("hidden_act", "silu") != "silu") fail("minicpm5_moe: unsupported activation " + tc.get_string("hidden_act", ""));
  if (tc.get_bool("use_qk_norm", false)) fail("minicpm5_moe: q / k norms are not supported");
  return c;
}

// The kernels: 128-dim heads, GQA groups of 1, 2, 4, 8 or 16 (16: two
// threadgroups of 8 per KV head), ling_route's router (<= 1024 experts, k <= 16).
inline void validate_minicpm5(const Config& c) {
  if (!c.D || !c.I || !c.L || !c.H || !c.Hkv || !c.V || !c.E || !c.k || !c.Ie) fail("incomplete minicpm5_moe configuration");
  if (c.HD != 128) fail("minicpm5_moe: unsupported head dim " + std::to_string(c.HD) + " (128)");
  if (c.H % c.Hkv) fail("minicpm5_moe: unsupported head grouping");
  const int G = c.H / c.Hkv;
  if (G != 1 && G != 2 && G != 4 && G != 8 && G != 16) fail("minicpm5_moe: unsupported GQA group " + std::to_string(G));
  if (c.D % 64 || c.I % 64 || c.Ie % 64 || c.I_shared % 64 || c.E > 1024 || c.k > 16 || c.k > c.E)
    fail("minicpm5_moe: unsupported geometry (widths multiples of 64, experts <= 1024, k <= 16)");
  if (c.n_group < 1 || c.E % c.n_group || c.topk_group < 1 || c.topk_group > c.n_group || c.E / c.n_group < 2)
    fail("minicpm5_moe: unsupported expert groups");
  if (c.n_dense < 0 || c.n_dense > c.L) fail("minicpm5_moe: first_k_dense_replace out of range");
}

// The routed experts of layer `p` and their router. Dense (bf16) experts, as
// the release holds them (espetero quantize's calibration forward), run as
// 8-bit group-64 copies, or exact fp16 with ESPETERO_EXPERTS_F16=1 (the
// 8-row MMA kernels only), as load_experts does for the Qwen3.5 family.
inline void load_minicpm5_experts(Model& m, const WeightSource& src, const std::string& p, Layer& L) {
  const Config& c = m.cfg;
  Arena tmp(m.dev);
  HostMat router = host_mat(m, tmp, src, p + "mlp.gate.weight", c.E, c.D);
  HostMat eg = host_mat(m, tmp, src, p + "mlp.switch_mlp.gate_proj.weight", c.E * c.Ie, c.D);
  HostMat eu = host_mat(m, tmp, src, p + "mlp.switch_mlp.up_proj.weight", c.E * c.Ie, c.D);
  HostMat ed = host_mat(m, tmp, src, p + "mlp.switch_mlp.down_proj.weight", c.E * c.D, c.Ie);
  static const bool experts_f16 = [] {
    const char* v = std::getenv("ESPETERO_EXPERTS_F16");
    return v && *v == '1';
  }();
  id<MTLCommandBuffer> cb = [m.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  L.router = finish(m, e, tmp, router, false, p + "router");
  m.n_dense_mtp += L.router.dense ? 1 : 0;  // routers read the normalized rows through their own GEMM
  if (experts_f16 && eg.dense && eu.dense && ed.dense) {
    const HostMat egu = interleave_gate_up(tmp, eg, eu);
    auto f16_experts = [&](const HostMat& h) {
      const HW d = repack_dense(m, e, h.f16, h.out, h.in);
      QW q;
      q.out = h.out;
      q.in = h.in;
      q.bits = q.src_bits = 16;
      q.wr = q.sb = d.wr;
      q.wr_n = d.wr_n;
      return q;
    };
    L.experts_gu = f16_experts(egu);
    L.experts_down = f16_experts(ed);
    m.moe_fma = false;
    m.moe_down_comb = false;
    m.route_in_gemv = false;
  } else {
    if (eg.dense) eg = requant<8>(tmp, eg);
    if (eu.dense) eu = requant<8>(tmp, eu);
    if (ed.dense) ed = requant<8>(tmp, ed);
    const HostMat egu = interleave_gate_up(tmp, eg, eu);  // every expert's 2 Ie rows stay together (Ie % 64 == 0)
    L.experts_gu = finish(m, e, tmp, egu, false, p + "experts_gu").q;
    L.experts_down = finish(m, e, tmp, ed, false, p + "experts_down").q;
  }
  [e endEncoding];
  commit_wait(cb);
  L.expert_bias = vec(m, src, p + "mlp.gate.e_score_correction_bias", size_t(c.E));
  L.moe = true;
}

inline Layer load_minicpm5_layer(Model& m, const WeightSource& src, int li) {
  const Config& c = m.cfg;
  const std::string p = "model.layers." + std::to_string(li) + ".";
  const std::string a = p + "self_attn.";
  Layer L;
  L.linear = false;
  L.index_in_kind = li;
  L.in_norm = vec(m, src, p + "input_layernorm.weight", c.D);
  L.post_norm = vec(m, src, p + "post_attention_layernorm.weight", c.D);
  const bool moe = li >= c.n_dense;
  if (moe && !src.has(p + "mlp.switch_mlp.gate_proj.weight")) fail(p + "mlp: expected routed experts");
  const std::string mp = moe ? p + "mlp.shared_experts." : p + "mlp.";
  const int I = moe ? c.I_shared : c.I;
  L.I = I;
  {
    Arena tmp(m.dev);
    // [q_gate (2 H HD); k; v] as one projection (q_proj is transformers' q_gate_proj)
    const std::vector<HostMat> parts = {host_mat(m, tmp, src, a + "q_proj.weight", 2 * c.H * c.HD, c.D),
                                        host_mat(m, tmp, src, a + "k_proj.weight", c.kv_dim(), c.D),
                                        host_mat(m, tmp, src, a + "v_proj.weight", c.kv_dim(), c.D)};
    HostMat out = host_mat(m, tmp, src, a + "o_proj.weight", c.D, c.H * c.HD);
    HostMat gate = host_mat(m, tmp, src, mp + "gate_proj.weight", I, c.D);
    HostMat up = host_mat(m, tmp, src, mp + "up_proj.weight", I, c.D);
    HostMat down = host_mat(m, tmp, src, mp + "down_proj.weight", c.D, I);
    // Gate and up fuse (rows interleaved for the SwiGLU epilogue) when they share a layout.
    const bool same_layout = gate.dense || up.dense ||
                             (gate.q.bits == up.q.bits && gate.q.src_bits == up.q.src_bits && gate.q.scale_mode == up.q.scale_mode &&
                              gate.q.group == up.q.group && gate.q.half_scales == up.q.half_scales);
    const HostMat gu = same_layout ? interleave_gate_up(tmp, gate, up) : HostMat{};
    const std::vector<HostMat> runs = fuse(tmp, parts);
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    auto dn = [&](const char* k) { return m.dense_mats.count(k) > 0; };
    if (same_layout) {
      L.gate_up = finish(m, e, tmp, gu, dn("gate_up"), p + "gate_up");
    } else {
      L.gate = finish(m, e, tmp, gate, dn("gate_up"), p + "gate");
      L.up = finish(m, e, tmp, up, dn("gate_up"), p + "up");
      m.split_mlp = true;
    }
    L.down = finish(m, e, tmp, down, dn("down"), p + "down");
    L.out = finish(m, e, tmp, out, dn("out"), p + "out");
    for (size_t i = 0; i < runs.size(); ++i)
      L.in_proj.push_back(finish(m, e, tmp, runs[i], dn("in_proj"), p + "in_proj." + std::to_string(i)));
    [e endEncoding];
    commit_wait(cb);
  }
  if (moe) load_minicpm5_experts(m, src, p, L);
  return L;
}

inline void load_minicpm5(Model& m, const WeightSource& src) {
  Config& c = m.cfg;
  validate_minicpm5(c);
  if (!src.has("model.embed_tokens.weight")) fail("expected a minicpm5_moe checkpoint (model.embed_tokens.weight)");
  {
    Arena tmp(m.dev);
    load_embedding(m, tmp, src, "model.embed_tokens.weight");
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    const std::string head = c.tie ? "model.embed_tokens.weight" : "lm_head.weight";
    m.lm_head = finish(m, e, tmp, host_mat(m, tmp, src, head, c.V, c.D), false, "lm_head");
    [e endEncoding];
    commit_wait(cb);
  }
  m.final_norm = vec(m, src, "model.norm.weight", c.D);
  for (int i = 0; i < c.L; ++i) m.layers.push_back(load_minicpm5_layer(m, src, i));
  // RoPE: inv_freq[d] = theta^(-2d / HD) for the pairs (d, d + HD/2); every frequency on the token position.
  std::vector<float> f(size_t(c.HD / 2));
  for (int d = 0; d < c.HD / 2; ++d) f[size_t(d)] = float(1.0 / std::pow(c.theta, double(2 * d) / double(c.HD)));
  m.inv_freq = m.arena->copy(f.data(), f.size() * 4);
  const std::vector<int32_t> sel(size_t(std::max(32, c.HD / 2)), 0);
  m.rope_sel = m.arena->copy(sel.data(), sel.size() * 4);
}

}  // namespace espetero::native
