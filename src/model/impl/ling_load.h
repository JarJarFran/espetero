// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante-3.1-air-VL (`bailing_moe_v3_vl`) checkpoints as tools/lingsante_convert.py writes
// them (docs/lingsante.md 3, 5): names under model. (word_embeddings, layers.N.attention.*,
// mlp.gate.{weight, expert_bias}, mlp.shared_experts.*, mlp.switch_mlp.* stacked [E, out, in],
// norm), an untied lm_head; matrices MLX affine (8-bit attention / MLPs / head, 6- or 4-bit
// experts) or bf16 where the converter keeps them. The forward pass is in ling.h.
#pragma once

namespace espetero::native {

// The SwiGLU limit of a layer as the epilogues' function constant (kAct 16 + L, 10_gemm.metal
// glu_mul): 0 when the layer has none. Integral limits only (the checkpoint's are 4, 5 and 7).
inline int ling_act(float lim, const std::string& what) {
  if (lim <= 0.0f) return 0;
  const int L = int(std::lround(lim));
  if (std::fabs(lim - float(L)) > 1e-6f || L < 1 || L > 239) fail(what + ": SwiGLU limit " + std::to_string(lim) + " is not an integer of 1 .. 239");
  return 16 + L;
}

inline Layer load_ling_layer(Model& m, const WeightSource& src, int li, int index_in_kind) {
  const Config& c = m.cfg;
  const std::string p = "model.layers." + std::to_string(li) + ".";
  const std::string a = p + "attention.";
  Layer L;
  L.linear = c.linear[size_t(li)];
  L.index_in_kind = index_in_kind;
  L.in_norm = vec(m, src, p + "input_layernorm.weight", c.D);
  L.post_norm = vec(m, src, p + "post_attention_layernorm.weight", c.D);
  Arena tmp(m.dev);
  std::vector<HostMat> parts;
  HostMat out;
  const int Hd = c.H * 128;  // KDA and MLA value widths
  if (L.linear) {
    // KDA: one fused projection [q; k; v; f; g; b] (c.lin_ld() columns; b kept bf16 by the converter, so its own run)
    parts = {host_mat(m, tmp, src, a + "q_proj.weight", Hd, c.D), host_mat(m, tmp, src, a + "k_proj.weight", Hd, c.D),
             host_mat(m, tmp, src, a + "v_proj.weight", Hd, c.D), host_mat(m, tmp, src, a + "f_proj.weight", Hd, c.D),
             host_mat(m, tmp, src, a + "g_proj.weight", Hd, c.D), host_mat(m, tmp, src, a + "b_proj.weight", c.H, c.D)};
    out = host_mat(m, tmp, src, a + "o_proj.weight", c.D, Hd);
    // conv taps q | k | v ([C][1][4] each, as Qwen's conv1d)
    std::vector<float> cw;
    for (const char* n : {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}) {
      const std::vector<float> w = src.floats(a + n, size_t(Hd) * size_t(c.conv_k));
      cw.insert(cw.end(), w.begin(), w.end());
    }
    L.conv_w = m.arena->copy(cw.data(), cw.size() * 4);
    L.a_log = vec(m, src, a + "A_log", size_t(c.H));
    L.dt_bias = vec(m, src, a + "dt_bias", size_t(Hd));
    L.gnorm = vec(m, src, a + "o_norm.weight", 128);
  } else {
    // MLA: one fused projection [q (H * 192); kv_a (576); g (H)]
    parts = {host_mat(m, tmp, src, a + "q_proj.weight", c.H * (c.nope + c.rot), c.D),
             host_mat(m, tmp, src, a + "kv_a_proj_with_mqa.weight", c.mla_rank + c.rot, c.D),
             host_mat(m, tmp, src, a + "g_proj.weight", c.H, c.D)};
    out = host_mat(m, tmp, src, a + "dense.weight", c.D, c.H * c.vd);
    L.kv_norm = vec(m, src, a + "kv_a_layernorm.weight", size_t(c.mla_rank));
    // kv_b [H * (nope + vd)][rank]: rows h * 256 + [k_nope 128 | v 128] -> Wk, Wv half [H][128][rank]
    const std::vector<float> kvb = src.floats(a + "kv_b_proj.weight", size_t(c.H) * size_t(c.nope + c.vd) * size_t(c.mla_rank));
    std::vector<__fp16> wk(size_t(c.H) * 128 * size_t(c.mla_rank)), wv(wk.size());
    const size_t R = size_t(c.mla_rank);
    for (int h = 0; h < c.H; ++h)
      for (int d = 0; d < 128; ++d) {
        const float* rk = &kvb[(size_t(h) * 256 + size_t(d)) * R];
        const float* rv = &kvb[(size_t(h) * 256 + 128 + size_t(d)) * R];
        for (size_t j = 0; j < R; ++j) {
          wk[(size_t(h) * 128 + size_t(d)) * R + j] = __fp16(rk[j]);
          wv[(size_t(h) * 128 + size_t(d)) * R + j] = __fp16(rv[j]);
        }
      }
    L.mla_wk = m.arena->copy(wk.data(), wk.size() * 2);
    L.mla_wv = m.arena->copy(wv.data(), wv.size() * 2);
  }
  // MLP: dense SwiGLU (layers < n_dense) or the shared expert of a MoE layer
  const bool moe = li >= c.n_dense;
  const std::string mp = moe ? p + "mlp.shared_experts." : p + "mlp.";
  const int I = moe ? c.I_shared : c.I;
  L.I = I;
  HostMat gate = host_mat(m, tmp, src, mp + "gate_proj.weight", I, c.D);
  HostMat up = host_mat(m, tmp, src, mp + "up_proj.weight", I, c.D);
  HostMat down = host_mat(m, tmp, src, mp + "down_proj.weight", c.D, I);
  if (gate.dense || up.dense || gate.q.bits != up.q.bits || gate.q.group != up.q.group || gate.q.scale_mode != up.q.scale_mode)
    fail(mp + ": gate / up must be quantized alike (the clamp lives in the quantized SwiGLU epilogues)");
  const HostMat gu = interleave_gate_up(tmp, gate, up);
  const std::vector<HostMat> runs = fuse(tmp, parts);
  id<MTLCommandBuffer> cb = [m.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  L.gate_up = finish(m, e, tmp, gu, false, p + "gate_up");
  L.down = finish(m, e, tmp, down, false, p + "down");
  L.out = finish(m, e, tmp, out, false, p + "out");
  for (size_t i = 0; i < runs.size(); ++i) L.in_proj.push_back(finish(m, e, tmp, runs[i], false, p + "in_proj." + std::to_string(i)));
  [e endEncoding];
  commit_wait(cb);
  L.gate_up.q.act = ling_act(moe ? c.lim_s[size_t(li)] : 0.0f, mp + "gate_up");
  if (!moe) return L;
  // routed experts: the router stays bf16 (fp16 here), its expert_bias a float buffer
  {
    Arena xt(m.dev);
    HostMat router = host_mat(m, xt, src, p + "mlp.gate.weight", c.E, c.D);
    HostMat eg = host_mat(m, xt, src, p + "mlp.switch_mlp.gate_proj.weight", c.E * c.Ie, c.D);
    HostMat eu = host_mat(m, xt, src, p + "mlp.switch_mlp.up_proj.weight", c.E * c.Ie, c.D);
    HostMat ed = host_mat(m, xt, src, p + "mlp.switch_mlp.down_proj.weight", c.E * c.D, c.Ie);
    if (eg.dense || eu.dense || ed.dense) fail(p + "mlp.switch_mlp: dense experts (convert with tools/lingsante_convert.py)");
    const HostMat egu = interleave_gate_up(xt, eg, eu);
    id<MTLCommandBuffer> cb2 = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
    L.router = finish(m, e2, xt, router, false, p + "router");
    L.experts_gu = finish(m, e2, xt, egu, false, p + "experts_gu").q;
    L.experts_down = finish(m, e2, xt, ed, false, p + "experts_down").q;
    [e2 endEncoding];
    commit_wait(cb2);
    m.n_dense_mtp += L.router.dense ? 1 : 0;  // (the router reads normalized rows through its own GEMM)
  }
  L.experts_gu.act = ling_act(c.lim_e[size_t(li)], p + "experts_gu");
  L.expert_bias = vec(m, src, p + "mlp.gate.expert_bias", size_t(c.E));
  L.moe = true;
  return L;
}

inline void load_ling(Model& m, const WeightSource& src, const json::Value& root, bool want_vision) {
  Config& c = m.cfg;
  c.validate();
  if (!src.has("model.word_embeddings.weight")) fail("expected a bailing_moe_v3_vl checkpoint (model.word_embeddings.weight)");
  if (c.tie) fail("bailing_moe_v3_vl: tied embeddings are not supported");
  {
    Arena tmp(m.dev);
    load_embedding(m, tmp, src, "model.word_embeddings.weight");
    const HostMat h = host_mat(m, tmp, src, "lm_head.weight", c.V, c.D);
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    m.lm_head = finish(m, e, tmp, h, false, "lm_head");
    [e endEncoding];
    commit_wait(cb);
  }
  m.final_norm = vec(m, src, "model.norm.weight", c.D);
  int nf = 0, nl = 0;
  for (int i = 0; i < c.L; ++i) m.layers.push_back(load_ling_layer(m, src, i, c.linear[size_t(i)] ? nl++ : nf++));
  m.inv_freq = m.arena->alloc(sizeof(float) * size_t(c.rot / 2));
  float* f = (float*)ptr(m.inv_freq);
  for (int i = 0; i < c.rot / 2; ++i) f[i] = float(1.0 / std::pow(c.theta, double(2 * i) / double(c.rot)));
  m.rope_sel = m.arena->copy(c.rope_sel, sizeof(int32_t) * 32);
  // Vision (docs/lingsante.md 2): the Qwen3-VL tower under model.visual., linear_proj as its merger MLP
  // (skipped when the load asks for no vision: the weights are not read).
  const VisionConfig vc = vision_from_ling(root);
  if (vc.present && want_vision) load_vision(m, src, vc, "model.visual.");
}

}  // namespace espetero::native
