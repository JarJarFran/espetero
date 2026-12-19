// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Muse Glimmer 1.5 checkpoints (`muse_glimmer`: meta-models/Muse-Glimmer-1.5-30B;
// docs/muse_glimmer.md) as transformers writes them (BF16, model.language_model.*
// beside the vision tower's model.vision_tower.*, lm_head.weight) and as
// espetero quantize writes them (EQ or MLX affine, the MLX names
// language_model.model.* and language_model.lm_head.weight, norms as stored);
// a bare text model (`muse_glimmer_text`) is read under model.*. The decoder runs Gemma 4's
// layer loop (gemma.h with Config::muse): per layer [q; k; v; gate] as one
// projection (the in_proj runs), o_proj, a SwiGLU MLP (gate and up rows
// interleaved) and four centred RMSNorms, whose weights are stored as 1 + w.
// The final norm is a plain RMSNorm (x * w). Semantics of transformers'
// models/muse_glimmer (Apache 2.0, THIRD_PARTY_NOTICES.md).
#pragma once

namespace espetero::native {

// One decoder layer (prefix `p`, e.g. "model.language_model.layers.3.").
inline Layer load_mg_layer(Model& m, const WeightSource& src, const std::string& p, int li, int index_in_kind) {
  const Config& c = m.cfg;
  Layer L;
  L.linear = false;
  L.swa = c.swa[size_t(li)];
  L.index_in_kind = index_in_kind;
  // MuseGlimmerTextCenteredRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w)
  L.in_norm = vec(m, src, p + "input_layernorm.weight", c.D, 1.0f);
  L.post_norm = vec(m, src, p + "post_attention_layernorm.weight", c.D, 1.0f);
  L.pre_ffn = vec(m, src, p + "pre_feedforward_layernorm.weight", c.D, 1.0f);
  L.post_ffn = vec(m, src, p + "post_feedforward_layernorm.weight", c.D, 1.0f);
  L.I = c.I;
  Arena tmp(m.dev);
  const std::string a = p + "self_attn.";
  const int qd = c.H * c.HD, kvd = c.kv_dim();
  const std::vector<HostMat> parts = {host_mat(m, tmp, src, a + "q_proj.weight", qd, c.D),
                                      host_mat(m, tmp, src, a + "k_proj.weight", kvd, c.D),
                                      host_mat(m, tmp, src, a + "v_proj.weight", kvd, c.D),
                                      host_mat(m, tmp, src, a + "gate_proj.weight", qd, c.D)};
  HostMat out = host_mat(m, tmp, src, a + "o_proj.weight", c.D, qd);
  HostMat gate = host_mat(m, tmp, src, p + "mlp.gate_proj.weight", c.I, c.D);
  HostMat up = host_mat(m, tmp, src, p + "mlp.up_proj.weight", c.I, c.D);
  HostMat down = host_mat(m, tmp, src, p + "mlp.down_proj.weight", c.D, c.I);
  // Gate and up fuse (rows interleaved for the SwiGLU epilogue) when they share a layout.
  const bool same_layout = gate.dense || up.dense ||
                           (gate.q.bits == up.q.bits && gate.q.src_bits == up.q.src_bits &&
                            gate.q.scale_mode == up.q.scale_mode && gate.q.group == up.q.group &&
                            gate.q.half_scales == up.q.half_scales);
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
  return L;
}

// RoPE (sliding layers): inv_freq[d] = theta^(-2d / HD) for the pairs (d, d + HD/2).
inline void load_muse(Model& m, const WeightSource& src) {
  Config& c = m.cfg;
  c.validate();
  std::string pre = "model.";
  for (const char* p : {"model.language_model.", "language_model.model."})
    if (src.has(std::string(p) + "embed_tokens.weight")) pre = p;
  if (!src.has(pre + "embed_tokens.weight")) fail("expected a muse_glimmer checkpoint (model.language_model.embed_tokens.weight)");
  const std::string lm_head = pre == "language_model.model." ? "language_model.lm_head.weight" : "lm_head.weight";
  {
    Arena tmp(m.dev);
    load_embedding(m, tmp, src, pre + "embed_tokens.weight");  // raw rows: run_forest applies the embedding's norm
    id<MTLCommandBuffer> cb = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    const std::string head = c.tie ? pre + "embed_tokens.weight" : lm_head;
    m.lm_head = finish(m, e, tmp, host_mat(m, tmp, src, head, c.V, c.D), false, "lm_head");
    [e endEncoding];
    commit_wait(cb);
  }
  m.final_norm = vec(m, src, pre + "norm.weight", c.D);
  int nf = 0, ns = 0;
  for (int i = 0; i < c.L; ++i)
    m.layers.push_back(load_mg_layer(m, src, pre + "layers." + std::to_string(i) + ".", i, c.swa[size_t(i)] ? ns++ : nf++));
  std::vector<float> f(size_t(c.HD / 2));
  for (int d = 0; d < c.HD / 2; ++d) f[size_t(d)] = float(1.0 / std::pow(c.theta, double(2 * d) / double(c.HD)));
  m.inv_freq = m.arena->copy(f.data(), f.size() * 4);
  m.g4_bidi = 0;  // causal everywhere, image rows included (create_causal_mask / create_sliding_window_causal_mask)
}

}  // namespace espetero::native
