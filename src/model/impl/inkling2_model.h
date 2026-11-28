// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Inkling 2 (inkling2_loop: thinkingmachines' TML-d24-varloop-research and
// Inkling 2 Mini) on Metal, docs/inkling2.md. Text only. Read from the
// release's safetensors as they are: bf16 / fp32 tensors, NVFP4 experts in
// layers 0-19 and MXFP8 experts in layers 20-23 (kernels/87_inkling2.metal).
//
// The model (transformers' Inkling2LoopTextModel, the semantics this file
// follows): 24 layers in 4 attention-residual blocks of 6; layers (i + 1) % 6
// == 0 attend over the whole context, the others over the last 1024 tokens;
// no RoPE: a hidden-state conditioned relative-position bias over distances
// [0, 1024), per-token attention sinks, an output gate, L2-clipped queries and
// keys, short causal convolutions on K and V (input-dependent taps on the full
// layers) and on the attention and MLP outputs; every layer reads its input as
// an attention over the outputs of the earlier blocks. MoE 128 x top-8
// (sigmoid router with a bias, weights normalized x 8, softcapped SwiGLU).
//
// The loop: layers 6-17 run `passes` times. Each later pass restarts from the
// output of layer 5 and mixes, through rank-64 gates on its q / k / v / MLP
// inputs, messages read from the previous pass (its layer-12 input and its
// output). Every visit of a layer is a virtual layer with its own KV cache and
// convolution states: prelude 0-5 (virtual 0-5), pass k of layer l in 6-17
// (6 + 12 k + l - 6), coda 18-23 (6 + 12 passes + l - 18). A sequence (slot)
// has its own pass count, fixed from its first token (TreeSpec::loop_passes,
// else the load default).
#pragma once

#include "glm5_model.h"  // glm5::Enc; ds4::Ckpt (the safetensors reader)

namespace espetero::native::inkling2 {

using glm5::Enc;

// ---------------------------------------------------------------- config
struct Cfg {
  int D = 2304, L = 24, V = 201024, Vu = 200058;
  int H = 24, KVH = 8, HD = 128, d_rel = 16, rel_extent = 1024, window = 1024;
  int E = 128, K = 8, I = 1152, conv = 4, block = 6;
  int loop_lo = 6, loop_hi = 18, passes = 3, gate_rank = 64;
  bool varloop = false;
  float eps = 1e-6f, qk_clip = 22.627417f, rel_clip = 8.0f, log_alpha = 0.1f, log_floor = 8192.0f;
  float logit_cap = 30.0f, gate_cap = 4.0f, up_cap = 25.0f, route_scale = 8.0f;
  std::vector<char> full;  // per layer
  int eos = 200006;

  bool is_loop(int l) const { return l >= loop_lo && l < loop_hi; }
  int nloop() const { return loop_hi - loop_lo; }
  int virt(int l, int pass, int np) const {
    if (l < loop_lo) return l;
    if (l < loop_hi) return loop_lo + pass * nloop() + (l - loop_lo);
    return loop_lo + np * nloop() + (l - loop_hi);
  }
  int nvirt(int np) const { return L + (np - 1) * nloop(); }
};

inline Cfg read_cfg(const json::Value& root) {
  const json::Value* tcp = root.get("text_config");
  const json::Value& tc = tcp && tcp->is_object() ? *tcp : root;
  Cfg c;
  c.D = int(tc.get_int("hidden_size", c.D));
  c.L = int(tc.get_int("num_hidden_layers", c.L));
  c.V = int(tc.get_int("vocab_size", c.V));
  c.Vu = int(tc.get_int("unpadded_vocab_size", c.V));
  c.H = int(tc.get_int("num_attention_heads", c.H));
  c.KVH = int(tc.get_int("num_key_value_heads", c.KVH));
  c.HD = int(tc.get_int("head_dim", c.HD));
  c.d_rel = int(tc.get_int("d_rel", c.d_rel));
  c.rel_extent = int(tc.get_int("rel_extent", c.rel_extent));
  c.window = int(tc.get_int("sliding_window_size", c.window));
  c.E = int(tc.get_int("n_routed_experts", c.E));
  c.K = int(tc.get_int("num_experts_per_tok", c.K));
  c.I = int(tc.get_int("intermediate_size", c.I));
  c.conv = int(tc.get_int("sconv_kernel_size", c.conv));
  c.block = int(tc.get_int("n_layers_per_attn_res_block", c.block));
  c.eps = float(tc.get_double("rms_norm_eps", c.eps));
  c.qk_clip = float(tc.get_double("qk_l2_clip_threshold", c.qk_clip));
  c.rel_clip = float(tc.get_double("rel_l2_clip_threshold", c.rel_clip));
  c.log_alpha = float(tc.get_double("log_scaling_alpha", c.log_alpha));
  c.log_floor = float(tc.get_double("log_scaling_n_floor", c.log_floor));
  c.logit_cap = float(tc.get_double("final_logit_softcapping", c.logit_cap));
  c.gate_cap = float(tc.get_double("mlp_gate_softcap", c.gate_cap));
  c.up_cap = float(tc.get_double("mlp_up_softcap", c.up_cap));
  c.route_scale = float(tc.get_double("route_scale", c.route_scale));
  if (const json::Value* lc = tc.get("loop_config"); lc && lc->is_object()) {
    c.loop_lo = int(lc->get_int("core_start", c.loop_lo));
    c.loop_hi = int(lc->get_int("core_end", c.loop_hi));
    c.passes = int(lc->get_int("num_passes", c.passes));
    c.gate_rank = int(lc->get_int("gate_rank", c.gate_rank));
    c.varloop = lc->get_bool("is_varloop", false);
  }
  if (root.get("eos_token_id") && root.get("eos_token_id")->is_number()) c.eos = int(root.get_int("eos_token_id", c.eos));
  // full-attention layers: those not in local_layer_ids (default (i + 1) % 6 == 0)
  c.full.assign(size_t(c.L), 0);
  std::vector<int> local;
  if (const json::Value* a = tc.get("local_layer_ids"); a && a->is_array())
    for (const json::Value& x : a->as_array()) local.push_back(int(x.as_int()));
  for (int l = 0; l < c.L; ++l)
    c.full[size_t(l)] = local.empty() ? char((l + 1) % 6 == 0) : char(std::find(local.begin(), local.end(), l) == local.end());
  if (c.HD != 128 || c.d_rel != 16 || c.conv != 4 || c.K > 8 || c.E > 512 || c.H % c.KVH)
    fail("inkling2: unsupported geometry (head_dim 128, d_rel 16, conv 4, top-k <= 8 expected)");
  if (c.loop_lo <= 0 || c.loop_lo % c.block || c.loop_hi % c.block || c.loop_hi > c.L || c.L % c.block)
    fail("inkling2: loop range must be whole attention-residual blocks");
  return c;
}

enum Fmt : int { kBF16 = 2, kF32 = 3 };
struct Mat {
  int fmt = kBF16, N = 0, K = 0;
  Buf w;
};
struct XW {  // one layer's routed experts: [E][N][..] codes and scales (NVFP4: K/2 bytes + K/16 e4m3; MXFP8: K + K/32 e8m0)
  int fmt = 0;  // 0 NVFP4, 1 MXFP8
  Buf w13, s13, w2, s2;
  std::vector<float> f13, f2;  // per-expert factors (NVFP4: amax / outer_scale_denominator; MXFP8: 1)
  Buf f13g, f2g;               // the same on the GPU
  uint64_t w13_e = 0, s13_e = 0, w2_e = 0, s2_e = 0;  // bytes per expert
};
struct LayerW {
  bool full = false, loop = false, boundary = false;
  Mat q, k, v, o;            // q: [wq | gate | wr | sink] stacked; k / v: [w | weight_proj] (full layers)
  int qn = 0, kn = 0;        // rows of q / k (v as k)
  Buf q_scale, rel_scale, proj;
  Buf ksw, vsw;              // conv taps: static [C][4]; full layers static_w [4][C]
  Buf attn_conv, mlp_conv;   // [D][4]
  Buf in_norm, q_norm, k_norm, v_norm, post_norm;
  Buf attn_q, mlp_q;         // block-residual queries (1 or 3 x D), (D)
  int attn_nq = 0;
  Mat router;
  Buf bias;
  XW x;
  Mat cdown[4], cforget[4], cgain[4];  // loop controllers: q (attn), k, v, mlp
};

// A sequence: per virtual layer the KV caches (fp32 [cap][KVH * 128]) and the convolution states
// (fp32 [3][C] for k, v, the attention output, the MLP output).
struct Seq {
  bool used = false;
  int len = 0, passes = 0, nv = 0;
  std::vector<id<MTLBuffer>> kc, vc, cs;
};

class DevModel {
 public:
  DevModel(const std::string& dir, const std::string& kernels, int max_ctx, int slots, int max_rows, int max_reads, int passes,
           int eager = 0) {
    ck_.open(dir);
    c_ = read_cfg(json::parse(read_file(dir + "/config.json")));
    passes_ = passes > 0 ? passes : c_.passes;
    max_ctx_ = max_ctx;
    T_ = std::max(16, std::min(max_rows, max_ctx));
    max_reads_ = std::max(1, std::min(max_reads, T_));
    rt_.init(kernels);
    rt_.serial = true;
    const auto t0 = Clock::now();
    load();
    const double wgb = double(rt_.arena->total()) / 1e9;
    alloc_common();
    seqs_.resize(size_t(std::max(1, slots)));
    for (int i = 0; i < int(seqs_.size()); ++i)
      if (eager <= 0 || i < eager) alloc_seq(seqs_[size_t(i)], passes_);
    ensure_scratch(T_);
    std::fprintf(stderr, "inkling2: %.2f GB of weights (%.1f s); %d passes by default (%s, trained %s); GPU allocations %.1f GB\n", wgb,
                 ms_since(t0) / 1e3, passes_, c_.varloop ? "variable loop" : "fixed loop", std::to_string(c_.passes).c_str(),
                 double([rt_.dev currentAllocatedSize]) / 1e9);
  }

  const Cfg& cfg() const { return c_; }
  int passes() const { return passes_; }
  int nseq() const { return int(seqs_.size()); }
  Seq& seq(int i) {
    Seq& q = seqs_.at(size_t(i));
    if (q.kc.empty()) alloc_seq(q, passes_);
    return q;
  }
  const Seq& seq(int i) const { return seqs_.at(size_t(i)); }
  int max_ctx() const { return max_ctx_; }
  int max_rows() const { return T_; }
  int max_reads() const { return max_reads_; }
  size_t seq_bytes(int np) const { return seq_bytes_for(np); }
  size_t weight_bytes() const { return rt_.arena->total(); }
  Runtime& rt() { return rt_; }
  double gpu_ms() const { return gpu_ms_; }

  // An empty sequence with `np` loop passes (0: the default).
  void reset(Seq& q, int np = 0) {
    np = np > 0 ? np : passes_;
    if (np > 64) fail("inkling2: at most 64 loop passes");
    if (q.nv < c_.nvirt(np)) alloc_seq(q, np);
    for (int v = 0; v < c_.nvirt(np); ++v) std::memset([q.cs[size_t(v)] contents], 0, [q.cs[size_t(v)] length]);
    q.len = 0, q.passes = np;
  }
  void fork(Seq& d, const Seq& s) {
    if (&d == &s) return;
    const int np = s.passes > 0 ? s.passes : passes_;
    if (d.nv < c_.nvirt(np)) alloc_seq(d, np);
    auto cp = [](id<MTLBuffer> dst, id<MTLBuffer> src, size_t n) {
      if (src && n) parallel_copy([dst contents], [src contents], n);
    };
    const size_t row = size_t(c_.KVH) * 128 * 4;
    for (int v = 0; v < c_.nvirt(np); ++v) {
      const bool full = vfull(v, np);
      const size_t n = full ? size_t(s.len) * row : [s.kc[size_t(v)] length];
      cp(d.kc[size_t(v)], s.kc[size_t(v)], n);
      cp(d.vc[size_t(v)], s.vc[size_t(v)], n);
      cp(d.cs[size_t(v)], s.cs[size_t(v)], [s.cs[size_t(v)] length]);
    }
    d.len = s.len, d.passes = np;
  }
  std::vector<std::pair<id<MTLBuffer>, size_t>> state_parts(const Seq& q, int len) const {
    std::vector<std::pair<id<MTLBuffer>, size_t>> out;
    const int np = q.passes > 0 ? q.passes : passes_;
    const size_t row = size_t(c_.KVH) * 128 * 4;
    for (int v = 0; v < c_.nvirt(np); ++v) {
      const size_t n = vfull(v, np) ? size_t(len) * row : [q.kc[size_t(v)] length];
      out.push_back({q.kc[size_t(v)], n});
      out.push_back({q.vc[size_t(v)], n});
      out.push_back({q.cs[size_t(v)], [q.cs[size_t(v)] length]});
    }
    return out;
  }

  // n tokens continuing q in passes of up to max_rows rows; `logits` (when given) gets the last `nlog` rows'
  // logits [nlog][Vu] (they must lie in the last pass).
  void forward(Seq& q, const int32_t* toks, int n, float* logits, int nlog, const std::string& dump_dir = "") {
    if (q.passes <= 0) reset(q);
    for (int i = 0; i < n;) {
      const int m = std::min(T_, n - i);
      const bool last = i + m == n;
      if (last && logits && (nlog > m || nlog > max_reads_)) fail("inkling2: readouts span more than one pass or max_reads");
      pass(q, toks + i, m, last ? logits : nullptr, std::min(nlog, m), dump_dir);
      i += m;
    }
  }

 private:
  ds4::Ckpt ck_;
  Cfg c_;
  int passes_ = 3, max_ctx_ = 4096, T_ = 1024, max_reads_ = 64;
  // routed experts on the GPU without a readback up to this many (token, expert) assignments (ESPETERO_INKLING_GPU_ROUTE)
  bool attn8_ = !std::getenv("ESPETERO_INKLING_ATTN8") || std::atoi(std::getenv("ESPETERO_INKLING_ATTN8")) != 0;  // blocked prefill attention
  int gemm_min_ = std::getenv("ESPETERO_INKLING_GEMM_MIN") ? std::atoi(std::getenv("ESPETERO_INKLING_GEMM_MIN")) : 16;  // rows from which dense projections use the GEMM
  int gpu_route_max_ = std::getenv("ESPETERO_INKLING_GPU_ROUTE") ? std::atoi(std::getenv("ESPETERO_INKLING_GPU_ROUTE")) : 64;
  std::vector<Seq> seqs_;
  Runtime rt_;
  std::vector<LayerW> L;
  Buf embed_, embed_norm_, norm_, final_q_, msg_q_;
  Mat head_;
  double gpu_ms_ = 0;
  id<MTLBuffer> ident_ = nil, ones_ = nil;
  int T_cap_ = 0;
  // pass scratch (fp32 rows): see pass()
  id<MTLBuffer> ids_ = nil, pos_ = nil, H_ = nil, PRE_ = nil, ST_ = nil, X3_ = nil, MSG_ = nil, QG_ = nil, KG_ = nil, VG_ = nil,
                KC_ = nil, VC_ = nil, AO_ = nil, A_ = nil, RES_ = nil, XM_ = nil, CM_ = nil, NC_ = nil, G64_ = nil, F_ = nil, GG_ = nil,
                RL_ = nil, RSEL_ = nil, RW_ = nil, XR_ = nil, P1_ = nil, P2_ = nil, Y_ = nil, LOG_ = nil, XF_ = nil, XS_ = nil, ZX_ = nil;

  bool vfull(int v, int np) const {  // the virtual layer's physical layer is a full-attention one
    for (int l = 0; l < c_.L; ++l)
      for (int k = 0; k < (c_.is_loop(l) ? np : 1); ++k)
        if (c_.virt(l, k, np) == v) return c_.full[size_t(l)];
    return false;
  }
  int swa_cap() const { return c_.window + T_; }
  size_t seq_bytes_for(int np) const {
    size_t b = 0;
    const size_t row = size_t(c_.KVH) * 128 * 4, cs = size_t(3) * (2 * c_.KVH * 128 + 2 * c_.D) * 4;
    for (int v = 0; v < c_.nvirt(np); ++v) b += 2 * row * size_t(vfull(v, np) ? max_ctx_ : swa_cap()) + cs;
    return b;
  }

  // ---------------------------------------------------------------- loading
  const ds4::TInfo& t(const std::string& n) const { return ck_.at(n); }
  Buf raw(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    Buf b = rt_.arena->alloc(size_t(ti.nbytes));
    ck_.read(ti, ptr(b));
    return b;
  }
  std::vector<float> floats(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    std::vector<uint8_t> tmp(size_t(ti.nbytes));
    ck_.read(ti, tmp.data());
    std::vector<float> f;
    if (ti.dtype == "BF16") {
      f.resize(tmp.size() / 2);
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(reinterpret_cast<const uint16_t*>(tmp.data())[i]);
    } else if (ti.dtype == "F32") {
      f.resize(tmp.size() / 4);
      std::memcpy(f.data(), tmp.data(), tmp.size());
    } else {
      fail("inkling2: " + n + ": " + ti.dtype + " is not a float tensor");
    }
    return f;
  }
  Buf vecf(const std::string& n) {
    const std::vector<float> f = floats(n);
    return rt_.arena->copy(f.data(), f.size() * 4);
  }
  Buf vecf(const std::vector<float>& f) { return rt_.arena->copy(f.data(), f.size() * 4); }
  // bf16 matrices stacked along their rows (one shared input)
  Mat bf16cat(const std::vector<std::string>& ns) {
    int N = 0, Kd = -1;
    size_t bytes = 0;
    for (const auto& x : ns) {
      const ds4::TInfo& ti = t(x);
      if (ti.dtype != "BF16" || ti.shape.size() != 2) fail("inkling2: " + x + " is not a bf16 matrix");
      if (Kd >= 0 && Kd != int(ti.shape[1])) fail("inkling2: stacked matrices of different widths");
      Kd = int(ti.shape[1]);
      N += int(ti.shape[0]);
      bytes += size_t(ti.nbytes);
    }
    Buf b = rt_.arena->alloc(bytes);
    size_t o = 0;
    for (const auto& x : ns) {
      ck_.read(t(x), static_cast<uint8_t*>(ptr(b)) + o);
      o += size_t(t(x).nbytes);
    }
    return Mat{kBF16, N, Kd, b};
  }
  Mat bf16(const std::string& n) { return bf16cat({n}); }
  // conv taps [C, 1, 4] as fp32 [C][4]
  Buf taps(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    if (ti.shape.size() != 3 || ti.shape[1] != 1 || ti.shape[2] != 4) fail("inkling2: " + n + ": conv taps [C, 1, 4] expected");
    return vecf(n);
  }

  void load() {
    const std::string top = "model.llm.";
    embed_ = raw(top + "embed.weight");
    embed_norm_ = vecf(top + "embed_norm.weight");
    norm_ = vecf(top + "norm.weight");
    final_q_ = vecf(top + "attn_res.output_query");
    {  // the unembedding's first Vu rows (the rest is padding)
      ds4::TInfo ti = t(top + "unembed.weight");
      if (ti.dtype != "BF16" || ti.shape.size() != 2 || int(ti.shape[1]) != c_.D) fail("inkling2: unembed is not bf16 [V, D]");
      ti.nbytes = uint64_t(c_.Vu) * uint64_t(c_.D) * 2;
      Buf b = rt_.arena->alloc(size_t(ti.nbytes));
      ck_.read(ti, ptr(b));
      head_ = Mat{kBF16, c_.Vu, c_.D, b};
    }
    if (c_.nloop() > 0) {  // message queries: [q, k, v, mlp] per loop layer from the two (2 n, D) tensors
      const std::vector<float> qm = floats(top + "middle_cycle_cross_pass_queries");
      const std::vector<float> kv = floats(top + "middle_cycle_cross_pass_kv_queries");
      const size_t D = size_t(c_.D), n = size_t(c_.nloop());
      if (qm.size() != 2 * n * D || kv.size() != 2 * n * D) fail("inkling2: message queries of an unexpected size");
      std::vector<float> m(4 * n * D);
      for (size_t j = 0; j < n; ++j) {
        std::memcpy(&m[(4 * j + 0) * D], &qm[(2 * j) * D], D * 4);
        std::memcpy(&m[(4 * j + 1) * D], &kv[(2 * j) * D], D * 4);
        std::memcpy(&m[(4 * j + 2) * D], &kv[(2 * j + 1) * D], D * 4);
        std::memcpy(&m[(4 * j + 3) * D], &qm[(2 * j + 1) * D], D * 4);
      }
      msg_q_ = vecf(m);
    }
    L.resize(size_t(c_.L));
    for (int l = 0; l < c_.L; ++l) {
      LayerW& w = L[size_t(l)];
      const std::string p = top + "layers." + std::to_string(l) + ".", a = p + "attn.";
      w.full = c_.full[size_t(l)];
      w.loop = c_.is_loop(l);
      w.boundary = l % c_.block == 0;
      w.q = bf16cat({a + "wq_du.weight", a + "gate_attn.weight", a + "wr_du.weight", a + "attn_sink_proj.weight"});
      w.qn = w.q.N;
      if (w.qn != 2 * c_.H * 128 + c_.H * c_.d_rel + c_.H) fail("inkling2: layer " + std::to_string(l) + ": unexpected q rows");
      if (w.full) {
        w.k = bf16cat({a + "wk_dv.weight", a + "k_sconv.weight_proj"});
        w.v = bf16cat({a + "wv_dv.weight", a + "v_sconv.weight_proj"});
        w.ksw = vecf(a + "k_sconv.static_w");
        w.vsw = vecf(a + "v_sconv.static_w");
        w.q_norm = vecf(p + "q_input_norm.weight");
        w.k_norm = vecf(p + "k_input_norm.weight");
        w.v_norm = vecf(p + "v_input_norm.weight");
      } else {
        w.k = bf16(a + "wk_dv.weight");
        w.v = bf16(a + "wv_dv.weight");
        w.ksw = taps(a + "k_sconv.weight");
        w.vsw = taps(a + "v_sconv.weight");
        w.in_norm = vecf(p + "attn_norm.weight");
      }
      w.kn = w.k.N;
      w.o = bf16(a + "wo_ud.weight");
      w.q_scale = vecf(a + "q_l2_clip.scale");
      w.rel_scale = vecf(a + "rel_l2_clip.scale");
      w.proj = vecf(a + "rel_logits_proj.proj");
      if (int(t(a + "rel_logits_proj.proj").shape[1]) != c_.rel_extent) fail("inkling2: relative extent differs from rel_extent");
      w.attn_conv = taps(p + "attn_sconv.weight");
      w.mlp_conv = taps(p + "mlp_sconv.weight");
      w.post_norm = vecf(p + "mlp_norm.weight");
      if (l > 0) {
        const std::string qn = top + "attn_res.attn_queries." + std::to_string(l - 1);
        w.attn_q = vecf(qn);
        w.attn_nq = t(qn).shape.size() == 1 ? 1 : int(t(qn).shape[0]);
        if (w.attn_nq != (w.full ? 3 : 1)) fail("inkling2: layer " + std::to_string(l) + ": attention-input queries");
      }
      w.mlp_q = vecf(top + "attn_res.mlp_queries." + std::to_string(l));
      w.router = bf16(p + "mlp.gate.weight");
      w.bias = vecf(p + "mlp.gate.bias");
      // experts
      const std::string x = p + "mlp.experts.";
      XW& e = w.x;
      const ds4::TInfo& t13 = t(x + "w13_weight");
      const ds4::TInfo& t2 = t(x + "w2_weight");
      if (t13.shape.size() != 3 || int(t13.shape[0]) != c_.E || int(t13.shape[1]) != 2 * c_.I) fail("inkling2: " + x + "w13_weight shape");
      if (t13.dtype == "U8") {
        e.fmt = 0;
        if (int(t13.shape[2]) * 2 != c_.D || int(t2.shape[2]) * 2 != c_.I || t(x + "w13_weight_scale").dtype != "F8_E4M3")
          fail("inkling2: " + x + ": NVFP4 layout");
        const std::vector<float> a13 = floats(x + "w13_weight_amax"), d13 = floats(x + "w13_weight_outer_scale_denominator");
        const std::vector<float> a2 = floats(x + "w2_weight_amax"), d2 = floats(x + "w2_weight_outer_scale_denominator");
        if (int(a13.size()) != c_.E || int(a2.size()) != c_.E || d13.size() != 1 || d2.size() != 1) fail("inkling2: NVFP4 factors");
        // ESPETERO_INKLING_AMAX_BF16=1 (diagnostic): amax and the denominator rounded to bf16 first, as transformers'
        // loader does (it casts every source of the dequantization to the parameter dtype). The checkpoint stores fp32.
        static const bool amax_bf16 = std::getenv("ESPETERO_INKLING_AMAX_BF16") && std::atoi(std::getenv("ESPETERO_INKLING_AMAX_BF16"));
        auto r = [](float v) {
          if (!amax_bf16) return v;
          uint32_t u;
          std::memcpy(&u, &v, 4);
          u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
          std::memcpy(&v, &u, 4);
          return v;
        };
        for (int i = 0; i < c_.E; ++i)
          e.f13.push_back(r(a13[size_t(i)]) / r(d13[0])), e.f2.push_back(r(a2[size_t(i)]) / r(d2[0]));
      } else if (t13.dtype == "F8_E4M3") {
        e.fmt = 1;
        if (int(t13.shape[2]) != c_.D || int(t2.shape[2]) != c_.I || t(x + "w13_weight_scale").dtype != "U8") fail("inkling2: " + x + ": MXFP8 layout");
        e.f13.assign(size_t(c_.E), 1.0f), e.f2.assign(size_t(c_.E), 1.0f);
      } else {
        fail("inkling2: " + x + "w13_weight: " + t13.dtype + " experts are not supported");
      }
      e.f13g = vecf(e.f13), e.f2g = vecf(e.f2);
      e.w13 = raw(x + "w13_weight"), e.s13 = raw(x + "w13_weight_scale");
      e.w2 = raw(x + "w2_weight"), e.s2 = raw(x + "w2_weight_scale");
      e.w13_e = t13.nbytes / uint64_t(c_.E), e.s13_e = t(x + "w13_weight_scale").nbytes / uint64_t(c_.E);
      e.w2_e = t2.nbytes / uint64_t(c_.E), e.s2_e = t(x + "w2_weight_scale").nbytes / uint64_t(c_.E);
      if (w.loop) {
        const char* names[4] = {"attn", "k", "v", "mlp"};
        for (int i = 0; i < 4; ++i) {
          const std::string cp = p + "controllers." + names[i] + ".";
          w.cdown[i] = bf16(cp + "down_weight");
          w.cforget[i] = bf16(cp + "forget_weight");
          w.cgain[i] = bf16(cp + "gain_weight");
          if (w.cdown[i].N != c_.gate_rank || w.cdown[i].K != 2 * c_.D) fail("inkling2: controller shapes");
        }
      }
    }
  }

  void alloc_common() {}
  void alloc_seq(Seq& q, int np) {
    const int nv = c_.nvirt(np);
    const size_t row = size_t(c_.KVH) * 128 * 4, cs = size_t(3) * (2 * c_.KVH * 128 + 2 * c_.D) * 4;
    for (int v = q.nv; v < nv; ++v) {
      const size_t cap = size_t(vfull(v, np) ? max_ctx_ : swa_cap());
      q.kc.push_back(rt_.buffer(cap * row));
      q.vc.push_back(rt_.buffer(cap * row));
      id<MTLBuffer> b = rt_.buffer(cs);
      std::memset([b contents], 0, cs);
      q.cs.push_back(b);
    }
    // virtual layers keep their kind for every pass count only when the loop holds whole blocks: check it
    for (int v = 0; v < std::min(q.nv, nv); ++v)
      if (size_t([q.kc[size_t(v)] length]) != size_t(vfull(v, np) ? max_ctx_ : swa_cap()) * row)
        fail("inkling2: a sequence's caches do not fit the pass count");
    q.nv = std::max(q.nv, nv);
  }

  void ensure_scratch(int T) {
    if (T <= T_cap_) return;
    T_cap_ = T;
    const size_t D = size_t(c_.D), Ts = size_t(T);
    auto F = [&](size_t n) { return rt_.buffer(n * 4); };
    ids_ = F(Ts), pos_ = F(Ts);
    H_ = F(Ts * D), PRE_ = F(Ts * D), ST_ = F(6 * Ts * D), X3_ = F(3 * Ts * D), MSG_ = F(4 * Ts * D);
    QG_ = F(Ts * size_t(L[0].qn)), KG_ = F(Ts * size_t(c_.KVH * 128 + 4 * c_.KVH)), VG_ = F(Ts * size_t(c_.KVH * 128 + 4 * c_.KVH));
    KC_ = F(Ts * size_t(c_.KVH) * 128), VC_ = F(Ts * size_t(c_.KVH) * 128), AO_ = F(Ts * size_t(c_.H) * 128);
    A_ = F(Ts * D), RES_ = F(Ts * D), XM_ = F(Ts * D), CM_ = F(Ts * D), NC_ = F(Ts * 2 * D), G64_ = F(Ts * size_t(c_.gate_rank));
    F_ = F(Ts * D), GG_ = F(Ts * D);
    RL_ = F(Ts * size_t(c_.E)), RSEL_ = F(Ts * size_t(c_.K)), RW_ = F(Ts * size_t(c_.K)), XR_ = F(Ts * size_t(c_.K) * 2 + 64);
    const size_t Rx = std::max(Ts, size_t(std::max(0, gpu_route_max_)));  // expert rows: tokens, or assignments (GPU routing)
    P1_ = F(Rx * size_t(2 * c_.I)), P2_ = F(Rx * size_t(c_.I)), Y_ = F(Ts * D), XF_ = F(Ts * D);
    ZX_ = F(size_t(std::max(1, gpu_route_max_)) * D);
    LOG_ = F(size_t(max_reads_) * size_t(c_.Vu));
    XS_ = F(size_t(max_reads_) * D);
    ident_ = F(Ts * size_t(c_.K)), ones_ = F(Ts * size_t(c_.K));
    for (int i = 0; i < T * c_.K; ++i) {
      static_cast<int32_t*>([ident_ contents])[i] = i;
      static_cast<float*>([ones_ contents])[i] = 1.0f;
    }
  }

  // ---------------------------------------------------------------- encoding helpers
  struct GemvP {
    int N, K, M, xs, ys, grp, gstr, accum, idx, nrow_tg;
  };
  // Y[yrow[m]] (=|+=) ysc[m] * W . X[xrow[m]] over M rows (indexed when any of xrow / yrow / ysc is given).
  void gemv_raw(Enc& E, const char* kern, id<MTLBuffer> W, size_t woff, id<MTLBuffer> S, size_t soff, int N, int K, id<MTLBuffer> X,
                size_t xoff, int xs, id<MTLBuffer> Y, size_t yoff, int ys, int M, bool accum = false, id<MTLBuffer> xrow = nil,
                size_t xro = 0, id<MTLBuffer> yrow = nil, size_t yro = 0, id<MTLBuffer> ysc = nil, size_t yso = 0) {
    if (M <= 0) return;
    E.pipe(kern);
    GemvP p{N, K, M, xs, ys, 0, 0, accum ? 1 : 0, xrow || yrow || ysc ? 1 : 0, 8};
    E.set(0, W, woff);
    E.set(1, S ? S : W, S ? soff : woff);
    E.set(2, X, xoff);
    E.set(3, Y, yoff);
    E.bytes(4, p);
    E.set(5, xrow ? xrow : ident_, xrow ? xro : 0);
    E.set(6, yrow ? yrow : ident_, yrow ? yro : 0);
    E.set(7, ysc ? ysc : ones_, ysc ? yso : 0);
    E.groups(size_t((N + 7) / 8), size_t((M + 7) / 8), 1, 256);
  }
  void gemv(Enc& E, const Mat& m, id<MTLBuffer> X, size_t xoff, int xs, id<MTLBuffer> Y, size_t yoff, int ys, int M) {
    if (M >= gemm_min_ && m.fmt == kBF16 && m.K % 32 == 0 && xs % 4 == 0 && xoff % 16 == 0) {  // many rows: the tiled GEMM
      struct {
        int M, N, K, xs, ys;
      } p{M, m.N, m.K, xs, ys};
      E.pipe("ink_gemm_bf16");
      E.set(0, m.w);
      E.set(1, X, xoff);
      E.set(2, Y, yoff);
      E.bytes(3, p);
      E.groups(size_t((m.N + 31) / 32), size_t((M + 31) / 32), 1, 128);
      return;
    }
    gemv_raw(E, m.fmt == kBF16 ? "ds4_gemv_bf16" : "ds4_gemv_f32", m.w.b, m.w.off, nil, 0, m.N, m.K, X, xoff, xs, Y, yoff, ys, M);
  }
  // Y = norm(X) (* w): rows of n at strides xs / ys
  void norm(Enc& E, id<MTLBuffer> X, size_t xoff, int xs, const Buf* w, id<MTLBuffer> Y, size_t yoff, int ys, int rows, int n) {
    struct {
      int n, xs, ys, has_w;
      float eps;
    } p{n, xs, ys, w ? 1 : 0, c_.eps};
    E.pipe("ink_norm");
    E.set(0, X, xoff);
    if (w) E.set(1, *w);
    else E.set(1, X, xoff);
    E.set(2, Y, yoff);
    E.bytes(3, p);
    E.groups(size_t(rows), 1, 1, 256);
  }
  void clip(Enc& E, id<MTLBuffer> X, size_t xoff, int xs, int heads, int n, const Buf* scale, float thr, bool logscale, int T) {
    struct {
      int n, heads, xs, has_scale, logscale;
      float thr, alpha, nfloor;
    } p{n, heads, xs, scale ? 1 : 0, logscale ? 1 : 0, thr, c_.log_alpha, c_.log_floor};
    E.pipe("ink_clip");
    E.set(0, X, xoff);
    if (scale) E.set(1, *scale);
    else E.set(1, X, xoff);
    E.set(2, pos_);
    E.bytes(3, p);
    E.groups(size_t(heads), size_t(T), 1, 32);
  }
  struct ConvP {
    int C, T, xs, ys, dyn, hd, ds;
  };
  // conv over T rows of C channels: X (stride xs) -> Y (stride ys), state st (then updated from X)
  void sconv(Enc& E, id<MTLBuffer> X, size_t xoff, int xs, id<MTLBuffer> st, size_t soff, const Buf& w, id<MTLBuffer> Dy, size_t doff,
             int ds, id<MTLBuffer> Y, size_t yoff, int ys, int C, int T, bool dyn) {
    ConvP p{C, T, xs, ys, dyn ? 1 : 0, 128, ds};
    E.pipe("ink_sconv");
    E.set(0, X, xoff);
    E.set(1, st, soff);
    E.set(2, w);
    E.set(3, Dy ? Dy : X, Dy ? doff : xoff);
    E.set(4, Y, yoff);
    E.bytes(5, p);
    E.threads(size_t(C), size_t(T), 1, 256);
    E.pipe("ink_sconv_state");
    E.set(0, X, xoff);
    E.set(1, st, soff);
    E.bytes(2, p);
    E.threads(size_t(C), 1, 1, 256);
  }
  void rows(Enc& E, const char* k, id<MTLBuffer> src, size_t so, int ss, id<MTLBuffer> dst, size_t dof, int ds, int n, int T) {
    const int32_t p[3] = {n, ss, ds};
    E.pipe(k);
    E.set(0, src, so);
    E.set(1, dst, dof);
    E.bytes(2, p);
    E.threads(size_t(n), size_t(T), 1, 256);
  }
  // attention residual: ns states (ST_ slots) + the partial P, nq queries (Qv), outputs at O + q * T * D
  void blockres(Enc& E, const std::vector<int>& slots, id<MTLBuffer> P, size_t poff, id<MTLBuffer> Qv, size_t qoff, int nq,
                id<MTLBuffer> O, size_t ooff, int T) {
    struct {
      int D, T, ns, nq, ostr;
      float eps;
      int idx[6];
    } p{c_.D, T, int(slots.size()), nq, T * c_.D, c_.eps, {0, 0, 0, 0, 0, 0}};
    if (slots.size() > 6 || nq > 4) fail("inkling2: attention residual over too many states");
    for (size_t i = 0; i < slots.size(); ++i) p.idx[i] = slots[i];
    E.pipe("ink_blockres");
    E.set(0, ST_);
    E.set(1, P, poff);
    E.set(2, Qv, qoff);
    E.set(3, O, ooff);
    E.bytes(4, p);
    E.groups(size_t(T), 1, 1, 256);
  }
  void blockres(Enc& E, const std::vector<int>& slots, id<MTLBuffer> P, const Buf& Qv, int nq, id<MTLBuffer> O, size_t ooff, int T) {
    blockres(E, slots, P, 0, Qv.b, Qv.off, nq, O, ooff, T);
  }
  size_t st_off(int slot, int T) const { return size_t(slot) * size_t(T) * size_t(c_.D) * 4; }
  void dump(Enc& E, const std::string& dir, const std::string& name, id<MTLBuffer> b, size_t off, size_t n) {
    if (dir.empty()) return;
    E.flush();
    if (FILE* f = std::fopen((dir + "/" + name + ".f32").c_str(), "wb")) {
      std::fwrite(static_cast<uint8_t*>([b contents]) + off, 1, n, f);
      std::fclose(f);
    }
  }

  // Loop message gate c (0 q, 1 k, 2 v, 3 mlp) of layer w: Y = (1 - tanh(Wf g)) X + tanh(Wg g) M,
  // g = Wd [norm(X) | norm(M)] (unweighted RMS norms). X, M, Y: [T][D] (Y may be X).
  void msg_gate(Enc& E, const LayerW& w, int c, id<MTLBuffer> X, size_t xoff, id<MTLBuffer> M, size_t moff, id<MTLBuffer> Y,
                size_t yoff, int T) {
    const int D = c_.D;
    norm(E, X, xoff, D, nullptr, NC_, 0, 2 * D, T, D);
    norm(E, M, moff, D, nullptr, NC_, size_t(D) * 4, 2 * D, T, D);
    gemv(E, w.cdown[c], NC_, 0, 2 * D, G64_, 0, c_.gate_rank, T);
    gemv(E, w.cforget[c], G64_, 0, c_.gate_rank, F_, 0, D, T);
    gemv(E, w.cgain[c], G64_, 0, c_.gate_rank, GG_, 0, D, T);
    E.pipe("ink_msg_mix");
    E.set(0, X, xoff);
    E.set(1, M, moff);
    E.set(2, F_);
    E.set(3, GG_);
    E.set(4, Y, yoff);
    E.bytes(5, D);
    E.threads(size_t(D), size_t(T), 1, 256);
  }

  // ---------------------------------------------------------------- one layer visit
  // A pass's rows: segments of sequences, each n rows continuing its sequence at p0 (rows row0 .. row0 + n - 1).
  struct Seg {
    Seq* q = nullptr;
    int row0 = 0, n = 0, p0 = 0;
  };
  // H_ (the layer input) -> H_ (its output). bs: the block-state slots before it (appended to at a boundary).
  // msg: messages of the previous pass are in MSG_ (loop passes after the first). Row-wise work runs over all T
  // rows at once; the convolutions, the caches and the attention per segment.
  void layer(Enc& E, const std::vector<Seg>& segs, int l, int v, std::vector<int>& bs, bool msg, int T, const std::string& dd) {
    const LayerW& w = L[size_t(l)];
    const int D = c_.D, TD = T * D, H = c_.H, KVH = c_.KVH, KD = KVH * 128;
    const size_t td4 = size_t(TD) * 4;
    const std::string tag = "v" + std::to_string(v);
    // ---- attention inputs: X3_ [q | k | v] (rows of D), normed
    if (l == 0) {
      rows(E, "glm5_copy_rows", H_, 0, D, X3_, 0, D, D, T);
    } else {
      blockres(E, bs, H_, w.attn_q, w.attn_nq, X3_, 0, T);
    }
    if (!w.full) {
      if (msg) {
        rows(E, "glm5_copy_rows", X3_, 0, D, X3_, td4, D, D, T);
        rows(E, "glm5_copy_rows", X3_, 0, D, X3_, 2 * td4, D, D, T);
      }
    }
    if (msg) {
      for (int i = 0; i < 3; ++i) msg_gate(E, w, i, X3_, size_t(i) * td4, MSG_, size_t(i) * td4, X3_, size_t(i) * td4, T);
    }
    const bool same = !w.full && !msg;  // one input for q, k and v
    if (!w.full) {
      for (int i = 0; i < (same ? 1 : 3); ++i) norm(E, X3_, size_t(i) * td4, D, &w.in_norm, X3_, size_t(i) * td4, D, T, D);
    } else {
      norm(E, X3_, 0, D, &w.q_norm, X3_, 0, D, T, D);
      norm(E, X3_, td4, D, &w.k_norm, X3_, td4, D, T, D);
      norm(E, X3_, 2 * td4, D, &w.v_norm, X3_, 2 * td4, D, T, D);
    }
    const size_t xq = 0, xk = same ? 0 : td4, xv = same ? 0 : 2 * td4;
    // ---- projections
    gemv(E, w.q, X3_, xq, D, QG_, 0, w.qn, T);
    gemv(E, w.k, X3_, xk, D, KG_, 0, w.kn, T);
    gemv(E, w.v, X3_, xv, D, VG_, 0, w.kn, T);
    // ---- K / V: conv, clip / norm, into the caches
    const size_t cs_k = 0, cs_v = size_t(3) * KD * 4, cs_a = 2 * cs_v, cs_m = cs_a + size_t(3) * D * 4;
    for (const Seg& g : segs) {
      id<MTLBuffer> cs = g.q->cs[size_t(v)];
      const size_t r0 = size_t(g.row0);
      sconv(E, KG_, r0 * w.kn * 4, w.kn, cs, cs_k, w.ksw, w.full ? KG_ : nil, (r0 * w.kn + KD) * 4, w.kn, KC_, r0 * KD * 4, KD, KD, g.n,
            w.full);
      sconv(E, VG_, r0 * w.kn * 4, w.kn, cs, cs_v, w.vsw, w.full ? VG_ : nil, (r0 * w.kn + KD) * 4, w.kn, VC_, r0 * KD * 4, KD, KD, g.n,
            w.full);
    }
    clip(E, KC_, 0, KD, KVH, 128, nullptr, c_.qk_clip, false, T);
    norm(E, VC_, 0, 128, nullptr, VC_, 0, 128, T * KVH, 128);
    const int cap = w.full ? max_ctx_ : swa_cap();
    for (const Seg& g : segs) {
      const int32_t p[4] = {KD, KD, g.p0, cap};
      for (int i = 0; i < 2; ++i) {
        E.pipe("ink_kv_store");
        E.set(0, i ? VC_ : KC_, size_t(g.row0) * KD * 4);
        E.set(1, i ? g.q->vc[size_t(v)] : g.q->kc[size_t(v)]);
        E.bytes(2, p);
        E.threads(size_t(KD), size_t(g.n), 1, 256);
      }
    }
    // ---- Q and the relative states
    const int qo_gate = H * 128, qo_rel = 2 * H * 128, qo_sink = qo_rel + H * c_.d_rel;
    clip(E, QG_, 0, w.qn, H, 128, &w.q_scale, c_.qk_clip, w.full, T);
    clip(E, QG_, size_t(qo_rel) * 4, w.qn, H, c_.d_rel, &w.rel_scale, c_.rel_clip, w.full, T);
    for (const Seg& g : segs) {
      struct {
        int T, p0, H, KVH, cap, window, extent, qs, rss, sks, os;
        float scale;
      } p{g.n, g.p0, H, KVH, cap, w.full ? 0 : c_.window, c_.rel_extent, w.qn, w.qn, w.qn, H * 128, 1.0f / std::sqrt(128.0f)};
      const size_t qr = size_t(g.row0) * size_t(w.qn) * 4;
      const bool blk = g.n >= 8 && attn8_;
      E.pipe(blk ? "ink_attn8" : "ink_attn");
      E.set(0, QG_, qr);
      E.set(1, g.q->kc[size_t(v)]);
      E.set(2, g.q->vc[size_t(v)]);
      E.set(3, QG_, qr + size_t(qo_rel) * 4);
      E.set(4, w.proj);
      E.set(5, QG_, qr + size_t(qo_sink) * 4);
      E.set(6, AO_, size_t(g.row0) * size_t(H) * 128 * 4);
      E.bytes(7, p);
      if (blk) E.groups(size_t(H), size_t((g.n + 7) / 8), 1, 256);
      else E.groups(size_t(H), size_t(g.n), 1, 32);
    }
    {
      const int32_t p[3] = {H * 128, H * 128, w.qn};
      E.pipe("ink_sigmoid_mul");
      E.set(0, AO_);
      E.set(1, QG_, size_t(qo_gate) * 4);
      E.bytes(2, p);
      E.threads(size_t(H * 128), size_t(T), 1, 256);
    }
    gemv(E, w.o, AO_, 0, H * 128, A_, 0, D, T);
    dump(E, dd, tag + "_attn", A_, 0, td4);
    // ---- attention output conv, the residual (a block boundary restarts it and appends the layer input)
    for (const Seg& g : segs)
      sconv(E, A_, size_t(g.row0) * D * 4, D, g.q->cs[size_t(v)], cs_a, w.attn_conv, nil, 0, 0, RES_, size_t(g.row0) * D * 4, D, D, g.n,
            false);
    if (w.boundary) {
      const int slot = int(bs.size());
      rows(E, "glm5_copy_rows", H_, 0, D, ST_, st_off(slot, T), D, D, T);
      bs.push_back(slot);
    } else {
      rows(E, "glm5_add_rows", H_, 0, D, RES_, 0, D, D, T);
    }
    // ---- MLP input
    blockres(E, bs, RES_, w.mlp_q, 1, XM_, 0, T);
    if (msg) msg_gate(E, w, 3, XM_, 0, MSG_, 3 * td4, XM_, 0, T);
    norm(E, XM_, 0, D, &w.post_norm, XM_, 0, D, T, D);
    moe(E, w, l, T, dd, tag);
    dump(E, dd, tag + "_mlp", Y_, 0, td4);
    for (const Seg& g : segs)
      sconv(E, Y_, size_t(g.row0) * D * 4, D, g.q->cs[size_t(v)], cs_m, w.mlp_conv, nil, 0, 0, CM_, size_t(g.row0) * D * 4, D, D, g.n,
            false);
    rows(E, "glm5_copy_rows", RES_, 0, D, H_, 0, D, D, T);
    rows(E, "glm5_add_rows", CM_, 0, D, H_, 0, D, D, T);
    dump(E, dd, tag + "_h", H_, 0, td4);
  }

  // XM_ (normed) -> Y_
  void moe(Enc& E, const LayerW& w, int l, int T, const std::string& dd, const std::string& tag) {
    const int D = c_.D, K = c_.K;
    gemv(E, w.router, XM_, 0, D, RL_, 0, c_.E, T);
    {
      struct {
        int M, E, k;
        float rs;
      } p{T, c_.E, K, c_.route_scale};
      E.pipe("ink_route");
      E.set(0, RL_);
      E.set(1, w.bias);
      E.set(2, RSEL_);
      E.set(3, RW_);
      E.bytes(4, p);
      E.groups(size_t(T), 1, 1, 32);
    }
    const XW& xg = w.x;
    if (T * K <= gpu_route_max_ && dd.empty()) {  // small passes: the experts by assignment, no readback
      const int A = T * K;
      const char* kx = xg.fmt == 0 ? "ink_xgemv_nvfp4" : "ink_xgemv_mxfp8";
      struct {
        int N, K, xs, ys, mode, k, nrow_tg;
        uint64_t wexp, sexp;
      } p0{2 * c_.I, D, D, 2 * c_.I, 0, K, 8, xg.w13_e, xg.s13_e}, p1{D, c_.I, c_.I, D, 1, K, 8, xg.w2_e, xg.s2_e};
      E.pipe(kx);
      E.set(0, xg.w13);
      E.set(1, xg.s13);
      E.set(2, XM_);
      E.set(3, P1_);
      E.set(4, RSEL_);
      E.bytes(5, p0);
      E.groups(size_t((2 * c_.I + 7) / 8), size_t(A), 1, 256);
      {
        struct {
          int I, us, os;
          float f, cg, cu;
        } p{c_.I, 2 * c_.I, c_.I, 1.0f, c_.gate_cap, c_.up_cap};
        E.pipe("ink_swiglu_cap_x");
        E.set(0, P1_);
        E.set(1, P2_);
        E.set(2, RSEL_);
        E.set(3, xg.f13g);
        E.bytes(4, p);
        E.threads(size_t(c_.I), size_t(A), 1, 256);
      }
      E.pipe(kx);
      E.set(0, xg.w2);
      E.set(1, xg.s2);
      E.set(2, P2_);
      E.set(3, ZX_);  // Z [A][D]
      E.set(4, RSEL_);
      E.bytes(5, p1);
      E.groups(size_t((D + 7) / 8), size_t(A), 1, 256);
      {
        const int32_t p[2] = {D, K};
        E.pipe("ink_moe_reduce");
        E.set(0, ZX_);
        E.set(1, RSEL_);
        E.set(2, RW_);
        E.set(3, xg.f2g);
        E.set(4, Y_);
        E.bytes(5, p);
        E.threads(size_t(D), size_t(T), 1, 256);
      }
      return;
    }
    E.flush();
    std::memset([Y_ contents], 0, size_t(T) * size_t(D) * 4);
    const int32_t* sel = static_cast<const int32_t*>([RSEL_ contents]);
    const float* rw = static_cast<const float*>([RW_ contents]);
    if (!dd.empty())
      if (FILE* f = std::fopen((dd + "/" + tag + "_route.i32").c_str(), "wb")) {
        std::fwrite(sel, 4, size_t(T) * size_t(K), f);
        std::fclose(f);
      }
    std::vector<std::vector<std::pair<int, float>>> rws(size_t(c_.E));
    for (int i = 0; i < T * K; ++i) {
      if (sel[i] < 0 || sel[i] >= c_.E) fail("inkling2: bad routing");
      rws[size_t(sel[i])].push_back({i / K, rw[i]});
    }
    int32_t* xr = static_cast<int32_t*>([XR_ contents]);
    float* ws = reinterpret_cast<float*>(xr + T * K);
    int at = 0;
    const XW& x = w.x;
    const char* kern = x.fmt == 0 ? "ink_gemv_nvfp4" : "ink_gemv_mxfp8";
    for (int e = 0; e < c_.E; ++e) {
      const int n = int(rws[size_t(e)].size());
      if (!n) continue;
      for (int j = 0; j < n; ++j) xr[at + j] = rws[size_t(e)][size_t(j)].first, ws[at + j] = rws[size_t(e)][size_t(j)].second * x.f2[size_t(e)];
      const size_t ro = size_t(at) * 4, wo = size_t(T * K + at) * 4;
      gemv_raw(E, kern, x.w13.b, x.w13.off + size_t(e) * x.w13_e, x.s13.b, x.s13.off + size_t(e) * x.s13_e, 2 * c_.I, D, XM_, 0, D, P1_, 0,
               2 * c_.I, n, false, XR_, ro);
      {
        struct {
          int I, us, os;
          float f, cg, cu;
        } p{c_.I, 2 * c_.I, c_.I, x.f13[size_t(e)], c_.gate_cap, c_.up_cap};
        E.pipe("ink_swiglu_cap");
        E.set(0, P1_);
        E.set(1, P2_);
        E.bytes(2, p);
        E.threads(size_t(c_.I), size_t(n), 1, 256);
      }
      gemv_raw(E, kern, x.w2.b, x.w2.off + size_t(e) * x.w2_e, x.s2.b, x.s2.off + size_t(e) * x.s2_e, D, c_.I, P2_, 0, c_.I, Y_, 0, D, n,
               true, nil, 0, XR_, ro, XR_, wo);
      at += n;
    }
  }

  // ---------------------------------------------------------------- a pass
 public:
  // Segments of sequences of the same pass count, each continuing its sequence with n tokens; out[i] (when given)
  // gets the logits [nlog[i]][Vu] of segment i's last nlog[i] rows (at most max_reads in all).
  struct Part {
    Seq* q = nullptr;
    const int32_t* toks = nullptr;
    int n = 0, nlog = 0;
    float* out = nullptr;
  };
  void pass(Seq& q, const int32_t* toks, int T, float* logits, int nlog, const std::string& dd) {
    std::vector<Part> parts{Part{&q, toks, T, logits ? nlog : 0, logits}};
    pass(parts, dd);
  }
  void pass(const std::vector<Part>& parts, const std::string& dd = "") {
    const int D = c_.D;
    if (parts.empty()) return;
    const int np = parts[0].q->passes;
    std::vector<Seg> segs;
    int T = 0, nread = 0;
    for (const Part& pt : parts) {
      if (pt.n <= 0) fail("inkling2: empty segment");
      if (pt.q->passes != np) fail("inkling2: one pass mixes sequences of different loop pass counts");
      if (pt.q->len + pt.n > max_ctx_) fail("inkling2: context full (" + std::to_string(max_ctx_) + " tokens)");
      for (const Seg& g : segs)
        if (g.q == pt.q) fail("inkling2: a sequence twice in one pass");
      segs.push_back(Seg{pt.q, T, pt.n, pt.q->len});
      for (int i = 0; i < pt.n; ++i) {
        if (pt.toks[i] < 0 || pt.toks[i] >= c_.V) fail("inkling2: token id out of range");
        static_cast<int32_t*>([ids_ contents])[T + i] = pt.toks[i];
        static_cast<int32_t*>([pos_ contents])[T + i] = pt.q->len + i;
      }
      T += pt.n;
      if (pt.out) nread += std::clamp(pt.nlog, 1, pt.n);
    }
    if (T > T_) fail("inkling2: a pass of more than max_rows rows");
    if (nread > max_reads_) fail("inkling2: more readouts than max_reads in one pass");
    const size_t td4 = size_t(T) * size_t(D) * 4;
    Enc E(rt_);
    {
      const int32_t p[2] = {D, 1};
      E.pipe("ds4_embed");
      E.set(0, ids_);
      E.set(1, embed_);
      E.set(2, H_);
      E.bytes(3, p);
      E.threads(size_t(D), size_t(T), 1, 256);
      norm(E, H_, 0, D, &embed_norm_, H_, 0, D, T, D);
    }
    dump(E, dd, "embed", H_, 0, td4);
    std::vector<int> bs;
    for (int l = 0; l < c_.loop_lo; ++l) layer(E, segs, l, c_.virt(l, 0, np), bs, false, T, dd);
    const std::vector<int> pre_bs = bs;
    const int npre = int(bs.size());
    if (np > 1) rows(E, "glm5_copy_rows", H_, 0, D, PRE_, 0, D, D, T);
    for (int k = 0; k < np; ++k) {
      if (k > 0) {
        // the previous pass: its layer-12-style block input (the first state it appended after the pass's own
        // first one) and its output; then restart from the prelude's output
        const int prev_slot = npre + 1;
        if (int(bs.size()) <= prev_slot) fail("inkling2: the loop needs two blocks");
        rows(E, "glm5_copy_rows", ST_, st_off(bs[size_t(prev_slot)], T), D, ST_, st_off(4, T), D, D, T);
        rows(E, "glm5_copy_rows", H_, 0, D, ST_, st_off(5, T), D, D, T);
        rows(E, "glm5_copy_rows", PRE_, 0, D, H_, 0, D, D, T);
        bs = pre_bs;
      }
      for (int l = c_.loop_lo; l < c_.loop_hi; ++l) {
        if (k > 0) {  // the messages of loop layer j from the previous pass: [prev block state, prev output] x 4 queries
          const int j = l - c_.loop_lo;
          blockres(E, {4}, ST_, st_off(5, T), msg_q_.b, msg_q_.off + size_t(4 * j) * size_t(D) * 4, 4, MSG_, 0, T);
        }
        layer(E, segs, l, c_.virt(l, k, np), bs, k > 0, T, dd);
      }
    }
    for (int l = c_.loop_hi; l < c_.L; ++l) layer(E, segs, l, c_.virt(l, 0, np), bs, false, T, dd);
    if (nread > 0) {
      blockres(E, bs, H_, final_q_, 1, XF_, 0, T);
      dump(E, dd, "final_in", XF_, 0, td4);
      // the read rows, compact in XS_
      int at = 0;
      for (size_t i = 0; i < parts.size(); ++i) {
        if (!parts[i].out) continue;
        const int nl = std::clamp(parts[i].nlog, 1, parts[i].n), r0 = segs[i].row0 + segs[i].n - nl;
        rows(E, "glm5_copy_rows", XF_, size_t(r0) * D * 4, D, XS_, size_t(at) * D * 4, D, D, nl);
        at += nl;
      }
      norm(E, XS_, 0, D, &norm_, XS_, 0, D, nread, D);
      dump(E, dd, "final", XS_, 0, size_t(nread) * D * 4);
      gemv(E, head_, XS_, 0, D, LOG_, 0, c_.Vu, nread);
      struct {
        uint32_t n;
        float c;
      } p{uint32_t(size_t(nread) * size_t(c_.Vu)), c_.logit_cap};
      E.pipe("ink_softcap");
      E.set(0, LOG_);
      E.bytes(1, p);
      E.threads(size_t(p.n), 1, 1, 256);
      E.end();
      at = 0;
      for (const Part& pt : parts) {
        if (!pt.out) continue;
        const int nl = std::clamp(pt.nlog, 1, pt.n);
        std::memcpy(pt.out, static_cast<const float*>([LOG_ contents]) + size_t(at) * size_t(c_.Vu), size_t(nl) * size_t(c_.Vu) * 4);
        at += nl;
      }
    } else {
      E.end();
    }
    for (const Seg& g : segs) g.q->len += g.n;
    gpu_ms_ += E.gpu_ms;
  }
};

// ---------------------------------------------------------------- the engine's model (NativeModel)
// Glm5Model's (glm5_model.h): slots are DevModel sequences (user slots, then scratch ones for trees without a
// slot and for leaves); a pass runs its trees' segments one after another.
class Inkling2Model final : public NativeModel {
 public:
  Inkling2Model(const std::string& dir, const LoadOptions& o, const std::string& kernels) {
    const auto t0 = Clock::now();
    max_ctx_ = std::max(256, o.max_ctx > 0 ? o.max_ctx : 16384);
    nuser_ = o.slots > 0 ? o.slots : 4;
    // the default pass count: LoadOptions::loop "passes:N", else ESPETERO_INKLING_PASSES, else the checkpoint's
    int passes = 0;
    if (!o.loop.empty() && o.loop != "none") {
      if (o.loop.rfind("passes:", 0) != 0) fail("inkling2: --loop takes passes:N for this model");
      passes = std::atoi(o.loop.c_str() + 7);
      if (passes < 1 || passes > 64) fail("inkling2: --loop passes:N with N in [1, 64]");
    } else if (const char* e = std::getenv("ESPETERO_INKLING_PASSES")) {
      passes = std::atoi(e);
    }
    m_ = std::make_unique<DevModel>(dir, kernels, max_ctx_, nuser_ + kScratch, std::max(64, std::min(o.max_rows > 0 ? o.max_rows : 1024, 2048)),
                                    std::max(1, std::min(o.max_readouts > 0 ? o.max_readouts : 64, 256)), passes, nuser_);
    const Cfg& c = m_->cfg();
    info_.device = [[m_->rt().dev name] UTF8String];
    info_.format = "inkling2_loop";
    info_.family = "inkling2";
    info_.path = dir;
    info_.hidden = c.D;
    info_.intermediate = c.I;
    info_.layers = c.nvirt(m_->passes());
    info_.full_layers = int(std::count(c.full.begin(), c.full.end(), 1));
    info_.linear_layers = 0;
    info_.heads = c.H;
    info_.kv_heads = c.KVH;
    info_.vocab = c.Vu;
    info_.eos_token_id = c.eos;
    info_.end_ids = {c.eos};
    info_.slots = nuser_;
    info_.block_tokens = 64;
    info_.kv_blocks = nuser_ * max_ctx_ / 64;
    info_.max_ctx = max_ctx_;
    info_.max_rows = m_->max_rows();
    info_.max_readouts = m_->max_reads();
    info_.weight_bytes = m_->weight_bytes();
    info_.kv_bytes = m_->seq_bytes(m_->passes()) * size_t(nuser_);
    info_.slot_state_bytes = m_->seq_bytes(m_->passes());
    info_.leaves = true;
    info_.prompt_lookup = false;  // verifying drafts as leaves forks whole states
    info_.commit = false;
    info_.hidden_states = false;
    info_.hidden_rows = false;
    info_.mtp = false;
    info_.vision = false;
    info_.loop = "passes:" + std::to_string(m_->passes());
    info_.load_ms = ms_since(t0);
    out_.clear();
  }

  const ModelInfo& info() const override { return info_; }

  // ---- slots
  int slot_alloc() override {
    for (int i = 0; i < nuser_; ++i)
      if (!m_->seq(i).used) {
        m_->seq(i).used = true;
        m_->reset(m_->seq(i));
        return i;
      }
    return -1;
  }
  void slot_free(int s) override {
    Seq& q = user(s);
    q.used = false;
    m_->reset(q);
  }
  void slot_reset(int s) override { m_->reset(user(s)); }
  void slot_fork(int dst, int src) override { m_->fork(user(dst), user(src)); }
  int slot_len(int s) const override { return m_->seq(s).len; }
  int slot_next_pos(int s) const override { return m_->seq(s).len; }
  int loop_passes(int s) const override { return s < 0 ? m_->passes() : (m_->seq(s).passes > 0 ? m_->seq(s).passes : m_->passes()); }
  bool slot_mtp(int) const override { return false; }
  int free_slots() const override {
    int n = 0;
    for (int i = 0; i < nuser_; ++i) n += m_->seq(i).used ? 0 : 1;
    return n;
  }
  int free_kv_tokens() const override {
    int n = 0;
    for (int i = 0; i < nuser_; ++i) n += max_ctx_ - (m_->seq(i).used ? m_->seq(i).len : 0);
    return n;
  }
  int pass_kv_tokens(const std::vector<TreeSpec>&) const override { return 0; }
  int freed_kv_tokens(const std::vector<int>& slots) const override {
    int n = 0;
    for (int s : slots) n += m_->seq(s).used ? m_->seq(s).len : 0;
    return n;
  }
  struct CkptHead {
    char magic[8];
    int32_t version, len, layers, max_ctx;
    uint64_t bytes;
  };
  bool slot_save(int slot, const std::string& path) override {
    const Seq& q = m_->seq(slot);
    const auto parts = m_->state_parts(q, q.len);
    CkptHead h{};
    std::memcpy(h.magic, "ESPINK2C", 8);
    h.version = 1, h.len = q.len, h.layers = q.passes, h.max_ctx = max_ctx_;
    for (const auto& [b, n] : parts) h.bytes += n;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
    for (const auto& [b, n] : parts) ok = ok && std::fwrite([b contents], 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
  }
  int slot_load(const std::string& path) override {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return -1;
    struct Closer {
      FILE* f;
      ~Closer() { std::fclose(f); }
    } closer{f};
    CkptHead h{};
    if (std::fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, "ESPINK2C", 8) != 0 || h.version != 1 ||
        h.layers < 1 || h.len < 0 || h.len > max_ctx_)
      return -1;
    const int slot = slot_alloc();
    if (slot < 0) return -2;
    Seq& q = m_->seq(slot);
    m_->reset(q, h.layers);
    const auto parts = m_->state_parts(q, h.len);
    uint64_t total = 0;
    for (const auto& [b, n] : parts) total += n;
    bool ok = total == h.bytes;
    for (const auto& [b, n] : parts) ok = ok && std::fread([b contents], 1, n, f) == n;
    if (!ok) {
      slot_free(slot);
      return -1;
    }
    q.len = h.len;
    return slot;
  }
  std::string state_signature() const override {
    return "inkling2_loop-1|" + info_.path + "|" + std::to_string(max_ctx_) + "|" + std::to_string(m_->passes());
  }

  // ---- passes
  void run(const std::vector<TreeSpec>& trees, PassStats* stats) override {
    @autoreleasepool {
      const auto t0 = Clock::now();
      run_trees(trees);
      int rows = 0;
      for (const TreeSpec& t : trees) rows += t.root_len;
      if (stats) {
        stats->wall_ms = stats->gpu_ms = ms_since(t0);
        stats->rows = rows;
        stats->readouts = int(trees.size());
      }
    }
  }
  void run_chain(const std::vector<TreeSpec>& first, int steps, int32_t* out, PassStats* stats) override {
    @autoreleasepool {
      const auto t0 = Clock::now();
      const size_t n = first.size();
      std::vector<TreeSpec> cur = first;
      std::vector<int32_t> tok(n);
      for (int j = 0; j < steps; ++j) {
        for (size_t t = 0; t < n; ++t) {
          if (j > 0) {
            tok[t] = out[size_t(j - 1) * n + t];
            cur[t].root = &tok[t];
            cur[t].draw_pos0 = first[t].draw_pos0 + j;
          }
          cur[t].out_argmax = nullptr;
        }
        run_trees(cur);
        for (size_t t = 0; t < n; ++t) out[size_t(j) * n + t] = draw_token(cur[t], out_[t].back().logits.data(), cur[t].draw_pos0);
      }
      if (stats) {
        stats->wall_ms = stats->gpu_ms = ms_since(t0);
        stats->rows = int(n) * steps;
        stats->readouts = int(n) * steps;
      }
    }
  }
  const float* logits(int tree, int readout) const override { return out_.at(size_t(tree)).at(size_t(readout)).logits.data(); }
  TopK topk(int tree, int readout) const override {
    TopK r;
    if (size_t(tree) >= out_.size() || size_t(readout) >= out_[size_t(tree)].size()) return r;
    const Readout& o = out_[size_t(tree)][size_t(readout)];
    r.ids = o.tk_ids.data();
    r.x = o.tk_x.data();
    r.n = int(o.tk_ids.size());
    r.max = o.tk_max;
    r.total = o.tk_total;
    r.sampled = o.sampled;
    return r;
  }
  void draft(const std::vector<DraftRequest>&, PassStats*) override { fail("inkling2: no MTP drafts"); }
  void commit(const std::vector<CommitRequest>&, PassStats*) override { fail("inkling2: no verify-commit"); }
  void encode_images(const std::vector<ImageRef>&, float*, PassStats*) override { fail("inkling2: text only (no vision tower yet)"); }
  void set_profile(bool) override {}
  std::string profile_json() override { return "{}"; }
  bool set_option(const std::string&, int) override { return false; }
  std::string bench_json(const std::string&) override { return profile_json(); }
  void set_activation_sink(ActivationSink* sink) override {
    if (sink) fail("calibration taps: not supported for Inkling 2");
  }

 private:
  static constexpr int kScratch = 4;  // trees without a slot, and leaves (in rounds)
  struct Readout {
    std::vector<float> logits;
    int32_t argmax = -1, sampled = -1;
    float lse = 0;
    std::vector<int32_t> tk_ids;
    std::vector<float> tk_x;
    float tk_max = 0, tk_total = 0;
  };
  std::unique_ptr<DevModel> m_;
  ModelInfo info_;
  int max_ctx_ = 16384, nuser_ = 4;
  std::vector<std::vector<Readout>> out_;  // [tree][readout]: leaves first, then the root

  Seq& user(int s) {
    if (s < 0 || s >= nuser_) fail("inkling2: bad slot " + std::to_string(s));
    return m_->seq(s);
  }
  Seq& any(int s) { return m_->seq(s); }

  // One segment: n tokens continuing q, the last row's logits into `logits` (null: none).
  void segment(Seq& q, const int32_t* toks, int n, float* logits) { m_->forward(q, toks, n, logits, 1); }

  // Trees that are one-token continuations of distinct slots in place (decode steps): one batched pass.
  bool batchable(const std::vector<TreeSpec>& trees) const {
    if (trees.size() < 2 || int(trees.size()) > m_->max_reads()) return false;
    std::vector<int> seen;
    int np = -1;
    for (const TreeSpec& t : trees) {
      if (t.parent < 0 || t.save != t.parent || t.work >= 0 || t.root_len != 1 || t.n_leaves > 0 || !t.score_root ||
          t.commit_chain > 0 || t.n_images > 0 || t.out_hidden || t.out_last_hidden || t.out_rows_hidden || (t.save_len > 1))
        return false;
      if (t.parent >= nuser_ || std::find(seen.begin(), seen.end(), t.parent) != seen.end()) return false;
      const Seq& q = m_->seq(t.parent);
      const int qp = q.passes > 0 ? q.passes : m_->passes();
      if (t.loop_passes > 0 && t.loop_passes != qp) return false;
      if (np >= 0 && qp != np) return false;
      np = qp;
      seen.push_back(t.parent);
    }
    return true;
  }
  void run_batched(const std::vector<TreeSpec>& trees) {
    out_.assign(trees.size(), {});
    std::vector<DevModel::Part> parts;
    for (size_t i = 0; i < trees.size(); ++i) {
      out_[i].resize(1);
      out_[i][0].logits.resize(size_t(m_->cfg().Vu));
      Seq& q = user(trees[i].parent);
      if (q.passes <= 0) m_->reset(q);
      parts.push_back(DevModel::Part{&q, trees[i].root, 1, 1, out_[i][0].logits.data()});
    }
    m_->pass(parts);
    for (size_t i = 0; i < trees.size(); ++i) finish_readout(trees[i], out_[i][0], 0);
  }

  void run_trees(const std::vector<TreeSpec>& trees) {
    if (batchable(trees)) return run_batched(trees);
    out_.assign(trees.size(), {});
    int scratch = nuser_;
    auto take_scratch = [&]() -> Seq& {
      if (scratch >= m_->nseq()) fail("inkling2: too many trees without a slot in one pass");
      return m_->seq(scratch++);
    };
    std::vector<Seq*> base(trees.size(), nullptr);
    for (size_t i = 0; i < trees.size(); ++i) {
      const TreeSpec& t = trees[i];
      if (t.commit_chain > 0) fail("inkling2: no verify-commit");
      if (t.n_images > 0) fail("inkling2: text only (no vision tower yet)");
      if (t.out_hidden || t.out_last_hidden || t.out_rows_hidden) fail("inkling2: hidden-state readouts are not supported");
      if (t.root_len <= 0 && t.n_leaves <= 0) fail("inkling2: empty tree");
      out_[i].resize(size_t(std::max(0, t.n_leaves)) + (t.score_root ? 1 : 0));
      if (t.root_len <= 0) {  // leaves straight off the parent
        if (t.parent < 0) fail("inkling2: leaves without a root need a parent");
        base[i] = &any(t.parent);
        continue;
      }
      const int save_len = t.save_len > 0 ? std::min(t.save_len, t.root_len) : t.root_len;
      Seq& tgt = t.save >= 0 ? user(t.save) : t.work >= 0 ? user(t.work) : take_scratch();
      if (t.parent >= 0) {
        m_->fork(tgt, any(t.parent));
        if (t.loop_passes > 0 && t.loop_passes != tgt.passes)
          fail("inkling2: a tree asks for " + std::to_string(t.loop_passes) + " loop passes on a sequence started with " +
               std::to_string(tgt.passes));
      } else {
        m_->reset(tgt, t.loop_passes);
      }
      const int first = t.save >= 0 ? save_len : t.root_len;
      float* lg = nullptr;
      if (t.score_root && first == t.root_len) {
        out_[i].back().logits.resize(size_t(m_->cfg().Vu));
        lg = out_[i].back().logits.data();
      }
      segment(tgt, t.root, first, lg);
      base[i] = &tgt;
      if (first < t.root_len) {  // the checkpoint at save_len is taken: the rest continues in the work slot
        Seq& rest = (t.work >= 0 && &user(t.work) != &tgt) ? user(t.work) : take_scratch();
        m_->fork(rest, tgt);
        float* lg2 = nullptr;
        if (t.score_root) {
          out_[i].back().logits.resize(size_t(m_->cfg().Vu));
          lg2 = out_[i].back().logits.data();
        }
        segment(rest, t.root + first, t.root_len - first, lg2);
        base[i] = &rest;
      } else if (t.work >= 0 && &user(t.work) != &tgt) {
        m_->fork(user(t.work), tgt);
      }
    }
    // leaves: each continues its tree's root in a scratch slot, never seeing the others
    for (size_t i = 0; i < trees.size(); ++i) {
      const TreeSpec& t = trees[i];
      for (int k = 0; k < t.n_leaves; ++k) {
        const int n = t.leaf_offsets[k + 1] - t.leaf_offsets[k];
        if (n <= 0) fail("inkling2: empty leaf");
        Seq& s = scratch < m_->nseq() ? m_->seq(scratch) : take_scratch();
        m_->fork(s, *base[i]);
        Readout& r = out_[i][size_t(k)];
        r.logits.resize(size_t(m_->cfg().Vu));
        segment(s, t.leaf_tokens + t.leaf_offsets[k], n, r.logits.data());
      }
    }
    for (size_t i = 0; i < trees.size(); ++i)
      for (size_t r = 0; r < out_[i].size(); ++r)
        if (!out_[i][r].logits.empty()) finish_readout(trees[i], out_[i][r], int(r));
  }

  static uint64_t tk_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
  static float tk_uniform(uint64_t seed, uint64_t pos, uint64_t id) {
    uint64_t x = tk_mix(seed + 0x9E3779B97F4A7C15ull);
    x = tk_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
    x = tk_mix(x ^ id);
    return float(x >> 40) * 0x1.0p-24f + 0x1.0p-25f;
  }
  int32_t draw_token(const TreeSpec& t, const float* L, int64_t pos) {
    const int V = m_->cfg().Vu;
    if (!(t.topk > 0 && t.gpu_draw)) {
      int am = 0;
      for (int i = 1; i < V; ++i)
        if (L[i] > L[am]) am = i;
      return am;
    }
    TreeSpec u = t;
    u.draw_pos0 = pos;
    u.out_argmax = nullptr, u.out_lse = nullptr, u.out_cand_logits = nullptr;
    Readout r;
    r.logits.assign(L, L + V);
    finish_readout(u, r);
    return r.sampled >= 0 ? r.sampled : r.argmax;
  }
  // Readout ri of tree t (leaves first, then the root): DeepSeek-V4.1's (dsv4_model.h finish_readout).
  void finish_readout(const TreeSpec& t, Readout& o, int ri = 0) {
    const bool leaf = ri < t.n_leaves;
    const int64_t pos = t.draw_pos0 + (leaf ? int64_t(t.leaf_offsets[ri + 1] - t.leaf_offsets[ri]) : 0);
    const int V = m_->cfg().Vu;
    const float* L = o.logits.data();
    int am = 0;
    float mx = L[0];
    for (int i = 1; i < V; ++i)
      if (L[i] > mx) mx = L[i], am = i;
    o.argmax = am;
    double se = 0;
    for (int i = 0; i < V; ++i) se += std::exp(double(L[i] - mx));
    o.lse = float(double(mx) + std::log(se));
    if (t.out_argmax) t.out_argmax[ri] = am;
    if (t.out_lse) t.out_lse[ri] = o.lse;
    const int K = std::min(32, std::max(t.topk, t.topk_min));
    if (K > 0) {
      const float it = (t.topk > 0 && t.temperature > 0) ? 1.0f / t.temperature : 1.0f;
      std::vector<int32_t> id(static_cast<size_t>(V));
      std::iota(id.begin(), id.end(), 0);
      std::partial_sort(id.begin(), id.begin() + K, id.end(), [&](int a, int b) {
        const float xa = L[a] * it, xb = L[b] * it;
        return xa > xb || (xa == xb && a < b);
      });
      o.tk_ids.assign(id.begin(), id.begin() + K);
      o.tk_x.resize(size_t(K));
      for (int i = 0; i < K; ++i) o.tk_x[size_t(i)] = L[o.tk_ids[size_t(i)]] * it;
      const float M = o.tk_x[0];
      float tot = 0.0f;
      for (int i = 0; i < V; ++i) tot += std::exp(L[i] * it - M);
      o.tk_max = M, o.tk_total = tot;
      o.sampled = -1;
      if (t.topk > 0 && t.gpu_draw) {
        const int head = std::min(K, std::max(1, t.topk));
        float pr[32];
        for (int q = 0; q < head; ++q) pr[q] = std::exp(o.tk_x[size_t(q)] - M) / tot;
        int keep = head;
        if (t.min_p > 0.0f) {
          const float fl = t.min_p * pr[0];
          keep = 0;
          while (keep < head && pr[keep] >= fl) ++keep;
        }
        if (t.top_p < 1.0f) {
          float sum = 0.0f;
          for (int q = 0; q < keep; ++q) sum += pr[q];
          const float target = t.top_p * sum;
          float acc = 0.0f;
          int cut = keep;
          for (int q = 0; q < keep; ++q) {
            acc += pr[q];
            if (acc >= target) {
              cut = q + 1;
              break;
            }
          }
          keep = cut;
        }
        float best = -INFINITY;
        int sampled = o.tk_ids[0];
        for (int q = 0; q < std::max(keep, 1); ++q) {
          if (!(pr[q] > 0.0f)) continue;
          const float g = -std::log(-std::log(tk_uniform(t.seed, uint64_t(pos), uint64_t(int64_t(o.tk_ids[size_t(q)])))));
          const float sc = std::log(pr[q]) + g;
          if (sc > best) best = sc, sampled = o.tk_ids[size_t(q)];
        }
        o.sampled = sampled;
      }
    }
    if (leaf && t.out_cand_logits && t.cand_offsets && t.cand_ids)
      for (int j = t.cand_offsets[ri]; j < t.cand_offsets[ri + 1]; ++j) t.out_cand_logits[j] = L[t.cand_ids[j]];
  }
};

}  // namespace espetero::native::inkling2
