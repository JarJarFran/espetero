// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante-3.1-air-VL decoder layers on the forest path (docs/lingsante.md 5): KDA in the
// linear layers (forest's conv_prep and state slots, ling_kda_gate / ling_kda_tr, the sigmoid
// gated norm), MLA in the others (absorbed queries against forest's paged pool at kv_dim 288,
// 88_ling.metal), then a dense SwiGLU MLP (layers < n_dense) or the experts routed by ling_route
// plus the ungated shared expert. SwiGLU limits ride on the gate/up matrices' act constant.
// Weights: ling_load.h. The Qwen loop in forest.h is not touched.
#pragma once

namespace espetero::native {

struct LingMlaPagedParamsHost {
  int32_t H, ld, q_off, kva_off, g_off, bt, n_trees, eps_bits;
  float theta;
  int32_t sel[32];
  uint64_t kv_base;
};
struct LingKdaGateParamsHost {
  int32_t H, ldx, f_off, b_off;
  float lb;
};
struct LingRouteParamsHost {
  int32_t E, k, M, ld;
  int32_t ngroup, topkg, has_sg;
  float scale;
};

// Everything the layer loop reads from run_forest.
struct LingPassIn {
  int M = 0, N = 0;
  bool prune = false;
  int n_trees = 0;
  Buf trees, desc, pos, blocks, readout_rows;
  Buf saves;  // KVSaveRec entries into the paged pool
  size_t n_saves = 0;
  Buf conv_src, row_slot, conv_jobs;
  size_t n_conv_jobs = 0;
  Buf segs_root, segs_leaf;
  size_t n_root = 0, n_leaf = 0;
};

inline void ling_encode_layers(Model& m, Enc& E, const LingPassIn& P) {
  const Config& c = m.cfg;
  Scratch& s = m.sc;
  const StatePool& S = m.st;
  const KVPool& K = m.kv;
  const int M = P.M;
  const int C = c.C(), Vd = c.Vd(), ldl = c.lin_ld(), lda = c.full_ld(), qd = c.H * c.HD, kvd = c.kv_dim();
  if (kvd != 288 || K.kv_dim != 288) fail("LingSante: the KV pool must run at kv_dim 288");
  auto rmsnorm = [&](id<MTLBuffer> X, const Buf& w, id<MTLBuffer> Y, int rows) {
    E.pipe("rmsnorm");
    E.set(0, X);
    E.set(1, w);
    E.set(2, Y);
    E.bytes(3, c.D);
    E.bytes(4, c.eps);
    const int g = 0;
    E.set(5, X);
    E.bytes(6, g);
    E.rd(X);
    E.wr(Y);
    E.groups(MTLSizeMake(size_t(rows), 1, 1), MTLSizeMake(256, 1, 1));
  };
  LingMlaPagedParamsHost mp{c.H, lda, 0, qd, qd + c.mla_rank + c.rot, K.bt, P.n_trees, 0, float(c.theta), {}, 0};
  std::memcpy(&mp.eps_bits, &c.eps, 4);
  std::memcpy(mp.sel, c.rope_sel, sizeof mp.sel);

  auto kda = [&](const Layer& L) {
    const int k = L.index_in_kind;
    gemm_runs(E, m.tune, L.in_proj, s.xn, 0, c.D, s.proj, 0, ldl, M, 0);
    const uint64_t conv_base = S.conv_base[size_t(k)], st_base = S.st_base[size_t(k)];
    // (a_off = C: conv_prep's GDN gates land in s.gb unread; KDA's come from ling_kda_gate)
    const ConvParams cp{C, ldl, C, c.Hk, c.Hv, c.qk_eps, conv_base, S.conv_floats};
    const size_t conv_lo = conv_base * 4, conv_hi = (conv_base + S.conv_floats * size_t(S.n_slots)) * 4;
    const size_t st_lo = st_base * 4, st_hi = (st_base + S.st_floats * size_t(S.n_slots)) * 4;
    E.pipe("conv_prep");
    E.set(0, s.proj);
    E.set(1, S.buf);
    E.set(2, P.conv_src);
    E.set(3, L.conv_w);
    E.set(4, s.qo);
    E.set(5, s.gb);
    E.set(6, L.a_log);
    E.set(7, L.dt_bias);
    E.bytes(8, cp);
    E.set(9, P.row_slot);
    E.rd(s.proj);
    E.rd(S.buf, conv_lo, conv_hi);
    E.wr(s.qo);
    E.wr(s.gb);
    E.groups(MTLSizeMake(size_t(2 * c.Hk + c.Hv + 3) / 4, size_t(M), 1), MTLSizeMake(128, 1, 1));
    if (P.n_conv_jobs) {
      E.pipe("conv_state_save");
      E.set(0, s.proj);
      E.set(1, S.buf);
      E.set(2, P.conv_jobs);
      E.bytes(3, cp);
      E.rd(s.proj);
      E.rd(S.buf, conv_lo, conv_hi);
      E.wr(S.buf, conv_lo, conv_hi);
      E.threads(MTLSizeMake(size_t(C), P.n_conv_jobs, 1), MTLSizeMake(256, 1, 1));
    }
    const LingKdaGateParamsHost gp{c.H, ldl, C, C + 2 * Vd, c.kda_lb};
    E.pipe("ling_kda_gate");
    E.set(0, s.proj);
    E.set(1, L.a_log);
    E.set(2, L.dt_bias);
    E.set(3, s.kda_gk);
    E.set(4, s.kda_beta);
    E.bytes(5, gp);
    E.rd(s.proj);
    E.wr(s.kda_gk);
    E.wr(s.kda_beta);
    E.threads(MTLSizeMake(size_t(Vd + c.H), size_t(M), 1), MTLSizeMake(64, 1, 1));
    const DeltaParams dp{c.Hk, c.Hv, C, 0, st_base, S.st_floats};
    auto delta = [&](const Buf& segs, size_t nseg, bool writes) {
      if (!nseg) return;
      const int R = nseg <= 1 ? 8 : 16;
      E.pipe("ling_kda_tr" + std::to_string(R));
      E.set(0, s.qo);
      E.set(1, s.kda_gk);
      E.set(2, S.buf);
      E.set(3, s.kda_beta);
      E.set(4, s.y);
      E.set(5, segs);
      E.bytes(6, dp);
      E.rd(s.qo);
      E.rd(s.kda_gk);
      E.rd(s.kda_beta);
      E.rd(S.buf, st_lo, st_hi);
      if (writes) E.wr(S.buf, st_lo, st_hi);
      E.wr(s.y);
      E.threads(MTLSizeMake(32, size_t(c.Dv / R), nseg * size_t(c.Hv)), MTLSizeMake(32, 4, 1));
    };
    delta(P.segs_root, P.n_root, true);
    delta(P.segs_leaf, P.n_leaf, false);
    // o_norm(y) * sigmoid(g), g at column C + Vd of the projection
    E.pipe("gated_rmsnorm_sig");
    E.set(0, s.y);
    E.set(1, s.proj, sizeof(float) * size_t(C + Vd));
    E.set(2, L.gnorm);
    E.set(3, s.yn);
    E.bytes(4, Vd);
    E.bytes(5, ldl);
    E.bytes(6, c.eps);
    E.rd(s.y);
    E.rd(s.proj);
    E.wr(s.yn);
    E.groups(MTLSizeMake(size_t(c.Hv + 3) / 4, size_t(M), 1), MTLSizeMake(128, 1, 1));
    gemm(E, m.tune, L.out, s.yn, 0, Vd, s.h, 0, c.D, M, 1);
  };

  auto mla = [&](const Layer& L) {
    const int k = L.index_in_kind;
    gemm_runs(E, m.tune, L.in_proj, s.xn, 0, c.D, s.proj, 0, lda, M, 0);
    LingMlaPagedParamsHost p = mp;
    p.kv_base = uint64_t(K.layer_base(k));
    E.pipe("ling_mla_kv_p");
    E.set(0, s.proj);
    E.set(1, L.kv_norm);
    E.set(2, P.pos);
    E.set(3, s.Kb);
    E.set(4, s.Vb);
    E.bytes(5, p);
    E.rd(s.proj);
    E.wr(s.Kb);
    E.wr(s.Vb);
    E.groups(MTLSizeMake(size_t(M), 1, 1), MTLSizeMake(256, 1, 1));
    E.pipe("ling_mla_q_p");
    E.set(0, s.proj);
    E.set(1, L.mla_wk);
    E.set(2, P.pos);
    E.set(3, s.ml_ql);
    E.bytes(4, p);
    E.rd(s.proj);
    E.wr(s.ml_ql);
    E.groups(MTLSizeMake(size_t(M), size_t(c.H), 1), MTLSizeMake(256, 1, 1));
    const size_t kv_lo = size_t(p.kv_base) * 2, kv_hi = (size_t(p.kv_base) + K.region_halves) * 2;
    E.pipe("ling_mla_attn_p");
    E.set(0, s.ml_ql);
    E.set(1, s.Kb);
    E.set(2, s.Vb);
    E.set(3, K.buf);
    E.set(4, P.blocks);
    E.set(5, P.desc);
    E.set(6, P.trees);
    E.set(7, s.ml_ol);
    E.bytes(8, p);
    E.rd(s.ml_ql);
    E.rd(s.Kb);
    E.rd(s.Vb);
    E.rd(K.buf, kv_lo, kv_hi);
    E.wr(s.ml_ol);
    E.groups(MTLSizeMake(size_t(M), size_t(c.H), 1), MTLSizeMake(256, 1, 1));
    if (P.n_saves) {  // the batch rows' entries into the pool, after the attention read them from Kb / Vb
      const AttnParams ap{c.H, c.Hkv, qd, kvd, 0, K.bt, p.kv_base};
      E.pipe("kv_save");
      E.set(0, s.Kb);
      E.set(1, s.Vb);
      E.set(2, K.buf);
      E.set(3, P.saves);
      E.bytes(4, ap);
      E.rd(s.Kb);
      E.rd(s.Vb);
      E.wr(K.buf, kv_lo, kv_hi);
      E.threads(MTLSizeMake(size_t(kvd / 8), P.n_saves, 1), MTLSizeMake(64, 1, 1));
    }
    E.pipe("ling_mla_v_p");
    E.set(0, s.ml_ol);
    E.set(1, L.mla_wv);
    E.set(2, s.proj);
    E.set(3, s.O);
    E.bytes(4, p);
    E.rd(s.ml_ol);
    E.rd(s.proj);
    E.wr(s.O);
    E.groups(MTLSizeMake(size_t(M), size_t(c.H), 1), MTLSizeMake(128, 1, 1));
    gemm(E, m.tune, L.out, s.O, 0, c.H * c.vd, s.h, 0, c.D, M, 1);
  };

  // Routed experts into z.ys (ling_route -> moe_sort -> grouped SwiGLU gate/up and down GEMVs).
  std::string route_dump;  // (parity) set by the layer loop: the routed ids [rows][k] after ling_route go here
  std::string route_force;  // (debug) set by the layer loop: a reference route file whose ids replace the routed ones
  auto experts = [&](const Layer& L, id<MTLBuffer> X, int rows) {
    ensure_moe_scratch(m, rows);
    MoeScratch& z = m.mz;
    gemm(E, m.tune, L.router, X, 0, c.D, z.logits, 0, c.E, rows, 0);
    const LingRouteParamsHost rp{c.E, c.k, rows, c.E, c.n_group, c.topk_group, 0, c.route_scale};
    E.pipe("ling_route");
    E.set(0, z.logits);
    E.set(1, L.expert_bias);
    E.set(2, z.ids);
    E.set(3, z.w);
    E.bytes(4, rp);
    E.set(5, z.sgate);
    E.rd(z.logits);
    E.wr(z.ids);
    E.wr(z.w);
    E.groups(MTLSizeMake(size_t(rows), 1, 1), MTLSizeMake(size_t((c.E + 31) / 32 * 32), 1, 1));
    if (!route_force.empty()) {  // (debug) rows 0..rows-1 take the reference's experts; weights from the engine's logits
      E.flush();
      if (FILE* fh = std::fopen(route_force.c_str(), "rb")) {
        std::vector<int> ref(size_t(rows) * size_t(c.k));
        const size_t got = std::fread(ref.data(), sizeof(int), ref.size(), fh);
        std::fclose(fh);
        if (got == ref.size()) {
          const float* lg = static_cast<const float*>([z.logits contents]);
          int* ids = static_cast<int*>([z.ids contents]);
          float* w = static_cast<float*>([z.w contents]);
          for (int r = 0; r < rows; ++r) {
            float sum = 0.0f, sv[16];
            for (int j = 0; j < c.k; ++j) {
              const int x = ref[size_t(r) * size_t(c.k) + size_t(j)];
              sv[j] = 1.0f / (1.0f + std::exp(-lg[size_t(r) * size_t(c.E) + size_t(x)]));
              sum += sv[j];
            }
            for (int j = 0; j < c.k; ++j) {
              ids[size_t(r) * size_t(c.k) + size_t(j)] = ref[size_t(r) * size_t(c.k) + size_t(j)];
              w[size_t(r) * size_t(c.k) + size_t(j)] = sv[j] * c.route_scale / (sum + 1e-20f);
            }
          }
        }
      }
    }
    if (!route_dump.empty()) {
      E.flush();
      if (FILE* fh = std::fopen(route_dump.c_str(), "wb")) {
        std::fwrite([z.ids contents], sizeof(int), size_t(rows) * size_t(c.k), fh);
        std::fclose(fh);
      }
    }
    const int gu_blocks = (2 * c.Ie + 31) / 32, down_blocks = (c.D + 31) / 32;
    const MoeSortParams sp{c.E, c.k, rows, gu_blocks, down_blocks, 0, 0};
    E.pipe("moe_sort");
    E.set(0, z.ids);
    E.set(1, z.offsets);
    E.set(2, z.tiles);
    E.set(3, z.ntiles);
    E.set(4, z.rowmap);
    E.set(5, z.slotpos);
    E.bytes(6, sp);
    E.set(7, z.ids);
    E.rd(z.ids);
    E.wr(z.offsets);
    E.wr(z.tiles);
    E.wr(z.ntiles);
    E.wr(z.rowmap);
    E.wr(z.slotpos);
    E.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    auto grouped = [&](const QW& w, id<MTLBuffer> A, int lda_, int gather_rows, id<MTLBuffer> Y, int ldy, int Ne, int epi) {
      const std::string name = moe_gemv_name(w, nullptr, false, rows, epi, false, 8);
      E.pipe(name, w.fc());
      gemm_tag(E, name, w.out, w.in, rows);
      const MoeGemmParams gp{Ne, w.out, w.in, lda_, ldy, gather_rows, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0};
      E.set(0, A);
      E.set(1, w.wr);
      E.set(2, w.sb);
      E.set(3, w.wh ? w.wh : w.wr);
      E.set(4, Y);
      E.bytes(5, gp);
      E.set(6, z.tiles);
      E.set(7, z.ntiles);
      E.set(8, z.rowmap);
      E.set(9, w.wr);  // no shared expert tile (shared_e = -1): unread
      E.set(10, w.sb);
      E.set(11, w.wh ? w.wh : w.wr);
      E.set(12, w.wr);  // staged records and loading flags: unread (st_count 0, split 0)
      E.set(13, w.sb);
      E.set(14, w.wh ? w.wh : w.wr);
      E.set(15, z.tiles);
      E.rd(A);
      E.rd(z.tiles);
      E.rd(z.rowmap);
      E.rd(z.ntiles);
      E.wr(Y);
      E.groups_indirect(z.ntiles, epi == 2 ? 0 : 12, MTLSizeMake(32 * 8, 1, 1));
    };
    grouped(L.experts_gu, X, c.D, 1, z.act, c.Ie, 2 * c.Ie, 2);
    if (m.tap_pass && layer_index(m, L) >= 0) {  // (calibration) the experts' down inputs, their experts and act rows
      const size_t pairs = size_t(rows) * size_t(c.k);
      Model::TapRec r;
      r.layer = layer_index(m, L);
      r.kind = 4;  // ActivationSink::kExpertIn
      r.n = rows;
      r.width = c.Ie;
      r.k = c.k;
      r.off = tap_copy(m, E, z.act, 0, pairs * size_t(c.Ie) * 2);
      r.ids_off = tap_copy(m, E, z.ids, 0, pairs * 4);
      r.pos_off = tap_copy(m, E, z.slotpos, 0, pairs * 4);
      r.w_off = tap_copy(m, E, z.w, 0, pairs * 4);  // the routing weights of the pairs ([rows][k])
      r.has_w = true;
      m.tap_recs.push_back(r);
    }
    grouped(L.experts_down, z.act, c.Ie, 0, z.ys, c.D, c.D, 0);
  };

  // Parity (tools/lingsante_ref.py dumps): ESPETERO_LING_DUMP=dir writes every layer's residual rows of each pass
  // with more than one row (P<pass>_h<layer>.f32, fp32 [M][D]); ESPETERO_LING_LAYERS=n runs the first n layers only.
  static const char* dump = std::getenv("ESPETERO_LING_DUMP");
  static const int env_layers = [] {
    const char* e = std::getenv("ESPETERO_LING_LAYERS");
    return e && *e ? std::max(1, std::atoi(e)) : 0;
  }();
  static int dump_pass = 0;
  const bool dumping = dump && *dump && M > 1 && !m.chain_active;
  if (dumping) ++dump_pass;
  const int n_layers = env_layers > 0 ? std::min(env_layers, c.L) : c.L;
  auto dump_h = [&](const std::string& tag) {  // the residual rows now (a flush: the pass waits here)
    E.flush();
    const std::string f = std::string(dump) + "/P" + std::to_string(dump_pass) + "_" + tag + ".f32";
    if (FILE* fh = std::fopen(f.c_str(), "wb")) {
      std::fwrite([s.h contents], sizeof(float), size_t(M) * size_t(c.D), fh);
      std::fclose(fh);
    }
  };
  if (dumping) dump_h("emb");
  for (int li = 0; li < n_layers; ++li) {
    const Layer& L = m.layers[size_t(li)];
    rmsnorm(s.h, L.in_norm, s.xn, M);
    if (L.linear) kda(L);
    else mla(L);
    if (dumping) dump_h("m" + std::to_string(li));  // after the mixer (reference: h_{l-1} + a_l)
    rmsnorm(s.h, L.post_norm, s.xn, M);
    tap_rows(m, E, li, 2, s.xn, M, c.D);  // (calibration) ActivationSink::kMlpIn: the router's / experts' / MLP's input
    // dense MLP or shared expert (ungated): s.h += down(swiglu(gate_up(xn)))
    shared_mlp_in(m, E, L, s.xn, s.act, M);
    tap_rows(m, E, li, 3, s.act, M, L.I);  // ActivationSink::kDownIn
    if (dumping && li == 0) {  // (debug) the MLP's normed input and SwiGLU output, fp16
      E.flush();
      for (auto [b, w, tag] : {std::tuple{s.xn, c.D, "xn0"}, std::tuple{s.act, L.I, "act0"}}) {
        const std::string f = std::string(dump) + "/P" + std::to_string(dump_pass) + "_" + tag + ".f16";
        if (FILE* fh = std::fopen(f.c_str(), "wb")) {
          std::fwrite([b contents], 2, size_t(M) * size_t(w), fh);
          std::fclose(fh);
        }
      }
    }
    gemm(E, m.tune, L.down, s.act, 0, L.I, s.h, 0, c.D, M, 1);
    if (L.moe) {
      // ESPETERO_LING_FORCE_ROUTES=dir (debug, off by default): in the dumped passes listed by
      // ESPETERO_LING_FORCE_PASSES (default "1,2": the passes that start at position 0), row r takes
      // dir/route<l>.i32's experts for position r. Routing flips against the reference are then ruled out.
      static const char* force = std::getenv("ESPETERO_LING_FORCE_ROUTES");
      static const std::string fpasses = [] {
        const char* v = std::getenv("ESPETERO_LING_FORCE_PASSES");
        return "," + std::string(v && *v ? v : "1,2") + ",";
      }();
      route_force = dumping && force && *force && fpasses.find("," + std::to_string(dump_pass) + ",") != std::string::npos
                        ? std::string(force) + "/route" + std::to_string(li) + ".i32"
                        : "";
      route_dump = dumping ? std::string(dump) + "/P" + std::to_string(dump_pass) + "_route" + std::to_string(li) + ".i32" : "";
      experts(L, s.xn, M);
      MoeScratch& z = m.mz;
      const Q3MoeOutParamsHost op{c.D, c.k, c.eps, 0};
      E.pipe("q3m_moe_out");
      E.set(0, z.ys);
      E.set(1, z.slotpos);
      E.set(2, z.w);
      E.set(3, s.h);
      E.set(4, L.post_norm);  // (nout 0: unread)
      E.set(5, s.xn);
      E.bytes(6, op);
      E.rd(z.ys);
      E.rd(z.slotpos);
      E.rd(z.w);
      E.rd(s.h);
      E.wr(s.h);
      E.groups(MTLSizeMake(size_t(M), 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (dumping) {
      E.flush();
      const std::string f = std::string(dump) + "/P" + std::to_string(dump_pass) + "_h" + std::to_string(li) + ".f32";
      if (FILE* fh = std::fopen(f.c_str(), "wb")) {
        std::fwrite([s.h contents], sizeof(float), size_t(M) * size_t(c.D), fh);
        std::fclose(fh);
      }
    }
  }
  // A pruned pass reads its readout rows from s.hc (every row ran the last layer here).
  if (P.prune && P.N > 0) {
    E.pipe("gather_rows_f32");
    E.set(0, s.h);
    E.set(1, s.hc);
    E.set(2, P.readout_rows);
    E.bytes(3, c.D);
    E.rd(s.h);
    E.wr(s.hc);
    E.threads(MTLSizeMake(size_t(c.D / 4), size_t(P.N), 1), MTLSizeMake(64, 1, 1));
  }
}

// Kernels the LingSante path uses (prewarm).
inline void ling_pipelines(const Model& m, std::vector<std::pair<std::string, int>>& out) {
  for (const char* k : {"conv_prep", "conv_state_save", "ling_kda_gate", "ling_kda_tr8", "ling_kda_tr16", "gated_rmsnorm_sig",
                        "ling_mla_kv_p", "ling_mla_q_p", "ling_mla_attn_p", "ling_mla_v_p", "kv_save", "kv_copy_blocks",
                        "ling_route", "moe_sort", "q3m_moe_out", "rmsnorm", "gather_rows_f32"})
    out.push_back({k, 0});
}

}  // namespace espetero::native
