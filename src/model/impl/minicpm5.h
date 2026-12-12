// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// MiniCPM5 MoE forward pass (`minicpm5_moe`, MiniCPM5-15B-A2.5B): the decoder
// layers of a forest pass, encoded by run_forest (forest.h) after the
// embedding, with the rows, trees, readouts and paged KV block lists of the
// Qwen3-Omni path (whose planner and Q3PassIn it shares). Per layer:
//
//   x  = rmsnorm(h) * input_layernorm                      (the previous layer's last kernel)
//   [q | g] (per head), k, v = x Wqg, x Wk, x Wv
//   q, k = rope(q), rope(k)                                (rotate-half pairs, the whole head)
//   h += (attention(q / sqrt(HD), k, v) * sigmoid(g)) Wo   (GQA)
//   x2 = rmsnorm(h) * post_attention_layernorm
//   layers < n_dense:  h += down(silu(x2 Wg) * x2 Wu)
//   the others:        h += shared(x2) + sum over the k experts picked by
//                      sigmoid(x2 Wr) + bias (route_scale * the picked
//                      sigmoids, renormalized) of down(silu(x2 Wg) * x2 Wu)
//
// Semantics of transformers' models/minicpm5_moe (Apache 2.0,
// THIRD_PARTY_NOTICES.md). Attention: Gemma 4's forest kernels at 128-dim
// heads (82_qwen3_omni.metal, 89_minicpm5.metal); routing: ling_route
// (88_ling.metal); experts: the grouped MoE GEMVs (15_moe.metal, SwiGLU);
// combine: q3m_moe_out. No MTP head, no verify-commit. Weights: minicpm5_load.h.
#pragma once

namespace espetero::native {

struct Mcp5PrepParamsHost {
  int32_t H, Hkv, ld, k_off, v_off, q_ld, kv_ld;
  float qscale;
};
struct Mcp5GateParamsHost {
  int32_t H, HD, ld, o_ld;
};

// Attention geometry: G = H / Hkv query heads per KV head, in threadgroups of
// at most 8 (GQA 16: two groups per KV head).
inline int mcp5_split(const Config& c) { return c.H / c.Hkv > 8 ? c.H / c.Hkv / 8 : 1; }
inline std::string mcp5_attn_kernel(const Config& c, bool dec) {
  const int G = c.H / c.Hkv;
  if (G > 8) return dec ? "g4_attention_dec128_g8s2" : "g4_attention128_g8s2";
  return std::string(dec ? "g4_attention_dec128_g" : "g4_attention128_g") + std::to_string(G);
}

inline void mcp5_encode_layers(Model& m, Enc& E, const Q3PassIn& P) {
  const Config& c = m.cfg;
  Scratch& s = m.sc;
  const int M = P.M, N = P.N;
  const int qd = c.H * c.HD, kvd = c.kv_dim(), ld = 2 * qd + 2 * kvd, split = mcp5_split(c), Gk = c.H / c.Hkv / split;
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
  auto gather = [&](id<MTLBuffer> src, id<MTLBuffer> dst, int width, bool f32) {
    E.pipe(f32 ? "gather_rows_f32" : "gather_rows_f16");
    E.set(0, src);
    E.set(1, dst);
    E.set(2, P.readout_rows);
    E.bytes(3, width);
    E.rd(src);
    E.wr(dst);
    E.threads(MTLSizeMake(size_t(width / 4), size_t(N), 1), MTLSizeMake(64, 1, 1));
  };
  // Forest attention of one layer, writing s.O (as qwen3_omni.h: long prompt
  // passes at long contexts in groups of tiles, each committed on its own).
  static const size_t split_rk = [] {
    const char* e = std::getenv("ESPETERO_ATTN_SPLIT");
    return size_t(e && *e ? std::atoi(e) : 16) << 20;
  }();
  auto attention = [&](int layer_k) {
    const G4Plan& A = *P.plan;
    if (A.tiles.empty()) return;
    const KVPool& K = m.kv;
    const bool dec = g4_dec(m, A.trees.size(), [&](size_t i) { return A.trees[i].M; });
    const int groups = c.Hkv * split;
    const G4AttnParamsHost ap{c.H, groups, qd, kvd, K.bt, 0, 0, 0, uint64_t(K.layer_base(layer_k))};
    std::vector<size_t> cut{0};
    if (split_rk > 0 && !dec && !P.chained && !m.chain_active && M >= 64) {
      size_t acc = 0;
      for (size_t i = 0; i < A.tiles.size(); ++i) {
        const G4TileRec& tr = A.tiles[i];
        const size_t w = size_t(8) * (size_t(tr.k1 - tr.k0) + size_t(A.trees[size_t(tr.tree)].M));
        if (acc > 0 && acc + w > split_rk) cut.push_back(i), acc = 0;
        acc += w;
      }
    }
    cut.push_back(A.tiles.size());
    for (size_t gi = 0; gi + 1 < cut.size(); ++gi) {
      if (gi > 0) E.flush();
      E.pipe(mcp5_attn_kernel(c, dec));
      E.set(0, s.Q);
      E.set(1, s.Kb);
      E.set(2, s.Vb);
      E.set(3, K.buf);
      E.set(4, P.blocks);
      E.set(5, P.desc);
      E.set(6, P.pos);
      E.set(7, s.O);
      E.bytes(8, ap);
      E.set(9, P.tiles, cut[gi] * sizeof(G4TileRec));
      E.set(10, P.trees);
      E.set(11, P.parts);
      E.rd(s.Q);
      E.rd(s.Kb);
      E.rd(s.Vb);
      E.rd(K.buf, size_t(ap.kv_base) * 2, (size_t(ap.kv_base) + K.region_halves) * 2);
      E.wr(s.O);
      if (A.parts) E.wr(P.parts.b, P.parts.off, P.parts.off + P.parts_bytes);
      E.groups(MTLSizeMake(size_t(groups), cut[gi + 1] - cut[gi], 1), MTLSizeMake(size_t(dec ? 64 : 32 * Gk), 1, 1));
    }
    if (!A.combine.empty()) {
      E.pipe("g4_attention_combine128");
      E.set(0, P.parts);
      E.set(1, s.O);
      E.bytes(2, ap);
      E.set(3, P.comb);
      E.rd(P.parts.b, P.parts.off, P.parts.off + P.parts_bytes);
      E.wr(s.O);
      E.threads(MTLSizeMake(size_t(c.HD / 4), size_t(c.H), A.combine.size() * 8), MTLSizeMake(32, 1, 1));
    }
  };
  auto kv_save = [&](int layer_k) {
    if (!P.n_saves) return;
    const KVPool& K = m.kv;
    const AttnParams ap{c.H, c.Hkv, qd, kvd, 0, K.bt, uint64_t(K.layer_base(layer_k))};
    E.pipe("kv_save");
    E.set(0, s.Kb);
    E.set(1, s.Vb);
    E.set(2, K.buf);
    E.set(3, P.saves);
    E.bytes(4, ap);
    E.rd(s.Kb);
    E.rd(s.Vb);
    E.wr(K.buf, size_t(ap.kv_base) * 2, (size_t(ap.kv_base) + K.region_halves) * 2);
    E.threads(MTLSizeMake(size_t(kvd / 8), P.n_saves, 1), MTLSizeMake(64, 1, 1));
  };
  // The routed experts of a layer into z.ys: router logits -> ling_route
  // (sigmoid + bias selection, renormalized weights times route_scale) ->
  // moe_sort -> grouped SwiGLU gate/up and down GEMVs.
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
    auto grouped = [&](const QW& w, id<MTLBuffer> A, int lda, int gather_rows, id<MTLBuffer> Y, int ldy, int Ne, int epi) {
      const bool fma_path = m.moe_fma && rows <= m.moe_fma_rows;
      const int ks_opt = epi == 2 ? m.moe_ks : m.moe_ks_dn;
      const int ks = fma_path ? (ks_opt == 4 || (ks_opt == 2 && rows <= 2) ? ks_opt : 8) : 8;
      const std::string name = moe_gemv_name(w, nullptr, fma_path, rows, epi, false, ks);
      E.pipe(name, w.fc());
      gemm_tag(E, name, w.out, w.in, rows);
      const MoeGemmParams gp{Ne, w.out, w.in, lda, ldy, gather_rows, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0};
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
      if (fma_path) {  // the folded route's buffers: unread
        E.set(12, z.rparts);
        E.set(13, z.ids);
        E.set(14, z.w);
        E.set(15, z.sgate);
        E.set(16, z.slotpos);
      } else {  // staged records and loading flags: unread (st_count 0, split 0)
        E.set(12, w.wr);
        E.set(13, w.sb);
        E.set(14, w.wh ? w.wh : w.wr);
        E.set(15, z.tiles);
      }
      E.rd(A);
      E.rd(z.tiles);
      E.rd(z.rowmap);
      E.rd(z.ntiles);
      E.wr(Y);
      E.groups_indirect(z.ntiles, epi == 2 ? 0 : 12, MTLSizeMake(size_t(32 * ks), 1, 1));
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

  // Parity: ESPETERO_MCP5_DUMP=dir writes the residual rows after every layer
  // of each pass with more than one row (P<pass>_h<layer>.f32, fp32 [M][D];
  // P<pass>_emb.f32 before the first; a pruned pass's last layer, which
  // continues with its readout rows only, is not written); ESPETERO_MCP5_LAYERS=n runs the first
  // n layers only (the final norm and readouts follow as usual).
  static const char* dump = std::getenv("ESPETERO_MCP5_DUMP");
  static const int env_layers = [] {
    const char* e = std::getenv("ESPETERO_MCP5_LAYERS");
    return e && *e ? std::max(1, std::atoi(e)) : 0;
  }();
  static int dump_pass = 0;
  const bool dumping = dump && *dump && M > 1 && !m.chain_active;
  if (dumping) ++dump_pass;
  auto dump_h = [&](const std::string& tag) {  // the residual rows now (a flush: the pass waits here)
    E.flush();
    const std::string f = std::string(dump) + "/P" + std::to_string(dump_pass) + "_" + tag + ".f32";
    if (FILE* fh = std::fopen(f.c_str(), "wb")) {
      std::fwrite([s.h contents], sizeof(float), size_t(M) * size_t(c.D), fh);
      std::fclose(fh);
    }
  };
  if (dumping) dump_h("emb");
  const int n_layers = env_layers > 0 ? std::min(env_layers, c.L) : c.L;
  rmsnorm(s.h, m.layers[0].in_norm, s.xn, M);
  for (int li = 0; li < n_layers; ++li) {
    const Layer& L = m.layers[size_t(li)];
    tap_rows(m, E, li, 0, s.xn, M, c.D);  // (calibration) ActivationSink::kAttnIn: q / k / v's input
    gemm_runs(E, m.tune, L.in_proj, s.xn, 0, c.D, s.proj, 0, ld, M, 0);
    {
      const Mcp5PrepParamsHost pp{c.H, c.Hkv, ld, 2 * qd, 2 * qd + kvd, qd, kvd, float(1.0 / std::sqrt(double(c.HD)))};
      E.pipe("mcp5_attn_prep128");
      E.set(0, s.proj);
      E.set(1, P.pos);
      E.set(2, m.inv_freq);
      E.set(3, s.Q);
      E.set(4, s.Kb);
      E.set(5, s.Vb);
      E.bytes(6, pp);
      E.rd(s.proj);
      E.wr(s.Q);
      E.wr(s.Kb);
      E.wr(s.Vb);
      E.groups(MTLSizeMake(size_t(c.H + 2 * c.Hkv + 3) / 4, size_t(M), 1), MTLSizeMake(128, 1, 1));
    }
    attention(L.index_in_kind);
    kv_save(L.index_in_kind);
    {  // the output gate: O *= sigmoid(g)
      const Mcp5GateParamsHost gp{c.H, c.HD, ld, qd};
      E.pipe("mcp5_gate");
      E.set(0, s.O);
      E.set(1, s.proj);
      E.bytes(2, gp);
      E.rd(s.O);
      E.rd(s.proj);
      E.wr(s.O);
      E.threads(MTLSizeMake(size_t(qd / 4), size_t(M), 1), MTLSizeMake(64, 1, 1));
    }
    tap_rows(m, E, li, 1, s.O, M, qd);  // ActivationSink::kMixOut: o_proj's input
    // The last layer of a pruned pass continues with the rows read out only.
    const bool last = li == n_layers - 1 && P.prune;
    int rows = M;
    id<MTLBuffer> Ob = s.O, Hb = s.h, Xb = s.xn, Ab = s.act;
    if (last) {
      if (N == 0) break;
      gather(s.O, s.mixc, qd, false);
      gather(s.h, s.hc, c.D, true);
      rows = N, Ob = s.mixc, Hb = s.hc, Xb = s.xc, Ab = s.actc;
    }
    gemm(E, m.tune, L.out, Ob, 0, qd, Hb, 0, c.D, rows, 1);
    rmsnorm(Hb, L.post_norm, Xb, rows);
    tap_rows(m, E, li, 2, Xb, rows, c.D);  // ActivationSink::kMlpIn: the router's / shared expert's / MLP's input
    // dense MLP or the shared expert (ungated): h += down(swiglu(gate_up(x2)))
    shared_mlp_in(m, E, L, Xb, Ab, rows);
    tap_rows(m, E, li, 3, Ab, rows, L.I);  // ActivationSink::kDownIn
    gemm(E, m.tune, L.down, Ab, 0, L.I, Hb, 0, c.D, rows, 1);
    const bool next = li + 1 < n_layers && !last;
    if (L.moe) {
      experts(L, Xb, rows);
      MoeScratch& z = m.mz;
      const Q3MoeOutParamsHost op{c.D, c.k, c.eps, next ? 1 : 0};
      E.pipe("q3m_moe_out");
      E.set(0, z.ys);
      E.set(1, z.slotpos);
      E.set(2, z.w);
      E.set(3, Hb);
      E.set(4, next ? m.layers[size_t(li + 1)].in_norm : L.post_norm);
      E.set(5, s.xn);
      E.bytes(6, op);
      E.rd(z.ys);
      E.rd(z.slotpos);
      E.rd(z.w);
      E.rd(Hb);
      E.wr(Hb);
      if (op.nout) E.wr(s.xn);
      E.groups(MTLSizeMake(size_t(rows), 1, 1), MTLSizeMake(256, 1, 1));
    } else if (next) {
      rmsnorm(Hb, m.layers[size_t(li + 1)].in_norm, s.xn, rows);
    }
    if (dumping && !last) dump_h("h" + std::to_string(li));
    if (last) break;
  }
}

// Kernels the MiniCPM5 path uses (prewarm).
inline void mcp5_pipelines(const Model& m, std::vector<std::pair<std::string, int>>& out) {
  const Config& c = m.cfg;
  for (const char* k : {"mcp5_attn_prep128", "mcp5_gate", "q3m_moe_out", "g4_attention_combine128", "ling_route", "moe_sort",
                        "kv_save", "rmsnorm", "gather_rows_f32", "gather_rows_f16"})
    out.push_back({k, 0});
  out.push_back({mcp5_attn_kernel(c, false), 0});
  out.push_back({mcp5_attn_kernel(c, true), 0});
  for (const Layer& L : m.layers) {
    if (!L.moe) continue;
    const QW& gu = L.experts_gu;
    const QW& dn = L.experts_down;
    out.push_back({moe_gemv_name(gu, nullptr, false, 8, 2, false, 8), gu.fc()});
    out.push_back({moe_gemv_name(dn, nullptr, false, 8, 0, false, 8), dn.fc()});
    if (!m.moe_fma) continue;
    for (int mm : {1, 2})
      for (int ks : {8, 4, 2}) {
        out.push_back({moe_gemv_name(gu, nullptr, true, mm, 2, false, ks), gu.fc()});
        out.push_back({moe_gemv_name(dn, nullptr, true, mm, 0, false, ks), dn.fc()});
      }
  }
}

}  // namespace espetero::native
