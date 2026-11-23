// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante kernels (kernels/88_ling.metal) against CPU transcriptions of
// tools/lingsante_ref.py on random inputs. No model; a GPU job.
//   build/ling_kernels_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/model/impl/runtime.h"
#include "kernels_src.h"

using namespace espetero::native;

struct LingRouteParams {
  int E, k, M, ld;
  int ngroup, topkg, has_sg;
  float scale;
};

struct LingMlaParams {
  int rows, H, eps_bits;
  float theta;
  int sel[32];
};

struct LingMlaPagedParams {
  int H, ld, q_off, kva_off, g_off, bt, n_trees, eps_bits;
  float theta;
  int sel[32];
  uint64_t kv_base;
};

struct ConvParamsH {
  int C, ldx, a_off, Hk, Hv;
  float eps;
  uint64_t conv_base, conv_stride;
};
struct LingKdaGateParams {
  int H, ldx, f_off, b_off;
  float lb;
};
struct DeltaSegH {
  int row0, len, in_slot, out_slot, mid_slot, save_t, write_state, pad;
};
struct DeltaParamsH {
  int Hk, Hv, C, tiled;
  uint64_t st_base, st_stride;
};

static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// tools/lingsante_ref.py Ref.route (ties: the lower index)
static void route_cpu(const float* lg, const float* bias, int E, int k, int ng, int tg, float scale, int* ids, float* w) {
  std::vector<float> s(static_cast<size_t>(E)), c(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) s[size_t(e)] = sig(lg[e]), c[size_t(e)] = s[size_t(e)] + bias[e];
  if (ng > 1) {
    const int G = E / ng;
    std::vector<float> gs(static_cast<size_t>(ng));
    for (int g = 0; g < ng; ++g) {
      std::vector<float> v(c.begin() + g * G, c.begin() + (g + 1) * G);
      std::partial_sort(v.begin(), v.begin() + 2, v.end(), std::greater<float>());
      gs[size_t(g)] = v[0] + v[1];
    }
    std::vector<int> ord(static_cast<size_t>(ng));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return gs[size_t(a)] > gs[size_t(b)]; });
    std::vector<char> keep(size_t(ng), 0);
    for (int r = 0; r < tg; ++r) keep[size_t(ord[size_t(r)])] = 1;
    for (int e = 0; e < E; ++e)
      if (!keep[size_t(e / G)]) c[size_t(e)] = -INFINITY;
  }
  std::vector<int> ord(static_cast<size_t>(E));
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return c[size_t(a)] > c[size_t(b)]; });
  float sum = 0;
  for (int r = 0; r < k; ++r) sum += s[size_t(ord[size_t(r)])];
  for (int r = 0; r < k; ++r) ids[r] = ord[size_t(r)], w[r] = s[size_t(ord[size_t(r)])] * scale / (sum + 1e-20f);
}


// tools/lingsante_ref.py Ref.mla_attn (explicit k / v, not absorbed) against the GPU's absorbed path:
// ling_mla_kv + ling_mla_q + ling_mla_attn_ref + ling_mla_v. One sequence of T tokens, H heads.
static int test_mla(Runtime& rt, std::mt19937& rng) {
  std::normal_distribution<float> nd;
  const int T = 21, H = 4, NOPE = 128, ROPE = 64, VD = 128, R = 512;
  const float theta = 6e6f, eps = 1e-6f;
  int sel[32];
  for (int f = 0; f < 32; ++f) sel[f] = f < 24 ? (f % 2 == 0 ? 1 : 2) : 0;
  std::vector<float> q(static_cast<size_t>(T * H * 192)), kva(static_cast<size_t>(T * 576)),
      kvb(static_cast<size_t>(H * 256 * R)), nw(static_cast<size_t>(R)), g(static_cast<size_t>(T * H));
  std::vector<int> pos(static_cast<size_t>(3 * T));
  for (auto& x : q) x = nd(rng);
  for (auto& x : kva) x = nd(rng);
  for (auto& x : kvb) x = 0.05f * nd(rng);
  for (auto& x : nw) x = 1.0f + 0.1f * nd(rng);
  for (auto& x : g) x = nd(rng);
  for (int t = 0; t < T; ++t) pos[size_t(t)] = 3 + t, pos[size_t(T + t)] = 3 + t / 5, pos[size_t(2 * T + t)] = 3 + t % 5;
  auto hr = [](float x) { return float(__fp16(x)); };
  for (auto& x : kvb) x = hr(x);
  for (auto& x : nw) x = hr(x);
  auto rope = [&](float* x, int t) {
    for (int f = 0; f < 32; ++f) {
      const double ang = double(pos[size_t(sel[f] * T + t)]) * std::pow(double(theta), -2.0 * f / 64.0);
      const double c = std::cos(ang), s = std::sin(ang), a = x[2 * f], b = x[2 * f + 1];
      x[2 * f] = float(a * c - b * s), x[2 * f + 1] = float(b * c + a * s);
    }
  };
  std::vector<float> lat(static_cast<size_t>(T * R)), kr(static_cast<size_t>(T * ROPE)), qr(static_cast<size_t>(T * H * ROPE)),
      want(static_cast<size_t>(T * H * VD));
  for (int t = 0; t < T; ++t) {
    double ss = 0;
    for (int i = 0; i < R; ++i) ss += double(kva[size_t(t) * 576 + i]) * kva[size_t(t) * 576 + i];
    const double r = 1.0 / std::sqrt(ss / R + eps);
    for (int i = 0; i < R; ++i) lat[size_t(t) * R + i] = float(kva[size_t(t) * 576 + i] * r * nw[size_t(i)]);
    for (int i = 0; i < ROPE; ++i) kr[size_t(t) * ROPE + i] = kva[size_t(t) * 576 + R + i];
    rope(&kr[size_t(t) * ROPE], t);
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < ROPE; ++i) qr[(size_t(t) * H + h) * ROPE + i] = q[(size_t(t) * H + h) * 192 + NOPE + i];
      rope(&qr[(size_t(t) * H + h) * ROPE], t);
    }
  }
  for (int h = 0; h < H; ++h)
    for (int t = 0; t < T; ++t) {
      std::vector<double> sc(static_cast<size_t>(t + 1));
      double m = -1e300;
      for (int j = 0; j <= t; ++j) {
        double a = 0;
        for (int d = 0; d < NOPE; ++d) {
          double k = 0;
          for (int c = 0; c < R; ++c) k += double(kvb[(size_t(h) * 256 + d) * R + c]) * lat[size_t(j) * R + c];
          a += double(q[(size_t(t) * H + h) * 192 + d]) * k;
        }
        for (int i = 0; i < ROPE; ++i) a += double(qr[(size_t(t) * H + h) * ROPE + i]) * kr[size_t(j) * ROPE + i];
        sc[size_t(j)] = a / std::sqrt(192.0);
        m = std::max(m, sc[size_t(j)]);
      }
      double z = 0;
      for (auto& x : sc) z += (x = std::exp(x - m));
      for (int d = 0; d < VD; ++d) {
        double o = 0;
        for (int j = 0; j <= t; ++j) {
          double v = 0;
          for (int c = 0; c < R; ++c) v += double(kvb[(size_t(h) * 256 + NOPE + d) * R + c]) * lat[size_t(j) * R + c];
          o += sc[size_t(j)] / z * v;
        }
        want[(size_t(t) * H + h) * VD + d] = float(o * sig(g[size_t(t) * H + h]));
      }
    }
  auto up = [&](const void* src, size_t n) { id<MTLBuffer> b = rt.buffer(n); std::memcpy([b contents], src, n); return b; };
  std::vector<__fp16> wk(static_cast<size_t>(H * 128 * R)), wv(static_cast<size_t>(H * 128 * R)), nwh(static_cast<size_t>(R));
  for (int h = 0; h < H; ++h)
    for (int d = 0; d < 128; ++d)
      for (int c = 0; c < R; ++c) {
        wk[(size_t(h) * 128 + d) * R + c] = __fp16(kvb[(size_t(h) * 256 + d) * R + c]);
        wv[(size_t(h) * 128 + d) * R + c] = __fp16(kvb[(size_t(h) * 256 + 128 + d) * R + c]);
      }
  for (int i = 0; i < R; ++i) nwh[size_t(i)] = __fp16(nw[size_t(i)]);
  id<MTLBuffer> Q = up(q.data(), q.size() * 4), KVA = up(kva.data(), kva.size() * 4), G = up(g.data(), g.size() * 4);
  id<MTLBuffer> P = up(pos.data(), pos.size() * 4), WK = up(wk.data(), wk.size() * 2), WV = up(wv.data(), wv.size() * 2);
  id<MTLBuffer> NW = up(nwh.data(), nwh.size() * 2);
  std::vector<int> qpos(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) qpos[size_t(t)] = t;
  id<MTLBuffer> QP = up(qpos.data(), qpos.size() * 4);
  id<MTLBuffer> C = rt.buffer(size_t(T) * 576 * 2), QL = rt.buffer(size_t(T) * H * 576 * 4), OL = rt.buffer(size_t(T) * H * 512 * 4);
  id<MTLBuffer> S = rt.buffer(size_t(T) * H * T * 4), V = rt.buffer(size_t(T) * H * 128 * 4);
  LingMlaParams p{T, H, 0, theta, {}};
  std::memcpy(&p.eps_bits, &eps, 4);
  std::memcpy(p.sel, sel, sizeof sel);
  const int ctx = T;
  id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  auto bufs = [&](std::initializer_list<id<MTLBuffer>> l) { int i = 0; for (id<MTLBuffer> b : l) [e setBuffer:b offset:0 atIndex:i++]; };
  [e setComputePipelineState:rt.kernel("ling_mla_kv")];
  bufs({KVA, NW, P, C});
  [e setBytes:&p length:sizeof p atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(size_t(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e setComputePipelineState:rt.kernel("ling_mla_q")];
  bufs({Q, WK, P, QL});
  [e setBytes:&p length:sizeof p atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(size_t(T), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e setComputePipelineState:rt.kernel("ling_mla_attn_ref")];
  bufs({QL, C, QP, OL});
  [e setBytes:&p length:sizeof p atIndex:4];
  [e setBuffer:S offset:0 atIndex:5];
  [e setBytes:&ctx length:4 atIndex:6];
  [e dispatchThreadgroups:MTLSizeMake(size_t(T), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e setComputePipelineState:rt.kernel("ling_mla_v")];
  bufs({OL, WV, G, V});
  [e setBytes:&p length:sizeof p atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(size_t(T), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const float* got = static_cast<float*>([V contents]);
  double worst = 0, mag = 0;
  for (size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, double(std::fabs(got[i] - want[i]))), mag = std::max(mag, double(std::fabs(want[i])));
  const bool ok = worst / mag < 3e-3;  // the cache holds halves
  std::printf("ling_mla (kv, q, attn_ref, v) T %d H %d: max |err| %.2e of max |out| %.2e%s\n", T, H, worst, mag, ok ? "" : "  FAIL");

  // Paged path: the same sequence served as three trees of one pass over a pool of 4-token blocks
  // (shuffled block ids). Tree 0: 13 cached entries, 8 root rows (positions 13..20). Tree 1: no
  // cache, 21 root rows (0..20). Tree 2: 10 cached, 3 root rows (10..12), then a leaf of 2 rows
  // (13..14) whose ancestors are the root rows (desc {3, 0, 3, 0}).
  const int bt = 4;
  std::vector<int> tpos;  // the sequence position of each pass row
  std::vector<int> dsc;   // desc int4 per row
  struct Tr { int base, P, table, M; };
  std::vector<Tr> trees;
  std::vector<int> table;
  std::vector<int> free_blocks(32);
  std::iota(free_blocks.begin(), free_blocks.end(), 0);
  std::shuffle(free_blocks.begin(), free_blocks.end(), rng);
  int nb_used = 0;
  auto add_tree = [&](int P, const std::vector<std::pair<int, int>>& rows /* (position, kind 0 root / 1 leaf) */, int leaf_start, int roots) {
    Tr t{int(tpos.size()), P, int(table.size()), int(rows.size())};
    for (int b = 0; b < (P + bt - 1) / bt; ++b) table.push_back(free_blocks[size_t(nb_used++)]);
    for (size_t i = 0; i < rows.size(); ++i) {
      tpos.push_back(rows[i].first);
      if (rows[i].second == 0) dsc.insert(dsc.end(), {0, 0, 0, 0});
      else dsc.insert(dsc.end(), {leaf_start, 0, roots, 0});
    }
    trees.push_back(t);
  };
  {
    std::vector<std::pair<int, int>> r0, r1, r2;
    for (int t = 13; t < 21; ++t) r0.push_back({t, 0});
    for (int t = 0; t < 21; ++t) r1.push_back({t, 0});
    for (int t = 10; t < 13; ++t) r2.push_back({t, 0});
    for (int t = 13; t < 15; ++t) r2.push_back({t, 1});
    add_tree(13, r0, 0, 0);
    add_tree(0, r1, 0, 0);
    add_tree(10, r2, 3, 3);
  }
  const int MR = int(tpos.size());
  // every token's entry from ling_mla_kv_p (X = kv_a rows, int4 positions)
  std::vector<int> pos4(static_cast<size_t>(4 * T));
  for (int t = 0; t < T; ++t) pos4[size_t(4 * t)] = pos[size_t(t)], pos4[size_t(4 * t + 1)] = pos[size_t(T + t)], pos4[size_t(4 * t + 2)] = pos[size_t(2 * T + t)];
  LingMlaPagedParams pp{H, 576, 0, 0, 0, bt, int(trees.size()), 0, theta, {}, 0};
  std::memcpy(&pp.eps_bits, &eps, 4);
  std::memcpy(pp.sel, sel, sizeof sel);
  id<MTLBuffer> P4 = up(pos4.data(), pos4.size() * 4), KA = rt.buffer(size_t(T) * 288 * 2), VA = rt.buffer(size_t(T) * 288 * 2);
  {
    id<MTLCommandBuffer> c1 = [rt.queue commandBuffer];
    id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
    [e1 setComputePipelineState:rt.kernel("ling_mla_kv_p")];
    id<MTLBuffer> NWF = up(nw.data(), nw.size() * 4);
    [e1 setBuffer:KVA offset:0 atIndex:0]; [e1 setBuffer:NWF offset:0 atIndex:1]; [e1 setBuffer:P4 offset:0 atIndex:2];
    [e1 setBuffer:KA offset:0 atIndex:3]; [e1 setBuffer:VA offset:0 atIndex:4];
    [e1 setBytes:&pp length:sizeof pp atIndex:5];
    [e1 dispatchThreadgroups:MTLSizeMake(size_t(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
  }
  // the kv entries against the contiguous kernel's (same math, two rows of 288)
  {
    const __fp16* c = static_cast<const __fp16*>([C contents]);
    const __fp16* ka = static_cast<const __fp16*>([KA contents]);
    const __fp16* va = static_cast<const __fp16*>([VA contents]);
    int bad = 0;
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < 576; ++i) {
        const float a = float(c[size_t(t) * 576 + i]), b = float(i < 288 ? ka[size_t(t) * 288 + i] : va[size_t(t) * 288 + i - 288]);
        if (std::fabs(a - b) > 1e-3f * std::max(1.0f, std::fabs(a))) ++bad;
      }
    if (bad) std::printf("ling_mla_kv_p: %d entries differ from ling_mla_kv  FAIL\n", bad);
    if (bad) return 1;
  }
  // the pool: cached entries of each tree placed through its table
  id<MTLBuffer> POOL = rt.buffer(size_t(32) * 2 * bt * 288 * 2);
  std::memset([POOL contents], 0, [POOL length]);
  {
    __fp16* pool = static_cast<__fp16*>([POOL contents]);
    const __fp16* ka = static_cast<const __fp16*>([KA contents]);
    const __fp16* va = static_cast<const __fp16*>([VA contents]);
    for (const Tr& t : trees)
      for (int j = 0; j < t.P; ++j) {
        const size_t b = size_t(table[size_t(t.table + j / bt)]), blk = size_t(bt) * 288;
        std::memcpy(pool + (b * 2) * blk + size_t(j % bt) * 288, ka + size_t(j) * 288, 288 * 2);
        std::memcpy(pool + (b * 2 + 1) * blk + size_t(j % bt) * 288, va + size_t(j) * 288, 288 * 2);
      }
  }
  // batch rows: q, positions, gates and their own entries (Kb / Vb)
  std::vector<float> xq(static_cast<size_t>(MR) * H * 192), xg(static_cast<size_t>(MR) * H);
  std::vector<int> bpos(static_cast<size_t>(4 * MR));
  id<MTLBuffer> KB = rt.buffer(size_t(MR) * 288 * 2), VB = rt.buffer(size_t(MR) * 288 * 2);
  for (int r = 0; r < MR; ++r) {
    const int t = tpos[size_t(r)];
    std::memcpy(&xq[size_t(r) * H * 192], &q[size_t(t) * H * 192], size_t(H) * 192 * 4);
    std::memcpy(&xg[size_t(r) * H], &g[size_t(t) * H], size_t(H) * 4);
    for (int d = 0; d < 4; ++d) bpos[size_t(4 * r + d)] = pos4[size_t(4 * t + d)];
    std::memcpy(static_cast<__fp16*>([KB contents]) + size_t(r) * 288, static_cast<const __fp16*>([KA contents]) + size_t(t) * 288, 288 * 2);
    std::memcpy(static_cast<__fp16*>([VB contents]) + size_t(r) * 288, static_cast<const __fp16*>([VA contents]) + size_t(t) * 288, 288 * 2);
  }
  std::vector<int> tr4;
  for (const Tr& t : trees) tr4.insert(tr4.end(), {t.base, t.P, t.table, t.M});
  id<MTLBuffer> XQ = up(xq.data(), xq.size() * 4), XG = up(xg.data(), xg.size() * 4), BP = up(bpos.data(), bpos.size() * 4);
  id<MTLBuffer> TB = up(table.data(), std::max<size_t>(4, table.size() * 4)), DS = up(dsc.data(), dsc.size() * 4);
  id<MTLBuffer> TRS = up(tr4.data(), tr4.size() * 4);
  id<MTLBuffer> QL2 = rt.buffer(size_t(MR) * H * 576 * 4), OL2 = rt.buffer(size_t(MR) * H * 512 * 4), Y = rt.buffer(size_t(MR) * H * 128 * 2);
  LingMlaPagedParams pq = pp, pv = pp;
  pq.ld = H * 192;
  pv.ld = H;
  {
    id<MTLCommandBuffer> c2 = [rt.queue commandBuffer];
    id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
    [e2 setComputePipelineState:rt.kernel("ling_mla_q_p")];
    [e2 setBuffer:XQ offset:0 atIndex:0]; [e2 setBuffer:WK offset:0 atIndex:1]; [e2 setBuffer:BP offset:0 atIndex:2];
    [e2 setBuffer:QL2 offset:0 atIndex:3]; [e2 setBytes:&pq length:sizeof pq atIndex:4];
    [e2 dispatchThreadgroups:MTLSizeMake(size_t(MR), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e2 setComputePipelineState:rt.kernel("ling_mla_attn_p")];
    id<MTLBuffer> ab[] = {QL2, KB, VB, POOL, TB, DS, TRS, OL2};
    for (int i = 0; i < 8; ++i) [e2 setBuffer:ab[i] offset:0 atIndex:NSUInteger(i)];
    [e2 setBytes:&pp length:sizeof pp atIndex:8];
    [e2 dispatchThreadgroups:MTLSizeMake(size_t(MR), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e2 setComputePipelineState:rt.kernel("ling_mla_v_p")];
    [e2 setBuffer:OL2 offset:0 atIndex:0]; [e2 setBuffer:WV offset:0 atIndex:1]; [e2 setBuffer:XG offset:0 atIndex:2];
    [e2 setBuffer:Y offset:0 atIndex:3]; [e2 setBytes:&pv length:sizeof pv atIndex:4];
    [e2 dispatchThreadgroups:MTLSizeMake(size_t(MR), size_t(H), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
  }
  const __fp16* yg = static_cast<const __fp16*>([Y contents]);
  double w2 = 0;
  for (int r = 0; r < MR; ++r)
    for (int i = 0; i < H * 128; ++i)
      w2 = std::max(w2, double(std::fabs(float(yg[size_t(r) * H * 128 + i]) - want[size_t(tpos[size_t(r)]) * H * VD + i])));
  const bool ok2 = w2 / mag < 3e-3;
  std::printf("ling_mla paged (kv_p, q_p, attn_p, v_p) %d rows in 3 trees, bt %d: max |err| %.2e of max |out| %.2e%s\n", MR, bt, w2,
              mag, ok2 ? "" : "  FAIL");
  return ok && ok2 ? 0 : 1;
}

// KDA: conv_prep (forest) + ling_kda_gate + ling_kda_tr over two segments (the second continues from the first's
// saved state) against the CPU recurrence of tools/lingsante_ref.py Ref.kda (from the projections on).
static int test_kda(Runtime& rt, std::mt19937& rng) {
  std::normal_distribution<float> nd;
  const int T = 16, H = 4, Dk = 128, C = 3 * H * Dk, Vd = H * Dk, ldx = C + 2 * Vd + H, T1 = 10;
  const float lb = -5.0f;
  std::vector<float> X(static_cast<size_t>(T * ldx)), Wc(static_cast<size_t>(C * 4)), Alog(static_cast<size_t>(H)),
      dt(static_cast<size_t>(Vd));
  for (auto& x : X) x = nd(rng);
  for (auto& x : Wc) x = 0.5f * nd(rng);
  for (auto& x : Alog) x = 0.5f * nd(rng);
  for (auto& x : dt) x = 0.5f * nd(rng);
  // CPU: conv + silu, l2 norms, gates, recurrence
  std::vector<double> q(static_cast<size_t>(T * Vd)), k(static_cast<size_t>(T * Vd)), v(static_cast<size_t>(T * Vd));
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < C; ++c) {
      double a = 0;
      for (int j = 0; j < 4; ++j) {
        const int tt = t - 3 + j;
        if (tt >= 0) a += double(Wc[size_t(c) * 4 + j]) * X[size_t(tt) * ldx + c];
      }
      a = a / (1 + std::exp(-a));
      (c < Vd ? q : c < 2 * Vd ? k : v)[size_t(t) * Vd + (c % Vd)] = a;
    }
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < H; ++h)
      for (auto* z : {&q, &k}) {
        double ss = 0;
        for (int d = 0; d < Dk; ++d) ss += (*z)[size_t(t) * Vd + h * Dk + d] * (*z)[size_t(t) * Vd + h * Dk + d];
        const double f = 1.0 / std::sqrt(ss + 1e-6) * (z == &q ? 1.0 / std::sqrt(double(Dk)) : 1.0);
        for (int d = 0; d < Dk; ++d) (*z)[size_t(t) * Vd + h * Dk + d] *= f;
      }
  std::vector<double> S(static_cast<size_t>(H * Dk * Dk), 0.0), want(static_cast<size_t>(T * Vd));
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < H; ++h) {
      const double beta = sig(X[size_t(t) * ldx + C + 2 * Vd + h]);
      double* Sh = &S[size_t(h) * Dk * Dk];  // [k][v]
      for (int a = 0; a < Dk; ++a) {
        const double g = lb * sig(float(std::exp(double(Alog[size_t(h)])) * (X[size_t(t) * ldx + C + h * Dk + a] + dt[size_t(h * Dk + a)])));
        for (int b = 0; b < Dk; ++b) Sh[a * Dk + b] *= std::exp(g);
      }
      for (int b = 0; b < Dk; ++b) {
        double kv = 0;
        for (int a = 0; a < Dk; ++a) kv += Sh[a * Dk + b] * k[size_t(t) * Vd + h * Dk + a];
        const double dl = (v[size_t(t) * Vd + h * Dk + b] - kv) * beta;
        for (int a = 0; a < Dk; ++a) Sh[a * Dk + b] += k[size_t(t) * Vd + h * Dk + a] * dl;
      }
      for (int b = 0; b < Dk; ++b) {
        double o = 0;
        for (int a = 0; a < Dk; ++a) o += Sh[a * Dk + b] * q[size_t(t) * Vd + h * Dk + a];
        want[size_t(t) * Vd + h * Dk + b] = o;
      }
    }
  // GPU
  auto up = [&](const void* src, size_t n) { id<MTLBuffer> b = rt.buffer(n); std::memcpy([b contents], src, n); return b; };
  std::vector<int> src(static_cast<size_t>(T * 3)), rs(static_cast<size_t>(T), 0);
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < 3; ++j) src[size_t(t) * 3 + j] = t - 1 - j >= 0 ? t - 1 - j : -1 - j;
  const size_t st_stride = size_t(H) * Dk * Dk, conv_stride = size_t(3) * C;
  id<MTLBuffer> Xb = up(X.data(), X.size() * 4), Wb = up(Wc.data(), Wc.size() * 4), Ab = up(Alog.data(), Alog.size() * 4);
  id<MTLBuffer> Db = up(dt.data(), dt.size() * 4), SRC = up(src.data(), src.size() * 4), RS = up(rs.data(), rs.size() * 4);
  id<MTLBuffer> CP = rt.buffer(conv_stride * 4 * 2), POOL = rt.buffer(st_stride * 4 * 3);
  std::memset([CP contents], 0, conv_stride * 4 * 2);
  std::memset([POOL contents], 0, st_stride * 4 * 3);
  id<MTLBuffer> Qo = rt.buffer(size_t(T) * C * 2), GB = rt.buffer(size_t(T) * 2 * H * 4), GK = rt.buffer(size_t(T) * Vd * 4);
  id<MTLBuffer> BE = rt.buffer(size_t(T) * H * 4), Y = rt.buffer(size_t(T) * Vd * 4);
  const DeltaSegH sg1[1] = {{0, T1, 0, 1, 0, -1, 1, 0}}, sg2[1] = {{T1, T - T1, 1, 2, 0, -1, 1, 0}};
  id<MTLBuffer> S1 = up(sg1, sizeof sg1), S2 = up(sg2, sizeof sg2);
  const ConvParamsH cp{C, ldx, C + 2 * Vd, H, H, 1e-6f / 128.0f, 0, conv_stride};
  const LingKdaGateParams gp{H, ldx, C, C + 2 * Vd, lb};
  const DeltaParamsH dp{H, H, C, 0, 0, st_stride};
  id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:rt.kernel("conv_prep")];
  [e setBuffer:Xb offset:0 atIndex:0];
  [e setBuffer:CP offset:0 atIndex:1];
  [e setBuffer:SRC offset:0 atIndex:2];
  [e setBuffer:Wb offset:0 atIndex:3];
  [e setBuffer:Qo offset:0 atIndex:4];
  [e setBuffer:GB offset:0 atIndex:5];
  [e setBuffer:Ab offset:0 atIndex:6];
  [e setBuffer:Db offset:0 atIndex:7];
  [e setBytes:&cp length:sizeof cp atIndex:8];
  [e setBuffer:RS offset:0 atIndex:9];
  [e dispatchThreadgroups:MTLSizeMake(size_t((3 * H + 3) / 4), size_t(T), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e setComputePipelineState:rt.kernel("ling_kda_gate")];
  [e setBuffer:Xb offset:0 atIndex:0];
  [e setBuffer:Ab offset:0 atIndex:1];
  [e setBuffer:Db offset:0 atIndex:2];
  [e setBuffer:GK offset:0 atIndex:3];
  [e setBuffer:BE offset:0 atIndex:4];
  [e setBytes:&gp length:sizeof gp atIndex:5];
  [e dispatchThreads:MTLSizeMake(size_t(Vd + H), size_t(T), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  for (id<MTLBuffer> SG : {S1, S2}) {
    [e setComputePipelineState:rt.kernel("ling_kda_tr8")];
    [e setBuffer:Qo offset:0 atIndex:0];
    [e setBuffer:GK offset:0 atIndex:1];
    [e setBuffer:POOL offset:0 atIndex:2];
    [e setBuffer:BE offset:0 atIndex:3];
    [e setBuffer:Y offset:0 atIndex:4];
    [e setBuffer:SG offset:0 atIndex:5];
    [e setBytes:&dp length:sizeof dp atIndex:6];
    [e dispatchThreads:MTLSizeMake(32, size_t(Dk / 8), size_t(H)) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const float* got = static_cast<float*>([Y contents]);
  double worst = 0, mag = 0;
  for (size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, std::fabs(double(got[i]) - want[i])), mag = std::max(mag, std::fabs(want[i]));
  const bool ok = worst / mag < 5e-3;  // q / k / v pass through halves
  std::printf("ling_kda (conv_prep, gate, tr8 x 2 segments) T %d H %d: max |err| %.2e of max |out| %.2e%s\n", T, H, worst, mag,
              ok ? "" : "  FAIL");
  return ok ? 0 : 1;
}

int main() {
  Runtime rt;
  rt.init(std::string(espetero_kernels_metal, espetero_kernels_metal_len));
  std::mt19937 rng(11);
  std::normal_distribution<float> nd;
  int failures = 0;
  struct Case { int E, k, ng, tg, M; };
  for (const Case cs : {Case{512, 8, 8, 4, 37}, Case{512, 8, 1, 1, 5}, Case{256, 6, 4, 2, 9}, Case{64, 4, 8, 3, 3}}) {
    const int ld = cs.E + 3;
    id<MTLBuffer> L = rt.buffer(size_t(cs.M) * ld * 4), B = rt.buffer(size_t(cs.E) * 4);
    id<MTLBuffer> I = rt.buffer(size_t(cs.M) * cs.k * 4), W = rt.buffer(size_t(cs.M) * cs.k * 4), S = rt.buffer(size_t(cs.M) * 4);
    float* lg = static_cast<float*>([L contents]);
    float* bias = static_cast<float*>([B contents]);
    for (int i = 0; i < cs.M * ld; ++i) lg[i] = 2.0f * nd(rng);
    for (int e = 0; e < cs.E; ++e) bias[e] = 0.1f * nd(rng);
    const LingRouteParams p{cs.E, cs.k, cs.M, ld, cs.ng, cs.tg, 1, 2.5f};
    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:rt.kernel("ling_route")];
    [e setBuffer:L offset:0 atIndex:0];
    [e setBuffer:B offset:0 atIndex:1];
    [e setBuffer:I offset:0 atIndex:2];
    [e setBuffer:W offset:0 atIndex:3];
    [e setBytes:&p length:sizeof p atIndex:4];
    [e setBuffer:S offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(size_t(cs.M), 1, 1) threadsPerThreadgroup:MTLSizeMake(size_t((cs.E + 31) / 32 * 32), 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    int bad = 0;
    double worst = 0;
    for (int m = 0; m < cs.M; ++m) {
      std::vector<int> ri(static_cast<size_t>(cs.k));
      std::vector<float> rw(static_cast<size_t>(cs.k));
      route_cpu(lg + size_t(m) * ld, bias, cs.E, cs.k, cs.ng, cs.tg, 2.5f, ri.data(), rw.data());
      const int* gi = static_cast<int*>([I contents]) + size_t(m) * cs.k;
      const float* gw = static_cast<float*>([W contents]) + size_t(m) * cs.k;
      for (int r = 0; r < cs.k; ++r) {
        if (gi[r] != ri[size_t(r)]) ++bad;
        worst = std::max(worst, double(std::fabs(gw[r] - rw[size_t(r)])));
      }
      if (static_cast<float*>([S contents])[m] < 1e20f) ++bad;
    }
    const bool ok = !bad && worst < 1e-5;
    std::printf("ling_route E %d k %d groups %d keep %d rows %d: %d id mismatches, max |dw| %.2e%s\n", cs.E, cs.k, cs.ng, cs.tg,
                cs.M, bad, worst, ok ? "" : "  FAIL");
    failures += !ok;
  }
  failures += test_mla(rt, rng);
  failures += test_kda(rt, rng);
  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
