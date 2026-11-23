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
  return ok ? 0 : 1;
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
