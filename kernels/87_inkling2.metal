// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// ---------------------------------------------------------------------------
// Inkling 2 (inkling2_loop: TML-d24-varloop-research, Inkling 2 Mini) kernels,
// docs/inkling2.md. Activations are fp32; weights stay in the checkpoint's
// formats: bf16 (attention, routers, controllers), NVFP4 experts (two e2m1
// codes per byte, low nibble first, one e4m3 scale per 16 inputs, the
// per-expert factor amax / outer_scale_denominator applied to the output) and
// MXFP8 experts (e4m3 codes, one e8m0 scale per 32 inputs).

// ---------------------------------------------------------------------------
// Expert GEMVs over up to 8 activation rows (the layout and indexing of
// ds4_gemv: Y[yrow[m]][n] (=|+=) ysc[m] * sum_k W[n][k] X[xrow[m]][k]).
// FMT 0: NVFP4 rows of K/2 bytes, scales [N][K/16] e4m3; 1: MXFP8 rows of K
// bytes, scales [N][K/32] e8m0. Grid (ceil(N / nrow_tg), ceil(M / 8)), 256 threads.
template <int FMT>
static inline void ink_gemv_impl(device const uchar* W, device const uchar* S, device const float* X, device float* Y,
                                 constant Ds4GemvP& p, device const int* xrow, device const int* yrow,
                                 device const float* ysc, uint2 tg, uint sg, uint lane) {
  constexpr int E = FMT == 0 ? 32 : 16;  // elements per 16-byte chunk
  const int m0 = int(tg.y) * kDs4GemvM;
  const int mr = min(kDs4GemvM, p.M - m0);
  if (mr <= 0) return;
  device const float* xr[kDs4GemvM];
  for (int m = 0; m < kDs4GemvM; ++m) {
    const int mm = min(m, mr - 1);
    const int xi = p.idx ? xrow[m0 + mm] : m0 + mm;
    xr[m] = X + ulong(xi) * ulong(p.xs);
  }
  const int chunks = p.K / E;
  const ulong row_bytes = FMT == 0 ? ulong(p.K / 2) : ulong(p.K);
  const ulong srow = FMT == 0 ? ulong(p.K / 16) : ulong(p.K / 32);
  const int n_end = min(p.N, int(tg.x + 1) * p.nrow_tg);
  for (int n = int(tg.x) * p.nrow_tg + int(sg); n < n_end; n += 8) {
    device const uint4* wr = (device const uint4*)(W + ulong(n) * row_bytes);
    device const uchar* sr = S + ulong(n) * srow;
    float acc[kDs4GemvM];
    for (int m = 0; m < kDs4GemvM; ++m) acc[m] = 0.0f;
    for (int c = int(lane); c < chunks; c += 32) {
      const uint4 w = wr[c];
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      float wv[E];
      if (FMT == 0) {
        // two scale blocks of 16 per chunk: e4m3 * 2^-8 (half) times e2m1 * 2^-14 (half)
        const half2 sc2 = ds4_e4m3x2(uint(sr[2 * c]) | (uint(sr[2 * c + 1]) << 8));
        const float s0 = float(sc2.x) * (256.0f * 16384.0f), s1 = float(sc2.y) * (256.0f * 16384.0f);
        for (int j = 0; j < 4; ++j)
          for (int q = 0; q < 4; ++q) {
            const half2 a = ds4_e2m1x2(ws[j] >> (8 * q));
            const float s = j < 2 ? s0 : s1;
            wv[8 * j + 2 * q] = float(a.x) * s;
            wv[8 * j + 2 * q + 1] = float(a.y) * s;
          }
      } else {
        const float s = ds4_e8m0(sr[c / 2]) * 256.0f;
        for (int j = 0; j < 4; ++j) {
          const half2 a = ds4_e4m3x2(ws[j]), b = ds4_e4m3x2(ws[j] >> 16);
          wv[4 * j + 0] = float(a.x) * s;
          wv[4 * j + 1] = float(a.y) * s;
          wv[4 * j + 2] = float(b.x) * s;
          wv[4 * j + 3] = float(b.y) * s;
        }
      }
      const int k0 = c * E;
      for (int m = 0; m < kDs4GemvM; ++m) {
        if (m >= mr) break;
        device const float4* xv = (device const float4*)(xr[m] + k0);
        float s = 0.0f;
        for (int j = 0; j < E / 4; ++j) {
          const float4 x4 = xv[j];
          s += wv[4 * j] * x4.x + wv[4 * j + 1] * x4.y + wv[4 * j + 2] * x4.z + wv[4 * j + 3] * x4.w;
        }
        acc[m] += s;
      }
    }
    for (int m = 0; m < kDs4GemvM; ++m) {
      if (m >= mr) break;
      const float s = simd_sum(acc[m]);
      if (lane == 0) {
        const int yi = p.idx ? yrow[m0 + m] : m0 + m;
        const float v = p.idx ? s * ysc[m0 + m] : s;
        device float* y = Y + ulong(yi) * ulong(p.ys) + ulong(n);
        *y = p.accum ? *y + v : v;
      }
    }
  }
}

#define INK_GEMV(NAME, FMT)                                                                                       \
  kernel void NAME(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],                      \
                   device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],                           \
                   constant Ds4GemvP& p [[buffer(4)]], device const int* xrow [[buffer(5)]],                     \
                   device const int* yrow [[buffer(6)]], device const float* ysc [[buffer(7)]],                  \
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],        \
                   uint lane [[thread_index_in_simdgroup]]) {                                                    \
    ink_gemv_impl<FMT>(W, S, X, Y, p, xrow, yrow, ysc, tg, sg, lane);                                            \
  }
INK_GEMV(ink_gemv_nvfp4, 0)
INK_GEMV(ink_gemv_mxfp8, 1)

// ---------------------------------------------------------------------------
// RMS norm of rows of n: Y[r] = X[r] * rsqrt(mean(X[r]^2) + eps) (* w when has_w).
// One threadgroup of 256 per row; X and Y may alias.
struct InkNormP {
  int n, xs, ys, has_w;
  float eps;
};
kernel void ink_norm(device const float* X [[buffer(0)]], device const float* w [[buffer(1)]], device float* Y [[buffer(2)]],
                     constant InkNormP& p [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  device const float* x = X + ulong(r) * ulong(p.xs);
  device float* y = Y + ulong(r) * ulong(p.ys);
  float s = 0.0f;
  for (int i = int(t); i < p.n; i += 256) s += x[i] * x[i];
  threadgroup float part[8];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += part[i];
  const float inv = rsqrt(tot / float(p.n) + p.eps);
  for (int i = int(t); i < p.n; i += 256) y[i] = p.has_w ? x[i] * inv * w[i] : x[i] * inv;
}

// Head vectors of n (<= 128) at X[r * xs + h * n]: optional per-(head, i) scale, then the L2 clip
// x *= min(1, thr / (|x| + 1e-6)), then optional log scaling by 1 + alpha log(max((pos + 1) / floor, 1)).
// One simdgroup per (row, head): grid (heads, rows), 32 threads.
struct InkClipP {
  int n, heads, xs, has_scale, logscale;
  float thr, alpha, nfloor;
};
kernel void ink_clip(device float* X [[buffer(0)]], device const float* scale [[buffer(1)]], device const int* pos [[buffer(2)]],
                     constant InkClipP& p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(g.x), r = int(g.y);
  device float* x = X + ulong(r) * ulong(p.xs) + ulong(h * p.n);
  float v[4];
  float ss = 0.0f;
  for (int j = 0; j < 4; ++j) {
    const int i = int(lane) + 32 * j;
    v[j] = 0.0f;
    if (i < p.n) {
      v[j] = x[i];
      if (p.has_scale) v[j] *= scale[h * p.n + i];
      ss += v[j] * v[j];
    }
  }
  ss = simd_sum(ss);
  float f = min(1.0f, p.thr / (sqrt(ss) + 1e-6f));
  if (p.logscale) f *= 1.0f + p.alpha * log(max(float(pos[r] + 1) / p.nfloor, 1.0f));
  for (int j = 0; j < 4; ++j) {
    const int i = int(lane) + 32 * j;
    if (i < p.n) x[i] = v[j] * f;
  }
}

// Short causal convolution over T rows of C channels, the state holding the 3 inputs before row 0 (oldest first).
// static (dyn 0): y = (sum_k w[c][k] x(t - 3 + k) + x(t)) / sqrt(5), w [C][4] (nn.Conv1d taps);
// dynamic (dyn 1): taps sw[lag][c] + D[t][(c / hd) * 4 + lag] on x(t - lag), y = (sum + x(t)) / 3.
// Grid (C, T).
struct InkConvP {
  int C, T, xs, ys, dyn, hd, ds;
};
kernel void ink_sconv(device const float* X [[buffer(0)]], device const float* st [[buffer(1)]], device const float* w [[buffer(2)]],
                      device const float* D [[buffer(3)]], device float* Y [[buffer(4)]], constant InkConvP& p [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
  const int c = int(g.x), t = int(g.y);
  if (c >= p.C || t >= p.T) return;
  float xin[4];  // x(t - 3) .. x(t)
  for (int k = 0; k < 4; ++k) {
    const int s = t - 3 + k;
    xin[k] = s >= 0 ? X[ulong(s) * ulong(p.xs) + ulong(c)] : st[ulong(3 + s) * ulong(p.C) + ulong(c)];
  }
  float acc = 0.0f;
  if (!p.dyn) {
    for (int k = 0; k < 4; ++k) acc += w[c * 4 + k] * xin[k];
    Y[ulong(t) * ulong(p.ys) + ulong(c)] = (acc + xin[3]) * rsqrt(5.0f);
  } else {
    device const float* d = D + ulong(t) * ulong(p.ds) + ulong((c / p.hd) * 4);
    for (int lag = 0; lag < 4; ++lag) acc += (w[lag * p.C + c] + d[lag]) * xin[3 - lag];
    Y[ulong(t) * ulong(p.ys) + ulong(c)] = (acc + xin[3]) / 3.0f;
  }
}
// The state after the T rows: the last 3 inputs of (state ++ X). Grid (C).
kernel void ink_sconv_state(device const float* X [[buffer(0)]], device float* st [[buffer(1)]], constant InkConvP& p [[buffer(2)]],
                            uint c [[thread_position_in_grid]]) {
  if (int(c) >= p.C) return;
  for (int i = 0; i < 3; ++i) {
    const int t = p.T - 3 + i;
    st[ulong(i) * ulong(p.C) + c] = t >= 0 ? X[ulong(t) * ulong(p.xs) + c] : st[ulong(i + p.T) * ulong(p.C) + c];
  }
}

// Rows of C floats into a KV cache: dst[(p0 + r) % cap] = src[r] (cap large: no wrap). Grid (C, T).
kernel void ink_kv_store(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int4& p [[buffer(2)]],  // (C, ss, p0, cap)
                         uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= p.x) return;
  const int slot = (p.z + int(g.y)) % p.w;
  dst[ulong(slot) * ulong(p.x) + g.x] = src[ulong(g.y) * ulong(p.y) + g.x];
}

// Attention of row r (position p0 + r) and head h over the cached keys j in [lo, i] (lo = i - window + 1 when
// windowed): logit = q . k_j * scale + bias(i - j), bias(d) = sum_r rs[r] proj[r][d] for d < extent (else 0), one
// sink logit with a zero value. K / V caches [cap][kvh][128] (slot j % cap), Q [T][qs] head h at h * 128,
// RS [T][rss] head h at h * 16, sinks [T][ss], O [T][os]. One simdgroup per (head, row).
struct InkAttnP {
  int T, p0, H, KVH, cap, window, extent, qs, rss, sks, os;
  float scale;
};
kernel void ink_attn(device const float* Q [[buffer(0)]], device const float* Kc [[buffer(1)]], device const float* Vc [[buffer(2)]],
                     device const float* RS [[buffer(3)]], device const float* proj [[buffer(4)]], device const float* SK [[buffer(5)]],
                     device float* O [[buffer(6)]], constant InkAttnP& p [[buffer(7)]], uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(g.x), r = int(g.y);
  const int i = p.p0 + r;
  const int kvh = h / (p.H / p.KVH);
  threadgroup float q[128];
  threadgroup float rs[16];
  for (int j = 0; j < 4; ++j) q[lane + 32 * j] = Q[ulong(r) * ulong(p.qs) + ulong(h * 128) + lane + 32 * j];
  if (lane < 16) rs[lane] = RS[ulong(r) * ulong(p.rss) + ulong(h * 16) + lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lo = p.window > 0 ? max(0, i - p.window + 1) : 0;
  float m = -INFINITY, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int base = lo; base <= i; base += 32) {
    const int j = base + int(lane);
    float sc = -INFINITY;
    if (j <= i) {
      device const float4* k = (device const float4*)(Kc + (ulong(j % p.cap) * ulong(p.KVH) + ulong(kvh)) * 128);
      float s = 0.0f;
      for (int d = 0; d < 32; ++d) {
        const float4 kv = k[d];
        s += q[4 * d] * kv.x + q[4 * d + 1] * kv.y + q[4 * d + 2] * kv.z + q[4 * d + 3] * kv.w;
      }
      s *= p.scale;
      const int dist = i - j;
      if (dist < p.extent) {
        float b = 0.0f;
        for (int t = 0; t < 16; ++t) b += rs[t] * proj[t * p.extent + dist];
        s += b;
      }
      sc = s;
    }
    const float mc = simd_max(sc);
    const float mn = max(m, mc);
    const float corr = exp(m - mn);  // m = -inf on the first chunk: corr 0
    const float pj = j <= i ? exp(sc - mn) : 0.0f;
    l = l * corr + simd_sum(pj);
    for (int d = 0; d < 4; ++d) acc[d] *= corr;
    const int nk = min(32, i - base + 1);
    for (int t = 0; t < nk; ++t) {
      const float pt = simd_shuffle(pj, ushort(t));
      device const float* v = Vc + (ulong((base + t) % p.cap) * ulong(p.KVH) + ulong(kvh)) * 128;
      for (int d = 0; d < 4; ++d) acc[d] += pt * v[lane + 32 * d];
    }
    m = mn;
  }
  const float s = SK[ulong(r) * ulong(p.sks) + ulong(h)];
  const float mn = max(m, s);
  const float c = exp(m - mn);
  l = l * c + exp(s - mn);
  for (int d = 0; d < 4; ++d) O[ulong(r) * ulong(p.os) + ulong(h * 128) + lane + 32 * d] = acc[d] * c / l;
}

// Attention residual over block states (Inkling2LoopBlockAttentionResidual / MessageAttentionResidual): the ns
// states of row r (slots idx[0..ns) of ST, each [T][D]) and the partial state P[r], each RMS-normed without a
// gamma; for each of the nq queries Qv[q] (D floats), softmax(q . s_i / sqrt(D)) over the states and the
// weighted sum of the normed states into O + q * ostr + r * D. One threadgroup of 256 per row.
struct InkResP {
  int D, T, ns, nq, ostr;
  float eps;
  int idx[6];
};
kernel void ink_blockres(device const float* ST [[buffer(0)]], device const float* P [[buffer(1)]], device const float* Qv [[buffer(2)]],
                         device float* O [[buffer(3)]], constant InkResP& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const int n = p.ns + 1;
  device const float* s[7];
  for (int i = 0; i < p.ns; ++i) s[i] = ST + (ulong(p.idx[i]) * ulong(p.T) + ulong(r)) * ulong(p.D);
  s[p.ns] = P + ulong(r) * ulong(p.D);
  threadgroup float part[8][7 + 4 * 7];
  float inv[7];
  // sums of squares
  for (int i = 0; i < n; ++i) {
    float a = 0.0f;
    for (int d = int(t); d < p.D; d += 256) a += s[i][d] * s[i][d];
    a = simd_sum(a);
    if (lane == 0) part[sg][i] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < n; ++i) {
    float a = 0.0f;
    for (int k = 0; k < 8; ++k) a += part[k][i];
    inv[i] = rsqrt(a / float(p.D) + p.eps);
  }
  // dots with the queries (raw states; the norm folds in after the reduction)
  for (int q = 0; q < p.nq; ++q)
    for (int i = 0; i < n; ++i) {
      float a = 0.0f;
      for (int d = int(t); d < p.D; d += 256) a += Qv[q * p.D + d] * s[i][d];
      a = simd_sum(a);
      if (lane == 0) part[sg][7 + q * 7 + i] = a;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sc = rsqrt(float(p.D));
  for (int q = 0; q < p.nq; ++q) {
    float lg[7], mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
      float a = 0.0f;
      for (int k = 0; k < 8; ++k) a += part[k][7 + q * 7 + i];
      lg[i] = a * inv[i] * sc;
      mx = max(mx, lg[i]);
    }
    float tot = 0.0f;
    for (int i = 0; i < n; ++i) lg[i] = exp(lg[i] - mx), tot += lg[i];
    for (int i = 0; i < n; ++i) lg[i] = lg[i] / tot * inv[i];
    device float* o = O + ulong(q) * ulong(p.ostr) + ulong(r) * ulong(p.D);
    for (int d = int(t); d < p.D; d += 256) {
      float a = 0.0f;
      for (int i = 0; i < n; ++i) a += lg[i] * s[i][d];
      o[d] = a;
    }
  }
}

// Loop message gate (Inkling2LoopMessageGate) after its projections: Y = (1 - tanh(F)) * Hs + tanh(G) * M. Grid (D, T).
kernel void ink_msg_mix(device const float* Hs [[buffer(0)]], device const float* M [[buffer(1)]], device const float* F [[buffer(2)]],
                        device const float* G [[buffer(3)]], device float* Y [[buffer(4)]], constant int& D [[buffer(5)]],
                        uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= D) return;
  const ulong i = ulong(g.y) * ulong(D) + g.x;
  Y[i] = (1.0f - tanh(F[i])) * Hs[i] + tanh(G[i]) * M[i];
}

// A[r][c] *= sigmoid(G[r][c]) (the attention output gate). Grid (C, T).
kernel void ink_sigmoid_mul(device float* A [[buffer(0)]], device const float* G [[buffer(1)]], constant int3& p [[buffer(2)]],  // (C, as, gs)
                            uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= p.x) return;
  const float x = G[ulong(g.y) * ulong(p.z) + g.x];
  A[ulong(g.y) * ulong(p.y) + g.x] *= 1.0f / (1.0f + exp(-x));
}

// Softcapped SwiGLU of interleaved gate / up rows: U[r][2i] gate, U[r][2i + 1] up (times the expert factor f):
// O[r][i] = cg tanh(g / cg) * sigmoid(g) * cu tanh(u / cu). Grid (I, rows).
struct InkActP {
  int I, us, os;
  float f, cg, cu;
};
kernel void ink_swiglu_cap(device const float* U [[buffer(0)]], device float* O [[buffer(1)]], constant InkActP& p [[buffer(2)]],
                           uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= p.I) return;
  device const float* u = U + ulong(g.y) * ulong(p.us);
  const float gt = u[2 * g.x] * p.f, up = u[2 * g.x + 1] * p.f;
  O[ulong(g.y) * ulong(p.os) + g.x] = p.cg * tanh(gt / p.cg) * (1.0f / (1.0f + exp(-gt))) * p.cu * tanh(up / p.cu);
}

// x = c tanh(x / c) over n floats.
struct InkCapP {
  uint n;
  float c;
};
kernel void ink_softcap(device float* X [[buffer(0)]], constant InkCapP& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  X[i] = p.c * tanh(X[i] / p.c);
}

// ---------------------------------------------------------------------------
// Routed experts without a CPU readback (small passes: decode): one threadgroup per (row tile, assignment);
// assignment a is (token a / k, expert sel[a]). mode 0: Y[a] = W_e . X[a / k] (gate | up rows); mode 1:
// Y[a] = W_e . X[a] (down). Weights: the layer's [E][N][..] codes and scales, wexp / sexp bytes per expert.
struct InkXP {
  int N, K, xs, ys, mode, k, nrow_tg;
  ulong wexp, sexp;
};
template <int FMT>
static inline void ink_xgemv_impl(device const uchar* W, device const uchar* S, device const float* X, device float* Y,
                                  device const int* sel, constant InkXP& p, uint2 tg, uint sg, uint lane) {
  constexpr int E = FMT == 0 ? 32 : 16;
  const int a = int(tg.y), e = sel[a];
  device const float* x = X + ulong(p.mode == 0 ? a / p.k : a) * ulong(p.xs);
  device float* y = Y + ulong(a) * ulong(p.ys);
  const int chunks = p.K / E;
  const ulong row_bytes = FMT == 0 ? ulong(p.K / 2) : ulong(p.K);
  const ulong srow = FMT == 0 ? ulong(p.K / 16) : ulong(p.K / 32);
  device const uchar* We = W + ulong(e) * p.wexp;
  device const uchar* Se = S + ulong(e) * p.sexp;
  const int n_end = min(p.N, int(tg.x + 1) * p.nrow_tg);
  for (int n = int(tg.x) * p.nrow_tg + int(sg); n < n_end; n += 8) {
    device const uint4* wr = (device const uint4*)(We + ulong(n) * row_bytes);
    device const uchar* sr = Se + ulong(n) * srow;
    float acc = 0.0f;
    for (int c = int(lane); c < chunks; c += 32) {
      const uint4 w = wr[c];
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      device const float4* xv = (device const float4*)(x + c * E);
      float s = 0.0f;
      if (FMT == 0) {
        const half2 sc2 = ds4_e4m3x2(uint(sr[2 * c]) | (uint(sr[2 * c + 1]) << 8));
        const float s0 = float(sc2.x) * (256.0f * 16384.0f), s1 = float(sc2.y) * (256.0f * 16384.0f);
        for (int j = 0; j < 4; ++j) {
          const float4 x0 = xv[2 * j], x1 = xv[2 * j + 1];
          const half2 a0 = ds4_e2m1x2(ws[j]), a1 = ds4_e2m1x2(ws[j] >> 8), a2 = ds4_e2m1x2(ws[j] >> 16), a3 = ds4_e2m1x2(ws[j] >> 24);
          const float t = float(a0.x) * x0.x + float(a0.y) * x0.y + float(a1.x) * x0.z + float(a1.y) * x0.w +
                          float(a2.x) * x1.x + float(a2.y) * x1.y + float(a3.x) * x1.z + float(a3.y) * x1.w;
          s += t * (j < 2 ? s0 : s1);
        }
      } else {
        const float sc = ds4_e8m0(sr[c / 2]) * 256.0f;
        for (int j = 0; j < 4; ++j) {
          const float4 x4 = xv[j];
          const half2 a0 = ds4_e4m3x2(ws[j]), a1 = ds4_e4m3x2(ws[j] >> 16);
          s += float(a0.x) * x4.x + float(a0.y) * x4.y + float(a1.x) * x4.z + float(a1.y) * x4.w;
        }
        s *= sc;
      }
      acc += s;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[n] = acc;
  }
}
#define INK_XGEMV(NAME, FMT)                                                                                           \
  kernel void NAME(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const float* X [[buffer(2)]], \
                   device float* Y [[buffer(3)]], device const int* sel [[buffer(4)]], constant InkXP& p [[buffer(5)]],          \
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                      \
                   uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    ink_xgemv_impl<FMT>(W, S, X, Y, sel, p, tg, sg, lane);                                                                     \
  }
INK_XGEMV(ink_xgemv_nvfp4, 0)
INK_XGEMV(ink_xgemv_mxfp8, 1)

// The softcapped SwiGLU of assignment rows, the expert factor from f[sel[a]]. Grid (I, A).
kernel void ink_swiglu_cap_x(device const float* U [[buffer(0)]], device float* O [[buffer(1)]], device const int* sel [[buffer(2)]],
                             device const float* fe [[buffer(3)]], constant InkActP& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= p.I) return;
  const float f = fe[sel[g.y]];
  device const float* u = U + ulong(g.y) * ulong(p.us);
  const float gt = u[2 * g.x] * f, up = u[2 * g.x + 1] * f;
  O[ulong(g.y) * ulong(p.os) + g.x] = p.cg * tanh(gt / p.cg) * (1.0f / (1.0f + exp(-gt))) * p.cu * tanh(up / p.cu);
}

// Y[t] = sum_j Z[t k + j] * rw[t k + j] * f[sel[t k + j]] (the routed experts' outputs of each token). Grid (D, T).
kernel void ink_moe_reduce(device const float* Z [[buffer(0)]], device const int* sel [[buffer(1)]], device const float* rw [[buffer(2)]],
                           device const float* fe [[buffer(3)]], device float* Y [[buffer(4)]], constant int2& p [[buffer(5)]],  // (D, k)
                           uint2 g [[thread_position_in_grid]]) {
  if (int(g.x) >= p.x) return;
  float s = 0.0f;
  for (int j = 0; j < p.y; ++j) {
    const ulong a = ulong(g.y) * ulong(p.y) + ulong(j);
    s += Z[a * ulong(p.x) + g.x] * rw[a] * fe[sel[a]];
  }
  Y[ulong(g.y) * ulong(p.x) + g.x] = s;
}

// ink_attn for blocks of 8 consecutive rows of one head: the 8 simdgroups (one query row each) share every chunk
// of 16 keys and values, read once into threadgroup memory. Grid (H, ceil(T / 8)), 256 threads.
kernel void ink_attn8(device const float* Q [[buffer(0)]], device const float* Kc [[buffer(1)]], device const float* Vc [[buffer(2)]],
                      device const float* RS [[buffer(3)]], device const float* proj [[buffer(4)]], device const float* SK [[buffer(5)]],
                      device float* O [[buffer(6)]], constant InkAttnP& p [[buffer(7)]], uint2 g [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(g.x), rb = int(g.y) * 8;
  const int r = rb + int(sg);
  const bool live = r < p.T;
  const int rr = live ? r : p.T - 1;
  const int i = p.p0 + rr;
  const int kvh = h / (p.H / p.KVH);
  threadgroup float qs[8][128];
  threadgroup float rss[8][16];
  threadgroup float kt[16][129];  // +1: no bank conflicts when lane j reads row j
  threadgroup float vt[16][128];
  for (int j = 0; j < 4; ++j) qs[sg][lane + 32 * j] = Q[ulong(rr) * ulong(p.qs) + ulong(h * 128) + lane + 32 * j];
  if (lane < 16) rss[sg][lane] = RS[ulong(rr) * ulong(p.rss) + ulong(h * 16) + lane];
  const int last = min(p.T - 1, rb + 7);
  const int i_hi = p.p0 + last;                                         // the block's last query position
  const int lo_blk = p.window > 0 ? max(0, p.p0 + rb - p.window + 1) : 0;  // the first key any row needs
  const int lo = p.window > 0 ? max(0, i - p.window + 1) : 0;
  float m = -INFINITY, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int base = lo_blk; base <= i_hi; base += 16) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // load 16 keys / values (j = base .. base + 15, clamped)
    for (int e = int(t); e < 16 * 32; e += 256) {
      const int kr = e / 32, c4 = e % 32;
      const int j = min(base + kr, i_hi);
      device const float4* ks = (device const float4*)(Kc + (ulong(j % p.cap) * ulong(p.KVH) + ulong(kvh)) * 128);
      device const float4* vs = (device const float4*)(Vc + (ulong(j % p.cap) * ulong(p.KVH) + ulong(kvh)) * 128);
      const float4 kv = ks[c4], vv = vs[c4];
      kt[kr][4 * c4] = kv.x, kt[kr][4 * c4 + 1] = kv.y, kt[kr][4 * c4 + 2] = kv.z, kt[kr][4 * c4 + 3] = kv.w;
      vt[kr][4 * c4] = vv.x, vt[kr][4 * c4 + 1] = vv.y, vt[kr][4 * c4 + 2] = vv.z, vt[kr][4 * c4 + 3] = vv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base + 15 < lo || base > i) continue;  // nothing of this chunk is visible to this row
    const int j = base + int(lane);
    const bool vis = lane < 16 && j >= lo && j <= i;
    float sc = -INFINITY;
    if (vis) {
      float s = 0.0f;
      for (int d = 0; d < 128; ++d) s += qs[sg][d] * kt[lane][d];
      s *= p.scale;
      const int dist = i - j;
      if (dist < p.extent) {
        float b = 0.0f;
        for (int q = 0; q < 16; ++q) b += rss[sg][q] * proj[q * p.extent + dist];
        s += b;
      }
      sc = s;
    }
    const float mc = simd_max(sc);
    if (mc == -INFINITY) continue;
    const float mn = max(m, mc);
    const float corr = exp(m - mn);
    const float pj = vis ? exp(sc - mn) : 0.0f;
    l = l * corr + simd_sum(pj);
    for (int d = 0; d < 4; ++d) acc[d] *= corr;
    for (int q = 0; q < 16; ++q) {
      const float pt = simd_shuffle(pj, ushort(q));
      if (pt != 0.0f)
        for (int d = 0; d < 4; ++d) acc[d] += pt * vt[q][lane + 32 * d];
    }
    m = mn;
  }
  if (!live) return;
  const float s = SK[ulong(r) * ulong(p.sks) + ulong(h)];
  const float mn = max(m, s);
  const float c = exp(m - mn);
  l = l * c + exp(s - mn);
  for (int d = 0; d < 4; ++d) O[ulong(r) * ulong(p.os) + ulong(h * 128) + lane + 32 * d] = acc[d] * c / l;
}

// ---------------------------------------------------------------------------
// Dense projections of many rows (prefill): Y[m][n] = sum_k W[n][k] X[m][k], W bf16 [N][K], X / Y fp32 with row
// strides xs / ys. Tiles of 32 x 32 outputs, 4 simdgroups of 16 x 16 (2 x 2 fp32 8 x 8 accumulators); K in steps
// of 32 through threadgroup memory (bf16 widened to fp32: the products are the GEMV's up to the summation order).
// Grid (ceil(N / 32), ceil(M / 32)), 128 threads. K a multiple of 32.
struct InkGemmP {
  int M, N, K, xs, ys;
};
kernel void ink_gemm_bf16(device const ushort* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                          constant InkGemmP& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float xs[32][36];
  threadgroup float ws[32][36];
  threadgroup float ys_[4][16][16];
  const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32;
  const int sm = (int(sg) / 2) * 16, sn = (int(sg) % 2) * 16;
  simdgroup_float8x8 acc[2][2];
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) acc[a][b] = simdgroup_float8x8(0.0f);
  for (int k0 = 0; k0 < p.K; k0 += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(t); e < 32 * 8; e += 128) {  // 32 rows x 8 float4
      const int r = e / 8, c = (e % 8) * 4;
      const int m = m0 + r, n = n0 + r;
      float4 xv = float4(0.0f), wv = float4(0.0f);
      if (m < p.M) xv = *(device const float4*)(X + ulong(m) * ulong(p.xs) + ulong(k0 + c));
      if (n < p.N) {
        const ushort4 w4 = *(device const ushort4*)(W + ulong(n) * ulong(p.K) + ulong(k0 + c));
        wv = float4(bf2f(w4.x), bf2f(w4.y), bf2f(w4.z), bf2f(w4.w));
      }
      xs[r][c] = xv.x, xs[r][c + 1] = xv.y, xs[r][c + 2] = xv.z, xs[r][c + 3] = xv.w;
      ws[r][c] = wv.x, ws[r][c + 1] = wv.y, ws[r][c + 2] = wv.z, ws[r][c + 3] = wv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_float8x8 A[2], B[2];
      for (int a = 0; a < 2; ++a) simdgroup_load(A[a], &xs[sm + 8 * a][kk], 36);
      for (int b = 0; b < 2; ++b) simdgroup_load(B[b], &ws[sn + 8 * b][kk], 36, ulong2(0, 0), true);
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
    }
  }
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) simdgroup_store(acc[a][b], &ys_[sg][8 * a][8 * b], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint lane = t % 32;
  for (int e = int(lane); e < 256; e += 32) {
    const int r = e / 16, c = e % 16;
    const int m = m0 + sm + r, n = n0 + sn + c;
    if (m < p.M && n < p.N) Y[ulong(m) * ulong(p.ys) + ulong(n)] = ys_[sg][r][c];
  }
}

// glm5_route with an exact sigmoid (precise::exp): the routing must pick the experts the CPU path (and the
// reference) picks; the fast exp differs between GPU generations and flips near-tied experts.
kernel void ink_route(device const float* L [[buffer(0)]], device const float* bias [[buffer(1)]],
                       device int* sel [[buffer(2)]], device float* wout [[buffer(3)]],
                       constant Glm5RouteP& p [[buffer(4)]], uint m [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PER = 16;
  float sc[PER], b[PER];
  for (int i = 0; i < PER; ++i) {
    const int e = int(lane) + 32 * i;
    if (e < p.E) {
      sc[i] = 1.0f / (1.0f + precise::exp(-L[ulong(m) * ulong(p.E) + ulong(e)]));
      b[i] = sc[i] + bias[e];
    } else {
      sc[i] = 0.0f;
      b[i] = -INFINITY;
    }
  }
  float tot = 0.0f;
  int chosen[8];
  float cw[8];
  for (int r = 0; r < p.k; ++r) {
    float best = -INFINITY;
    int bi = INT_MAX;
    for (int i = 0; i < PER; ++i) {
      const int e = int(lane) + 32 * i;
      if (b[i] > best || (b[i] == best && e < bi)) best = b[i], bi = e;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ob = simd_shuffle_xor(best, ushort(off));
      const int oi = simd_shuffle_xor(bi, ushort(off));
      if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    chosen[r] = bi;
    const int owner = bi % 32, slot = bi / 32;
    float s = 0.0f;
    for (int i = 0; i < PER; ++i)
      if (int(lane) == owner && i == slot) {
        s = sc[i];
        b[i] = -INFINITY;
      }
    s = simd_sum(s);
    cw[r] = s;
    tot += s;
  }
  if (lane == 0)
    for (int r = 0; r < p.k; ++r) {
      sel[ulong(m) * ulong(p.k) + ulong(r)] = chosen[r];
      wout[ulong(m) * ulong(p.k) + ulong(r)] = cw[r] / (tot + 1e-20f) * p.route_scale;
    }
}
