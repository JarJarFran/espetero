// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero
// ---------------------------------------------------------------------------
// NemoChonk (Mistral Large 5 architecture) kernels, docs/nemochonk.md. Tier 0: one kernel per op, fp32
// activations. The GEMVs (bf16, MXFP8 e4m3 + e8m0 per 32, MXFP4 e2m1 + e8m0 per 32), RMSNorm, latent
// attention, indexer scores, top-k and row copies are DeepSeek-V4.1's, Inkling 2's and GLM-5's.

// ---- wide residual (docs/nemochonk.md 2). H [rows][S][D]: the S residual streams of each row.
// read: X[r] = RMSNorm(sum_s f[s] H[r][s]) * w, f = sigmoid(read_logit) (computed at load). One threadgroup of
// 256 per row.
struct NcReadP {
  int D, S, xs;  // xs: row stride of X (floats)
  float eps;
};
kernel void nc_read(device const float* H [[buffer(0)]], device const float* f [[buffer(1)]],
                    device const float* w [[buffer(2)]], device float* X [[buffer(3)]],
                    constant NcReadP& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  device const float* h = H + ulong(r) * ulong(p.S) * ulong(p.D);
  device float* x = X + ulong(r) * ulong(p.xs);
  float ss = 0.0f;
  for (int d = int(tid); d < p.D; d += 256) {
    float v = 0.0f;
    for (int s = 0; s < p.S; ++s) v += f[s] * h[ulong(s) * ulong(p.D) + ulong(d)];
    x[d] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (int s = 0; s < 8; ++s) t += red[s];
  const float rr = rsqrt(t / float(p.D) + p.eps);
  for (int d = int(tid); d < p.D; d += 256) x[d] = x[d] * rr * w[d];
}

// write: H[r][s] = c[s] H[r][s] + c[S + s] U[r], c = (retention 1 - max_forget * sigmoid(-retention_logit),
// write 2 * sigmoid(write_logit)) per stream (computed at load).
kernel void nc_write(device float* H [[buffer(0)]], device const float* U [[buffer(1)]],
                     device const float* c [[buffer(2)]], constant int2& p [[buffer(3)]],  // (D, S)
                     uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), r = int(g.y);
  if (d >= p.x) return;
  const float u = U[ulong(r) * ulong(p.x) + ulong(d)];
  for (int s = 0; s < p.y; ++s) {
    device float* h = H + (ulong(r) * ulong(p.y) + ulong(s)) * ulong(p.x) + ulong(d);
    *h = *h * c[s] + u * c[p.y + s];
  }
}

// ---- Gated DeltaProduct (docs/nemochonk.md 3).
// conv + SiLU + l2 norms over the q | k | v columns of the projection rows X [rows][xs] (the first C3 columns:
// q [H][128] | k [H][J][128] | v [H][J][V]): a causal depthwise conv of 4 taps (Wc [C3][4], tap 3 the current
// token; taps before the pass from the slot's state [3][C3], oldest first), SiLU, then FLA's l2 norm
// (x / sqrt(sum x^2 + 1e-6)) of every 128-wide q head and k vector, q also / sqrt(128). Out [rows][C3].
// One simdgroup per (row, 128-channel group), 4 channels a lane.
struct NcConvP {
  int rows, xs, C3;
  int groups, nq, nk;  // C3 / 128 groups: q [0, nq), k [nq, nq + nk), then v
};
kernel void nc_gdp_conv(device const float* X [[buffer(0)]], device const float* state [[buffer(1)]],
                        device const float* Wc [[buffer(2)]], device float* Out [[buffer(3)]],
                        constant NcConvP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int grp = int(tg.x) * 8 + int(sg), r = int(tg.y);
  if (grp >= p.groups || r >= p.rows) return;
  const int c0 = grp * 128 + int(lane) * 4;
  float4 acc = 0.0f;
  for (int i = 0; i < 4; ++i) {  // tap i: token r - 3 + i
    const int t = r - 3 + i;
    const float4 x = t >= 0 ? *((device const float4*)(X + ulong(t) * ulong(p.xs) + ulong(c0)))
                            : *((device const float4*)(state + ulong(t + 3) * ulong(p.C3) + ulong(c0)));
    acc += x * float4(Wc[(c0 + 0) * 4 + i], Wc[(c0 + 1) * 4 + i], Wc[(c0 + 2) * 4 + i], Wc[(c0 + 3) * 4 + i]);
  }
  acc = acc / (1.0f + exp(-acc));
  if (grp < p.nq + p.nk) {
    const float ss = simd_sum(dot(acc, acc));
    acc *= rsqrt(ss + 1e-6f) * (grp < p.nq ? rsqrt(128.0f) : 1.0f);
  }
  *((device float4*)(Out + ulong(r) * ulong(p.C3) + ulong(c0))) = acc;
}

// Conv state after the pass: the last 3 rows of X's first C3 columns (earlier state rows when the pass is
// shorter). In place is safe: each thread reads its channel's three values before writing them.
kernel void nc_conv_save(device const float* X [[buffer(0)]], device float* state [[buffer(1)]],
                         constant int3& p [[buffer(2)]],  // (rows, xs, C3)
                         uint c [[thread_position_in_grid]]) {
  if (int(c) >= p.z) return;
  float v[3];
  for (int j = 0; j < 3; ++j) {
    const int t = p.x - 3 + j;
    v[j] = t >= 0 ? X[ulong(t) * ulong(p.y) + c] : state[ulong(t + 3) * ulong(p.z) + c];
  }
  for (int j = 0; j < 3; ++j) state[ulong(j) * ulong(p.z) + c] = v[j];
}

// Log decays and update strengths: g[r][h] = max(-a[h] * softplus(decay[r][h] + dt[h]), lb) (a = exp(A_log),
// computed at load; torch's softplus: x above 20 stays x), beta[r][i] = sigmoid(b[r][i]) for i < H * J.
// decay at column doff of X, the beta logits at boff.
struct NcGateP {
  int rows, H, J, xs, doff, boff;
  float lb;
};
kernel void nc_gdp_gate(device const float* X [[buffer(0)]], device const float* a [[buffer(1)]],
                        device const float* dt [[buffer(2)]], device float* G [[buffer(3)]],
                        device float* B [[buffer(4)]], constant NcGateP& p [[buffer(5)]],
                        uint2 g [[thread_position_in_grid]]) {
  const int i = int(g.x), r = int(g.y);
  const int HJ = p.H * p.J;
  if (i >= HJ || r >= p.rows) return;
  device const float* x = X + ulong(r) * ulong(p.xs);
  B[ulong(r) * ulong(HJ) + ulong(i)] = 1.0f / (1.0f + exp(-x[p.boff + i]));
  if (i < p.H) {
    const float z = x[p.doff + i] + dt[i];
    const float sp = z > 20.0f ? z : (z < -15.0f ? exp(z) : log(1.0f + exp(z)));
    G[ulong(r) * ulong(p.H) + ulong(i)] = max(-a[i] * sp, p.lb);
  }
}

// The gated delta product, token by token (the exact recurrence): per head h and token t
//   S <- exp(g) S;  for j < J: S <- S + beta_j (v_j - S k_j) k_j^T;  o = S q
// (the decay at the first Householder step only, q read after the last: vLLM's _expand_householder_updates).
// S_h [V][128] (k contiguous, fp32) in the slot. A simdgroup owns one v row of one head (32 lanes x 4 k values in
// registers), so a head is V / 8 threadgroups of 8 simdgroups. Grid (V / 8, H), 256 threads.
struct NcRecurP {
  int rows, H, J, V, C3;  // QKV: the conv output [rows][C3]
  int write_state;
  int state_row;  // the state written is the one after this row (rows - 1: the pass's end; later rows are drafts)
};
kernel void nc_gdp_recur(device const float* QKV [[buffer(0)]], device const float* G [[buffer(1)]],
                         device const float* Beta [[buffer(2)]], device float* S [[buffer(3)]],
                         device float* O [[buffer(4)]], constant NcRecurP& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const int h = int(tg.y), vr = int(tg.x) * 8 + int(sg);
  if (vr >= p.V) return;
  device float* st_p = S + (ulong(h) * ulong(p.V) + ulong(vr)) * 128 + ulong(lane) * 4;
  float4 st = *((device const float4*)st_p);
  const int k0 = int(lane) * 4;
  const int koff = p.H * 128, voff = koff + p.H * p.J * 128;
  for (int t = 0; t < p.rows; ++t) {
    device const float* row = QKV + ulong(t) * ulong(p.C3);
    st *= exp(G[ulong(t) * ulong(p.H) + ulong(h)]);
    for (int j = 0; j < p.J; ++j) {
      const int hj = h * p.J + j;
      const float4 k = *((device const float4*)(row + koff + hj * 128 + k0));
      const float v = row[voff + hj * p.V + vr];
      const float u = simd_sum(dot(st, k));
      st += k * ((v - u) * Beta[ulong(t) * ulong(p.H * p.J) + ulong(hj)]);
    }
    const float4 q = *((device const float4*)(row + h * 128 + k0));
    const float o = simd_sum(dot(st, q));
    if (lane == 0) O[ulong(t) * ulong(p.H * p.V) + ulong(h * p.V + vr)] = o;
    if (p.write_state && t == p.state_row) *((device float4*)st_p) = st;
  }
}

// The gated output norm (RMSNormGated, norm_before_gate=False, one group per head): y = o * silu(z), then
// RMSNorm over the head's V values, times w; in place over O [rows][H * V]. z: column zoff of X. One simdgroup
// per (row, head).
struct NcOutP {
  int rows, H, V, xs, zoff;
  float eps;
};
kernel void nc_gdp_out(device float* O [[buffer(0)]], device const float* X [[buffer(1)]],
                       device const float* w [[buffer(2)]], constant NcOutP& p [[buffer(3)]],
                       uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const int v = int(gid) * 8 + int(sg);
  if (v >= p.rows * p.H) return;
  const int r = v / p.H, h = v % p.H;
  device float* o = O + ulong(r) * ulong(p.H * p.V) + ulong(h * p.V);
  device const float* z = X + ulong(r) * ulong(p.xs) + ulong(p.zoff + h * p.V);
  float y[4];
  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int c = int(lane) + 32 * i;
    y[i] = 0.0f;
    if (c < p.V) {
      const float zz = z[c];
      y[i] = o[c] * zz / (1.0f + exp(-zz));
      ss += y[i] * y[i];
    }
  }
  const float rs = rsqrt(simd_sum(ss) / float(p.V) + p.eps);
  for (int i = 0; i < 4; ++i) {
    const int c = int(lane) + 32 * i;
    if (c < p.V) o[c] = y[i] * rs * w[h * p.V + c];
  }
}

// ---- FFN (docs/nemochonk.md 5)
// The clamped squared ReLU in place over n floats: x = relu(c * tanh(x / c))^2.
kernel void nc_relu2(device float* x [[buffer(0)]], constant float2& p [[buffer(1)]],  // (n, c)
                     uint i [[thread_position_in_grid]]) {
  if (int(i) >= int(p.x)) return;
  const float c = p.y * precise::tanh(x[i] / p.y);
  const float r = max(c, 0.0f);
  x[i] = r * r;
}

// MoE routing: s = sigmoid(logit); experts = top-k of s + bias (score space) or logit + bias (logit space),
// ties to the lowest expert; weights = s / sum * route_scale. One simdgroup per row, up to 512 experts, k <= 16.
struct NcRouteP {
  int M, E, k, logit_space;
  float route_scale;
};
kernel void nc_route(device const float* L [[buffer(0)]], device const float* bias [[buffer(1)]],
                     device int* sel [[buffer(2)]], device float* wout [[buffer(3)]],
                     constant NcRouteP& p [[buffer(4)]], uint m [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PER = 16;
  float sc[PER], b[PER];
  for (int i = 0; i < PER; ++i) {
    const int e = int(lane) + 32 * i;
    if (e < p.E) {
      const float l = L[ulong(m) * ulong(p.E) + ulong(e)];
      sc[i] = 1.0f / (1.0f + exp(-l));
      b[i] = (p.logit_space ? l : sc[i]) + bias[e];
    } else {
      sc[i] = 0.0f;
      b[i] = -INFINITY;
    }
  }
  float tot = 0.0f;
  int chosen[16];
  float cw[16];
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
      wout[ulong(m) * ulong(p.k) + ulong(r)] = cw[r] / tot * p.route_scale;
    }
}

// Zero n floats.
kernel void nc_zero(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i < n) x[i] = 0.0f;
}

// ---------------------------------------------------------------------------
// Many rows (prefill, experts with many tokens): Y[yrow(m)][n] (= | +=) ysc(m) * sum_k X[xrow(m)][k] W[n][k], the
// weights as the GEMV kernels hold them: FMT 0 bf16 [N][K] (ds4_gemv_bf16), 1 MXFP8 e4m3 [N][K] with e8m0 [N][K/32]
// (ink_gemv_mxfp8), 2 MXFP4 e2m1 [N][K/2] with e8m0 [N][K/32] (ds4_gemv_f4). fp32 simdgroup matrices: the weights
// widen exactly and the activations stay fp32, so the products are the GEMV's up to the summation order. Tile
// 64 x 64 x 32, 4 simdgroups of 32 x 32. Grid (ceil(N / 64), ceil(M / 64)), 128 threads; K a multiple of 32;
// p.grp unused (0).
constant constexpr int kNcT = 64, kNcKP = 36;  // tile, padded K stride of the threadgroup tiles

struct NcG {
  int M, N, K, xs, ys, accum, idx, sc;  // idx: rows through xrow / yrow; sc: scaled by ysc
  float xsc;  // the fp16 path: X times xsc (a power of two) in fp16, the result divided by it
};
template <int FMT>
static inline void nc_gemm_impl(device const uchar* W, device const uchar* S, device const float* X, device float* Y,
                                const NcG p, device const int* xrow, device const int* yrow, device const float* ysc,
                                threadgroup float* sh, int n0, int m0, uint tid, uint sg) {
  threadgroup float* As = sh;
  threadgroup float* Bs = sh + kNcT * kNcKP;
  const int kb = p.K / 32;
  const int r = int(tid) / 2, h = int(tid) % 2;  // this thread loads row r, columns h*16 .. h*16+15 of both tiles
  const int mr = min(m0 + r, p.M - 1);
  device const float* xp = X + ulong(p.idx ? xrow[mr] : mr) * ulong(p.xs) + h * 16;
  const int nr = min(n0 + r, p.N - 1);
  const ulong row_bytes = FMT == 0 ? ulong(p.K) * 2 : FMT == 1 ? ulong(p.K) : ulong(p.K / 2);
  device const uchar* wp = W + ulong(nr) * row_bytes;
  device const uchar* sp = S + ulong(nr) * ulong(kb);
  simdgroup_float8x8 acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const int sm = int(sg / 2) * 32, sn = int(sg % 2) * 32;
  for (int k0 = 0; k0 < p.K; k0 += 32) {
    device const float4* xv = (device const float4*)(xp + k0);
    threadgroup float* a = As + r * kNcKP + h * 16;
    for (int j = 0; j < 4; ++j) {
      const float4 x4 = xv[j];
      a[4 * j] = x4.x, a[4 * j + 1] = x4.y, a[4 * j + 2] = x4.z, a[4 * j + 3] = x4.w;
    }
    threadgroup float* b = Bs + r * kNcKP + h * 16;
    if (FMT == 0) {
      device const uint4* wv = (device const uint4*)(wp + ulong(k0 + h * 16) * 2);
      for (int q = 0; q < 2; ++q) {
        const uint4 w = wv[q];
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        for (int j = 0; j < 4; ++j) {
          b[8 * q + 2 * j] = as_type<float>(ws[j] << 16);
          b[8 * q + 2 * j + 1] = as_type<float>(ws[j] & 0xFFFF0000u);
        }
      }
    } else if (FMT == 1) {
      const uint4 w = *(device const uint4*)(wp + ulong(k0 + h * 16));
      const float s = ds4_e8m0(sp[k0 / 32]) * 256.0f;
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      for (int j = 0; j < 4; ++j) {
        const half2 u = ds4_e4m3x2(ws[j]), v = ds4_e4m3x2(ws[j] >> 16);
        b[4 * j] = float(u.x) * s, b[4 * j + 1] = float(u.y) * s, b[4 * j + 2] = float(v.x) * s, b[4 * j + 3] = float(v.y) * s;
      }
    } else {
      const uint2 w = *(device const uint2*)(wp + ulong(k0 + h * 16) / 2);
      const float s = ds4_e8m0(sp[k0 / 32]) * 16384.0f;
      const uint ws[2] = {w.x, w.y};
      for (int j = 0; j < 2; ++j)
        for (int q = 0; q < 4; ++q) {
          const half2 u = ds4_e2m1x2(ws[j] >> (8 * q));
          b[8 * j + 2 * q] = float(u.x) * s, b[8 * j + 2 * q + 1] = float(u.y) * s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_float8x8 av[4], bv[4];
      for (int i = 0; i < 4; ++i) simdgroup_load(av[i], As + (sm + 8 * i) * kNcKP + kk, kNcKP);
      for (int j = 0; j < 4; ++j) simdgroup_load(bv[j], Bs + (sn + 8 * j) * kNcKP + kk, kNcKP, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i * 4 + j], av[i], bv[j], acc[i * 4 + j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = sh;  // 64 x 64 floats over both tiles
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i * 4 + j], Cs + (sm + 8 * i) * kNcT + sn + 8 * j, kNcT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(tid); e < kNcT * kNcT; e += 128) {
    const int rr = e / kNcT, c = e % kNcT;
    const int m = m0 + rr, n = n0 + c;
    if (m >= p.M || n >= p.N) continue;
    const int yi = p.idx ? yrow[m] : m;
    const float v = p.sc ? Cs[e] * ysc[m] : Cs[e];
    device float* y = Y + ulong(yi) * ulong(p.ys) + ulong(n);
    *y = p.accum ? *y + v : v;
  }
}

#define NC_GEMM(NAME, FMT)                                                                                        \
  kernel void NAME(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],                      \
                   device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],                           \
                   constant Ds4GemvP& p [[buffer(4)]], device const int* xrow [[buffer(5)]],                     \
                   device const int* yrow [[buffer(6)]], device const float* ysc [[buffer(7)]],                  \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],          \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                 \
    threadgroup float sh[2 * kNcT * kNcKP];                                                                      \
    const NcG g{p.M, p.N, p.K, p.xs, p.ys, p.accum, p.idx, p.idx, 1.0f};                                                \
    nc_gemm_impl<FMT>(W, S, X, Y, g, xrow, yrow, ysc, sh, int(tg.x) * kNcT, int(tg.y) * kNcT, tid, sg);          \
  }
NC_GEMM(nc_gemm_bf16, 0)
NC_GEMM(nc_gemm_mxfp8, 1)
NC_GEMM(nc_gemm_f4, 2)

// ---------------------------------------------------------------------------
// Routed experts by address (all resident): T[(xl * E + e) * 4 + 2 * which + {0, 1}] is the GPU address of expert
// e's MXFP4 codes and e8m0 scales of matrix `which` (0: w1 [IE][LAT], 1: w2 [LAT][IE]) in MoE layer xl, written
// once by the host. Rows are the routed slots r = t * topk + j of the pass; no host round trip.
struct NcXP {
  int N, K, R, xs, ys, topk, which, base;  // base: xl * E * 4
  float xsc;  // the fp16 grouped GEMM's X scale for which 1 (nc_xgemm, nc_xgemm2)
};
// Decode (few rows): Y[r][n] = (which ? rw[r] : 1) * sum_k W_e[n][k] X[which ? r : r / topk][k], e = sel[r]. Four
// output rows per simdgroup (ds4_gemv_f4's arithmetic per row). Grid (ceil(N / 32), R), 256 threads.
kernel void nc_xgemv(device const ulong* T [[buffer(0)]], device const int* sel [[buffer(1)]],
                     device const float* rw [[buffer(2)]], device const float* X [[buffer(3)]],
                     device float* Y [[buffer(4)]], constant NcXP& p [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  // A simdgroup takes 4 consecutive output rows at once: a lane's chunk of x (32 inputs) is read once for the
  // four (per row it was 128 bytes of x per 16 bytes of weights). Each row's sum is the one-row-at-a-time one.
  constexpr int NR = 4;
  const int r = int(tg.y);
  if (r >= p.R) return;
  const int e = sel[r];
  device const uchar* W = (device const uchar*)T[p.base + e * 4 + 2 * p.which];
  device const uchar* S = (device const uchar*)T[p.base + e * 4 + 2 * p.which + 1];
  device const float* x = X + ulong(p.which ? r : r / p.topk) * ulong(p.xs);
  const int kb = p.K / 32;
  const int n_end = min(p.N, int(tg.x + 1) * 32);
  const int nb = int(tg.x) * 32 + int(sg) * NR;
  if (nb >= n_end) return;
  const float sc_out = p.which ? rw[r] : 1.0f;
  device const uint4* wr[NR];
  device const uchar* sr[NR];
  float acc[NR];
  for (int i = 0; i < NR; ++i) {
    const int n = min(nb + i, n_end - 1);
    wr[i] = (device const uint4*)(W + ulong(n) * ulong(p.K / 2));
    sr[i] = S + ulong(n) * ulong(kb);
    acc[i] = 0.0f;
  }
  for (int c = int(lane); c < kb; c += 32) {
    device const float4* xv = (device const float4*)(x + c * 32);
    float4 xr[8];
    for (int j = 0; j < 8; ++j) xr[j] = xv[j];
    for (int i = 0; i < NR; ++i) {
      const uint4 w = wr[i][c];
      const float sc = ds4_e8m0(sr[i][c]) * 16384.0f;
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      float s = 0.0f;
      for (int j = 0; j < 4; ++j) {
        const float4 xa = xr[2 * j], xb = xr[2 * j + 1];
        const half2 a0 = ds4_e2m1x2(ws[j]), a1 = ds4_e2m1x2(ws[j] >> 8), a2 = ds4_e2m1x2(ws[j] >> 16),
                    a3 = ds4_e2m1x2(ws[j] >> 24);
        s += float(a0.x) * xa.x + float(a0.y) * xa.y + float(a1.x) * xa.z + float(a1.y) * xa.w + float(a2.x) * xb.x +
             float(a2.y) * xb.y + float(a3.x) * xb.z + float(a3.y) * xb.w;
      }
      acc[i] += s * sc;
    }
  }
  for (int i = 0; i < NR; ++i) {
    const float v = simd_sum(acc[i]);
    if (lane == 0 && nb + i < n_end) Y[ulong(r) * ulong(p.ys) + ulong(nb + i)] = v * sc_out;
  }
}

// Prefill (many rows), the slots sorted by expert on the host: tile i = tiles[i] = (e, q0, rows) covers sorted rows
// q0 .. q0 + rows - 1 (rows <= 64) of expert e. which 0: Y[q] = W1_e X[xr[q]] (xr: the token of sorted row q);
// which 1: Y[orig[q]] = ws[q] * W2_e X[q] (orig: the slot t * topk + j of sorted row q). nc_gemm_f4's tiles.
// Grid (ceil(N / 64), tiles), 128 threads.
kernel void nc_xgemm_f32(device const ulong* T [[buffer(0)]], device const int4* tiles [[buffer(1)]],
                     device const int* xr [[buffer(2)]], device const int* orig [[buffer(3)]],
                     device const float* ws [[buffer(4)]], device const int* ident [[buffer(5)]],
                     device const float* X [[buffer(6)]], device float* Y [[buffer(7)]],
                     constant NcXP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sh[2 * kNcT * kNcKP];
  const int4 t = tiles[tg.y];
  device const uchar* W = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which];
  device const uchar* S = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which + 1];
  const NcG g{t.z, p.N, p.K, p.xs, p.ys, 0, 1, p.which, 1.0f};
  if (p.which == 0)
    nc_gemm_impl<2>(W, S, X, Y, g, xr + t.y, ident + t.y, ws, sh, int(tg.x) * kNcT, 0, tid, sg);
  else
    nc_gemm_impl<2>(W, S, X, Y, g, ident + t.y, orig + t.y, ws + t.y, sh, int(tg.x) * kNcT, 0, tid, sg);
}

kernel void nc_xgemm2_f32(device const ulong* T [[buffer(0)]], device const int4* tiles [[buffer(1)]],
                     device const int* xr [[buffer(2)]], device const int* orig [[buffer(3)]],
                     device const float* ws [[buffer(4)]], device const int* ident [[buffer(5)]],
                     device const float* X [[buffer(6)]], device float* Y [[buffer(7)]],
                     constant NcXP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sh[2 * kNcT * kNcKP];
  const int4 t = tiles[tg.y];
  device const uchar* W = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which];
  device const uchar* S = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which + 1];
  const NcG g{t.z, p.N, p.K, p.xs, p.ys, 0, 1, p.which, 1.0f};
  if (p.which == 0)
    nc_gemm_impl<2>(W, S, X, Y, g, xr + t.y, ident + t.y, ws, sh, int(tg.x) * kNcT, 0, tid, sg);
  else
    nc_gemm_impl<2>(W, S, X, Y, g, ident + t.y, orig + t.y, ws + t.y, sh, int(tg.x) * kNcT, 0, tid, sg);
}

// The routed experts' sum: A[t][i] = sum_j O[t * topk + j][i] (j in order). Grid threads (n, rows).
kernel void nc_xsum(device const float* O [[buffer(0)]], device float* A [[buffer(1)]], constant int2& p [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {  // p: (n, topk)
  const int i = int(g.x), t = int(g.y);
  if (i >= p.x) return;
  float s = 0.0f;
  for (int j = 0; j < p.y; ++j) s += O[(ulong(t) * ulong(p.y) + ulong(j)) * ulong(p.x) + ulong(i)];
  A[ulong(t) * ulong(p.x) + ulong(i)] = s;
}

// ---------------------------------------------------------------------------
// The same products on fp16 matrices (the engine's fast MMA, fp32 accumulators): Y^T = W X^T, so W is the left
// operand and each lane reads its own fragment elements straight from memory, widened from bf16 / e4m3 / e2m1 times
// the block scale (kernel-guidelines.md: weights fed to registers, only the activations staged). X rows are staged
// as fp16 in threadgroup memory (64 rows x 32 columns per step). Tile 64 outputs x 64 rows, 4 simdgroups of 32 x 32;
// grid (ceil(N / 64), ceil(M / 64)), 128 threads; K a multiple of 32. Activations rounded to fp16 (|x| < 65504).
constant constexpr int kNhLX = 40;  // padded row of the staged X (halves)
template <int FMT>
static inline half2 nc_wpair(device const uchar* W, device const uchar* S, int row, int k, int K, float sc) {
  if (FMT == 0) {
    const uint u = *(device const uint*)(W + (ulong(row) * ulong(K) + ulong(k)) * 2);
    return half2(as_type<float>(u << 16), as_type<float>(u & 0xFFFF0000u));
  } else if (FMT == 1) {
    const uint u = *(device const ushort*)(W + ulong(row) * ulong(K) + ulong(k));
    return half2(float2(ds4_e4m3x2(u)) * sc);
  } else {
    const uint u = W[ulong(row) * ulong(K / 2) + ulong(k / 2)];
    return half2(float2(ds4_e2m1x2(u)) * sc);
  }
}
template <int FMT>
static inline void nc_gemmh_impl(device const uchar* W, device const uchar* S, device const float* X, device float* Y,
                                 const NcG p, device const int* xrow, device const int* yrow, device const float* ysc,
                                 threadgroup half* Xs, threadgroup float* Cs, int n0, int m0, uint tid, uint sg,
                                 uint lane) {
  const int kb = p.K / 32;
  const int r = int(tid) / 2, h = int(tid) % 2;
  const int mr = min(m0 + r, p.M - 1);
  device const float* xp = X + ulong(p.idx ? xrow[mr] : mr) * ulong(p.xs) + h * 16;
  const int sn = int(sg % 2) * 32, sm = int(sg / 2) * 32;
  const short qid = short(lane / 4);
  const short fm = (qid & 4) + short((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + short(lane % 2) * 2;
  int wrow[4];
  for (int i = 0; i < 4; ++i) wrow[i] = min(n0 + sn + 8 * i + fm, p.N - 1);
  simdgroup_matrix<float, 8, 8> acc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k0 = 0; k0 < p.K; k0 += 32) {
    {
      device const float4* xv = (device const float4*)(xp + k0);
      threadgroup half4* xs = (threadgroup half4*)(Xs + r * kNhLX + h * 16);
      for (int j = 0; j < 4; ++j) xs[j] = half4(xv[j] * p.xsc);
    }
    half2 wv[4][4];
    for (int i = 0; i < 4; ++i) {
      const float sc = FMT == 0 ? 1.0f : ds4_e8m0(S[ulong(wrow[i]) * ulong(kb) + ulong(k0 / 32)]) * (FMT == 1 ? 256.0f : 16384.0f);
      for (int kk = 0; kk < 4; ++kk) wv[i][kk] = nc_wpair<FMT>(W, S, wrow[i], k0 + 8 * kk + fn, p.K, sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 4; ++kk) {
      simdgroup_matrix<half, 8, 8> a[4], b[4];
      for (int j = 0; j < 4; ++j) simdgroup_load(b[j], Xs + (sm + 8 * j) * kNhLX + 8 * kk, kNhLX, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i) {
        a[i].thread_elements()[0] = wv[i][kk].x;
        a[i].thread_elements()[1] = wv[i][kk].y;
      }
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // acc[i][j] is [n][m]: stored transposed as Cs[m][n], then written row by row
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], Cs + (sm + 8 * j) * kNcT + sn + 8 * i, kNcT, ulong2(0, 0), true);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float xinv = 1.0f / p.xsc;
  for (int e = int(tid); e < kNcT * kNcT; e += 128) {
    const int rr = e / kNcT, cc = e % kNcT;
    const int m = m0 + rr, n = n0 + cc;
    if (m >= p.M || n >= p.N) continue;
    const int yi = p.idx ? yrow[m] : m;
    const float c = Cs[e] * xinv;
    const float v = p.sc ? c * ysc[m] : c;
    device float* y = Y + ulong(yi) * ulong(p.ys) + ulong(n);
    *y = p.accum ? *y + v : v;
  }
}
// Ds4GemvP and the fp16 path's X scale (the squared ReLU's outputs into w2: tiny ones are fp16 subnormals)
struct NcGemmHP {
  int N, K, M, xs, ys, grp, gstr, accum, idx, nrow_tg;
  float xsc;
};
#define NC_GEMMH(NAME, FMT)                                                                                       \
  kernel void NAME(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],                      \
                   device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],                           \
                   constant NcGemmHP& p [[buffer(4)]], device const int* xrow [[buffer(5)]],                     \
                   device const int* yrow [[buffer(6)]], device const float* ysc [[buffer(7)]],                  \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],          \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
    threadgroup half Xs[kNcT * kNhLX];                                                                           \
    threadgroup float Cs[kNcT * kNcT];                                                                           \
    const NcG g{p.M, p.N, p.K, p.xs, p.ys, p.accum, p.idx, p.idx, p.xsc};                                        \
    nc_gemmh_impl<FMT>(W, S, X, Y, g, xrow, yrow, ysc, Xs, Cs, int(tg.x) * kNcT, int(tg.y) * kNcT, tid, sg, lane); \
  }
NC_GEMMH(nc_gemm_bf16_h, 0)
NC_GEMMH(nc_gemm_mxfp8_h, 1)
NC_GEMMH(nc_gemm_f4_h, 2)

// The grouped expert GEMM on the fp16 path (nc_gemmh_impl); nc_xgemm_f32 above keeps fp32 activations.
kernel void nc_xgemm(device const ulong* T [[buffer(0)]], device const int4* tiles [[buffer(1)]],
                     device const int* xr [[buffer(2)]], device const int* orig [[buffer(3)]],
                     device const float* ws [[buffer(4)]], device const int* ident [[buffer(5)]],
                     device const float* X [[buffer(6)]], device float* Y [[buffer(7)]],
                     constant NcXP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half Xs[kNcT * kNhLX];
  threadgroup float Cs[kNcT * kNcT];
  const int4 t = tiles[tg.y];
  device const uchar* W = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which];
  device const uchar* S = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which + 1];
  const NcG g{t.z, p.N, p.K, p.xs, p.ys, 0, 1, p.which, p.which ? p.xsc : 1.0f};
  if (p.which == 0)
    nc_gemmh_impl<2>(W, S, X, Y, g, xr + t.y, ident + t.y, ws, Xs, Cs, int(tg.x) * kNcT, 0, tid, sg, lane);
  else
    nc_gemmh_impl<2>(W, S, X, Y, g, ident + t.y, orig + t.y, ws + t.y, Xs, Cs, int(tg.x) * kNcT, 0, tid, sg, lane);
}

kernel void nc_xgemm2(device const ulong* T [[buffer(0)]], device const int4* tiles [[buffer(1)]],
                     device const int* xr [[buffer(2)]], device const int* orig [[buffer(3)]],
                     device const float* ws [[buffer(4)]], device const int* ident [[buffer(5)]],
                     device const float* X [[buffer(6)]], device float* Y [[buffer(7)]],
                     constant NcXP& p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half Xs[kNcT * kNhLX];
  threadgroup float Cs[kNcT * kNcT];
  const int4 t = tiles[tg.y];
  device const uchar* W = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which];
  device const uchar* S = (device const uchar*)T[p.base + t.x * 4 + 2 * p.which + 1];
  const NcG g{t.z, p.N, p.K, p.xs, p.ys, 0, 1, p.which, p.which ? p.xsc : 1.0f};
  if (p.which == 0)
    nc_gemmh_impl<2>(W, S, X, Y, g, xr + t.y, ident + t.y, ws, Xs, Cs, int(tg.x) * kNcT, 0, tid, sg, lane);
  else
    nc_gemmh_impl<2>(W, S, X, Y, g, ident + t.y, orig + t.y, ws + t.y, Xs, Cs, int(tg.x) * kNcT, 0, tid, sg, lane);
}


// ---------------------------------------------------------------------------
// Vision (Pixtral's encoder). The fused [q | k | v] rows (fp32 [N][3 * H * HD]) to head-major fp16 Q (times
// `scale`), K, V ([H][N][HD]) with the 2D rotary on interleaved pairs (2k, 2k + 1) as complex numbers: pairs
// k < HD / 4 turn by the patch row times fp[k], the others by the patch column times fp[k]. Grid (HD / 2, H, N).
struct NcVitPrepP {
  int N, H, HD;
  float scale;
};
kernel void nc_vit_prep(device const float* QKV [[buffer(0)]], device const int2* pos [[buffer(1)]],
                        device const float* fp [[buffer(2)]], device half* Q [[buffer(3)]], device half* K [[buffer(4)]],
                        device half* V [[buffer(5)]], constant NcVitPrepP& p [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
  const int k = int(g.x), h = int(g.y), r = int(g.z);
  const int np = p.HD / 2;
  if (k >= np || h >= p.H || r >= p.N) return;
  const int2 rc = pos[r];
  const float ang = float(k < np / 2 ? rc.x : rc.y) * fp[k];
  const float c = precise::cos(ang), s = precise::sin(ang);
  const int D = p.H * p.HD;
  device const float* src = QKV + ulong(r) * ulong(3 * D) + ulong(h * p.HD + 2 * k);
  const ulong o = (ulong(h) * ulong(p.N) + ulong(r)) * ulong(p.HD) + ulong(2 * k);
  const float q0 = src[0], q1 = src[1], k0 = src[D], k1 = src[D + 1];
  Q[o] = half((q0 * c - q1 * s) * p.scale);
  Q[o + 1] = half((q0 * s + q1 * c) * p.scale);
  K[o] = half(k0 * c - k1 * s);
  K[o + 1] = half(k0 * s + k1 * c);
  V[o] = half(src[2 * D]);
  V[o + 1] = half(src[2 * D + 1]);
}

// SwiGLU in place over [g | u] rows of 2n: row[i] = silu(g[i]) * u[i] * sc (sc: a power of two that keeps the next
// GEMM's fp16 operands in range; its weights carry 1 / sc). Grid (n, rows).
struct NcSwiP {
  int rows, n;
  float sc;
};
kernel void nc_vswiglu(device float* X [[buffer(0)]], constant NcSwiP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  const int i = int(g.x), r = int(g.y);
  if (i >= p.n || r >= p.rows) return;
  device float* x = X + ulong(r) * ulong(2 * p.n);
  const float a = x[i], u = x[p.n + i];
  x[i] = a / (1.0f + exp(-a)) * u * p.sc;
}

// GELU, tanh approximation, in place.
kernel void nc_gelu_tanh(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const float v = x[i];
  x[i] = 0.5f * v * (1.0f + precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

// Image embeddings into the residual streams: H[pr.x][s][:] = E[pr.y][:] for every stream s. Grid (D, n).
kernel void nc_place_rows(device const float* E [[buffer(0)]], device float* H [[buffer(1)]], device const int2* pr [[buffer(2)]],
                          constant int3& p [[buffer(3)]],  // (D, S, n)
                          uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), k = int(g.y);
  if (d >= p.x || k >= p.z) return;
  const int2 q = pr[k];
  const float v = E[ulong(q.y) * ulong(p.x) + ulong(d)];
  for (int s = 0; s < p.y; ++s) H[(ulong(q.x) * ulong(p.y) + ulong(s)) * ulong(p.x) + ulong(d)] = v;
}

// ---------------------------------------------------------------------------
// GEMVs over 2-8 activation rows (verify passes: the root and its drafts): Y[m][n] (=|+=) sum_k W[n][k] X[m][k].
// The weights stream once, as in the one-row kernels; each K block of X (32 lanes x E elements, every row) is staged
// in threadgroup memory once per threadgroup instead of being read from the caches once per output row (2 bytes of
// X per weight byte per row in ds4_gemv_bf16 / ink_gemv_mxfp8; staged, an 8-row pass took 74 ms instead of 84).
// A lane's chunks, their sums and the simdgroup reduction are those of the one-row kernels, so every row's result
// is the one a one-row pass gives. FMT 0: bf16 [N][K]; 1: MXFP8 e4m3 [N][K] with e8m0 [N][K/32]. NR output rows
// per simdgroup, 8 simdgroups; grid (ceil(N / (8 NR)), ceil(M / 8)), 256 threads; K % (16 / bytes) == 0.
struct NcGemvSP {
  int N, K, M, xs, ys, accum;
};
template <int FMT, int NR>
kernel void nc_gemv_s(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                      device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                      constant NcGemvSP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  constexpr int E = FMT == 0 ? 8 : 16;  // elements per 16-byte chunk
  constexpr int KB = 32 * E;            // a block: one chunk per lane
  threadgroup float xs[8 * KB];
  const int m0 = int(tg.y) * 8;
  const int M = min(8, p.M - m0);
  if (M <= 0) return;
  X += ulong(m0) * ulong(p.xs);
  Y += ulong(m0) * ulong(p.ys);
  const int n0 = (int(tg.x) * 8 + int(sg)) * NR;
  const ulong row_bytes = FMT == 0 ? ulong(p.K) * 2 : ulong(p.K);
  float acc[NR][8];
  for (int r = 0; r < NR; ++r)
    for (int m = 0; m < 8; ++m) acc[r][m] = 0.0f;
  for (int k0 = 0; k0 < p.K; k0 += KB) {
    const int kn = min(KB, p.K - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < M * KB; i += 256) {
      const int m = i / KB, k = i - m * KB;
      xs[i] = k < kn ? X[ulong(m) * ulong(p.xs) + ulong(k0 + k)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kl = int(lane) * E;
    if (kl >= kn) continue;
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      if (n >= p.N) break;
      const uint4 w = *((device const uint4*)(W + ulong(n) * row_bytes + ulong(k0 + kl) * (FMT == 0 ? 2 : 1)));
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      float wv[E];
      if (FMT == 0) {
        for (int j = 0; j < 4; ++j) {
          wv[2 * j] = as_type<float>(ws[j] << 16);
          wv[2 * j + 1] = as_type<float>(ws[j] & 0xFFFF0000u);
        }
      } else {
        const float s = ds4_e8m0(S[ulong(n) * ulong(p.K / 32) + ulong((k0 + kl) / 32)]) * 256.0f;
        for (int j = 0; j < 4; ++j) {
          const half2 a = ds4_e4m3x2(ws[j]), b = ds4_e4m3x2(ws[j] >> 16);
          wv[4 * j + 0] = float(a.x) * s;
          wv[4 * j + 1] = float(a.y) * s;
          wv[4 * j + 2] = float(b.x) * s;
          wv[4 * j + 3] = float(b.y) * s;
        }
      }
      for (int m = 0; m < 8; ++m) {
        if (m >= M) break;
        threadgroup const float4* xv = (threadgroup const float4*)(xs + m * KB + kl);
        float s = 0.0f;
        for (int j = 0; j < E / 4; ++j) {
          const float4 x4 = xv[j];
          s += wv[4 * j] * x4.x + wv[4 * j + 1] * x4.y + wv[4 * j + 2] * x4.z + wv[4 * j + 3] * x4.w;
        }
        if (FMT == 0) acc[r][m] += s * 1.0f;
        else acc[r][m] += s;
      }
    }
  }
  for (int r = 0; r < NR; ++r) {
    const int n = n0 + r;
    if (n >= p.N) break;
    for (int m = 0; m < 8; ++m) {
      if (m >= M) break;
      const float s = simd_sum(acc[r][m]);
      if (lane == 0) {
        device float* y = Y + ulong(m) * ulong(p.ys) + ulong(n);
        *y = p.accum ? *y + s : s;
      }
    }
  }
}
template [[host_name("nc_gemv_s_bf16_2")]] kernel void nc_gemv_s<0, 2>(device const uchar*, device const uchar*, device const float*,
                                                                      device float*, constant NcGemvSP&, uint2, uint, uint, uint);
template [[host_name("nc_gemv_s_bf16_4")]] kernel void nc_gemv_s<0, 4>(device const uchar*, device const uchar*, device const float*,
                                                                      device float*, constant NcGemvSP&, uint2, uint, uint, uint);
template [[host_name("nc_gemv_s_mxfp8_2")]] kernel void nc_gemv_s<1, 2>(device const uchar*, device const uchar*, device const float*,
                                                                       device float*, constant NcGemvSP&, uint2, uint, uint, uint);
template [[host_name("nc_gemv_s_mxfp8_4")]] kernel void nc_gemv_s<1, 4>(device const uchar*, device const uchar*, device const float*,
                                                                       device float*, constant NcGemvSP&, uint2, uint, uint, uint);

// The next one-row step of a GPU draft chain: ids[0] = dr[a.x] (the previous step's argmax), pos[0] = a.y.
kernel void nc_draft_next(device const int* dr [[buffer(0)]], device int* ids [[buffer(1)]], device int* pos [[buffer(2)]],
                          constant int2& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i == 0) {
    ids[0] = dr[a.x];
    pos[0] = a.y;
  }
}
