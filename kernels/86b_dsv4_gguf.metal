// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero
// ---------------------------------------------------------------------------
// DeepSeek-V4.1 from a llama.cpp GGUF (deepseek41, docs/deepseek_v41.md §10): the routed experts and the Engram
// rows as stored there, decoded piece by piece with gguf_piece (86_glm5.metal), exactly as ggml's dequantize_row_*.

// Routed experts of one layer, one matrix of the slot (gate, up or down: woff bytes into it), as ds4_xgemv:
// threadgroup (row tile, group), a group is one expert's slot and its assignment rows [a0, a0 + n). mode 0: X rows
// xrow[a] (the MoE input), mode 1: X row a (the SwiGLU output). Y[a][yoff + r] = W[r] . X.
struct Ds4GXP {
  int N, K, xs, ys;
  ulong woff;
  int yoff, mode, nrow_tg, pad;
};
template <int T>
kernel void gguf_xgemv(device const uchar* P0 [[buffer(0)]], device const uchar* P1 [[buffer(1)]],
                       device const uchar* P2 [[buffer(2)]], device const Ds4XGroup* G [[buffer(3)]],
                       device const float* X [[buffer(4)]], device float* Y [[buffer(5)]],
                       device const int* xrow [[buffer(6)]], constant Ds4GXP& p [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const Ds4XGroup g = G[tg.y];
  if (g.n <= 0) return;
  device const uchar* base = (g.part == 0 ? P0 : g.part == 1 ? P1 : P2) + g.off + p.woff;
  const ulong rb = gguf_row_bytes<T>(p.K);
  const int n_end = min(p.N, int(tg.x + 1) * p.nrow_tg);
  float w[32];
  for (int r = int(tg.x) * p.nrow_tg + int(sg); r < n_end; r += 8) {
    device const uchar* row = base + ulong(r) * rb;
    for (int m0 = 0; m0 < g.n; m0 += kDs4GemvM) {
      const int mr = min(kDs4GemvM, g.n - m0);
      device const float* xr[kDs4GemvM];
      for (int m = 0; m < kDs4GemvM; ++m) {
        const int a = g.a0 + m0 + min(m, mr - 1);
        xr[m] = X + ulong(p.mode == 0 ? xrow[a] : a) * ulong(p.xs);
      }
      float acc[kDs4GemvM];
      for (int m = 0; m < kDs4GemvM; ++m) acc[m] = 0.0f;
      for (int c = int(lane); c < p.K / 32; c += 32) {
        gguf_piece<T>(row, c, w);
        for (int m = 0; m < kDs4GemvM; ++m) {
          if (m >= mr) break;
          device const float4* xv = (device const float4*)(xr[m] + c * 32);
          float s = 0.0f;
          for (int j = 0; j < 8; ++j) {
            const float4 x4 = xv[j];
            s += w[4 * j] * x4.x + w[4 * j + 1] * x4.y + w[4 * j + 2] * x4.z + w[4 * j + 3] * x4.w;
          }
          acc[m] += s;
        }
      }
      for (int m = 0; m < kDs4GemvM; ++m) {
        if (m >= mr) break;
        const float s = simd_sum(acc[m]);
        if (lane == 0) Y[ulong(g.a0 + m0 + m) * ulong(p.ys) + ulong(p.yoff + r)] = s;
      }
    }
  }
}
#define GGUF_XGEMV(NAME, T)                                                                                             \
  template [[host_name(NAME)]] kernel void gguf_xgemv<T>(device const uchar*, device const uchar*, device const uchar*, \
                                                         device const Ds4XGroup*, device const float*, device float*,   \
                                                         device const int*, constant Ds4GXP&, uint2, uint, uint);
GGUF_XGEMV("gguf_xgemv_q8_0", 8)
GGUF_XGEMV("gguf_xgemv_q2_k", 10)
GGUF_XGEMV("gguf_xgemv_q3_k", 11)
GGUF_XGEMV("gguf_xgemv_q4_k", 12)
GGUF_XGEMV("gguf_xgemv_q5_k", 13)
GGUF_XGEMV("gguf_xgemv_q6_k", 14)
GGUF_XGEMV("gguf_xgemv_iq2_xs", 17)
GGUF_XGEMV("gguf_xgemv_iq3_xxs", 18)
GGUF_XGEMV("gguf_xgemv_iq4_nl", 20)
GGUF_XGEMV("gguf_xgemv_iq3_s", 21)
GGUF_XGEMV("gguf_xgemv_iq2_s", 22)
GGUF_XGEMV("gguf_xgemv_iq4_xs", 23)
GGUF_XGEMV("gguf_xgemv_bf16", 30)
GGUF_XGEMV("gguf_xgemv_mxfp4", 39)

// The pass's Engram rows as stored in per_layer_token_embd ([rows][ncol] rows of hd values, rb bytes each) to fp32
// [rows][ncol * hd]. Grid (ncol * hd / 32 pieces, rows).
struct Ds4GERowsP {
  int rows, ncol, hd, rb;
};
template <int T>
kernel void gguf_engram_rows(device const uchar* R [[buffer(0)]], device float* E [[buffer(1)]],
                             constant Ds4GERowsP& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int j = int(g.x), m = int(g.y);
  const int pr = p.hd / 32;
  if (j >= p.ncol * pr || m >= p.rows) return;
  const int col = j / pr, c = j % pr;
  float w[32];
  gguf_piece<T>(R + (ulong(m) * ulong(p.ncol) + ulong(col)) * ulong(p.rb), c, w);
  device float* o = E + ulong(m) * ulong(p.ncol * p.hd) + ulong(col * p.hd + c * 32);
  for (int k = 0; k < 32; ++k) o[k] = w[k];
}
#define GGUF_EROWS(NAME, T) \
  template [[host_name(NAME)]] kernel void gguf_engram_rows<T>(device const uchar*, device float*, constant Ds4GERowsP&, uint2);
GGUF_EROWS("gguf_engram_rows_q8_0", 8)
GGUF_EROWS("gguf_engram_rows_q4_k", 12)
GGUF_EROWS("gguf_engram_rows_q5_k", 13)
GGUF_EROWS("gguf_engram_rows_q6_k", 14)
GGUF_EROWS("gguf_engram_rows_iq4_nl", 20)
GGUF_EROWS("gguf_engram_rows_iq4_xs", 23)
GGUF_EROWS("gguf_engram_rows_bf16", 30)
GGUF_EROWS("gguf_engram_rows_f16", 1)
GGUF_EROWS("gguf_engram_rows_f32", 0)
GGUF_EROWS("gguf_engram_rows_mxfp4", 39)

// ---------------------------------------------------------------------------
// Prefill GEMMs over GGUF blocks (many rows): ds4_gemm_f8's 64 x 64 tiles, fp32 accumulation, operands fp32 (the
// weights as decoded, exact: the GEMVs' results to the summation order) or, the "h" kernels, half (llama.cpp's
// mul_mm numerics). Per K step of 32 each of 64 threads decodes one weight row's piece
// (gguf_piece), the other 64 load the activations; the output tile reuses the operands' threadgroup memory.
// The half ones are the default (fp32 simdgroup products ran at a sixth of their speed on the M4 Max).
// Dense: Y[m][n] (=|+=) sum_k W[n][k] X[m][xoff + k], grid (N / 64, ceil(M / 64)), 128 threads.
template <typename TT>
static inline void gguf_mma(threadgroup TT* As, threadgroup TT* Bs, thread simdgroup_float8x8* acc, int sm, int sn,
                            int FM, int FN) {
  for (int kk = 0; kk < kGK; kk += 8) {
    simdgroup_matrix<TT, 8, 8> fa[4], fb[4];
    for (int i = 0; i < FM; ++i) simdgroup_load(fa[i], As + (sm + 8 * i) * kGKP + kk, kGKP);
    for (int j = 0; j < FN; ++j) simdgroup_load(fb[j], Bs + (sn + 8 * j) * kGKP + kk, kGKP, ulong2(0, 0), true);
    for (int i = 0; i < FM; ++i)
      for (int j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i * FN + j], fa[i], fb[j], acc[i * FN + j]);
  }
}
template <int T, typename TT>
kernel void gguf_gemm(device const uchar* W [[buffer(0)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]],
                      constant Ds4GemmP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[2 * kGT * kGKP];  // A | B tiles, then the output tile (fp32 or half operands)
  threadgroup TT* As = (threadgroup TT*)smem;
  threadgroup TT* Bs = As + kGT * kGKP;
  threadgroup float* Cs = smem;
  const int n0 = int(tg.x) * kGT, m0 = int(tg.y) * kGT;
  const int xoff = p.grp ? (n0 / p.grp) * p.gstr : 0;
  simdgroup_float8x8 acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const ulong rb = gguf_row_bytes<T>(p.K);
  const bool loads_w = tid < 64;
  const int r = int(tid) % 64;  // weight row (tid < 64) or activation row (tid >= 64)
  const bool arow = m0 + r < p.M;
  device const float* xa = X + ulong(min(m0 + r, p.M - 1)) * ulong(p.xs) + ulong(xoff);
  device const uchar* wrow = W + ulong(n0 + r) * rb;
  float w[32];
  for (int k0 = 0; k0 < p.K; k0 += kGK) {
    if (loads_w) {
      gguf_piece<T>(wrow, k0 / 32, w);
      for (int j = 0; j < 32; ++j) Bs[r * kGKP + j] = TT(w[j]);
    } else {
      for (int j = 0; j < 32; j += 4) {
        const float4 v = arow ? *(device const float4*)(xa + k0 + j) : float4(0.0f);
        As[r * kGKP + j] = TT(v.x);
        As[r * kGKP + j + 1] = TT(v.y);
        As[r * kGKP + j + 2] = TT(v.z);
        As[r * kGKP + j + 3] = TT(v.w);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gguf_mma(As, Bs, acc, int(sg / 2) * 32, int(sg % 2) * 32, 4, 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ds4_gemm_store(Cs, acc, sg, tid, Y, p.ys, m0, min(kGT, p.M - m0), n0, p.accum);
}
#define GGUF_GEMM(NAME, T)                                                                                               \
  template [[host_name(NAME)]] kernel void gguf_gemm<T, float>(device const uchar*, device const float*, device float*,  \
                                                               constant Ds4GemmP&, uint2, uint, uint);                \
  template [[host_name("h" NAME)]] kernel void gguf_gemm<T, half>(device const uchar*, device const float*, device float*, \
                                                                  constant Ds4GemmP&, uint2, uint, uint);
GGUF_GEMM("gguf_gemm_q8_0", 8)
GGUF_GEMM("gguf_gemm_q4_k", 12)
GGUF_GEMM("gguf_gemm_q5_k", 13)
GGUF_GEMM("gguf_gemm_q6_k", 14)
GGUF_GEMM("gguf_gemm_iq3_xxs", 18)
GGUF_GEMM("gguf_gemm_iq4_nl", 20)
GGUF_GEMM("gguf_gemm_iq3_s", 21)
GGUF_GEMM("gguf_gemm_iq2_s", 22)
GGUF_GEMM("gguf_gemm_iq4_xs", 23)
GGUF_GEMM("gguf_gemm_bf16", 30)
GGUF_GEMM("gguf_gemm_f16", 1)
GGUF_GEMM("gguf_gemm_mxfp4", 39)

// Routed experts over tiles of BM rows of a group (moe_experts_plan's tile lists, as ds4_xgemm): one matrix of the
// slot (woff), Y[a][yoff + n]; mode 0: X rows xrow[a], mode 1: X row a. Grid (N / 64, tiles), 128 threads.
template <int T, int BM, typename TT>
kernel void gguf_xgemm(device const uchar* P0 [[buffer(0)]], device const uchar* P1 [[buffer(1)]],
                       device const uchar* P2 [[buffer(2)]], device const Ds4XGroup* G [[buffer(3)]],
                       device const float* X [[buffer(4)]], device float* Y [[buffer(5)]],
                       device const int* xrow [[buffer(6)]], constant Ds4GXP& p [[buffer(7)]],
                       device const Ds4XTile* tiles [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int SGM = BM == 64 ? 2 : 1, SGN = 4 / SGM;
  constexpr int RM = BM / SGM, CN = kGT / SGN, FM = RM / 8, FN = CN / 8;
  threadgroup float smem[(BM * kGKP + kGT * kGKP) > BM * kGT ? (BM * kGKP + kGT * kGKP) : BM * kGT];
  threadgroup TT* As = (threadgroup TT*)smem;
  threadgroup TT* Bs = As + BM * kGKP;
  threadgroup float* Cs = smem;
  const Ds4XTile t = tiles[tg.y];
  const Ds4XGroup g = G[t.g];
  device const uchar* base = (g.part == 0 ? P0 : g.part == 1 ? P1 : P2) + g.off + p.woff;
  const int n0 = int(tg.x) * kGT;
  simdgroup_float8x8 acc[FM * FN];
  for (int i = 0; i < FM * FN; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const int rows = min(BM, g.n - t.r0);
  const ulong rb = gguf_row_bytes<T>(p.K);
  const bool loads_w = tid < 64;
  const int r = int(tid) % 64;
  // activations: BM rows x 32 per K step over the 64 non-weight threads
  constexpr int APT = BM * kGK / 64;  // floats per thread (32, 16 or 8)
  const int ar = r / (kGK / APT), ac = (r % (kGK / APT)) * APT;
  const bool arow = ar < rows;
  const int a = g.a0 + t.r0 + min(ar, rows - 1);
  device const float* xa = X + ulong(p.mode == 0 ? xrow[a] : a) * ulong(p.xs) + ulong(ac);
  device const uchar* wrow = base + ulong(n0 + r) * rb;
  const int sm = int(sg / SGN) * RM, sn = int(sg % SGN) * CN;
  float w[32];
  for (int k0 = 0; k0 < p.K; k0 += kGK) {
    if (loads_w) {
      gguf_piece<T>(wrow, k0 / 32, w);
      for (int j = 0; j < 32; ++j) Bs[r * kGKP + j] = TT(w[j]);
    } else {
      for (int j = 0; j < APT; j += 4) {
        const float4 v = arow ? *(device const float4*)(xa + k0 + j) : float4(0.0f);
        As[ar * kGKP + ac + j] = TT(v.x);
        As[ar * kGKP + ac + j + 1] = TT(v.y);
        As[ar * kGKP + ac + j + 2] = TT(v.z);
        As[ar * kGKP + ac + j + 3] = TT(v.w);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gguf_mma(As, Bs, acc, sm, sn, FM, FN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < FM; ++i)
    for (int j = 0; j < FN; ++j) simdgroup_store(acc[i * FN + j], Cs + (sm + 8 * i) * kGT + sn + 8 * j, kGT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(tid); e < BM * kGT; e += 128) {
    const int rr = e / kGT, c = e % kGT;
    if (rr < rows) Y[ulong(g.a0 + t.r0 + rr) * ulong(p.ys) + ulong(p.yoff + n0 + c)] = Cs[e];
  }
}
#define GGUF_XGEMM1(NAME, T, BM, TT)                                                                                  \
  template [[host_name(NAME)]] kernel void gguf_xgemm<T, BM, TT>(device const uchar*, device const uchar*, device const uchar*, \
      device const Ds4XGroup*, device const float*, device float*, device const int*, constant Ds4GXP&, device const Ds4XTile*,   \
      uint2, uint, uint);
#define GGUF_XGEMM(NAME, T)                                                                                            \
  GGUF_XGEMM1(NAME "_64", T, 64, float) GGUF_XGEMM1(NAME "_32", T, 32, float) GGUF_XGEMM1(NAME "_16", T, 16, float)    \
  GGUF_XGEMM1("h" NAME "_64", T, 64, half) GGUF_XGEMM1("h" NAME "_32", T, 32, half) GGUF_XGEMM1("h" NAME "_16", T, 16, half)
GGUF_XGEMM("gguf_xgemm_q8_0", 8)
GGUF_XGEMM("gguf_xgemm_q4_k", 12)
GGUF_XGEMM("gguf_xgemm_q5_k", 13)
GGUF_XGEMM("gguf_xgemm_q6_k", 14)
GGUF_XGEMM("gguf_xgemm_iq2_xs", 17)
GGUF_XGEMM("gguf_xgemm_iq3_xxs", 18)
GGUF_XGEMM("gguf_xgemm_iq4_nl", 20)
GGUF_XGEMM("gguf_xgemm_iq3_s", 21)
GGUF_XGEMM("gguf_xgemm_iq2_s", 22)
GGUF_XGEMM("gguf_xgemm_iq4_xs", 23)
GGUF_XGEMM("gguf_xgemm_mxfp4", 39)
