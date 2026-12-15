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
