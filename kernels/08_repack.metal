// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Load-time repacking: quantized and fp16 weights into the GEMM / GEMV kernels' layouts (10_gemm.metal),
// scales and codebooks. These kernels also compile alone, before the rest (00_common + this file), so a
// model's weights repack while the full library still compiles (Runtime::init).

kernel void repack_weights(
    device const uint* W [[buffer(0)]],
    device uint* Wr [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  // one thread per output uint4 pair (lane) of a (block, group)
  const int KG = K / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;  // block * KG + g
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  const int KW = K / 8;
  uint out[8];
  UNROLL for (int j = 0; j < 4; ++j) {
    const int n0 = nb * 32 + j * 8 + fn;
    uint rw[2][8];
    UNROLL for (int r = 0; r < 2; ++r) {
      const int n = n0 + r;
      UNROLL for (int jj = 0; jj < 8; ++jj)
        rw[r][jj] = n < N ? W[ulong(n) * KW + g * 8 + jj] : 0u;
    }
    UNROLL for (int w = 0; w < 2; ++w) {
      uint word = 0;
      UNROLL for (int i = 0; i < 8; ++i) {
        const int jj = 4 * w + (i % 4);
        const uint nib = (rw[i >= 4 ? 1 : 0][jj] >> (4 * fm)) & 0xFu;
        word |= nib << (4 * i);
      }
      out[j * 2 + w] = word;
    }
  }
  device uint4* dst = (device uint4*)(Wr) + (ulong(bg) * 32 + lane) * 2;
  dst[0] = uint4(out[0], out[1], out[2], out[3]);
  dst[1] = uint4(out[4], out[5], out[6], out[7]);
}

// 2-bit codes (MLX packing: 16 per uint32, code k at bits 2 * (k % 16)) ->
// Wr2[N/32][K/64][lane][4 words]. Word j holds fragment column pair j:
// bits 2 * jj of the low half are row n at k-step jj, of the high half row
// n + 1, so masking 0x00030003 after a shift of 2 * jj yields the half2
// exponent-bias pair.
kernel void repack_weights2(
    device const uint* W [[buffer(0)]],
    device uint* Wr [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = K / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  const int KW = K / 16;
  uint out[4];
  UNROLL for (int j = 0; j < 4; ++j) {
    uint word = 0;
    UNROLL for (int r = 0; r < 2; ++r) {
      const int n = nb * 32 + j * 8 + fn + r;
      UNROLL for (int jj = 0; jj < 8; ++jj) {
        const int k = g * 64 + jj * 8 + fm;
        const uint code = n < N ? (W[ulong(n) * KW + k / 16] >> (2 * (k % 16))) & 3u : 0u;
        word |= code << (16 * r + 2 * jj);
      }
    }
    out[j] = word;
  }
  ((device uint4*)Wr)[ulong(bg) * 32 + lane] = uint4(out[0], out[1], out[2], out[3]);
}

// Repacked 6-bit codes (nibble plane Wr + 2-bit plane Wh, repack_planes) ->
// the 8-bit fragment layout of repack_weights8, same codes: prefill
// GEMMs unpack bytes with fewer ALU ops. One thread per (block, K step, lane).
kernel void widen6_8(
    device const uint4* Wr [[buffer(0)]],
    device const uint4* Wh [[buffer(1)]],
    device uint4* W8 [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = K / 64;
  const ulong bg = gid / 32;
  if (int(bg / ulong(KG)) >= (N + 31) / 32) return;
  const uint4 l0 = Wr[ulong(gid) * 2], l1 = Wr[ulong(gid) * 2 + 1], h4 = Wh[gid];
  const uint lo[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const uint hi[4] = {h4.x, h4.y, h4.z, h4.w};
  uint out[16];
  UNROLL for (int j = 0; j < 4; ++j) {
    UNROLL for (int q = 0; q < 4; ++q) {
      uint word = 0;
      UNROLL for (int t = 0; t < 2; ++t) {
        const int jj = 2 * q + t;
        const uint nib = lo[j * 2 + jj / 4] >> (4 * (jj % 4));
        const uint h = hi[j] >> (2 * jj);
        const uint a = (nib & 0xFu) | ((h & 3u) << 4);              // column n0
        const uint b = ((nib >> 16) & 0xFu) | (((h >> 16) & 3u) << 4);  // column n0 + 1
        word |= (a << (8 * t)) | (b << (16 + 8 * t));
      }
      out[j * 4 + q] = word;
    }
  }
  UNROLL for (int i = 0; i < 4; ++i) W8[ulong(gid) * 4 + i] = uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

// MLX packed rows (little-endian bit stream of `bits`-wide codes, bits <= 8)
// -> one byte per code, [N, K].
kernel void unpack_bits(
    device const uchar* W [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    constant int& K [[buffer(2)]],
    constant int& bits [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int k = gid.x;
  const int n = gid.y;
  if (k >= K) return;
  const ulong row_bytes = ulong(K) * bits / 8;
  const uint bit = uint(k) * bits;
  device const uchar* src = W + ulong(n) * row_bytes + (bit >> 3);
  uint v = uint(src[0]);
  if ((bit & 7) + bits > 8) v |= uint(src[1]) << 8;
  out[ulong(n) * K + k] = uchar((v >> (bit & 7)) & ((1u << bits) - 1));
}

// 8-bit codes [N, K] (bytes) -> Wr8[N/32][K/64][lane][16 words]. Word
// (j * 4 + p) packs rows n, n+1 of fragment column j at k-steps 2p and 2p+1:
// bytes (n, 2p) (n, 2p+1) (n+1, 2p) (n+1, 2p+1), so masking 0x00FF00FF after a
// shift of 0 or 8 yields the half2 exponent-bias pair for one k-step.
kernel void repack_weights8(
    device const uchar* W [[buffer(0)]],
    device uint* Wr [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = K / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  uint out[16];
  UNROLL for (int j = 0; j < 4; ++j) {
    const int n0 = nb * 32 + j * 8 + fn;
    UNROLL for (int q = 0; q < 4; ++q) {
      const int k0 = g * 64 + (2 * q) * 8 + fm;
      const int k1 = k0 + 8;
      const uint a0 = n0 < N ? uint(W[ulong(n0) * K + k0]) : 0u;
      const uint a1 = n0 < N ? uint(W[ulong(n0) * K + k1]) : 0u;
      const uint b0 = n0 + 1 < N ? uint(W[ulong(n0 + 1) * K + k0]) : 0u;
      const uint b1 = n0 + 1 < N ? uint(W[ulong(n0 + 1) * K + k1]) : 0u;
      out[j * 4 + q] = a0 | (a1 << 8) | (b0 << 16) | (b1 << 24);
    }
  }
  device uint4* dst = (device uint4*)(Wr) + (ulong(bg) * 32 + lane) * 4;
  UNROLL for (int i = 0; i < 4; ++i) dst[i] = uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

// Per-group scales/biases [N, K/G] (bf16 from MLX, or half) -> SB[K/G][Np/2]
// half4 (s_n, s_n+1, b_n, b_n+1).
static inline float scale_at(device const ushort* S, ulong i, int half_src) {
  return half_src ? float(as_type<half>(S[i])) : bf2f(S[i]);
}

// Byte codes [N, K] of 5- or 6-bit values -> a nibble plane in the 4-bit
// fragment layout (Wr, 8 words per lane and K group) plus a high-bit plane
// (Wh): 6-bit, word j = 2 bits per k-step (rows n at 2jj, n+1 at 16+2jj);
// 5-bit, word j/2 = 1 bit per k-step (rows n at jj + 8(j%2), n+1 at +16).
static inline uint byte_code(device const uchar* W, int N, int K, int n, int k) {
  return n < N ? uint(W[ulong(n) * K + k]) : 0u;
}

kernel void repack_planes(
    device const uchar* W [[buffer(0)]],
    device uint* Wr [[buffer(1)]],
    device uint* Wh [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    constant int& bits [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = K / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  uint lo[8];
  uint hi[4] = {0u, 0u, 0u, 0u};
  UNROLL for (int j = 0; j < 4; ++j) {
    const int n0 = nb * 32 + j * 8 + fn;
    UNROLL for (int w = 0; w < 2; ++w) {
      uint word = 0;
      UNROLL for (int i = 0; i < 8; ++i) {
        const int jj = 4 * w + (i % 4);
        word |= (byte_code(W, N, K, n0 + (i >= 4 ? 1 : 0), g * 64 + jj * 8 + fm) & 0xFu) << (4 * i);
      }
      lo[j * 2 + w] = word;
    }
    UNROLL for (int jj = 0; jj < 8; ++jj) {
      const int k = g * 64 + jj * 8 + fm;
      const uint a = byte_code(W, N, K, n0, k) >> 4, b = byte_code(W, N, K, n0 + 1, k) >> 4;
      if (bits == 6) {
        hi[j] |= ((a & 3u) << (2 * jj)) | ((b & 3u) << (16 + 2 * jj));
      } else {
        const int sh = jj + 8 * (j % 2);
        hi[j / 2] |= ((a & 1u) << sh) | ((b & 1u) << (16 + sh));
      }
    }
  }
  device uint4* dst = (device uint4*)(Wr) + (ulong(bg) * 32 + lane) * 2;
  dst[0] = uint4(lo[0], lo[1], lo[2], lo[3]);
  dst[1] = uint4(lo[4], lo[5], lo[6], lo[7]);
  if (bits == 6) ((device uint4*)Wh)[ulong(bg) * 32 + lane] = uint4(hi[0], hi[1], hi[2], hi[3]);
  else ((device uint2*)Wh)[ulong(bg) * 32 + lane] = uint2(hi[0], hi[1]);
}

// Byte codes [N, K] of 3-bit values (EQ3) -> the 2-bit fragment layout of
// repack_weights2 for the low two bits (Wr, one uint4 per lane and K step:
// word j = column pair j, row n at bits 2 jj, n + 1 at 16 + 2 jj) plus
// 5-bit's 1-bit high plane for bit 2 (Wh, one uint2: word j / 2, row n at
// bit jj + 8 (j % 2), n + 1 at 16 + that). 24 bytes per lane and K step.
kernel void repack_planes3(
    device const uchar* W [[buffer(0)]],
    device uint* Wr [[buffer(1)]],
    device uint* Wh [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = K / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  uint lo[4] = {0u, 0u, 0u, 0u};
  uint hi[2] = {0u, 0u};
  UNROLL for (int j = 0; j < 4; ++j) {
    const int n0 = nb * 32 + j * 8 + fn;
    UNROLL for (int jj = 0; jj < 8; ++jj) {
      const int k = g * 64 + jj * 8 + fm;
      const uint a = byte_code(W, N, K, n0, k), b = byte_code(W, N, K, n0 + 1, k);
      lo[j] |= ((a & 3u) << (2 * jj)) | ((b & 3u) << (16 + 2 * jj));
      const int sh = jj + 8 * (j % 2);
      hi[j / 2] |= (((a >> 2) & 1u) << sh) | (((b >> 2) & 1u) << (16 + sh));
    }
  }
  ((device uint4*)Wr)[ulong(bg) * 32 + lane] = uint4(lo[0], lo[1], lo[2], lo[3]);
  ((device uint2*)Wh)[ulong(bg) * 32 + lane] = uint2(hi[0], hi[1]);
}

kernel void repack_scales(
    device const ushort* S [[buffer(0)]],
    device const ushort* Z [[buffer(1)]],
    device half4* SB [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    constant int& G [[buffer(5)]],
    constant int& half_src [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int pair = gid.x;  // n / 2
  const int g = gid.y;
  const int KG = K / G;
  const int Np = (N + 31) / 32 * 32;
  if (pair * 2 >= Np || g >= KG) return;
  const int n = pair * 2;
  half4 v = half4(0);
  if (n < N) {
    v.x = half(scale_at(S, ulong(n) * KG + g, half_src));
    v.z = half(scale_at(Z, ulong(n) * KG + g, half_src));
  }
  if (n + 1 < N) {
    v.y = half(scale_at(S, ulong(n + 1) * KG + g, half_src));
    v.w = half(scale_at(Z, ulong(n + 1) * KG + g, half_src));
  }
  SB[ulong(g) * (Np / 2) + pair] = v;
}

// Native GGUF Q8_0 scales: fp16 S [N][K/32] -> half2 per 32 codes and pair.
kernel void repack_q8_scales(
    device const half* S [[buffer(0)]],
    device half2* SB [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& K [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int pair = gid.x;
  const int g = gid.y;
  const int Np = (N + 31) / 32 * 32;
  if (pair * 2 >= Np || g >= K / 32) return;
  const int n = pair * 2;
  const half a = n < N ? S[ulong(n) * (K / 32) + g] : half(0);
  const half b = n + 1 < N ? S[ulong(n + 1) * (K / 32) + g] : half(0);
  SB[ulong(g) * (Np / 2) + pair] = half2(a, b);
}

// Native GGUF Q4_K/Q5_K scales: (scale, min) bytes S [N][K/32][2] and fp16
// (d, dmin) D [N][K/256][2] -> per K step and column pair a uint2 (x: scales,
// y: mins; byte = 2 * group + column), then half4 (d0, d1, dmin0, dmin1) per 256.
kernel void repack_kq_scales(
    device const uchar* S [[buffer(0)]],
    device const half* D [[buffer(1)]],
    device uint2* SC [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int pair = gid.x;
  const int g = gid.y;
  const int KG = K / 64;
  const int Np = (N + 31) / 32 * 32;
  if (pair * 2 >= Np || g >= KG) return;
  const int n = pair * 2;
  uint sc = 0u, mn = 0u;
  for (int gi = 0; gi < 2; ++gi)
    for (int c = 0; c < 2; ++c) {
      const int col = n + c;
      if (col >= N) continue;
      device const uchar* sm = S + (ulong(col) * (K / 32) + g * 2 + gi) * 2;
      sc |= uint(sm[0]) << (16 * gi + 8 * c);
      mn |= uint(sm[1]) << (16 * gi + 8 * c);
    }
  SC[ulong(g) * (Np / 2) + pair] = uint2(sc, mn);
  if (g % 4 == 0) {
    device half4* DD = (device half4*)(SC + ulong(KG) * (Np / 2));
    half4 v = half4(0);
    if (n < N) v.x = D[(ulong(n) * (K / 256) + g / 4) * 2], v.z = D[(ulong(n) * (K / 256) + g / 4) * 2 + 1];
    if (n + 1 < N)
      v.y = D[(ulong(n + 1) * (K / 256) + g / 4) * 2], v.w = D[(ulong(n + 1) * (K / 256) + g / 4) * 2 + 1];
    DD[ulong(g / 4) * (Np / 2) + pair] = v;
  }
}

// Native GGUF Q6_K scales: int8 sub-scales S [N][K/16] and fp16 super-scales
// D [N][K/256] -> per K step and column pair a uint2 of 4 x 2 sub-scales
// (group-major, byte = 2 * group + column), then half2 super-scales per 256.
kernel void repack_q6k_scales(
    device const char* S [[buffer(0)]],
    device const half* D [[buffer(1)]],
    device uint2* SC [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int pair = gid.x;
  const int g = gid.y;
  const int KG = K / 64;
  const int Np = (N + 31) / 32 * 32;
  if (pair * 2 >= Np || g >= KG) return;
  const int n = pair * 2;
  uint lo = 0u, hi = 0u;
  for (int gi = 0; gi < 4; ++gi)
    for (int c = 0; c < 2; ++c) {
      const int col = n + c;
      const uint b = col < N ? uint(uchar(S[ulong(col) * (K / 16) + g * 4 + gi])) : 0u;
      const int sh = 16 * (gi % 2) + 8 * c;
      if (gi < 2) lo |= b << sh;
      else hi |= b << sh;
    }
  SC[ulong(g) * (Np / 2) + pair] = uint2(lo, hi);
  if (g % 4 == 0) {
    device half2* DD = (device half2*)(SC + ulong(KG) * (Np / 2));
    const half d0 = n < N ? D[ulong(n) * (K / 256) + g / 4] : half(0);
    const half d1 = n + 1 < N ? D[ulong(n + 1) * (K / 256) + g / 4] : half(0);
    DD[ulong(g / 4) * (Np / 2) + pair] = half2(d0, d1);
  }
}

// EQ scales: int8 sub-scales S [N][K/16] (index 4 g + t: K step g, lane
// sub-block t) and fp16 super-scales D [N][ceil(K/256)] -> per column block and K
// step [sub-block][16 pair slots] char2, then per column block and 256-wide
// super-block [16 pair slots] half2, slots in lane order (eq_lane_scales).
kernel void repack_eq_scales(
    device const char* S [[buffer(0)]],
    device const half* D [[buffer(1)]],
    device uint2* SC [[buffer(2)]],
    constant int& N [[buffer(3)]],
    constant int& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int pair = gid.x;
  const int g = gid.y;
  const int KG = K / 64;
  const int Np = (N + 31) / 32 * 32;
  if (pair * 2 >= Np || g >= KG) return;
  const int n = pair * 2;
  const ulong blk = ulong(pair / 16), pr = ulong(pair % 16);
  const ulong slot = (pr & 3) * 4 + (pr >> 2);
  device uchar* sc = (device uchar*)SC;
  for (int t = 0; t < 4; ++t)
    for (int c = 0; c < 2; ++c) {
      const int col = n + c;
      sc[(((blk * KG + g) * 4 + t) * 16 + slot) * 2 + c] = col < N ? uchar(S[ulong(col) * (K / 16) + g * 4 + t]) : uchar(0);
    }
  if (g % 4 == 0) {  // (K not a multiple of 256: the last super-block is partial)
    const int KB = (KG + 3) / 4;
    device half2* DD = (device half2*)(SC + ulong(KG) * (Np / 2));
    const half d0 = n < N ? D[ulong(n) * KB + g / 4] : half(0);
    const half d1 = n + 1 < N ? D[ulong(n + 1) * KB + g / 4] : half(0);
    DD[(blk * KB + g / 4) * 16 + slot] = half2(d0, d1);
  }
}

// Dense fp16 weights [N, K] -> Hr[N/32][K/64][lane][jj][j] half2 pairs
// (rows n, n+1 of fragment column j at k-step jj), zero-padded to 32 x 64.
kernel void repack_f16(
    device const half* W [[buffer(0)]],
    device uint4* Hr [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& K [[buffer(3)]],
    constant int& Kp [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const int KG = Kp / 64;
  const int lane = gid % 32;
  const int bg = gid / 32;
  const int nb = bg / KG;
  const int g = bg % KG;
  if (nb >= (N + 31) / 32) return;
  const int qid = lane / 4;
  const int fm = (qid & 4) + ((lane / 2) % 4);
  const int fn = (qid & 2) * 2 + (lane % 2) * 2;
  device uint4* dst = Hr + (ulong(bg) * 32 + lane) * 8;
  UNROLL for (int jj = 0; jj < 8; ++jj) {
    const int k = g * 64 + jj * 8 + fm;
    uint w[4];
    UNROLL for (int j = 0; j < 4; ++j) {
      const int n = nb * 32 + j * 8 + fn;
      const half a = (n < N && k < K) ? W[ulong(n) * K + k] : half(0);
      const half b = (n + 1 < N && k < K) ? W[ulong(n + 1) * K + k] : half(0);
      w[j] = as_type<uint>(half2(a, b));
    }
    dst[jj] = uint4(w[0], w[1], w[2], w[3]);
  }
}

// dst[i] = src[i] (EQ4 codebooks into the tail of a scale buffer).
kernel void copy_words(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  if (i < n) dst[i] = src[i];
}
