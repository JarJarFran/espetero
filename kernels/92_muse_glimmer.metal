// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 (`muse_glimmer`; src/model/impl/gemma.h with muse set,
// docs/muse_glimmer.md): Gemma 4's layer loop with 128-dim heads in both
// layer kinds. Attention inputs: a weightless per-head RMSNorm of q and k,
// q times qk_scale_factor / sqrt(HD), RoPE (rotate-half pairs (d, d + HD/2)
// over the whole head) in the sliding layers only (the global ones are NoPE);
// the attention output times sigmoid(gate_proj(x)), one gate per column;
// centred RMSNorms around attention and the MLP (1 + w folded at load), the
// post-norms with their own epsilon; embeddings through a weightless
// RMSNorm; logits times output_multiplier, then the tanh soft cap. The
// attention runs on Gemma 4's forest kernels (80_gemma.metal) at 128-dim
// heads (82_qwen3_omni.metal, 89_minicpm5.metal). Semantics as in
// transformers' models/muse_glimmer (Apache 2.0, THIRD_PARTY_NOTICES.md).
// ---------------------------------------------------------------------------

// Attention inputs. One simdgroup per (row, head): heads [0, H) queries,
// [H, H + Hkv) keys, [H + Hkv, H + 2 Hkv) values (copied as they are).
// q, k: x * pow(mean(x^2) + eps, -0.5), then (rope != 0) rotated at pos.x,
// q times qscale. fp16 Q / K / V batch rows.
struct MgPrepParams {
  int H;
  int Hkv;
  int ld;     // projection row stride (floats): [q | k | v | gate]
  int k_off;  // column of the keys
  int v_off;  // column of the values
  int q_ld;   // Q row stride (H * HD)
  int kv_ld;  // K / V row stride (Hkv * HD)
  float eps;
  float qscale;
  int rope;
};

template <int HD>
kernel void mg_attn_prep(
    device const float* X [[buffer(0)]],
    device const int4* pos [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device half* Q [[buffer(3)]],
    device half* Kb [[buffer(4)]],
    device half* Vb [[buffer(5)]],
    constant MgPrepParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NPT = HD / 32;  // consecutive elements per lane: lanes 0-15 hold the first half
  const int head = int(tgpig.x) * 4 + int(sg);
  const ulong row = tgpig.y;
  if (head >= p.H + 2 * p.Hkv) return;
  const int kind = head < p.H ? 0 : (head < p.H + p.Hkv ? 1 : 2);  // q, k, v
  const int h = kind == 0 ? head : (kind == 1 ? head - p.H : head - p.H - p.Hkv);
  device const float* src = X + row * p.ld + (kind == 0 ? 0 : (kind == 1 ? p.k_off : p.v_off)) + h * HD + lane * NPT;
  if (kind == 2) {
    device half* vo = Vb + row * p.kv_ld + h * HD + lane * NPT;
    UNROLL for (int i = 0; i < NPT; ++i) vo[i] = half(src[i]);
    return;
  }
  float x[NPT];
  float ss = 0.0f;
  UNROLL for (int i = 0; i < NPT; ++i) {
    x[i] = src[i];
    ss += x[i] * x[i];
  }
  ss = simd_sum(ss);
  const float inv = rsqrt(ss / float(HD) + p.eps) * (kind == 0 ? p.qscale : 1.0f);
  UNROLL for (int i = 0; i < NPT; ++i) x[i] *= inv;
  if (p.rope) {
    const float position = float(pos[row].x);
    UNROLL for (int i = 0; i < NPT; ++i) {
      const int d = (lane & 15) * NPT + i;
      const float partner = simd_shuffle_xor(x[i], ushort(16));
      const float ang = position * inv_freq[d];
      const float c = precise::cos(ang), sn = precise::sin(ang);
      x[i] = lane < 16 ? x[i] * c - partner * sn : x[i] * c + partner * sn;
    }
  }
  device half* o = (kind == 0 ? Q + row * p.q_ld : Kb + row * p.kv_ld) + h * HD + lane * NPT;
  UNROLL for (int i = 0; i < NPT; ++i) o[i] = half(x[i]);
}

template [[host_name("mg_attn_prep128")]] kernel void mg_attn_prep<128>(
    device const float*, device const int4*, device const float*, device half*, device half*, device half*,
    constant MgPrepParams&, uint2, uint, uint);

// O[row][i] *= sigmoid(X[row][g_off + i]): the gate_proj rows after q, k, v
// in the layer's projection. Grid (width / 4, rows).
struct MgGateParams {
  int width;  // H * HD (O's row stride)
  int ld;     // projection row stride (floats)
  int g_off;  // column of the gates
};

kernel void mg_gate(
    device half* O [[buffer(0)]],
    device const float* X [[buffer(1)]],
    constant MgGateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x) * 4;
  if (i >= p.width) return;
  const ulong row = gid.y;
  const float4 g = *((device const float4*)(X + row * p.ld + p.g_off + i));
  device half4* o = (device half4*)(O + row * p.width + i);
  *o = half4(float4(*o) / (1.0f + exp(-g)));
}

// A residual update (one threadgroup per row; T: the projection's fp32 rows):
// h += rmsnorm(T, eps_t) * w_post, then (nout) y = rmsnorm(h, eps) * w_next,
// the input of the MLP (after attention) or of the next layer (after the MLP).
// The weights hold 1 + w (centred norms).
struct MgNormParams {
  int D;
  float eps_t;  // the post-norm's (post_norm_eps)
  float eps;    // the next norm's (rms_norm_eps)
  int nout;
};

kernel void mg_post_norm(
    device const float* T [[buffer(0)]],
    device float* H [[buffer(1)]],
    device const float* w_post [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant MgNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const int D4 = p.D / 4;
  device const float4* t = (device const float4*)(T + ulong(row) * p.D);
  device float4* h = (device float4*)(H + ulong(row) * p.D);
  device const float4* wp = (device const float4*)w_post;
  float ss = 0.0f;
  for (int i = int(tid); i < D4; i += int(ntg)) ss += dot(t[i], t[i]);
  const float it = rsqrt(g4_tg_sum(ss, part, sg, lane, ntg) / float(p.D) + p.eps_t);
  float sh = 0.0f;
  for (int i = int(tid); i < D4; i += int(ntg)) {
    const float4 x = h[i] + t[i] * it * wp[i];
    h[i] = x;
    sh += dot(x, x);
  }
  if (p.nout == 0) return;
  const float ih = rsqrt(g4_tg_sum(sh, part, sg, lane, ntg) / float(p.D) + p.eps);
  device const float4* wn = (device const float4*)w_next;
  device half4* yo = (device half4*)(y + ulong(row) * p.D);
  for (int i = int(tid); i < D4; i += int(ntg)) yo[i] = half4(h[i] * ih * wn[i]);
}

// The embedding's weightless RMSNorm, in place over fp32 rows of D (one
// threadgroup per row): x * pow(mean(x^2) + eps, -0.5).
kernel void mg_norm_rows(
    device float* X [[buffer(0)]],
    constant int& D [[buffer(1)]],
    constant float& eps [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const int D4 = D / 4;
  device float4* x = (device float4*)(X + ulong(row) * D);
  float ss = 0.0f;
  for (int i = int(tid); i < D4; i += int(ntg)) ss += dot(x[i], x[i]);
  const float inv = rsqrt(g4_tg_sum(ss, part, sg, lane, ntg) / float(D) + eps);
  for (int i = int(tid); i < D4; i += int(ntg)) x[i] *= inv;
}

// Logits: cap * tanh(x * mult / cap) (output_multiplier, then the soft cap).
kernel void mg_softcap_rows(
    device float4* X [[buffer(0)]],
    constant float& cap [[buffer(1)]],
    constant float& mult [[buffer(2)]],
    constant uint& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < n4) X[gid] = cap * precise::tanh(X[gid] * (mult / cap));
}

// The vision tower's ln_pre: LayerNorm (weight and bias) of the embedded patch
// rows, fp32 in place (the residual stream starts from it). One threadgroup
// per row; each thread rewrites only the elements it read.
kernel void mg_vit_ln_pre(
    device float* X [[buffer(0)]],
    device const float* Wt [[buffer(1)]],
    device const float* Bs [[buffer(2)]],
    constant int& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float partial[32];
  device float4* x = (device float4*)(X + ulong(row) * D);
  const int D4 = D / 4;
  const int nsg = (ntg + 31) / 32;
  float s = 0.0f;
  for (int i = tid; i < D4; i += ntg) {
    const float4 v = x[i];
    s += v.x + v.y + v.z + v.w;
  }
  s = simd_sum(s);
  if (lane == 0) partial[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float t = (int(lane) < nsg) ? partial[lane] : 0.0f;
    t = simd_sum(t);
    if (lane == 0) partial[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = partial[0] / float(D);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (int i = tid; i < D4; i += ntg) {
    const float4 v = x[i] - mean;
    q += dot(v, v);
  }
  q = simd_sum(q);
  if (lane == 0) partial[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float t = (int(lane) < nsg) ? partial[lane] : 0.0f;
    t = simd_sum(t);
    if (lane == 0) partial[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt(partial[0] / float(D) + eps);
  device const float4* w = (device const float4*)Wt;
  device const float4* b = (device const float4*)Bs;
  for (int i = tid; i < D4; i += ntg) x[i] = (x[i] - mean) * inv * w[i] + b[i];
}
