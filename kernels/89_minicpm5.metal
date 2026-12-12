// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// ---------------------------------------------------------------------------
// MiniCPM5 MoE (`minicpm5_moe`, MiniCPM5-15B-A2.5B; src/model/impl/minicpm5.h):
// gated GQA attention without q / k norms, RoPE (theta, rotate-half pairs
// (d, d + HD/2)) over the whole 128-dim head, scale 1 / sqrt(HD), output
// times sigmoid(gate); the projection's q rows are transformers'
// q_gate_proj: per head [q (HD) | gate (HD)]. The attention itself runs on
// Gemma 4's forest kernels (80_gemma.metal) at 128-dim heads, GQA 16 as two
// groups of 8 query heads per KV head. Routing is ling_route (88_ling.metal:
// sigmoid scores + correction bias, top k, renormalized, times the routed
// scaling factor), the experts the grouped MoE GEMVs, the combine
// q3m_moe_out. Semantics as in transformers' models/minicpm5_moe (Apache 2.0,
// THIRD_PARTY_NOTICES.md).
// ---------------------------------------------------------------------------

// Attention inputs: q (from its head's [q | gate] pair) and k rotated, q
// times qscale; v as it is. fp16 Q / K / V batch rows. One simdgroup per
// (row, head): heads [0, H) queries, [H, H + Hkv) keys, [H + Hkv, H + 2 Hkv)
// values. pos.x is the token's position.
struct Mcp5PrepParams {
  int H;
  int Hkv;
  int ld;     // projection row stride (floats): [q | gate per head (2 H HD) | k | v]
  int k_off;  // column of the keys
  int v_off;  // column of the values
  int q_ld;   // Q row stride (H * HD)
  int kv_ld;  // K / V row stride (Hkv * HD)
  float qscale;
};

template <int HD>
kernel void mcp5_attn_prep(
    device const float* X [[buffer(0)]],
    device const int4* pos [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device half* Q [[buffer(3)]],
    device half* Kb [[buffer(4)]],
    device half* Vb [[buffer(5)]],
    constant Mcp5PrepParams& p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NPT = HD / 32;  // consecutive elements per lane: lanes 0-15 hold the first half
  const int head = int(tgpig.x) * 4 + int(sg);
  const ulong row = tgpig.y;
  if (head >= p.H + 2 * p.Hkv) return;
  const int kind = head < p.H ? 0 : (head < p.H + p.Hkv ? 1 : 2);  // q, k, v
  const int h = kind == 0 ? head : (kind == 1 ? head - p.H : head - p.H - p.Hkv);
  device const float* src =
      X + row * p.ld + (kind == 0 ? h * 2 * HD : (kind == 1 ? p.k_off + h * HD : p.v_off + h * HD)) + lane * NPT;
  if (kind == 2) {
    device half* vo = Vb + row * p.kv_ld + h * HD + lane * NPT;
    UNROLL for (int i = 0; i < NPT; ++i) vo[i] = half(src[i]);
    return;
  }
  float x[NPT];
  UNROLL for (int i = 0; i < NPT; ++i) x[i] = src[i];
  const float position = float(pos[row].x);
  UNROLL for (int i = 0; i < NPT; ++i) {
    const int d = (lane & 15) * NPT + i;
    const float partner = simd_shuffle_xor(x[i], ushort(16));
    const float ang = position * inv_freq[d];
    const float c = precise::cos(ang), sn = precise::sin(ang);
    x[i] = lane < 16 ? x[i] * c - partner * sn : x[i] * c + partner * sn;
  }
  const float scale = kind == 0 ? p.qscale : 1.0f;
  device half* o = (kind == 0 ? Q + row * p.q_ld : Kb + row * p.kv_ld) + h * HD + lane * NPT;
  UNROLL for (int i = 0; i < NPT; ++i) o[i] = half(x[i] * scale);
}

template [[host_name("mcp5_attn_prep128")]] kernel void mcp5_attn_prep<128>(
    device const float*, device const int4*, device const float*, device half*, device half*, device half*,
    constant Mcp5PrepParams&, uint2, uint, uint);

// O[row][h HD + d] *= sigmoid(gate), the gate at X[row][h 2 HD + HD + d] (the
// second half of the head's q_gate_proj rows). Grid (H HD / 4, rows).
struct Mcp5GateParams {
  int H;
  int HD;
  int ld;    // projection row stride (floats)
  int o_ld;  // O row stride (H * HD)
};

kernel void mcp5_gate(
    device half* O [[buffer(0)]],
    device const float* X [[buffer(1)]],
    constant Mcp5GateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x) * 4;  // first of 4 consecutive columns of O
  if (i >= p.H * p.HD) return;
  const ulong row = gid.y;
  const int h = i / p.HD, d = i % p.HD;
  const float4 g = *((device const float4*)(X + row * p.ld + h * 2 * p.HD + p.HD + d));
  device half4* o = (device half4*)(O + row * p.o_ld + i);
  const float4 x = float4(*o);
  *o = half4(x / (1.0f + exp(-g)));
}

// Gemma 4's forest attention (80_gemma.metal) at 128-dim heads with 16 query
// heads per KV head: two threadgroups of 8 query heads per KV head (the
// grid's x is KV heads x 2), for prompt passes and single-row decode.
INSTANTIATE_G4A("g4_attention128_g8s2", 128, 8, 2)
INSTANTIATE_G4D_NAMED("g4_attention_dec128_g8s2", 128, 8, 2)
