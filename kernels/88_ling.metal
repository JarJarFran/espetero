// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante-3.1-air-VL (bailing_moe_v3_vl; docs/lingsante.md): the kernels
// the forest path needs beyond Qwen's.

// ---------------------------------------------------------------- router
// One threadgroup per row, one thread per expert (E <= 1024, a multiple of 32).
// s = sigmoid(logit); selection on s + bias: the experts split into ngroup
// equal groups, a group scores the sum of its two best, the best topkg groups
// stay, then the best k experts of those; weights = s of the chosen,
// normalised (+1e-20), times scale. Ties go to the lower index. ids / w as
// moe_topk writes them ([M][k]); sgate[row] = a large logit (the shared
// expert is ungated: sigmoid -> 1), when has_sg.
struct LingRouteParams {
  int E, k, M, ld;
  int ngroup, topkg, has_sg;
  float scale;
};

static inline void ling_argmax(thread float& v, thread int& i) {
  for (ushort o = 16; o > 0; o >>= 1) {
    const float v2 = simd_shuffle_down(v, o);
    const int i2 = simd_shuffle_down(i, o);
    if (v2 > v || (v2 == v && i2 < i)) {
      v = v2;
      i = i2;
    }
  }
}

kernel void ling_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                       device int* ids [[buffer(2)]], device float* w [[buffer(3)]],
                       constant LingRouteParams& p [[buffer(4)]], device float* sgate [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint ntg [[threads_per_threadgroup]]) {
  threadgroup float cs[1024];
  threadgroup float gs[64];
  threadgroup int keep[64];
  threadgroup float rv[32];
  threadgroup int ri[32];
  threadgroup int picked[16];
  const int e = int(tid);
  const float s = e < p.E ? 1.0f / (1.0f + exp(-logits[ulong(row) * ulong(p.ld) + ulong(e)])) : 0.0f;
  cs[e] = e < p.E ? s + bias[e] : -INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int G = p.E / p.ngroup;
  if (p.ngroup > 1) {
    if (e < p.ngroup) {  // the sum of the group's two best
      float a = -INFINITY, b = -INFINITY;
      for (int j = 0; j < G; ++j) {
        const float x = cs[e * G + j];
        if (x > a) {
          b = a;
          a = x;
        } else if (x > b) {
          b = x;
        }
      }
      gs[e] = a + b;
      keep[e] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0)
      for (int r = 0; r < p.topkg; ++r) {
        int bi = -1;
        float bv = -INFINITY;
        for (int g = 0; g < p.ngroup; ++g)
          if (!keep[g] && (bi < 0 || gs[g] > bv)) {
            bv = gs[g];
            bi = g;
          }
        keep[bi] = 1;
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < p.E && !keep[e / G]) cs[e] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int nsg = int((ntg + 31) / 32);
  for (int r = 0; r < p.k; ++r) {
    float v = cs[e];
    int i = e < p.E ? e : 1 << 30;
    ling_argmax(v, i);
    if (lane == 0) {
      rv[sg] = v;
      ri[sg] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v2 = int(lane) < nsg ? rv[lane] : -INFINITY;
      int i2 = int(lane) < nsg ? ri[lane] : 1 << 30;
      ling_argmax(v2, i2);
      if (lane == 0) {
        picked[r] = i2;
        cs[i2] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (e == 0) {
    float sum = 0.0f, sv[16];
    for (int r = 0; r < p.k; ++r) {
      const int x = picked[r];
      sv[r] = 1.0f / (1.0f + exp(-logits[ulong(row) * ulong(p.ld) + ulong(x)]));
      sum += sv[r];
    }
    const float inv = p.scale / (sum + 1e-20f);
    for (int r = 0; r < p.k; ++r) {
      ids[ulong(row) * ulong(p.k) + ulong(r)] = picked[r];
      w[ulong(row) * ulong(p.k) + ulong(r)] = sv[r] * inv;
    }
    if (p.has_sg) sgate[row] = 1e30f;
  }
}

// ---------------------------------------------------------------- MLA (DeepSeek-V3 shape, absorbed)
// Per token: q [H][nope 128 | rope 64]; kv_a [latent 512 | rope key 64]; kv_b
// rows h * 256 + [k_nope 128 | v 128] over the latent (Wk_h [128][512], Wv_h [128][512],
// half). Interleaved-pair RoPE over 64 dims: pair f rotates by pos[sel[f]] * theta^(-2f/64),
// sel[f] the M-RoPE component (0 t, 1 h, 2 w). The cache entry of a token is the
// RMSNormed latent and the rotated rope key (576 halves); a query is its absorbed
// latent q_lat_h = Wk_h^T q_nope_h and its rotated rope part (576 floats per head).
struct LingMlaParams {
  int rows, H, eps_bits;
  float theta;
  int sel[32];
};

static inline float2 ling_rot(float2 x, float ang) {
  const float c = cos(ang), s = sin(ang);
  return float2(x.x * c - x.y * s, x.y * c + x.x * s);
}

// kv_a rows -> cache entries. One threadgroup of 256 per row.
kernel void ling_mla_kv(device const float* KVA [[buffer(0)]], device const half* nw [[buffer(1)]],
                        device const int* pos [[buffer(2)]],  // [3][rows]
                        device half* C [[buffer(3)]], constant LingMlaParams& p [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  device const float* x = KVA + ulong(row) * 576;
  float ss = 0.0f;
  for (int i = int(tid); i < 512; i += 256) ss += x[i] * x[i];
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float r = rsqrt(tot / 512.0f + as_type<float>(p.eps_bits));
  device half* c = C + ulong(row) * 576;
  for (int i = int(tid); i < 512; i += 256) c[i] = half(x[i] * r * float(nw[i]));
  if (tid < 32) {
    const int f = int(tid);
    const float ang = float(pos[p.sel[f] * p.rows + int(row)]) * pow(p.theta, -float(2 * f) / 64.0f);
    const float2 y = ling_rot(float2(x[512 + 2 * f], x[513 + 2 * f]), ang);
    c[512 + 2 * f] = half(y.x);
    c[513 + 2 * f] = half(y.y);
  }
}

// q rows -> absorbed queries QL [rows][H][576]. Grid (rows, H), 256 threads: thread t
// computes latent dims t and t + 256 (sum over the 128 nope dims), then the rope part.
kernel void ling_mla_q(device const float* Q [[buffer(0)]], device const half* Wk [[buffer(1)]],  // [H][128][512]
                       device const int* pos [[buffer(2)]], device float* QL [[buffer(3)]],
                       constant LingMlaParams& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  const int row = int(g.x), h = int(g.y);
  threadgroup float qn[128];
  device const float* q = Q + (ulong(row) * ulong(p.H) + ulong(h)) * 192;
  if (tid < 128) qn[tid] = q[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const half* w = Wk + ulong(h) * 128 * 512;
  device float* o = QL + (ulong(row) * ulong(p.H) + ulong(h)) * 576;
  for (int c = int(tid); c < 512; c += 256) {
    float a = 0.0f;
    for (int d = 0; d < 128; ++d) a += qn[d] * float(w[d * 512 + c]);
    o[c] = a;
  }
  if (tid < 32) {
    const int f = int(tid);
    const float ang = float(pos[p.sel[f] * p.rows + row]) * pow(p.theta, -float(2 * f) / 64.0f);
    const float2 y = ling_rot(float2(q[128 + 2 * f], q[129 + 2 * f]), ang);
    o[512 + 2 * f] = y.x;
    o[513 + 2 * f] = y.y;
  }
}

// Latent outputs OL [rows][H][512] -> V [rows][H * 128], times the head gate sigmoid(G[row][h]).
// Grid (rows, H), 128 threads (one per value dim).
kernel void ling_mla_v(device const float* OL [[buffer(0)]], device const half* Wv [[buffer(1)]],  // [H][128][512]
                       device const float* G [[buffer(2)]], device float* V [[buffer(3)]],
                       constant LingMlaParams& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  const int row = int(g.x), h = int(g.y);
  threadgroup float ol[512];
  device const float* src = OL + (ulong(row) * ulong(p.H) + ulong(h)) * 512;
  for (int i = int(tid); i < 512; i += 128) ol[i] = src[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const half* w = Wv + (ulong(h) * 128 + tid) * 512;
  float a = 0.0f;
  for (int c = 0; c < 512; ++c) a += ol[c] * float(w[c]);
  const float gate = 1.0f / (1.0f + exp(-G[row * p.H + h]));
  V[(ulong(row) * ulong(p.H) + ulong(h)) * 128 + tid] = a * gate;
}

// Reference attention over a contiguous cache (tests and the first bring-up): query row r
// of sequence position qpos[r] sees cache entries 0 .. qpos[r]. Grid (rows, H), 256 threads:
// scores per key by the threadgroup, then a softmax and the latent sum (dims t, t + 256).
kernel void ling_mla_attn_ref(device const float* QL [[buffer(0)]], device const half* C [[buffer(1)]],
                              device const int* qpos [[buffer(2)]], device float* OL [[buffer(3)]],
                              constant LingMlaParams& p [[buffer(4)]], device float* S [[buffer(5)]],  // [rows][H][ctx]
                              constant int& ctx [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(g.x), h = int(g.y), n = qpos[row] + 1;
  threadgroup float red[8];
  device const float* q = QL + (ulong(row) * ulong(p.H) + ulong(h)) * 576;
  device float* s = S + (ulong(row) * ulong(p.H) + ulong(h)) * ulong(ctx);
  const float scale = rsqrt(192.0f);
  for (int j = int(tid); j < n; j += 256) {
    device const half* c = C + ulong(j) * 576;
    float a = 0.0f;
    for (int i = 0; i < 576; ++i) a += q[i] * float(c[i]);
    s[j] = a * scale;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (int j = int(tid); j < n; j += 256) m = max(m, s[j]);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = red[0];
  for (int i = 1; i < 8; ++i) m = max(m, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0.0f;
  for (int j = int(tid); j < n; j += 256) {
    const float e = exp(s[j] - m);
    s[j] = e;
    z += e;
  }
  z = simd_sum(z);
  if (lane == 0) red[sg] = z;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  float zt = 0.0f;
  for (int i = 0; i < 8; ++i) zt += red[i];
  device float* o = OL + (ulong(row) * ulong(p.H) + ulong(h)) * 512;
  for (int c = int(tid); c < 512; c += 256) {
    float a = 0.0f;
    for (int j = 0; j < n; ++j) a += s[j] * float(C[ulong(j) * 576 + ulong(c)]);
    o[c] = a / zt;
  }
}
