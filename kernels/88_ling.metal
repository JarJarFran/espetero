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

// ---------------------------------------------------------------- KDA (Kimi delta attention)
// The forest path's conv_prep already gives KDA's q / k / v (depthwise causal conv 4,
// silu, FLA l2 norm of q and k with q scaled by 1/sqrt(128)) and conv_state_save its
// conv states; KDA differs from Gated DeltaNet in its gates: a decay per key channel
// and a separate beta. ling_kda_gate writes, per row, decay[c] = exp(lb * sigmoid(
// exp(A_log[h]) * (f[c] + dt_bias[c]))) for the H * 128 channels and beta[h] =
// sigmoid(b[h]); f at column f_off and b at b_off of the fused projection.
struct LingKdaGateParams {
  int H, ldx, f_off, b_off;
  float lb;
};

kernel void ling_kda_gate(device const float* X [[buffer(0)]], device const float* A_log [[buffer(1)]],
                          device const float* dt_bias [[buffer(2)]], device float* GK [[buffer(3)]],
                          device float* Beta [[buffer(4)]], constant LingKdaGateParams& p [[buffer(5)]],
                          uint2 tpig [[thread_position_in_grid]]) {
  const int c = int(tpig.x), r = int(tpig.y);
  const int C = p.H * 128;
  if (c < C) {
    const float x = X[ulong(r) * ulong(p.ldx) + ulong(p.f_off + c)] + dt_bias[c];
    const float a = exp(A_log[c / 128]) * x;
    GK[ulong(r) * ulong(C) + ulong(c)] = exp(p.lb / (1.0f + exp(-a)));
  } else if (c < C + p.H) {
    const int h = c - C;
    Beta[ulong(r) * ulong(p.H) + ulong(h)] = 1.0f / (1.0f + exp(-X[ulong(r) * ulong(p.ldx) + ulong(p.b_off + h)]));
  }
}

// deltanet_tr with KDA's gates: the same segments, state slots and layout
// (per value head [Dv][Dk] fp32; S <- S diag(decay); delta rule; o = S q), the
// decay a float4 of key channels per lane instead of one scalar per head.
// grid (32, Dv / R, nseg * H), threadgroup (32, 4, 1).
template <int R>
kernel void ling_kda_tr(device const half* Qo [[buffer(0)]], device const float* GK [[buffer(1)]],
                        device float* pool [[buffer(2)]], device const float* Beta [[buffer(3)]],
                        device float* Yo [[buffer(4)]], device const DeltaSeg* segs [[buffer(5)]],
                        constant DeltaParams& p [[buffer(6)]], uint3 tpig [[thread_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int Dk = 128;
  constexpr int Dv = 128;
  constexpr int LPR = 32 / R;
  const int dv0 = tpig.y * R;
  const int n = tpig.z;
  const int seg = n / p.Hv;
  const int hv = n % p.Hv;
  const DeltaSeg sgm = segs[seg];
  const int k_off = p.Hk * Dk;
  const int v_off = 2 * p.Hk * Dk;
  const int my_row = lane / LPR;
  const ulong head_off = (ulong(hv) * Dv + dv0) * Dk + lane * 4;
  device float* state_in = pool + p.st_base + ulong(sgm.in_slot) * p.st_stride + head_off;
  float4 st[R];
  UNROLL for (int r = 0; r < R; ++r) st[r] = *((device const float4*)(state_in + ulong(r) * Dk));
  for (int t = 0; t < sgm.len; ++t) {
    const ulong row = ulong(sgm.row0 + t);
    device const half* xr = Qo + row * p.C;
    const float4 q = float4(*((device const half4*)(xr + hv * Dk + lane * 4)));
    const float4 k = float4(*((device const half4*)(xr + k_off + hv * Dk + lane * 4)));
    const float4 g = *((device const float4*)(GK + row * ulong(p.Hv * Dk) + ulong(hv * Dk + lane * 4)));
    const float beta = Beta[row * ulong(p.Hv) + ulong(hv)];
    const float v_mine = float(xr[v_off + hv * Dv + dv0 + my_row]);
    float part[R];
    UNROLL for (int r = 0; r < R; ++r) {
      st[r] *= g;
      part[r] = dot(st[r], k);
    }
    const float kv = transpose_reduce<R>(part, lane);
    const float delta_mine = (v_mine - kv) * beta;
    UNROLL for (int r = 0; r < R; ++r) {
      const float delta = simd_shuffle(delta_mine, ushort(r * LPR));
      st[r] += k * delta;
      part[r] = dot(st[r], q);
    }
    const float o = transpose_reduce<R>(part, lane);
    if (lane % LPR == 0) Yo[row * (p.Hv * Dv) + hv * Dv + dv0 + my_row] = o;
    if (t + 1 == sgm.save_t) {
      device float* mid = pool + p.st_base + ulong(sgm.mid_slot) * p.st_stride + head_off;
      UNROLL for (int r = 0; r < R; ++r) *((device float4*)(mid + ulong(r) * Dk)) = st[r];
    }
  }
  if (sgm.write_state) {
    device float* out = pool + p.st_base + ulong(sgm.out_slot) * p.st_stride + head_off;
    UNROLL for (int r = 0; r < R; ++r) *((device float4*)(out + ulong(r) * Dk)) = st[r];
  }
}

#define INSTANTIATE_LING_KDA_TR(R)                                                                         \
  template [[host_name("ling_kda_tr" #R)]] kernel void ling_kda_tr<R>(                                    \
      device const half*, device const float*, device float*, device const float*, device float*,       \
      device const DeltaSeg*, constant DeltaParams&, uint3, ushort);

INSTANTIATE_LING_KDA_TR(4)
INSTANTIATE_LING_KDA_TR(8)
INSTANTIATE_LING_KDA_TR(16)
