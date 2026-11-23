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
