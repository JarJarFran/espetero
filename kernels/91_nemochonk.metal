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
  }
  if (p.write_state) *((device float4*)st_p) = st;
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
