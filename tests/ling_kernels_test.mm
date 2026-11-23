// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante kernels (kernels/88_ling.metal) against CPU transcriptions of
// tools/lingsante_ref.py on random inputs. No model; a GPU job.
//   build/ling_kernels_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/model/impl/runtime.h"
#include "kernels_src.h"

using namespace espetero::native;

struct LingRouteParams {
  int E, k, M, ld;
  int ngroup, topkg, has_sg;
  float scale;
};

static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// tools/lingsante_ref.py Ref.route (ties: the lower index)
static void route_cpu(const float* lg, const float* bias, int E, int k, int ng, int tg, float scale, int* ids, float* w) {
  std::vector<float> s(static_cast<size_t>(E)), c(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) s[size_t(e)] = sig(lg[e]), c[size_t(e)] = s[size_t(e)] + bias[e];
  if (ng > 1) {
    const int G = E / ng;
    std::vector<float> gs(static_cast<size_t>(ng));
    for (int g = 0; g < ng; ++g) {
      std::vector<float> v(c.begin() + g * G, c.begin() + (g + 1) * G);
      std::partial_sort(v.begin(), v.begin() + 2, v.end(), std::greater<float>());
      gs[size_t(g)] = v[0] + v[1];
    }
    std::vector<int> ord(static_cast<size_t>(ng));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return gs[size_t(a)] > gs[size_t(b)]; });
    std::vector<char> keep(size_t(ng), 0);
    for (int r = 0; r < tg; ++r) keep[size_t(ord[size_t(r)])] = 1;
    for (int e = 0; e < E; ++e)
      if (!keep[size_t(e / G)]) c[size_t(e)] = -INFINITY;
  }
  std::vector<int> ord(static_cast<size_t>(E));
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return c[size_t(a)] > c[size_t(b)]; });
  float sum = 0;
  for (int r = 0; r < k; ++r) sum += s[size_t(ord[size_t(r)])];
  for (int r = 0; r < k; ++r) ids[r] = ord[size_t(r)], w[r] = s[size_t(ord[size_t(r)])] * scale / (sum + 1e-20f);
}

int main() {
  Runtime rt;
  rt.init(std::string(espetero_kernels_metal, espetero_kernels_metal_len));
  std::mt19937 rng(11);
  std::normal_distribution<float> nd;
  int failures = 0;
  struct Case { int E, k, ng, tg, M; };
  for (const Case cs : {Case{512, 8, 8, 4, 37}, Case{512, 8, 1, 1, 5}, Case{256, 6, 4, 2, 9}, Case{64, 4, 8, 3, 3}}) {
    const int ld = cs.E + 3;
    id<MTLBuffer> L = rt.buffer(size_t(cs.M) * ld * 4), B = rt.buffer(size_t(cs.E) * 4);
    id<MTLBuffer> I = rt.buffer(size_t(cs.M) * cs.k * 4), W = rt.buffer(size_t(cs.M) * cs.k * 4), S = rt.buffer(size_t(cs.M) * 4);
    float* lg = static_cast<float*>([L contents]);
    float* bias = static_cast<float*>([B contents]);
    for (int i = 0; i < cs.M * ld; ++i) lg[i] = 2.0f * nd(rng);
    for (int e = 0; e < cs.E; ++e) bias[e] = 0.1f * nd(rng);
    const LingRouteParams p{cs.E, cs.k, cs.M, ld, cs.ng, cs.tg, 1, 2.5f};
    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:rt.kernel("ling_route")];
    [e setBuffer:L offset:0 atIndex:0];
    [e setBuffer:B offset:0 atIndex:1];
    [e setBuffer:I offset:0 atIndex:2];
    [e setBuffer:W offset:0 atIndex:3];
    [e setBytes:&p length:sizeof p atIndex:4];
    [e setBuffer:S offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(size_t(cs.M), 1, 1) threadsPerThreadgroup:MTLSizeMake(size_t((cs.E + 31) / 32 * 32), 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    int bad = 0;
    double worst = 0;
    for (int m = 0; m < cs.M; ++m) {
      std::vector<int> ri(static_cast<size_t>(cs.k));
      std::vector<float> rw(static_cast<size_t>(cs.k));
      route_cpu(lg + size_t(m) * ld, bias, cs.E, cs.k, cs.ng, cs.tg, 2.5f, ri.data(), rw.data());
      const int* gi = static_cast<int*>([I contents]) + size_t(m) * cs.k;
      const float* gw = static_cast<float*>([W contents]) + size_t(m) * cs.k;
      for (int r = 0; r < cs.k; ++r) {
        if (gi[r] != ri[size_t(r)]) ++bad;
        worst = std::max(worst, double(std::fabs(gw[r] - rw[size_t(r)])));
      }
      if (static_cast<float*>([S contents])[m] < 1e20f) ++bad;
    }
    const bool ok = !bad && worst < 1e-5;
    std::printf("ling_route E %d k %d groups %d keep %d rows %d: %d id mismatches, max |dw| %.2e%s\n", cs.E, cs.k, cs.ng, cs.tg,
                cs.M, bad, worst, ok ? "" : "  FAIL");
    failures += !ok;
  }
  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
