// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Exact position-keyed sampling: frequencies of sample_at over many
// positions match the distribution (chi-square), draws are deterministic in
// (seed, position), and the full-vocabulary path agrees with its inverse CDF.
//   build/sampling_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/engine/sampling.h"

using namespace espetero;

static double chi2(const std::vector<double>& p, const std::vector<long>& n, long N, int* dof) {
  double c = 0;
  *dof = 0;
  for (size_t i = 0; i < p.size(); ++i) {
    const double e = p[i] * double(N);
    if (e < 5) continue;
    c += (double(n[i]) - e) * (double(n[i]) - e) / e;
    ++*dof;
  }
  --*dof;
  return c;
}

int main() {
  int fails = 0;
  std::mt19937 rng(3);
  // (1) head distribution: 24 candidates with ids scattered over the vocabulary
  {
    Distribution d;
    double s = 0;
    for (int i = 0; i < 24; ++i) {
      d.ids.push_back(int32_t(rng() % 248320));
      d.p.push_back(std::exp(-0.25 * i) * (0.5 + (rng() % 1000) / 1000.0));
      s += d.p.back();
    }
    for (double& v : d.p) v /= s;
    const long N = 200000;
    std::vector<long> n(d.p.size(), 0);
    for (long pos = 0; pos < N; ++pos) {
      const int32_t t = sample_at(d, 12345, pos);
      for (size_t i = 0; i < d.ids.size(); ++i)
        if (d.ids[i] == t) { ++n[i]; break; }
    }
    int dof;
    const double c = chi2(d.p, n, N, &dof);
    const double z = (c - dof) / std::sqrt(2.0 * dof);  // normal approximation
    std::printf("head: chi2 %.1f on %d dof (z %.2f)\n", c, dof, z);
    if (std::fabs(z) > 4) ++fails;
    // determinism and seed dependence
    int same = 0, differ = 0;
    for (long pos = 0; pos < 1000; ++pos) {
      same += sample_at(d, 7, pos) == sample_at(d, 7, pos);
      differ += sample_at(d, 7, pos) != sample_at(d, 8, pos);
    }
    std::printf("determinism: %d/1000 repeat, %d/1000 differ across seeds\n", same, differ);
    if (same != 1000 || differ < 300) ++fails;
  }
  // (2) whole vocabulary (ids empty): 1000-token distribution
  {
    Distribution d;
    double s = 0;
    for (int i = 0; i < 1000; ++i) {
      d.p.push_back(std::exp(-0.01 * (rng() % 1000)));
      s += d.p.back();
    }
    for (double& v : d.p) v /= s;
    const long N = 400000;
    std::vector<long> n(d.p.size(), 0);
    for (long pos = 0; pos < N; ++pos) ++n[size_t(sample_at(d, 99, pos))];
    int dof;
    const double c = chi2(d.p, n, N, &dof);
    const double z = (c - dof) / std::sqrt(2.0 * dof);
    std::printf("vocabulary: chi2 %.1f on %d dof (z %.2f)\n", c, dof, z);
    if (std::fabs(z) > 4) ++fails;
  }
  // (3) the hashed uniform is in (0, 1) and roughly uniform
  {
    double mean = 0, lo = 1, hi = 0;
    const int N = 1000000;
    for (int i = 0; i < N; ++i) {
      const double u = hashed_uniform(42, i, i % 97);
      mean += u, lo = std::min(lo, u), hi = std::max(hi, u);
    }
    mean /= N;
    std::printf("uniform: mean %.5f min %.2e max %.9f\n", mean, lo, hi);
    if (std::fabs(mean - 0.5) > 0.002 || lo <= 0 || hi >= 1) ++fails;
  }
  // (4) no_repeat_ngram_size: output 1 2 3 1 2, n = 3 bans 3 (it would
  // repeat "1 2 3"), n = 4 bans nothing; a scope's tokens count and undo.
  {
    SamplingParams sp;
    sp.no_repeat_ngram_size = 3;
    PenaltyState pen;
    for (int32_t t : {1, 2, 3, 1, 2}) pen.add_output(t);
    auto banned = [&](const SamplingParams& p) {
      std::vector<float> lg(8, 0.0f);
      pen.apply(lg.data(), p);
      std::vector<int> b;
      for (int i = 0; i < 8; ++i)
        if (std::isinf(lg[size_t(i)])) b.push_back(i);
      return b;
    };
    if (banned(sp) != std::vector<int>{3}) ++fails, std::printf("ngram: n=3 should ban {3}\n");
    SamplingParams sp4 = sp;
    sp4.no_repeat_ngram_size = 4;
    if (!banned(sp4).empty()) ++fails, std::printf("ngram: n=4 should ban nothing\n");
    {
      PenaltyScope scope(&pen);
      scope.add(3);  // 1 2 3 1 2 3: "2 3" was followed by 1
      if (banned(sp) != std::vector<int>{1}) ++fails, std::printf("ngram: scope should ban {1}\n");
    }
    if (banned(sp) != std::vector<int>{3}) ++fails, std::printf("ngram: scope undo\n");
  }
  {  // logit_bias: added before the penalties; -100 bans; greedy argmax and the distribution follow it
    SamplingParams sp;
    sp.temperature = 0;
    if (!sp.greedy() || sp.penalized()) ++fails, std::printf("bias: unbiased greedy\n");
    sp.logit_bias = {{0, -100.0f}, {2, 1.5f}};
    if (sp.greedy() || !sp.penalized()) ++fails, std::printf("bias: biased requests take the penalized path\n");
    float lg[4] = {5.0f, 1.0f, 4.0f, 0.0f};
    float a[4];
    std::copy(lg, lg + 4, a);
    apply_logit_bias(a, 4, sp);
    if (a[0] != -95.0f || a[1] != 1.0f || a[2] != 5.5f || a[3] != 0.0f) ++fails, std::printf("bias: apply_logit_bias\n");
    PenaltyState pen;
    if (!pen.applies(sp)) ++fails, std::printf("bias: an empty state still applies the bias\n");
    float b[4];
    std::copy(lg, lg + 4, b);
    pen.apply(b, sp);
    if (argmax(b, 4) != 2) ++fails, std::printf("bias: argmax should move to 2\n");
    if (distribution(b, 4, sp).ids != std::vector<int32_t>{2}) ++fails, std::printf("bias: greedy distribution\n");
    sp.temperature = 1.0;
    const Distribution d = distribution(b, 4, sp);
    double p0 = 0;
    for (size_t j = 0; j < d.p.size(); ++j)
      if ((d.ids.empty() ? int32_t(j) : d.ids[j]) == 0) p0 = d.p[j];
    if (!(p0 < 1e-30)) ++fails, std::printf("bias: -100 bans token 0 (p %g)\n", p0);
    // With a repetition penalty the bias comes first: (5 + 2) / 2, not 5 / 2 + 2.
    SamplingParams rp;
    rp.repetition_penalty = 2.0;
    rp.logit_bias = {{0, 2.0f}};
    PenaltyState seen;
    const int32_t prompt[1] = {0};
    seen.add_prompt(prompt, 1);
    float c[4];
    std::copy(lg, lg + 4, c);
    seen.apply(c, rp);
    if (c[0] != 3.5f) ++fails, std::printf("bias: bias before penalties (%g)\n", double(c[0]));
  }
  std::printf("%s (%d failures)\n", fails ? "FAIL" : "OK", fails);
  return fails ? 1 : 0;
}
