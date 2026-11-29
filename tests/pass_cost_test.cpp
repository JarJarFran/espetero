// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The scheduler's pass-time model (src/engine/pass_cost.h) on synthetic
// passes: a load-time curve that is off by up to 2x is corrected by the
// passes the scheduler runs, prompt chunks sized to a budget converge on the
// rows that fill it (with a context that grows chunk by chunk), and the
// curve's few-row points follow decode passes; the global draft plan
// drafts where the few-row kernels leave rows free, stops where a pass
// would cross into the matrix tiles for too little, and never drafts what
// is not accepted.
//   build/pass_cost_test
#include <cmath>
#include <cstdio>
#include <random>

#include "../src/engine/pass_cost.h"

using namespace espetero;

static int failures = 0;
static void check(bool ok, const char* what, double got, double want) {
  std::printf("%s %s: %.2f (want %.2f)\n", ok ? "ok  " : "FAIL", what, got, want);
  if (!ok) ++failures;
}

int main() {
  // The "true" model: 50 ms of weights, 7 ms per row, 0.04 ms per 1024 row-tokens.
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.02);
  auto truth = [&](double rows, double attn) {
    const double small = rows <= 8 ? 50 + 3 * rows : 50 + 7 * rows;
    return small + 0.04 * attn;
  };
  PassCost pc;
  // The curve as a contended load measured it: the large points 2x too slow.
  pc.seed({{1, 53}, {4, 62}, {8, 74}, {16, 2 * 162.0}, {32, 2 * 274.0}, {64, 2 * 498.0}});
  check(pc.ready() && pc.small_max() == 64, "seeded", pc.small_max(), 64);
  // A decoder at a 2K context beside a 16K-token prompt, in chunks within 1000 ms.
  const double budget = 1000;
  int done = 0, last = 0;
  double worst = 0;
  for (int pass = 0; pass < 200 && done < 16384; ++pass) {
    const double dec_attn = PassCost::attn_of(1, 2048 + pass);
    const int r = pc.fit_rows(budget, 1, dec_attn, done, 4096);
    const int chunk = std::max(r, 64);
    const double attn = dec_attn + PassCost::attn_of(chunk, done);
    const double t = truth(1 + chunk, attn) * (1 + noise(rng));
    if (pass >= 5) worst = std::max(worst, t);
    pc.observe(1 + chunk, attn, t);
    done += chunk;
    last = chunk;
  }
  // The true fill at the end: 50 + 7 (1 + r) + 0.04 r (16K + r/2) / 1024 = 1000.
  check(worst < 1.08 * budget, "worst pass after 5 chunks (ms)", worst, budget);
  check(last > 100 && last < 140, "last chunk rows", last, 121);
  check(std::fabs(pc.slope() - 7) < 1.0, "fitted ms per row", pc.slope(), 7);
  // Decode passes pull the 4-row point to what they take.
  for (int i = 0; i < 60; ++i) pc.observe(4, PassCost::attn_of(4, 4096), truth(4, PassCost::attn_of(4, 4096)));
  const double p4 = pc.predict(4, PassCost::attn_of(4, 4096));
  const double t4 = truth(4, PassCost::attn_of(4, 4096));
  check(std::fabs(p4 - t4) < 0.05 * t4, "4-row pass after decode passes (ms)", p4, t4);
  // A budget that the decoding rows alone exceed fits nothing.
  check(pc.fit_rows(40, 1, 0, 0, 4096) == 0, "no rows within 40 ms", pc.fit_rows(40, 1, 0, 0, 4096), 0);
  std::printf("%s\n", pc.describe().c_str());
  // A prompt alone first (4,096-row passes, cheaper per row than small
  // chunks), then one beside a decoder: the chunks find the budget within
  // a few passes and never overshoot it by much (as the engine sizes
  // them: at most twice the previous budgeted chunk, from 64 rows).
  {
    auto truth2 = [&](double rows, double attn) {
      const double small = rows <= 8 ? 50 + 3 * rows : 50 + 7 * rows * (1 - 0.25 * std::min(1.0, rows / 2048));
      return small + 0.04 * attn;
    };
    PassCost q;
    q.seed({{1, 53}, {4, 62}, {8, 74}, {16, 162}, {32, 274}, {64, 498}});
    for (int c = 0; c < 4; ++c) {
      const double a = PassCost::attn_of(4096, 4096.0 * c);
      q.observe(4096, a, truth2(4096, a));
    }
    int done2 = 0, chunk = 32;
    double worst2 = 0;
    for (int pass = 0; pass < 10; ++pass) {
      const double da = PassCost::attn_of(1, 300);
      chunk = std::max(q.fit_rows(budget, 1, da, done2, std::max(64, 2 * chunk)), 64);
      const double a = da + PassCost::attn_of(chunk, done2);
      const double t = truth2(1 + chunk, a);
      worst2 = std::max(worst2, t);
      q.observe(1 + chunk, a, t);
      done2 += chunk;
    }
    check(worst2 < 1.1 * budget, "after a prompt alone: worst chunk pass (ms)", worst2, budget);
    check(chunk >= 120, "after a prompt alone: 10th chunk rows", chunk, 133);
    std::printf("%s\n", q.describe().c_str());
  }
  // The draft plan, on a curve with the few-row kernels' plateau (1-8 rows
  // about the same) and matrix tiles above (16 rows twice as long).
  {
    PassCost q;
    q.seed({{1, 50}, {4, 60}, {8, 62}, {12, 95}, {16, 120}, {32, 230}, {64, 450}});
    auto draft = [](int k, int n) { return 4.0 * k * (1 + 0.05 * (n - 1)); };
    auto cand = [](bool mtp, double p, int k) {
      DraftCandidate c;
      c.mtp = mtp;
      c.ctx = 1000;
      for (int d = 0; d < k; ++d) c.accept.push_back(p * std::pow(0.95, d));
      return c;
    };
    // One sequence, good acceptance: drafts deep (rows stay on the plateau).
    DraftPlan p1 = plan_drafts({cand(true, 0.8, 7)}, q, 1, 1, 1, draft, 0, 0.02);
    check(p1.depth[0] >= 4, "1 sequence at 0.8: MTP depth", p1.depth[0], 5);
    // Four sequences at 0.8: up to 8 rows (one draft each) is nearly free.
    std::vector<DraftCandidate> four(4, cand(true, 0.8, 7));
    DraftPlan p4 = plan_drafts(four, q, 4, 4, 4, draft, 0, 0.02);
    int tot = 0;
    for (int k : p4.depth) tot += k;
    check(tot >= 4, "4 sequences at 0.8: drafts in the pass", tot, 4);
    check(p4.expect / p4.ms > p4.plain_expect / p4.plain_ms, "4 sequences: plan beats plain (tok/ms x1000)",
          1000 * p4.expect / p4.ms, 1000 * p4.plain_expect / p4.plain_ms);
    // Eight sequences at 0.3: the pass is at the plateau's edge, drafts would double it.
    std::vector<DraftCandidate> eight(8, cand(true, 0.3, 7));
    DraftPlan p8 = plan_drafts(eight, q, 8, 8, 8, draft, 0, 0.02);
    tot = 0;
    for (int k : p8.depth) tot += k;
    check(tot == 0, "8 sequences at 0.3: no drafts", tot, 0);
    // Prompt lookup pays no draft pass: a sure copy is taken where MTP at 0.3 is not.
    // (four sequences: their pending rows and the copy stay on the plateau)
    std::vector<DraftCandidate> mix(3, cand(true, 0.2, 7));
    mix.push_back(cand(false, 0.98, 8));
    DraftPlan pm = plan_drafts(mix, q, 4, 4, 4, draft, 0, 0.02);
    check(pm.depth[3] >= 4 && pm.depth[0] == 0, "lookup at 0.98 beside MTP at 0.2: lookup depth", pm.depth[3], 4);
    // Nothing accepted: nothing drafted.
    DraftPlan pz = plan_drafts({cand(true, 0.0, 7), cand(false, 0.0, 8)}, q, 2, 2, 2, draft, 0, 0.02);
    check(pz.depth[0] == 0 && pz.depth[1] == 0, "acceptance 0: drafts", pz.depth[0] + pz.depth[1], 0);
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
