// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The wall time of a scheduler pass from its rows and attention work, for
// the scheduler's choices that trade a pass's length against what it does
// (the rows of a prompt chunk beside decoding sequences).
//
//   t(R, A) = S(R) + c * A                R <= 64
//   t(R, A) = a_k + b_k * R + c_k * A     R > 64, in row band k
//
// R is the pass's rows (every tree's), A its attention work: the sum over
// its trees of rows x (context + rows / 2), in units of 1024 row-tokens.
// S is a profiled curve: one-tree passes of a few row counts up to
// `small_max()` (64) on a short context, timed at load, each point with a
// multiplicative correction that the passes of that size seen since keep
// up to date (decode passes are most of them: the few-row kernels of 1-8
// rows, the matrix tiles above, the steps between). Larger passes follow
// a line per band of rows (65-256, 257-1024, more: a row of a 4,096-row
// prompt pass costs less than one of a 100-row chunk, and one line through
// both misplaced the chunks), each a least-squares fit with forgetting of
// its passes under a ridge prior (the curve's 1-row time for a, the
// weights every pass reads; the curve's slope from 1 to 64 rows for b; no
// context cost for c), so a few chunks of one size place it and what they
// do not vary keeps its prior; a band no pass has reached yet borrows the
// nearest band's line. c in the curve's region is the smallest band's.
// The engine keeps one per loaded model (its own scheduler); it touches no
// GPU and holds no lock (scheduler thread only). It serves the opt-in
// scheduler rules only (--prefill-tbt-ms, and plan_drafts below for
// --spec-global): the default scheduler sizes its prompt chunks by its own
// measured prefill rate and prices drafts with its table of decode passes by
// rows (Engine::pass_cost), and with the opt-ins off this model is never
// seeded.
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace espetero {

class PassCost {
 public:
  // (rows, wall ms) points of one-tree passes on a short context, rows
  // ascending; the curve is made non-decreasing. Needs two points or more.
  void seed(const std::vector<std::pair<int, double>>& points);
  bool ready() const { return !rows_.empty(); }
  int small_max() const { return rows_.empty() ? 0 : rows_.back(); }
  double predict(double rows, double attn) const;
  // A pass that ran: its rows, attention work and wall time.
  void observe(double rows, double attn, double ms);
  // The most rows r in [0, max_r] a tree of context `ctx` may add to a
  // pass of `rows` rows and `attn` work so that the pass is predicted to
  // take at most `budget_ms` (0 when not even one fits).
  int fit_rows(double budget_ms, double rows, double attn, int ctx, int max_r) const;
  // A tree's attention work: rows over a context of ctx tokens before them.
  static double attn_of(double rows, double ctx) { return rows * (ctx + 0.5 * rows) / 1024.0; }
  // The line used for passes of `rows` rows (> small_max()): ms per row and per 1024 row-tokens.
  double slope(double rows = 128) const { const Line* L = line_for(rows); return (L ? L->th : prior_)[1]; }
  double ctx_slope(double rows = 128) const { const Line* L = line_for(rows); return (L ? L->th : prior_)[2]; }
  int observed() const { return n_obs_; }
  std::string describe() const;              // the curve and fit, one line

 private:
  double curve(double rows) const;           // S(R)
  std::vector<int> rows_;
  std::vector<double> ms_, corr_;
  struct Line {
    double th[3] = {0, 0, 0};                // a, b, c
    double sxx[3][3] = {}, sxy[3] = {};      // decayed sums of its passes (x = 1, R, A; y = ms)
    int n = 0;
  };
  static constexpr int kBands = 3;
  static int band(double rows);
  const Line* line_for(double rows) const;   // null: the prior
  Line lines_[kBands];
  double prior_[3] = {0, 0, 0};
  int n_obs_ = 0;
};

// Draft depths for one pass of several decoding sequences (the global draft
// optimizer, after DeepInfer's mtp_varlen): every (sequence, depth) whose
// draft could join the pass, ranked by its cumulative acceptance estimate
// (the chance that it and every draft before it are accepted, i.e. the
// tokens it adds in expectation), and the prefix of that ranking that
// maximizes expected tokens per ms of the pass:
//
//   (decoding sequences + sum of the prefix's cumulative estimates)
//     / (pass(rows + prefix length) + draft pass(deepest MTP draft, MTP sequences) + commit)
//
// The ranking keeps each sequence's drafts in depth order (its estimates
// only fall with depth), so the prefix is a depth per sequence. A pass
// without drafts is the prefix of length 0; the plan drafts only when it
// beats that by `margin` (noise in the costs should not flip a pass).
struct DraftCandidate {
  std::vector<double> accept;  // conditional acceptance of the draft at each depth it may draft (given the earlier ones)
  bool mtp = false;            // drafted by the MTP head (pays the draft pass); else prompt lookup (no draft pass)
  double ctx = 0;              // the context its draft rows attend over
};
struct DraftPlan {
  std::vector<int> depth;        // drafts per candidate
  double expect = 0, ms = 0;     // tokens of the pass and its predicted time
  double plain_expect = 0, plain_ms = 0;
};
// base_rows / base_attn: the pass without drafts (every decoding sequence's
// pending rows); decoding: its sequences (one token each without drafts);
// draft_ms(k, n): an MTP draft pass of depth k for n sequences;
// commit_ms: the commit after a pass with drafts (0 without verify-commit).
DraftPlan plan_drafts(const std::vector<DraftCandidate>& cands, const PassCost& pc, double base_rows, double base_attn,
                      int decoding, const std::function<double(int, int)>& draft_ms, double commit_ms, double margin);

}  // namespace espetero
