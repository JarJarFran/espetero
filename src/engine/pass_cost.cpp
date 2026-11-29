// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "pass_cost.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace espetero {

namespace {
constexpr double kCorrRate = 0.1;  // a point's correction moves this far towards each pass it sees
constexpr double kForget = 0.97;   // the line follows the last few dozen large passes
// Prior variances of a (ms^2: held near the 1-row time), b ((ms per row)^2)
// and c ((ms per 1024 row-tokens)^2): a ridge of weight 1 / variance.
constexpr double kPrior[3] = {100.0, 100.0, 0.01};
}  // namespace

void PassCost::seed(const std::vector<std::pair<int, double>>& points) {
  rows_.clear();
  ms_.clear();
  corr_.clear();
  for (const auto& [r, t] : points) {
    if (r < 1 || !(t > 0) || (!rows_.empty() && r <= rows_.back())) continue;
    rows_.push_back(r);
    ms_.push_back(ms_.empty() ? t : std::max(t, ms_.back()));
    corr_.push_back(1.0);
  }
  if (rows_.size() < 2) {
    rows_.clear(), ms_.clear(), corr_.clear();
    return;
  }
  const size_t n = rows_.size();
  prior_[0] = ms_[0];
  prior_[1] = (ms_[n - 1] - ms_[0]) / double(rows_[n - 1] - rows_[0]);
  prior_[2] = 0;
  for (Line& L : lines_) L = Line{};
  n_obs_ = 0;
}

double PassCost::curve(double r) const {
  const size_t n = rows_.size();
  auto at = [&](size_t i) { return ms_[i] * corr_[i]; };
  if (r <= rows_[0]) return at(0);
  size_t i = 1;
  while (i + 1 < n && rows_[i] < r) ++i;
  const double f = (r - rows_[i - 1]) / double(rows_[i] - rows_[i - 1]);
  return at(i - 1) + f * (at(i) - at(i - 1));
}

double PassCost::predict(double rows, double attn) const {
  if (rows_.empty()) return 0;
  const Line* L = line_for(rows);
  const double* th = L ? L->th : prior_;
  if (rows <= rows_.back()) return curve(rows) + th[2] * attn;
  return th[0] + th[1] * rows + th[2] * attn;
}

void PassCost::observe(double rows, double attn, double ms) {
  if (rows_.empty() || rows < 1 || !(ms > 0)) return;
  ++n_obs_;
  const size_t n = rows_.size();
  if (rows <= rows_[n - 1]) {
    // A small pass corrects the two curve points around it, by how close it is to each.
    const Line* L = line_for(rows);
    const double target = std::max(ms - (L ? L->th : prior_)[2] * attn, 0.25 * ms);
    const double q = std::clamp(target / curve(rows), 0.5, 2.0);
    size_t i = 0;
    while (i + 1 < n && rows_[i + 1] <= rows) ++i;
    if (double(rows_[i]) >= rows || i + 1 == n) {
      corr_[i] *= 1 + kCorrRate * (q - 1);
      return;
    }
    const double f = (rows - rows_[i]) / double(rows_[i + 1] - rows_[i]);
    corr_[i] *= 1 + kCorrRate * (1 - f) * (q - 1);
    corr_[i + 1] *= 1 + kCorrRate * f * (q - 1);
    return;
  }
  // A large pass joins its band's decayed sums; the band's line is their
  // least-squares solution under the prior (a ridge that never decays, so
  // a quantity the passes do not vary, such as the context of chunks of one
  // prompt, keeps its prior value instead of drifting).
  Line& L = lines_[band(rows)];
  const double x[3] = {1.0, rows, attn};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) L.sxx[i][j] = kForget * L.sxx[i][j] + x[i] * x[j];
    L.sxy[i] = kForget * L.sxy[i] + x[i] * ms;
  }
  ++L.n;
  double m[3][4];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) m[i][j] = L.sxx[i][j] + (i == j ? 1.0 / kPrior[i] : 0.0);
    m[i][3] = L.sxy[i] + prior_[i] / kPrior[i];
  }
  for (int c = 0; c < 3; ++c) {  // Gauss-Jordan with partial pivoting (the matrix is positive definite)
    int piv = c;
    for (int r = c + 1; r < 3; ++r)
      if (std::fabs(m[r][c]) > std::fabs(m[piv][c])) piv = r;
    for (int k = 0; k < 4; ++k) std::swap(m[c][k], m[piv][k]);
    for (int r = 0; r < 3; ++r) {
      if (r == c) continue;
      const double f = m[r][c] / m[c][c];
      for (int k = c; k < 4; ++k) m[r][k] -= f * m[c][k];
    }
  }
  for (int i = 0; i < 3; ++i) L.th[i] = m[i][3] / m[i][i];
  // Physical bounds: a row costs something, context never makes a pass cheaper.
  L.th[0] = std::max(L.th[0], 0.0);
  L.th[1] = std::max(L.th[1], 0.02 * ms_[n - 1] * corr_[n - 1] / double(rows_[n - 1]));
  L.th[2] = std::max(L.th[2], 0.0);
}

int PassCost::band(double rows) { return rows <= 256 ? 0 : rows <= 1024 ? 1 : 2; }

const PassCost::Line* PassCost::line_for(double rows) const {
  // The band's own line once a pass of its size ran, else the nearest band
  // that has one (smaller first), else the prior.
  const int b = band(rows);
  if (lines_[b].n) return &lines_[b];
  for (int d = 1; d < kBands; ++d)
    for (int bb : {b - d, b + d})
      if (bb >= 0 && bb < kBands && lines_[bb].n) return &lines_[bb];
  return nullptr;
}

int PassCost::fit_rows(double budget_ms, double rows, double attn, int ctx, int max_r) const {
  if (rows_.empty() || max_r <= 0) return 0;
  auto t = [&](int r) { return predict(rows + r, attn + attn_of(r, ctx)); };
  if (t(1) > budget_ms) return 0;
  if (t(max_r) <= budget_ms) return max_r;
  int lo = 1, hi = max_r;  // t(lo) fits, t(hi) does not
  while (hi - lo > 1) {
    const int mid = lo + (hi - lo) / 2;
    (t(mid) <= budget_ms ? lo : hi) = mid;
  }
  return lo;
}

std::string PassCost::describe() const {
  std::string s;
  char b[96];
  for (size_t i = 0; i < rows_.size(); ++i) {
    std::snprintf(b, sizeof b, "%s%d: %.1f", i ? ", " : "", rows_[i], ms_[i] * corr_[i]);
    s += b;
  }
  static const char* names[kBands] = {"65-256", "257-1024", ">1024"};
  for (int i = 0; i < kBands; ++i) {
    const double* th = lines_[i].th;
    if (lines_[i].n)
      std::snprintf(b, sizeof b, "; %s rows: %.1f + %.2f/row + %.4f/Krow-tok", names[i], th[0], th[1], th[2]);
    else
      std::snprintf(b, sizeof b, "; %s rows: none yet", names[i]);
    s += b;
  }
  if (!lines_[0].n && !lines_[1].n && !lines_[2].n) {
    std::snprintf(b, sizeof b, " (prior %.1f + %.2f/row)", prior_[0], prior_[1]);
    s += b;
  }
  return s;
}

DraftPlan plan_drafts(const std::vector<DraftCandidate>& cands, const PassCost& pc, double base_rows, double base_attn,
                      int decoding, const std::function<double(int, int)>& draft_ms, double commit_ms, double margin) {
  DraftPlan plan;
  plan.depth.assign(cands.size(), 0);
  plan.plain_expect = plan.expect = double(decoding);
  plan.plain_ms = plan.ms = pc.predict(base_rows, base_attn);
  struct Item {
    double cum;
    int c, d;
  };
  std::vector<Item> items;
  for (size_t c = 0; c < cands.size(); ++c) {
    double cum = 1;
    for (size_t d = 0; d < cands[c].accept.size(); ++d) {
      cum *= std::clamp(cands[c].accept[d], 0.0, 1.0);
      if (cum <= 1e-4) break;
      items.push_back({cum, int(c), int(d)});
    }
  }
  if (items.empty() || !(plan.plain_ms > 0)) return plan;
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    return a.cum > b.cum || (a.cum == b.cum && a.d < b.d);
  });
  std::vector<int> depth(cands.size(), 0);
  double expect = double(decoding), rows = base_rows, attn = base_attn;
  int kmax = 0, n_mtp = 0;
  double best = plan.plain_expect / plan.plain_ms * (1 + margin);
  size_t best_len = 0;
  double best_e = plan.expect, best_t = plan.ms;
  for (size_t i = 0; i < items.size(); ++i) {
    const Item& it = items[i];
    const DraftCandidate& c = cands[size_t(it.c)];
    // A depth past this sequence's current one cannot come before it (ranks fall with depth).
    if (it.d != depth[size_t(it.c)]) break;
    if (c.mtp) {
      if (depth[size_t(it.c)] == 0) ++n_mtp;
      kmax = std::max(kmax, it.d + 1);
    }
    ++depth[size_t(it.c)];
    expect += it.cum;
    rows += 1;
    attn += (c.ctx + 1) / 1024.0;
    const double t = pc.predict(rows, attn) + (kmax > 0 ? draft_ms(kmax, n_mtp) : 0.0) + commit_ms;
    if (t > 0 && expect / t > best) best = expect / t, best_len = i + 1, best_e = expect, best_t = t;
  }
  for (size_t i = 0; i < best_len; ++i) ++plan.depth[size_t(items[i].c)];
  plan.expect = best_e;
  plan.ms = best_t;
  return plan;
}

}  // namespace espetero
