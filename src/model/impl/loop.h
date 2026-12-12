// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Layer repetition (docs/loops.md): LoadOptions::loop = "block:A-B:a[:n]".
// The checkpoint's layers A..B run n times (n >= 2, default 2); x_1 =
// block(h), x_{k+1} = block(x_k), h = x_{n-1} + a (x_n - x_{n-1}) (bucle.py
// hidden(), config block:A-B:a). Every visit is a virtual layer in m.layers:
// a copy of the Layer (the matrices and vectors are shared buffers) with its
// own index among the full / linear layers, so the slot pools sized from the
// config give each visit its own K/V and DeltaNet state. run_forest copies
// the residual after visit n - 1 and mixes after visit n (forest.h).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

#include "common.h"
#include "model.h"

namespace espetero::native {

struct LoopSpec {
  int lo = 0, hi = -1, visits = 2;
  float a = 1.0f;
};

// "block:A-B:a" or "block:A-B:a:n"; throws on anything else.
inline LoopSpec parse_loop_spec(const std::string& s) {
  LoopSpec r;
  auto bad = [&](const char* why) { fail("--loop '" + s + "': " + why + " (block:A-B:a[:n])"); };
  if (s.compare(0, 6, "block:") != 0) bad("only block repetition is supported");
  const std::string rest = s.substr(6);
  int lo = -1, hi = -1, n = 2, used = 0;
  float a = 0;
  const int k = std::sscanf(rest.c_str(), "%d-%d:%f%n", &lo, &hi, &a, &used);
  if (k != 3) bad("cannot parse");
  if (used < int(rest.size())) {
    int used2 = 0;
    if (rest[size_t(used)] != ':' || std::sscanf(rest.c_str() + used + 1, "%d%n", &n, &used2) != 1 ||
        used + 1 + used2 != int(rest.size()))
      bad("cannot parse the visit count");
  }
  if (lo < 0 || hi < lo) bad("need 0 <= A <= B");
  if (n < 2 || n > 16) bad("visit count n in [2, 16]");
  r.lo = lo, r.hi = hi, r.visits = n, r.a = a;
  return r;
}

// Expands m.layers / m.cfg after load_qwen35 and before the pools are sized.
inline void apply_loop(Model& m, const std::string& spec) {
  if (spec.empty() || spec == "none") return;
  Config& c = m.cfg;
  // The save and the mix sit in run_forest's shared layer loop: a family with its own layer code would
  // run the repeated layers without them (config.h loop_supported).
  if (!loop_supported(c))
    fail("--loop: the Qwen3.5-family text path only (not Qwen4-Exp, Gemma 4, Qwen3-Omni, LFM2, LingSante, Spark)");
  if (m.mtp.present) fail("--loop: load without the MTP head (--mtp none)");
  if (int(m.layers.size()) != c.L || int(c.linear.size()) != c.L) fail("--loop: layer table does not match the config");
  const LoopSpec ls = parse_loop_spec(spec);
  if (ls.hi >= c.L - 1) fail("--loop: the block must end before the last layer (B < " + std::to_string(c.L - 1) + ")");
  for (const Layer& L : m.layers)
    if (!L.post_norm) fail("--loop: layers without an MLP are not supported");
  std::vector<Layer> out;
  std::vector<int> src;
  std::vector<bool> lin;
  auto push = [&](int i) {
    out.push_back(m.layers[size_t(i)]);
    src.push_back(i);
    lin.push_back(c.linear[size_t(i)]);
  };
  Model::LoopPlan& P = m.loop;
  for (int i = 0; i < ls.lo; ++i) push(i);
  for (int v = 0; v < ls.visits; ++v) {
    for (int i = ls.lo; i <= ls.hi; ++i) push(i);
    if (v == ls.visits - 2) P.save_li = int(out.size()) - 1;
    if (v == ls.visits - 1) P.mix_li = int(out.size()) - 1;
  }
  for (int i = ls.hi + 1; i < c.L; ++i) push(i);
  int nf = 0, nl = 0;
  for (Layer& L : out) L.index_in_kind = L.linear ? nl++ : nf++;
  m.layers = std::move(out);
  c.L = int(m.layers.size());
  c.linear = lin;
  c.n_full = nf;
  c.n_linear = nl;
  P.on = true;
  P.lo = ls.lo, P.hi = ls.hi, P.visits = ls.visits, P.a = ls.a;
  P.src = std::move(src);
  P.spec = spec;
  std::fprintf(stderr, "[espetero] loop %s: layers %d-%d x %d, %d virtual layers (%d full, %d linear)\n", spec.c_str(),
               ls.lo, ls.hi, ls.visits, c.L, nf, nl);
}

}  // namespace espetero::native
