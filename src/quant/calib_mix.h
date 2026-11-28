// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Calibration mixing for espetero quantize (--calib A:0.6,B:0.4): the weighted
// sum of statistics files of one model, the math of tools/calib_mix.py. Per
// matrix input the full E[x x^T] (H: or packed U:, in the first source's form)
// when every source has one, else the diagonals (D:); per-expert diagonals
// (E:), per-expert E[x x^T] (X:) and routing counts (N:) summed with the same
// weights. Weights are normalized to sum 1 and every element is summed in
// float64, sources in order, then rounded to float32. Metadata: ALIAS from the
// first source, tokens the weighted sum of the sources' token counts
// (truncated), source naming the weights and files, expert_weight kept when
// every source has the same one.
#pragma once

#include <string>
#include <vector>

namespace espetero::quant {

struct CalibSource {
  std::string paths;  // one statistics file, or its parts joined with '+'
  double weight = 1;  // normalized by calib_mix
};

// The sources of a --calib value written PATH:W[,PATH:W...]; empty when no
// item carries a weight (a plain file or comma-separated parts: read as one, as
// before). Fails when only some items carry one, on a negative weight, or when
// the weights do not sum to a finite number > 0.
std::vector<CalibSource> parse_calib_mix(const std::string& spec);

// The normalized weights w_j / sum: the sum as tools/calib_mix.py takes it,
// Python's sum() (compensated since Python 3.12; the plain sum for two
// weights). Fails unless the sum is finite and > 0.
std::vector<double> calib_mix_weights(const std::vector<CalibSource>& src);

// Writes the mix of `src` to `out` (one safetensors file). Fails, naming the
// file and tensor, when the sources are not statistics of the same model:
// another set of matrices, another width or expert count, a full per-expert
// E[x x^T] or routing counts in some sources only, another expert weighting
// (count / router) or another "model" in the metadata.
void calib_mix(const std::vector<CalibSource>& src, const std::string& out);

}  // namespace espetero::quant
