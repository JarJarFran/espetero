// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// bitsandbytes NF4 matrices (hf_source.h, gguf.h GGML_NF4X) against numpy's
// dequantization of the same bytes (tests/ref/bnb_nf4_ref.py): the engine's
// 8-bit codes hold each NF4 level to within half a step of absmax / 127,
// plus the fp16 rounding of the group scale and bias.
//
//   python3 tests/ref/bnb_nf4_ref.py /tmp/nf4
//   build/bnb_nf4_test /tmp/nf4 model.language_model.layers.3.self_attn.k_proj.weight
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../src/model/impl/gguf.h"
#include "../src/model/impl/hf_source.h"

using namespace espetero::native;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s DIR HF_TENSOR_NAME\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1], hf = argv[2];
  // the MLX name the loaders ask for
  const std::string name = "language_model.model." + hf.substr(std::string("model.language_model.").size());
  // The same matrix with DIR/lora merged (lora.h): fp32 W + alpha / r B A against numpy's, exact but for
  // the order of the sums (relative 1e-5).
  {
    HFSource src(dir, dir + "/lora");
    const TensorView t = src.tensor(name);
    const int64_t n = t.shape[0] * t.shape[1];
    std::vector<float> ref(static_cast<size_t>(n));
    std::ifstream f(dir + "/lora/ref.f32", std::ios::binary);
    f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4));
    double max_err = 0;
    int64_t bad = 0;
    for (int64_t i = 0; i < n; ++i) {
      const float w = reinterpret_cast<const float*>(t.data)[i];
      const double err = std::fabs(double(w) - double(ref[size_t(i)]));
      max_err = std::max(max_err, err);
      bad += err > 1e-5 * std::max(1e-3, std::fabs(double(ref[size_t(i)])));
    }
    const bool ok = f && t.kind == TensorView::Dense && t.dtype == "F32" && bad == 0;
    std::printf("%s + LoRA (r 8, alpha 16): max |err| %.3g, %lld beyond 1e-5 relative%s\n", hf.c_str(), max_err, (long long)bad,
                ok ? "" : "  FAIL");
    if (!ok) return 1;
  }
  HFSource src(dir);
  if (!src.has(name)) {
    std::fprintf(stderr, "%s: not served\n", name.c_str());
    return 1;
  }
  const TensorView t = src.tensor(name);
  const auto [dtype, shape] = src.info(name);
  const int64_t rows = t.shape[0], cols = t.shape[1];
  std::vector<float> ref(size_t(rows * cols));
  std::ifstream f(dir + "/ref.f32", std::ios::binary);
  f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4));
  if (!f) {
    std::fprintf(stderr, "ref.f32: %lld floats expected\n", (long long)ref.size());
    return 2;
  }
  int fails = 0;
  if (t.kind != TensorView::GGUFQuant || t.gguf_type != kGgmlNF4X || dtype != "NF4" || shape != t.shape) {
    std::fprintf(stderr, "%s: not an NF4 view\n", name.c_str());
    ++fails;
  }
  const GGMLTypeInfo* ti = ggml_type_info(t.gguf_type);
  const int64_t row_bytes = cols / ti->block * ti->bytes, G = cols / ti->group;
  std::vector<uint8_t> codes(static_cast<size_t>(cols));
  std::vector<uint16_t> sc(static_cast<size_t>(G)), bi(static_cast<size_t>(G));
  double max_err = 0, sum_sq = 0, sum_ref = 0;
  int64_t bad = 0;
  for (int64_t r = 0; r < rows; ++r) {
    RowSink s{8, codes.data(), sc.data(), bi.data()};
    convert_row(t.gguf_type, t.data + r * row_bytes, cols, s);
    for (int64_t i = 0; i < cols; ++i) {
      const float s16 = f16_to_f32(sc[size_t(i / ti->group)]), b16 = f16_to_f32(bi[size_t(i / ti->group)]);
      const float w = s16 * float(codes[size_t(i)]) + b16, want = ref[size_t(r * cols + i)];
      const double err = std::fabs(double(w) - double(want));
      const double absmax = std::fabs(double(s16)) * 127.0;
      // the level's rounding to 1/127 of the absmax, and fp16 scale and bias (relative 2^-11 each)
      const double bound = absmax * (0.5 / 127.0) + (std::fabs(s16) * codes[size_t(i)] + std::fabs(b16)) * std::ldexp(1.0, -10) + 1e-7;
      if (err > bound && bad++ < 5)
        std::fprintf(stderr, "  row %lld col %lld: engine %g, numpy %g (code %u)\n", (long long)r, (long long)i, w, want, codes[size_t(i)]);
      max_err = std::max(max_err, err);
      sum_sq += err * err;
      sum_ref += double(want) * double(want);
    }
  }
  std::printf("%s: %lld x %lld NF4, max |err| %.3g, relative rms %.3g, %lld beyond the bound%s\n", hf.c_str(), (long long)rows,
              (long long)cols, max_err, std::sqrt(sum_sq / std::max(sum_ref, 1e-30)), (long long)bad, bad ? "  FAIL" : "");
  fails += bad != 0;
  std::printf("%s\n", fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
