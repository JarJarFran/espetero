// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Load-time checks of quantized safetensors views without a GPU
// (src/model/impl/tensors.h, SafetensorsSource::tensor): an MLX affine or EQ
// matrix whose scales / biases / super-scales do not cover every row, or
// whose biases differ from its scales in dtype, is refused with a message
// instead of being copied past the end of its data. Tiny checkpoints are
// written to a temporary directory. No model, no GPU.
//   build/weights_check_test
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../src/model/impl/tensors.h"

using namespace espetero;
using namespace espetero::native;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
  }
}

struct T {
  std::string name, dtype;
  std::vector<int64_t> shape;
};
size_t dtype_size(const std::string& d) {
  if (d == "U32" || d == "F32") return 4;
  if (d == "F16" || d == "BF16") return 2;
  return 1;
}

// A model directory with config.json and one model.safetensors of zeros.
std::string write_ckpt(const std::string& root, const std::string& name, const std::string& config,
                       const std::vector<T>& ts) {
  const std::string dir = root + "/" + name;
  ::mkdir(dir.c_str(), 0755);
  std::ofstream(dir + "/config.json") << config;
  std::string header = "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    size_t n = dtype_size(ts[i].dtype);
    std::string shape;
    for (size_t k = 0; k < ts[i].shape.size(); ++k) {
      n *= size_t(ts[i].shape[k]);
      shape += (k ? "," : "") + std::to_string(ts[i].shape[k]);
    }
    header += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" +
              shape + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}";
    off += n;
  }
  header += "}";
  std::ofstream f(dir + "/model.safetensors", std::ios::binary);
  const uint64_t hlen = header.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f << header;
  f << std::string(off, '\0');
  return dir;
}

std::string error_of(const std::string& dir, const std::string& tensor) {
  try {
    SafetensorsSource src(dir);
    (void)src.tensor(tensor);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

bool has(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }
}  // namespace

int main() {
  char tmpl[] = "/tmp/espetero-weights-XXXXXX";
  if (!::mkdtemp(tmpl)) return 2;
  const std::string root = tmpl;

  // MLX affine, 4 bits, group 64: weight [8, 128 / 8 = 16] U32 -> in 128, scales/biases [8, 2].
  const std::string mlx = R"({"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}})";
  auto mlx_ckpt = [&](const std::string& name, std::vector<int64_t> s_shape, std::vector<int64_t> z_shape,
                      const std::string& z_dtype) {
    return write_ckpt(root, name, mlx,
                      {{"m.weight", "U32", {8, 16}}, {"m.scales", "BF16", s_shape}, {"m.biases", z_dtype, z_shape}});
  };
  check(error_of(mlx_ckpt("mlx_ok", {8, 2}, {8, 2}, "BF16"), "m.weight").empty(), "mlx: a well-formed matrix loads");
  check(error_of(write_ckpt(root, "mlx_3d", mlx,
                            {{"m.weight", "U32", {2, 4, 16}}, {"m.scales", "BF16", {2, 4, 2}}, {"m.biases", "BF16", {2, 4, 2}}}),
                 "m.weight")
            .empty(),
        "mlx: stacked experts [E, out, in] load");
  std::string e = error_of(mlx_ckpt("mlx_short_s", {1, 2}, {1, 2}, "BF16"), "m.weight");
  check(has(e, "m: .scales [1, 2] does not have the weight's 8 rows"), "mlx: scales with too few rows: " + e);
  e = error_of(mlx_ckpt("mlx_short_z", {8, 2}, {1, 2}, "BF16"), "m.weight");
  check(has(e, "m: .biases (BF16 [1, 2]) differ from .scales (BF16 [8, 2])"), "mlx: biases with too few rows: " + e);
  e = error_of(mlx_ckpt("mlx_z_u8", {8, 2}, {8, 2}, "U8"), "m.weight");
  check(has(e, ".biases (U8 [8, 2]) differ"), "mlx: 1-byte biases: " + e);
  e = error_of(mlx_ckpt("mlx_z_f16", {8, 2}, {8, 2}, "F16"), "m.weight");
  check(has(e, ".biases (F16 [8, 2]) differ from .scales (BF16"), "mlx: biases dtype other than the scales': " + e);

  // bits / group_size 0 in config.json: refused before they divide anything (they were a SIGFPE).
  for (const char* q : {R"({"bits": 0, "group_size": 64})", R"({"bits": 4, "group_size": 0})", R"({"bits": 9, "group_size": 64})"}) {
    const std::string cfg = std::string(R"({"model_type": "qwen3_5", "quantization": )") + q + "}";
    e = error_of(write_ckpt(root, std::string("mlx_q") + std::to_string(checks), cfg,
                            {{"m.weight", "U32", {8, 16}}, {"m.scales", "BF16", {8, 2}}, {"m.biases", "BF16", {8, 2}}}),
                 "m.weight");
    check(has(e, "m: quantization bits") && has(e, "(bits 1 to 8, group_size at least 1)"), std::string("mlx: ") + q + ": " + e);
  }

  // EQ v2, 4 bits: weight [8, 64 * 4 / 32 = 8] U32 -> in 64, scales I8 [8, 4], super F16 [8, 1].
  const std::string eq = R"({"model_type": "qwen3_5", "eq_format": {"version": 2}, "quantization": {"bits": 4, "group_size": 16}})";
  auto eq_ckpt = [&](const std::string& name, std::vector<int64_t> s_shape, std::vector<int64_t> sup_shape) {
    return write_ckpt(root, name, eq, {{"m.weight", "U32", {8, 8}}, {"m.scales", "I8", s_shape}, {"m.super", "F16", sup_shape}});
  };
  check(error_of(eq_ckpt("eq_ok", {8, 4}, {8, 1}), "m.weight").empty(), "eq: a well-formed matrix loads");
  e = error_of(eq_ckpt("eq_short_s", {2, 4}, {8, 1}), "m.weight");
  check(has(e, "m: EQ .scales [2, 4] / .super [8, 1] do not have the weight's 8 rows"), "eq: scales with too few rows: " + e);
  e = error_of(eq_ckpt("eq_short_sup", {8, 4}, {1, 1}), "m.weight");
  check(has(e, "do not have the weight's 8 rows"), "eq: super with too few rows: " + e);
  e = error_of(eq_ckpt("eq_flat_sup", {8, 4}, {1}), "m.weight");
  check(has(e, "do not have the weight's 8 rows"), "eq: rank-1 super: " + e);

  std::system(("rm -rf '" + root + "'").c_str());
  if (failures) {
    std::fprintf(stderr, "weights_check_test: %d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("weights_check_test: %d checks ok\n", checks);
  return 0;
}
