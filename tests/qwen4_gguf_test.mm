// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Qwen4-35B-A3B GGUF pieces without a model (CPU only):
//  * GGUFSource splits llama.cpp b13263's fused qwen4exp matrices by rows (a tiny GGUF written to a temporary
//    file: attn_qkv_gate, ssm_beta_alpha, hc_attn_down_inject as F32 with known values), and names whose parts
//    are absent stay absent;
//  * ngram_read_row decodes per_layer_token_embd rows of IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 blocks as
//    ggml's dequantize_row_* does (reference values computed here from the block fields).
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../src/model/impl/gguf.h"
#include "../src/model/impl/qwen4_io.h"

using namespace espetero::native;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// ---------------------------------------------------------------- a tiny GGUF
struct W {
  std::string b;
  void u32(uint32_t v) { b.append((const char*)&v, 4); }
  void u64(uint64_t v) { b.append((const char*)&v, 8); }
  void str(const std::string& s) { u64(s.size()); b += s; }
};

static std::string write_gguf() {
  struct T { std::string name; int64_t cols, rows; };
  const std::vector<T> ts = {{"token_embd.weight", 4, 8},
                             {"blk.0.attn_qkv_gate.weight", 4, 6},    // qkv 4 rows | z 2 rows (ssm.inner_size 2)
                             {"blk.0.ssm_beta_alpha.weight", 4, 4},   // beta 2 | alpha 2
                             {"blk.0.hc_attn_down_inject.weight", 4, 5}};  // down 4 | inject 1 (hyper_connection.count)
  W w;
  w.b = "GGUF";
  w.u32(3);
  w.u64(ts.size());
  w.u64(4);
  w.str("general.architecture"); w.u32(8); w.str("qwen4exp");
  w.str("qwen4exp.ssm.inner_size"); w.u32(4); w.u32(2);
  w.str("qwen4exp.hyper_connection.count"); w.u32(4); w.u32(1);
  w.str("qwen4exp.block_count"); w.u32(4); w.u32(1);
  uint64_t off = 0;
  for (const T& t : ts) {
    w.str(t.name);
    w.u32(2);
    w.u64(uint64_t(t.cols));
    w.u64(uint64_t(t.rows));
    w.u32(GGML_F32);
    w.u64(off);
    off += uint64_t(t.cols * t.rows * 4);
    off = (off + 31) / 32 * 32;
  }
  while (w.b.size() % 32) w.b.push_back('\0');
  const size_t base = w.b.size();
  off = 0;
  for (size_t k = 0; k < ts.size(); ++k) {
    w.b.resize(base + off, '\0');
    for (int64_t i = 0; i < ts[k].cols * ts[k].rows; ++i) {
      const float v = float(k * 1000 + i);  // tensor k, element i (row-major [rows][cols])
      w.b.append((const char*)&v, 4);
    }
    off += uint64_t(ts[k].cols * ts[k].rows * 4);
    off = (off + 31) / 32 * 32;
  }
  w.b.resize(base + off, '\0');
  char path[] = "/tmp/qwen4_gguf_test_XXXXXX";
  const int fd = ::mkstemp(path);
  if (fd < 0) std::exit(2);
  ::close(fd);
  std::ofstream(path, std::ios::binary).write(w.b.data(), std::streamsize(w.b.size()));
  return path;
}

static void test_fused() {
  const std::string path = write_gguf();
  {
    GGUFSource src(path);
    const std::string L = "language_model.model.layers.0.";
    auto rows_of = [&](const std::string& name, int k, int64_t row0, int64_t rows) {
      if (!src.has(name)) return check(false, name + " present");
      const TensorView v = src.tensor(name);
      bool ok = v.shape.size() == 2 && v.shape[0] == rows && v.shape[1] == 4 && v.nbytes == size_t(rows * 16);
      const float* f = (const float*)v.data;
      for (int64_t i = 0; ok && i < rows * 4; ++i) ok = f[i] == float(k * 1000 + row0 * 4 + i);
      check(ok, name + ": rows " + std::to_string(row0) + ".." + std::to_string(row0 + rows) + " of the fused tensor");
    };
    rows_of(L + "linear_attn.in_proj_qkv.weight", 1, 0, 4);
    rows_of(L + "linear_attn.in_proj_z.weight", 1, 4, 2);
    rows_of(L + "linear_attn.in_proj_b.weight", 2, 0, 2);
    rows_of(L + "linear_attn.in_proj_a.weight", 2, 2, 2);
    rows_of(L + "attn_hyper_connection.input_mix_weight_down.weight", 3, 0, 4);
    rows_of(L + "attn_hyper_connection.block_inject_weight.weight", 3, 4, 1);
    check(!src.has(L + "mlp_hyper_connection.block_inject_weight.weight"), "a part without its fused tensor is absent");
  }
  ::unlink(path.c_str());
}

// ---------------------------------------------------------------- n-gram rows
static float h(uint16_t x) { return f16_to_f32(x); }

static void test_ngram() {
  std::mt19937 rng(7);
  const int width = 128, nb = width / 32;
  for (int type : {GGML_IQ4_NL, GGML_Q4_0, GGML_Q4_1, GGML_Q5_0, GGML_Q5_1, GGML_Q8_0}) {
    const GGMLTypeInfo* ti = ggml_type_info(type);
    const int rows = 5;
    std::vector<uint8_t> data(size_t(16 + rows * nb * ti->bytes));
    for (auto& c : data) c = uint8_t(rng());
    const size_t base = 16;  // the tensor's offset in the "file"
    // fp16 d (and m) kept small and finite
    for (int r = 0; r < rows; ++r)
      for (int b = 0; b < nb; ++b) {
        uint8_t* x = data.data() + base + size_t(r * nb + b) * size_t(ti->bytes);
        const uint16_t d = f32_to_f16_bits(0.01f * float(1 + (rng() % 50))), m = f32_to_f16_bits(-0.2f * float(rng() % 5));
        std::memcpy(x, &d, 2);
        if (type == GGML_Q4_1 || type == GGML_Q5_1) std::memcpy(x + 2, &m, 2);
      }
    NgramTable T;
    T.fmt = 1;
    T.gg = type;
    T.width = width;
    T.rows = T.shard_rows = rows;
    T.scale = 1.0f;
    NgramTable::Shard S;
    S.file = 0;
    S.w = base;
    T.shards.push_back(S);
    T.maps.push_back(data.data());
    T.fds.push_back(-1);
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
      __fp16 got[128];
      ngram_read_row(T, r, got);
      for (int b = 0; b < nb; ++b) {
        const uint8_t* x = data.data() + base + size_t(r * nb + b) * size_t(ti->bytes);
        uint16_t du, mu = 0;
        std::memcpy(&du, x, 2);
        std::memcpy(&mu, x + 2, 2);
        const float d = h(du), m = h(mu);
        for (int j = 0; j < 32; ++j) {
          float want = 0;
          const int lo = j < 16, jj = j % 16;
          switch (type) {
            case GGML_IQ4_NL: want = d * float(kIQ4NL[lo ? x[2 + jj] & 15 : x[2 + jj] >> 4]); break;
            case GGML_Q8_0: want = d * float(int8_t(x[2 + j])); break;
            case GGML_Q4_0: want = d * float((lo ? x[2 + jj] & 15 : x[2 + jj] >> 4) - 8); break;
            case GGML_Q4_1: want = d * float(lo ? x[4 + jj] & 15 : x[4 + jj] >> 4) + m; break;
            case GGML_Q5_0:
            case GGML_Q5_1: {
              const bool one = type == GGML_Q5_1;
              uint32_t qh;
              std::memcpy(&qh, x + (one ? 4 : 2), 4);
              const uint8_t* qs = x + (one ? 8 : 6);
              const int q = (lo ? qs[jj] & 15 : qs[jj] >> 4) | int(((qh >> j) & 1) << 4);  // bit j of qh is value j's
              want = one ? d * float(q) + m : d * float(q - 16);
              break;
            }
          }
          const double err = std::fabs(double(got[b * 32 + j]) - double(__fp16(want)));
          worst = std::max(worst, err);
        }
      }
    }
    check(worst == 0.0, std::string("n-gram rows of ") + ti->name + " blocks as ggml decodes them (worst |diff| " +
                            std::to_string(worst) + ")");
  }
}

int main() {
  test_fused();
  test_ngram();
  std::printf(failures ? "%d failure(s)\n" : "passed (0 failures)\n", failures);
  return failures ? 1 : 0;
}
