// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LoRA merges without a GPU (src/model/impl/lora.h): an mlx_lm.lora adapter
// (adapter_config.json "lora_parameters", adapters.safetensors with
// NAME.lora_a [in, r] and NAME.lora_b [r, out]) merged as
// W + scale (a b)^T, and an MLX affine matrix (packed U32 codes, fp16 scales
// and biases per group) dequantized and merged, both against a plain fp64
// reference computed here. Also the refusals: DoRA, full fine-tunes, a
// missing scale, an affine width the merge does not read. Tiny adapters are
// written to a temporary directory. No model, no GPU.
//   build/lora_mlx_test
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../src/model/impl/lora.h"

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
  std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}
// fp16 bytes of v; v is rounded in place to the values stored.
std::vector<uint8_t> f16_bytes(std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 2);
  for (size_t i = 0; i < v.size(); ++i) {
    const __fp16 h = __fp16(v[i]);
    v[i] = float(h);
    std::memcpy(b.data() + 2 * i, &h, 2);
  }
  return b;
}

void write_safetensors(const std::string& path, const std::vector<T>& ts) {
  std::string h = "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    std::string shape;
    for (size_t d = 0; d < ts[i].shape.size(); ++d) shape += (d ? "," : "") + std::to_string(ts[i].shape[d]);
    h += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + shape +
         "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].bytes.size()) + "]}";
    off += ts[i].bytes.size();
  }
  h += "}";
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = h.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(h.data(), std::streamsize(h.size()));
  for (const T& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
}

void write_text(const std::string& path, const std::string& s) { std::ofstream(path) << s; }

std::vector<float> randv(std::mt19937& g, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = d(g);
  return v;
}

bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// One mlx_lm adapter on `module` (a [in, r] fp32, b [r, out] fp16); a and b come back as stored.
void mlx_adapter(const std::string& dir, const std::string& module, int64_t in, int64_t out, int64_t r, double scale,
                 std::mt19937& g, std::vector<float>& a, std::vector<float>& b, const std::string& extra_cfg = "") {
  ::mkdir(dir.c_str(), 0755);
  a = randv(g, size_t(in * r), -0.5f, 0.5f);
  b = randv(g, size_t(r * out), -0.5f, 0.5f);
  std::vector<T> ts;
  ts.push_back({module + ".lora_a", "F32", {in, r}, f32_bytes(a)});
  ts.push_back({module + ".lora_b", "F16", {r, out}, f16_bytes(b)});
  write_safetensors(dir + "/adapters.safetensors", ts);
  char sc[64];
  std::snprintf(sc, sizeof sc, "%.17g", scale);
  write_text(dir + "/adapter_config.json", std::string("{\"fine_tune_type\": \"lora\", \"num_layers\": 4") + extra_cfg +
                                               ", \"lora_parameters\": {\"rank\": " + std::to_string(r) + ", \"scale\": " + sc +
                                               ", \"dropout\": 0.0}}");
}

// W [out, in] + scale (a b)^T in fp64.
std::vector<double> ref_merge(const std::vector<double>& w, const std::vector<float>& a, const std::vector<float>& b, int64_t in,
                              int64_t out, int64_t r, double scale) {
  std::vector<double> m = w;
  for (int64_t o = 0; o < out; ++o)
    for (int64_t i = 0; i < in; ++i) {
      double s = 0;
      for (int64_t k = 0; k < r; ++k) s += double(a[size_t(i * r + k)]) * double(b[size_t(k * out + o)]);
      m[size_t(o * in + i)] += scale * s;
    }
  return m;
}

double max_err(const std::vector<float>& got, const std::vector<double>& want) {
  double e = 0;
  for (size_t i = 0; i < got.size(); ++i) e = std::max(e, std::fabs(double(got[i]) - want[i]));
  return e;
}
}  // namespace

int main() {
  char tmpl[] = "/tmp/espetero_lora_mlx_XXXXXX";
  const char* root = ::mkdtemp(tmpl);
  if (!root) {
    std::perror("mkdtemp");
    return 1;
  }
  const std::string base = root;
  std::mt19937 g(1234);

  // 1. mlx_lm adapter on a dense fp32 matrix, both name prefixes.
  {
    const int64_t in = 10, out = 6, r = 3;
    const double scale = 2.5;
    const std::string dir = base + "/mlx1";
    std::vector<float> a, b;
    mlx_adapter(dir, "language_model.model.layers.0.self_attn.q_proj", in, out, r, scale, g, a, b);
    LoraAdapter ad(dir);
    check(ad.size() == 1, "one adapted matrix");
    const LoraAdapter::Pair* p = ad.find("model.language_model.layers.0.self_attn.q_proj.weight");
    check(p != nullptr, "language_model.model.layers.* maps to model.language_model.layers.*");
    if (p) {
      check(p->rank == r && p->mlx, "rank from lora_a, mlx layout");
      std::vector<float> w = randv(g, size_t(out * in), -1, 1);
      std::vector<double> w64(w.begin(), w.end());
      ad.merge(*p, w.data(), out, in);
      const double e = max_err(w, ref_merge(w64, a, b, in, out, r, scale));
      std::printf("mlx_lm merge, dense fp32: max |err| %.3g\n", e);
      check(e < 1e-5, "mlx_lm merge matches the fp64 reference");
      check(ad.merged == 1, "merge counted");
      std::vector<float> w2(size_t(out * in));
      check(throws([&] { ad.merge(*p, w2.data(), in, out); }), "a transposed matrix is refused");
    }
    const std::string dir2 = base + "/mlx2";
    mlx_adapter(dir2, "model.layers.3.mlp.down_proj", in, out, r, scale, g, a, b);
    LoraAdapter ad2(dir2);
    check(ad2.find("model.language_model.layers.3.mlp.down_proj.weight") != nullptr, "model.layers.* maps like PEFT's");
  }

  // 2. MLX affine matrices (2, 4, 8 bits) dequantized, then merged.
  for (const int bits : {4, 8, 2}) {
    const int64_t in = 128, out = 5, r = 4, group = bits == 8 ? 32 : 64;
    const double scale = 20.0;  // mlx_lm's default
    const int64_t groups = in / group, per = 32 / bits;
    std::uniform_int_distribution<uint32_t> cd(0, (1u << bits) - 1);
    std::vector<uint32_t> codes(size_t(out * in));
    for (uint32_t& c : codes) c = cd(g);
    std::vector<uint32_t> packed(size_t(out * in / per), 0);
    for (int64_t o = 0; o < out; ++o)
      for (int64_t i = 0; i < in; ++i)
        packed[size_t((o * in + i) / per)] |= codes[size_t(o * in + i)] << ((i % per) * bits);
    std::vector<float> sc = randv(g, size_t(out * groups), 0.001f, 0.05f), bi = randv(g, size_t(out * groups), -0.2f, 0.2f);
    const std::vector<uint8_t> scb = f16_bytes(sc), bib = f16_bytes(bi);
    std::vector<float> w(size_t(out * in));
    LoraAdapter::affine_dequantize(reinterpret_cast<const uint8_t*>(packed.data()), scb.data(), bib.data(), "F16", out, in, bits,
                                   int(group), w.data());
    std::vector<double> w64(size_t(out * in));
    for (int64_t o = 0; o < out; ++o)
      for (int64_t i = 0; i < in; ++i) {
        const size_t gi = size_t(o * groups + i / group);
        w64[size_t(o * in + i)] = double(sc[gi]) * double(codes[size_t(o * in + i)]) + double(bi[gi]);
      }
    const double ed = max_err(w, w64);
    check(ed < 1e-6, "affine dequantize matches w = scale q + bias (" + std::to_string(bits) + " bits)");
    const std::string dir = base + "/aff" + std::to_string(bits);
    std::vector<float> a, b;
    mlx_adapter(dir, "language_model.model.layers.1.self_attn.o_proj", in, out, r, scale, g, a, b);
    LoraAdapter ad(dir);
    const LoraAdapter::Pair* p = ad.find("model.language_model.layers.1.self_attn.o_proj.weight");
    check(p != nullptr, "affine adapter found");
    if (p) {
      ad.merge(*p, w.data(), out, in);
      const double e = max_err(w, ref_merge(w64, a, b, in, out, r, scale));
      std::printf("affine %d-bit dequantize %.3g, + mlx_lm merge: max |err| %.3g\n", bits, ed, e);
      check(e < 1e-4, "affine dequantize + mlx_lm merge match the fp64 reference (" + std::to_string(bits) + " bits)");
    }
  }

  // 3. Refusals.
  {
    std::vector<float> a, b;
    const std::string d1 = base + "/dora";
    mlx_adapter(d1, "model.layers.0.self_attn.q_proj", 8, 8, 2, 1.0, g, a, b);
    write_text(d1 + "/adapter_config.json", "{\"fine_tune_type\": \"dora\", \"lora_parameters\": {\"rank\": 2, \"scale\": 1.0}}");
    check(throws([&] { LoraAdapter x(d1); }), "DoRA (fine_tune_type dora) refused");
    write_text(d1 + "/adapter_config.json", "{\"fine_tune_type\": \"full\"}");
    check(throws([&] { LoraAdapter x(d1); }), "a full fine-tune refused");
    write_text(d1 + "/adapter_config.json", "{\"fine_tune_type\": \"lora\", \"lora_parameters\": {\"rank\": 2}}");
    check(throws([&] { LoraAdapter x(d1); }), "lora_parameters without a scale refused");
    std::vector<float> m = randv(g, 8, 0, 1);
    write_safetensors(d1 + "/adapters.safetensors",
                      {{"model.layers.0.self_attn.q_proj.lora_a", "F32", {2, 4}, f32_bytes(std::vector<float>(8, 0.f))},
                       {"model.layers.0.self_attn.q_proj.lora_b", "F32", {4, 2}, f32_bytes(std::vector<float>(8, 0.f))},
                       {"model.layers.0.self_attn.q_proj.m", "F32", {8}, f32_bytes(m)}});
    write_text(d1 + "/adapter_config.json", "{\"fine_tune_type\": \"lora\", \"lora_parameters\": {\"rank\": 4, \"scale\": 1.0}}");
    check(throws([&] { LoraAdapter x(d1); }), "a DoRA magnitude (.m) in a lora adapter refused");
    const std::string d2 = base + "/odd";
    mlx_adapter(d2, "model.layers.0.self_attn.q_proj", 8, 8, 2, 1.0, g, a, b);
    write_text(d2 + "/adapter_config.json", "{\"fine_tune_type\": \"lora\", \"lora_parameters\": {\"rank\": 2, \"scale\": \"20\"}}");
    check(throws([&] { LoraAdapter x(d2); }), "a scale that is not a number refused");
    write_text(d2 + "/adapter_config.json",
               "{\"fine_tune_type\": \"lora\", \"lora_parameters\": {\"rank\": 2, \"alpha\": 16, \"scale\": 10.0}}");
    check(throws([&] { LoraAdapter x(d2); }), "an older lora_parameters with alpha refused");
    write_text(d2 + "/adapter_config.json", "{\"fine_tune_type\": \"lora\", \"lora_parameters\": {\"rank\": 2, \"scale\": 1.0}}");
    check(!throws([&] { LoraAdapter x(d2); }), "the same adapter with a plain scale is read");
    write_safetensors(d2 + "/adapters.safetensors",
                      {{"model.layers.0.self_attn.q_proj.lora_a", "F32", {8, 2}, f32_bytes(std::vector<float>(16, 0.f))},
                       {"model.layers.0.self_attn.q_proj.lora_b", "F32", {2, 8}, f32_bytes(std::vector<float>(16, 0.f))},
                       {"model.layers.0.self_attn.k_proj.lora_b", "F32", {2, 8}, f32_bytes(std::vector<float>(16, 0.f))}});
    check(throws([&] { LoraAdapter x(d2); }), "a lora_b without its lora_a refused");
    std::vector<uint32_t> q(4, 0);
    std::vector<float> s1(2, 1.f);
    const std::vector<uint8_t> sb = f16_bytes(s1);
    std::vector<float> w(64);
    check(throws([&] {
            LoraAdapter::affine_dequantize(reinterpret_cast<const uint8_t*>(q.data()), sb.data(), sb.data(), "F16", 1, 32, 3, 32,
                                           w.data());
          }),
          "affine width 3 refused");
  }

  std::printf("lora_mlx_test: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
