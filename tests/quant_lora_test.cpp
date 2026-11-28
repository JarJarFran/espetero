// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero quantize --lora: the encoder's fp32 copy of a matrix (HfSrc::f32 =
// the dense values of HFSource::tensor with the adapter, quantize.cpp) on a
// tiny synthetic checkpoint written here, against W + s B A computed here in
// double: s = alpha / r, rsLoRA's alpha / sqrt(r), rank_pattern and
// alpha_pattern by module. Matrices the adapter does not name stay the BF16
// values bit for bit; adapters lora.h refuses are refused. CPU only.
//
//   build/quant_lora_test [SCRATCH_DIR]
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../src/model/impl/hf_source.h"

using namespace espetero::native;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  failures += ok ? 0 : 1;
}

uint16_t to_bf16(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
float from_bf16(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct T {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_st(const std::string& path, const std::vector<T>& ts) {
  std::string h = "{";
  size_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    std::string sh;
    for (size_t d = 0; d < ts[i].shape.size(); ++d) sh += (d ? "," : "") + std::to_string(ts[i].shape[d]);
    h += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + sh +
         "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].bytes.size()) + "]}";
    off += ts[i].bytes.size();
  }
  h += "}";
  while (h.size() % 8) h.push_back(' ');
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = h.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(h.data(), std::streamsize(h.size()));
  for (const T& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
}

std::mt19937 rng(1234);
std::vector<float> randn(size_t n, float sd) {
  std::normal_distribution<float> d(0, sd);
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  return v;
}
T bf16_tensor(const std::string& name, std::vector<int64_t> shape, std::vector<float>& vals) {
  T t{name, "BF16", shape, {}};
  t.bytes.resize(vals.size() * 2);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t b = to_bf16(vals[i]);
    vals[i] = from_bf16(b);  // the value the checkpoint holds
    std::memcpy(t.bytes.data() + 2 * i, &b, 2);
  }
  return t;
}
T f32_tensor(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
  T t{name, "F32", shape, {}};
  t.bytes.resize(vals.size() * 4);
  std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

void write_text(const std::string& path, const std::string& s) { std::ofstream(path) << s; }

// The encoder's rows of `mlx` (HfSrc::f32: every value of the served view as fp32).
std::vector<float> encoder_rows(const HFSource& src, const std::string& mlx, std::vector<int64_t>& shape) {
  const TensorView t = src.tensor(mlx);
  shape = t.shape;
  size_t n = 1;
  for (int64_t d : t.shape) n *= size_t(d);
  std::vector<float> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = dense_at(t.data, t.dtype, i);
  return w;
}

}  // namespace

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : "";
  if (root.empty()) {
    const char* tmp = std::getenv("TMPDIR");
    std::string tpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/quant_lora_test.XXXXXX";
    std::vector<char> b(tpl.begin(), tpl.end());
    b.push_back(0);
    if (!::mkdtemp(b.data())) {
      std::perror("mkdtemp");
      return 2;
    }
    root = b.data();
  }
  const std::string model = root + "/model", ad = root + "/adapter", dora = root + "/dora";
  for (const std::string& d : {model, ad, dora}) ::mkdir(d.c_str(), 0755);

  // The checkpoint: an embedding and three attention matrices of layer 0, BF16, Hugging Face names.
  const int64_t H = 16, Q = 24, KV = 8, V = 32;
  std::vector<float> emb = randn(size_t(V * H), 0.02f), wq = randn(size_t(Q * H), 0.05f), wk = randn(size_t(KV * H), 0.05f),
                     wv = randn(size_t(KV * H), 0.05f);
  const std::string pre = "model.language_model.layers.0.self_attn.";
  write_st(model + "/model.safetensors", {bf16_tensor("model.language_model.embed_tokens.weight", {V, H}, emb),
                                          bf16_tensor(pre + "q_proj.weight", {Q, H}, wq),
                                          bf16_tensor(pre + "k_proj.weight", {KV, H}, wk),
                                          bf16_tensor(pre + "v_proj.weight", {KV, H}, wv)});
  write_text(model + "/config.json",
             "{\"architectures\":[\"Qwen3_5ForConditionalGeneration\"],\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":"
             "\"qwen3_5_text\",\"hidden_size\":16,\"num_hidden_layers\":1,\"vocab_size\":32}}");

  // The adapter: q_proj rank 4 (rank_pattern 4, alpha_pattern 12), k_proj the default rank 2 and alpha 6, rsLoRA;
  // A F32, B BF16 (as PEFT saves a bf16 fine-tune's B), text-only names (model.layers.*).
  const int64_t rq = 4, rk = 2;
  std::vector<float> aq = randn(size_t(rq * H), 0.1f), bq = randn(size_t(Q * rq), 0.1f), ak = randn(size_t(rk * H), 0.1f),
                     bk = randn(size_t(KV * rk), 0.1f);
  const std::string apre = "base_model.model.model.layers.0.self_attn.";
  write_st(ad + "/adapter_model.safetensors",
           {f32_tensor(apre + "q_proj.lora_A.weight", {rq, H}, aq), bf16_tensor(apre + "q_proj.lora_B.weight", {Q, rq}, bq),
            f32_tensor(apre + "k_proj.lora_A.weight", {rk, H}, ak), bf16_tensor(apre + "k_proj.lora_B.weight", {KV, rk}, bk)});
  write_text(ad + "/adapter_config.json",
             "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":6,\"use_rslora\":true,\"rank_pattern\":{\"q_proj\":4},"
             "\"alpha_pattern\":{\"q_proj\":12},\"target_modules\":[\"q_proj\",\"k_proj\"]}");

  HFSource src(model, ad);
  const std::string mlx = "language_model.model.layers.0.self_attn.";
  auto merged_ok = [&](const std::string& m, const std::vector<float>& W, const std::vector<float>& A, const std::vector<float>& B,
                       int64_t out, int64_t r, double s) {
    std::vector<int64_t> shape;
    const std::vector<float> w = encoder_rows(src, mlx + m + ".weight", shape);
    double max_rel = 0;
    for (int64_t o = 0; o < out; ++o)
      for (int64_t i = 0; i < H; ++i) {
        double ref = W[size_t(o * H + i)];
        for (int64_t k = 0; k < r; ++k) ref += s * double(B[size_t(o * r + k)]) * double(A[size_t(k * H + i)]);
        max_rel = std::max(max_rel, std::fabs(double(w[size_t(o * H + i)]) - ref) / std::max(1e-3, std::fabs(ref)));
      }
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s: W + %.4g B A (shape [%lld, %lld]), max rel err %.2g", m.c_str(), s, (long long)shape[0],
                  (long long)shape[1], max_rel);
    check(shape == std::vector<int64_t>{out, H} && max_rel < 1e-5, buf);
  };
  merged_ok("q_proj", wq, aq, bq, Q, rq, 12.0 / std::sqrt(4.0));  // alpha_pattern / sqrt(rank_pattern)
  merged_ok("k_proj", wk, ak, bk, KV, rk, 6.0 / std::sqrt(2.0));  // lora_alpha / sqrt(r)
  {
    std::vector<int64_t> shape;
    const std::vector<float> w = encoder_rows(src, mlx + "v_proj.weight", shape);
    check(w == wv, "v_proj (not adapted): the BF16 values bit for bit");
  }
  check(src.info(mlx + "q_proj.weight").first == "F32" && src.info(mlx + "v_proj.weight").first == "BF16",
        "info: adapted matrices served as F32, the rest as stored");
  {  // without the adapter the same matrix is the checkpoint's
    HFSource plain(model);
    std::vector<int64_t> shape;
    check(encoder_rows(plain, mlx + "q_proj.weight", shape) == wq, "no --lora: q_proj unchanged");
  }

  // Refusals: DoRA (on a matrix the checkpoint has, so only the DoRA flag can refuse it; the same
  // files without the flag are accepted), and an adapter naming a matrix the checkpoint does not have.
  auto refused = [&](const std::string& dir, const std::string& why) {
    try {
      HFSource s(model, dir);
    } catch (const std::exception& e) {
      return why.empty() || std::string(e.what()).find(why) != std::string::npos;
    }
    return false;
  };
  write_st(dora + "/adapter_model.safetensors",
           {f32_tensor(apre + "q_proj.lora_A.weight", {rk, H}, ak), f32_tensor(apre + "q_proj.lora_B.weight", {Q, rk}, std::vector<float>(size_t(Q * rk), 0.f))});
  write_text(dora + "/adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4,\"use_dora\":true}");
  check(refused(dora, "DoRA"), "a DoRA adapter is refused (as DoRA)");
  write_text(dora + "/adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4}");
  check(!refused(dora, ""), "the same adapter without use_dora is accepted");
  write_st(dora + "/adapter_model.safetensors",
           {f32_tensor(apre + "o_proj.lora_A.weight", {rk, H}, ak), f32_tensor(apre + "o_proj.lora_B.weight", {H, rk}, std::vector<float>(size_t(H * rk), 0.f))});
  check(refused(dora, "o_proj"), "an adapter on a matrix the checkpoint lacks (o_proj) is refused");

  std::printf("%s\n", failures ? "quant_lora_test: FAILED" : "quant_lora_test: all passed");
  return failures ? 1 : 0;
}
