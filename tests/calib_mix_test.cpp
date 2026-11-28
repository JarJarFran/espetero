// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// --calib A:W,B:W (src/quant/calib_mix.cpp) on tiny synthetic statistics files written to DIR: the
// mixed tensors against the explicit weighted sums, normalization, a capture split in parts, the
// metadata, and the refusals (another width, another matrix, another expert weighting, weights).
// Leaves DIR/pa.safetensors, DIR/pb.safetensors and their 0.6 / 0.4 mix DIR/pmix.safetensors (H, U
// and D only) for tests/ref/calib_mix_check.py, which runs tools/calib_mix.py on the same files.
// usage: build/calib_mix_test DIR
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "../src/quant/calib_mix.h"
#include "../src/quant/st.h"

using namespace espetero::quant;

static int failures = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                   \
    }                                                               \
  } while (0)

struct Ten {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> v;
};

static std::vector<float> fill(size_t n, float seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = seed + 0.37f * float(i) - 0.011f * float(i * i % 7);
  return v;
}

static std::vector<float> sym(size_t C, float seed) {  // symmetric C x C
  std::vector<float> v(C * C);
  for (size_t i = 0; i < C; ++i)
    for (size_t j = i; j < C; ++j) v[i * C + j] = v[j * C + i] = seed + 0.5f * float(i) + 0.13f * float(j) + float(i == j);
  return v;
}

static std::vector<float> pack(const std::vector<float>& H, size_t C) {
  std::vector<float> u;
  for (size_t i = 0; i < C; ++i)
    for (size_t j = i; j < C; ++j) u.push_back(H[i * C + j]);
  return u;
}

static void save(const std::string& path, const std::vector<Ten>& ts, const std::map<std::string, std::string>& meta) {
  std::vector<std::pair<StTensor, const void*>> v;
  for (const Ten& t : ts) v.push_back({{t.name, "F32", t.shape}, t.v.data()});
  st_save(path, v, meta);
}

static std::vector<float> get(const StFile& f, const std::string& k) {
  if (!f.has(k)) {
    std::fprintf(stderr, "FAIL: %s missing\n", k.c_str());
    ++failures;
    return {};
  }
  const auto& e = f.at(k);
  const float* p = reinterpret_cast<const float*>(e.data);
  return std::vector<float>(p, p + e.nbytes / 4);
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
}

// float(0 + w0 a + w1 b), each product and sum rounded on its own (tools/calib_mix.py's float64 sum)
static float mix2(double w0, float a, double w1, float b) {
  volatile double p0 = w0 * double(a), p1 = w1 * double(b);
  volatile double s = 0.0 + p0;
  s = s + p1;
  return float(s);
}

static bool refuses(const std::function<void()>& f, const char* what) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool ok = std::strstr(e.what(), what) != nullptr;
    if (!ok) std::fprintf(stderr, "refusal without \"%s\": %s\n", what, e.what());
    return ok;
  }
  return false;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: calib_mix_test DIR\n");
    return 2;
  }
  const std::string D = argv[1];
  const size_t C = 8, E = 3, Ce = 4;
  const double wa = 0.6, wb = 0.4;

  // Sources: m.a full (H in both), m.u full (U in A, H in B), m.c diagonal in both, m.d full in A only;
  // stacked experts' E (diagonals), X (per-expert E[x x^T]) and N (routing counts).
  const std::vector<float> Ha = sym(C, 1), Hb = sym(C, 3), Ua = sym(C, 2), Ub = sym(C, 5), Da = fill(C, 0.5f), Db = fill(C, 2.5f),
                           Dda = sym(C, 7), Ddb = fill(C, 4.25f);
  const std::vector<float> Ea = fill(E * Ce, 1.5f), Eb = fill(E * Ce, 0.25f), Xa = fill(E * Ce * Ce, 0.75f),
                           Xb = fill(E * Ce * Ce, 1.25f), Na = {10, 20, 30}, Nb = {1, 2, 3};
  const std::vector<int64_t> sq = {int64_t(C), int64_t(C)}, vec = {int64_t(C)}, tri = {int64_t(C * (C + 1) / 2)};
  const std::string alias = "{\"m.a2\": \"m.a\"}";
  const std::vector<Ten> dense_a = {{"H:m.a", sq, Ha}, {"U:m.u", tri, pack(Ua, C)}, {"D:m.c", vec, Da}, {"H:m.d", sq, Dda}};
  const std::vector<Ten> dense_b = {{"H:m.a", sq, Hb}, {"H:m.u", sq, Ub}, {"D:m.c", vec, Db}, {"D:m.d", vec, Ddb}};
  const std::vector<Ten> exp_a = {{"E:x.gate_proj", {int64_t(E), int64_t(Ce)}, Ea},
                                  {"X:x.gate_proj", {int64_t(E), int64_t(Ce), int64_t(Ce)}, Xa},
                                  {"N:x.gate_proj", {int64_t(E)}, Na}};
  const std::vector<Ten> exp_b = {{"E:x.gate_proj", {int64_t(E), int64_t(Ce)}, Eb},
                                  {"X:x.gate_proj", {int64_t(E), int64_t(Ce), int64_t(Ce)}, Xb},
                                  {"N:x.gate_proj", {int64_t(E)}, Nb}};
  // The pair tools/calib_mix.py reads (dense statistics only, no expert weighting)
  save(D + "/pa.safetensors", dense_a, {{"ALIAS", alias}, {"tokens", "1000"}, {"source", "test"}});
  save(D + "/pb.safetensors", dense_b, {{"ALIAS", "{}"}, {"tokens", "2000"}, {"source", "test"}});
  // With experts, router-weighted; A also split in two parts
  std::vector<Ten> all_a = dense_a, all_b = dense_b;
  all_a.insert(all_a.end(), exp_a.begin(), exp_a.end());
  all_b.insert(all_b.end(), exp_b.begin(), exp_b.end());
  const std::map<std::string, std::string> ma = {{"ALIAS", alias}, {"tokens", "1000"}, {"expert_weight", "router"}},
                                           mb = {{"ALIAS", "{}"}, {"tokens", "2000"}, {"expert_weight", "router"}};
  save(D + "/a.safetensors", all_a, ma);
  save(D + "/b.safetensors", all_b, mb);
  save(D + "/a1.safetensors", {all_a[0], all_a[1]}, ma);
  save(D + "/a2.safetensors", {all_a.begin() + 2, all_a.end()}, {{"ALIAS", "{\"m.c2\": \"m.c\"}"}, {"tokens", "1000"}, {"expert_weight", "router"}});

  // Parsing
  CHECK(parse_calib_mix("").empty());
  CHECK(parse_calib_mix("none").empty());
  CHECK(parse_calib_mix("x.safetensors").empty());
  CHECK(parse_calib_mix("x-0-32.safetensors,x-32-64.safetensors").empty());  // parts, read as one (as before)
  {
    const auto m = parse_calib_mix("a.safetensors:3,p1.safetensors+p2.safetensors:2");
    CHECK(m.size() == 2 && m[0].paths == "a.safetensors" && m[0].weight == 3 && m[1].paths == "p1.safetensors+p2.safetensors" &&
          m[1].weight == 2);
  }
  CHECK(refuses([] { parse_calib_mix("a.safetensors:0.5,b.safetensors"); }, "has none"));
  CHECK(refuses([] { parse_calib_mix("a.safetensors:-1,b.safetensors:2"); }, ">= 0"));
  CHECK(refuses([] { parse_calib_mix("a.safetensors:0,b.safetensors:0"); }, "finite number > 0"));
  CHECK(refuses([] { parse_calib_mix("a.safetensors:1e308,b.safetensors:1e308"); }, "finite number > 0"));
  {  // the weights normalized as tools/calib_mix.py does: by Python's sum() (compensated since 3.12),
     // 0.1 + 0.2 + 0.3 = 0.6 there, 0.6000000000000001 summed left to right
    const auto w = calib_mix_weights(parse_calib_mix("a:0.1,b:0.2,c:0.3"));
    CHECK(w.size() == 3 && w[0] == 0.1 / 0.6 && w[1] == 0.2 / 0.6 && w[2] == 0.3 / 0.6);
    CHECK(w[0] == 0.16666666666666669 && w[1] == 0.33333333333333337 && w[2] == 0.5);  // numpy's, Python 3.13
    const auto w2 = calib_mix_weights(parse_calib_mix("a:0.6,b:0.4"));
    CHECK(w2.size() == 2 && w2[0] == 0.6 && w2[1] == 0.4);
  }

  // The mix against the explicit sums
  calib_mix(parse_calib_mix(D + "/a.safetensors:0.6," + D + "/b.safetensors:0.4"), D + "/mix.safetensors");
  {
    const StFile f(D + "/mix.safetensors");
    std::vector<float> e(C * C);
    for (size_t i = 0; i < C * C; ++i) e[i] = mix2(wa, Ha[i], wb, Hb[i]);
    CHECK(same_bits(get(f, "H:m.a"), e));
    for (size_t i = 0; i < C * C; ++i) e[i] = mix2(wa, Ua[i], wb, Ub[i]);
    CHECK(same_bits(get(f, "U:m.u"), pack(e, C)));  // the first source's form (packed)
    CHECK(f.at("U:m.u").shape == tri);
    std::vector<float> d(C);
    for (size_t i = 0; i < C; ++i) d[i] = mix2(wa, Da[i], wb, Db[i]);
    CHECK(same_bits(get(f, "D:m.c"), d));
    for (size_t i = 0; i < C; ++i) d[i] = mix2(wa, Dda[i * C + i], wb, Ddb[i]);  // full in A only: the diagonals
    CHECK(same_bits(get(f, "D:m.d"), d));
    CHECK(!f.has("H:m.d"));
    for (const auto& [k, va, vb] : {std::tuple{"E:x.gate_proj", &Ea, &Eb}, std::tuple{"X:x.gate_proj", &Xa, &Xb},
                                    std::tuple{"N:x.gate_proj", &Na, &Nb}}) {
      std::vector<float> x(va->size());
      for (size_t i = 0; i < x.size(); ++i) x[i] = mix2(wa, (*va)[i], wb, (*vb)[i]);
      CHECK(same_bits(get(f, k), x));
    }
    CHECK(f.at("X:x.gate_proj").shape == (std::vector<int64_t>{int64_t(E), int64_t(Ce), int64_t(Ce)}));
    CHECK(f.entries().size() == 7);
    const auto& m = f.metadata();
    CHECK(m.at("tokens") == "1400");
    CHECK(m.at("ALIAS") == alias);
    CHECK(m.at("expert_weight") == "router");
    CHECK(m.at("source") == "calib_mix 0.6000:a.safetensors 0.4000:b.safetensors");
    // Sanity against the float sum: within a rounding of 0.6 a + 0.4 b
    CHECK(std::fabs(get(f, "H:m.a")[9] - (0.6f * Ha[9] + 0.4f * Hb[9])) < 1e-5f);
  }
  // Weights normalized: 3:2 is 0.6:0.4; A in two parts is A
  calib_mix(parse_calib_mix(D + "/a1.safetensors+" + D + "/a2.safetensors:3," + D + "/b.safetensors:2"), D + "/mix2.safetensors");
  {
    const StFile f(D + "/mix.safetensors"), g(D + "/mix2.safetensors");
    CHECK(f.entries().size() == g.entries().size());
    for (const auto& [k, e] : f.entries()) CHECK(same_bits(get(f, k), get(g, k)));
    CHECK(g.metadata().at("tokens") == "1400");
    CHECK(g.metadata().at("source") == "calib_mix 0.6000:a1.safetensors,a2.safetensors 0.4000:b.safetensors");
    CHECK(g.metadata().at("ALIAS").find("m.c2") != std::string::npos && g.metadata().at("ALIAS").find("m.a2") != std::string::npos);
  }
  // A mix of one source is the source
  calib_mix(parse_calib_mix(D + "/a.safetensors:1"), D + "/mix1.safetensors");
  {
    const StFile f(D + "/mix1.safetensors"), a(D + "/a.safetensors");
    for (const auto& [k, e] : a.entries()) CHECK(same_bits(get(f, k), get(a, k)));
  }
  // The pair for tools/calib_mix.py
  calib_mix(parse_calib_mix(D + "/pa.safetensors:0.6," + D + "/pb.safetensors:0.4"), D + "/pmix.safetensors");

  // Refusals: not the same model, another expert weighting, the output a source
  std::vector<Ten> wide = all_b;
  wide[2] = {"D:m.c", {int64_t(C + 8)}, fill(C + 8, 1)};
  save(D + "/wide.safetensors", wide, mb);
  std::vector<Ten> fewer(all_b.begin() + 1, all_b.end());
  save(D + "/fewer.safetensors", fewer, mb);
  std::vector<Ten> more = all_b;
  more.push_back({"D:m.extra", vec, Db});
  save(D + "/more.safetensors", more, mb);
  std::vector<Ten> nox = all_b;
  nox.erase(nox.begin() + 5);  // X:x.gate_proj
  save(D + "/nox.safetensors", nox, mb);
  std::vector<Ten> eshape = all_b;
  eshape[4] = {"E:x.gate_proj", {int64_t(E + 1), int64_t(Ce)}, fill((E + 1) * Ce, 1)};
  save(D + "/eshape.safetensors", eshape, mb);
  save(D + "/count.safetensors", all_b, {{"ALIAS", "{}"}, {"tokens", "2000"}});
  save(D + "/ma.safetensors", all_a, {{"ALIAS", "{}"}, {"tokens", "1"}, {"expert_weight", "router"}, {"model", "Qwen3.5-9B"}});
  save(D + "/mb.safetensors", all_b, {{"ALIAS", "{}"}, {"tokens", "1"}, {"expert_weight", "router"}, {"model", "Qwen3.5-4B"}});
  const std::string A = D + "/a.safetensors:1,";
  const std::string o = D + "/never.safetensors";
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/wide.safetensors:1"), o); }, "m.c has 8 inputs"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/fewer.safetensors:1"), o); }, "has nothing for m.a"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/more.safetensors:1"), o); }, "has m.extra"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/nox.safetensors:1"), o); }, "has no X:x.gate_proj"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/eshape.safetensors:1"), o); }, "E:x.gate_proj is [3, 4]"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/count.safetensors:1"), o); }, "weighted router"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(D + "/ma.safetensors:1," + D + "/mb.safetensors:1"), o); }, "model Qwen3.5-9B"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/b.safetensors:1"), D + "/b.safetensors"); }, "is a source"));
  CHECK(refuses([&] { calib_mix(parse_calib_mix(A + D + "/missing.safetensors:1"), o); }, "missing.safetensors"));
  {
    FILE* f = std::fopen(o.c_str(), "rb");
    CHECK(f == nullptr);  // nothing written on a refusal
    if (f) std::fclose(f);
  }

  if (failures) {
    std::fprintf(stderr, "calib_mix_test: %d failures\n", failures);
    return 1;
  }
  std::printf("calib_mix_test: ok\n");
  return 0;
}
