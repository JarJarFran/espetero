// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "calib_mix.h"

#include <limits.h>
#include <stdlib.h>

#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>

#include "st.h"

// Products and sums rounded one by one (no fused multiply-add): the float64
// sums of tools/calib_mix.py (numpy), bit for bit.
#pragma clang fp contract(off)

namespace espetero::quant {

namespace {

struct T {  // one statistics tensor of a source
  char kind = 0;
  const float* p = nullptr;
  std::vector<int64_t> shape;
  size_t C = 0;  // input width (H, U, D)
  std::string file;
};

struct Src {
  std::vector<std::unique_ptr<StFile>> f;
  std::vector<std::string> files;
  std::map<std::string, T> dense;                 // module -> its H, U or D
  std::map<std::pair<char, std::string>, T> exp;  // (E, X or N, module)
  std::string alias = "{}";
  int64_t tokens = 0;
  bool has_ew = false, has_model = false;
  std::string ew, model;
};

std::string base_name(const std::string& p) {
  const size_t s = p.rfind('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string o = "[";
  for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
  return o + "]";
}

void read_src(const CalibSource& cs, Src& s) {
  json::Value merged = json::Value::object();
  for (size_t a = 0;;) {
    const size_t b = cs.paths.find('+', a);
    const std::string path = cs.paths.substr(a, b - a);
    if (path.empty()) fail("--calib: an empty file name in " + cs.paths);
    s.f.push_back(std::make_unique<StFile>(path));
    s.files.push_back(path);
    const StFile& f = *s.f.back();
    const auto& m = f.metadata();
    if (auto t = m.find("tokens"); t != m.end()) s.tokens = std::max<int64_t>(s.tokens, std::stoll(t->second));
    if (auto t = m.find("ALIAS"); t != m.end()) {
      if (b == std::string::npos && a == 0) s.alias = t->second;  // one file: its ALIAS as it is
      const json::Value al = json::parse(t->second);
      const json::Object& o = al.as_object();
      for (size_t i = 0; i < o.size(); ++i) merged.set(o.keys[i], o.vals[i]);
    }
    for (const auto& [key, val, has, name] :
         {std::tuple{"expert_weight", &s.ew, &s.has_ew, "expert weighting"}, std::tuple{"model", &s.model, &s.has_model, "model"}})
      if (auto t = m.find(key); t != m.end()) {
        if (*has && *val != t->second) fail("--calib: " + path + ": " + name + " " + t->second + ", its other parts " + *val);
        *val = t->second, *has = true;
      }
    for (const auto& [k, e] : f.entries()) {
      if (k.size() < 3 || k[1] != ':') continue;
      const char kind = k[0];
      if (kind != 'H' && kind != 'U' && kind != 'D' && kind != 'E' && kind != 'X' && kind != 'N')
        fail("--calib: " + path + ": " + k + ": unknown statistics kind");
      if (e.dtype != "F32") fail("--calib: " + path + ": " + k + " is not float32");
      const std::string mod = k.substr(2);
      T t{kind, reinterpret_cast<const float*>(e.data), e.shape, 0, path};
      if (kind == 'H' || kind == 'U' || kind == 'D') {
        if (kind == 'H') {
          if (e.shape.size() != 2 || e.shape[0] != e.shape[1]) fail("--calib: " + path + ": " + k + " is not square");
          t.C = size_t(e.shape[0]);
        } else if (kind == 'U') {
          const int64_t n = e.shape.empty() ? 0 : e.shape.back();
          const int64_t C = int64_t((std::sqrt(8.0 * double(n) + 1.0) - 1.0) / 2.0 + 0.5);
          if (e.shape.size() != 1 || C * (C + 1) / 2 != n) fail("--calib: " + path + ": " + k + " is not a packed triangle");
          t.C = size_t(C);
        } else {
          if (e.shape.size() != 1) fail("--calib: " + path + ": " + k + " is not a vector");
          t.C = size_t(e.shape[0]);
        }
        if (auto [it, fresh] = s.dense.emplace(mod, t); !fresh)
          fail("--calib: " + path + ": " + k + ": " + mod + " has statistics in " + it->second.file + " too");
      } else if (auto [it, fresh] = s.exp.emplace(std::pair{kind, mod}, t); !fresh) {
        fail("--calib: " + path + ": " + k + " also in " + it->second.file);
      }
    }
    if (b == std::string::npos) break;
    a = b + 1;
  }
  if (s.files.size() > 1) s.alias = json::dump(merged);
}

// Element (i, j) of a full E[x x^T] stored whole (H) or as its upper triangle by rows (U).
inline float full_at(const T& t, size_t i, size_t j) {
  if (t.kind == 'H') return t.p[i * t.C + j];
  if (i > j) std::swap(i, j);
  return t.p[i * t.C - i * (i - 1) / 2 + (j - i)];
}

inline float diag_at(const T& t, size_t i) { return t.kind == 'D' ? t.p[i] : full_at(t, i, i); }

// Python's sum() of floats (CPython 3.12 and later: Neumaier's compensated sum), the sum
// tools/calib_mix.py normalizes the weights by; with two weights it is the plain sum.
double py_sum(const std::vector<CalibSource>& cs) {
  double f = 0, c = 0;
  for (size_t j = 0; j < cs.size(); ++j) {
    const double x = cs[j].weight;
    if (j == 0) {
      f = 0.0 + x;
      continue;
    }
    const double t = f + x;
    c += std::fabs(f) >= std::fabs(x) ? (f - t) + x : (x - t) + f;
    f = t;
  }
  if (c != 0 && std::isfinite(c)) f += c;
  return f;
}

}  // namespace

std::vector<CalibSource> parse_calib_mix(const std::string& spec) {
  std::vector<CalibSource> out;
  size_t weighted = 0;
  std::string unweighted;
  for (size_t a = 0;;) {
    const size_t b = spec.find(',', a);
    const std::string item = spec.substr(a, b - a);
    const size_t c = item.rfind(':');
    bool ok = false;
    double w = 0;
    if (c != std::string::npos && c + 1 < item.size()) {
      const std::string ws = item.substr(c + 1);
      char* end = nullptr;
      w = std::strtod(ws.c_str(), &end);
      ok = end != ws.c_str() && *end == 0;
    }
    if (ok) {
      if (!std::isfinite(w) || w < 0) fail("--calib: " + item + ": the weight must be a finite number >= 0");
      if (c == 0) fail("--calib: " + item + ": no file name");
      out.push_back({item.substr(0, c), w});
      ++weighted;
    } else {
      out.push_back({item, 1});
      if (unweighted.empty()) unweighted = item;
    }
    if (b == std::string::npos) break;
    a = b + 1;
  }
  if (weighted == 0) return {};
  if (weighted != out.size())
    fail("--calib: a mix gives every file a weight (PATH:W,PATH:W,...; parts of one capture joined with '+'): " + unweighted +
         " has none");
  const double sum = py_sum(out);
  if (!(sum > 0) || !std::isfinite(sum)) fail("--calib: the weights of a mix must sum to a finite number > 0");
  return out;
}

std::vector<double> calib_mix_weights(const std::vector<CalibSource>& cs) {
  const double sum = py_sum(cs);
  if (!(sum > 0) || !std::isfinite(sum)) fail("--calib: the weights of a mix must sum to a finite number > 0");
  std::vector<double> w(cs.size());
  for (size_t j = 0; j < cs.size(); ++j) w[j] = cs[j].weight / sum;
  return w;
}

void calib_mix(const std::vector<CalibSource>& cs, const std::string& out) {
  if (cs.empty()) fail("--calib: an empty mix");
  std::vector<Src> s(cs.size());
  for (size_t j = 0; j < cs.size(); ++j) read_src(cs[j], s[j]);
  {  // the output must not replace a source (mapped while the mix is written)
    char ro[PATH_MAX];
    const bool have_out = ::realpath(out.c_str(), ro) != nullptr;
    for (const Src& x : s)
      for (const std::string& p : x.files) {
        char rp[PATH_MAX];
        if (p == out || (have_out && ::realpath(p.c_str(), rp) && std::string(rp) == ro))
          fail("--calib-out " + out + " is a source of the mix");
      }
  }
  const std::vector<double> w = calib_mix_weights(cs);

  // Same model: the same matrices, widths, expert statistics, expert weighting and model id
  const Src& s0 = s[0];
  const std::string n0 = base_name(s0.files[0]) + (s0.files.size() > 1 ? " (and parts)" : "");
  for (size_t j = 1; j < s.size(); ++j) {
    const Src& x = s[j];
    const std::string nj = base_name(x.files[0]) + (x.files.size() > 1 ? " (and parts)" : "");
    const std::string pre = "--calib: not statistics of the same model: ";
    for (const auto& [mod, t] : s0.dense) {
      auto it = x.dense.find(mod);
      if (it == x.dense.end()) fail(pre + nj + " has nothing for " + mod + " (" + n0 + " has)");
      if (it->second.C != t.C)
        fail(pre + mod + " has " + std::to_string(t.C) + " inputs in " + n0 + ", " + std::to_string(it->second.C) + " in " + nj);
    }
    for (const auto& [mod, t] : x.dense)
      if (!s0.dense.count(mod)) fail(pre + nj + " has " + mod + ", " + n0 + " does not");
    for (const auto& [km, t] : s0.exp) {
      auto it = x.exp.find(km);
      const std::string k = std::string(1, km.first) + ":" + km.second;
      if (it == x.exp.end()) fail(pre + nj + " has no " + k + " (" + n0 + " has)");
      if (it->second.shape != t.shape)
        fail(pre + k + " is " + shape_str(t.shape) + " in " + n0 + ", " + shape_str(it->second.shape) + " in " + nj);
    }
    for (const auto& [km, t] : x.exp)
      if (!s0.exp.count(km)) fail(pre + nj + " has " + std::string(1, km.first) + ":" + km.second + ", " + n0 + " does not");
    if (x.has_ew != s0.has_ew || x.ew != s0.ew)
      fail("--calib: expert statistics weighted " + (s0.has_ew ? s0.ew : std::string("count")) + " in " + n0 + ", " +
           (x.has_ew ? x.ew : std::string("count")) + " in " + nj + " (--calib-expert-weight)");
    if (x.has_model && s0.has_model && x.model != s0.model)
      fail(pre + "model " + s0.model + " in " + n0 + ", " + x.model + " in " + nj);
  }

  std::deque<std::vector<float>> bufs;
  std::vector<std::pair<StTensor, const void*>> ts;
  std::vector<const T*> g(s.size());
  size_t nfull = 0, ndiag = 0;
  for (const auto& [mod, t0] : s0.dense) {
    bool full = true;
    for (size_t j = 0; j < s.size(); ++j) {
      g[j] = &s[j].dense.at(mod);
      full = full && g[j]->kind != 'D';
    }
    const size_t C = t0.C;
    std::vector<float>& o = bufs.emplace_back();
    if (full && t0.kind == 'U') {  // the first source's form
      o.resize(C * (C + 1) / 2);
      size_t k = 0;
      for (size_t i = 0; i < C; ++i)
        for (size_t c = i; c < C; ++c, ++k) {
          double acc = 0;
          for (size_t j = 0; j < s.size(); ++j) acc += w[j] * double(full_at(*g[j], i, c));
          o[k] = float(acc);
        }
      ts.push_back({{"U:" + mod, "F32", {int64_t(o.size())}}, o.data()});
      ++nfull;
    } else if (full) {
      o.resize(C * C);
      for (size_t i = 0; i < C; ++i)
        for (size_t c = 0; c < C; ++c) {
          double acc = 0;
          for (size_t j = 0; j < s.size(); ++j) acc += w[j] * double(full_at(*g[j], i, c));
          o[i * C + c] = float(acc);
        }
      ts.push_back({{"H:" + mod, "F32", {int64_t(C), int64_t(C)}}, o.data()});
      ++nfull;
    } else {  // some source has only the diagonal
      o.resize(C);
      for (size_t i = 0; i < C; ++i) {
        double acc = 0;
        for (size_t j = 0; j < s.size(); ++j) acc += w[j] * double(diag_at(*g[j], i));
        o[i] = float(acc);
      }
      ts.push_back({{"D:" + mod, "F32", {int64_t(C)}}, o.data()});
      ++ndiag;
    }
  }
  for (const auto& [km, t0] : s0.exp) {
    size_t n = 1;
    for (int64_t d : t0.shape) n *= size_t(d);
    for (size_t j = 0; j < s.size(); ++j) g[j] = &s[j].exp.at(km);
    std::vector<float>& o = bufs.emplace_back(n);
    for (size_t i = 0; i < n; ++i) {
      double acc = 0;
      for (size_t j = 0; j < s.size(); ++j) acc += w[j] * double(g[j]->p[i]);
      o[i] = float(acc);
    }
    ts.push_back({{std::string(1, km.first) + ":" + km.second, "F32", t0.shape}, o.data()});
  }

  double tok = 0;
  for (size_t j = 0; j < s.size(); ++j) tok += w[j] * double(s[j].tokens);
  std::string src = "calib_mix";
  for (size_t j = 0; j < s.size(); ++j) {
    char b[64];
    std::snprintf(b, sizeof b, " %.4f:", w[j]);
    src += b;
    for (size_t i = 0; i < s[j].files.size(); ++i) src += (i ? "," : "") + base_name(s[j].files[i]);
  }
  std::map<std::string, std::string> meta{{"ALIAS", s0.alias}, {"tokens", std::to_string(int64_t(tok))}, {"source", src}};
  if (s0.has_ew) meta["expert_weight"] = s0.ew;
  if (s0.has_model) meta["model"] = s0.model;
  st_save(out, ts, meta);
  std::fprintf(stderr, "[calib] mix of %zu statistics files: %zu full E[x x^T], %zu diagonals, %zu expert statistics, %s tokens -> %s\n",
               s.size(), nfull, ndiag, s0.exp.size(), meta["tokens"].c_str(), out.c_str());
}

}  // namespace espetero::quant
