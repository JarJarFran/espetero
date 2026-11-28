// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero quantize --calib A:W,B:W on a real model: two captures of two
// texts, the native mix against an independent mix computed here, the
// checkpoints, the weights' normalization, and the mix's effect.
#include "harness.h"

using namespace e2e;

namespace {

// The first `n` bytes of `s`, not cutting a UTF-8 character.
std::string utf8_head(const std::string& s, size_t n) {
  if (s.size() <= n) return s;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n);
}

// Files under `dir` ending in `ext`, sorted, joined by blank lines.
std::string join_files(const std::string& dir, const std::string& ext) {
  auto names = list_dir(dir);
  std::sort(names.begin(), names.end());
  std::string s;
  for (const auto& n : names)
    if (ends_with(n, ext)) s += (s.empty() ? "" : "\n\n") + read_file(dir + "/" + n);
  return s;
}

#pragma clang fp contract(off)
// The mix of two statistics files with the same tensors (the same kind of each):
// every element float32(w_a*a + w_b*b), summed in float64 from 0, sources in order.
struct Mix {
  std::map<std::string, NewTensor> ts;
  std::string error;
  int64_t tokens = 0;
  std::map<std::string, std::string> meta;  // ALIAS (shared inputs) from the first file, tokens
};

Mix mix_two(const std::string& a, double wa, const std::string& b, double wb) {
  Mix m;
  std::map<std::string, std::string> ma, mb;
  const auto A = st_index(a, &ma), B = st_index(b, &mb);
  const double sum = wa + wb;  // Python's sum() of two floats is the plain sum
  const double w0 = wa / sum, w1 = wb / sum;
  for (const auto& [k, ta] : A) {
    auto it = B.find(k);
    if (it == B.end() || it->second.shape != ta.shape || ta.dtype != "F32" || it->second.dtype != "F32") {
      m.error += k + " not in both as float32 of one shape; ";
      continue;
    }
    const std::vector<float> x = st_floats(ta), y = st_floats(it->second);
    std::vector<float> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      double acc = 0;
      const double p0 = w0 * double(x[i]);
      acc += p0;
      const double p1 = w1 * double(y[i]);
      acc += p1;
      o[i] = float(acc);
    }
    m.ts[k] = NewTensor{"F32", ta.shape, std::string(reinterpret_cast<const char*>(o.data()), o.size() * 4)};
  }
  for (const auto& [k, _] : B)
    if (!A.count(k)) m.error += k + " only in " + b + "; ";
  double tok = 0;
  const double t0 = w0 * double(ma.count("tokens") ? std::stoll(ma["tokens"]) : 0);
  tok += t0;
  const double t1 = w1 * double(mb.count("tokens") ? std::stoll(mb["tokens"]) : 0);
  tok += t1;
  m.tokens = int64_t(tok);
  if (ma.count("ALIAS")) m.meta["ALIAS"] = ma["ALIAS"];  // which matrices read another's statistics: without it they get none
  m.meta["tokens"] = std::to_string(m.tokens);
  return m;
}
#pragma clang fp contract(on)

std::string meta_of(const std::string& p, const std::string& key) {
  std::map<std::string, std::string> meta;
  st_index(p, &meta);
  return meta.count(key) ? meta[key] : "";
}

}  // namespace

// calib --model BF16_DIR [--text-a FILE] [--text-b FILE] [--calib-model DIR] [--base DIR] [--python PY] [--tmp DIR]
E2E_GROUP("calib", "quantize --calib A:0.6,B:0.4 on --model: the native mix = an independent mix, bit for bit; checkpoints; 3:2 = 0.6:0.4") {
  Results res;
  const std::string out = out_dir(args), T = tmp_dir(args), B = bin(args), m = args.need("model");
  // the two texts: --text-a / --text-b, else the tree's prose (docs/*.md) and code (src/engine/*.cpp), 200 KB each
  const std::string ta = T + "/calib_a.txt", tb = T + "/calib_b.txt";
  write_file(ta, utf8_head(args.has("text-a") ? read_file(args.get("text-a")) : join_files("docs", ".md"), 200000));
  write_file(tb, utf8_head(args.has("text-b") ? read_file(args.get("text-b")) : join_files("src/engine", ".cpp"), 200000));
  res.info("texts", ta + " " + std::to_string(file_size(ta)) + " B, " + tb + " " + std::to_string(file_size(tb)) + " B");
  const std::vector<std::string> P{"--preset", "eqd4m"};
  std::vector<std::string> cap{"--calib-tokens", "32768", "--ctx", "2048", "--hessian-max", "2048", "--hessian-pack", "1024"};
  if (args.has("calib-model")) cap.insert(cap.end(), {"--calib-model", args.get("calib-model")});
  auto cat = [](std::vector<std::vector<std::string>> parts) {
    std::vector<std::string> v;
    for (auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
  };
  const std::string A = T + "/a.calib.safetensors", Bc = T + "/b.calib.safetensors";
  const int ca = quantize(B, out, "cap-a", cat({{"--model", m}, P, {"--calib-only", "--calib-data", "file:" + ta}, cap, {"--calib-out", A}})).first;
  const int cb = quantize(B, out, "cap-b", cat({{"--model", m}, P, {"--calib-only", "--calib-data", "file:" + tb}, cap, {"--calib-out", Bc}})).first;
  if (!res.check("C1 two captures (two texts): exit 0", ca == 0 && cb == 0, "a " + std::to_string(ca) + ", b " + std::to_string(cb)))
    return res.finish(out);
  res.info("C1b capture tokens", "a " + meta_of(A, "tokens") + ", b " + meta_of(Bc, "tokens"));
  const std::string N = T + "/mix_native.calib.safetensors";
  const int rn = quantize(B, out, "native", cat({{"--model", m}, P, {"--calib", A + ":0.6," + Bc + ":0.4", "--calib-out", N, "--out", T + "/native"}})).first;
  res.check("C2 quantize --calib A:0.6,B:0.4: exit 0", rn == 0, tail(out + "/q-native.log", 4));
  const Mix ref = mix_two(A, 0.6, Bc, 0.4);
  const std::string R = T + "/mix_ref.calib.safetensors";
  res.check("C3 the independent mix (float64 sums of the normalized weights' products, rounded to float32): every tensor",
            ref.error.empty() && !ref.ts.empty() && st_write(R, ref.ts, ref.meta), std::to_string(ref.ts.size()) + " tensors; " + short_text(ref.error, 300));
  if (rn == 0 && exists(R)) {
    const StDiff d = st_compare(N, R);
    res.check("C4 the native mix = the independent mix, every statistic bit for bit", d.same(), d.text());
    const std::string nt = meta_of(N, "tokens");
    res.check("C4b the mix's tokens = the weighted sum of the captures' (truncated), its ALIAS the first capture's",
              nt == std::to_string(ref.tokens) && meta_of(N, "ALIAS") == meta_of(A, "ALIAS"),
              "native " + nt + ", here " + std::to_string(ref.tokens) + "; source " + meta_of(N, "source"));
    const int rr = quantize(B, out, "ref", cat({{"--model", m}, P, {"--calib", R, "--out", T + "/ref"}})).first;
    if (rr == 0) {
      const StDiff c = st_compare(T + "/native", T + "/ref");
      res.check("C5 the checkpoint from the native mix = the checkpoint from the independent mix", c.same(), c.text());
    } else {
      res.check("C5 quantize --calib (the independent mix): exit 0", false, tail(out + "/q-ref.log", 4));
    }
  }
  // the Python tool, when a Python with numpy is given or found: the same mix
  std::string py = args.get("python", "");
  if (py.empty())
    for (const std::string& p : {std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/anaconda3/bin/python3", std::string("/opt/anaconda3/bin/python3")})
      if (exists(p)) py = p;
  if (!py.empty() && exists("tools/calib_mix.py") && rn == 0) {
    const int rt = run({py, "-I", "tools/calib_mix.py", T + "/toolmix", "0.6:" + A, "0.4:" + Bc}, out + "/calib_mix_tool.log");
    std::string tm;
    for (const auto& n : list_dir(T + "/toolmix"))
      if (ends_with(n, ".safetensors")) tm = T + "/toolmix/" + n;
    const StDiff d = tm.empty() ? StDiff{} : st_compare(N, tm);
    res.check("C4t tools/calib_mix.py's mix = the native mix, bit for bit", rt == 0 && d.same(), d.text() + " | " + tail(out + "/calib_mix_tool.log", 2));
  } else {
    res.info("C4t", "tools/calib_mix.py not run (no Python with numpy: --python PY)");
  }
  const std::vector<std::string> sel{"--only", "*layers.3.*,*layers.0.mlp.*"};
  const int ro = quantize(B, out, "onlyA", cat({{"--model", m}, P, {"--calib", A}, sel, {"--out", T + "/onlyA"}})).first;
  if (ro == 0 && rn == 0) {
    const auto X = st_index(T + "/onlyA"), Nx = st_index(T + "/native");
    int nd = 0;
    for (const auto& [k, t] : X)
      if (auto it = Nx.find(k); it != Nx.end() && st_bytes(t) != st_bytes(it->second)) ++nd;
    res.check("C6 the mix matters: tensors encoded with A alone differ from the mix's", nd > 0,
              std::to_string(nd) + " of " + std::to_string(X.size()) + " differ");
  }
  const std::string M32 = T + "/mix_32.calib.safetensors";
  const int r32 = quantize(B, out, "norm", cat({{"--model", m}, P, {"--calib", A + ":3," + Bc + ":2", "--calib-out", M32}, sel, {"--out", T + "/norm"}})).first;
  if (r32 == 0 && rn == 0) {
    const StDiff d = st_compare(M32, N);
    res.check("C7 weights 3:2 normalize to the 0.6:0.4 mix", d.same(), d.text());
  } else {
    res.check("C7 quantize --calib A:3,B:2: exit 0", false, tail(out + "/q-norm.log", 3));
  }
  // C8: a capture of another model mixed in (refused or not: recorded)
  const std::string base = args.get("base", args.has("calib-model") ? "" : hf_snapshot(hf_cache(), "Qwen/Qwen3.5-0.8B-Base"));
  if (!base.empty()) {
    const std::string Cb = T + "/base.calib.safetensors";
    const int r5 = quantize(B, out, "cap-base", cat({{"--model", base}, P, {"--calib-only", "--calib-data", "file:" + tb, "--calib-tokens", "4096", "--ctx", "2048",
                                                                          "--hessian-max", "2048", "--hessian-pack", "1024", "--calib-out", Cb}})).first;
    const int r6 = quantize(B, out, "mix-other", cat({{"--model", m}, P, {"--calib", A + ":0.5," + Cb + ":0.5"}, sel,
                                                      {"--calib-out", T + "/mix_other.calib.safetensors", "--out", T + "/other"}})).first;
    res.info("C8 a capture of " + model_tag(base) + " mixed in",
             "capture rc " + std::to_string(r5) + ", mix rc " + std::to_string(r6) + ": " + tail(out + "/q-mix-other.log", 3));
  }
  return res.finish(out);
}
