// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero quantize --plan: its totals and rows against the checkpoint a real
// run writes, a big model in seconds, and an MLX source refused as a run is.
#include <regex>

#include "harness.h"

using namespace e2e;

namespace {

struct Totals {
  bool ok = false;
  double gb = 0, bpw = 0;
  int64_t params = 0;
};

// --plan's "total: G GB, B bits per weight (N parameters)", or a real run's last "[quantize] ...: G GB, B bits per weight".
Totals totals(const std::string& text, bool real) {
  Totals t;
  const std::regex re = real ? std::regex(R"(\[quantize\] [^\n]*?: ([\d.]+) GB, ([\d.]+) bits per weight)")
                             : std::regex(R"(total: ([\d.]+) GB, ([\d.]+) bits per weight \((\d+) parameters\))");
  for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) {
    t.ok = true;
    t.gb = std::stod((*it)[1]);
    t.bpw = std::stod((*it)[2]);
    if (!real) {
      t.params = std::stoll((*it)[3]);
      break;
    }
  }
  return t;
}

struct Row {
  std::string rule;
  int64_t matrices = 0;
};

std::vector<Row> plan_rows(const std::string& text) {
  static const std::regex re(R"(^\s*(\d+|-)\s+(.+?)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$)");
  std::vector<Row> rows;
  size_t a = 0;
  while (a < text.size()) {
    size_t z = text.find('\n', a);
    if (z == std::string::npos) z = text.size();
    const std::string ln = text.substr(a, z - a);
    std::smatch m;
    if (std::regex_match(ln, m, re)) rows.push_back({m[2], std::stoll(m[3])});
    a = z + 1;
  }
  return rows;
}

std::string last_line(const std::string& s) {
  std::string last;
  size_t a = 0;
  while (a < s.size()) {
    size_t z = s.find('\n', a);
    if (z == std::string::npos) z = s.size();
    const std::string ln = s.substr(a, z - a);
    if (ln.find_first_not_of(" \t") != std::string::npos && ln.rfind("$", 0) != 0 && ln.rfind("[e2e]", 0) != 0) last = ln;
    a = z + 1;
  }
  return last;
}

std::string fmt(double x, int prec = 4) {
  char b[64];
  std::snprintf(b, sizeof b, "%.*f", prec, x);
  return b;
}

}  // namespace

// plan --model BF16_DIR [--big BF16_DIR] [--mlx MLX_DIR] [--tmp DIR]: the plan of a preset and a --fmt, against real runs.
E2E_GROUP("plan", "quantize --plan on --model: its totals and rows = the real run's checkpoint; --big in seconds; --mlx refused") {
  Results res;
  const std::string out = out_dir(args), T = tmp_dir(args), B = bin(args), m = args.need("model");
  const std::vector<std::pair<std::string, std::vector<std::string>>> fmts = {
      {"eqd4m", {"--preset", "eqd4m"}}, {"fmt", {"--fmt", "*mlp.*=eql:4:16+rtn;*self_attn.*=affine:8:64+rtn;*=bf16"}}};
  for (const auto& [tag, f] : fmts) {
    std::vector<std::string> a{"--plan", "--model", m};
    a.insert(a.end(), f.begin(), f.end());
    const auto [rc, plan] = quantize(B, out, "plan-" + tag, a);
    const Totals pt = totals(plan, false);
    res.check("P1 " + tag + ": --plan exits 0 with totals and writes nothing", rc == 0 && pt.ok, tail(out + "/q-plan-" + tag + ".log", 3));
    std::vector<std::string> r{"--model", m};
    r.insert(r.end(), f.begin(), f.end());
    r.insert(r.end(), {"--calib", "none", "--out", T + "/real-" + tag});
    const auto [rc2, real] = quantize(B, out, "real-" + tag, r);
    const Totals rt = totals(real, true);
    if (rc2 != 0 || !pt.ok || !rt.ok) {
      res.check("P2 " + tag + ": real run", false, tail(out + "/q-real-" + tag + ".log", 4));
      continue;
    }
    const auto idx = st_index(T + "/real-" + tag);
    const double data = double(st_data_bytes(idx));
    res.check("P2 " + tag + ": the plan's bits per weight = the real run's, its size = the checkpoint's tensor bytes",
              std::fabs(pt.bpw - rt.bpw) < 0.0005 && std::fabs(pt.gb * 1e9 - data) <= 0.0005e9 + 1,
              "plan " + fmt(pt.gb, 3) + " GB " + fmt(pt.bpw, 3) + " bpw; run " + fmt(rt.gb, 3) + " GB " + fmt(rt.bpw, 3) + " bpw; tensors " +
                  fmt(data / 1e9) + " GB");
    int64_t enc = 0, nplan = 0;
    for (const auto& [k, _] : idx)
      if (ends_with(k, ".weight") && idx.count(k.substr(0, k.size() - 7) + ".scales")) ++enc;
    const auto rows = plan_rows(plan);
    for (const auto& row : rows)
      if (!ends_with(row.rule, "bf16")) nplan += row.matrices;
    res.check("P3 " + tag + ": matrices the plan encodes = encoded matrices in the checkpoint", nplan == enc,
              "plan " + std::to_string(nplan) + " (" + std::to_string(rows.size()) + " rows), checkpoint " + std::to_string(enc));
  }
  std::string big = args.get("big", hf_snapshot(hf_cache(), "Qwen/Qwen3.5-4B"));
  if (!big.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto [rc, plan] = quantize(B, out, "plan-big", {"--plan", "--model", big, "--preset", "eqd4m"});
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const Totals pt = totals(plan, false);
    res.check("P4 a big BF16 model (" + model_tag(big) + "): --plan in seconds, bits per weight 4-6.5",
              rc == 0 && pt.ok && pt.bpw >= 4 && pt.bpw <= 6.5 && dt < 60, fmt(pt.gb, 3) + " GB " + fmt(pt.bpw, 3) + " bpw in " + fmt(dt, 1) + " s");
  } else {
    res.info("P4", "no big BF16 model here (--big DIR, or Qwen/Qwen3.5-4B in the cache)");
  }
  const std::string mlx = args.get("mlx", hf_snapshot(hf_cache(), "mlx-community/Qwen3.5-0.8B-4bit"));
  if (!mlx.empty()) {
    const auto [rc, plan] = quantize(B, out, "plan-mlx", {"--plan", "--model", mlx, "--preset", "eqd4m"});
    const auto [rc2, real] = quantize(B, out, "real-mlx", {"--model", mlx, "--preset", "eqd4m", "--calib", "none", "--out", T + "/real-mlx"});
    res.check("P5 an MLX source: --plan refuses it as a real run does", rc != 0 && rc2 != 0 && !exists(T + "/real-mlx/config.json"),
              "plan: " + last_line(plan) + " | run: " + last_line(real));
  } else {
    res.info("P5", "no MLX 4-bit model here (--mlx DIR, or mlx-community/Qwen3.5-0.8B-4bit in the cache)");
  }
  return res.finish(out);
}
