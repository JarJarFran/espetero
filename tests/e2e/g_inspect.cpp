// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero inspect over every model a Mac keeps: no crash, metadata only,
// the files' own headers, and the verdict against `espetero serve`'s loader.
#include <glob.h>

#include "harness.h"

using namespace e2e;

namespace {

std::vector<std::string> glob_dirs(const std::string& pattern) {
  std::vector<std::string> out;
  glob_t g{};
  if (::glob(pattern.c_str(), GLOB_TILDE | GLOB_MARK, nullptr, &g) == 0)
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      std::string p = g.gl_pathv[i];
      if (!p.empty() && p.back() == '/') {
        p.pop_back();
        out.push_back(p);
      }
    }
  ::globfree(&g);
  return out;
}

struct Cand {
  std::string kind, path;  // "gguf" (a file) or "dir"
};

std::vector<Cand> candidates(const Args& args) {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  std::vector<std::string> dirs;
  for (const auto& r : args.all("root"))
    for (auto& d : glob_dirs(r)) dirs.push_back(d);
  for (const auto& g : {hf_cache() + "/models--*/snapshots/*/", home + "/.lmstudio/models/*/*/", home + "/models/*/*/"})
    for (auto& d : glob_dirs(g)) dirs.push_back(d);
  std::vector<Cand> out;
  std::set<std::string> seen;
  for (const auto& d : dirs) {
    std::vector<std::string> ggufs;
    bool st = false;
    for (const auto& n : list_dir(d)) {
      if (ends_with(n, ".gguf")) ggufs.push_back(d + "/" + n);
      st = st || ends_with(n, ".safetensors");
    }
    char rp[PATH_MAX];
    if (!ggufs.empty()) {
      for (const auto& g : ggufs)
        if (::realpath(g.c_str(), rp) && seen.insert(rp).second) out.push_back({"gguf", g});
    } else if (st && exists(d + "/config.json") && ::realpath(d.c_str(), rp) && seen.insert(rp).second) {
      out.push_back({"dir", d});
    }
  }
  return out;
}

struct Inspected {
  int rc = 0, rc_text = 0;
  double seconds = 0;
  std::string err;
  Value rep;
  bool ok_json = false;
};

Inspected inspect(const std::string& b, const std::string& out, const std::string& path) {
  Inspected r;
  const std::string lj = out + "/inspect-json.tmp", lt = out + "/inspect-text.tmp";
  const auto t0 = std::chrono::steady_clock::now();
  r.rc = run({b, "inspect", path, "--json"}, lj, 120);
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.rc_text = run({b, "inspect", path}, lt, 120);
  std::string s = read_file(lj);
  const size_t a = s.find('\n'), z = s.rfind("\n[e2e] exit");
  s = a == std::string::npos || z == std::string::npos || z <= a ? "" : s.substr(a + 1, z - a - 1);
  if (r.rc == 0) {
    try {
      r.rep = json::parse(s.substr(s.find('{')));
      r.ok_json = r.rep.get("path") && r.rep.get("format") && r.rep.get("architecture") && r.rep.get("supported") &&
                  r.rep.get("parameters") && r.rep.get("bytes") && r.rep.get("storage");
    } catch (const std::exception&) {
    }
  } else {
    r.err = short_text(s, 300);
  }
  return r;
}

int64_t weight_bytes(const Cand& c) {
  if (c.kind == "gguf") return file_size(c.path);
  int64_t n = 0;
  for (const auto& f : st_files(c.path)) n += file_size(f);
  return n;
}

}  // namespace

// inspect [--root GLOB ...] [--serve-max BYTES] [--serve-n N] [--max-s S]
E2E_GROUP("inspect", "espetero inspect over every model here (HF cache, ~/.lmstudio/models, ~/models, --root GLOBs)") {
  Results res;
  const std::string out = out_dir(args), B = bin(args), home = std::getenv("HOME") ? std::getenv("HOME") : "";
  const double serve_max = std::stod(args.get("serve-max", "3.5e9")), max_s = std::stod(args.get("max-s", "10"));
  const int serve_n = std::stoi(args.get("serve-n", "999"));
  const auto cands = candidates(args);
  size_t ng = 0;
  for (const auto& c : cands) ng += c.kind == "gguf";
  res.info("candidates", std::to_string(cands.size()) + ": " + std::to_string(ng) + " GGUF files, " + std::to_string(cands.size() - ng) + " directories");
  std::vector<std::pair<Cand, Inspected>> rows;
  std::string crashes, slowest;
  double worst = 0;
  Value dump = Value::array();
  for (const auto& c : cands) {
    Inspected r = inspect(B, out, c.path);
    const bool ok = ((r.rc == 0 && r.ok_json) || (r.rc == 1 && !r.err.empty())) && r.rc_text == r.rc;
    if (!ok) crashes += c.path + ": rc " + std::to_string(r.rc) + "/" + std::to_string(r.rc_text) + " " + r.err + " | ";
    if (r.seconds > worst) {
      worst = r.seconds;
      slowest = c.path;
    }
    std::printf("  %s: %s\n", c.path.c_str(),
                r.ok_json ? (r.rep.get_string("format", "") + " " + r.rep.get_string("architecture", "") + " supported=" +
                             (r.rep.get_bool("supported", false) ? "yes" : "no") + " bpw=" + std::to_string(r.rep.get_double("bits_per_weight", 0)))
                                .c_str()
                          : ("rc " + std::to_string(r.rc) + " " + r.err).c_str());
    dump.push_back(obj({{"path", Value(c.path)}, {"rc", Value(r.rc)}, {"seconds", Value(r.seconds)}, {"report", r.rep}}));
    rows.push_back({c, std::move(r)});
  }
  write_file(out + "/inspect_rows.json", json::dump(dump) + "\n");
  res.check("I1 no crash: a report (exit 0, JSON with the documented keys) or exit 1 with a message; text mode the same exit",
            !cands.empty() && crashes.empty(), std::to_string(cands.size()) + " files; " + crashes);
  res.check("I2 metadata only: every inspect under " + std::to_string(int(max_s)) + " s", worst < max_s,
            "slowest " + slowest + " " + std::to_string(worst) + " s");
  int n3 = 0, n4 = 0, neq = 0;
  std::string bad3, bad4, badeq;
  for (const auto& [c, r] : rows) {
    if (c.kind != "dir" || !r.ok_json) continue;
    Value cfg;
    try {
      cfg = json::parse(read_file(c.path + "/config.json"));
    } catch (const std::exception&) {
      continue;
    }
    if (const Value* eq = cfg.get("eq_format")) {  // EQ: its version and EQ rows (the MLX default is not its storage)
      ++neq;
      bool rows_eq = false;
      for (const auto& x : r.rep.get("storage")->as_array()) rows_eq = rows_eq || x.get_string("format", "").rfind("EQ", 0) == 0;
      const Value* rv = r.rep.get("eq");
      if (!rows_eq || !rv || rv->get_int("version", -1) != (eq->is_object() ? eq->get_int("version", 0) : -2))
        badeq += c.path + " | ";
      continue;
    }
    const Value* q = cfg.get("quantization") ? cfg.get("quantization") : cfg.get("quantization_config");
    if (q && q->is_object() && q->get("bits") && q->get("group_size") && q->get_string("mode", "affine") == "affine") {
      ++n3;
      const std::string want = "MLX affine " + std::to_string(q->get_int("bits", 0)) + "-bit, group " + std::to_string(q->get_int("group_size", 0));
      bool have = false;
      for (const auto& x : r.rep.get("storage")->as_array()) have = have || x.get_string("format", "") == want;
      if (!have) bad3 += c.path + ": " + want + " | ";
      continue;
    }
    if (q) continue;
    const auto idx = st_index(c.path);
    bool dense = !idx.empty();
    int64_t params = 0;
    for (const auto& [_, t] : idx) {
      dense = dense && (t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32");
      int64_t n = 1;
      for (int64_t d : t.shape) n *= d;
      params += n;
    }
    if (!dense) continue;
    ++n4;
    if (r.rep.get_int("parameters", -1) != params || uint64_t(r.rep.get_int("bytes", -1)) != st_data_bytes(idx))
      bad4 += c.path + ": inspect " + std::to_string(r.rep.get_int("parameters", -1)) + ", headers " + std::to_string(params) + " | ";
  }
  res.check("I3 MLX affine directories: config.json's bits and group are a storage row", n3 > 0 && bad3.empty(),
            std::to_string(n3) + " dirs; " + bad3);
  if (neq) res.check("I3b EQ checkpoints: config.json's eq_format version and EQ storage rows", badeq.empty(), std::to_string(neq) + " dirs; " + badeq);
  res.check("I4 16-bit directories: parameters and bytes equal the safetensors headers'", n4 > 0 && bad4.empty(),
            std::to_string(n4) + " dirs; " + bad4);
  int agree = 0, skipped = 0;
  std::string disagree;
  for (const auto& [c, r] : rows) {
    if (!r.ok_json) continue;
    if (double(weight_bytes(c)) > serve_max || agree + int(!disagree.empty()) >= serve_n) {
      ++skipped;
      continue;
    }
    std::string tag = c.path.substr(c.path.size() > 60 ? c.path.size() - 60 : 0);
    for (char& ch : tag)
      if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '.' && ch != '-') ch = '_';
    Server s(B, {"--model", c.path, "--context", "2048", "--users", "1", "--no-webui"}, out + "/serve-" + tag + ".log", 300);
    const bool started = s.start();
    const bool sup = r.rep.get_bool("supported", false);
    std::printf("  %s: inspect supported=%d, serve %s\n", c.path.c_str(), int(sup), started ? "ready" : "refused");
    if (sup == started)
      ++agree;
    else
      disagree += c.path + " (inspect " + (sup ? "yes" : "no") + ", serve " + (started ? "ready" : s.error) + ") | ";
  }
  res.check("I5 supported <=> `espetero serve` loads it (models up to " + std::to_string(serve_max / 1e9) + " GB)", agree > 0 && disagree.empty(),
            std::to_string(agree) + " agree, " + std::to_string(skipped) + " not served; " + disagree);
  const std::string snap = hf_snapshot(hf_cache(), "Qwen/Qwen3.5-0.8B");
  if (!snap.empty()) {
    Inspected a = inspect(B, out, "Qwen/Qwen3.5-0.8B"), b = inspect(B, out, snap);
    bool same = a.ok_json && b.ok_json;
    if (same) {
      a.rep.as_object().erase("path");
      b.rep.as_object().erase("path");
      same = json::dump(a.rep) == json::dump(b.rep);
    }
    res.check("I6 a repo id from the hub cache (offline) = its snapshot directory", same);
  }
  const auto before = list_dir(hf_cache());
  const Inspected m1 = inspect(B, out, "Qwen/NoSuchRepo-e2e-check"), m2 = inspect(B, out, "/nonexistent/model-dir");
  res.check("I7 a repo id not in the cache and a missing path: exit 1 with a message, the cache untouched",
            m1.rc == 1 && !m1.err.empty() && m2.rc == 1 && !m2.err.empty() && list_dir(hf_cache()) == before, m1.err + " | " + m2.err);
  return res.finish(out);
}
