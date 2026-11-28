// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero quantize --model with a Hugging Face repo id, offline: the cached
// snapshot, @revision, refusals, and a relative DIR/NAME read as a path.
#include "harness.h"

using namespace e2e;

namespace {

std::string basename_of(const std::string& p) {
  char rp[PATH_MAX];
  std::string s = ::realpath(p.c_str(), rp) ? std::string(rp) : p;
  while (!s.empty() && s.back() == '/') s.pop_back();
  const size_t i = s.rfind('/');
  return i == std::string::npos ? s : s.substr(i + 1);
}

// The log without its first line (the command, which names every argument).
std::string body(const std::string& log) {
  const size_t i = log.find('\n');
  return i == std::string::npos ? "" : log.substr(i + 1);
}

}  // namespace

// hub [--repo Qwen/Qwen3.5-0.8B] [--tmp DIR]: the repo must be in the cache (HF_HUB_CACHE); nothing is downloaded.
E2E_GROUP("hub", "quantize --model REPO_ID offline: cached snapshot = its path, @main/@commit, refusals, relative paths") {
  Results res;
  const std::string out = out_dir(args), T = tmp_dir(args), B = bin(args), repo = args.get("repo", "Qwen/Qwen3.5-0.8B");
  const std::string snap = hf_snapshot(hf_cache(), repo);
  if (!res.check("the repo is in the cache (" + hf_cache() + ")", !snap.empty(), repo)) return res.finish(out);
  const std::string commit = basename_of(snap);
  res.info("snapshot", snap);
  const std::vector<std::string> P{"--preset", "eqd4m", "--calib", "none"};
  auto with = [&](std::vector<std::string> a, std::vector<std::string> b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  const auto [r1, l1] = quantize(B, out, "hub", with({"--model", repo}, with(P, {"--out", T + "/hub"})));
  res.check("H1 --model " + repo + " (offline): exit 0, the cached snapshot named, nothing downloaded",
            r1 == 0 && contains(l1, commit) && !contains(l1, "to download"), tail(out + "/q-hub.log", 6));
  const auto [r2, l2] = quantize(B, out, "path", with({"--model", snap}, with(P, {"--out", T + "/path"})));
  if (r1 == 0 && r2 == 0) {
    const StDiff d = st_compare(T + "/hub", T + "/path");
    res.check("H2 the repo id's checkpoint = the snapshot path's, tensor by tensor", d.same(), d.text());
    const Value a = json_file(T + "/hub/config.json"), b = json_file(T + "/path/config.json");
    std::string dk;
    each(a, [&](const std::string& k, const Value& v) {
      if (!b.get(k) || json::dump(v) != json::dump(*b.get(k))) dk += k + " ";
    });
    res.info("H2b config.json keys that differ", dk.empty() ? "none" : dk);
  }
  const std::vector<std::string> sel{"--only", "*layers.3.self_attn.*,*layers.0.mlp.*"};
  for (const auto& [tag, mid] : std::vector<std::pair<std::string, std::string>>{{"main", repo + "@main"}, {"commit", repo + "@" + commit}}) {
    const auto [rc, _] = quantize(B, out, tag, with({"--model", mid}, with(P, with(sel, {"--out", T + "/" + tag}))));
    bool ok = rc == 0;
    if (ok) ok = st_compare(T + "/" + tag, T + "/path", true).same();
    res.check("H3 @" + tag + ": the same snapshot, its tensors = the path's", ok, tail(out + "/q-" + tag + ".log", 3));
  }
  const auto before = list_dir(hf_cache());
  const auto [r4, l4] = quantize(B, out, "missing", with({"--model", "Qwen/NoSuchRepo-e2e-check"}, with(P, {"--out", T + "/none"})));
  res.check("H4 a repo id not in the cache, offline: refused with a message, no output, the cache untouched",
            r4 != 0 && !exists(T + "/none") && list_dir(hf_cache()) == before, tail(out + "/q-missing.log", 3));
  const auto [r5, l5] = quantize(B, out, "badpreset", {"--model", "Qwen/NoSuchRepo-e2e-check", "--preset", "nosuchpreset", "--out", T + "/none2"});
  std::string b5 = body(l5);
  for (char& c : b5) c = char(std::tolower(static_cast<unsigned char>(c)));
  res.check("H5 a bad --preset is refused before the repo id is resolved", r5 != 0 && contains(b5, "preset") && !contains(b5, "nosuchrepo"),
            tail(out + "/q-badpreset.log", 3));
  const auto [r6, l6] = quantize(B, out, "dotdot", with({"--model", "Qwen/../../etc"}, with(P, {"--out", T + "/none3"})));
  res.check("H6 '..' in a repo id is refused", r6 != 0 && !exists(T + "/none3"), tail(out + "/q-dotdot.log", 3));
  mkdirs(T + "/rel/Acme");  // not a cached repo: read as a repo id it would fail offline
  if (!exists(T + "/rel/Acme/Local-0.8B")) ::symlink(snap.c_str(), (T + "/rel/Acme/Local-0.8B").c_str());
  const auto [r7, l7] = quantize(B, out, "relpath", with({"--model", "Acme/Local-0.8B"}, with(P, with(sel, {"--out", T + "/relout"}))),
                                 T + "/rel");
  res.check("H7 an existing relative DIR/NAME is a path, not a repo id (Acme/Local-0.8B, not in the cache, offline)", r7 == 0,
            tail(out + "/q-relpath.log", 4));
  const auto [r8, l8] = quantize(B, out, "calibonly", {"--model", repo, "--calib-only"});
  res.check("H8 --calib-only with a repo id needs --calib-out (refused, nothing captured)", r8 != 0 && contains(body(l8), "calib-out"),
            tail(out + "/q-calibonly.log", 3));
  return res.finish(out);
}
