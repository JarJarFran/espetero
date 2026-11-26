// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Benchmark B driver (Engram read-ahead in DeepSeek-V4.1): one life = one process. Load, then REPS
// generations of the same prompt, each in a fresh slot; rep 0 is the warm-up (the analysis discards it).
//   build/dsv4_engram_bench MODEL_DIR IDS_FILE MODE GEN REPS [WARM_IDS_FILE]
// MODE: plain (GEN greedy steps, one pass each), chain (GEN tokens in run_chain chains of K =
// DS4_BENCH_CHAIN, default 8 as the engine's chain_steps; DSpark when ESPETERO_DS4_SPEC=1), prefill (the
// prompt only). WARM_IDS_FILE: rep 0 runs that prompt instead (prefill: a short warm-up).
// Output: one JSON line per rep and phase ({"rep","phase","n","ms","profile"}; decode lines add "tokens").
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/model/api.h"

using namespace espetero;

static std::vector<int32_t> read_ids(const char* path) {
  std::ifstream f(path);
  std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  std::string t;
  for (char c : all) {
    if (c >= '0' && c <= '9') {
      t += c;
    } else if (!t.empty()) {
      ids.push_back(int32_t(std::stoi(t)));
      t.clear();
    }
  }
  if (!t.empty()) ids.push_back(int32_t(std::stoi(t)));
  if (ids.empty()) throw std::runtime_error(std::string("no ids in ") + path);
  return ids;
}

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: %s MODEL_DIR IDS_FILE plain|chain|prefill GEN REPS [WARM_IDS_FILE]\n", argv[0]);
    return 2;
  }
  try {
    const std::vector<int32_t> ids = read_ids(argv[2]);
    const std::string mode = argv[3];
    const int gen = std::atoi(argv[4]), reps = std::atoi(argv[5]);
    const std::vector<int32_t> warm = argc > 6 ? read_ids(argv[6]) : ids;
    const int K = std::getenv("DS4_BENCH_CHAIN") ? std::atoi(std::getenv("DS4_BENCH_CHAIN")) : 8;
    if (mode != "plain" && mode != "chain" && mode != "prefill") throw std::runtime_error("bad mode " + mode);
    LoadOptions o;
    const int need = int(std::max(ids.size(), warm.size())) + gen + K + 64;
    o.max_ctx = std::max(16384, (need + 4095) / 4096 * 4096);
    o.slots = 2;
    auto ms = [](auto a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
    auto t0 = std::chrono::steady_clock::now();
    auto m = NativeModel::load(argv[1], o);
    std::printf("{\"phase\":\"load\",\"ms\":%.1f,\"max_ctx\":%d,\"mode\":\"%s\",\"n_prompt\":%zu,\"gen\":%d,\"K\":%d}\n", ms(t0),
                o.max_ctx, mode.c_str(), ids.size(), gen, K);
    std::fflush(stdout);
    for (int rep = 0; rep < reps; ++rep) {
      const std::vector<int32_t>& p = rep == 0 ? warm : ids;
      const int s = m->slot_alloc();
      if (s < 0) throw std::runtime_error("no free slot");
      TreeSpec t;
      t.parent = -1;
      t.save = s;
      t.root = p.data();
      t.root_len = int(p.size());
      t.score_root = true;
      int32_t arg = -1;
      t.out_argmax = &arg;
      m->set_option("expert_stats_reset", 1);
      auto t1 = std::chrono::steady_clock::now();
      m->run({t});
      const double pf = ms(t1);
      std::printf("{\"rep\":%d,\"phase\":\"prefill\",\"n\":%zu,\"ms\":%.3f,\"argmax\":%d,\"profile\":%s}\n", rep, p.size(), pf, arg,
                  m->profile_json().c_str());
      std::fflush(stdout);
      if (mode != "prefill" && gen > 0) {
        std::vector<int32_t> out;
        m->set_option("expert_stats_reset", 1);
        auto t2 = std::chrono::steady_clock::now();
        if (mode == "plain") {
          for (int i = 0; i < gen; ++i) {
            TreeSpec d;
            d.parent = s, d.save = s, d.root = &arg, d.root_len = 1, d.score_root = true, d.out_argmax = &arg;
            m->run({d});
            out.push_back(arg);
          }
        } else {
          int32_t cur = arg;
          while (int(out.size()) < gen) {
            TreeSpec d;
            d.parent = s, d.save = s, d.root = &cur, d.root_len = 1, d.score_root = true;
            std::vector<int32_t> c(static_cast<size_t>(K));
            m->run_chain({d}, K, c.data());
            for (int32_t x : c) out.push_back(x);
            cur = c.back();
          }
        }
        const double dm = ms(t2);
        std::printf("{\"rep\":%d,\"phase\":\"decode\",\"n\":%zu,\"ms\":%.3f,\"profile\":%s,\"tokens\":[", rep, out.size(), dm,
                    m->profile_json().c_str());
        for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
        std::printf("]}\n");
        std::fflush(stdout);
      }
      m->slot_free(s);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
