// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// DeepSeek-V4.1 development driver: prefill a token list, then greedy decode.
//   build/dsv4_run MODEL_DIR 0,1234,... [new_tokens] [chunk]
// ESPETERO_DS4_DUMP=dir writes each layer's residual streams of the prefill.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "../src/model/api.h"
#include "../src/vision/vision.h"

using namespace espetero;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s MODEL_DIR ids [new_tokens] [chunk]\n", argv[0]);
    return 2;
  }
  std::vector<int32_t> ids;
  {
    std::stringstream ss(argv[2]);
    std::string t;
    while (std::getline(ss, t, ',')) ids.push_back(int32_t(std::stoi(t)));
  }
  const int gen = argc > 3 ? std::atoi(argv[3]) : 8;
  const int chunk = argc > 4 ? std::atoi(argv[4]) : 0;
  // the last `tf` ids are fed one decode step at a time (teacher forcing) after the prefill
  const int tf = argc > 5 ? std::atoi(argv[5]) : 0;
  std::vector<int32_t> forced(ids.end() - tf, ids.end());
  ids.resize(ids.size() - size_t(tf));
  try {
    LoadOptions o;
    o.max_ctx = std::getenv("DS4_RUN_CTX") ? std::atoi(std::getenv("DS4_RUN_CTX")) : 16384;  // DS4_RUN_CTX=n: longer prompts
    o.slots = 2;
    if (chunk > 0) o.max_rows = chunk;
    auto t0 = std::chrono::steady_clock::now();
    auto m = NativeModel::load(argv[1], o);
    auto ms = [&](auto a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
    std::fprintf(stderr, "loaded in %.1f s\n", ms(t0) / 1e3);
    if (const char* b = std::getenv("DS4_RUN_BATCH")) {  // two prompts: separately, then as one pass of two trees
      std::vector<int32_t> ids2;
      std::stringstream s2(b);
      std::string t;
      while (std::getline(s2, t, ',')) ids2.push_back(int32_t(std::stoi(t)));
      auto one = [&](const std::vector<int32_t>& v, std::vector<float>& lg) {
        TreeSpec t1;
        t1.root = v.data(), t1.root_len = int(v.size()), t1.score_root = true, t1.want_logits = true;
        m->run({t1});
        lg.assign(m->logits(0, 0), m->logits(0, 0) + m->info().vocab);
      };
      std::vector<float> a, bb, a2, b2;
      one(ids, a);
      one(ids2, bb);
      TreeSpec x, y;
      x.root = ids.data(), x.root_len = int(ids.size()), x.score_root = true, x.want_logits = true;
      y.root = ids2.data(), y.root_len = int(ids2.size()), y.score_root = true, y.want_logits = true;
      m->run({x, y});
      a2.assign(m->logits(0, 0), m->logits(0, 0) + m->info().vocab);
      b2.assign(m->logits(1, 0), m->logits(1, 0) + m->info().vocab);
      auto cmp = [](const std::vector<float>& u, const std::vector<float>& v) {
        double d = 0, n = 0;
        int au = 0, av = 0;
        for (size_t i = 0; i < u.size(); ++i) {
          d += (u[i] - v[i]) * (u[i] - v[i]), n += v[i] * v[i];
          if (u[i] > u[size_t(au)]) au = int(i);
          if (v[i] > v[size_t(av)]) av = int(i);
        }
        std::printf("rel %.2e argmax %d %d\n", std::sqrt(d / n), au, av);
      };
      cmp(a2, a);
      cmp(b2, bb);
      return 0;
    }
    if (const char* ip = std::getenv("DS4_RUN_IMAGE")) {  // preprocess an image and dump its pixels and run embeddings
      vision::RGBImage rgb;
      std::string err;
      if (!vision::load_rgb_file(ip, rgb, err)) throw std::runtime_error(err);
      const ModelInfo& I = m->info();
      vision::Prepared p = vision::preprocess_deepseek(rgb, I.vision_patch, I.vision_merge, I.vision_max_tokens, I.vision_min_pixels);
      ImageRef r;
      r.pixels = p.pixels.data(), r.grid_h = p.grid_h, r.grid_w = p.grid_w;
      const int lh = (p.grid_h + 2) / 3, lw = (p.grid_w + 2) / 3, n = lh * (lw + 1) + 2;
      std::vector<float> emb(size_t(n) * size_t(I.hidden));
      auto t4 = std::chrono::steady_clock::now();
      m->encode_images({r}, emb.data());
      std::printf("image %dx%d -> patches %dx%d, run %d tokens, encoded in %.0f ms\n", rgb.width, rgb.height, p.grid_h, p.grid_w, n, ms(t4));
      FILE* f = std::fopen("ds4_img_pixels.f32", "wb");
      std::fwrite(p.pixels.data(), 4, p.pixels.size(), f);
      std::fclose(f);
      f = std::fopen("ds4_img_emb.f32", "wb");
      std::fwrite(emb.data(), 4, emb.size(), f);
      std::fclose(f);
      return 0;
    }
    // DS4_RUN_REPEAT=n: the prompt's prefill n - 1 times first in a slot of its own (warms the expert cache: the
    // measured prefill after them reads nothing a warm server would not)
    for (int r = 1, rep = std::getenv("DS4_RUN_REPEAT") ? std::atoi(std::getenv("DS4_RUN_REPEAT")) : 1; r < rep; ++r) {
      const int s0 = m->slot_alloc();
      TreeSpec w;
      w.parent = -1, w.save = s0, w.root = ids.data(), w.root_len = int(ids.size()), w.score_root = true;
      auto tw = std::chrono::steady_clock::now();
      m->run({w});
      std::printf("prefill %d of the repeats: %.1f s\n%s\n", r, ms(tw) / 1e3, m->profile_json().c_str());
      m->slot_free(s0);
    }
    const int s = m->slot_alloc();
    TreeSpec t;
    t.parent = -1;
    t.save = s;
    t.root = ids.data();
    t.root_len = int(ids.size());
    t.score_root = true;
    int32_t arg = -1;
    t.out_argmax = &arg;
    t.topk = 5;
    t.temperature = 1.0f;
    // DS4_RUN_PLOGITS=file: the prefill's last-position logits (fp32), for the reference comparisons
    const char* plog = std::getenv("DS4_RUN_PLOGITS");
    // DS4_RUN_NLL=1: the teacher-forced ids' negative log-likelihoods (perplexity over the forced tail)
    const bool nll = std::getenv("DS4_RUN_NLL") && std::atoi(std::getenv("DS4_RUN_NLL")) != 0;
    if (plog || nll) t.want_logits = true;
    auto t1 = std::chrono::steady_clock::now();
    m->run({t});
    const double pf = ms(t1);
    if (plog)
      if (FILE* f = std::fopen(plog, "wb")) {
        std::fwrite(m->logits(0, 0), 4, size_t(m->info().vocab), f);
        std::fclose(f);
      }
    TopK k = m->topk(0, 0);
    // DS4_RUN_HASH=1: a hash of every logit after the prefill and each step (exact comparisons between runs).
    static const bool want_hash = std::getenv("DS4_RUN_HASH") && std::atoi(std::getenv("DS4_RUN_HASH")) != 0;
    auto hash = [&]() -> std::string {
      if (!want_hash) return "";
      const float* L = m->logits(0, 0);
      uint64_t h = 1469598103934665603ull;
      for (int i = 0; i < m->info().vocab; ++i) {
        uint32_t u;
        std::memcpy(&u, L + i, 4);
        h = (h ^ u) * 1099511628211ull;
      }
      char buf[32];
      std::snprintf(buf, sizeof buf, " hash %016llx", (unsigned long long)h);
      return buf;
    };
    std::printf("prefill %zu tokens: %.1f s (%.1f tok/s); argmax %d%s; top5:", ids.size(), pf / 1e3, ids.size() / (pf / 1e3), arg,
                hash().c_str());
    for (int i = 0; i < k.n; ++i) std::printf(" %d(%.3f)", k.ids[i], k.x[i]);
    std::printf("\n%s\n", m->profile_json().c_str());
    std::fflush(stdout);
    double nll_sum = 0;
    int nll_n = 0, nll_top1 = 0;
    auto score = [&](int32_t next) {  // -log p(next) under the current logits
      const float* L = m->logits(0, 0);
      const int V = m->info().vocab;
      double mx = L[0];
      for (int i = 1; i < V; ++i) mx = std::max(mx, double(L[i]));
      double z = 0;
      for (int i = 0; i < V; ++i) z += std::exp(double(L[i]) - mx);
      nll_sum += mx + std::log(z) - double(L[next]);
      nll_top1 += arg == next;
      ++nll_n;
    };
    for (int32_t f : forced) {
      if (nll) score(f);
      TreeSpec d;
      d.parent = s;
      d.save = s;
      d.root = &f;
      d.root_len = 1;
      d.score_root = true;
      d.want_logits = nll;
      d.out_argmax = &arg;
      auto t2 = std::chrono::steady_clock::now();
      m->run({d});
      if (!nll) std::printf("forced %d -> %d  %.0f ms\n", f, arg, ms(t2));
    }
    if (nll && nll_n)
      std::printf("nll: %d forced tokens, mean %.4f, ppl %.4f, top1 %.3f\n", nll_n, nll_sum / nll_n, std::exp(nll_sum / nll_n),
                  double(nll_top1) / nll_n);
    if (const char* ch = std::getenv("DS4_RUN_CHAIN")) {  // gen tokens in chains of K steps (DSpark when available)
      const int K = std::atoi(ch);
      std::vector<int32_t> all;
      int32_t cur = arg;
      m->set_option("expert_stats_reset", 1);
      auto t3 = std::chrono::steady_clock::now();
      while (int(all.size()) < gen) {
        TreeSpec d;
        d.parent = s;
        d.save = s;
        d.root = &cur;
        d.root_len = 1;
        d.score_root = true;
        std::vector<int32_t> o(static_cast<size_t>(K));
        m->run_chain({d}, K, o.data());
        for (int32_t x : o) all.push_back(x);
        cur = o.back();
      }
      const double ms3 = ms(t3);
      std::printf("chain K=%d: %zu tokens in %.1f s = %.2f tok/s\n%s\ntokens:", K, all.size(), ms3 / 1e3, all.size() / (ms3 / 1e3),
                  m->profile_json().c_str());
      for (int32_t x : all) std::printf(" %d", x);
      std::printf("\n");
      if (want_hash) {  // one plain step after the chain: the slot's state, compared through the logits
        TreeSpec d;
        d.parent = s, d.save = s, d.root = &cur, d.root_len = 1, d.score_root = true, d.out_argmax = &arg;
        m->run({d});
        std::printf("after chain: token %d -> %d %s\n", cur, arg, hash().c_str());
      }
      return 0;
    }
    // DS4_RUN_LOGITS=file: every step's logits (fp32) appended; DS4_RUN_SUM=1: one profile over all steps
    FILE* lf = std::getenv("DS4_RUN_LOGITS") ? std::fopen(std::getenv("DS4_RUN_LOGITS"), "wb") : nullptr;
    const bool sum = std::getenv("DS4_RUN_SUM") && std::atoi(std::getenv("DS4_RUN_SUM")) != 0;
    std::vector<int32_t> out;
    if (sum) m->set_option("expert_stats_reset", 1);
    auto t5 = std::chrono::steady_clock::now();
    for (int i = 0; i < gen; ++i) {
      TreeSpec d;
      d.parent = s;
      d.save = s;
      d.root = &arg;
      d.root_len = 1;
      d.score_root = true;
      d.want_logits = lf != nullptr;
      d.out_argmax = &arg;
      if (!sum) m->set_option("expert_stats_reset", 1);
      auto t2 = std::chrono::steady_clock::now();
      const int32_t tok = arg;
      m->run({d});
      if (lf) std::fwrite(m->logits(0, 0), 4, size_t(m->info().vocab), lf);
      if (sum) std::printf("step %d: token %d -> %d  %.0f ms%s\n", i, tok, arg, ms(t2), hash().c_str());
      else std::printf("step %d: token %d -> %d  %.0f ms %s %s\n", i, tok, arg, ms(t2), hash().c_str(), m->profile_json().c_str());
      std::fflush(stdout);
      out.push_back(arg);
    }
    if (lf) std::fclose(lf);
    if (sum) std::printf("decode %d tokens: %.2f tok/s\n%s\n", gen, gen / (ms(t5) / 1e3), m->profile_json().c_str());
    std::printf("generated:");
    for (int32_t x : out) std::printf(" %d", x);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
