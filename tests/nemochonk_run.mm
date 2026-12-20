// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// NemoChonk development driver (src/model/impl/nemochonk_model.h): one prefill of token ids, every block's
// residual streams dumped for tools/nemochonk_compare.py against tools/nemochonk_ref.py --dump.
//
//   build/nemochonk_run MODEL_DIR IDS_FILE OUT_DIR|- [blocks] [split]     (- : no dumps, for timings)
//
// IDS_FILE: comma- or newline-separated token ids. split P > 0: a pass over the first P ids, then one decode pass
// per remaining id (the state carried across passes); the passes' dumps are concatenated row by row, so the same
// comparison checks decoding. The logits of every row go to OUT_DIR/logits.f32 [T][V]. ESPETERO_NEMOCHONK_MTP=1:
// the MTP block over (final-normed state of row t, id t + 1) for every row, logits to mtp_logits.f32 [T - 1][V].
// ESPETERO_NEMOCHONK_IMAGE=DIR: the vision tower alone on DIR/pixels.f32 + grid.i32 (tools/nemochonk_vision_ref.py),
// its [IMG] embeddings to OUT_DIR/emb.f32 (the ids are not used).
#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "../src/model/impl/nemochonk_model.h"
#include "kernels_src.h"

using namespace espetero;
using namespace espetero::native;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR IDS_FILE OUT_DIR|- [blocks] [split]\n", argv[0]);
    return 2;
  }
  try {
    std::vector<int32_t> ids;
    {
      std::string s = read_file(argv[2]);
      for (char& ch : s)
        if (ch == ',' || ch == '\n' || ch == '\r') ch = ' ';
      std::istringstream in(s);
      for (int32_t v; in >> v;) ids.push_back(v);
    }
    if (ids.empty()) throw std::runtime_error("no token ids");
    const int blocks = argc > 4 ? std::atoi(argv[4]) : 0;
    const int split = argc > 5 ? std::atoi(argv[5]) : 0;
    const std::string out = std::string(argv[3]) == "-" ? std::string() : std::string(argv[3]);
    if (!out.empty()) ::mkdir(out.c_str(), 0755);
    const int T = int(ids.size());
    const char* cslots = std::getenv("ESPETERO_NEMOCHONK_CACHE_SLOTS");
    nemochonk::DevModel m(argv[1], std::string(espetero_kernels_metal, espetero_kernels_metal_len), blocks,
                          std::max(4096, T + 64), (std::getenv("ESPETERO_NEMOCHONK_BENCH_ROWS") || std::getenv("ESPETERO_NEMOCHONK_BENCH_DRAFT")) ? 2 : 1, 4096, 0, cslots ? std::atoi(cslots) : 0, std::max(1, T));
    const int V = m.cfg().V, D = m.cfg().D;
    if (const char* idir = std::getenv("ESPETERO_NEMOCHONK_IMAGE")) {  // the vision tower alone on a reference's patches
      const std::string d = idir, g = read_file(d + "/grid.i32"), px = read_file(d + "/pixels.f32");
      int32_t gr[2] = {0, 0};
      if (g.size() >= 8) std::memcpy(gr, g.data(), 8);
      ImageRef im;
      im.pixels = reinterpret_cast<const float*>(px.data());
      im.grid_h = gr[0], im.grid_w = gr[1];
      if (px.size() != size_t(gr[0]) * size_t(gr[1]) * size_t(m.cfg().v_ch * m.cfg().v_patch * m.cfg().v_patch) * 4)
        throw std::runtime_error("ESPETERO_NEMOCHONK_IMAGE: pixels.f32 does not match grid.i32");
      const int nt = (gr[0] / m.cfg().v_merge) * (gr[1] / m.cfg().v_merge);
      std::vector<float> e(size_t(nt) * size_t(D));
      for (int rep = 0; rep < 2; ++rep) {  // the second run without first-use costs
        const auto ti = Clock::now();
        m.encode_images({im}, e.data());
        std::fprintf(stderr, "vision: %d x %d patches -> %d tokens in %.1f ms\n", gr[0], gr[1], nt, ms_since(ti));
      }
      if (!out.empty()) {
        FILE* f = std::fopen((out + "/emb.f32").c_str(), "wb");
        if (!f || std::fwrite(e.data(), 4, e.size(), f) != e.size()) throw std::runtime_error("cannot write emb.f32");
        std::fclose(f);
      }
      return 0;
    }
    std::vector<float> logits, hidden;
    const auto t0 = Clock::now();
    nemochonk::Seq& q = m.seq(0);
    std::vector<std::string> dirs;
    auto pass = [&](const int32_t* p, int n, float* lg, float* hd) {
      const std::string d = out.empty() ? std::string() : out + "/pass" + std::to_string(dirs.size());
      if (!d.empty()) ::mkdir(d.c_str(), 0755);
      m.forward(q, p, n, lg, n, d, hd);
      dirs.push_back(d);
    };
    if (m.has_head()) logits.resize(size_t(T) * V), hidden.resize(size_t(T) * D);
    const bool head = m.has_head();
    if (split <= 0 || split >= T) {
      pass(ids.data(), T, head ? logits.data() : nullptr, head ? hidden.data() : nullptr);
      std::fprintf(stderr, "prefill of %d tokens over %d blocks: %.2f s (GPU %.1f ms)\n", T, m.blocks(), ms_since(t0) / 1e3, m.gpu_ms());
    } else {
      pass(ids.data(), split, head ? logits.data() : nullptr, head ? hidden.data() : nullptr);
      const double pre = m.gpu_ms();
      for (int i = split; i < T; ++i)
        pass(&ids[size_t(i)], 1, head ? logits.data() + size_t(i) * V : nullptr, head ? hidden.data() + size_t(i) * D : nullptr);
      std::fprintf(stderr, "prefill of %d tokens, then %d decode steps over %d blocks: GPU %.1f ms + %.2f ms per step\n", split,
                   T - split, m.blocks(), pre, (m.gpu_ms() - pre) / (T - split));
    }
    if (const char* br = std::getenv("ESPETERO_NEMOCHONK_BENCH_ROWS"); br && head) {
      // pass time by rows (a speculative step's root + drafts), each pass continuing the prompt from a copy
      std::vector<int> rows;
      {
        std::string s = br;
        for (char& ch : s)
          if (ch == ',') ch = ' ';
        std::istringstream in(s);
        for (int v; in >> v;) rows.push_back(v);
      }
      nemochonk::Seq& w = m.seq(1);
      nemochonk::Enc::prof_report();  // (ESPETERO_NEMOCHONK_PROF: the prompt's, then each row count's 7 passes)
      for (int R : rows) {
        if (R < 1 || R > T) continue;
        std::vector<float> lg(size_t(R) * V);
        std::vector<double> wall, gpu;
        for (int rep = 0; rep < 7; ++rep) {
          m.fork(w, q);
          std::vector<int32_t> t(static_cast<size_t>(R));
          for (int i = 0; i < R; ++i) t[size_t(i)] = ids[size_t((i * 7 + rep * 3) % T)];
          const double g0 = m.gpu_ms();
          const auto w0 = Clock::now();
          m.forward(w, t.data(), R, lg.data(), R);
          if (rep > 0) wall.push_back(ms_since(w0)), gpu.push_back(m.gpu_ms() - g0);
          if (rep == 1) {  // a checksum of the logits (the same rows by any kernel path that computes them alike)
            double cs = 0;
            for (size_t i = 0; i < lg.size(); ++i) cs += double(lg[i]) * double(1 + i % 7);
            std::fprintf(stderr, "bench: %d rows: logits checksum %.9e\n", R, cs);
          }
        }
        std::sort(wall.begin(), wall.end());
        std::sort(gpu.begin(), gpu.end());
        std::fprintf(stderr, "bench: %d rows: %.2f ms wall, %.2f ms GPU (median of %zu)\n", R, wall[wall.size() / 2],
                     gpu[gpu.size() / 2], wall.size());
        nemochonk::Enc::prof_report();
      }
    }
    if (const char* bd = std::getenv("ESPETERO_NEMOCHONK_BENCH_DRAFT"); bd && head && m.has_mtp() && T > 1) {
      // a draft of k tokens after the prompt, step by step through the host vs the GPU chain, interleaved
      const int k = std::max(1, std::min(16, std::atoi(bd)));
      // ESPETERO_NEMOCHONK_BENCH_DRAFT_ROWS=r: the draft's MTP pass over the prompt's last r rows (a serving draft:
      // 1-4); ESPETERO_NEMOCHONK_PROF: the GPU chain alone, profiled
      const char* dr = std::getenv("ESPETERO_NEMOCHONK_BENCH_DRAFT_ROWS");
      const int r = std::max(1, std::min(T - 1, dr ? std::atoi(dr) : T - 1));
      const bool prof = std::getenv("ESPETERO_NEMOCHONK_PROF") != nullptr;
      const float* hr = hidden.data() + size_t(T - 1 - r) * m.cfg().D;
      const int32_t* xr = ids.data() + (T - r);
      nemochonk::Enc::prof_report();
      std::vector<float> lg(static_cast<size_t>(V)), h(static_cast<size_t>(T) * m.cfg().D), ho(static_cast<size_t>(m.cfg().D));
      std::vector<int32_t> a(static_cast<size_t>(k)), b(static_cast<size_t>(k)), b2(static_cast<size_t>(k));
      std::vector<double> tc, tg;
      for (int rep = 0; rep < 15; ++rep) {
        nemochonk::Seq& w = m.seq(1);
        for (int mode = prof ? 1 : 0; mode < 2; ++mode) {
          m.fork(w, q);
          w.mtp_len = T - 1 - r;
          const double g0 = m.gpu_ms();
          const auto w0 = Clock::now();
          if (mode == 0) {
            m.mtp(w, hr, xr, r, lg.data(), 1, h.data(), "", true);
            std::copy(h.begin() + long(size_t(r - 1) * m.cfg().D), h.begin() + long(size_t(r) * m.cfg().D), ho.begin());
            for (int j = 0; j < k; ++j) {
              if (j > 0) m.mtp(w, ho.data(), &a[size_t(j - 1)], 1, lg.data(), 1, ho.data(), "", true);
              a[size_t(j)] = int32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
            }
          } else {
            m.mtp_chain(w, hr, xr, r, k, b.data(), b2.data());
          }
          const double ms = ms_since(w0);
          (void)g0;
          if (rep > 0) (mode ? tg : tc).push_back(ms);
        }
        if (rep == 1 && !prof && a != b) std::fprintf(stderr, "bench draft: the chains differ\n");
      }
      nemochonk::Enc::prof_report();
      std::sort(tc.begin(), tc.end());
      std::sort(tg.begin(), tg.end());
      std::fprintf(stderr, "bench draft: %d rows + %d steps: host %.2f ms, GPU chain %.2f ms (medians of %zu)\n", r, k,
                   tc.empty() ? 0.0 : tc[tc.size() / 2], tg[tg.size() / 2], tg.size());
    }
    if (!out.empty()) {
      for (int b = 0; b < m.blocks(); ++b) {
        const std::string name = "h" + std::to_string(b) + ".f32";
        std::string all;
        for (const std::string& d : dirs) all += read_file(d + "/" + name);
        FILE* f = std::fopen((out + "/" + name).c_str(), "wb");
        std::fwrite(all.data(), 1, all.size(), f);
        std::fclose(f);
      }
      if (head) {
        FILE* f = std::fopen((out + "/logits.f32").c_str(), "wb");
        std::fwrite(logits.data(), 4, logits.size(), f);
        std::fclose(f);
        f = std::fopen((out + "/hidden.f32").c_str(), "wb");
        std::fwrite(hidden.data(), 4, hidden.size(), f);
        std::fclose(f);
      }
    }
    if (head && env_on("ESPETERO_NEMOCHONK_MTP") && T > 1) {
      if (!m.has_mtp()) throw std::runtime_error("no MTP block");
      std::vector<float> ml(size_t(T - 1) * V);
      m.mtp(q, hidden.data(), ids.data() + 1, T - 1, ml.data(), T - 1);
      if (!out.empty()) {
        FILE* f = std::fopen((out + "/mtp_logits.f32").c_str(), "wb");
        std::fwrite(ml.data(), 4, ml.size(), f);
        std::fclose(f);
      }
      int hit = 0;
      for (int t = 0; t + 2 < T + 0 && t < T - 2; ++t) {
        const float* r = ml.data() + size_t(t) * V;
        int am = 0;
        for (int i = 1; i < V; ++i)
          if (r[i] > r[am]) am = i;
        hit += am == ids[size_t(t + 2)];
      }
      std::fprintf(stderr, "mtp: %d rows, step-1 top1 vs the next-next token %d / %d\n", T - 1, hit, T - 2);
    }
    if (head) {
      std::string am;
      for (int t = 0; t < T; ++t) {
        const float* r = logits.data() + size_t(t) * V;
        int a = 0;
        for (int i = 1; i < V; ++i)
          if (r[i] > r[a]) a = i;
        am += (t ? "," : "") + std::to_string(a);
      }
      std::printf("argmax per position: %s\n", am.c_str());
    }
    std::fprintf(stderr, "expert cache: %s\n", m.cache_json().c_str());
    espetero::native::nemochonk::Enc::prof_report();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
