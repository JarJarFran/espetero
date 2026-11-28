// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Inkling 2 development driver (src/model/impl/inkling2_model.h): per-token NLL, argmax and log-sum-exp over
// token windows, for parity against a reference and for perplexity.
//
//   build/inkling2_run MODEL_DIR MODE IDS.i32 W N OUT_DIR [passes] [dump_dir]
//
// IDS.i32: int32 token ids. MODE:
//   tree    W windows of N ids (IDS holds W x N): one prefill per window, row i's logits score id i + 1
//   decode  the same windows decoded one token at a time (every state carried across passes)
//   split:P the same windows: a prefill of the first P ids, then one token at a time (rows before P - 1 unscored: 0)
//   ppl     W chunks of N consecutive ids from the start of IDS, each from an empty context; rows N/2 .. N-2
//           are scored (the perplexity convention of scoring the second half of every chunk)
// OUT_DIR gets nll.f32 / argmax.i32 / lse.f32 ([W][scored]) and summary.json. passes: loop passes (0: the
// checkpoint's). dump_dir: per-layer dumps of the first window's first pass. INK_ROWS: rows per pass (default
// min(1024, N)).
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/model/impl/inkling2_model.h"
#include "../src/util/json.h"
#include "kernels_src.h"

using namespace espetero;
using namespace espetero::native;

static void score(const float* L, int V, int next, float& nll, int& am, float& lse) {
  float mx = L[0];
  am = 0;
  for (int i = 1; i < V; ++i)
    if (L[i] > mx) mx = L[i], am = i;
  double s = 0;
  for (int i = 0; i < V; ++i) s += std::exp(double(L[i] - mx));
  lse = float(double(mx) + std::log(s));
  nll = next >= 0 ? float(double(lse) - double(L[next])) : 0.0f;
}

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s MODEL_DIR tree|decode|split:P|ppl IDS.i32 W N OUT_DIR [passes] [dump_dir]\n", argv[0]);
    return 2;
  }
  try {
    const std::string mode = argv[2];
    const std::string raw = read_file(argv[3]);
    const std::vector<int32_t> ids(reinterpret_cast<const int32_t*>(raw.data()), reinterpret_cast<const int32_t*>(raw.data()) + raw.size() / 4);
    const int W = std::atoi(argv[4]), N = std::atoi(argv[5]);
    const std::string out = argv[6];
    const int passes = argc > 7 ? std::atoi(argv[7]) : 0;
    const std::string dump = argc > 8 ? argv[8] : "";
    if (size_t(W) * size_t(N) > ids.size()) throw std::runtime_error("IDS holds fewer than W x N ids");
    ::mkdir(out.c_str(), 0755);
    if (!dump.empty()) ::mkdir(dump.c_str(), 0755);
    if (mode.rfind("bench:", 0) == 0) {  // bench:P:G:R  a P-id prompt (IDS's first), G greedy tokens, R repetitions (medians)
      int P = 0, G = 0, R = 0;
      if (std::sscanf(mode.c_str(), "bench:%d:%d:%d", &P, &G, &R) != 3 || P < 1 || G < 1 || R < 1) throw std::runtime_error("bench:P:G:R");
      if (size_t(P) > ids.size()) throw std::runtime_error("bench: IDS shorter than P");
      ::mkdir(out.c_str(), 0755);
      const auto tl = Clock::now();
      inkling2::DevModel m(argv[1], std::string(espetero_kernels_metal, espetero_kernels_metal_len), P + G + 64, 1, std::min(1024, P),
                           1, passes);
      const double load_s = ms_since(tl) / 1e3;
      const int V = m.cfg().Vu;
      std::vector<float> lg(static_cast<size_t>(V), 0.0f);
      std::vector<double> pre, dec;
      std::vector<int32_t> gen;
      size_t peak = 0;
      // warmup: a short prefill and a few tokens (pipelines, first-touch of the weights)
      {
        inkling2::Seq& q = m.seq(0);
        m.reset(q, passes);
        m.forward(q, ids.data(), std::min(P, 16), lg.data(), 1);
        for (int i = 0; i < 4; ++i) m.forward(q, ids.data() + i, 1, lg.data(), 1);
      }
      for (int r = 0; r < R; ++r) {
        inkling2::Seq& q = m.seq(0);
        m.reset(q, passes);
        const auto t1 = Clock::now();
        m.forward(q, ids.data(), P, lg.data(), 1);
        pre.push_back(ms_since(t1));
        std::vector<int32_t> g;
        const auto t2 = Clock::now();
        for (int i = 0; i < G; ++i) {
          int am = 0;
          for (int k = 1; k < V; ++k)
            if (lg[size_t(k)] > lg[size_t(am)]) am = k;
          g.push_back(am);
          if (i + 1 < G) m.forward(q, &g.back(), 1, lg.data(), 1);
        }
        dec.push_back(ms_since(t2));
        peak = std::max(peak, size_t([m.rt().dev currentAllocatedSize]));
        if (r == 0) gen = g;
        else if (g != gen) std::fprintf(stderr, "bench: repetition %d generated other tokens\n", r);
      }
      auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      const double pm = med(pre), dm = med(dec);
      std::string gs;
      for (int32_t x : gen) gs += (gs.empty() ? "" : ",") + std::to_string(x);
      char buf[512];
      std::snprintf(buf, sizeof buf,
                    "{\"mode\":\"bench\",\"prompt\":%d,\"gen\":%d,\"reps\":%d,\"passes\":%d,\"load_s\":%.1f,\"prefill_ms\":%.1f,"
                    "\"prefill_tok_s\":%.2f,\"decode_ms\":%.1f,\"decode_tok_s\":%.3f,\"ms_per_token\":%.3f,\"gpu_alloc_peak_gb\":%.2f,",
                    P, G, R, passes > 0 ? passes : m.passes(), load_s, pm, P / pm * 1e3, dm, (G - 1) / dm * 1e3, dm / (G - 1), double(peak) / 1e9);
      const std::string js = std::string(buf) + "\"tokens\":[" + gs + "]}\n";
      if (FILE* f = std::fopen((out + "/bench.json").c_str(), "wb")) {
        std::fputs(js.c_str(), f);
        std::fclose(f);
      }
      std::fputs(js.c_str(), stdout);
      return 0;
    }
    if (mode == "batch") {  // the W windows decoded together, one token of each per pass (batched decode)
      ::mkdir(out.c_str(), 0755);
      const int rows0 = std::max(W, 8);
      inkling2::DevModel m(argv[1], std::string(espetero_kernels_metal, espetero_kernels_metal_len), N + 16, W, rows0, W, passes);
      const int V = m.cfg().Vu;
      std::vector<float> nll(size_t(W) * size_t(N - 1)), lse(nll.size());
      std::vector<int32_t> am(nll.size());
      std::vector<std::vector<float>> lg(size_t(W), std::vector<float>(static_cast<size_t>(V), 0.0f));
      for (int w = 0; w < W; ++w) m.reset(m.seq(w), passes);
      const double g0 = m.gpu_ms();
      for (int i = 0; i < N - 1; ++i) {
        std::vector<inkling2::DevModel::Part> parts;
        for (int w = 0; w < W; ++w) parts.push_back({&m.seq(w), ids.data() + size_t(w) * size_t(N) + size_t(i), 1, 1, lg[size_t(w)].data()});
        m.pass(parts);
        for (int w = 0; w < W; ++w) {
          const size_t o = size_t(w) * size_t(N - 1) + size_t(i);
          score(lg[size_t(w)].data(), V, ids[size_t(w) * size_t(N) + size_t(i) + 1], nll[o], am[o], lse[o]);
        }
      }
      auto wr2 = [&](const std::string& n, const void* p, size_t b) {
        if (FILE* f = std::fopen((out + "/" + n).c_str(), "wb")) {
          std::fwrite(p, 1, b, f);
          std::fclose(f);
        }
      };
      wr2("nll.f32", nll.data(), nll.size() * 4);
      wr2("lse.f32", lse.data(), lse.size() * 4);
      wr2("argmax.i32", am.data(), am.size() * 4);
      double sm = 0;
      for (float v : nll) sm += v;
      std::printf("{\"mode\":\"batch\",\"windows\":%d,\"n\":%d,\"mean_nll\":%.6f,\"decode_steps\":%d,\"gpu_ms\":%.1f}\n", W, N,
                  sm / double(nll.size()), N - 1, m.gpu_ms() - g0);
      return 0;
    }
    const bool ppl = mode == "ppl";
    const int split = mode.rfind("split:", 0) == 0 ? std::atoi(mode.c_str() + 6) : mode == "decode" ? 1 : 0;
    const int first = ppl ? N / 2 : 0;           // first scored row
    const int nsc = N - 1 - first;               // scored rows per window
    const int rows = std::getenv("INK_ROWS") ? std::max(8, std::atoi(std::getenv("INK_ROWS"))) : std::min(1024, N);  // rows per pass
    const auto t0 = Clock::now();
    inkling2::DevModel m(argv[1], std::string(espetero_kernels_metal, espetero_kernels_metal_len), std::max(N + 16, 256), 1, rows,
                         std::max(1, std::min(N, rows)), passes);
    const double load_s = ms_since(t0) / 1e3;
    const int V = m.cfg().Vu;
    std::vector<float> nll(size_t(W) * size_t(nsc)), lse(nll.size());
    std::vector<int32_t> am(nll.size());
    std::vector<float> lg;
    double prefill_ms = 0, decode_ms = 0;
    int prefill_tok = 0, decode_tok = 0;
    for (int w = 0; w < W; ++w) {
      const int32_t* x = ids.data() + size_t(w) * size_t(N);
      inkling2::Seq& q = m.seq(0);
      m.reset(q, passes);
      const std::string dd = w == 0 ? dump : "";
      if (!split) {
        const int nl = N - first;  // logits of rows first .. N-1
        lg.resize(size_t(nl) * size_t(V));
        const double g0 = m.gpu_ms();
        m.forward(q, x, N, lg.data(), nl, dd);
        prefill_ms += m.gpu_ms() - g0, prefill_tok += N;
        for (int i = 0; i < nsc; ++i) {
          const size_t o = size_t(w) * size_t(nsc) + size_t(i);
          score(lg.data() + size_t(i) * size_t(V), V, x[first + i + 1], nll[o], am[o], lse[o]);
        }
      } else {
        lg.resize(size_t(V));
        const int P = std::max(1, std::min(split, N));
        const double g0 = m.gpu_ms();
        m.forward(q, x, P, lg.data(), 1, dd);
        prefill_ms += m.gpu_ms() - g0, prefill_tok += P;
        auto put = [&](int row) {
          if (row < first || row >= N - 1) return;
          const size_t o = size_t(w) * size_t(nsc) + size_t(row - first);
          score(lg.data(), V, x[row + 1], nll[o], am[o], lse[o]);
        };
        put(P - 1);
        for (int i = P; i < N; ++i) {
          const double g1 = m.gpu_ms();
          m.forward(q, x + i, 1, lg.data(), 1);
          decode_ms += m.gpu_ms() - g1, ++decode_tok;
          put(i);
        }
      }
      std::fprintf(stderr, "window %d/%d done (%.1f s)\n", w + 1, W, ms_since(t0) / 1e3);
    }
    auto wr = [&](const std::string& n, const void* p, size_t b) {
      if (FILE* f = std::fopen((out + "/" + n).c_str(), "wb")) {
        std::fwrite(p, 1, b, f);
        std::fclose(f);
      }
    };
    wr("nll.f32", nll.data(), nll.size() * 4);
    wr("lse.f32", lse.data(), lse.size() * 4);
    wr("argmax.i32", am.data(), am.size() * 4);
    double s = 0;
    for (float v : nll) s += v;
    const double mean = s / double(std::max<size_t>(1, nll.size()));
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"mode\":\"%s\",\"windows\":%d,\"n\":%d,\"scored_per_window\":%d,\"passes\":%d,\"mean_nll\":%.6f,\"ppl\":%.5f,"
                  "\"load_s\":%.1f,\"prefill_tok\":%d,\"prefill_gpu_ms\":%.1f,\"decode_tok\":%d,\"decode_gpu_ms\":%.1f,"
                  "\"gpu_peak_gb\":%.2f}\n",
                  mode.c_str(), W, N, nsc, m.passes(), mean, std::exp(mean), load_s, prefill_tok, prefill_ms, decode_tok, decode_ms,
                  double([m.rt().dev currentAllocatedSize]) / 1e9);
    wr("summary.json", buf, std::strlen(buf));
    std::fputs(buf, stdout);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "inkling2_run: %s\n", e.what());
    return 1;
  }
}
