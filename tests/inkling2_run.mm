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
// checkpoint's). dump_dir: per-layer dumps of the first window's first pass.
#include <sys/stat.h>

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
    const bool ppl = mode == "ppl";
    const int split = mode.rfind("split:", 0) == 0 ? std::atoi(mode.c_str() + 6) : mode == "decode" ? 1 : 0;
    const int first = ppl ? N / 2 : 0;           // first scored row
    const int nsc = N - 1 - first;               // scored rows per window
    const int rows = std::min(1024, N);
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
