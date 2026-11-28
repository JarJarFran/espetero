// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The engine's own MLP activations of one prefill pass, through the calibration taps
// (NativeModel::set_activation_sink), for LingSante's SwiGLU-limit (clamp) check: per layer in
// [LO, HI), the MLP input (kMlpIn), the shared expert's SwiGLU output (kDownIn) and the routed
// experts' SwiGLU outputs (kExpertIn, with each pair's expert id, row and routing weight), as the
// engine stored them (fp16):
//
//   build/clamp_taps <model> <ids, comma-separated> <out dir> [--layers LO:HI] [--kv-gb G]
//
//   out/L<l>_k<kind>.f16       [rows][width] (kExpertIn: [rows * k][width], in the tapped pair order)
//   out/L<l>_k4.{ids,pos}.i32  kExpertIn: each pair's expert and row, [rows * k]
//   out/L<l>_k4.w.f32          kExpertIn: each pair's routing weight, [rows * k]
//   out/taps.json              one record per tap written: layer, kind, rows, width, k
//
// The model is loaded with build/kld_dump's options, so the pass runs the kernels the KLD scoring
// runs; the taps only copy buffers after them. ESPETERO_LING_DUMP / ESPETERO_LING_FORCE_ROUTES
// (ling.h) apply as with any tool.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/model/api.h"

using namespace espetero;

namespace {

void write_file(const std::string& f, const void* p, size_t bytes) {
  std::FILE* fh = std::fopen(f.c_str(), "wb");
  if (!fh || std::fwrite(p, 1, bytes, fh) != bytes) {
    std::perror(f.c_str());
    std::exit(1);
  }
  std::fclose(fh);
}

struct RawSink : ActivationSink {
  std::string dir;
  int lo = 0, hi = 1 << 30;
  std::string recs;

  void tap_route_weights(int layer, const float* w, int pairs) override {
    if (layer < lo || layer >= hi) return;
    write_file(dir + "/L" + std::to_string(layer) + "_k4.w.f32", w, size_t(pairs) * 4);
  }

  void tap(int layer, int kind, const uint16_t* rows, int n, int width, const int32_t* ids, const int32_t* pos,
           int k) override {
    if (layer < lo || layer >= hi) return;
    if (kind != kMlpIn && kind != kDownIn && kind != kExpertIn) return;
    const size_t nr = kind == kExpertIn ? size_t(n) * size_t(k) : size_t(n);
    const std::string base = dir + "/L" + std::to_string(layer) + "_k" + std::to_string(kind);
    write_file(base + ".f16", rows, nr * size_t(width) * 2);
    if (kind == kExpertIn) {
      write_file(base + ".ids.i32", ids, nr * 4);
      write_file(base + ".pos.i32", pos, nr * 4);
    }
    char b[160];
    std::snprintf(b, sizeof b, "%s{\"layer\": %d, \"kind\": %d, \"rows\": %d, \"width\": %d, \"k\": %d}",
                  recs.empty() ? "" : ",\n ", layer, kind, n, width, k);
    recs += b;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <model> <ids, comma-separated> <out dir> [--layers LO:HI] [--kv-gb G]\n", argv[0]);
    return 2;
  }
  RawSink sink;
  sink.dir = argv[3];
  LoadOptions o;  // as build/kld_dump
  o.kv_gb = 2;
  o.slots = 2;
  for (int i = 4; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) {
      if (std::sscanf(argv[++i], "%d:%d", &sink.lo, &sink.hi) != 2) {
        std::fprintf(stderr, "--layers LO:HI\n");
        return 2;
      }
    } else if (!std::strcmp(argv[i], "--kv-gb") && i + 1 < argc) {
      o.kv_gb = std::atof(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  std::vector<int32_t> ids;
  for (const char* s = argv[2]; *s;) {
    char* e = nullptr;
    const long v = std::strtol(s, &e, 10);
    if (e == s) {
      std::fprintf(stderr, "bad token list at \"%s\"\n", s);
      return 2;
    }
    ids.push_back(int32_t(v));
    s = *e == ',' ? e + 1 : e;
  }
  const int ctx = int(ids.size());
  if (ctx <= 8) {
    std::fprintf(stderr, "%d tokens: the taps need a pass of more than 8 rows\n", ctx);
    return 2;
  }
  o.max_ctx = ctx + 64;
  o.max_rows = std::max(o.max_rows, ctx);
  auto model = NativeModel::load(argv[1], o);
  const ModelInfo& I = model->info();
  std::fprintf(stderr, "loaded %s: %d layers, hidden %d, %d tokens, load %.0f ms\n", argv[1], I.layers, I.hidden, ctx,
               I.load_ms);
  model->set_activation_sink(&sink);
  std::vector<float> hid(size_t(ctx) * size_t(I.hidden));
  TreeSpec t;
  t.root = ids.data();
  t.root_len = ctx;
  t.score_root = true;
  t.out_hidden = hid.data();
  model->run({t});
  model->set_activation_sink(nullptr);
  if (sink.recs.empty()) {
    std::fprintf(stderr, "no taps delivered for layers %d:%d\n", sink.lo, sink.hi);
    return 1;
  }
  const std::string js = "[" + sink.recs + "]\n";
  write_file(sink.dir + "/taps.json", js.data(), js.size());
  write_file(sink.dir + "/hidden.f32", hid.data(), hid.size() * 4);
  std::fprintf(stderr, "taps written to %s\n", sink.dir.c_str());
  return 0;
}
