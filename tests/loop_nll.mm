// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Per-token NLL and argmax of the native engine over token windows, with an
// optional layer repetition (docs/loops.md), for parity against bucle.py
// (tests/ref/loop_ref.py) and the engine's own pass shapes:
//
//   build/loop_nll <model> <windows.npy> <out.json> [--loop SPEC] [--windows N] [--len T]
//                  [--modes tree,decode] [--nofuse] [--kv-gb G]
//
// windows.npy: int32 [n][>= T + 1]. Window w scores positions 0..T-1 (target
// ids[p + 1]):
//   tree:   one pass, root ids[:1] and the nested leaves ids[1:1+j] (j = 1..T-1);
//   decode: ids[:1] prefilled into a slot, then T - 1 in-place one-token passes
//           (each visit's K/V and DeltaNet state carried between passes).
// --nofuse: set_option fuse_norm 0 and fuse_nrm 0 (the paths a loop turns off),
// for the bit-identity check of block:A-B:0 against no loop.
// out.json: {"loop", "layers", "len", "windows": [{"tree": {"nll": [...],
// "argmax": [...]}, "decode": {...}}]}; logits are full fp32 rows (want_logits),
// the log-sum-exp in double on the CPU. Also "tree_logit_hash": an FNV-1a hash
// of every tree readout's raw logits (bit-identity across runs).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/model/api.h"
#include "../src/util/json.h"

using namespace espetero;

namespace {

std::vector<int32_t> read_npy_i32(const char* path, int& rows, int& cols) {
  std::ifstream f(path, std::ios::binary);
  char magic[8];
  f.read(magic, 8);
  if (!f || std::memcmp(magic, "\x93NUMPY", 6)) throw std::runtime_error("not a .npy file");
  uint32_t hlen = 0;
  if (magic[6] == 1) {
    uint16_t h;
    f.read(reinterpret_cast<char*>(&h), 2);
    hlen = h;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string h(hlen, ' ');
  f.read(h.data(), hlen);
  if (h.find("'<i4'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error("windows.npy must be C-order int32");
  const size_t p = h.find("'shape': (");
  if (p == std::string::npos || std::sscanf(h.c_str() + p + 10, "%d, %d", &rows, &cols) != 2)
    throw std::runtime_error("windows.npy must be 2-D");
  std::vector<int32_t> v(size_t(rows) * size_t(cols));
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
  if (!f) throw std::runtime_error("short windows.npy");
  return v;
}

struct Row {
  double nll = 0;
  int argmax = 0;
};

Row score(const float* x, int V, int target) {
  Row r;
  float mx = x[0];
  for (int i = 1; i < V; ++i)
    if (x[i] > mx) mx = x[i], r.argmax = i;
  double s = 0;
  for (int i = 0; i < V; ++i) s += std::exp(double(x[i]) - double(mx));
  r.nll = double(mx) + std::log(s) - double(x[target]);
  return r;
}

json::Value rows_json(const std::vector<Row>& rows) {
  json::Value o = json::Value::object(), nll = json::Value::array(), am = json::Value::array();
  for (const Row& r : rows) nll.push_back(r.nll), am.push_back(r.argmax);
  o.set("nll", std::move(nll));
  o.set("argmax", std::move(am));
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <model> <windows.npy> <out.json> [--loop SPEC] [--windows N] [--len T] "
                         "[--modes tree,decode] [--nofuse] [--kv-gb G]\n", argv[0]);
    return 2;
  }
  int nwin = 16, T = 128;
  std::string modes = "tree,decode";
  bool nofuse = false;
  LoadOptions o;
  o.kv_gb = 1;
  o.slots = 2;
  o.mtp = "none";
  for (int i = 4; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--loop") && i + 1 < argc) o.loop = argv[++i];
    else if (!std::strcmp(argv[i], "--windows") && i + 1 < argc) nwin = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--len") && i + 1 < argc) T = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--modes") && i + 1 < argc) modes = argv[++i];
    else if (!std::strcmp(argv[i], "--nofuse")) nofuse = true;
    else if (!std::strcmp(argv[i], "--kv-gb") && i + 1 < argc) o.kv_gb = std::atof(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  int nw = 0, cols = 0;
  const std::vector<int32_t> win = read_npy_i32(argv[2], nw, cols);
  if (cols < T + 1) {
    std::fprintf(stderr, "windows have %d tokens, need %d\n", cols, T + 1);
    return 2;
  }
  if (T > 256) {
    std::fprintf(stderr, "--len %d: at most 256 readouts per tree pass\n", T);
    return 2;
  }
  nwin = std::min(nwin, nw);
  o.max_ctx = T + 64;
  auto model = NativeModel::load(argv[1], o);
  if (nofuse) {
    model->set_option("fuse_norm", 0);
    model->set_option("fuse_nrm", 0);
  }
  const ModelInfo& I = model->info();
  const int V = I.vocab;
  std::fprintf(stderr, "loaded %s: %d layers (%d full, %d linear), loop '%s', vocab %d\n", argv[1], I.layers,
               I.full_layers, I.linear_layers, I.loop.c_str(), V);
  const bool do_tree = modes.find("tree") != std::string::npos, do_dec = modes.find("decode") != std::string::npos;
  uint64_t hash = 1469598103934665603ull;
  auto mix = [&](const float* x) {
    const unsigned char* b = reinterpret_cast<const unsigned char*>(x);
    for (size_t i = 0; i < size_t(V) * 4; ++i) hash = (hash ^ b[i]) * 1099511628211ull;
  };
  json::Value ws = json::Value::array();
  for (int w = 0; w < nwin; ++w) {
    const int32_t* ids = win.data() + size_t(w) * size_t(cols);
    json::Value wj = json::Value::object();
    if (do_tree) {
      std::vector<int32_t> offs{0}, ltok;
      for (int j = 1; j < T; ++j) {
        for (int q = 0; q < j; ++q) ltok.push_back(ids[1 + q]);
        offs.push_back(int32_t(ltok.size()));
      }
      TreeSpec t;
      t.root = ids;
      t.root_len = 1;
      t.n_leaves = T - 1;
      t.leaf_offsets = offs.data();
      t.leaf_tokens = ltok.data();
      t.score_root = true;
      t.want_logits = true;
      model->run({t});
      std::vector<Row> rows(static_cast<size_t>(T));
      rows[0] = score(model->logits(0, T - 1), V, ids[1]);  // the root's row (position 0)
      mix(model->logits(0, T - 1));
      for (int j = 1; j < T; ++j) {
        rows[size_t(j)] = score(model->logits(0, j - 1), V, ids[j + 1]);
        mix(model->logits(0, j - 1));
      }
      wj.set("tree", rows_json(rows));
    }
    if (do_dec) {
      const int slot = model->slot_alloc();
      std::vector<Row> rows(static_cast<size_t>(T));
      for (int p = 0; p < T; ++p) {
        TreeSpec d;
        d.parent = p == 0 ? -1 : slot;
        d.save = slot;
        d.root = ids + p;
        d.root_len = 1;
        d.score_root = true;
        d.want_logits = true;
        model->run({d});
        rows[size_t(p)] = score(model->logits(0, 0), V, ids[p + 1]);
      }
      model->slot_free(slot);
      wj.set("decode", rows_json(rows));
    }
    ws.push_back(std::move(wj));
    std::fprintf(stderr, "window %d/%d\n", w + 1, nwin);
  }
  json::Value out = json::Value::object();
  out.set("loop", I.loop);
  out.set("layers", I.layers);
  out.set("len", T);
  out.set("nofuse", nofuse);
  char hb[24];
  std::snprintf(hb, sizeof(hb), "%016llx", (unsigned long long)hash);
  out.set("tree_logit_hash", std::string(hb));
  out.set("windows", std::move(ws));
  std::ofstream f(argv[3]);
  f << json::dump(out);
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", argv[3]);
    return 1;
  }
  std::fprintf(stderr, "wrote %s\n", argv[3]);
  return 0;
}
