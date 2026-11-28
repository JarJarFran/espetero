// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero inspect on a tiny synthetic MLX directory (affine 4- and 8-bit,
// EQ 4-bit with and without a codebook, bf16, an MTP tensor), EQ tensors of an
// eq_format version the loader refuses, a tiny GGUF file
// (Q4_K, F16) and a two-part split GGUF, metadata only.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/server/inspect.h"

using namespace espetero;

static int failures = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                   \
    }                                                               \
  } while (0)

struct T {
  std::string name, dtype;
  std::vector<int64_t> shape;
  int64_t bytes;
};

static void write_safetensors(const std::string& path, const std::vector<T>& ts) {
  std::string h = "{";
  int64_t off = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    std::string shape;
    for (size_t j = 0; j < ts[i].shape.size(); ++j) shape += (j ? "," : "") + std::to_string(ts[i].shape[j]);
    h += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + shape +
         "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].bytes) + "]}";
    off += ts[i].bytes;
  }
  h += "}";
  while (h.size() % 8) h += ' ';
  std::ofstream f(path, std::ios::binary);
  uint64_t n = h.size();
  for (int i = 0; i < 8; ++i) f.put(char(n >> (8 * i) & 0xff));
  f << h << std::string(size_t(off), '\0');
}

static void put64(std::string& s, uint64_t v) {
  for (int i = 0; i < 8; ++i) s += char(v >> (8 * i) & 0xff);
}
static void put32(std::string& s, uint32_t v) {
  for (int i = 0; i < 4; ++i) s += char(v >> (8 * i) & 0xff);
}
static void putstr(std::string& s, const std::string& v) {
  put64(s, v.size());
  s += v;
}

struct G {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type;
  uint64_t bytes;
};

// A v3 GGUF file: general.architecture (when `arch` is not empty), the tensor table, zero data.
static std::string gguf(const std::string& arch, const std::vector<G>& ts) {
  std::string g = "GGUF";
  put32(g, 3);
  put64(g, ts.size());
  put64(g, arch.empty() ? 0 : 1);
  if (!arch.empty()) {
    putstr(g, "general.architecture");
    put32(g, 8);  // string
    putstr(g, arch);
  }
  uint64_t off = 0;
  for (const G& t : ts) {
    putstr(g, t.name);
    put32(g, uint32_t(t.dims.size()));
    for (uint64_t d : t.dims) put64(g, d);
    put32(g, t.type);
    put64(g, off);
    off += (t.bytes + 31) / 32 * 32;
  }
  while (g.size() % 32) g += '\0';
  g += std::string(size_t(off), '\0');
  return g;
}

int main() {
  char tmpl[] = "/tmp/espetero_inspect_test_XXXXXX";
  const char* d = mkdtemp(tmpl);
  if (!d) return 1;
  const std::string dir = d;

  // ---- MLX: config with a per-module 8-bit override and eq_format
  {
    std::ofstream c(dir + "/config.json");
    c << R"({"model_type":"qwen3_5","quantization":{"bits":4,"group_size":64,)"
         R"("model.layers.0.mlp.down_proj":{"bits":8,"group_size":64}},)"
         R"("eq_format":{"version":2,"preset":"eq4","rules":"attn=4"}})";
  }
  write_safetensors(dir + "/model.safetensors",
                    {{"model.embed_tokens.weight", "BF16", {16, 64}, 2048},
                     {"model.layers.0.mlp.gate_proj.weight", "U32", {8, 8}, 256},
                     {"model.layers.0.mlp.gate_proj.scales", "BF16", {8, 1}, 16},
                     {"model.layers.0.mlp.gate_proj.biases", "BF16", {8, 1}, 16},
                     {"model.layers.0.mlp.down_proj.weight", "U32", {8, 16}, 512},
                     {"model.layers.0.mlp.down_proj.scales", "BF16", {8, 1}, 16},
                     {"model.layers.0.mlp.down_proj.biases", "BF16", {8, 1}, 16},
                     {"model.layers.0.self_attn.o_proj.weight", "U32", {8, 8}, 256},
                     {"model.layers.0.self_attn.o_proj.scales", "I8", {8, 4}, 32},
                     {"model.layers.0.self_attn.o_proj.super", "F16", {8, 1}, 16},
                     {"model.layers.0.self_attn.q_proj.weight", "U32", {8, 8}, 256},
                     {"model.layers.0.self_attn.q_proj.scales", "I8", {8, 4}, 32},
                     {"model.layers.0.self_attn.q_proj.super", "F16", {8, 1}, 16},
                     {"model.layers.0.self_attn.q_proj.codebook", "F16", {1, 16}, 32},
                     {"mtp.fc.weight", "BF16", {4, 4}, 32}});
  {
    inspect::Report r = inspect::inspect_path(dir);
    CHECK(r.kind == "MLX");
    CHECK(r.arch == "qwen3_5");
    CHECK(r.supported);
    CHECK(r.mtp);
    CHECK(!r.vision);
    CHECK(r.eq_version == 2 && r.eq_preset == "eq4" && r.eq_rules == "attn=4");
    CHECK(r.files == 1);
    CHECK(r.params == 1024 + 512 + 512 + 512 + 512 + 16);
    CHECK(r.bytes == 2048 + 288 + 544 + 304 + 336 + 32);
    bool a4 = false, a8 = false, eq = false, eqc = false, bf = false;
    for (const inspect::Row& w : r.rows) {
      if (w.format == "MLX affine 4-bit, group 64") a4 = w.tensors == 1 && w.params == 512 && w.bytes == 288 && w.bpw() == 4.5;
      if (w.format == "MLX affine 8-bit, group 64") a8 = w.tensors == 1 && w.params == 512 && w.bytes == 544 && w.bpw() == 8.5;
      if (w.format == "EQ 4-bit") eq = w.tensors == 1 && w.params == 512 && w.bytes == 304 && w.bpw() == 4.75;
      if (w.format == "EQ 4-bit, codebook") eqc = w.tensors == 1 && w.params == 512 && w.bytes == 336 && w.bpw() == 5.25;
      if (w.format == "bf16") bf = w.tensors == 2 && w.params == 1040 && w.bytes == 2080;
    }
    CHECK(a4);
    CHECK(a8);
    CHECK(eq);
    CHECK(eqc);
    CHECK(bf);
    CHECK(r.rows.size() == 5);
    const std::string j = json::dump(inspect::to_json(r));
    CHECK(j.find("\"architecture\":\"qwen3_5\"") != std::string::npos);
    CHECK(j.find("\"supported\":true") != std::string::npos);
    CHECK(inspect::text(r).find("EQ 4-bit") != std::string::npos);
  }

  // ---- an unsupported family is reported, not refused
  {
    const std::string d2 = dir + "/other";
    std::filesystem::create_directory(d2);
    std::ofstream(d2 + "/config.json") << R"({"model_type":"llama"})";
    write_safetensors(d2 + "/model.safetensors", {{"model.embed_tokens.weight", "F16", {4, 4}, 32}});
    inspect::Report r = inspect::inspect_path(d2);
    CHECK(!r.supported);
    CHECK(r.why.find("llama") != std::string::npos);
    CHECK(r.rows.size() == 1 && r.rows[0].format == "fp16" && r.bpw() == 16.0);
  }

  // ---- EQ tensors of an eq_format version the loader does not read: not served
  {
    const std::string d3 = dir + "/eq3";
    std::filesystem::create_directory(d3);
    std::ofstream(d3 + "/config.json") << R"({"model_type":"qwen3_5","quantization":{"bits":4,"group_size":16},)"
                                          R"("eq_format":{"version":3}})";
    write_safetensors(d3 + "/model.safetensors", {{"model.layers.0.mlp.up_proj.weight", "U32", {8, 8}, 256},
                                                  {"model.layers.0.mlp.up_proj.scales", "I8", {8, 4}, 32},
                                                  {"model.layers.0.mlp.up_proj.super", "F16", {8, 1}, 16}});
    inspect::Report r = inspect::inspect_path(d3);
    CHECK(r.arch == "qwen3_5");
    CHECK(!r.supported);
    CHECK(r.why.find("EQ format version 3") != std::string::npos);
    CHECK(r.rows.size() == 1 && r.rows[0].format == "EQ 4-bit");
  }

  // ---- a supported family's directory without a token embedding (one layer of a checkpoint): not served
  {
    const std::string d4 = dir + "/part";
    std::filesystem::create_directory(d4);
    std::ofstream(d4 + "/config.json") << R"({"model_type":"qwen3_5"})";
    write_safetensors(d4 + "/model.safetensors", {{"model.layers.2.mlp.up_proj.weight", "BF16", {8, 8}, 128},
                                                  {"model.layers.2.mlp.down_proj.weight", "BF16", {8, 8}, 128}});
    inspect::Report r = inspect::inspect_path(d4);
    CHECK(r.arch == "qwen3_5");
    CHECK(!r.supported);
    CHECK(r.why.find("no token embedding") != std::string::npos);
    CHECK(r.params == 128);
  }

  // ---- a shard the index lists, missing from the directory: not served, the file named
  {
    const std::string d5 = dir + "/shards";
    std::filesystem::create_directory(d5);
    std::ofstream(d5 + "/config.json") << R"({"model_type":"qwen3_5"})";
    std::ofstream(d5 + "/model.safetensors.index.json")
        << R"({"weight_map":{"model.embed_tokens.weight":"model-00001-of-00002.safetensors",)"
           R"("model.layers.0.mlp.up_proj.weight":"model-00002-of-00002.safetensors"}})";
    write_safetensors(d5 + "/model-00002-of-00002.safetensors", {{"model.layers.0.mlp.up_proj.weight", "BF16", {8, 8}, 128}});
    inspect::Report r = inspect::inspect_path(d5);
    CHECK(!r.supported);
    CHECK(r.why.find("model-00001-of-00002.safetensors, listed in model.safetensors.index.json") != std::string::npos);
  }

  // ---- an MTP head on its own: a drafter, not a model
  {
    const std::string d6 = dir + "/mtp";
    std::filesystem::create_directory(d6);
    std::ofstream(d6 + "/config.json") << R"({"model_type":"qwen3_5"})";
    write_safetensors(d6 + "/model.safetensors", {{"mtp.fc.weight", "BF16", {8, 8}, 128}});
    inspect::Report r = inspect::inspect_path(d6);
    CHECK(!r.supported);
    CHECK(r.mtp);
    CHECK(r.why.find("an MTP head only") != std::string::npos);
  }

  // ---- GGUF: v3 header, one string key, a Q4_K and an F16 tensor
  {
    std::string g = "GGUF";
    put32(g, 3);
    put64(g, 2);  // tensors
    put64(g, 1);  // keys
    putstr(g, "general.architecture");
    put32(g, 8);  // string
    putstr(g, "qwen35");
    putstr(g, "blk.0.ffn_down.weight");
    put32(g, 2);
    put64(g, 256);
    put64(g, 2);
    put32(g, 12);  // Q4_K
    put64(g, 0);
    putstr(g, "token_embd.weight");
    put32(g, 2);
    put64(g, 8);
    put64(g, 4);
    put32(g, 1);  // F16
    put64(g, 288);
    while (g.size() % 32) g += '\0';
    g += std::string(288 + 64, '\0');
    std::ofstream(dir + "/m.gguf", std::ios::binary) << g;
    inspect::Report r = inspect::inspect_path(dir + "/m.gguf");
    CHECK(r.kind == "GGUF");
    CHECK(r.arch == "qwen35");
    CHECK(r.supported);
    CHECK(r.params == 512 + 32);
    CHECK(r.bytes == 288 + 64);
    CHECK(r.rows.size() == 2);
    CHECK(r.rows.size() == 2 && r.rows[0].format == "GGUF Q4_K" && r.rows[0].bpw() == 4.5);
    CHECK(r.rows.size() == 2 && r.rows[1].format == "fp16" && r.rows[1].bpw() == 16.0);
    CHECK(r.files == 1 && r.file_bytes == int64_t(g.size()));
  }

  // ---- split GGUF: any part names every part; the architecture is the first part's
  {
    const std::string p1 = gguf("qwen35", {{"blk.0.ffn_down.weight", {256, 2}, 12, 288}});
    const std::string p2 = gguf("", {{"token_embd.weight", {8, 4}, 1, 64}, {"blk.0.nextn.eh_proj.weight", {32}, 0, 128}});
    std::ofstream(dir + "/s-00001-of-00002.gguf", std::ios::binary) << p1;
    std::ofstream(dir + "/s-00002-of-00002.gguf", std::ios::binary) << p2;
    inspect::Report r = inspect::inspect_path(dir + "/s-00002-of-00002.gguf");
    CHECK(r.arch == "qwen35");
    CHECK(r.files == 2 && r.file_bytes == int64_t(p1.size() + p2.size()));
    CHECK(r.params == 512 + 32 + 32);
    CHECK(r.bytes == 288 + 64 + 128);
    CHECK(r.rows.size() == 3);
    CHECK(r.mtp);
  }

  std::filesystem::remove_all(dir);
  if (failures) {
    std::fprintf(stderr, "inspect_test: %d failures\n", failures);
    return 1;
  }
  std::printf("inspect_test: ok\n");
  return 0;
}
