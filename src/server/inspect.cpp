// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "inspect.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

#include "../util/gguf_split.h"
#include "../util/model_family.h"
#include "hub.h"
#include "models.h"
#include "version.h"

namespace espetero::inspect {
namespace fs = std::filesystem;

namespace {

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string read_range(const std::string& path, int64_t offset, int64_t length) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(path + ": cannot open");
  f.seekg(offset);
  std::string buf(size_t(length), '\0');
  f.read(buf.data(), length);
  buf.resize(size_t(f.gcount()));
  return buf;
}

std::string read_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(path + ": cannot open");
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Stored bytes of `n` elements of ggml `type` (block size, block bytes); 0 when unknown.
int64_t ggml_bytes(int type, int64_t n) {
  struct B { int type, block, bytes; };
  static const B tab[] = {{0, 1, 4},     {1, 1, 2},      {2, 32, 18},    {3, 32, 20},    {6, 32, 22},    {7, 32, 24},
                          {8, 32, 34},   {9, 32, 36},    {10, 256, 84},  {11, 256, 110}, {12, 256, 144}, {13, 256, 176},
                          {14, 256, 210}, {15, 256, 292}, {16, 256, 66},  {17, 256, 74},  {18, 256, 98},  {19, 256, 50},
                          {20, 32, 18},  {21, 256, 110}, {22, 256, 82},  {23, 256, 136}, {24, 1, 1},     {25, 1, 2},
                          {26, 1, 4},    {27, 1, 8},     {28, 1, 8},     {29, 256, 56},  {30, 1, 2},     {34, 256, 54},
                          {35, 256, 66}, {39, 32, 17}};
  for (const B& b : tab)
    if (b.type == type) return n % b.block ? 0 : n / b.block * b.bytes;
  return 0;
}

const json::Value* obj(const json::Value* v) { return v && v->is_object() ? v : nullptr; }

// The model's own config: text_config first, as the loader reads it.
const json::Value& text_config(const json::Value& config) {
  const json::Value* bc = obj(config.get("backbone_config"));
  const json::Value& b = bc ? *bc : config;
  const json::Value* tc = obj(b.get("text_config"));
  return tc ? *tc : b;
}

bool mtp_name(const std::string& n) {
  return n.rfind("mtp.", 0) == 0 || n.find(".mtp.") != std::string::npos || n.find("nextn") != std::string::npos;
}
bool vision_name(const std::string& n) {
  return n.rfind("vision_tower", 0) == 0 || n.find(".vision_tower") != std::string::npos || n.rfind("visual.", 0) == 0 ||
         n.find(".visual.") != std::string::npos || n.find("vision_model") != std::string::npos || n.rfind("v.blk.", 0) == 0;
}

// A text model's token embedding (embed_tokens, word_embeddings, embedding, embed: every family's loader
// reads one). A directory without one is a part of a checkpoint or an incomplete one.
bool text_embedding_name(const std::string& n) {
  if (vision_name(n) || mtp_name(n)) return false;
  return n.find("embed_tokens.") != std::string::npos || n.find("word_embeddings.") != std::string::npos || n == "embed.weight" ||
         ends_with(n, ".embed.weight") || n == "embedding.weight" || ends_with(n, ".embedding.weight");
}

void add(std::map<std::string, Row>& rows, const std::string& format, int64_t params, int64_t bytes) {
  Row& r = rows[format];
  r.format = format;
  r.tensors += 1;
  r.params += params;
  r.bytes += bytes;
}

void finish(Report& r, std::map<std::string, Row>& rows) {
  for (auto& [k, row] : rows) {
    r.rows.push_back(row);
    r.params += row.params;
    r.bytes += row.bytes;
  }
  std::stable_sort(r.rows.begin(), r.rows.end(), [](const Row& a, const Row& b) { return a.bytes > b.bytes; });
}

std::string float_name(const std::string& dtype) {
  if (dtype == "F16") return "fp16";
  if (dtype == "BF16") return "bf16";
  if (dtype == "F32") return "fp32";
  return dtype;
}

Report inspect_mlx(const std::string& dir) {
  Report r;
  r.path = dir;
  r.kind = "MLX";
  json::Value config = json::Value::object();
  if (fs::exists(dir + "/config.json")) config = json::parse(read_text(dir + "/config.json"));
  const json::Value& tc = text_config(config);
  r.arch = config.get_string("model_type", "");
  if (r.arch.empty() || !family::mlx_type_supported(r.arch)) {
    const std::string t = tc.get_string("model_type", "");
    if (!t.empty()) r.arch = t;
  }
  r.why = family::mlx_check(dir, config);
  r.supported = r.why.empty() && !r.arch.empty();
  if (r.arch.empty()) r.why = dir + ": config.json names no model_type";
  if (const json::Value* eq = obj(config.get("eq_format"))) {
    r.eq_version = int(eq->get_int("version", 0));
    r.eq_preset = eq->get_string("preset", "");
    const json::Value* rules = eq->get("rules");
    if (rules && rules->is_string()) r.eq_rules = rules->as_string();
    else if (rules) r.eq_rules = json::dump(*rules);
  }
  const json::Value* q = obj(config.get("quantization"));
  if (!q) q = obj(config.get("quantization_config"));
  const int bits0 = q ? int(q->get_int("bits", 4)) : 4;
  const int group0 = q ? int(q->get_int("group_size", 64)) : 64;

  std::vector<std::string> files;
  for (const auto& e : fs::directory_iterator(dir))
    if (e.is_regular_file() && ends_with(e.path().filename().string(), ".safetensors")) files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error(dir + ": no *.safetensors files");
  std::map<std::string, models::Tensor> all;
  for (const std::string& f : files) {
    r.files += 1;
    r.file_bytes += int64_t(fs::file_size(f));
    std::string head = read_range(f, 0, 8);
    if (head.size() < 8) throw std::runtime_error(f + ": not a safetensors file");
    uint64_t len = 0;
    for (int i = 7; i >= 0; --i) len = len << 8 | uint8_t(head[size_t(i)]);
    if (len > (uint64_t(1) << 30)) throw std::runtime_error(f + ": safetensors header too large");
    const int64_t need = 8 + int64_t(len);
    for (models::Tensor& t : models::parse_safetensors(read_range(f, 0, int64_t(need)))) all[t.name] = std::move(t);
  }
  std::set<std::string> consumed;  // scales, biases and super of quantized weights
  std::map<std::string, Row> rows;
  bool has_eq = false;
  for (const auto& [name, t] : all) {
    if (mtp_name(name)) r.mtp = true;
    if (vision_name(name)) r.vision = true;
    if (t.dtype != "U32" || !ends_with(name, ".weight") || t.shape.empty()) continue;
    const std::string base = name.substr(0, name.size() - 7);
    auto s = all.find(base + ".scales");
    if (s == all.end()) continue;
    int bits = bits0, group = group0;
    if (q)
      if (const json::Value* ov = obj(q->get(base))) {
        bits = int(ov->get_int("bits", bits));
        group = int(ov->get_int("group_size", group));
      }
    if (bits <= 0) continue;
    int64_t rows_n = 1;
    for (size_t i = 0; i + 1 < t.shape.size(); ++i) rows_n *= t.shape[i];
    const int64_t params = rows_n * (t.shape.back() * 32 / bits);
    int64_t bytes = t.bytes + s->second.bytes;
    consumed.insert(name);
    consumed.insert(s->first);
    auto sup = all.find(base + ".super");
    auto bi = all.find(base + ".biases");
    std::string format;
    if (s->second.dtype == "I8" && sup != all.end()) {
      bytes += sup->second.bytes;
      consumed.insert(sup->first);
      has_eq = true;
      format = "EQ " + std::to_string(bits) + "-bit";
      if (auto cb = all.find(base + ".codebook"); cb != all.end()) {  // codebook rules (cb): fp16 levels per row group
        bytes += cb->second.bytes;
        consumed.insert(cb->first);
        format += ", codebook";
      }
    } else {
      if (bi != all.end()) {
        bytes += bi->second.bytes;
        consumed.insert(bi->first);
      }
      format = "MLX affine " + std::to_string(bits) + "-bit, group " + std::to_string(group);
    }
    add(rows, format, params, bytes);
  }
  for (const auto& [name, t] : all)
    if (!consumed.count(name)) add(rows, float_name(t.dtype), t.elements(), t.bytes);
  // The loader reads EQ tensors of eq_format version 2 only (model/impl/tensors.h).
  if (has_eq && r.eq_version != 2 && r.supported) {
    r.supported = false;
    r.why = dir + ": EQ format version " + std::to_string(r.eq_version) +
            " (this build reads version 2, lane sub-blocks): convert the checkpoint again with espetero quantize";
  }
  // Incomplete: a shard model.safetensors.index.json lists but the directory lacks, or no token embedding at all
  // (one layer or part of a checkpoint, or an MTP head published on its own).
  std::string missing;
  int nmissing = 0;
  if (r.supported && fs::exists(dir + "/model.safetensors.index.json")) {
    std::set<std::string> want;
    const json::Value index = json::parse(read_text(dir + "/model.safetensors.index.json"));
    if (const json::Value* wm = index.get("weight_map"))
      if (wm->is_object())
        for (const json::Value& f : wm->as_object().vals)
          if (f.is_string()) want.insert(f.as_string());
    for (const std::string& f : want)
      if (!fs::exists(dir + "/" + f)) {
        if (missing.empty()) missing = f;
        ++nmissing;
      }
  }
  bool embedding = false;
  for (const auto& [name, t] : all) embedding = embedding || text_embedding_name(name);
  if (r.supported && !missing.empty()) {
    r.supported = false;
    r.why = dir + ": " + missing + (nmissing > 1 ? " and " + std::to_string(nmissing - 1) + " more" : std::string()) +
            ", listed in model.safetensors.index.json, not in the directory (an incomplete download or copy)";
  } else if (r.supported && !embedding) {
    r.supported = false;
    r.why = r.mtp ? dir + ": an MTP head only (no token embedding): a drafter for its model, not a model of its own"
                  : dir + ": no token embedding among its " + std::to_string(all.size()) +
                        " tensors (a part of a checkpoint, an MTP head published on its own, or an incomplete one): the loader cannot read it";
  }
  finish(r, rows);
  return r;
}

Report inspect_gguf(const std::string& path, const std::string& mmproj, const std::string& mtp) {
  Report r;
  r.path = path;
  r.kind = "GGUF";
  std::map<std::string, Row> rows;
  for (const std::string& part : gguf_split::parts(path)) {
    if (!fs::exists(part)) throw std::runtime_error(part + ": missing part of a split GGUF");
    const int64_t size = int64_t(fs::file_size(part));
    r.files += 1;
    r.file_bytes += size;
    models::GgufHeader h;
    for (int64_t want = std::min<int64_t>(size, 4 << 20);; want = std::min<int64_t>(size, want * 2)) {
      h = models::GgufHeader{};
      if (models::parse_gguf(read_range(part, 0, want), h)) break;
      if (want >= size) throw std::runtime_error(part + ": GGUF header ends past the file");
    }
    if (r.arch.empty()) {
      r.arch = h.get_string("general.architecture", "");
      if (h.get_int(r.arch + ".nextn_predict_layers", 0) > 0) r.mtp = true;
    }
    for (const models::Tensor& t : h.tensors) {
      if (mtp_name(t.name)) r.mtp = true;
      if (vision_name(t.name)) r.vision = true;
      std::string type = models::ggml_type_name(t.gguf_type);
      if (type == "F16") type = "fp16";
      else if (type == "BF16") type = "bf16";
      else if (type == "F32") type = "fp32";
      else type = "GGUF " + type;
      add(rows, type, t.elements(), ggml_bytes(t.gguf_type, t.elements()));
    }
  }
  if (r.arch == "clip") r.vision = true;
  // The projector and MTP head the engine finds next to the model file.
  try {
    const models::Footprint fp = models::footprint_local(path, mmproj, mtp);
    r.vision = r.vision || fp.has_vision;
    r.mtp = r.mtp || fp.has_mtp;
  } catch (const std::exception&) {
  }
  r.supported = family::gguf_arch_supported(r.arch);
  if (!r.supported) r.why = family::unsupported_gguf(path, r.arch);
  finish(r, rows);
  return r;
}

std::string params_text(int64_t n) {
  char b[32];
  if (n >= 1000000000) std::snprintf(b, sizeof b, "%.2f B", double(n) / 1e9);
  else if (n >= 1000000) std::snprintf(b, sizeof b, "%.1f M", double(n) / 1e6);
  else std::snprintf(b, sizeof b, "%lld", (long long)n);
  return b;
}

std::string fixed(double v, int prec) {
  char b[32];
  std::snprintf(b, sizeof b, "%.*f", prec, v);
  return b;
}

}  // namespace

Report inspect_path(const std::string& path, const std::string& mmproj, const std::string& mtp) {
  if (fs::is_directory(path)) return inspect_mlx(path);
  if (fs::is_regular_file(path) && ends_with(path, ".gguf")) return inspect_gguf(path, mmproj, mtp);
  if (!fs::exists(path)) throw std::runtime_error(path + ": no such file or directory");
  throw std::runtime_error(path + ": neither an MLX directory nor a .gguf file");
}

std::string text(const Report& r) {
  std::string o;
  auto line = [&](const std::string& k, const std::string& v) {
    o += k;
    o += std::string(k.size() < 14 ? 14 - k.size() : 1, ' ');
    o += v + "\n";
  };
  line("path", r.path);
  line("format", r.kind);
  line("architecture", r.arch.empty() ? "(unknown)" : r.arch);
  line("serves", r.supported ? std::string("yes (Espetero ") + kVersion + ")" : "no: " + r.why);
  line("parameters", params_text(r.params));
  line("bits/weight", fixed(r.bpw(), 2));
  line("MTP head", r.mtp ? "yes" : "no");
  line("vision", r.vision ? "yes" : "no");
  if (r.eq_version) {
    // a custom preset names a rule per matrix: the count here, every rule in --json
    std::string rules = r.eq_rules;
    if (rules.size() > 160) rules = std::to_string(std::count(rules.begin(), rules.end(), ';') + 1) + " rules (--json lists them)";
    line("EQ", "version " + std::to_string(r.eq_version) + (r.eq_preset.empty() ? "" : ", preset " + r.eq_preset) +
                   (rules.empty() ? "" : ", rules " + rules));
  }
  line("files", std::to_string(r.files) + ", " + models::size_text(r.file_bytes));
  o += "\n";
  char b[256];
  std::snprintf(b, sizeof b, "%-32s %8s %12s %8s %10s\n", "storage", "tensors", "parameters", "bpw", "GB");
  o += b;
  for (const Row& w : r.rows) {
    std::snprintf(b, sizeof b, "%-32s %8lld %12s %8s %10s\n", w.format.c_str(), (long long)w.tensors,
                  params_text(w.params).c_str(), w.bytes ? fixed(w.bpw(), 2).c_str() : "?",
                  fixed(double(w.bytes) / 1e9, 3).c_str());
    o += b;
  }
  return o;
}

json::Value to_json(const Report& r) {
  json::Value v = json::Value::object();
  v.set("path", json::Value(r.path));
  v.set("format", json::Value(r.kind));
  v.set("architecture", json::Value(r.arch));
  v.set("supported", json::Value(r.supported));
  if (!r.supported) v.set("unsupported", json::Value(r.why));
  v.set("parameters", json::Value(r.params));
  v.set("bytes", json::Value(r.bytes));
  v.set("bits_per_weight", json::Value(r.bpw()));
  v.set("mtp", json::Value(r.mtp));
  v.set("vision", json::Value(r.vision));
  if (r.eq_version) {
    json::Value eq = json::Value::object();
    eq.set("version", json::Value(r.eq_version));
    eq.set("preset", json::Value(r.eq_preset));
    eq.set("rules", json::Value(r.eq_rules));
    v.set("eq", std::move(eq));
  }
  v.set("files", json::Value(r.files));
  v.set("file_bytes", json::Value(r.file_bytes));
  json::Value rows = json::Value::array();
  for (const Row& w : r.rows) {
    json::Value x = json::Value::object();
    x.set("format", json::Value(w.format));
    x.set("tensors", json::Value(w.tensors));
    x.set("parameters", json::Value(w.params));
    x.set("bytes", json::Value(w.bytes));
    x.set("bits_per_weight", json::Value(w.bpw()));
    rows.push_back(std::move(x));
  }
  v.set("storage", std::move(rows));
  return v;
}

int cmd_inspect(int argc, char** argv) {
  std::string target;
  bool as_json = false;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json") as_json = true;
    else if (a == "--help" || a == "-h") {
      std::printf("usage: espetero inspect PATH|ORG/NAME[:QUANT] [--json]\n"
                  "  An MLX directory or a .gguf file (or a repo already in the Hugging Face cache; never downloaded):\n"
                  "  architecture, whether this Espetero serves it, parameters, storage formats and bits per weight,\n"
                  "  EQ preset and rules, MTP head, vision tower, files. Reads metadata only; no GPU.\n");
      return 0;
    } else if (target.empty()) target = a;
    else throw std::runtime_error("inspect takes one model, got '" + target + "' and '" + a + "'");
  }
  if (target.empty()) throw std::runtime_error("usage: espetero inspect PATH|ORG/NAME[:QUANT] [--json]");
  std::string path = target, mmproj, mtp;
  hub::Ref ref;
  if (!fs::exists(target) && hub::parse_ref(target, ref)) {
    hub::Model m;
    if (!hub::find_cached(hub::cache_dir(), ref, m))
      throw std::runtime_error(target + ": not in the Hugging Face cache (" + hub::cache_dir() +
                               "); inspect never downloads");
    path = m.path;
    mmproj = m.mmproj;  // a projector or MTP head elsewhere in the repository, as serve and list take them
    mtp = m.mtp;
  }
  const Report r = inspect_path(path, mmproj, mtp);
  if (as_json) std::printf("%s\n", json::dump(to_json(r)).c_str());
  else std::fputs(text(r).c_str(), stdout);
  return 0;
}

}  // namespace espetero::inspect
