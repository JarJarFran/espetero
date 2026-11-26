// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LoRA adapters as PEFT writes them (Unsloth's save_pretrained /
// push_to_hub of a fine-tune: adapter_config.json, adapter_model.safetensors),
// merged into a Hugging Face checkpoint's matrices at load (hf_source.h):
// W' = W + scale B A, scale = lora_alpha / r (lora_alpha / sqrt(r) with
// use_rslora), per-module rank_pattern / alpha_pattern honoured. The adapter
// names its matrices base_model.model.<module>.lora_A.weight [r, in] and
// .lora_B.weight [out, r]. DoRA, embedding and LM-head adapters
// (modules_to_save) are refused.
#pragma once

#include <cmath>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "tensors.h"

namespace espetero::native {

class LoraAdapter {
 public:
  struct Pair {
    std::string a, b;  // adapter tensor names
    float scale = 1;
    int64_t rank = 0;
  };

  explicit LoraAdapter(const std::string& dir) : dir_(dir) {
    const std::string cfg_path = dir + "/adapter_config.json";
    if (!file_exists(cfg_path)) fail("--lora " + dir + ": no adapter_config.json (a PEFT / Unsloth LoRA adapter directory)");
    const json::Value cfg = json::parse(read_file(cfg_path));
    if (cfg.get_bool("use_dora", false)) fail("--lora " + dir + ": DoRA adapters are not supported (plain LoRA is)");
    if (const json::Value* m = cfg.get("modules_to_save"); m && m->is_array() && m->size())
      fail("--lora " + dir + ": modules_to_save (full copies of the embedding or LM head) is not supported");
    const std::string pt = cfg.get_string("peft_type", "LORA");
    if (pt != "LORA") fail("--lora " + dir + ": peft_type " + pt + " is not supported (LORA is)");
    const double r0 = double(cfg.get_int("r", 8)), alpha0 = cfg.get_double("lora_alpha", r0);
    const bool rs = cfg.get_bool("use_rslora", false);
    const json::Value* rp = cfg.get("rank_pattern");
    const json::Value* ap = cfg.get("alpha_pattern");
    st_ = std::make_unique<SafetensorsTensors>(dir + "/adapter_model.safetensors");
    static const std::regex lora_a(R"(^(?:base_model\.model\.)?(.*)\.lora_A(?:\.default)?\.weight$)");
    for (const std::string& n : st_->names()) {
      std::smatch m;
      if (std::regex_match(n, m, lora_a)) {
        std::string mod = m[1].str();
        std::string b = n;
        b.replace(b.rfind("lora_A"), 6, "lora_B");
        if (!st_->has(b)) fail("--lora " + dir + ": " + n + " has no lora_B");
        // the module's own rank and alpha: the pattern whose key ends the module name
        double r = r0, alpha = alpha0;
        auto pattern = [&](const json::Value* p, double& v) {
          if (!p || !p->is_object()) return;
          const json::Object& o = p->as_object();
          for (size_t i = 0; i < o.size(); ++i)
            if (mod == o.keys[i] || ends_with(mod, "." + o.keys[i])) v = o.vals[i].as_double();
        };
        pattern(rp, r);
        pattern(ap, alpha);
        Pair pr;
        pr.a = n;
        pr.b = b;
        pr.rank = st_->shape(n)[0];
        pr.scale = float(rs ? alpha / std::sqrt(r) : alpha / r);
        // text-only training names the decoder model.layers.*; the multimodal checkpoints model.language_model.layers.*
        if (mod.rfind("model.layers.", 0) == 0) mod = "model.language_model." + mod.substr(6);
        pairs_[mod + ".weight"] = pr;
      } else if (n.find("lora_embedding") != std::string::npos || n.find("lora_magnitude") != std::string::npos) {
        fail("--lora " + dir + ": " + n + ": embedding and DoRA adapters are not supported");
      }
    }
    if (pairs_.empty()) fail("--lora " + dir + ": adapter_model.safetensors holds no lora_A / lora_B matrices");
  }

  // The adapter of a checkpoint matrix (its Hugging Face name), or null.
  const Pair* find(const std::string& hf_name) const {
    auto it = pairs_.find(hf_name);
    return it == pairs_.end() ? nullptr : &it->second;
  }
  size_t size() const { return pairs_.size(); }
  const std::string& dir() const { return dir_; }
  // Matrices merged so far (the loader checks every adapter found its matrix).
  mutable size_t merged = 0;
  std::vector<std::string> names() const {
    std::vector<std::string> v;
    for (const auto& [k, _] : pairs_) v.push_back(k);
    return v;
  }

  // w [out, in] (fp32, in place) += scale B A.
  void merge(const Pair& p, float* w, int64_t out, int64_t in) const {
    const auto a = st_->view(p.a), b = st_->view(p.b);
    const int64_t r = p.rank;
    if (st_->shape(p.a) != std::vector<int64_t>{r, in} || st_->shape(p.b) != std::vector<int64_t>{out, r})
      fail("--lora " + dir_ + ": " + p.a + " / lora_B do not match the [" + std::to_string(out) + ", " + std::to_string(in) +
           "] matrix");
    std::vector<float> A(size_t(r * in)), B(size_t(out * r));
    for (size_t i = 0; i < A.size(); ++i) A[i] = dense_at(a.data, a.dtype, i);
    for (size_t i = 0; i < B.size(); ++i) B[i] = dense_at(b.data, b.dtype, i) * p.scale;
    parallel_for(size_t(out), [&](size_t o) {
      float* row = w + o * size_t(in);
      for (int64_t k = 0; k < r; ++k) {
        const float c = B[o * size_t(r) + size_t(k)];
        const float* ar = A.data() + size_t(k) * size_t(in);
        for (int64_t i = 0; i < in; ++i) row[i] += c * ar[i];
      }
    });
    ++merged;
  }

 private:
  // A single safetensors file, mapped (the adapter is small: kept whole).
  class SafetensorsTensors {
   public:
    explicit SafetensorsTensors(const std::string& path) : file_(path) {
      if (file_.size < 8) fail(path + ": not a safetensors file");
      uint64_t n = 0;
      std::memcpy(&n, file_.at(0), 8);
      if (n > file_.size - 8) fail(path + ": truncated safetensors header");
      const json::Value h = json::parse(std::string((const char*)file_.at(8), size_t(n)));
      const json::Object& o = h.as_object();
      for (size_t i = 0; i < o.size(); ++i) {
        if (o.keys[i] == "__metadata__") continue;
        const json::Value& e = o.vals[i];
        Entry en;
        en.dtype = e.get_string("dtype", "");
        for (const json::Value& d : e.get("shape")->as_array()) en.shape.push_back(d.as_int());
        const json::Value& off = *e.get("data_offsets");
        en.begin = size_t(off[0].as_int());
        en.end = size_t(off[1].as_int());
        if (en.end < en.begin || en.end > file_.size - 8 - size_t(n)) fail(path + ": " + o.keys[i] + " lies past the end");
        en.begin += 8 + size_t(n);
        en.end += 8 + size_t(n);
        if (en.dtype != "F32" && en.dtype != "F16" && en.dtype != "BF16") fail(path + ": " + o.keys[i] + ": dtype " + en.dtype);
        int64_t count = 1;
        for (int64_t d : en.shape) count *= d;
        if (size_t(count) * (en.dtype == "F32" ? 4 : 2) != en.end - en.begin) fail(path + ": " + o.keys[i] + ": size mismatch");
        entries_[o.keys[i]] = std::move(en);
      }
    }
    std::vector<std::string> names() const {
      std::vector<std::string> v;
      for (const auto& [k, _] : entries_) v.push_back(k);
      return v;
    }
    bool has(const std::string& n) const { return entries_.count(n) != 0; }
    const std::vector<int64_t>& shape(const std::string& n) const { return entries_.at(n).shape; }
    struct View {
      const uint8_t* data;
      std::string dtype;
    };
    View view(const std::string& n) const {
      const Entry& e = entries_.at(n);
      return {file_.at(e.begin), e.dtype};
    }

   private:
    struct Entry {
      std::string dtype;
      std::vector<int64_t> shape;
      size_t begin = 0, end = 0;
    };
    MappedFile file_;
    std::map<std::string, Entry> entries_;
  };

  std::string dir_;
  std::unique_ptr<SafetensorsTensors> st_;
  std::map<std::string, Pair> pairs_;
};

}  // namespace espetero::native
