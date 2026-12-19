// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// A Hugging Face Qwen3.5 / Qwen3.6 or Gemma 4 checkpoint (BF16 safetensors, the names
// transformers writes) seen through the MLX names the loaders and the
// quantizer use, with the conversions mlx-lm's sanitize makes:
//   model.language_model.X -> language_model.model.X, lm_head.weight ->
//   language_model.lm_head.weight; the vision tower and the MTP head
//   (mtp.*, which mlx-lm drops too) are left out (raw() reads them);
//   conv1d [C, 1, K] -> [C, K, 1] (the same bytes);
//   decoder RMSNorm weights (input/post-attention layernorm, final norm,
//   q/k norm) shifted by +1 and rounded to bf16, as mlx-lm does when the
//   checkpoint has an MTP head or unsanitized conv weights;
//   fused experts (mlp.experts.gate_up_proj [E, 2 I, D], down_proj [E, D, I])
//   or per-expert tensors (mlp.experts.N.gate_proj.weight ...) as stacked
//   switch_mlp.{gate,up,down}_proj.weight [E, out, in];
//   Gemma 4 (gemma4_text.sanitize): no norm shift, the audio and vision
//   towers left out, fused experts (layers.N.experts.gate_up_proj /
//   down_proj) as experts.switch_glu.{gate,up,down}_proj.weight;
//   Qwen4-Exp (qwen4_exp, Qwen3.8-Flash-Next; the oQ4e-mtp MLX names):
//   no norm shift (the family's norm weights stay zero-centred, the loader
//   adds 1), and the MTP head kept as mtp.* with its fused experts split
//   into mtp.layers.0.mlp.switch_mlp.*.
//   Spark 2.5 and MiniCPM5 (minicpm5_moe): HF's names kept, no norm shift;
//   MiniCPM5's per-expert tensors (model.layers.N.mlp.experts.E.*) stacked
//   as model.layers.N.mlp.switch_mlp.{gate,up,down}_proj.weight.
// Tensors that need new bytes (shifted norms, split or stacked experts) are
// materialized on first use; large ones are kept only while they are among
// the last few asked for (a loader converts each matrix before it asks for
// the next one).
#pragma once

#include <deque>
#include <regex>
#include <set>

#include "lora.h"
#include "nf4.h"
#include "tensors.h"
#include "../../util/model_family.h"

namespace espetero::native {

class HFSource : public WeightSource {
 public:
  // `lora`: a LoRA adapter directory merged into the matrices it names (lora.h), "" for none.
  explicit HFSource(const std::string& dir, const std::string& lora = "") : raw_(dir) {
    if (!lora.empty()) lora_ = std::make_unique<LoraAdapter>(lora);
    for (const std::string& n : raw_.names()) {
      if (n.rfind("model.visual.", 0) == 0 || n.rfind("vision_tower", 0) == 0) continue;
      if (n.find("conv1d.weight") != std::string::npos && raw_.locate(n).shape.back() != 1) unsanitized_conv_ = true;
      if (n.rfind("mtp.", 0) == 0) has_mtp_ = true;
    }
    // bitsandbytes 4-bit checkpoints (unsloth/*-bnb-4bit): a quantized matrix is
    // N.weight (U8 codes) beside N.weight.absmax, .quant_map, .quant_state.* and,
    // double-quantized, .nested_absmax / .nested_quant_map.
    std::set<std::string> nf4;
    for (const std::string& n : raw_.names()) {
      static const std::string kNf4 = ".quant_state.bitsandbytes__nf4", kFp4 = ".quant_state.bitsandbytes__fp4";
      if (ends_with(n, kFp4)) fail(n.substr(0, n.size() - kFp4.size()) + ": bitsandbytes FP4 is not supported (NF4 is)");
      if (ends_with(n, kNf4)) nf4.insert(n.substr(0, n.size() - kNf4.size()));
    }
    auto bnb_part = [](const std::string& n) {
      for (const char* s : {".absmax", ".nested_absmax", ".quant_map", ".nested_quant_map"})
        if (ends_with(n, s)) return true;
      return n.find(".quant_state.") != std::string::npos;
    };
    const json::Value& cfg = raw_.config();
    const json::Value* tc = cfg.get("text_config");
    const json::Value& t = tc && tc->is_object() ? *tc : cfg;
    tied_ = cfg.get_bool("tie_word_embeddings", t.get_bool("tie_word_embeddings", false));
    spark_ = cfg.get_string("model_type", "") == "spark2_5";
    ident_ = spark_ || cfg.get_string("model_type", "") == "minicpm5_moe";  // HF's names are the engine's
    qwen4_ = family::qwen4_type(cfg.get_string("model_type", "")) || family::qwen4_type(t.get_string("model_type", ""));
    muse_ = family::muse_type(cfg.get_string("model_type", "")) || family::muse_type(t.get_string("model_type", ""));
    static const std::regex mtp_fused(R"(^mtp\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$)");
    static const std::regex fused(R"(^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$)");
    static const std::regex single(R"(^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$)");
    static const std::regex g4fused(R"(^model\.language_model\.layers\.(\d+)\.experts\.(gate_up_proj|down_proj)$)");
    static const std::regex single_ident(R"(^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$)");
    for (const std::string& n : raw_.names()) {
      std::smatch mm;
      if (!nf4.empty() && bnb_part(n)) continue;
      if (nf4.count(n) && (std::regex_match(n, mm, g4fused) || std::regex_match(n, mm, fused) || std::regex_match(n, mm, single)))
        fail(n + ": bitsandbytes 4-bit experts are not supported (the dense layers are)");
      if (std::regex_match(n, mm, g4fused)) {  // Gemma 4: experts beside the dense MLP
        const std::string p = "language_model.model.layers." + mm[1].str() + ".experts.switch_glu.";
        if (mm[2] == "gate_up_proj") {
          map_[p + "gate_proj.weight"] = {n, Kind::GateHalf};
          map_[p + "up_proj.weight"] = {n, Kind::UpHalf};
        } else {
          map_[p + "down_proj.weight"] = {n, Kind::Plain};
        }
        continue;
      }
      if (n.find("self_attn.rotary_emb") != std::string::npos) continue;  // gemma4_text.sanitize drops these
      if (std::regex_match(n, mm, fused)) {
        const std::string p = "language_model.model.layers." + mm[1].str() + ".mlp.switch_mlp.";
        if (mm[2] == "gate_up_proj") {
          map_[p + "gate_proj.weight"] = {n, Kind::GateHalf};
          map_[p + "up_proj.weight"] = {n, Kind::UpHalf};
        } else {
          map_[p + "down_proj.weight"] = {n, Kind::Plain};
        }
        continue;
      }
      if (qwen4_ && n.rfind("mtp.", 0) == 0) {  // Qwen4-Exp: the MTP head under its own names
        if (std::regex_match(n, mm, mtp_fused)) {
          const std::string p = "mtp.layers." + mm[1].str() + ".mlp.switch_mlp.";
          if (mm[2] == "gate_up_proj") {
            map_[p + "gate_proj.weight"] = {n, Kind::GateHalf};
            map_[p + "up_proj.weight"] = {n, Kind::UpHalf};
          } else {
            map_[p + "down_proj.weight"] = {n, Kind::Plain};
          }
        } else {
          map_[n] = {n, Kind::Plain};
        }
        continue;
      }
      if (ident_ && nf4.count(n) && std::regex_match(n, mm, single_ident))
        fail(n + ": bitsandbytes 4-bit experts are not supported (the dense layers are)");
      if (std::regex_match(n, mm, single) || (ident_ && std::regex_match(n, mm, single_ident))) {
        // MiniCPM5 (ident_): model.layers.N.mlp.experts.E.* stacked into model.layers.N.mlp.switch_mlp.*
        const std::string key = (ident_ ? "model.layers." : "language_model.model.layers.") + mm[1].str() + ".mlp.switch_mlp." + mm[3].str() + ".weight";
        auto& v = stacks_[key];
        const size_t e = size_t(std::stoul(mm[2].str()));
        if (v.size() <= e) v.resize(e + 1);
        v[e] = n;
        continue;
      }
      std::string mlx = mlx_name(n);
      if (mlx.empty()) continue;
      Kind k = Kind::Plain;
      if (nf4.count(n)) k = Kind::NF4;
      else if (!ends_with(n, "conv1d.weight") && shift_norms() && is_shifted_norm(mlx) && raw_.locate(n).shape.size() == 1)
        k = Kind::NormShift;
      map_[mlx] = {n, k};
    }
    for (auto& [key, v] : stacks_) {
      for (const std::string& s : v)
        if (s.empty()) fail(dir + ": " + key + " misses an expert");
      map_[key] = {v[0], Kind::Stack};
    }
    if (tied_) map_.erase(ident_ ? "lm_head.weight" : "language_model.lm_head.weight");
    if (lora_) {
      // every adapter matrix must name a matrix this source serves as itself (not a fused or stacked expert)
      std::set<std::string> plain;
      for (const auto& [mlx, r] : map_)
        if (r.kind == Kind::Plain || r.kind == Kind::NF4) plain.insert(r.src);
      size_t vision = 0;
      for (const std::string& n : lora_->names()) {
        if (n.rfind("model.visual.", 0) == 0) {
          ++vision;
          continue;
        }
        if (!plain.count(n)) fail("--lora " + lora_->dir() + ": " + n + " is not a matrix of " + dir + " that the adapter can change");
      }
      if (vision)
        std::fprintf(stderr, "[espetero] --lora: %zu adapter matrices of the vision tower left out (this checkpoint is served as text)\n",
                     vision);
    }
  }

  // The HF layout this source reads: Qwen3.5-family tensors under model.language_model.
  static bool is_hf_dir(const SafetensorsSource& s) {
    return !s.has("language_model.model.embed_tokens.weight") && s.has("model.language_model.embed_tokens.weight");
  }

  const json::Value& config() const { return raw_.config(); }
  const std::string& dir() const { return raw_.dir(); }
  bool tied() const { return tied_; }
  bool qwen4() const { return qwen4_; }
  std::string describe() const override { return "hf:" + raw_.dir(); }
  bool has(const std::string& name) const override { return map_.count(name) != 0; }

  // Every MLX name this source serves, sorted.
  std::vector<std::string> names() const {
    std::vector<std::string> v;
    v.reserve(map_.size());
    for (const auto& [k, _] : map_) v.push_back(k);
    std::sort(v.begin(), v.end());
    return v;
  }
  // The source tensor's dtype and MLX shape without materializing it.
  std::pair<std::string, std::vector<int64_t>> info(const std::string& name) const {
    auto it = map_.find(name);
    if (it == map_.end()) fail("missing tensor " + name);
    const auto l = raw_.locate(it->second.src);
    if (it->second.kind == Kind::NF4)
      return {lora_ && lora_->find(it->second.src) ? "F32" : "NF4", nf4_state(it->second.src).shape};
    if (lora_ && lora_->find(it->second.src)) return {"F32", l.shape};
    std::vector<int64_t> sh = l.shape;
    switch (it->second.kind) {
      case Kind::GateHalf:
      case Kind::UpHalf: sh[sh.size() - 2] /= 2; break;
      case Kind::Stack: sh.insert(sh.begin(), int64_t(stacks_.at(name).size())); break;
      default: break;
    }
    if (ends_with(name, "conv1d.weight") && sh.size() == 3 && sh[1] == 1) std::swap(sh[1], sh[2]);
    return {l.dtype, sh};
  }

  TensorView tensor(const std::string& name) const override {
    auto it = map_.find(name);
    if (it == map_.end()) fail("missing tensor " + name);
    const Ref& r = it->second;
    if (lora_)
      if (const LoraAdapter::Pair* p = lora_->find(r.src)) return lora_tensor(name, r.src, r.kind, *p);
    if (r.kind == Kind::NF4) return nf4_tensor(name, r.src);
    const auto l = raw_.locate(r.src);
    TensorView t;
    t.name = r.src;
    t.kind = TensorView::Dense;
    t.dtype = l.dtype;
    if (l.dtype != "BF16" && l.dtype != "F16" && l.dtype != "F32") fail(r.src + ": unsupported dtype " + l.dtype);
    const size_t es = l.dtype == "F32" ? 4 : 2;
    t.shape = info(name).second;
    if (r.kind == Kind::Plain) {
      t.data = l.data;
      t.nbytes = l.nbytes;
      return t;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto c = cache_.find(name);
    if (c == cache_.end()) {
      std::vector<uint8_t> buf;
      if (r.kind == Kind::NormShift) {
        // mlx-lm: v + 1.0 in the tensor's dtype (bf16: the exact sum rounded)
        const size_t n = l.nbytes / es;
        buf.resize(l.nbytes);
        for (size_t i = 0; i < n; ++i) {
          const float v = dense_at(l.data, l.dtype, i) + 1.0f;
          if (l.dtype == "BF16") reinterpret_cast<uint16_t*>(buf.data())[i] = f32_to_bf16_bits(v);
          else if (l.dtype == "F16") reinterpret_cast<uint16_t*>(buf.data())[i] = f32_to_f16_bits(v);
          else reinterpret_cast<float*>(buf.data())[i] = v;
        }
      } else if (r.kind == Kind::GateHalf || r.kind == Kind::UpHalf) {
        const int64_t E = l.shape[0], R2 = l.shape[1], C = l.shape[2];
        const size_t half = size_t(R2 / 2) * size_t(C) * es;
        buf.resize(size_t(E) * half);
        const size_t skip = r.kind == Kind::UpHalf ? half : 0;
        parallel_for(size_t(E), [&](size_t e) { std::memcpy(buf.data() + e * half, l.data + e * 2 * half + skip, half); });
      } else {  // Stack
        const auto& v = stacks_.at(name);
        const size_t one = l.nbytes;
        buf.resize(one * v.size());
        parallel_for(v.size(), [&](size_t e) {
          const auto le = raw_.locate(v[e]);
          if (le.nbytes != one || le.dtype != l.dtype) fail(v[e] + ": experts differ in shape or dtype");
          std::memcpy(buf.data() + e * one, le.data, one);
        });
      }
      if (buf.size() >= (64u << 20)) {
        recent_.push_back(name);
        while (recent_.size() > 4) {
          cache_.erase(recent_.front());
          recent_.pop_front();
        }
      }
      c = cache_.emplace(name, std::move(buf)).first;
    }
    t.data = c->second.data();
    t.nbytes = c->second.size();
    return t;
  }

  // Drop every materialized tensor (the quantizer, after each matrix).
  void release() const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string& n : recent_) cache_.erase(n);
    recent_.clear();
  }

  // The raw HF tensors (the MTP head is converted from them).
  const SafetensorsSource& raw() const { return raw_; }

  // The file bytes MLX tensor `name` is made from (one range; a stack: one per expert).
  std::vector<std::pair<const uint8_t*, size_t>> raw_ranges(const std::string& name) const {
    auto it = map_.find(name);
    if (it == map_.end()) fail("missing tensor " + name);
    std::vector<std::pair<const uint8_t*, size_t>> v;
    if (it->second.kind == Kind::Stack) {
      for (const std::string& s : stacks_.at(name)) {
        const auto l = raw_.locate(s);
        v.push_back({l.data, size_t(l.nbytes)});
      }
    } else {
      const auto l = raw_.locate(it->second.src);
      v.push_back({l.data, size_t(l.nbytes)});
    }
    return v;
  }

 private:
  enum class Kind { Plain, NormShift, GateHalf, UpHalf, Stack, NF4 };

  // A matrix with its LoRA adapter merged: fp32 W + scale B A (W dequantized when it is NF4).
  TensorView lora_tensor(const std::string& name, const std::string& src, Kind kind, const LoraAdapter::Pair& p) const {
    std::vector<int64_t> shape;
    std::vector<uint8_t> buf;
    if (kind == Kind::NF4) {
      const TensorView q = nf4_tensor(name + "#nf4", src);
      shape = q.shape;
      buf.resize(size_t(shape[0] * shape[1]) * 4);
      float* w = reinterpret_cast<float*>(buf.data());
      const int64_t nb = shape[0] * shape[1] / 64;
      parallel_for(size_t(nb), [&](size_t b) {  // bitsandbytes' dequantize_4bit
        float a;
        std::memcpy(&a, q.data + b * 36, 4);
        for (int j = 0; j < 32; ++j) {
          const uint8_t c = q.data[b * 36 + 4 + size_t(j)];
          w[b * 64 + 2 * size_t(j)] = kNF4[c >> 4] * a;
          w[b * 64 + 2 * size_t(j) + 1] = kNF4[c & 0xF] * a;
        }
      });
      std::lock_guard<std::mutex> lk(mu_);
      cache_.erase(name + "#nf4");
      recent_.erase(std::remove(recent_.begin(), recent_.end(), name + "#nf4"), recent_.end());
    } else {
      const auto l = raw_.locate(src);
      if (l.shape.size() != 2) fail(src + ": a LoRA adapter on a tensor of rank " + std::to_string(l.shape.size()));
      shape = l.shape;
      buf.resize(size_t(shape[0] * shape[1]) * 4);
      float* w = reinterpret_cast<float*>(buf.data());
      parallel_for(size_t(shape[0]), [&](size_t o) {
        for (int64_t i = 0; i < shape[1]; ++i) w[o * size_t(shape[1]) + size_t(i)] = dense_at(l.data, l.dtype, o * size_t(shape[1]) + size_t(i));
      });
    }
    lora_->merge(p, reinterpret_cast<float*>(buf.data()), shape[0], shape[1]);
    std::lock_guard<std::mutex> lk(mu_);
    auto c = cache_.find(name);
    if (c == cache_.end()) {
      recent_.push_back(name);
      while (recent_.size() > 4) {
        cache_.erase(recent_.front());
        recent_.pop_front();
      }
      c = cache_.emplace(name, std::move(buf)).first;
    }
    TensorView t;
    t.name = src + " (+LoRA)";
    t.kind = TensorView::Dense;
    t.dtype = "F32";
    t.shape = shape;
    t.data = c->second.data();
    t.nbytes = c->second.size();
    return t;
  }

  // A bitsandbytes NF4 matrix's quant_state (a JSON blob in the file).
  struct Nf4State {
    std::vector<int64_t> shape;  // [out, in]
    int64_t block = 64, nested_block = 256;
    double offset = 0;
    bool nested = false;
  };
  Nf4State nf4_state(const std::string& w) const {
    const auto qs = raw_.locate(w + ".quant_state.bitsandbytes__nf4");
    const json::Value j = json::parse(std::string((const char*)qs.data, size_t(qs.nbytes)));
    Nf4State st;
    if (const json::Value* s = j.get("shape"); s && s->is_array())
      for (const json::Value& d : s->as_array()) st.shape.push_back(d.as_int());
    st.block = j.get_int("blocksize", 64);
    st.nested = raw_.has(w + ".nested_absmax");
    st.nested_block = j.get_int("nested_blocksize", 256);
    st.offset = j.get_double("nested_offset", 0);
    if (st.shape.size() != 2 || st.shape[1] % 64 || st.block != 64)
      fail(w + ": bitsandbytes NF4 with blocksize 64 and rows of whole blocks expected");
    return st;
  }
  // The NF4 matrix as GGML_NF4X blocks (gguf.h): every absmax resolved to fp32.
  TensorView nf4_tensor(const std::string& name, const std::string& w) const {
    const Nf4State st = nf4_state(w);
    const int64_t n = st.shape[0] * st.shape[1], nb = n / 64;
    const auto codes = raw_.locate(w), am = raw_.locate(w + ".absmax"), qm = raw_.locate(w + ".quant_map");
    if (codes.nbytes != size_t(n / 2)) fail(w + ": " + std::to_string(codes.nbytes) + " code bytes for " + std::to_string(n) + " weights");
    if (qm.dtype != "F32" || qm.nbytes != 64) fail(w + ".quant_map: 16 float32 levels expected");
    for (int i = 0; i < 16; ++i)
      if (std::fabs(reinterpret_cast<const float*>(qm.data)[i] - kNF4[i]) > 1e-6f) fail(w + ".quant_map: not the NF4 levels");
    std::vector<float> absmax(static_cast<size_t>(nb));
    if (!st.nested) {
      if (am.dtype != "F32" || am.nbytes != size_t(nb) * 4) fail(w + ".absmax: one float32 per 64 weights expected");
      std::memcpy(absmax.data(), am.data, size_t(nb) * 4);
    } else {
      // double quantization: absmax = nested_quant_map[code] * nested_absmax[block / nested_block] + offset
      const auto na = raw_.locate(w + ".nested_absmax"), nq = raw_.locate(w + ".nested_quant_map");
      if (am.dtype != "U8" || am.nbytes != size_t(nb) || na.dtype != "F32" || nq.dtype != "F32" || nq.nbytes != 1024 ||
          na.nbytes != size_t((nb + st.nested_block - 1) / st.nested_block) * 4)
        fail(w + ": double-quantized absmax tensors do not match the matrix");
      const float* nav = reinterpret_cast<const float*>(na.data);
      const float* nqv = reinterpret_cast<const float*>(nq.data);
      for (int64_t b = 0; b < nb; ++b)
        absmax[size_t(b)] = nqv[am.data[b]] * nav[b / st.nested_block] + float(st.offset);
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto c = cache_.find(name);
    if (c == cache_.end()) {
      std::vector<uint8_t> buf(size_t(nb) * 36);
      parallel_for(size_t(nb), [&](size_t b) {
        std::memcpy(buf.data() + b * 36, &absmax[b], 4);
        std::memcpy(buf.data() + b * 36 + 4, codes.data + b * 32, 32);
      });
      if (buf.size() >= (64u << 20)) {
        recent_.push_back(name);
        while (recent_.size() > 4) {
          cache_.erase(recent_.front());
          recent_.pop_front();
        }
      }
      c = cache_.emplace(name, std::move(buf)).first;
    }
    TensorView t;
    t.name = w + " (NF4)";
    t.kind = TensorView::GGUFQuant;
    t.gguf_type = kGgmlNF4X;
    t.bits = 8;
    t.group = 32;
    t.shape = st.shape;
    t.data = c->second.data();
    t.nbytes = c->second.size();
    return t;
  }
  struct Ref {
    std::string src;
    Kind kind = Kind::Plain;
  };

  bool shift_norms() const { return !qwen4_ && (has_mtp_ || unsanitized_conv_); }
  static bool is_shifted_norm(const std::string& n) {
    for (const char* s : {".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
                          ".q_norm.weight", ".k_norm.weight"})
      if (ends_with(n, s)) return true;
    return false;
  }
  std::string mlx_name(const std::string& n) const {
    if (ident_) return n.rfind("model.", 0) == 0 || n == "lm_head.weight" ? n : "";  // spark2_5, minicpm5_moe: mlx-lm's names are HF's
    if (n.rfind("model.language_model.", 0) == 0) return "language_model.model." + n.substr(21);
    if (n == "lm_head.weight") return "language_model.lm_head.weight";
    if (n.rfind("language_model.", 0) == 0) return n;
    // Muse Glimmer: the perception encoder, adapter and projection as vision_* (espetero quantize keeps them BF16)
    if (muse_)
      for (const char* p : {"model.vision_tower.", "model.vision_adapter.", "model.vision_projection."})
        if (n.rfind(p, 0) == 0) return n.substr(6);
    return "";
  }

  SafetensorsSource raw_;
  std::unique_ptr<LoraAdapter> lora_;
  bool tied_ = false, has_mtp_ = false, unsanitized_conv_ = false, spark_ = false, ident_ = false, qwen4_ = false, muse_ = false;
  std::map<std::string, Ref> map_;
  std::map<std::string, std::vector<std::string>> stacks_;
  mutable std::mutex mu_;
  mutable std::map<std::string, std::vector<uint8_t>> cache_;
  mutable std::deque<std::string> recent_;
};

}  // namespace espetero::native
