// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The model families Espetero runs, and the message for any other: checked
// before loading (engine, Hugging Face downloads) and again by the loaders.
//
//   MLX config.json model_type (or text_config.model_type): the Qwen3.5
//   family (qwen3_5, qwen3_5_text, qwen3_5_moe, qwen3_5_moe_text, qwen3_5_mtp:
//   Qwen3.5, Qwen3.6, Qwen3.8, their finetunes and Clef backbones),
//   Qwen3.8-Flash-Next (qwen4_exp, qwen4_exp_text; qwen4_exp_mtp drafters) and
//   Qwen4-35B-A3B (qwen4_moe, qwen4_moe_text), one architecture,
//   Gemma 4 (gemma4, gemma4_text: 31B and 26B-A4B; gemma4_unified,
//   gemma4_unified_text: the 12B with the encoder-free vision embedder), the
//   Qwen3-Omni thinker (qwen3_omni_moe, converted by tools/clef_convert.py: Clef-Omni)
//   LFM2 (lfm2, lfm2_vl: LFM2.5-VL and the d1 decision models), DeepSeek-V4.1
//   (deepseek_v41), GLM-5.3-Flash (glm5_next, glm5_next_text: text only),
//   Inkling 2 (inkling2_loop: TML-d24-varloop-research, Inkling 2 Mini; text only),
//   MiniCPM-OCR (minicpm_ocr: its text_config is qwen3_5_text), MiniCPM5
//   (minicpm5_moe: MiniCPM5-15B-A2.5B, text only) and VideoJev
//   (videojev: a qwen3_5 backbone_config).
//   GGUF general.architecture: qwen35, qwen35moe, gemma4, qwen4exp, glm5-next, deepseek41, spark2_5.
#pragma once

#include <string>
#include <string_view>

#include "../server/version.h"
#include "json.h"

namespace espetero::family {

// The Qwen4 architecture (docs/qwen4_exp.md): Qwen3.8-Flash-Next (qwen4_exp, qwen4_exp_text;
// qwen4_exp_mtp drafters) and the Qwen4 open models (qwen4_moe, qwen4_moe_text: Qwen4-35B-A3B),
// the same blocks at other sizes.
inline bool qwen4_type(std::string_view t) { return t.substr(0, 9) == "qwen4_exp" || t.substr(0, 9) == "qwen4_moe"; }

// A config.json (top level or text_config) of the Qwen4 architecture.
inline bool qwen4_config(const json::Value& cfg) {
  const json::Value* tc = cfg.get("text_config");
  return qwen4_type(cfg.get_string("model_type", "")) ||
         (tc && tc->is_object() && qwen4_type(tc->get_string("model_type", "")));
}

// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B): the multimodal checkpoint or its text model.
inline bool muse_type(std::string_view t) { return t == "muse_glimmer" || t == "muse_glimmer_text"; }

inline bool mlx_type_supported(std::string_view t) {
  return t.substr(0, 7) == "qwen3_5" || qwen4_type(t) || t == "gemma4" || t == "gemma4_text" ||
         t == "gemma4_unified" || t == "gemma4_unified_text" || t == "qwen3_omni_moe" || t.substr(0, 12) == "deepseek_v41" ||
         t == "lfm2" || t == "lfm2_vl" || t == "bailing_moe_v3_vl" || t == "spark2_5" || t.substr(0, 9) == "glm5_next" ||
         t.substr(0, 13) == "inkling2_loop" || t == "videojev" || t == "minicpm5_moe" || muse_type(t);
}

inline bool gguf_arch_supported(std::string_view a) {
  return a == "qwen35" || a == "qwen35moe" || a == "gemma4" || a == "qwen4exp" || a == "glm5-next" || a == "deepseek41" ||
         a == "spark2_5";
}

inline std::string unsupported_mlx(const std::string& path, const std::string& model_type) {
  return path + ": model_type '" + model_type + "' is not supported by Espetero " + kVersion +
         "; it runs the Qwen3.5 family (qwen3_5, qwen3_5_moe: Qwen3.5, Qwen3.6, Qwen3.8, and finetunes such as "
         "Ornith 1.5), Qwen3.8-Flash-Next (qwen4_exp), Gemma 4 (gemma4: 31B, 26B-A4B; gemma4_unified: 12B), LFM2 / LFM2-VL "
         "(lfm2, lfm2_vl: LFM2.5-VL and d1 decision models), DeepSeek-V4.1 (deepseek_v41), GLM-5.3-Flash (glm5_next), "
         "Inkling 2 (inkling2_loop), Spark-X2.5 / X2.6 (spark2_5), MiniCPM-OCR (minicpm_ocr), MiniCPM5 (minicpm5_moe), "
         "Muse Glimmer 1.5 (muse_glimmer), NemoChonk (Mistral's consolidated checkpoints: params.json) and "
         "Cloudflare Clef classifiers";
}

inline std::string unsupported_gguf(const std::string& path, const std::string& arch) {
  return path + ": GGUF architecture '" + arch + "' is not supported by Espetero " + kVersion +
         "; it runs the Qwen3.5 family (qwen35, qwen35moe: Qwen3.5, Qwen3.6, Qwen3.8, and finetunes such as "
         "Ornith 1.5), Qwen3.8-Flash-Next (qwen4exp; MLX: qwen4_exp), Gemma 4 (gemma4: 31B, 26B-A4B, 12B) and "
         "GLM-5.3-Flash (glm5-next), DeepSeek-V4.1 (deepseek41), Spark-X2.5 / X2.6 (spark2_5); "
         "LFM2 / LFM2-VL (lfm2, lfm2_vl) and Cloudflare Clef classifiers run from MLX directories";
}

// The message for an MLX config.json of another family, "" when supported.
// A config with no model_type at all is left to the loader; one whose
// top-level or text_config model_type is of a supported family passes (the
// loader reads text_config's first).
inline std::string mlx_check(const std::string& path, const json::Value& config) {
  const json::Value* bcp = config.get("backbone_config");
  const json::Value& bc = bcp && bcp->is_object() ? *bcp : config;
  const json::Value* tc = bc.get("text_config");
  const std::string top = config.get_string("model_type", "");
  const std::string text = tc && tc->is_object() ? tc->get_string("model_type", "") : bc.get_string("model_type", "");
  if (top.empty() && text.empty()) return "";
  if (mlx_type_supported(top) || mlx_type_supported(text)) return "";
  return unsupported_mlx(path, top.empty() ? text : top);
}

}  // namespace espetero::family
