// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "pretok.h"

namespace espetero::tok {

namespace {

// The Split regexes exactly as tokenizer.json stores them (after JSON unescaping).
constexpr std::string_view kQwen35Regex =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
constexpr std::string_view kQwen2Regex =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
constexpr std::string_view kLlama3Regex =
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
// LFM2 (LiquidAI): Llama-3's pieces written differently. '(?i:[sdmt]|ll|ve|re)
// is the same contraction set; \s*[\r\n] and \s*[\r\n]+ both end at the run's
// last CR/LF; the final \s is reached only by a single whitespace before a
// non-space, where \s+ takes one character too.
constexpr std::string_view kLfm2Regex =
    R"re('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s)re";
// LingSante (inclusionAI Ling 3.x): Qwen2's pieces written differently. The
// contractions and \s*[\r\n] are as in LFM2 above. The possessive ?+ and ++
// change nothing: giving back the optional [^\r\n\p{L}\p{N}] would need a
// letter where the class has none, and [\r\n]* after [^\s\p{L}\p{N}]++ always
// matches (empty), so the greedy forms never backtrack either. \p{N} is one
// digit and the tail is \s+ (Qwen2's, not Llama-3's or LFM2's).
constexpr std::string_view kLingRegex =
    R"re('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)re";

// o200k (GPT-4o's; Inkling 2): letter runs split on case, contractions after them, digits in threes,
// symbols then [\r\n/]*.
constexpr std::string_view kO200kRegex =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

// tekken (Mistral's tekken.json v7+, NemoChonk): o200k's without contractions, digits in threes from the right.
constexpr std::string_view kTekkenRegex =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

}  // namespace

// DeepSeek-V3's third Split regex (the first two are fixed; see deepseek_split).
constexpr std::string_view kDeepSeekV3Regex =
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| "
    "?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

std::optional<SplitPattern> split_pattern_from_regex(std::string_view regex) {
  if (regex == kQwen35Regex) return SplitPattern::kQwen35;
  if (regex == kQwen2Regex || regex == kLingRegex) return SplitPattern::kQwen2;
  if (regex == kLlama3Regex) return SplitPattern::kLlama3;
  if (regex == kO200kRegex) return SplitPattern::kO200k;
  if (regex == kTekkenRegex) return SplitPattern::kTekken;
  if (regex == kDeepSeekV3Regex) return SplitPattern::kDeepSeekV3;
  if (regex == kLfm2Regex) return SplitPattern::kLfm2;
  return std::nullopt;
}

std::optional<SplitPattern> split_pattern_from_gguf_pre(std::string_view pre) {
  // Names from llama.cpp's llama-vocab.cpp that map to these exact regexes.
  if (pre == "qwen35" || pre == "qwen4") return SplitPattern::kQwen35;  // qwen4: Qwen3.5's regex (Qwen4-35B-A3B)
  if (pre == "qwen2" || pre == "deepseek-r1-qwen") return SplitPattern::kQwen2;
  if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe") return SplitPattern::kLlama3;
  // GLM-4.5 / GLM-5 (llama.cpp's CHATGLM4 type): Llama-3's pieces, contractions spelled case by case (the same
  // pieces but for U+017F, which (?i) folds to 's'); llama.cpp also sets ignore_merges for these, as the
  // Llama-3 pattern does here.
  if (pre == "glm4" || pre == "glm5") return SplitPattern::kLlama3;
  // joyai-llm: llama.cpp gives it DEEPSEEK3_LLM's regexes (one case in llama-vocab.cpp); its converter names
  // DeepSeek-V4.1's tokenizer so because the checksum matches JoyAI-LLM-Flash's first.
  if (pre == "deepseek-v3" || pre == "joyai-llm") return SplitPattern::kDeepSeekV3;
  if (pre == "lfm2") return SplitPattern::kLfm2;
  // spark2_5 (XHToken's llama.cpp: LLAMA_VOCAB_PRE_TYPE_SPARK2_5): the Hugging Face tokenizer's four splits
  // (numbers in threes, CJK runs, its word pattern, single digits) as kSpark runs them, merges not ignored.
  if (pre == "spark2_5") return SplitPattern::kSpark;
  return std::nullopt;
}

std::string_view split_pattern_name(SplitPattern p) {
  switch (p) {
    case SplitPattern::kQwen2: return "qwen2";
    case SplitPattern::kQwen35: return "qwen35";
    case SplitPattern::kLlama3: return "llama3";
    case SplitPattern::kDeepSeekV3: return "deepseek-v3";
    case SplitPattern::kLfm2: return "lfm2";
    case SplitPattern::kSpark: return "spark";
    case SplitPattern::kO200k: return "o200k";
    case SplitPattern::kMiniCPM5: return "minicpm5";
    case SplitPattern::kTekken: return "tekken";
  }
  return "?";
}

}  // namespace espetero::tok
