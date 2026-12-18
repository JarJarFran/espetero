// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Tokenizer::from_tekken: Mistral's tekken.json (NemoChonk), encoded as mistral_common's Tekkenizer does with
// tiktoken.
//
// The file holds the tiktoken ranks (vocab: base64 token bytes by rank) and the control tokens
// (special_tokens: <unk>, <s>, </s>, [INST], ...). Ids: the control tokens first (id = rank), then the vocabulary
// (id = num_special + rank), cut to num_vocab_tokens in all. tiktoken's encoder, on each piece of the
// pre-tokenizer (config.pattern: o200k's without contractions, digit runs in threes from the right; kTekken):
// the piece as one token when it is one, else byte pair merging where the pair to merge is the one whose
// concatenation has the lowest rank, leftmost first. That is Tokenizer's BPE with ignore_merges, every pair
// (a, b) whose a, b and a + b are tokens, and as its rank the rank of a + b (BuildInput::merge_rank). Text is
// not normalized; control tokens are never read from the request's text (mistral_common encodes it with
// allowed_special=()), only from a chat template's own text. Raw text starts with <s> (Tekkenizer.encode(bos=True)).
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "../util/json.h"
#include "tekken_template.h"
#include "tok_internal.h"
#include "tokenizer.h"

namespace espetero {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tekken: " + what); }

// The pre-tokenizer pattern of every tekken file kTekken splits like.
constexpr std::string_view kTekkenPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?"
    "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|"
    "\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

bool base64_decode(std::string_view in, std::string& out) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  out.clear();
  uint32_t acc = 0;
  int bits = 0;
  for (char c : in) {
    if (c == '=') break;
    const int v = val(c);
    if (v < 0) return false;
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(char((acc >> bits) & 0xFF));
    }
  }
  return true;
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::from_tekken(const std::string& path) {
  std::string text;
  {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) fail("cannot read " + path);
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    text.resize(size > 0 ? size_t(size) : 0);
    const bool ok = std::fread(text.data(), 1, text.size(), f) == text.size();
    std::fclose(f);
    if (!ok) fail("cannot read " + path);
  }
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& e) {
    fail(path + ": " + e.what());
  }
  text.clear();
  text.shrink_to_fit();
  const json::Value* cfg = root.get("config");
  const json::Value* vocab = root.get("vocab");
  const json::Value* specials = root.get("special_tokens");
  if (!cfg || !cfg->is_object() || !vocab || !vocab->is_array() || !specials || !specials->is_array())
    fail(path + ": expected config, vocab and special_tokens");
  if (cfg->get_string("pattern", "") != kTekkenPattern)
    fail(path + ": unsupported pre-tokenizer pattern (only the tekken v7+ one is implemented)");
  const std::string version = cfg->get_string("version", "");
  const int64_t n_special = int64_t(specials->size());
  if (const json::Value* d = cfg->get("default_num_special_tokens"); d && d->is_int() && d->as_int() != n_special)
    fail(path + ": special_tokens does not hold default_num_special_tokens entries");
  const json::Value* nv = cfg->get("num_vocab_tokens");
  if (!nv || !nv->is_int() || nv->as_int() <= n_special) fail(path + ": bad num_vocab_tokens");
  const int64_t n_inner = std::min<int64_t>(nv->as_int() - n_special, int64_t(vocab->size()));

  tok::BuildInput in;
  in.pattern = tok::SplitPattern::kTekken;
  in.nfc = false;
  in.ignore_merges = true;
  // The vocabulary: byte-level texts (GPT-2's alphabet, as every byte-level vocabulary here) of the token bytes.
  const tok::ByteLevelMap& bl = tok::byte_level();
  std::vector<std::string> bytes(static_cast<size_t>(n_inner));
  std::unordered_map<std::string_view, int32_t> rank_of;
  rank_of.reserve(size_t(n_inner) * 2);
  for (int64_t r = 0; r < n_inner; ++r) {
    const json::Value& e = (*vocab)[size_t(r)];
    const json::Value* rk = e.get("rank");
    if (!rk || !rk->is_int() || rk->as_int() != r) fail(path + ": vocab entries are not in rank order");
    if (!base64_decode(e.get_string("token_bytes", ""), bytes[size_t(r)]) || bytes[size_t(r)].empty())
      fail(path + ": bad token_bytes at rank " + std::to_string(r));
  }
  for (int64_t r = 0; r < n_inner; ++r)
    if (!rank_of.emplace(bytes[size_t(r)], int32_t(r)).second) fail(path + ": duplicate token bytes at rank " + std::to_string(r));
  for (int b = 0; b < 256; ++b) {
    auto it = rank_of.find(std::string_view(reinterpret_cast<const char*>(&b), 1));
    if (it == rank_of.end()) fail(path + ": byte " + std::to_string(b) + " is not a token");
  }
  std::vector<tok::BuildInput::Text> text_of(static_cast<size_t>(n_inner));
  for (int64_t r = 0; r < n_inner; ++r) {
    const uint32_t off = uint32_t(in.arena.size());
    for (unsigned char c : bytes[size_t(r)]) tok::append_utf8(in.arena, bl.byte_to_cp[c]);
    text_of[size_t(r)] = {off, uint32_t(in.arena.size() - off)};
    in.vocab.push_back({text_of[size_t(r)], int32_t(n_special + r)});
  }
  // The merges: every split of a token into two tokens, ranked by the token (tiktoken's merge order).
  in.merge_arena = in.arena;  // merge texts point into a copy of the vocabulary arena
  for (int64_t r = 0; r < n_inner; ++r) {
    const std::string& t = bytes[size_t(r)];
    if (t.size() < 2) continue;
    for (size_t i = 1; i < t.size(); ++i) {
      auto a = rank_of.find(std::string_view(t).substr(0, i));
      if (a == rank_of.end()) continue;
      auto b = rank_of.find(std::string_view(t).substr(i));
      if (b == rank_of.end()) continue;
      in.merges.push_back({text_of[size_t(a->second)], text_of[size_t(b->second)]});
      in.merge_rank.push_back(uint32_t(r));
    }
  }
  // The control tokens: special added tokens at their ranks.
  for (int64_t i = 0; i < n_special; ++i) {
    const json::Value& s = (*specials)[size_t(i)];
    const json::Value* rk = s.get("rank");
    if (!rk || !rk->is_int() || rk->as_int() != i) fail(path + ": special_tokens are not in rank order");
    tok::AddedToken a;
    a.content = a.text = s.get_string("token_str", "");
    if (a.content.empty()) fail(path + ": special token " + std::to_string(i) + " has no token_str");
    a.id = int32_t(i);
    a.special = true;
    in.added.push_back(std::move(a));
  }
  auto impl = tok::build(std::move(in));
  auto special = [&](const char* name) {
    const int32_t id = impl->find(name);
    return id >= 0 && id < n_special ? id : -1;
  };
  impl->bos = special("<s>");
  impl->eos = special("</s>");
  impl->pad = special("<pad>");
  impl->add_bos = impl->bos >= 0;
  // The chat template mistral_common generates for v15 files (tekken_template.h); other versions: none.
  if (version == "v15") impl->chat_template = tok::kTekkenV15ChatTemplate;
  return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
}

}  // namespace espetero
