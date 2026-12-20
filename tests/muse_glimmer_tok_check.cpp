// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Muse Glimmer 1.5's chat template and tokenizer against transformers' rendering and the tokenizers
// package (tools/dev/muse_glimmer_render.py writes the reference): each case rendered by src/tmpl
// with the special tokens chat.cpp passes (template_special_tokens: bos_token), compared byte for byte, then encoded as chat.cpp does (the
// request's text as plain text) and compared id for id; then plain encodings of varied text.
//
//   make build/muse_glimmer_tok_check && build/muse_glimmer_tok_check MODEL_DIR CASES.json
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine/chat.h"
#include "../src/tmpl/tmpl.h"
#include "../src/tok/tokenizer.h"
#include "../src/util/json.h"

using namespace espetero;

namespace {

std::vector<int32_t> ids_of(const json::Value& a) {
  std::vector<int32_t> v;
  for (const json::Value& x : a.as_array()) v.push_back(int32_t(x.as_int()));
  return v;
}

// Where two byte strings first differ, with some context.
void show_diff(const std::string& got, const std::string& want) {
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  const size_t b = i > 60 ? i - 60 : 0;
  std::printf("    first difference at byte %zu\n    got:  %s\n    want: %s\n", i, got.substr(b, 140).c_str(),
              want.substr(b, 140).c_str());
}

int compare_ids(const std::vector<int32_t>& got, const std::vector<int32_t>& want, const Tokenizer& tok) {
  if (got == want) return 0;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  std::printf("    ids differ at %zu (got %zu, want %zu):", i, got.size(), want.size());
  for (size_t k = i; k < i + 6; ++k) {
    const int32_t g = k < got.size() ? got[k] : -1, w = k < want.size() ? want[k] : -1;
    std::printf(" [%d '%s' / %d '%s']", g, g >= 0 ? std::string(tok.piece(g)).c_str() : "", w,
                w >= 0 ? std::string(tok.piece(w)).c_str() : "");
  }
  std::printf("\n");
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s MODEL_DIR CASES.json\n", argv[0]);
    return 2;
  }
  auto tok = Tokenizer::from_hf_dir(argv[1]);
  auto t = tmpl::Template::parse(tok->chat_template());
  std::ifstream f(argv[2]);
  std::stringstream ss;
  ss << f.rdbuf();
  const json::Value doc = json::parse(ss.str());
  const json::Value special = template_special_tokens(*tok);
  if (!special.is_object() || special.get_string("bos_token", "").empty()) {
    std::printf("template_special_tokens gives this template no bos_token\n");
    return 1;
  }
  std::printf("pre-tokenizer %s, bos %d, eos %d\n", std::string(tok->pre_tokenizer_name()).c_str(), tok->bos_id(),
              tok->eos_id());
  int bad = 0;
  for (const json::Value& c : doc.get("cases")->as_array()) {
    const std::string name = c.get_string("name", "");
    const json::Value* tools = c.get("tools");
    Tokenizer::Ranges plain;
    std::string text;
    try {
      text = tmpl::apply_chat_template(*t, *c.get("messages"), tools && tools->is_array() ? *tools : json::Value(),
                                       c.get_bool("agp", true), *c.get("kwargs"), special, tmpl::RenderOptions(), &plain);
    } catch (const std::exception& e) {
      std::printf("%-16s render FAILED: %s\n", name.c_str(), e.what());
      ++bad;
      continue;
    }
    const std::string want = c.get_string("text", "");
    const bool same_text = text == want;
    const std::vector<int32_t> got = tok->encode(text, true, plain);
    const std::vector<int32_t> want_ids = ids_of(*c.get("ids"));
    std::printf("%-16s text %s, ids %s (%zu)\n", name.c_str(), same_text ? "same" : "DIFFERS", got == want_ids ? "same" : "DIFFER",
                got.size());
    if (!same_text) show_diff(text, want), ++bad;
    bad += compare_ids(got, want_ids, *tok);
  }
  int pbad = 0;
  for (const json::Value& p : doc.get("plain")->as_array()) {
    const std::vector<int32_t> got = tok->encode(p.get_string("text", ""), true);  // added tokens read, as the tokenizers package does
    if (compare_ids(got, ids_of(*p.get("ids")), *tok)) {
      std::printf("  plain text: %s\n", p.get_string("text", "").c_str());
      ++pbad;
    }
  }
  std::printf("plain encodings: %d of %zu differ\n", pbad, doc.get("plain")->size());
  bad += pbad;
  std::printf("muse_glimmer_tok_check: %s\n", bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}
