// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Qwen4-35B-A3B's prompt token ids against the ones its model card (README-tokenizer.md) prints for Qwen's own
// tokenizer (encoding_qwen4.py: message text never becomes a control token): the compat chat template
// (tokenizer-compat/), rendered by src/tmpl, then encoded with the request's text as plain text, as chat.cpp does.
// "<think>" written in the user's message must stay ordinary text (" <", "think", ">"), not id 248068.
//
//   make build/qwen4_tok_check && build/qwen4_tok_check MODEL_DIR
//
// MODEL_DIR: the checkpoint (its tokenizer-compat/ is used) or any directory holding the compat files.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/tmpl/tmpl.h"
#include "../src/tok/tokenizer.h"
#include "../src/util/json.h"

using namespace espetero;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s MODEL_DIR\n", argv[0]);
    return 2;
  }
  // README-tokenizer.md: apply_chat_template(..., add_generation_prompt=True, reasoning_effort="high",
  // preserve_thinking=True) of one user message, printed id by id.
  const std::vector<int32_t> want = {248045, 8678,  198,   24342, 286,   4879,  369,   716,   310,    1496,  13,     248046,
                                     198,    248045, 846,  198,   7734,  264,   12654, 709,   310,    10562, 1330,   10300,
                                     10278,  11140, 13,    361,   26003, 29,    248046, 198,   248045, 74455, 198,    248068};
  auto tok = Tokenizer::from_hf_dir(argv[1]);
  auto t = tmpl::Template::parse(tok->chat_template());
  json::Value special = json::Value::object();
  if (tok->eos_id() >= 0) special.set("eos_token", std::string(tok->token_text(tok->eos_id())));
  json::Value kwargs = json::Value::object();
  kwargs.set("reasoning_effort", std::string("high"));
  kwargs.set("preserve_thinking", true);
  const json::Value conv =
      json::parse(R"([{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}])");
  Tokenizer::Ranges plain;
  const std::string text =
      tmpl::apply_chat_template(*t, conv, json::Value(), true, kwargs, special, tmpl::RenderOptions(), &plain);
  const std::vector<int32_t> got = tok->encode(text, true, plain);
  int bad = got != want;
  std::printf("%s: %zu ids (model card %zu)\n", bad ? "DIFFERS" : "same", got.size(), want.size());
  for (size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
    const int32_t g = i < got.size() ? got[i] : -1, w = i < want.size() ? want[i] : -1;
    if (g != w || bad) std::printf("  %3zu %7d %7d %s\n", i, g, w, g == w ? "" : "<-");
  }
  // The same text read whole for added tokens (a client that sends the rendered prompt): "<think>" becomes 248068.
  const std::vector<int32_t> whole = tok->encode(text);
  std::printf("rendered prompt parsed whole: %zu ids (%s)\n", whole.size(),
              whole.size() == got.size() ? "same count" : "the user's <think> is a control token there");
  // reasoning_effort levels the template takes: xhigh, high, low, off; medium is refused.
  for (const char* e : {"xhigh", "high", "low", "off", "medium"}) {
    json::Value kw = json::Value::object();
    kw.set("reasoning_effort", std::string(e));
    try {
      const std::string s = tmpl::apply_chat_template(*t, conv, json::Value(), true, kw, special);
      const size_t at = s.find("Reasoning effort is set to ");
      std::printf("effort %-6s ok: %s\n", e, at == std::string::npos ? "(no effort line)" : s.substr(at, s.find('.', at) - at).c_str());
      if (std::string(e) == "medium") ++bad;
    } catch (const std::exception& x) {
      std::printf("effort %-6s refused: %s\n", e, x.what());
      if (std::string(e) != "medium") ++bad;
    }
  }
  std::printf("qwen4_tok_check: %s\n", bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}
