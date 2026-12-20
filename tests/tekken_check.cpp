// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Tokenizer::from_tekken against mistral_common (tests/tekken_check.py drives both and compares):
//
//   build/tekken_check DIR text  CASES.json   -> [[ids], ...]   each string encoded as plain text, no BOS
//   build/tekken_check DIR chat  CASES.json   -> [[ids], ...]   each {"messages", "tools"?, "reasoning_effort"?,
//                                                               "response_format"?} rendered with the tokenizer's
//                                                               chat template and encoded as chat.cpp does (the
//                                                               request's text plain, tool-call arguments parsed)
//
// DIR: a directory with tekken.json (a NemoChonk checkpoint). Errors of a case print as {"error": "..."}.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/tmpl/tmpl.h"
#include "../src/tok/tokenizer.h"
#include "../src/util/json.h"

using namespace espetero;

static std::string slurp(const char* path) {
  std::string s;
  if (FILE* f = std::fopen(path, "rb")) {
    char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    std::fclose(f);
  }
  return s;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s DIR text|chat CASES.json\n", argv[0]);
    return 2;
  }
  auto tok = Tokenizer::from_hf_dir(argv[1]);
  const std::string mode = argv[2];
  const json::Value cases = json::parse(slurp(argv[3]));
  std::shared_ptr<const tmpl::Template> t;
  if (mode == "chat") t = tmpl::Template::parse(tok->chat_template());
  json::Value out = json::Value::array();
  for (const json::Value& c : cases.as_array()) {
    try {
      std::vector<int32_t> ids;
      if (mode == "text") {
        ids = tok->encode(c.as_string(), false);
      } else {
        json::Value msgs = *c.get("messages");
        for (json::Value& m : msgs.as_array())  // chat.cpp: templates iterate arguments as a mapping
          if (json::Value* tc = m.get("tool_calls"); tc && tc->is_array())
            for (json::Value& call : tc->as_array())
              if (json::Value* fn = call.get("function"))
                if (json::Value* a = fn->get("arguments"); a && a->is_string()) try {
                    json::Value p = json::parse(a->as_string());
                    if (p.is_object()) *a = std::move(p);
                  } catch (...) {
                  }
        json::Value kwargs = json::Value::object();
        if (const json::Value* e = c.get("reasoning_effort"); e && e->is_string())
          kwargs.set("reasoning_effort", tmpl::effort_level(tok->chat_template(), e->as_string()));
        if (const json::Value* r = c.get("response_format"); r && r->is_object()) kwargs.set("response_format", *r);
        const json::Value* tools = c.get("tools");
        Tokenizer::Ranges plain;
        const std::string text = tmpl::apply_chat_template(*t, msgs, tools ? *tools : json::Value(), true, kwargs,
                                                           json::Value(), tmpl::RenderOptions(), &plain);
        ids = tok->encode(text, true, plain);
      }
      json::Value row = json::Value::array();
      for (int32_t id : ids) row.push_back(json::Value(id));
      out.push_back(std::move(row));
    } catch (const std::exception& e) {
      json::Value err = json::Value::object();
      err.set("error", std::string(e.what()));
      out.push_back(std::move(err));
    }
  }
  std::printf("%s\n", json::dump(out).c_str());
  return 0;
}
