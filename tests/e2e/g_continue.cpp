// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// continue_final_message and Anthropic prefill on real models: a continued
// assistant message gives the rest of the reply the model writes without it.
#include "harness.h"

using namespace e2e;

namespace {

Value nothink() { return obj({{"enable_thinking", Value(false)}}); }

Value tokens_of(const Server& s, const Value& body) {
  const Reply r = s.post("/v1/tokenize", body);
  return r.status == 200 && r.json.get("tokens") ? *r.json.get("tokens") : Value();
}

Value text_tokens(const Server& s, const std::string& t) {
  return tokens_of(s, obj({{"text", Value(t)}, {"parse_special", Value(false)}}));
}

Value concat(const Value& a, const Value& b) {
  Value c = Value::array();
  if (a.is_array())
    for (const auto& x : a.as_array()) c.push_back(x);
  if (b.is_array())
    for (const auto& x : b.as_array()) c.push_back(x);
  return c;
}

}  // namespace

// continue --model M [--model M ...]
E2E_GROUP("continue", "continue_final_message, add_generation_prompt false and /v1/messages prefill on each --model") {
  Results res;
  const std::string out = out_dir(args);
  const std::vector<std::pair<std::string, std::string>> asks = {
      {"count", plain_chat()[0].second}, {"prose", "Write two sentences about the history of Seville."}};
  for (const auto& m : args.all("model")) {
    const std::string tag = model_tag(m);
    Server s(bin(args), serve_args(m), out + "/serve-" + tag + ".log");
    if (!res.check(tag + ": serve ready", s.start(), s.error)) continue;
    for (const auto& [qn, q] : asks) {
      const std::string id = tag + "/" + qn;
      const Value u = arr({msg("user", q)});
      const std::string R = chat_text(chat(s, u));
      if (!res.check(id + " F0 plain reply", !R.empty())) continue;
      // the message: R's first third, cut where its tokens are cut
      const Value ids = text_tokens(s, R);
      const size_t k = std::max<size_t>(1, ids.size() / 3);
      Value head = Value::array(), rest = Value::array();
      for (size_t i = 0; i < ids.size(); ++i) (i < k ? head : rest).push_back(ids[i]);
      std::string P = s.post("/v1/detokenize", obj({{"tokens", head}})).json.get_string("text", "");
      const std::string Q = s.post("/v1/detokenize", obj({{"tokens", rest}})).json.get_string("text", "");
      if (P.empty() || P + Q != R) {
        res.info(id + " cut", "the token cut does not split the text cleanly; cutting by characters");
        P = R.substr(0, R.size() / 3);
      }
      const Value msgs = arr({msg("user", q), msg("assistant", P)});
      const Value cont = obj({{"continue_final_message", Value(true)}, {"add_generation_prompt", Value(false)}});
      Value tb = obj({{"messages", msgs}, {"chat_template_kwargs", nothink()}, {"continue_final_message", Value(true)},
                      {"add_generation_prompt", Value(false)}});
      const Value g = tokens_of(s, obj({{"messages", u}, {"chat_template_kwargs", nothink()}}));
      const Value c = tokens_of(s, tb);
      res.check(id + " F1 tokenize: continued prompt = generation prompt + the message's tokens",
                c.is_array() && json::dump(c) == json::dump(concat(g, text_tokens(s, P))),
                std::to_string(g.size()) + " + text = " + std::to_string(c.size()));
      const Reply r2 = chat(s, msgs, 200, &cont);
      const std::string R2 = chat_text(r2);
      res.check(id + " F2 continue_final_message: message + continuation = the uncut reply", r2.status == 200 && P + R2 == R,
                short_text(R2, 120));
      const Value agp = obj({{"add_generation_prompt", Value(false)}});
      res.check(id + " F3 add_generation_prompt false alone continues the same", chat_text(chat(s, msgs, 200, &agp)) == R2);
      const Value cst = obj({{"continue_final_message", Value(true)}, {"add_generation_prompt", Value(false)}, {"stream", Value(true)}});
      const Reply r4 = chat(s, msgs, 200, &cst);
      res.check(id + " F4 streamed continuation = the same text", r4.status == 200 && stream_text(r4) == R2, short_text(stream_text(r4), 120));
      const Reply r5 = s.post("/v1/messages", obj({{"model", Value("x")}, {"max_tokens", Value(200)}, {"temperature", Value(0)}, {"messages", msgs}}));
      res.check(id + " F5 /v1/messages assistant prefill continues the same", r5.status == 200 && messages_text(r5) == R2,
                short_text(messages_text(r5), 120));
      res.check(id + " F6 add_generation_prompt false after a user message: ignored, the plain reply", chat_text(chat(s, u, 200, &agp)) == R);
    }
    const Value u = arr({msg("user", plain_chat()[0].second)});
    auto with = [&](const Value& m2, Value extra) { return chat(s, m2, 8, &extra).status; };
    const Value cfm = obj({{"continue_final_message", Value(true)}});
    std::map<std::string, int> st;
    st["last message user"] = with(u, cfm);
    st["json_object"] = with(arr({msg("user", "x"), msg("assistant", "{\"a\": ")}),
                             obj({{"continue_final_message", Value(true)}, {"response_format", obj({{"type", Value("json_object")}})}}));
    st["whitespace only"] = with(arr({msg("user", "x"), msg("assistant", "   ")}), cfm);
    st["with add_generation_prompt true"] =
        with(arr({msg("user", "x"), msg("assistant", "1, 2")}), obj({{"continue_final_message", Value(true)}, {"add_generation_prompt", Value(true)}}));
    bool all400 = true;
    std::string d;
    for (const auto& [k, v] : st) {
      all400 = all400 && v == 400;
      d += k + " " + std::to_string(v) + "; ";
    }
    res.check(tag + " F7 refused with 400: last message user, json_object, whitespace only, add_generation_prompt true", all400, d);
    const Value me = arr({plain_chat()[0].second.empty() ? msg("user", "x") : msg("user", plain_chat()[0].second), msg("assistant", "end")});
    const Value ce = tokens_of(s, obj({{"messages", me}, {"chat_template_kwargs", nothink()}, {"continue_final_message", Value(true)},
                                      {"add_generation_prompt", Value(false)}}));
    const Value ge = tokens_of(s, obj({{"messages", u}, {"chat_template_kwargs", nothink()}}));
    res.check(tag + " F8 a text the closing also holds ('end' in <|im_end|>) is cut right after it",
              ce.is_array() && json::dump(ce) == json::dump(concat(ge, text_tokens(s, "end"))));
    write_file(out + "/plain-" + tag + ".json", json::dump(obj({{tag, plain_set(s)}})) + "\n");
  }
  return res.finish(out);
}
