// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The groups every build has: the plain replies (a build's reference for the
// next one), their comparison, the HTTP API's own consistency and quantize's
// determinism.
#include "harness.h"

using namespace e2e;

// plain --model M [--model M ...]: the plain request set of each model (greedy, undrafted) to OUT/plain.json.
E2E_GROUP("plain", "the plain replies of each --model, to OUT/plain.json (the reference of a build)") {
  Results res;
  const std::string out = out_dir(args);
  Value all = Value::object();
  for (const auto& m : args.all("model")) {
    const std::string tag = model_tag(m);
    Server s(bin(args), serve_args(m), out + "/serve-" + tag + ".log");
    if (!res.check(tag + ": serve ready", s.start(), s.error)) continue;
    Value p = plain_set(s);
    bool ok = true;
    each(*p.get("chat"), [&](const std::string&, const Value& v) { ok = ok && v.as_string().rfind("HTTP", 0) != 0; });
    each(*p.get("completions"), [&](const std::string&, const Value& v) { ok = ok && v.get_string("text", "").rfind("HTTP", 0) != 0; });
    res.check(tag + ": every plain request answered", ok, short_text(json::dump(*p.get("chat")), 300));
    all.set(tag, p);
  }
  write_file(out + "/plain.json", json::dump(all) + "\n");
  return res.finish(out);
}

// compare A.json B.json: two plain.json files (texts, tokens and logprobs), model by model.
E2E_GROUP("compare", "two plain.json files, model by model: every reply identical (texts, tokens, logprobs)") {
  Results res;
  if (args.pos.size() != 2) throw std::runtime_error("compare A.json B.json");
  const Value A = json::parse(read_file(args.pos[0])), B = json::parse(read_file(args.pos[1]));
  each(A, [&](const std::string& tag, const Value& a) {
    const Value* b = B.get(tag);
    if (!b) {
      res.info(tag, "not in " + args.pos[1]);
      return;
    }
    int n = 0, same = 0;
    std::string differ;
    for (const char* part : {"chat", "completions"}) {
      if (!a.get(part) || !b->get(part)) continue;
      each(*a.get(part), [&](const std::string& k, const Value& v) {
        const Value* w = b->get(part)->get(k);
        if (!w) return;
        ++n;
        if (json::dump(v) == json::dump(*w))
          ++same;
        else
          differ += std::string(differ.empty() ? "" : ", ") + part + ":" + k.substr(0, 24);
      });
    }
    res.check(tag + ": replies identical", n > 0 && same == n, std::to_string(same) + "/" + std::to_string(n) + (differ.empty() ? "" : "; differ: " + differ));
  });
  return res.finish(args.has("out") ? out_dir(args) : "");
}

// api --model M: the API agrees with itself (stream = non-stream, tokenize round trip, usage, refusals).
E2E_GROUP("api", "the HTTP API's consistency on --model: streams, tokenize, usage, /v1/messages, refusals") {
  Results res;
  const std::string out = out_dir(args), m = args.need("model");
  Server s(bin(args), serve_args(m), out + "/serve.log");
  if (!res.check("serve ready", s.start(), s.error)) return res.finish(out);
  res.check("A0 /health and /v1/models", s.get("/health").status == 200 && s.get("/v1/models").status == 200);
  const Value u = arr({msg("user", plain_chat()[0].second)});
  const Reply r1 = chat(s, u), r2 = chat(s, u);
  const std::string R = chat_text(r1);
  res.check("A1 greedy chat is deterministic", r1.status == 200 && !R.empty() && R == chat_text(r2), short_text(R, 120));
  const Value st = obj({{"stream", Value(true)}});
  const Reply rs = chat(s, u, 200, &st);
  res.check("A2 streamed chat = the non-streamed reply", rs.status == 200 && stream_text(rs) == R, short_text(stream_text(rs), 120));
  const Completion c = complete(s, plain_prompts()[0], 32);
  const Reply rcs = s.post("/v1/completions", obj({{"prompt", Value(plain_prompts()[0])}, {"max_tokens", Value(32)},
                                                    {"temperature", Value(0)}, {"stream", Value(true)}}));
  res.check("A3 streamed completion = the non-streamed text", c.status == 200 && rcs.status == 200 && stream_text(rcs, false) == c.text,
            short_text(c.text, 100));
  res.check("A4 completion logprobs: one token and one logprob per generated token, joined = the text",
            !c.tokens.empty() && c.tokens.size() == c.logprobs.size() &&
                [&] { std::string j; for (const auto& t : c.tokens) j += t; return j == c.text; }(),
            std::to_string(c.tokens.size()) + " tokens");
  const Reply tk = s.post("/v1/tokenize", obj({{"text", Value(R)}, {"parse_special", Value(false)}}));
  Reply dt;
  if (tk.status == 200) dt = s.post("/v1/detokenize", obj({{"tokens", *tk.json.get("tokens")}}));
  res.check("A5 tokenize then detokenize gives the text back", dt.status == 200 && dt.json.get_string("text", "") == R,
            std::to_string(tk.status) + "/" + std::to_string(dt.status));
  const Value* us = r1.is_json ? r1.json.get("usage") : nullptr;
  const Reply tm = s.post("/v1/tokenize", obj({{"messages", u}, {"chat_template_kwargs", obj({{"enable_thinking", Value(false)}})}}));
  res.check("A6 usage.prompt_tokens = the rendered prompt's token count", us && tm.status == 200 &&
                us->get_int("prompt_tokens", -1) == tm.json.get_int("count", -2),
            us ? json::dump(*us) : "no usage");
  const Reply am = s.post("/v1/messages", obj({{"model", Value("x")}, {"max_tokens", Value(200)}, {"temperature", Value(0)}, {"messages", u}}));
  res.check("A7 /v1/messages answers with text and a stop_reason", am.status == 200 && !messages_text(am).empty() &&
                !am.json.get_string("stop_reason", "").empty(),
            short_text(am.body, 160));
  std::map<std::string, int> bad;
  bad["malformed JSON"] = http(s.port(), "POST", "/v1/chat/completions", "{\"messages\": [").status;
  bad["no messages"] = s.post("/v1/chat/completions", obj({{"max_tokens", Value(8)}})).status;
  bad["max_tokens -1"] = chat(s, u, -1).status;
  bad["temperature -1"] = s.post("/v1/chat/completions", obj({{"messages", u}, {"temperature", Value(-1)}})).status;
  bad["unknown path"] = s.get("/v1/nothing-here").status;
  std::string bt;
  bool ok = true;
  for (const auto& [k, v] : bad) {
    bt += k + " " + std::to_string(v) + "; ";
    ok = ok && v >= 400 && v < 500;
  }
  res.check("A8 malformed and out-of-range requests get a 4xx", ok, bt);
  const Reply ok2 = chat(s, u);
  res.check("A9 the server still answers the same after the refusals", chat_text(ok2) == R);
  return res.finish(out);
}

// quant --model BF16_DIR [--tmp DIR] [--preset eqd4m]: two runs give the same checkpoint, it serves, --only is a subset.
E2E_GROUP("quant", "quantize --model BF16 twice (--calib none): bit-identical, servable, --only a subset of it") {
  Results res;
  const std::string out = out_dir(args), m = args.need("model"), T = tmp_dir(args), preset = args.get("preset", "eqd4m");
  res.info("tmp", T);
  const std::string B = bin(args);
  const int r1 = run({B, "quantize", "--model", m, "--preset", preset, "--calib", "none", "--out", T + "/q1"}, out + "/q1.log");
  const int r2 = run({B, "quantize", "--model", m, "--preset", preset, "--calib", "none", "--out", T + "/q2"}, out + "/q2.log");
  res.check("Q1 quantize --calib none: exit 0 twice", r1 == 0 && r2 == 0, tail(out + "/q1.log", 2));
  if (r1 == 0 && r2 == 0) {
    const StDiff d = st_compare(T + "/q1", T + "/q2");
    res.check("Q2 the two checkpoints are bit-identical", d.same(), d.text());
    const int r3 = run({B, "quantize", "--model", m, "--preset", preset, "--calib", "none", "--only", "*layers.3.*,*embed_tokens*",
                        "--out", T + "/only"}, out + "/only.log");
    const StDiff o = st_compare(T + "/only", T + "/q1", true);
    res.check("Q3 --only writes the same tensors as the whole run", r3 == 0 && o.same(), o.text());
    Server s(B, serve_args(T + "/q1"), out + "/serve-q1.log");
    if (res.check("Q4 the checkpoint serves", s.start(), s.error)) {
      const Value p = plain_set(s);
      write_file(out + "/plain-q1.json", json::dump(obj({{"q1", p}})) + "\n");
      res.check("Q5 it answers the plain requests", chat_text(chat(s, arr({msg("user", plain_chat()[0].second)}))).size() > 0);
    }
  }
  return res.finish(out);
}
