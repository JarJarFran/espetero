// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// logit_bias on a real model: bans, forced tokens, unbiased logprobs,
// refusals, the sampled path, penalties and the drafted path.
#include "harness.h"

using namespace e2e;

namespace {

// The id of a text that is one token, else -1.
int64_t one_token(const Server& s, const std::string& t) {
  const Reply r = s.post("/v1/tokenize", obj({{"text", Value(t)}, {"parse_special", Value(false)}}));
  const Value* v = r.json.get("tokens");
  return r.status == 200 && v && v->size() == 1 ? (*v)[0].as_int() : -1;
}

Value bias(std::initializer_list<std::pair<int64_t, double>> kv) {
  Value b = Value::object();
  for (const auto& [id, w] : kv) b.set(std::to_string(id), Value(w));
  return b;
}

const char* kRepeat =
    "Repeat the following text exactly, with nothing else: The 5 boxes held 15 apples, 25 pears and 35 plums; after 5 days "
    "45 of them were left, and on day 55 the 5 boxes held 65 plums. The 5 boxes held 15 apples, 25 pears and 35 plums.";

}  // namespace

// bias --model M
E2E_GROUP("bias", "logit_bias on --model: bans, forcing, unbiased logprobs, refusals, sampling, penalties, drafts") {
  Results res;
  const std::string out = out_dir(args), m = args.need("model");
  const Value u = arr({msg("user", plain_chat()[0].second)});
  const Value rep = arr({msg("user", kRepeat)});
  std::string R9;
  int64_t id5 = -1;
  {
    Server s(bin(args), serve_args(m), out + "/serve-off.log");
    if (!res.check("serve ready", s.start(), s.error)) return res.finish(out);
    write_file(out + "/plain.json", json::dump(obj({{model_tag(m), plain_set(s)}})) + "\n");
    const std::string R = chat_text(chat(s, u, 160));
    id5 = one_token(s, "5");
    const int64_t idp = one_token(s, " Paris"), idthe = one_token(s, " the");
    res.info("tokens", "'5' " + std::to_string(id5) + ", ' Paris' " + std::to_string(idp) + ", ' the' " + std::to_string(idthe) + "; R " + short_text(R, 100));
    if (!res.check("B0 a plain reply and one-token ids", !R.empty() && id5 >= 0 && idp >= 0 && idthe >= 0)) return res.finish(out);
    auto with = [&](const Value& msgs, Value extra, int max_tokens = 160) { return chat(s, msgs, max_tokens, &extra); };
    const Reply b0 = with(u, obj({{"logit_bias", Value::object()}})), bz = with(u, obj({{"logit_bias", bias({{idthe, 0.0}})}}));
    res.check("B1 an empty bias and a zero bias give the plain reply (the CPU readout chooses as the GPU path)",
              chat_text(b0) == R && chat_text(bz) == R, short_text(chat_text(bz), 100));
    const Reply b2 = with(u, obj({{"logit_bias", bias({{id5, -100.0}})}}));
    const std::string t2 = chat_text(b2);
    res.check("B2 -100 bans '5': no 5 in the reply, which differs from the plain one", b2.status == 200 && !contains(t2, "5") && t2 != R,
              short_text(t2, 160));
    const Reply b3 = with(u, obj({{"logit_bias", bias({{idp, 100.0}})}, {"logprobs", Value(true)}}), 6);
    std::string forced;
    for (int i = 0; i < 6; ++i) forced += " Paris";
    res.check("B3 +100 forces ' Paris' at every step", chat_text(b3) == forced, chat_text(b3));
    double lp0 = 0;
    if (const Value* ch = b3.json.get("choices"))
      if (const Value* lp = (*ch)[0].get("logprobs"))
        if (const Value* c = lp->get("content"); c && c->is_array() && c->size() > 0) lp0 = (*c)[0].get_double("logprob", 0);
    res.check("B4 the returned logprobs are the unbiased model's (the forced token far from 0)", lp0 < -1, std::to_string(lp0));
    const Completion pa = complete(s, "The capital of France is", 12);
    const Value ban = obj({{"logit_bias", bias({{idp, -100.0}})}});
    const Completion pb = complete(s, "The capital of France is", 12, &ban);
    res.check("B5 /v1/completions: banning ' Paris' removes it from a reply that had it",
              contains(pa.text, " Paris") && pb.status == 200 && !contains(pb.text, " Paris"), pa.text + " | " + pb.text);
    const Reply b6 = with(u, obj({{"logit_bias", bias({{id5, -100.0}})}, {"stream", Value(true)}}));
    res.check("B6 streamed with the ban = the non-streamed reply", stream_text(b6) == t2);
    std::map<std::string, int> st;
    st["id past the vocabulary"] = with(u, obj({{"logit_bias", bias({{999999999, 1.0}})}}), 4).status;
    Value bad_key = Value::object();
    bad_key.set("abc", Value(1));
    st["non-numeric key"] = with(u, obj({{"logit_bias", bad_key}}), 4).status;
    st["bias 101"] = with(u, obj({{"logit_bias", bias({{id5, 101.0}})}}), 4).status;
    Value many = Value::object();
    for (int i = 0; i < 301; ++i) many.set(std::to_string(i), Value(1));
    st["301 entries"] = with(u, obj({{"logit_bias", many}}), 4).status;
    bool ok7 = st["id past the vocabulary"] == 400;
    std::string d7;
    for (const auto& [k, v] : st) {
      ok7 = ok7 && (v == 400 || v == 422);
      d7 += k + " " + std::to_string(v) + "; ";
    }
    res.check("B7 refusals: an id past the vocabulary 400, a bad key, bias or count 400 or 422", ok7, d7);
    std::string bad8;
    for (int seed = 1; seed <= 5; ++seed) {
      const Reply r = with(u, obj({{"logit_bias", bias({{id5, -100.0}})}, {"temperature", Value(1.0)}, {"seed", Value(seed)}}), 120);
      if (r.status != 200 || contains(chat_text(r), "5")) bad8 += "seed " + std::to_string(seed) + " ";
    }
    res.check("B8 sampled (temperature 1, seeds 1-5): the ban holds", bad8.empty(), bad8);
    R9 = chat_text(with(rep, obj({{"logit_bias", bias({{id5, -100.0}})}}), 120));
    const Reply b10 = with(u, obj({{"logit_bias", bias({{id5, -100.0}})}, {"frequency_penalty", Value(0.5)}, {"presence_penalty", Value(0.3)}}));
    res.check("B10 the bias with frequency and presence penalties", b10.status == 200 && !contains(chat_text(b10), "5"),
              short_text(chat_text(b10), 100));
  }
  std::vector<std::string> sa = serve_args(m);
  sa.resize(sa.size() - 2);  // default speculation: prompt-lookup drafts
  Server s2(bin(args), sa, out + "/serve-default.log");
  if (res.check("serve ready (default speculation)", s2.start(), s2.error)) {
    Value extra = obj({{"logit_bias", bias({{id5, -100.0}})}});
    const std::string t9 = chat_text(chat(s2, rep, 120, &extra));
    res.check("B9 prompt-lookup drafts with the ban = the undrafted biased reply, no 5", !R9.empty() && t9 == R9 && !contains(t9, "5"),
              short_text(t9, 120));
  }
  return res.finish(out);
}
