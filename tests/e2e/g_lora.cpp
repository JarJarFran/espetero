// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero quantize --lora on a real adapter: recorded in eq_format, seen by
// the calibration forward, kept through quantization, closer to its own
// 16-bit model, hashed by its weights, refused where it cannot apply.
#include "harness.h"

using namespace e2e;

namespace {

std::vector<std::string> prompts() {
  std::vector<std::string> p = plain_prompts();
  for (const char* x : {"Summarize: The patient was admitted with fever and a cough; tests showed pneumonia, treated with antibiotics.",
                        "The immune system protects the body by", "Q: What is 17 times 23?\nA:", "Once upon a time in Seville,"})
    p.push_back(x);
  return p;
}

std::vector<Completion> completions(const Server& s, const std::vector<std::string>& ps) {
  std::vector<Completion> v;
  for (const auto& p : ps) v.push_back(complete(s, p, 48));
  return v;
}

Value lora_of(const std::string& dir) {
  const Value c = json_file(dir + "/config.json");
  const Value* eq = c.get("eq_format");
  const Value* l = eq ? eq->get("lora") : nullptr;
  return l ? *l : Value();
}

}  // namespace

// lora --model BF16_DIR [--adapter PEFT_DIR] [--light] [--tmp DIR]
//   --light: --calib none and only the EQ checkpoints served (a Mac whose memory guard stops a 16-bit forward)
E2E_GROUP("lora", "quantize --model BF16 --lora PEFT on a real adapter: eq_format.lora, captures, EQ vs 16-bit, the hash, refusals") {
  Results res;
  const std::string out = out_dir(args), T = tmp_dir(args), B = bin(args), m = args.need("model");
  // the real Unsloth adapter (r 64, rsLoRA): --adapter, else its Hugging Face snapshot's lora_adapter/
  std::string AD = args.get("adapter", "");
  if (AD.empty()) {
    AD = hf_snapshot(hf_cache(), "stratosphere/qwen3.5-0.8b-slips-immune-summarization");
    if (!AD.empty() && exists(AD + "/lora_adapter/adapter_model.safetensors")) AD += "/lora_adapter";
  }
  const bool light = args.has("light");
  if (!res.check("the adapter is here (--adapter DIR)", !AD.empty() && exists(AD + "/adapter_model.safetensors"), AD)) return res.finish(out);
  const std::vector<std::string> P{"--preset", "eqd4m"};
  std::vector<std::string> calq{"--calib", "none"};
  if (!light) {
    const std::string text = T + "/calib_a.txt";
    std::string docs;
    auto names = list_dir("docs");
    std::sort(names.begin(), names.end());
    for (const auto& n : names)
      if (ends_with(n, ".md")) docs += (docs.empty() ? "" : "\n\n") + read_file("docs/" + n);
    size_t cut = std::min<size_t>(docs.size(), 200000);
    while (cut > 0 && cut < docs.size() && (static_cast<unsigned char>(docs[cut]) & 0xC0) == 0x80) --cut;
    write_file(text, docs.substr(0, cut));
    calq = {"--calib-data", "file:" + text, "--calib-tokens", "32768", "--ctx", "2048", "--hessian-max", "2048", "--hessian-pack", "1024"};
  }
  auto cat = [](std::vector<std::vector<std::string>> parts) {
    std::vector<std::string> v;
    for (auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
  };
  const int rl = quantize(B, out, "lq", cat({{"--model", m, "--lora", AD}, P, calq, {"--out", T + "/lq"}})).first;
  const Value lc = lora_of(T + "/lq");
  res.check("L1 quantize --lora: exit 0, eq_format.lora has the adapter's path and hash",
            rl == 0 && lc.is_object() && !lc.get_string("hash", "").empty() && !lc.get_string("path", "").empty(),
            (lc.is_object() ? json::dump(lc) : std::string("no eq_format.lora")) + " | " + tail(out + "/q-lq.log", 3));
  const int rb = quantize(B, out, "base", cat({{"--model", m}, P, calq, {"--out", T + "/base"}})).first;
  res.check("L1b the same without --lora: exit 0", rb == 0, tail(out + "/q-base.log", 3));
  const auto ps = prompts();
  if (rl == 0 && rb == 0) {
    const StDiff c = st_compare(T + "/lq", T + "/base");
    res.check("L3b the checkpoints differ (the merged matrices)", c.differ > 0, c.text());
    if (!light) {
      const StDiff cc = st_compare(T + "/lq.calib.safetensors", T + "/base.calib.safetensors");
      res.check("L2 the calibration forward saw the adapter: the two captures differ", cc.differ > 0, cc.text());
    }
    std::vector<std::pair<std::string, std::vector<std::string>>> runs = {{"eq_lora", {"--model", T + "/lq"}}, {"eq_base", {"--model", T + "/base"}}};
    if (!light) {
      runs.push_back({"bf16_lora", {"--model", m, "--lora", AD}});
      runs.push_back({"bf16_base", {"--model", m}});
    }
    std::map<std::string, std::vector<Completion>> got;
    Value dump = Value::object();
    for (const auto& [name, ma] : runs) {
      std::vector<std::string> sa = serve_args(ma[1]);
      sa.insert(sa.end(), ma.begin() + 2, ma.end());
      Server s(B, sa, out + "/serve-" + name + ".log");
      if (!res.check("serve " + name, s.start(), s.error)) continue;
      got[name] = completions(s, ps);
      Value rows = Value::array();
      for (const auto& c2 : got[name]) rows.push_back(completion_json(c2));
      dump.set(name, rows);
    }
    write_file(out + "/completions.json", json::dump(dump) + "\n");
    if (got.count("eq_lora") && got.count("eq_base")) {
      int diff = 0;
      for (size_t i = 0; i < ps.size(); ++i) diff += got["eq_lora"][i].text != got["eq_base"][i].text;
      res.check("L3 the adapter survives quantization: EQ with and without it differ", diff > 0,
                std::to_string(diff) + "/" + std::to_string(ps.size()) + " replies differ");
    }
    if (got.size() == 4) {
      auto agree = [&](const std::string& x, const std::string& y) {
        size_t n = 0;
        for (size_t i = 0; i < ps.size(); ++i) n += prefix_agree(got[x][i], got[y][i]);
        return n;
      };
      const size_t ll = agree("eq_lora", "bf16_lora"), lb = agree("eq_lora", "bf16_base"), bb = agree("eq_base", "bf16_base"),
                   bl = agree("eq_base", "bf16_lora");
      res.check("L4 each EQ checkpoint is closer to its own 16-bit model (greedy tokens shared from the start, " + std::to_string(ps.size()) + " prompts)",
                ll > lb && bb > bl,
                "eq_lora~bf16_lora " + std::to_string(ll) + ", eq_lora~bf16_base " + std::to_string(lb) + ", eq_base~bf16_base " +
                    std::to_string(bb) + ", eq_base~bf16_lora " + std::to_string(bl));
    }
  }
  // L5: the hash covers the weights: a copy with one float changed (same sizes) gets another hash
  const std::string AD2 = T + "/adapter2";
  mkdirs(AD2);
  copy_file(AD + "/adapter_config.json", AD2 + "/adapter_config.json");
  std::string w = read_file(AD + "/adapter_model.safetensors");
  uint64_t n = 0;
  if (w.size() >= 8) std::memcpy(&n, w.data(), 8);
  const size_t at = 8 + n + 4 * 1000;
  if (at + 4 <= w.size()) {
    float x;
    std::memcpy(&x, w.data() + at, 4);
    x = x * 1.5f + 1e-3f;
    std::memcpy(w.data() + at, &x, 4);
  }
  write_file(AD2 + "/adapter_model.safetensors", w);
  const std::vector<std::string> sel{"--calib", "none", "--only", "*layers.0.mlp.down_proj*"};
  std::map<std::string, std::string> hs;
  for (const auto& [tag, ad] : std::vector<std::pair<std::string, std::string>>{{"h1", AD}, {"h1again", AD}, {"h2", AD2}}) {
    const int rc = quantize(B, out, "hash-" + tag, cat({{"--model", m, "--lora", ad}, P, sel, {"--out", T + "/" + tag}})).first;
    const Value l = lora_of(T + "/" + tag);
    hs[tag] = rc != 0 ? "rc " + std::to_string(rc) : l.is_object() ? l.get_string("hash", "") : "";
  }
  res.check("L5 adapter hash: the same adapter twice the same, one changed float another",
            !hs["h1"].empty() && hs["h1"] == hs["h1again"] && hs["h1"] != hs["h2"] && hs["h2"].rfind("rc", 0) != 0,
            "h1 " + hs["h1"] + ", again " + hs["h1again"] + ", changed " + hs["h2"]);
  // L6: refused before any work
  const std::string dora = T + "/dora";
  mkdirs(dora);
  Value dc = json_file(AD + "/adapter_config.json");
  if (dc.is_object()) dc.set("use_dora", Value(true));
  write_file(dora + "/adapter_config.json", json::dump(dc));
  if (!exists(dora + "/adapter_model.safetensors")) ::symlink((AD + "/adapter_model.safetensors").c_str(), (dora + "/adapter_model.safetensors").c_str());
  std::string d6;
  bool ok6 = true;
  std::vector<std::pair<std::string, std::vector<std::string>>> refuse = {{"dora", {"--model", m, "--lora", dora}}};
  const std::string mlx = args.get("mlx", hf_snapshot(hf_cache(), "mlx-community/Qwen3.5-0.8B-4bit"));
  if (!mlx.empty()) refuse.push_back({"mlx-source", {"--model", mlx, "--lora", AD}});
  for (const auto& [tag, a] : refuse) {
    const int rc = quantize(B, out, "refuse-" + tag, cat({a, P, {"--calib", "none", "--out", T + "/r-" + tag}})).first;
    const bool wrote = exists(T + "/r-" + tag + "/config.json");
    ok6 = ok6 && rc != 0 && !wrote;
    d6 += tag + ": rc " + std::to_string(rc) + (wrote ? " wrote a checkpoint" : "") + "; ";
  }
  res.check("L6 refused before any work: --lora with a DoRA adapter" + std::string(mlx.empty() ? "" : ", with an MLX source"), ok6, d6);
  return res.finish(out);
}
