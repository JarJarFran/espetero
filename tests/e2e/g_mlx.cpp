// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero serve --lora with an adapter as mlx_lm writes one: the same merged
// model as its PEFT twin, bit for bit; refusals before serving. The mlx_lm
// twin and the malformed adapters are written here from the PEFT adapter.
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

// The PEFT adapter in mlx_lm's form (lora_a = A^T [in, r], lora_b = B^T [r, out], scale = the PEFT scale) under `D`:
// mlx/, and the malformed mlx_dora/ (DoRA), mlx_alpha/ (alpha beside scale), mlx_loneb/ (a lora_b without its lora_a).
std::string write_mlx(const std::string& peft, const std::string& D, const std::string& repo, int layers) {
  const Value pc = json_file(peft + "/adapter_config.json");
  if (!pc.is_object()) return "no adapter_config.json";
  const double r = pc.get_double("r", 0), alpha = pc.get_double("lora_alpha", 0);
  const bool rs = pc.get_bool("use_rslora", false);
  const double scale = rs ? alpha / std::sqrt(r) : alpha / r;
  const auto T = st_index(peft + "/adapter_model.safetensors");
  std::map<std::string, NewTensor> mlx;
  std::set<std::string> keys;
  const std::string pre = "base_model.model.", lm = "model.language_model.";
  for (const auto& [k, a] : T) {
    const size_t at = k.find(".lora_A.");
    if (at == std::string::npos) continue;
    const std::string mod = k.substr(pre.size(), at - pre.size());  // model.language_model.layers.N.<path>
    std::string kb = k;
    kb.replace(at, 8, ".lora_B.");
    auto b = T.find(kb);
    if (b == T.end() || mod.rfind(lm, 0) != 0) return "unexpected tensor " + k;
    const std::string name = "language_model.model." + mod.substr(lm.size());
    mlx[name + ".lora_a"] = transpose_f32(a);
    mlx[name + ".lora_b"] = transpose_f32(b->second);
    size_t dots = 0, p = 0;
    for (; p < mod.size() && dots < 4; ++p) dots += mod[p] == '.';
    keys.insert(mod.substr(p));
  }
  if (mlx.empty()) return "no lora_A tensors";
  Value ks = Value::array();
  for (const auto& k : keys) ks.push_back(Value(k));
  auto cfg = [&](const std::string& type, bool with_alpha) {
    Value lp = obj({{"rank", Value(int64_t(r))}, {"scale", Value(scale)}, {"dropout", Value(0.0)}, {"keys", ks}});
    if (with_alpha) lp.set("alpha", Value(16));
    return json::dump(obj({{"fine_tune_type", Value(type)}, {"num_layers", Value(layers)}, {"model", Value(repo)}, {"lora_parameters", lp}}));
  };
  for (const auto& d : {"mlx", "mlx_dora", "mlx_alpha", "mlx_loneb"}) mkdirs(D + "/" + d);
  if (!st_write(D + "/mlx/adapters.safetensors", mlx)) return "cannot write " + D + "/mlx";
  write_file(D + "/mlx/adapter_config.json", cfg("lora", false));
  write_file(D + "/mlx_dora/adapter_config.json", cfg("dora", false));
  write_file(D + "/mlx_alpha/adapter_config.json", cfg("lora", true));
  write_file(D + "/mlx_loneb/adapter_config.json", cfg("lora", false));
  for (const auto& d : {"mlx_dora", "mlx_alpha"})
    if (!exists(D + "/" + d + "/adapters.safetensors")) ::symlink("../mlx/adapters.safetensors", (D + "/" + d + "/adapters.safetensors").c_str());
  for (const auto& [k, t] : mlx)
    if (ends_with(k, ".lora_b")) {
      st_write(D + "/mlx_loneb/adapters.safetensors", {{k, t}});
      break;
    }
  char sc[32];
  std::snprintf(sc, sizeof sc, "%g", scale);
  return "ok: " + std::to_string(mlx.size() / 2) + " pairs, scale " + sc + ", " + std::to_string(keys.size()) + " keys";
}

}  // namespace

// mlx --model BF16_DIR [--adapter PEFT_DIR] [--mlx MLX_AFFINE_DIR] [--repo ID] [--layers N] [--tmp DIR]
E2E_GROUP("mlx", "serve --lora with an mlx_lm adapter = its PEFT twin bit for bit on --model; refusals (MLX base, DoRA, alpha, lone lora_b)") {
  Results res;
  const std::string out = out_dir(args), T = tmp_dir(args), B = bin(args), m = args.need("model");
  // the real Unsloth adapter (r 64, rsLoRA): --adapter, else its Hugging Face snapshot's lora_adapter/
  std::string AD = args.get("adapter", "");
  if (AD.empty()) {
    AD = hf_snapshot(hf_cache(), "stratosphere/qwen3.5-0.8b-slips-immune-summarization");
    if (!AD.empty() && exists(AD + "/lora_adapter/adapter_model.safetensors")) AD += "/lora_adapter";
  }
  if (!res.check("the PEFT adapter is here (--adapter DIR)", !AD.empty() && exists(AD + "/adapter_model.safetensors"), AD)) return res.finish(out);
  const std::string made = write_mlx(AD, T, args.get("repo", "Qwen/Qwen3.5-0.8B"), std::stoi(args.get("layers", "24")));
  if (!res.check("the mlx_lm twin written from the PEFT adapter", made.rfind("ok", 0) == 0, made)) return res.finish(out);
  const auto ps = prompts();
  std::map<std::string, std::vector<Completion>> got;
  Value dump = Value::object();
  for (const auto& [name, extra] : std::vector<std::pair<std::string, std::vector<std::string>>>{
           {"base", {}}, {"peft", {"--lora", AD}}, {"mlx", {"--lora", T + "/mlx"}}}) {
    Server s(B, serve_args(m, extra), out + "/serve-" + name + ".log");
    if (!res.check("serve " + name, s.start(), s.error)) continue;
    Value rows = Value::array();
    for (const auto& p : ps) {
      got[name].push_back(complete(s, p, 48));
      rows.push_back(completion_json(got[name].back()));
    }
    dump.set(name, rows);
    if (name == "base") write_file(out + "/plain-bf16.json", json::dump(obj({{model_tag(m), plain_set(s, false)}})) + "\n");
  }
  write_file(out + "/completions.json", json::dump(dump) + "\n");
  if (got.count("peft") && got.count("mlx")) {
    int same = 0;
    for (size_t i = 0; i < ps.size(); ++i) same += json::dump(completion_json(got["peft"][i])) == json::dump(completion_json(got["mlx"][i]));
    res.check("M1 mlx_lm adapter = its PEFT twin: identical greedy texts, tokens and logprobs (bit for bit) on " + std::to_string(ps.size()) + " prompts",
              same == int(ps.size()), std::to_string(same) + "/" + std::to_string(ps.size()) + " identical");
  }
  if (got.count("base") && got.count("mlx")) {
    int differ = 0;
    for (size_t i = 0; i < ps.size(); ++i) differ += got["base"][i].text != got["mlx"][i].text;
    res.check("M2 the adapter changes the model: base vs mlx_lm adapter differ", differ > 0,
              std::to_string(differ) + "/" + std::to_string(ps.size()) + " differ");
  }
  std::string lines;
  {
    const std::string log = read_file(out + "/serve-mlx.log");
    size_t a = 0;
    int n = 0;
    while (a < log.size() && n < 4) {
      size_t z = log.find('\n', a);
      if (z == std::string::npos) z = log.size();
      std::string ln = log.substr(a, z - a), low = ln;
      for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
      if (contains(low, "lora")) lines += (n++ ? " | " : "") + ln;
      a = z + 1;
    }
  }
  res.info("M3 load lines", lines);
  const std::string mlx4 = args.get("mlx", hf_snapshot(hf_cache(), "mlx-community/Qwen3.5-0.8B-4bit"));
  std::vector<std::tuple<std::string, std::string, std::string>> refuse = {
      {"DoRA config", m, T + "/mlx_dora"}, {"alpha beside scale", m, T + "/mlx_alpha"}, {"lora_b without lora_a", m, T + "/mlx_loneb"}};
  if (!mlx4.empty()) refuse.insert(refuse.begin(), {"MLX affine base", mlx4, T + "/mlx"});
  bool ok4 = true;
  std::string d4;
  for (const auto& [name, model, ad] : refuse) {
    std::string tag = name.substr(0, name.find(' '));
    for (char& c : tag) c = char(std::tolower(static_cast<unsigned char>(c)));
    Server s(B, serve_args(model, {"--lora", ad}), out + "/serve-refuse-" + tag + ".log", 240);
    const bool up = s.start();
    ok4 = ok4 && !up;
    d4 += name + ": " + (up ? std::string("ready (not refused)") : "refused: " + short_text(s.error, 160)) + "; ";
  }
  res.check("M4 refused before serving: " + std::string(mlx4.empty() ? "" : "an MLX affine base, ") + "DoRA, an alpha beside scale, a lone lora_b",
            ok4, d4);
  return res.finish(out);
}
