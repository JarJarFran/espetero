// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero


// llama-server's command line (llama_compat.h): the options it takes, --help, --version,
// --list-devices, and translate() to an espetero serve command line. No engine here, so
// tests/llama_compat_test.cpp links it alone.

#include <sys/stat.h>
#include <sys/sysctl.h>

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "../util/json.h"
#include "llama_compat.h"
#include "version.h"

namespace espetero::llama_compat {

namespace {

std::atomic<bool> g_enabled{false};

// ---------------------------------------------------------------- command line
// llama-server options and what Espetero does with them. A mapped option
// becomes the espetero serve option `to` ("" with a value: handled in
// translate()); the others are accepted and ignored (Espetero sizes
// offload, batches, threads, the KV cache and flash attention itself).
struct Opt {
  std::vector<const char*> names;
  bool value;      // takes a value
  const char* to;  // espetero option, "" = special, nullptr = ignored
};

const std::vector<Opt>& options() {
  static const std::vector<Opt> v = {
      // mapped
      {{"-m", "--model"}, true, "model"},
      {{"--port"}, true, "port"},
      {{"--host"}, true, "host"},
      {{"-c", "--ctx-size"}, true, ""},
      {{"-np", "--parallel"}, true, "users"},
      {{"--mmproj"}, true, "mmproj"},
      {{"--no-mmproj"}, false, ""},
      {{"-a", "--alias"}, true, "name"},
      {{"--api-key"}, true, ""},
      {{"--api-key-file"}, true, ""},
      {{"-md", "--model-draft"}, true, ""},
      {{"--draft-max", "--draft", "--draft-n", "--spec-draft-n-max"}, true, "draft"},
      {{"--spec-type"}, true, ""},
      {{"--spec-default"}, false, ""},
      {{"--offline"}, false, "offline"},
      {{"-v", "--verbose"}, false, "verbose"},
      {{"--no-webui"}, false, "no-webui"},
      {{"-n", "--n-predict", "--predict"}, true, ""},
      {{"--reasoning-budget"}, true, ""},
      {{"--reasoning-budget-message"}, true, "reasoning-budget-message"},
      {{"--pooling"}, true, ""},
      {{"--temp", "--temperature"}, true, "temperature"},
      {{"--top-k"}, true, "top-k"},
      {{"--top-p"}, true, "top-p"},
      {{"--min-p"}, true, "min-p"},
      {{"--lora"}, true, ""},
      // accepted, nothing to do
      {{"-ngl", "--gpu-layers", "--n-gpu-layers"}, true, nullptr},
      {{"-fa", "--flash-attn"}, true, nullptr},
      {{"-b", "--batch-size"}, true, nullptr},
      {{"-ub", "--ubatch-size"}, true, nullptr},
      {{"-t", "--threads"}, true, nullptr},
      {{"-tb", "--threads-batch"}, true, nullptr},
      {{"-ctk", "--cache-type-k"}, true, nullptr},
      {{"-ctv", "--cache-type-v"}, true, nullptr},
      {{"--fit"}, true, nullptr},
      {{"--fit-ctx"}, true, nullptr},
      {{"--fit-target"}, true, nullptr},
      {{"--n-cpu-moe", "-ncmoe"}, true, nullptr},
      {{"-sm", "--split-mode"}, true, nullptr},
      {{"-ts", "--tensor-split"}, true, nullptr},
      {{"-mg", "--main-gpu"}, true, nullptr},
      {{"--ctx-checkpoints", "--swa-checkpoints"}, true, nullptr},
      {{"--cache-ram", "-cram"}, true, nullptr},
      {{"--slot-save-path"}, true, nullptr},
      {{"--chat-template"}, true, nullptr},
      {{"--chat-template-file"}, true, nullptr},
      {{"--chat-template-kwargs"}, true, ""},
      {{"-rea", "--reasoning"}, true, ""},
      {{"--reasoning-format"}, true, nullptr},
      {{"--spec-draft-device", "-devd", "--device-draft"}, true, nullptr},
      {{"-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl"}, true, nullptr},
      {{"--draft-min", "--draft-p-min"}, true, nullptr},
      {{"-to", "--timeout"}, true, nullptr},
      {{"--threads-http"}, true, nullptr},
      {{"-s", "--seed"}, true, nullptr},
      {{"--repeat-penalty"}, true, nullptr},
      {{"--keep"}, true, nullptr},
      {{"--load-mode"}, true, nullptr},
      {{"--video-fps"}, true, nullptr},
      {{"--video-ffmpeg-dir"}, true, nullptr},
      {{"--log-file"}, true, nullptr},
      {{"--log-verbosity", "-lv", "--verbosity"}, true, nullptr},
      {{"--metrics"}, false, nullptr},
      {{"--jinja"}, false, nullptr},
      {{"--no-jinja"}, false, nullptr},
      {{"--no-context-shift"}, false, nullptr},
      {{"--context-shift"}, false, nullptr},
      {{"--embedding", "--embeddings"}, false, nullptr},
      {{"--rerank", "--reranking"}, false, nullptr},
      {{"--kv-unified", "-kvu"}, false, nullptr},
      {{"--no-kv-unified"}, false, nullptr},
      {{"-cb", "--cont-batching"}, false, nullptr},
      {{"--mlock"}, false, nullptr},
      {{"--no-mmap"}, false, nullptr},
      {{"--no-mmproj-offload"}, false, nullptr},
      {{"--no-mmproj-auto"}, false, nullptr},
      {{"--no-warmup"}, false, nullptr},
      {{"--no-cache-prompt"}, false, nullptr},
      {{"--log-disable"}, false, nullptr},
      {{"--log-colors"}, true, nullptr},
      {{"--log-prefix", "--log-timestamps"}, false, nullptr},
      // Atomic Chat's llama-server command line (atomic-chat-core's args.ts) beyond the above
      {{"--reasoning-preserve"}, false, nullptr},
      {{"--no-reasoning-preserve"}, false, nullptr},
      {{"-nocb", "--no-cont-batching"}, false, nullptr},
      {{"-cmoe", "--cpu-moe"}, false, nullptr},
      {{"-nkvo", "--no-kv-offload"}, false, nullptr},
      {{"-ot", "--override-tensor"}, true, nullptr},
      {{"-dev", "--device"}, true, nullptr},
      {{"-dt", "--defrag-thold"}, true, nullptr},
      {{"--rope-scaling"}, true, nullptr},
      {{"--rope-scale"}, true, nullptr},
      {{"--rope-freq-base"}, true, nullptr},
      {{"--rope-freq-scale"}, true, nullptr},
  };
  return v;
}

const Opt* find(const std::string& name) {
  for (const Opt& o : options())
    for (const char* n : o.names)
      if (name == n) return &o;
  return nullptr;
}

bool numeric(const char* s) {
  if (!s || !*s) return false;
  char* end = nullptr;
  std::strtod(s, &end);
  return end && *end == '\0';
}

std::string first_line(const std::string& path) {
  std::ifstream f(path);
  std::string s;
  std::getline(f, s);
  while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

bool contains_ci(std::string s, const std::string& what) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s.find(what) != std::string::npos;
}

void print_help() {
  // llama-server's --help layout (a flag line starts in column 0, its value
  // after one space): front ends read which options this server takes from it.
  std::printf(
      "espetero %s as llama-server: llama.cpp's server options and endpoints over Espetero's Metal engine\n"
      "(MLX directories and GGUF files, split ones included). Options not listed here are accepted and ignored\n"
      "where llama-server would tune what Espetero sizes itself (offload, batches, threads, KV types).\n\n"
      "----- common params -----\n\n"
      "-h,    --help, --usage                     print usage and exit\n"
      "--version                                  show version and build info\n"
      "-m,    --model FNAME                       model path: a .gguf file (any part of a split one) or an MLX\n"
      "                                           directory; a Hugging Face repo id is downloaded first\n"
      "-c,    --ctx-size N                        size of the prompt context (default: 0, 0 = Espetero's default)\n"
      "-np,   --parallel N                        number of server slots (default: Espetero's preset)\n"
      "-fa,   --flash-attn [on|off|auto]          accepted; Espetero's attention is always fused\n"
      "-ngl,  --gpu-layers, --n-gpu-layers N      accepted; every layer runs on the GPU\n"
      "-b,    --batch-size N                      accepted; Espetero sizes its prefill chunks\n"
      "-ub,   --ubatch-size N                     accepted; Espetero sizes its prefill chunks\n"
      "-t,    --threads N                         accepted\n"
      "--mmproj FILE                              path to a multimodal projector file\n"
      "--no-mmproj                                explicitly disable the multimodal projector\n"
      "-md,   --model-draft FNAME                 an MTP head (GGUF) for speculative decoding\n"
      "--spec-type [none,draft-mtp]               speculative decoding: draft-mtp drafts with the model's MTP head\n"
      "                                           (its own, one beside the file, or -md), while drafts pay (default: none)\n"
      "--spec-draft-n-max, --draft-max N          MTP drafts per decode pass (default: 5)\n"
      "--list-devices                             print the GPU and exit\n"
      "-n,    --n-predict, --predict N            answer cap of requests that set no max_tokens (default: -1, the\n"
      "                                           context's room)\n"
      "--reasoning-budget N                       reasoning tokens before the reasoning block is closed for the reply\n"
      "                                           (default: -1, no budget; 0: no reasoning)\n"
      "--reasoning-budget-message MESSAGE         written before that close\n"
      "-rea,  --reasoning [on|off|auto]           thinking for requests that do not say (default: auto, on)\n"
      "--chat-template-kwargs STRING              read for enable_thinking (true / false) only\n"
      "--lora FNAME                               a LoRA adapter directory (PEFT or mlx_lm), merged at load\n"
      "--pooling {mean,last}                      embeddings pooling (default: last)\n"
      "--temp, --top-k, --top-p, --min-p N        sampling of requests that omit it (default: the model's\n"
      "                                           generation config, else OpenAI's)\n\n"
      "----- server params -----\n\n"
      "--host HOST                                ip address to listen (default: 127.0.0.1)\n"
      "--port PORT                                port to listen (default: 8080)\n"
      "-a,    --alias STRING                      model name reported by the API\n"
      "--api-key KEY                              API key to use for authentication\n"
      "--api-key-file FNAME                       path to file containing the API key\n"
      "--jinja                                    use the model's jinja chat template (always on)\n"
      "--no-context-shift                         accepted; context shift is never done\n"
      "--embedding, --embeddings                  accepted; /v1/embeddings is always served\n"
      "--no-webui                                 no chat page at /\n",
      kVersion);
}

// llama-server's --list-devices: the header, then one indented "ID: description" line per
// device. Espetero runs on the Mac's one GPU; the size is the unified memory.
void print_devices() {
  char chip[256] = "Apple GPU";
  size_t n = sizeof chip;
  if (::sysctlbyname("machdep.cpu.brand_string", chip, &n, nullptr, 0) != 0) std::snprintf(chip, sizeof chip, "Apple GPU");
  uint64_t mem = 0;
  n = sizeof mem;
  ::sysctlbyname("hw.memsize", &mem, &n, nullptr, 0);
  std::printf("Available devices:\n  MTL0: %s (%llu MiB unified memory)\n", chip, (unsigned long long)(mem >> 20));
}

}  // namespace

bool wanted(int argc, char** argv) {
  if (argc > 0 && argv[0]) {
    const char* base = std::strrchr(argv[0], '/');
    base = base ? base + 1 : argv[0];
    if (std::strcmp(base, "llama-server") == 0) return true;
  }
  return argc > 1 && std::strcmp(argv[1], "llama-server") == 0;
}

bool enabled() { return g_enabled.load(); }

Translated translate(int argc, char** argv) {
  Translated t;
  int i = 1;
  if (argc > 1 && std::strcmp(argv[1], "llama-server") == 0) i = 2;
  t.argv = {"espetero", "serve"};
  std::set<std::string> given;
  auto add = [&](const std::string& k, const std::string& v) {
    t.argv.push_back("--" + k);
    if (!v.empty()) t.argv.push_back(v);
    given.insert(k);
  };
  std::string api_key;
  std::string thinking;     // on / off from --reasoning or --chat-template-kwargs; empty: not said
  bool budget_off = false;  // --reasoning-budget 0
  // Speculative decoding as llama-server takes it: none unless asked. --spec-type with an MTP
  // type (draft-mtp, mtp), an MTP head given with -md, or --spec-default (llama-server's
  // default drafting; what Unsloth Studio sends under Auto when it sees no MTP head baked into
  // the file): Espetero's MTP drafts while they pay, with the head it finds; other types
  // (ngram-*): prompt-lookup drafts only; no option or --spec-type none (Studio's Off): off.
  enum class Spec { Off, Mtp, Lookup } spec = Spec::Off;
  for (; i < argc; ++i) {
    std::string a = argv[i], val;
    bool has_eq = false;
    if (a.rfind("--", 0) == 0) {
      const size_t eq = a.find('=');
      if (eq != std::string::npos) {
        val = a.substr(eq + 1);
        a = a.substr(0, eq);
        has_eq = true;
      }
    }
    if (a == "-h" || a == "--help" || a == "--usage") {
      print_help();
      t.exit_now = true;
      return t;
    }
    if (a == "--version") {
      // A build number of 1 reads as "unknown" (current) to front ends that gate on llama.cpp builds.
      std::printf("version: 1 (espetero-%s)\nbuilt with Espetero %s for arm64-apple-darwin (Metal)\n", kVersion, kVersion);
      t.exit_now = true;
      return t;
    }
    if (a == "--list-devices") {
      print_devices();
      t.exit_now = true;
      return t;
    }
    const Opt* o = find(a);
    if (!o) {
      // Unknown: accepted with a warning, as is its value when one follows.
      const bool takes = !has_eq && i + 1 < argc && (argv[i + 1][0] != '-' || numeric(argv[i + 1]));
      std::fprintf(stderr, "[espetero] llama-server option %s%s%s: not used by Espetero, ignored\n", a.c_str(),
                   takes || has_eq ? " " : "", takes ? argv[i + 1] : val.c_str());
      if (takes) ++i;
      continue;
    }
    if (o->value && !has_eq) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", a.c_str());
        t.exit_now = true;
        t.code = 1;
        return t;
      }
      val = argv[++i];
    }
    if (!o->to) continue;
    const std::string to = o->to;
    if (!to.empty()) {
      add(to, o->value ? val : "");
      continue;
    }
    const std::string n = o->names.back();
    if (n == "--ctx-size") {
      // llama.cpp's --ctx-size is the KV of all its slots together (-kvu: shared, each may fill it; without:
      // split); Espetero gives each conversation that context and the pool that many tokens (decision 266).
      if (std::atoll(val.c_str()) > 0) add("context", val), add("kv-tokens", val);
    } else if (n == "--no-mmproj") {
      add("mmproj", "none");
    } else if (n == "--api-key") {
      api_key = val;
    } else if (n == "--api-key-file") {
      api_key = first_line(val);
      if (api_key.empty()) {
        std::fprintf(stderr, "error: --api-key-file %s: no key in the file\n", val.c_str());
        t.exit_now = true;
        t.code = 1;
        return t;
      }
    } else if (n == "--model-draft") {
      // Espetero drafts with MTP heads: a GGUF MTP head is one; other draft models are not used.
      if (contains_ci(val, "mtp")) add("mtp", val), spec = Spec::Mtp;
      else std::fprintf(stderr, "[espetero] --model-draft %s: Espetero drafts with MTP heads only, ignored\n", val.c_str());
    } else if (n == "--spec-type") {
      given.insert("spec-type");
      if (contains_ci(val, "mtp")) spec = Spec::Mtp;
      else if (contains_ci(val, "ngram") && spec == Spec::Off) spec = Spec::Lookup;
      else if (!contains_ci(val, "ngram") && !contains_ci(val, "none"))
        std::fprintf(stderr, "[espetero] --spec-type %s: Espetero drafts with MTP heads (draft-mtp) or prompt lookup (ngram), ignored\n",
                     val.c_str());
    }
    else if (n == "--spec-default" && spec == Spec::Off) spec = Spec::Mtp;
    else if (n == "--predict") {
      // llama-server's answer cap for requests that set none; -1 / -2 (or 0): the context's room.
      const long long v = std::atoll(val.c_str());
      add("max-tokens", v > 0 ? std::to_string(v) : std::string("-1"));
    } else if (n == "--reasoning-budget") {
      const long long v = std::atoll(val.c_str());
      if (v >= 0) add("reasoning-budget", std::to_string(v));
      if (v == 0) budget_off = true;
    } else if (n == "--reasoning") {
      // llama-server's on / off / auto (auto: on where the template can think, as enable_thinking is then passed).
      if (val == "on" || val == "off") thinking = val;
      else if (val != "auto") std::fprintf(stderr, "[espetero] --reasoning %s: on, off or auto; ignored\n", val.c_str());
    } else if (n == "--chat-template-kwargs") {
      // Read for enable_thinking only; the other keys are not passed to the template.
      json::Value kw;
      try {
        kw = json::parse(val);
      } catch (...) {
      }
      const json::Value* et = kw.is_object() ? kw.get("enable_thinking") : nullptr;
      if (et && et->is_bool()) thinking = et->as_bool() ? "on" : "off";
      if (!kw.is_object() || kw.size() > (et ? 1u : 0u))
        std::fprintf(stderr, "[espetero] --chat-template-kwargs %s: only enable_thinking is read\n", val.c_str());
    } else if (n == "--pooling") {
      if (val == "mean" || val == "last") add("embedding-pooling", val);
      else std::fprintf(stderr, "[espetero] --pooling %s: Espetero pools mean or last, ignored\n", val.c_str());
    } else if (n == "--lora") {
      // Espetero merges PEFT / mlx_lm adapter directories at load; llama.cpp's GGUF adapters are not read.
      struct stat st;
      if (::stat(val.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) add("lora", val);
      else std::fprintf(stderr, "[espetero] --lora %s: Espetero takes a LoRA adapter directory (PEFT, mlx_lm), not a GGUF adapter; ignored\n", val.c_str());
    }
  }
  // llama-server's environment variables, where the command line gave nothing.
  auto env = [](const char* k) -> std::string {
    const char* v = std::getenv(k);
    return v ? v : "";
  };
  if (!given.count("model") && !env("LLAMA_ARG_MODEL").empty()) add("model", env("LLAMA_ARG_MODEL"));
  if (!given.count("port") && !env("LLAMA_ARG_PORT").empty()) add("port", env("LLAMA_ARG_PORT"));
  if (!given.count("host") && !env("LLAMA_ARG_HOST").empty()) add("host", env("LLAMA_ARG_HOST"));
  if (!given.count("context") && std::atoll(env("LLAMA_ARG_CTX_SIZE").c_str()) > 0)
    add("context", env("LLAMA_ARG_CTX_SIZE")), add("kv-tokens", env("LLAMA_ARG_CTX_SIZE"));
  if (!given.count("users") && !env("LLAMA_ARG_N_PARALLEL").empty()) add("users", env("LLAMA_ARG_N_PARALLEL"));
  if (!given.count("mmproj") && !env("LLAMA_ARG_MMPROJ").empty()) add("mmproj", env("LLAMA_ARG_MMPROJ"));
  if (!given.count("spec-type") && spec == Spec::Off) {
    const std::string st = env("LLAMA_ARG_SPEC_TYPE");
    if (contains_ci(st, "mtp")) spec = Spec::Mtp;
    else if (contains_ci(st, "ngram")) spec = Spec::Lookup;
  }
  if (!given.count("max-tokens") && std::atoll(env("LLAMA_ARG_N_PREDICT").c_str()) > 0) add("max-tokens", env("LLAMA_ARG_N_PREDICT"));
  // No -n: llama-server's answer cap is none (until the end of the turn or the context).
  if (!given.count("max-tokens")) add("max-tokens", "-1");
  // llama-server passes enable_thinking to the chat template, true unless turned off (--reasoning off,
  // enable_thinking false in --chat-template-kwargs, or --reasoning-budget 0): the same default here.
  add("thinking", !thinking.empty() ? thinking : budget_off ? "off" : "on");
  if (spec == Spec::Off) add("speculation", "off");
  else if (spec == Spec::Lookup && !given.count("draft")) add("draft", "0");
  if (api_key.empty()) api_key = env("LLAMA_API_KEY");
  // The key reaches serve through the environment, out of the process list.
  if (!api_key.empty()) ::setenv("ESPETERO_API_KEY", api_key.c_str(), 1);
  if (!given.count("model")) {
    std::fprintf(stderr, "error: llama-server needs a model: -m FNAME\n");
    t.exit_now = true;
    t.code = 1;
    return t;
  }
  g_enabled = true;
  return t;
}

}  // namespace espetero::llama_compat
