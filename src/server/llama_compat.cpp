// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "llama_compat.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

#include "../engine/chat.h"
#include "../tok/tokenizer.h"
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
      {{"--offline"}, false, "offline"},
      {{"-v", "--verbose"}, false, "verbose"},
      {{"--no-webui"}, false, "no-webui"},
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
      {{"--chat-template-kwargs"}, true, nullptr},
      {{"--reasoning"}, true, nullptr},
      {{"--reasoning-format"}, true, nullptr},
      {{"--reasoning-budget"}, true, nullptr},
      {{"--reasoning-budget-message"}, true, nullptr},
      {{"--spec-type"}, true, nullptr},
      {{"--spec-draft-device", "-devd", "--device-draft"}, true, nullptr},
      {{"-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl"}, true, nullptr},
      {{"--draft-min", "--draft-p-min"}, true, nullptr},
      {{"-to", "--timeout"}, true, nullptr},
      {{"--threads-http"}, true, nullptr},
      {{"-s", "--seed"}, true, nullptr},
      {{"--temp"}, true, nullptr},
      {{"--top-k"}, true, nullptr},
      {{"--top-p"}, true, nullptr},
      {{"--min-p"}, true, nullptr},
      {{"--repeat-penalty"}, true, nullptr},
      {{"-n", "--n-predict", "--predict"}, true, nullptr},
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
      "-md,   --model-draft FNAME                 an MTP head (GGUF) for speculative decoding\n\n"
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

namespace {
std::atomic<bool> g_ready{false};
}

void set_ready(bool ready) { g_ready = ready; }

void install_health(http::Server& server) {
  server.route_keyless("GET", "/health", [](const http::Request&, http::Response& res) {
    json::Value o = json::Value::object();
    if (!g_ready.load()) {
      json::Value e = json::Value::object();
      e.set("code", 503);
      e.set("message", "Loading model");
      e.set("type", "unavailable_error");
      o.set("error", std::move(e));
      res.send_json(503, o);
      return;
    }
    o.set("status", "ok");
    res.send_json(200, o);
  });
}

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
      if (std::atoll(val.c_str()) > 0) add("context", val);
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
      if (contains_ci(val, "mtp")) add("mtp", val);
      else std::fprintf(stderr, "[espetero] --model-draft %s: Espetero drafts with MTP heads only, ignored\n", val.c_str());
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
  if (!given.count("context") && std::atoll(env("LLAMA_ARG_CTX_SIZE").c_str()) > 0) add("context", env("LLAMA_ARG_CTX_SIZE"));
  if (!given.count("users") && !env("LLAMA_ARG_N_PARALLEL").empty()) add("users", env("LLAMA_ARG_N_PARALLEL"));
  if (!given.count("mmproj") && !env("LLAMA_ARG_MMPROJ").empty()) add("mmproj", env("LLAMA_ARG_MMPROJ"));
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

// ---------------------------------------------------------------- routes
namespace {

json::Value obj() { return json::Value::object(); }

json::Value parse_body(const http::Request& req) {
  json::Value v;
  try {
    v = json::parse(req.body);
  } catch (const std::exception& e) {
    throw RequestError(400, std::string("invalid JSON body: ") + e.what());
  }
  if (!v.is_object()) throw RequestError(400, "request body must be a JSON object");
  return v;
}

// llama.cpp's error shape: {"error": {"code", "message", "type"}}.
http::Handler guarded(std::function<void(const http::Request&, http::Response&)> f) {
  return [f = std::move(f)](const http::Request& req, http::Response& res) {
    auto fail = [&res](int status, const std::string& msg) {
      json::Value e = obj();
      e.set("code", status);
      e.set("message", msg);
      e.set("type", status >= 500 ? "server_error" : status == 501 ? "not_supported_error" : "invalid_request_error");
      json::Value o = obj();
      o.set("error", std::move(e));
      if (!res.started()) res.send_json(status, o);
      else res.sse(json::dump(o));
    };
    try {
      f(req, res);
    } catch (const RequestError& e) {
      fail(e.status, e.what());
    } catch (const std::exception& e) {
      fail(500, e.what());
    }
  };
}

std::vector<int32_t> ids_of(const json::Value* t, const Engine& engine) {
  std::vector<int32_t> ids;
  if (!t || !t->is_array()) return ids;
  if (t->size() > size_t(engine.info().max_ctx))
    throw RequestError(413, "tokens: at most " + std::to_string(engine.info().max_ctx) + " ids (the context window)");
  for (const json::Value& x : t->as_array()) {
    // llama.cpp also takes [id, "piece"] pairs (with_pieces output)
    const json::Value& v = x.is_array() && x.size() ? x[0] : x;
    int64_t n = 0;
    try {
      n = v.as_int();
    } catch (const json::Error&) {
      throw RequestError(400, "tokens: integers only");
    }
    ids.push_back(n < 0 || n > INT32_MAX ? -1 : int32_t(n));
  }
  return ids;
}

// A llama.cpp /completion body as an OpenAI completions one.
json::Value completion_body(const json::Value& b, const Engine& engine) {
  json::Value o = obj();
  const json::Value* p = b.get("prompt");
  if (!p) throw RequestError(400, "prompt: required");
  if (p->is_array() && p->size() && p->as_array()[0].is_string()) {
    if (p->size() != 1) throw RequestError(400, "prompt: one prompt per request");
    o.set("prompt", p->as_array()[0]);
  } else {
    o.set("prompt", *p);
  }
  const int64_t n_predict = b.get_int("n_predict", -1);
  o.set("max_tokens", n_predict < 0 ? int64_t(engine.info().max_ctx) : n_predict);
  for (const char* k : {"temperature", "top_k", "top_p", "min_p", "seed", "stop", "presence_penalty", "frequency_penalty",
                        "cache_prompt", "stream"})
    if (const json::Value* v = b.get(k)) o.set(k, *v);
  if (const json::Value* v = b.get("repeat_penalty")) o.set("repetition_penalty", *v);
  if (const json::Value* v = b.get("n_probs"); v && v->as_int() > 0) o.set("logprobs", std::min<int64_t>(v->as_int(), 20));
  return o;
}

json::Value completion_result(const Engine& engine, const std::string& content, const ChatEvent& last) {
  json::Value o = obj();
  o.set("index", 0);
  o.set("content", content);
  o.set("id_slot", 0);
  o.set("stop", true);
  o.set("model", engine.model_name());
  const int64_t prompt = last.usage.get_int("prompt_tokens", 0), completion = last.usage.get_int("completion_tokens", 0);
  o.set("tokens_predicted", completion);
  o.set("tokens_evaluated", prompt);
  const json::Value* d = last.usage.get("prompt_tokens_details");
  o.set("tokens_cached", d ? d->get_int("cached_tokens", 0) : 0);
  o.set("truncated", false);
  const std::string stop_type = last.finish_reason == "length" ? "limit" : !last.stop_sequence.empty() ? "word" : "eos";
  o.set("stop_type", stop_type);
  o.set("stopping_word", last.stop_sequence);
  o.set("timings", timings(last.usage, last.timings));
  return o;
}

}  // namespace

json::Value timings(const json::Value& usage, const json::Value& t) {
  const json::Value* d = usage.get("prompt_tokens_details");
  const int64_t cached = d ? d->get_int("cached_tokens", 0) : 0;
  const int64_t prompt_n = std::max<int64_t>(0, usage.get_int("prompt_tokens", 0) - cached);
  const int64_t predicted_n = usage.get_int("completion_tokens", 0);
  const double prompt_ms = t.is_object() ? t.get_double("prefill_ms", 0) : 0;
  const double predicted_ms = t.is_object() ? t.get_double("decode_ms", 0) : 0;
  auto r3 = [](double x) { return std::round(x * 1000) / 1000; };
  json::Value o = obj();
  o.set("cache_n", cached);
  o.set("prompt_n", prompt_n);
  o.set("prompt_ms", r3(prompt_ms));
  o.set("prompt_per_token_ms", prompt_n ? r3(prompt_ms / double(prompt_n)) : 0.0);
  o.set("prompt_per_second", prompt_ms > 0 ? r3(1000.0 * double(prompt_n) / prompt_ms) : 0.0);
  o.set("predicted_n", predicted_n);
  o.set("predicted_ms", r3(predicted_ms));
  o.set("predicted_per_token_ms", predicted_n ? r3(predicted_ms / double(predicted_n)) : 0.0);
  o.set("predicted_per_second", predicted_ms > 0 ? r3(1000.0 * double(predicted_n) / predicted_ms) : 0.0);
  return o;
}

void install_routes(http::Server& server, Engine& engine) {
  // GET /props: the context per slot, the slots, the chat template, what inputs the model takes.
  server.route("GET", "/props", guarded([&engine](const http::Request&, http::Response& res) {
    const ModelInfo& I = engine.info();
    json::Value params = obj();
    params.set("n_predict", -1);
    json::Value gen = obj();
    gen.set("id", 0);
    gen.set("id_task", -1);
    gen.set("n_ctx", I.max_ctx);
    gen.set("speculative", I.mtp);
    gen.set("is_processing", false);
    gen.set("params", std::move(params));
    json::Value mod = obj();
    mod.set("vision", I.vision);
    mod.set("audio", false);
    mod.set("video", false);
    json::Value o = obj();
    o.set("default_generation_settings", std::move(gen));
    o.set("total_slots", int64_t(std::max(1, engine.options().max_seqs)));
    o.set("model_alias", engine.model_name());
    o.set("model_path", engine.options().model_path);
    o.set("modalities", std::move(mod));
    o.set("chat_template", engine.tokenizer().chat_template());
    o.set("bos_token", "");
    o.set("eos_token", "");
    o.set("build_info", std::string("espetero ") + kVersion);
    o.set("endpoint_slots", true);
    o.set("endpoint_props", true);
    o.set("endpoint_metrics", false);
    o.set("is_sleeping", false);
    res.send_json(200, o);
  }));
  // GET /slots: one per concurrent request; the busy ones first.
  server.route("GET", "/slots", guarded([&engine](const http::Request&, http::Response& res) {
    const json::Value st = engine.stats();
    const int64_t active = st.get_int("active_sequences", 0);
    const int n = std::max(1, engine.options().max_seqs);
    json::Value a = json::Value::array();
    for (int i = 0; i < n; ++i) {
      json::Value s = obj();
      s.set("id", i);
      s.set("id_task", -1);
      s.set("n_ctx", engine.info().max_ctx);
      s.set("speculative", engine.info().mtp);
      s.set("is_processing", int64_t(i) < active);
      a.push_back(std::move(s));
    }
    res.send_json(200, a);
  }));
  server.route("POST", "/tokenize", guarded([&engine](const http::Request& req, http::Response& res) {
    const json::Value b = parse_body(req);
    const std::string text = b.get_string("content", "");
    engine.check_text_size(text.size(), "content");
    std::vector<int32_t> ids = engine.tokenizer().encode(text, b.get_bool("parse_special", true));
    if (b.get_bool("add_special", false)) ids = engine.tokenizer().with_bos(ids);
    const bool pieces = b.get_bool("with_pieces", false);
    json::Value arr = json::Value::array();
    for (int32_t t : ids) {
      if (!pieces) {
        arr.push_back(t);
        continue;
      }
      json::Value p = obj();
      p.set("id", t);
      p.set("piece", engine.tokenizer().decode({t}));
      arr.push_back(std::move(p));
    }
    json::Value o = obj();
    o.set("tokens", std::move(arr));
    res.send_json(200, o);
  }), http::Body::Json);
  server.route("POST", "/detokenize", guarded([&engine](const http::Request& req, http::Response& res) {
    const json::Value b = parse_body(req);
    json::Value o = obj();
    o.set("content", engine.tokenizer().decode(ids_of(b.get("tokens"), engine)));
    res.send_json(200, o);
  }), http::Body::Json);
  // POST /apply-template: the chat template's prompt for the messages, as the chat route renders it.
  server.route("POST", "/apply-template", guarded([&engine](const http::Request& req, http::Response& res) {
    json::Value b = parse_body(req);
    const ChatJob job = prepare_chat(engine, b, false);
    json::Value o = obj();
    o.set("prompt", engine.tokenizer().decode(job.gen.prompt));
    res.send_json(200, o);
  }), http::Body::Json);
  // POST /v1/chat/completions/input_tokens: the prompt's token count.
  server.route("POST", "/v1/chat/completions/input_tokens", guarded([&engine](const http::Request& req, http::Response& res) {
    json::Value b = parse_body(req);
    const ChatJob job = prepare_chat(engine, b, false);
    json::Value o = obj();
    o.set("input_tokens", int64_t(job.gen.prompt.size()));
    res.send_json(200, o);
  }), http::Body::Json);
  // POST /completion (llama.cpp's native completions): content pieces, then the final object.
  for (const char* path : {"/completion", "/completions"})
    server.route("POST", path, guarded([&engine](const http::Request& req, http::Response& res) {
      const json::Value b = parse_body(req);
      if (engine.decision_only()) throw RequestError(422, engine.chat_refusal());
      ChatJob job = prepare_completion(engine, completion_body(b, engine));
      if (!job.stream) {
        std::string content;
        ChatEvent last;
        run_chat(engine, job, [&](const ChatEvent& ev) {
          content += ev.content;
          if (ev.final) last = ev;
          return !res.client_gone();
        });
        res.send_json(200, completion_result(engine, content, last));
        return;
      }
      if (!res.start_stream(200, "text/event-stream")) return;
      run_chat(engine, job, [&](const ChatEvent& ev) {
        if (!ev.content.empty()) {
          json::Value c = obj();
          c.set("index", 0);
          c.set("content", ev.content);
          c.set("stop", false);
          c.set("id_slot", 0);
          if (!res.sse(json::dump(c))) return false;
        }
        if (ev.final && !res.sse(json::dump(completion_result(engine, "", ev)))) return false;
        return true;
      });
      res.end();
    }), http::Body::Json);
}

}  // namespace espetero::llama_compat
