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
