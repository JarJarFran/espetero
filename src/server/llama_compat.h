// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// llama-server compatibility: Espetero started as `llama-server` (a link of
// that name, or `espetero llama-server ARGS`) takes llama-server's command
// line and answers llama.cpp's own endpoints beside its usual ones, so
// front ends that drive llama-server (Unsloth Studio, LM front ends that
// spawn it) run Espetero in its place without changes. docs/unsloth.md
// lists what is read, mapped and ignored.
#pragma once

#include <string>
#include <vector>

#include "../engine/engine.h"
#include "../http/http.h"

namespace espetero::llama_compat {

// argv names llama-server (argv[0]'s file name) or argv[1] is "llama-server".
bool wanted(int argc, char** argv);

// The espetero command line for a llama-server one. `exit_now` when the
// command was --version or --help (printed already) or invalid (printed;
// `code` 1): main returns `code`.
struct Translated {
  std::vector<std::string> argv;  // "espetero", "serve", ...
  bool exit_now = false;
  int code = 0;
};
Translated translate(int argc, char** argv);

// Set by translate(): the server runs as llama-server (llama.cpp's timings
// in chat streams, its routes installed).
bool enabled();

// GET /health as llama-server serves it: without the API key, 503 while the
// model loads and {"status": "ok"} once set_ready() was called. Install
// before the loading gate (api.cpp install_loading_routes).
void install_health(http::Server& server);
void set_ready(bool ready);

// llama.cpp's routes: /props, /slots, /tokenize, /detokenize,
// /apply-template, /completion (and /v1/chat/completions/input_tokens).
void install_routes(http::Server& server, Engine& engine);

// llama.cpp's `timings` object from a reply's usage and Espetero's timings
// (prefill_ms, decode_ms): prompt_n, prompt_ms, prompt_per_token_ms,
// prompt_per_second, predicted_n, predicted_ms, predicted_per_token_ms,
// predicted_per_second, cache_n.
json::Value timings(const json::Value& usage, const json::Value& espetero_timings);

}  // namespace espetero::llama_compat
