// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Layer repetition's family gate (src/model/impl/config.h): the families with
// their own layer code (Gemma 4, the Qwen3-Omni thinker, LFM2, LingSante) skip
// run_forest's shared layer loop, where the loop's save and mix sit, so
// --loop refuses them; Qwen4-Exp and Spark run the shared loop but are refused
// for their own pieces; the Qwen3.5/3.6 text path (no family flag) is allowed.
//   build/loop_family_test
#include <cstdio>

#include "../src/model/impl/config.h"

using espetero::native::Config;

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

int main() {
  using espetero::native::loop_supported;
  using espetero::native::shared_layer_loop;
  {
    const Config c;
    check(shared_layer_loop(c) && loop_supported(c), "Qwen3.5/3.6: shared layer loop, --loop allowed");
  }
  struct Own {
    const char* name;
    bool Config::*flag;
  };
  const Own own[] = {{"Gemma 4", &Config::gemma}, {"Qwen3-Omni", &Config::q3moe}, {"LFM2", &Config::lfm2},
                     {"LingSante", &Config::ling}};
  for (const Own& f : own) {
    Config c;
    c.*f.flag = true;
    char what[128];
    std::snprintf(what, sizeof what, "%s: own layer code, --loop refused", f.name);
    check(!shared_layer_loop(c) && !loop_supported(c), what);
  }
  const Own refused[] = {{"Qwen4-Exp", &Config::q4}, {"Spark", &Config::spark}};
  for (const Own& f : refused) {
    Config c;
    c.*f.flag = true;
    char what[128];
    std::snprintf(what, sizeof what, "%s: shared layer loop, --loop refused", f.name);
    check(shared_layer_loop(c) && !loop_supported(c), what);
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "passed", failures);
  return failures ? 1 : 0;
}
