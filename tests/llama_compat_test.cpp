// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// llama-server's command line as Espetero takes it (make test): what each
// option becomes on the espetero serve command line, speculative decoding as
// llama-server and Unsloth Studio ask for it, the probes that print and exit.
//
//   build/llama_compat_test
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/server/llama_compat.h"

using namespace espetero;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
  }
}

llama_compat::Translated run(std::vector<std::string> args) {
  args.insert(args.begin(), "llama-server");
  std::vector<char*> v;
  for (std::string& a : args) v.push_back(a.data());
  v.push_back(nullptr);
  return llama_compat::translate(int(args.size()), v.data());
}

std::string joined(const llama_compat::Translated& t) {
  std::string s;
  for (const std::string& a : t.argv) s += (s.empty() ? "" : " ") + a;
  return s;
}

bool has(const llama_compat::Translated& t, const std::string& what) {
  return (" " + joined(t) + " ").find(" " + what + " ") != std::string::npos;
}

}  // namespace

int main() {
  ::unsetenv("LLAMA_ARG_SPEC_TYPE");
  {
    const auto t = run({"-m", "m.gguf", "--port", "8081", "-c", "8192", "--parallel", "1", "-ngl", "99", "--jinja"});
    check(!t.exit_now, "a plain command line runs");
    check(has(t, "--model m.gguf") && has(t, "--port 8081") && has(t, "--context 8192") && has(t, "--users 1"),
          "mapped options: " + joined(t));
    check(has(t, "--speculation off"), "no --spec-type: no speculative decoding, as llama-server: " + joined(t));
    check(has(t, "--kv-tokens 8192"), "-c is also the KV of all slots together, as llama.cpp: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "-c", "0"});
    check(!has(t, "--context") && !has(t, "--kv-tokens"), "-c 0 leaves Espetero's default: " + joined(t));
  }
  {
    // Atomic Chat with a context set: --parallel 2 -kvu --ctx-size 40960 holds 40960 KV tokens, not 2 x 40960.
    const auto t = run({"-m", "m.gguf", "--parallel", "2", "-kvu", "--ctx-size", "40960", "--fit", "off"});
    check(has(t, "--users 2") && has(t, "--context 40960") && has(t, "--kv-tokens 40960"),
          "--ctx-size sizes each conversation and the shared KV: " + joined(t));
  }
  {
    // Unsloth Studio, MTP on (Qwen's head beside the file): --spec-type draft-mtp --spec-draft-n-max N
    const auto t = run({"-m", "m.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"});
    check(!has(t, "--speculation"), "draft-mtp: Espetero's MTP drafts: " + joined(t));
    check(has(t, "--draft 3"), "--spec-draft-n-max becomes --draft: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "--spec-type=ngram-mod,draft-mtp"});
    check(!has(t, "--speculation") && !has(t, "--draft 0"), "a type list with MTP: MTP drafts: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "--spec-type", "ngram-simple"});
    check(!has(t, "--speculation") && has(t, "--draft 0"), "ngram: prompt-lookup drafts only: " + joined(t));
  }
  {
    // Studio under Auto when no MTP head is baked into the file (Unsloth's Qwen GGUFs keep it in MTP/):
    // llama-server's default drafting, i.e. Espetero's (MTP with the head it finds, while drafts pay)
    const auto t = run({"-m", "m.gguf", "--spec-default", "--jinja"});
    check(!has(t, "--speculation") && !has(t, "--draft"), "--spec-default: Espetero's default drafting: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "--spec-type", "none"});
    check(has(t, "--speculation off"), "--spec-type none: off: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "-md", "MTP/mtp-Q4_0.gguf"});
    check(has(t, "--mtp MTP/mtp-Q4_0.gguf") && !has(t, "--speculation"), "-md with an MTP head drafts with it: " + joined(t));
  }
  {
    const auto t = run({"-m", "m.gguf", "-md", "draft-0.5B.gguf"});
    check(!has(t, "--mtp") && has(t, "--speculation off"), "-md with another draft model: ignored: " + joined(t));
  }
  {
    ::setenv("LLAMA_ARG_SPEC_TYPE", "draft-mtp", 1);
    const auto t = run({"-m", "m.gguf"});
    check(!has(t, "--speculation"), "LLAMA_ARG_SPEC_TYPE=draft-mtp: MTP drafts: " + joined(t));
    const auto u = run({"-m", "m.gguf", "--spec-type", "none"});
    check(has(u, "--speculation off"), "the command line wins over LLAMA_ARG_SPEC_TYPE: " + joined(u));
    ::unsetenv("LLAMA_ARG_SPEC_TYPE");
  }
  {
    const auto t = run({"-m", "m.gguf", "--unknown-flag", "7", "--metrics"});
    check(!t.exit_now && has(t, "--model m.gguf") && !has(t, "7"), "unknown options are ignored with their value: " + joined(t));
  }
  {
    // Atomic Chat (atomic-chat-core 0.25, llamacpp-upstream provider, its default settings on a Mac with
    // more than 16 GiB): the command line its args.ts builds for a chat model with a projector.
    const auto t = run({"--no-webui", "--jinja", "-m", "/m/q.gguf", "--mmproj", "/m/mmproj.gguf", "-a", "qwen3.5-9b",
                        "--port", "3456", "-ngl", "-1", "--flash-attn", "auto", "--cont-batching", "--parallel", "2", "-kvu",
                        "--no-reasoning-preserve", "--n-predict", "16384", "--reasoning-budget", "8192",
                        "--reasoning-budget-message",
                        "Considering the limited time, I have to give the solution based on the thinking directly now.",
                        "--fit", "on"});
    check(!t.exit_now, "Atomic Chat's command line runs: " + joined(t));
    check(has(t, "--model /m/q.gguf") && has(t, "--mmproj /m/mmproj.gguf") && has(t, "--name qwen3.5-9b") &&
              has(t, "--port 3456") && has(t, "--users 2") && has(t, "--max-tokens 16384") && has(t, "--reasoning-budget 8192"),
          "Atomic Chat's options mapped: " + joined(t));
    check(joined(t).find("--reasoning-budget-message Considering the limited time") != std::string::npos,
          "the budget message passes as one value: " + joined(t));
    check(has(t, "--speculation off") && !has(t, "--context") && !has(t, "--kv-tokens") && !has(t, "-1") && !has(t, "auto") &&
              !has(t, "--fit"),
          "no MTP asked, fit sizes the context, ignored values dropped: " + joined(t));
    const auto m = run({"-m", "/m/q.gguf", "--parallel", "2", "-kvu", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
                        "--no-reasoning-preserve", "--fit", "on"});
    check(!has(m, "--speculation") && has(m, "--draft 2"), "Atomic Chat with MTP on: Espetero's MTP drafts: " + joined(m));
    const auto e = run({"--no-webui", "--jinja", "-m", "/m/e.gguf", "-a", "emb", "--port", "3457", "-ngl", "-1", "-kvu",
                        "--embedding", "--pooling", "mean", "--fit", "on"});
    check(has(e, "--embedding-pooling mean") && !has(e, "mean --fit"), "an embedding model: --pooling mean: " + joined(e));
  }
  {
    const auto t = run({"-m", "m.gguf"});
    check(has(t, "--max-tokens -1"), "no -n: no answer cap, as llama-server: " + joined(t));
    const auto u = run({"-m", "m.gguf", "-n", "-1"});
    check(has(u, "--max-tokens -1"), "-n -1: no answer cap: " + joined(u));
    const auto r = run({"-m", "m.gguf", "--reasoning-budget", "-1"});
    check(!has(r, "--reasoning-budget"), "--reasoning-budget -1: none: " + joined(r));
    const auto z = run({"-m", "m.gguf", "--reasoning-budget", "0"});
    check(has(z, "--reasoning-budget 0"), "--reasoning-budget 0: no reasoning: " + joined(z));
    const auto l = run({"-m", "m.gguf", "--lora", "/nonexistent/adapter.gguf", "--pooling", "cls"});
    check(!has(l, "--lora") && !has(l, "--embedding-pooling") && !has(l, "cls"), "a GGUF LoRA and cls pooling: ignored: " + joined(l));
    const auto d = run({"-m", "m.gguf", "--lora", "/tmp"});
    check(has(d, "--lora /tmp"), "a LoRA directory: merged at load: " + joined(d));
    const auto s = run({"-m", "m.gguf", "--temp", "0.8", "--top-k", "40", "--top-p", "0.95", "--min-p", "0.05"});
    check(has(s, "--temperature 0.8") && has(s, "--top-k 40") && has(s, "--top-p 0.95") && has(s, "--min-p 0.05"),
          "sampling flags: the server's defaults: " + joined(s));
  }
  {
    // llama-server passes enable_thinking to the template, true unless turned off.
    check(has(run({"-m", "m.gguf"}), "--thinking on"), "no reasoning option: thinking on, as llama-server");
    check(has(run({"-m", "m.gguf", "--reasoning-budget", "8192"}), "--thinking on"), "a budget: thinking on");
    check(has(run({"-m", "m.gguf", "--reasoning-budget", "0"}), "--thinking off"), "--reasoning-budget 0: thinking off");
    check(has(run({"-m", "m.gguf", "--reasoning", "off"}), "--thinking off"), "--reasoning off: thinking off");
    check(has(run({"-m", "m.gguf", "-rea", "auto"}), "--thinking on"), "--reasoning auto: thinking on");
    const auto k = run({"-m", "m.gguf", "--chat-template-kwargs", "{\"enable_thinking\": false}"});
    check(has(k, "--thinking off") && !has(k, "enable_thinking"), "kwargs enable_thinking false: thinking off: " + joined(k));
    const auto j = run({"-m", "m.gguf", "--reasoning-budget", "0", "--chat-template-kwargs", "{\"enable_thinking\":true,\"x\":1}"});
    check(has(j, "--thinking on"), "kwargs enable_thinking true wins over budget 0: " + joined(j));
    const auto b = run({"-m", "m.gguf", "--chat-template-kwargs", "not json"});
    check(has(b, "--thinking on") && !has(b, "not json"), "unreadable kwargs: ignored: " + joined(b));
  }
  {
    const auto t = run({"--list-devices"});
    check(t.exit_now && t.code == 0, "--list-devices prints and exits 0");
    const auto v = run({"--version"});
    check(v.exit_now && v.code == 0, "--version prints and exits 0");
    const auto h = run({"--reasoning-budget", "512", "--help"});
    check(h.exit_now && h.code == 0, "--help after other options prints and exits 0");
    const auto n = run({"--port", "1"});
    check(n.exit_now && n.code == 1, "no model: exit 1");
  }
  std::printf("llama_compat_test: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
