// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// continue_final_message: tmpl::cut_after_final_content over the Qwen3.5 and
// Gemma 4 chat templates (tests/ref/tmpl_fixtures). The cut prompt must be the
// conversation up to the final assistant turn's header, as a generation
// prompt renders it, followed by that turn's content; the turn's closing goes
// and the plain (request text) ranges end at the cut.
//   continue_test tests/ref/tmpl_fixtures
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "../src/tmpl/tmpl.h"

using namespace espetero;

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++fails;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
  }
}

static std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static json::Value msg(const std::string& role, const std::string& content) {
  json::Value m = json::Value::object();
  m.set("role", role);
  m.set("content", content);
  return m;
}

static std::string show(const std::string& s) {
  std::string o;
  for (char c : s) o += c == '\n' ? std::string("\\n") : std::string(1, c);
  return o;
}

// The conversation [user, assistant `partial`] cut after `partial` equals the
// generation prompt of [user] (whose header the template writes the same way)
// followed by `partial`; `head` (when given) replaces that generation prompt:
// Gemma 4 without thinking opens an empty thought channel in its generation
// prompt that its rendered model turns leave out, and the cut keeps what the
// template rendered.
static void case_template(const std::string& dir, const std::string& file, const json::Value& kwargs,
                          const json::Value& special, const std::string& label, const std::string& head = "") {
  auto t = tmpl::Template::parse(read_file(dir + "/" + file));
  const std::string partial = "The answer is";
  json::Value one = json::Value::array();
  one.push_back(msg("user", "What is 2+2?"));
  json::Value two = one;
  two.push_back(msg("assistant", partial));
  const json::Value tools;
  const std::string gen = head.empty() ? tmpl::apply_chat_template(*t, one, tools, true, kwargs, special) : head;
  std::vector<std::pair<size_t, size_t>> plain;
  std::string text = tmpl::apply_chat_template(*t, two, tools, false, kwargs, special, tmpl::RenderOptions(), &plain);
  const std::string closed = text;
  check(tmpl::cut_after_final_content(text, partial, &plain), label + ": content found");
  check(text.size() < closed.size(), label + ": the turn's closing is cut");
  check(text == gen + partial, label + ": cut == generation prompt + content\n  got  " + show(text) + "\n  want " +
                                   show(gen + partial));
  check(!plain.empty() && plain.back().second == text.size() && text.substr(plain.back().first) == partial,
        label + ": the last plain range is the content, ending at the cut");
  for (const auto& [b, e] : plain) check(b < e && e <= text.size(), label + ": plain ranges inside the cut text");
  // Trailing whitespace the template trims: the cut goes after the text without it
  // (or after the whitespace, when the template keeps it).
  json::Value ws = one;
  ws.push_back(msg("assistant", partial + "\n\n"));
  std::vector<std::pair<size_t, size_t>> wsr;
  std::string t2 = tmpl::apply_chat_template(*t, ws, tools, false, kwargs, special, tmpl::RenderOptions(), &wsr);
  check(tmpl::cut_after_final_content(t2, partial + "\n\n", &wsr), label + ": content with trailing whitespace");
  check(t2 == gen + partial || t2 == gen + partial + "\n\n", label + ": trailing whitespace: got " + show(t2));
  // A short text the turn's closing also holds ("end" in "<|im_end|>", "turn" in "<turn|>"):
  // the cut still goes right after the message's text.
  for (const std::string s : {"end", "m", "turn", "|>"}) {
    json::Value sc = one;
    sc.push_back(msg("assistant", s));
    std::vector<std::pair<size_t, size_t>> r;
    std::string t3 = tmpl::apply_chat_template(*t, sc, tools, false, kwargs, special, tmpl::RenderOptions(), &r);
    check(tmpl::cut_after_final_content(t3, s, &r) && t3 == gen + s, label + ": short text '" + s + "': got " + show(t3));
  }
  // Whitespace only: nothing to continue.
  json::Value wo = one;
  wo.push_back(msg("assistant", "  \n"));
  std::vector<std::pair<size_t, size_t>> wor;
  std::string t4 = tmpl::apply_chat_template(*t, wo, tools, false, kwargs, special, tmpl::RenderOptions(), &wor);
  const std::string t4b = t4;
  check(!tmpl::cut_after_final_content(t4, "  \n", &wor) && t4 == t4b, label + ": whitespace only is refused");
  // The final text as sent ("OK\n") is not in the rendered final turn (the template trims it) but
  // an earlier message holds it: the cut still goes after the final turn's "OK", not into that message.
  json::Value rw = json::Value::array();
  rw.push_back(msg("user", "OK\nfine?"));
  rw.push_back(msg("assistant", "OK\n"));
  std::vector<std::pair<size_t, size_t>> rwr;
  std::string t5 = tmpl::apply_chat_template(*t, rw, tools, false, kwargs, special, tmpl::RenderOptions(), &rwr);
  check(tmpl::cut_after_final_content(t5, "OK\n", &rwr) && t5.find("OK\nfine?") != std::string::npos &&
            t5.size() > t5.find("OK\nfine?") + 8 && t5.compare(t5.size() - 2, 2, "OK") == 0,
        label + ": an earlier message with the same text: got " + show(t5));
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/ref/tmpl_fixtures";
  json::Value none = json::Value::object();
  json::Value nothink = json::Value::object();
  nothink.set("enable_thinking", false);
  json::Value think = json::Value::object();
  think.set("enable_thinking", true);
  json::Value gemma_special = json::Value::object();
  gemma_special.set("bos_token", std::string("<bos>"));
  gemma_special.set("eos_token", std::string("<eos>"));
  case_template(dir, "mlx-community__Qwen3.5-2B-4bit.jinja", nothink, json::Value(), "qwen3.5 no thinking");
  case_template(dir, "mlx-community__gemma-4-31b-it-4bit.jinja", none, gemma_special, "gemma4",
                "<bos><|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
  case_template(dir, "mlx-community__gemma-4-31b-it-4bit.jinja", think, gemma_special, "gemma4 thinking");
  // Qwen3.5 with thinking: the final turn after the last query keeps the
  // template's empty thinking block before the content; the generation
  // prompt opens it instead, so the cut text is the prompt's header, the
  // closed empty block and the content.
  {
    auto t = tmpl::Template::parse(read_file(dir + "/mlx-community__Qwen3.5-2B-4bit.jinja"));
    json::Value two = json::Value::array();
    two.push_back(msg("user", "What is 2+2?"));
    two.push_back(msg("assistant", "The answer is"));
    std::string text = tmpl::apply_chat_template(*t, two, json::Value(), false, think, json::Value());
    check(tmpl::cut_after_final_content(text, "The answer is"), "qwen3.5 thinking: content found");
    const std::string want = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe answer is";
    check(text == want, "qwen3.5 thinking: got " + show(text));
  }
  // Spark-X2.6 (the template of XHToken/Spark-X2.6-1.7B-GGUF): SparkACEHarness ends a runaway thought
  // with a final assistant message that holds only the thought (reasoning_content, empty content) and
  // thinking off. The cut goes right after the thought, inside <think>: the generation prompt's header
  // without its closed thought, then the thought; thinking off, the template's closing follows.
  {
    auto t = tmpl::Template::parse(read_file(dir + "/XHToken__Spark-X2.6-1.7B-GGUF.jinja"));
    json::Value special = json::Value::object();
    special.set("bos_token", std::string("<｜start▁of▁sentence｜>"));
    special.set("eos_token", std::string("<｜end▁of▁sentence｜>"));
    const std::string thought = "Two plus two is four.\n\nStop thinking. Act on the reasoning above now.";
    json::Value one = json::Value::array();
    one.push_back(msg("user", "What is 2+2?"));
    json::Value two = one;
    json::Value last = msg("assistant", "");
    last.set("reasoning_content", thought);
    two.push_back(last);
    const std::string gen = tmpl::apply_chat_template(*t, one, json::Value(), true, nothink, special);
    const std::string closed = "</think>";
    check(gen.size() > closed.size() && gen.compare(gen.size() - closed.size(), closed.size(), closed) == 0,
          "spark: the generation prompt without thinking closes the thought: got " + show(gen));
    std::string text = tmpl::apply_chat_template(*t, two, json::Value(), false, nothink, special);
    const std::string whole = text;
    check(tmpl::cut_after_final_content(text, thought), "spark: thought found");
    check(tmpl::reasoning_closing(whole.substr(text.size()), closed) == closed, "spark: the closing is </think> alone");
    const std::string want = gen.substr(0, gen.size() - closed.size()) + "<think>" + thought;
    check(text == want, "spark: got " + show(text) + "\n  want " + show(want));
  }
  check(tmpl::reasoning_closing("\n</think>\n\n<|im_end|>\n", "</think>") == "\n</think>\n\n", "qwen: the closing with its newlines");
  check(tmpl::reasoning_closing("<|im_end|>\n", "</think>").empty() && tmpl::reasoning_closing("x", "").empty(), "no closing");
  // Not found / empty: nothing changes.
  {
    std::string text = "<|im_start|>assistant\nHello<|im_end|>\n";
    const std::string before = text;
    std::vector<std::pair<size_t, size_t>> plain{{22, 27}};
    check(!tmpl::cut_after_final_content(text, "Bye", &plain) && text == before && plain.size() == 1,
          "missing content leaves the text");
    check(!tmpl::cut_after_final_content(text, "", &plain) && text == before, "empty content leaves the text");
    check(!tmpl::cut_after_final_content(text, "  \n", &plain) && text == before, "whitespace content leaves the text");
    // The last occurrence: a content that also appears earlier.
    std::string rep = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n";
    check(tmpl::cut_after_final_content(rep, "Hello") && rep == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHello",
          "the cut follows the last occurrence");
  }
  if (fails) {
    std::fprintf(stderr, "continue_test: %d failures\n", fails);
    return 1;
  }
  std::printf("continue_test: all passed\n");
  return 0;
}
