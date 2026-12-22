// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Jinja2-subset template engine for Hugging Face chat templates.
//
// Goal: render a model's chat_template.jinja byte for byte like
// transformers' apply_chat_template(..., tokenize=False), which compiles the
// template with jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True,
// lstrip_blocks=True, extensions=[loopcontrols]) plus a JSON-style `tojson`
// filter and the `raise_exception` / `strftime_now` globals. The data model is
// Python's: values print like str(), dicts keep insertion order, missing keys
// are jinja2 Undefined, and scoping follows jinja2's compiler exactly
// (variables assigned in a loop body do not leak, hence namespace()).
//
// A Template is parsed once into a resolved AST (all variable references are
// bound to frame slots at parse time) and can be rendered concurrently from
// several threads; each render only touches its own state.
#pragma once

#include <cstdint>
#include <ctime>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../util/json.h"

namespace espetero::tmpl {

// The Python exception class a jinja2 render would have raised.
enum class ErrorKind : uint8_t {
  Template,        // jinja2.TemplateError: raise_exception(msg) called by the template
  Syntax,          // TemplateSyntaxError (parse time)
  Assertion,       // TemplateAssertionError (e.g. unknown filter, compile time)
  Undefined,       // UndefinedError: an undefined value was used
  Security,        // SecurityError: sandbox violation (e.g. list.append)
  Runtime,         // TemplateRuntimeError
  FilterArgument,  // FilterArgumentError
  Type,            // Python TypeError
  Value,           // ValueError
  ZeroDivision,    // ZeroDivisionError
  Overflow,        // OverflowError
  Key,             // KeyError
  Index,           // IndexError
  Attribute,       // AttributeError
  Recursion,       // RecursionError
  Unsupported,     // valid jinja2 that this implementation does not support
};

class TemplateError : public std::runtime_error {
 public:
  // what() is the message exactly as str(exception) in Python for runtime
  // errors; syntax errors append " (line N)".
  TemplateError(ErrorKind kind, const std::string& message, int line = 0);
  ErrorKind kind() const noexcept { return kind_; }
  // Python class name of the equivalent exception ("TypeError", ...).
  const char* type_name() const noexcept;
  int line() const noexcept { return line_; }  // 0 when unknown

 private:
  ErrorKind kind_;
  int line_;
};

struct RenderOptions {
  // Wall-clock time seen by strftime_now() (local time, like Python's
  // datetime.now()). Unset: the real clock. Tests pin it.
  std::optional<std::tm> now;
};

struct TemplateImpl;

class Template {
 public:
  // Throws TemplateError (Syntax/Assertion/Unsupported) with line info.
  static std::shared_ptr<const Template> parse(std::string_view source);

  // Renders with `context` (a JSON object) as the template variables. Throws
  // TemplateError on raise_exception() or runtime errors.
  std::string render(const json::Value& context) const;
  std::string render(const json::Value& context, const RenderOptions& opts) const;

  ~Template();
  Template(const Template&) = delete;
  Template& operator=(const Template&) = delete;

  // The parsed program; opaque outside src/tmpl.
  const TemplateImpl& impl() const { return *impl_; }

 private:
  Template();
  std::unique_ptr<TemplateImpl> impl_;
};

// transformers' apply_chat_template(tokenize=False): builds the context
// {messages, tools, documents: None, add_generation_prompt, **special_tokens,
// **extra_kwargs} and renders. Like transformers, `tools` and `documents` are
// always defined (None when null), and extra_kwargs override special tokens.
// special_tokens is the tokenizer's special_tokens_map (bos_token, eos_token,
// unk_token, ...); pass null/{} if the caller merges them into extra_kwargs.
//
// `data` (optional) receives the byte ranges [begin, end) of the result that
// came from messages, tools and extra_kwargs, the request's own text (sorted,
// disjoint): what a tokenizer must read as plain text, never as special
// tokens (Tokenizer::encode's `plain`). Strings the template derives from
// them keep their spans through concatenation, join, slicing, strip and
// split; any other string operation (upper, replace, format, tojson, ...)
// on data makes its whole result data. special_tokens are the template's.
std::string apply_chat_template(const Template& tmpl, const json::Value& messages, const json::Value& tools,
                                bool add_generation_prompt, const json::Value& extra_kwargs,
                                const json::Value& special_tokens = json::Value(),
                                const RenderOptions& opts = RenderOptions(),
                                std::vector<std::pair<size_t, size_t>>* data = nullptr);

// continue_final_message (vLLM, llama.cpp): `text` is a conversation
// rendered without a generation prompt whose last message is an assistant
// turn with `content`. Cuts `text` right after `content` (or `content`
// without its trailing whitespace, which templates often trim), so generation
// continues that turn: whatever the template wrote before it (the turn
// header, an empty or filled thinking block) stays, the turn's closing goes.
// With `data` (apply_chat_template's ranges) the text must end where the last
// range ends, since the final message's text is the last request text the
// template writes (a match inside the turn's closing, such as "end" in
// "<|im_end|>", does not count); without it, the last occurrence anywhere is
// taken. `data` is clipped to the cut. Returns false, `text` and `data`
// unchanged, when `content` is empty or whitespace only, or is not found.
bool cut_after_final_content(std::string& text, const std::string& content,
                             std::vector<std::pair<size_t, size_t>>* data = nullptr);

// How the template closes a reasoning block: `tail` is what it wrote after the reasoning (what
// cut_after_final_content removed). Its start up to `close` ("</think>") and the whitespace after it, which
// comes before the answer: "</think>" for Spark and GLM, "\n</think>\n\n" for Qwen. "" without a `close`.
std::string reasoning_closing(const std::string& tail, const std::string& close);

// A request's reasoning effort (low, medium, high, xhigh, max; none and minimal turn thinking
// off instead) as one of the levels the chat template takes, which are the quoted level names
// its source holds: Qwen3.8-Flash-Next 'xhigh', 'medium', 'low'; Qwen4 'xhigh', 'high', 'low',
// 'off'; GLM-5.3 'low', 'high' (else 'max'). The asked level if the template takes it, else the
// next one up, else the next one down. A template that reads reasoning_effort but names no level
// (or only one, a default) gets the asked word; one that does not read it gets "" (nothing set),
// as does an unknown word.
std::string effort_level(const std::string& src, const std::string& asked);

}  // namespace espetero::tmpl
