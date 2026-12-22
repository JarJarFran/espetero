// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

#include "tmpl.h"

#include "interp.h"

#include <iterator>

namespace espetero::tmpl {

namespace {

std::string with_line(ErrorKind kind, const std::string& msg, int line) {
  const bool compile_time = kind == ErrorKind::Syntax || kind == ErrorKind::Assertion || kind == ErrorKind::Unsupported;
  if (compile_time && line > 0) return msg + " (line " + std::to_string(line) + ")";
  return msg;
}

}  // namespace

TemplateError::TemplateError(ErrorKind kind, const std::string& message, int line)
    : std::runtime_error(with_line(kind, message, line)), kind_(kind), line_(line) {}

const char* TemplateError::type_name() const noexcept {
  switch (kind_) {
    case ErrorKind::Template: return "TemplateError";
    case ErrorKind::Syntax: return "TemplateSyntaxError";
    case ErrorKind::Assertion: return "TemplateAssertionError";
    case ErrorKind::Undefined: return "UndefinedError";
    case ErrorKind::Security: return "SecurityError";
    case ErrorKind::Runtime: return "TemplateRuntimeError";
    case ErrorKind::FilterArgument: return "FilterArgumentError";
    case ErrorKind::Type: return "TypeError";
    case ErrorKind::Value: return "ValueError";
    case ErrorKind::ZeroDivision: return "ZeroDivisionError";
    case ErrorKind::Overflow: return "OverflowError";
    case ErrorKind::Key: return "KeyError";
    case ErrorKind::Index: return "IndexError";
    case ErrorKind::Attribute: return "AttributeError";
    case ErrorKind::Recursion: return "RecursionError";
    case ErrorKind::Unsupported: return "NotImplementedError";
  }
  return "Exception";
}

Template::Template() = default;
Template::~Template() = default;

std::shared_ptr<const Template> Template::parse(std::string_view source) {
  std::shared_ptr<Template> t(new Template());
  t->impl_ = std::make_unique<TemplateImpl>();
  parse_template(source, *t->impl_);
  resolve_scopes(*t->impl_);
  return t;
}

std::string Template::render(const json::Value& context) const { return render(context, RenderOptions()); }

std::string Template::render(const json::Value& context, const RenderOptions& opts) const {
  Interp in(*impl_, {}, {&context}, opts);
  return in.run();
}



std::string apply_chat_template(const Template& tmpl, const json::Value& messages, const json::Value& tools,
                                bool add_generation_prompt, const json::Value& extra_kwargs,
                                const json::Value& special_tokens, const RenderOptions& opts,
                                std::vector<std::pair<size_t, size_t>>* data) {
  // transformers: template.render(messages=..., tools=..., documents=None,
  // add_generation_prompt=..., **{**special_tokens_map, **kwargs}); nothing is
  // copied: the render borrows the caller's JSON.
  // messages, tools and extra_kwargs (the first layer) are the data.
  const std::vector<std::pair<std::string_view, Val>> fixed = {
      {"messages", from_json(messages, true)},
      {"tools", from_json(tools, true)},
      {"documents", Val::none()},
      {"add_generation_prompt", Val::boolean(add_generation_prompt)},
  };
  Interp in(tmpl.impl(), fixed, {&extra_kwargs, &special_tokens}, opts, 1);
  Spans sp;
  std::string out = in.run(data ? &sp : nullptr);
  if (data) {
    data->clear();
    for (const auto& [b, e] : sp) data->emplace_back(b, e);
  }
  return out;
}

bool cut_after_final_content(std::string& text, const std::string& content,
                             std::vector<std::pair<size_t, size_t>>* data) {
  // Its text without the trailing whitespace (for a template that trims the content); whitespace only is no text.
  std::string trimmed = content;
  while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\n' || trimmed.back() == '\t' || trimmed.back() == '\r'))
    trimmed.pop_back();
  if (trimmed.empty()) return false;
  // With the data ranges, the final message's text is the last request text the template writes: it ends where
  // the last range ends. (A plain rfind finds "end" inside "<|im_end|>" or "turn" inside "<turn|>", the turn's
  // closing, or a text an earlier message holds when the template rewrote the final one.)
  auto find = [&](const std::string& c) {
    if (!data) return text.rfind(c);
    if (data->empty()) return std::string::npos;
    const size_t end = data->back().second;
    return end >= c.size() && end <= text.size() && text.compare(end - c.size(), c.size(), c) == 0 ? end - c.size()
                                                                                                    : std::string::npos;
  };
  std::string c = content;
  size_t at = find(c);
  if (at == std::string::npos) {
    c = trimmed;
    at = find(c);
    if (at == std::string::npos) return false;
  }
  const size_t cut = at + c.size();
  text.resize(cut);
  if (data) {
    std::vector<std::pair<size_t, size_t>> kept;
    for (const auto& [b, e] : *data)
      if (b < cut) kept.emplace_back(b, std::min(e, cut));
    *data = std::move(kept);
  }
  return true;
}

std::string reasoning_closing(const std::string& tail, const std::string& close) {
  const size_t at = close.empty() ? std::string::npos : tail.find(close);
  if (at == std::string::npos) return "";
  const size_t end = tail.find_first_not_of(" \t\r\n", at + close.size());
  return tail.substr(0, end == std::string::npos ? tail.size() : end);
}

std::string effort_level(const std::string& src, const std::string& asked) {
  static const char* const ladder[] = {"low", "medium", "high", "xhigh", "max"};
  constexpr size_t n = std::size(ladder);
  size_t from = n;
  for (size_t i = 0; i < n; ++i)
    if (asked == ladder[i]) from = i;
  if (from == n || src.find("reasoning_effort") == std::string::npos) return "";
  auto takes = [&](const char* level) {
    return src.find(std::string("'") + level + "'") != std::string::npos ||
           src.find(std::string("\"") + level + "\"") != std::string::npos;
  };
  size_t named = 0;  // a single quoted level is only a default (harmony's "medium"), not a list
  for (const char* l : ladder) named += takes(l);
  if (named < 2) return asked;
  for (size_t i = from; i < n; ++i)
    if (takes(ladder[i])) return ladder[i];
  for (size_t i = from; i-- > 0;)
    if (takes(ladder[i])) return ladder[i];
  return asked;
}

}  // namespace espetero::tmpl
