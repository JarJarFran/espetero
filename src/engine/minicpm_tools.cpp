// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// MiniCPM5 (openbmb/MiniCPM5-15B-A2.5B) chat markers and tool calls, apart from
// chat.cpp so they are tested without the engine (tests/minicpm_test.cpp).
//
// The template writes a call as
//   <function name="NAME"><param name="P">VALUE</param>...</function>
// after the reasoning block ("</think>\n\n") or after the content and a
// newline, several calls separated by "\n". "<function", "<param",
// "</param>" and "</function>" are special tokens of the vocabulary. A string
// VALUE is written as is, any other JSON value as tojson(ensure_ascii=False);
// either is wrapped in <![CDATA[...]]> when it holds '<', '&' or a newline.
// The parameter's declared type decides which values are JSON (the Qwen and
// GLM parsers do the same); without a declaration a value is JSON when it
// parses. The generation prompt ends with "<|im_start|>assistant\n<think>\n"
// (thinking on, the default) or "...<think>\n\n</think>\n\n" (off).
#include <algorithm>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

#include "../util/json.h"
#include "chat.h"

namespace espetero {

namespace {

std::string call_id() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* h = "0123456789abcdef";
  std::string s = "call_";
  for (int i = 0; i < 24; ++i) s.push_back(h[rng() & 15]);
  return s;
}

// The declared JSON Schema types of parameter `p` of function `fn`: "type" (a
// name or a list of names), else the types of its anyOf / oneOf alternatives;
// empty when undeclared.
std::vector<std::string> param_types(const json::Value& tools, const std::string& fn, const std::string& p) {
  std::vector<std::string> out;
  if (!tools.is_array()) return out;
  auto add = [&](const json::Value& schema) {
    const json::Value* t = schema.get("type");
    if (t && t->is_string()) out.push_back(t->as_string());
    else if (t && t->is_array())
      for (const json::Value& x : t->as_array())
        if (x.is_string()) out.push_back(x.as_string());
  };
  for (const auto& t : tools.as_array()) {
    const json::Value* f = t.get("function");
    if (!f) f = &t;  // a tool given without the {"type": "function"} wrapper
    if (!f->is_object() || f->get_string("name", "") != fn) continue;
    const json::Value* params = f->get("parameters");
    const json::Value* props = params ? params->get("properties") : nullptr;
    const json::Value* pp = props ? props->get(p) : nullptr;
    if (!pp || !pp->is_object()) return out;
    add(*pp);
    if (out.empty())
      for (const char* k : {"anyOf", "oneOf"})
        if (const json::Value* alts = pp->get(k); alts && alts->is_array())
          for (const json::Value& a : alts->as_array())
            if (a.is_object()) add(a);
    return out;
  }
  return out;
}

bool has(const std::vector<std::string>& v, const char* s) {
  for (const std::string& x : v)
    if (x == s) return true;
  return false;
}

// A value as the template wrote it: a string, or JSON for the declared non-string types.
json::Value typed_value(const std::string& value, const std::vector<std::string>& types) {
  if (types.size() == 1 && types[0] == "string") return json::Value(value);
  json::Value parsed;
  try {
    parsed = json::parse(value);
  } catch (...) {
    return json::Value(value);
  }
  if (types.empty() || !has(types, "string")) return parsed;
  // A string is among the declared types: JSON only when it is one of the others ("null" for ["string", "null"]).
  const bool fits = (parsed.is_null() && has(types, "null")) || (parsed.is_bool() && has(types, "boolean")) ||
                    (parsed.is_int() && (has(types, "integer") || has(types, "number"))) ||
                    (parsed.is_number() && !parsed.is_int() && has(types, "number")) ||
                    (parsed.is_object() && has(types, "object")) || (parsed.is_array() && has(types, "array"));
  return fits ? parsed : json::Value(value);
}

// `name="VALUE"` (or single quotes) at `p` in `s` after optional blanks: VALUE, and `p` past the closing quote.
bool attr_name(const std::string& s, size_t& p, std::string& out) {
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n')) ++p;
  if (s.compare(p, 5, "name=") != 0) return false;
  p += 5;
  if (p >= s.size() || (s[p] != '"' && s[p] != '\'')) return false;
  const char q = s[p++];
  const size_t e = s.find(q, p);
  if (e == std::string::npos) return false;
  out = s.substr(p, e - p);
  p = e + 1;
  return true;
}

// Past the '>' that closes a tag at `p` (blanks before it allowed); npos when absent.
size_t tag_end(const std::string& s, size_t p) {
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n')) ++p;
  return p < s.size() && s[p] == '>' ? p + 1 : std::string::npos;
}

}  // namespace

bool minicpm_tool_template(const std::string& src) {
  return src.find("<function name=\"") != std::string::npos && src.find("<param name=\"") != std::string::npos;
}

const ChatMarkers& minicpm_markers() {
  static const ChatMarkers m{"<think>", "</think>", "<think>\n", "<function", "</function>",
                             "<|im_start|>", "assistant\n", "system\n", false, false, true};
  return m;
}

std::string minicpm_forced_open(const std::string& name) {
  return name.empty() ? std::string("<function name=\"") : "<function name=\"" + name + "\">";
}

std::string parse_minicpm_tool_calls(const std::string& content, const json::Value& tools, json::Value& calls,
                                     const std::vector<size_t>* at_ok) {
  calls = json::Value();
  static const std::string kOpen = "<function", kClose = "</function>", kParam = "<param", kParamEnd = "</param>",
                           kCdata = "<![CDATA[", kCdataEnd = "]]>";
  size_t at = find_marker(content, kOpen, at_ok);
  if (at == std::string::npos) return content;
  std::string before = content.substr(0, at);
  while (!before.empty() && (before.back() == '\n' || before.back() == ' ')) before.pop_back();
  // The first of the marks at or after p (npos: none).
  auto first_of = [&](size_t p, std::initializer_list<const std::string*> marks) {
    size_t best = std::string::npos;
    for (const std::string* m : marks) best = std::min(best, content.find(*m, p));
    return best;
  };
  json::Value out = json::Value::array();
  while (at != std::string::npos) {
    size_t p = at + kOpen.size();
    size_t resume = p;  // where the next call is looked for
    std::string name;
    if (attr_name(content, p, name) && !name.empty() && (p = tag_end(content, p)) != std::string::npos) {
      // The parameters in order, up to </function> (or the end of a reply cut before it). A CDATA value
      // runs to its "]]>" whatever it holds.
      json::Value args = json::Value::object();
      resume = std::string::npos;
      while (true) {
        const size_t a0 = first_of(p, {&kParam, &kClose});
        if (a0 == std::string::npos) break;
        if (content.compare(a0, kClose.size(), kClose) == 0) {
          resume = a0 + kClose.size();
          break;
        }
        size_t a = a0 + kParam.size();
        std::string pname;
        size_t v0 = std::string::npos;
        if (attr_name(content, a, pname)) v0 = tag_end(content, a);
        if (v0 == std::string::npos) {  // not a parameter tag
          p = a0 + kParam.size();
          continue;
        }
        std::string value;
        if (content.compare(v0, kCdata.size(), kCdata) == 0) {
          const size_t c0 = v0 + kCdata.size();
          const size_t c1 = content.find(kCdataEnd, c0);
          if (c1 == std::string::npos) {  // cut inside the CDATA block
            value = content.substr(c0);
            p = content.size();
          } else {
            value = content.substr(c0, c1 - c0);
            p = c1 + kCdataEnd.size();
            const size_t pe = content.find_first_not_of(" \t\n", p);
            if (pe != std::string::npos && content.compare(pe, kParamEnd.size(), kParamEnd) == 0) p = pe + kParamEnd.size();
          }
        } else {
          // Up to </param>; an unclosed value (the reply was cut) up to the next parameter or the call's end.
          size_t v1 = first_of(v0, {&kParamEnd, &kParam, &kClose});
          if (v1 == std::string::npos) v1 = content.size();
          value = content.substr(v0, v1 - v0);
          p = content.compare(v1, kParamEnd.size(), kParamEnd) == 0 ? v1 + kParamEnd.size() : v1;
        }
        args.set(pname, typed_value(value, param_types(tools, name, pname)));
      }
      json::Value fn = json::Value::object();
      fn.set("name", name);
      fn.set("arguments", json::dump(args));
      json::Value call = json::Value::object();
      call.set("id", call_id());
      call.set("type", "function");
      call.set("function", std::move(fn));
      out.push_back(std::move(call));
    }
    at = resume == std::string::npos ? std::string::npos : find_marker(content, kOpen, at_ok, resume);
  }
  if (out.size()) calls = std::move(out);
  return calls.is_null() ? content : before;
}

}  // namespace espetero
