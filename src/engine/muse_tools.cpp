// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B) replies and tool calls,
// apart from chat.cpp so they are tested without the engine (tests/reply_test.cpp).
//
// The template writes an assistant turn as a run of messages, each
//   <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>
// the last one ending in <|eot|> (an end-of-turn token: generation stops
// there). The generation prompt ends with "<|start|>assistant", so a reply
// starts with its first message's header (" to=self"). The recipient says
// what a body is: "self" private reasoning, "commentary" text for the user
// while the turn goes on, "user" the answer that ends the turn; any other
// name is a function, whose body is one call:
//   <atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="P">VALUE</atem:parameter>
//   ...
//   </atem:invoke>
//   </atem:function_calls>
// A VALUE is a string as is, any other value as JSON (tojson); the names in
// the tags are attribute-escaped (&amp; &quot; &#39; &lt; &gt;), the one in the
// header only has "<|" broken and newlines blanked. Parallel calls are
// consecutive messages, one call each. The markers count only where the model
// generated their tokens (<|start|>, <|message|>, <|eom|>, <|eot|> are special
// tokens; the template breaks "<|" in text it renders into "< |").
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

// The declared JSON Schema types of parameter `p` of function `fn` (as minicpm_tools.cpp reads them).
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
    if (!f) f = &t;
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
  return std::find(v.begin(), v.end(), std::string(s)) != v.end();
}

// A value as the template wrote it: a string, or JSON for the declared non-string types (undeclared: JSON
// when it parses).
json::Value typed_value(const std::string& value, const std::vector<std::string>& types) {
  if (types.size() == 1 && types[0] == "string") return json::Value(value);
  json::Value parsed;
  try {
    parsed = json::parse(value);
  } catch (...) {
    return json::Value(value);
  }
  if (types.empty()) return parsed.is_string() ? json::Value(value) : parsed;
  if (!has(types, "string")) return parsed;
  const bool fits = (parsed.is_null() && has(types, "null")) || (parsed.is_bool() && has(types, "boolean")) ||
                    (parsed.is_int() && (has(types, "integer") || has(types, "number"))) ||
                    (parsed.is_number() && !parsed.is_int() && has(types, "number")) ||
                    (parsed.is_object() && has(types, "object")) || (parsed.is_array() && has(types, "array"));
  return fits ? parsed : json::Value(value);
}

// esc_attr's entities undone.
std::string unescape_attr(const std::string& s) {
  if (s.find('&') == std::string::npos) return s;
  static const std::pair<const char*, char> ents[] = {{"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
  std::string out;
  for (size_t i = 0; i < s.size();) {
    bool hit = false;
    if (s[i] == '&')
      for (const auto& [e, c] : ents)
        if (s.compare(i, std::char_traits<char>::length(e), e) == 0) {
          out.push_back(c);
          i += std::char_traits<char>::length(e);
          hit = true;
          break;
        }
    if (!hit) out.push_back(s[i++]);
  }
  return out;
}

const std::string kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>",
                  kEnd = "<|end_of_text|>";

// The recipient a header names: "to=NAME" (after "assistant"); "" when none.
std::string recipient_of(const std::string& header) {
  const size_t t = header.find("to=");
  if (t == std::string::npos) return "";
  size_t e = t + 3;
  while (e < header.size() && header[e] != ' ' && header[e] != '\t' && header[e] != '\n') ++e;
  return header.substr(t + 3, e - t - 3);
}

}  // namespace

bool muse_tool_template(const std::string& src) {
  return src.find("<atem:function_calls>") != std::string::npos && src.find("<|start|>assistant") != std::string::npos;
}

const ChatMarkers& muse_markers() {
  // Reasoning and content are read from the messages (muse_reply), not from markers; the turn header
  // "<|start|>" "assistant" anchors the prompt checkpoint, "<|start|>" "system" the system one.
  static const ChatMarkers m = [] {
    ChatMarkers k;
    k.tool_open = "<atem:function_calls>";
    k.tool_close = "</atem:function_calls>";
    k.turn = "<|start|>";
    k.assistant = "assistant";
    k.system = "system";
    k.muse = true;
    return k;
  }();
  return m;
}

std::string muse_forced_call(const std::string& name) {
  if (name.empty()) return kStart + "assistant to=";
  std::string attr;
  for (char c : name) {
    switch (c) {
      case '&': attr += "&amp;"; break;
      case '"': attr += "&quot;"; break;
      case '\'': attr += "&#39;"; break;
      case '<': attr += "&lt;"; break;
      case '>': attr += "&gt;"; break;
      default: attr.push_back(c);
    }
  }
  return kStart + "assistant to=" + name + kMessage + "<atem:function_calls>\n<atem:invoke name=\"" + attr + "\">\n";
}

const std::vector<std::string>& muse_control_tokens() {
  static const std::vector<std::string> t = {kStart, kMessage, kEom, kEot, kEnd};
  return t;
}

MuseReply muse_reply(const std::string& text, const std::vector<size_t>* marks) {
  // The first of the control markers `which` at or after `from` (only where generated, with `marks`).
  auto find = [&](const std::string& m, size_t from) { return find_marker(text, m, marks, from); };
  auto first = [&](std::initializer_list<const std::string*> which, size_t from) {
    size_t best = std::string::npos;
    for (const std::string* m : which) best = std::min(best, find(*m, from));
    return best;
  };
  // Past the end marker at `p` (<|eom|>, <|eot|> or <|end_of_text|>); `p` at a <|start|> or elsewhere stays.
  auto past_end = [&](size_t p) {
    for (const std::string* m : {&kEom, &kEot, &kEnd})
      if (text.compare(p, m->size(), *m) == 0) return p + m->size();
    return p;
  };
  MuseReply r;
  bool any_reasoning = false;
  auto add_content = [&](const std::string& body) {
    if (body.empty()) return;
    if (!r.content.empty()) r.content += "\n\n";
    r.content += body;
  };
  size_t p = 0;
  for (bool head = true; p < text.size(); head = false) {
    size_t h0 = p;
    if (!head) {
      const size_t s = find(kStart, p);
      if (s != p) {
        // Text between messages (not in the format): content, up to the next message.
        const size_t stop = s == std::string::npos ? text.size() : s;
        add_content(text.substr(p, stop - p));
        if (s == std::string::npos) break;
      }
      h0 = s + kStart.size();
    }
    // The header up to <|message|>: one still being written (its recipient unknown) is held back;
    // one cut by another header or an end marker is no message, dropped.
    const size_t m = find(kMessage, h0);
    const size_t cut = first({&kStart, &kEom, &kEot, &kEnd}, h0);
    if (m == std::string::npos && cut == std::string::npos) {
      r.held += text.size() - (head ? p : h0 - kStart.size());
      break;
    }
    if (m == std::string::npos || (cut != std::string::npos && cut < m)) {
      p = past_end(cut);
      continue;
    }
    const std::string to = recipient_of(text.substr(h0, m - h0));
    const size_t b0 = m + kMessage.size();
    const size_t e = first({&kStart, &kEom, &kEot, &kEnd}, b0);
    std::string body = text.substr(b0, (e == std::string::npos ? text.size() : e) - b0);
    if (to == "self" || to == "analysis") {
      if (any_reasoning) r.reasoning += "\n\n";
      r.reasoning += body;
      any_reasoning = true;
    } else if (to.empty() || to == "user" || to == "commentary" || to == "final") {
      add_content(body);
    } else {
      // A call: its body from the first non-blank character, where parse_muse_tool_calls looks for it.
      body.erase(0, std::min(body.size(), body.find_first_not_of(" \t\n")));
      if (!r.content.empty()) r.content += "\n\n";
      r.tool_at.push_back(r.content.size());
      r.content += body;
      r.tool_to.push_back(to);
    }
    if (e == std::string::npos) break;
    p = past_end(e);
  }
  return r;
}

std::string parse_muse_tool_calls(const std::string& content, const json::Value& tools, json::Value& calls,
                                  const std::vector<size_t>* at_ok) {
  calls = json::Value();
  static const std::string kCalls = "<atem:function_calls>", kCallsEnd = "</atem:function_calls>",
                           kInvoke = "<atem:invoke name=\"", kInvokeEnd = "</atem:invoke>",
                           kParam = "<atem:parameter name=\"", kParamEnd = "</atem:parameter>";
  size_t at = find_marker(content, kCalls, at_ok);
  if (at == std::string::npos) return content;
  std::string before = content.substr(0, at);
  while (!before.empty() && (before.back() == '\n' || before.back() == ' ')) before.pop_back();
  json::Value out = json::Value::array();
  while (at != std::string::npos) {
    size_t cend = content.find(kCallsEnd, at);
    if (cend == std::string::npos) cend = content.size();
    size_t p = at + kCalls.size();
    while (true) {
      const size_t i0 = content.find(kInvoke, p);
      if (i0 == std::string::npos || i0 >= cend) break;
      const size_t n1 = content.find('"', i0 + kInvoke.size());
      if (n1 == std::string::npos || n1 >= cend) break;
      const std::string name = unescape_attr(content.substr(i0 + kInvoke.size(), n1 - i0 - kInvoke.size()));
      size_t iend = content.find(kInvokeEnd, n1);
      if (iend == std::string::npos || iend > cend) iend = cend;
      size_t q = content.find('>', n1);
      json::Value args = json::Value::object();
      while (q != std::string::npos && q < iend) {
        const size_t a0 = content.find(kParam, q);
        if (a0 == std::string::npos || a0 >= iend) break;
        const size_t a1 = content.find('"', a0 + kParam.size());
        if (a1 == std::string::npos || a1 >= iend) break;
        const std::string pname = unescape_attr(content.substr(a0 + kParam.size(), a1 - a0 - kParam.size()));
        const size_t gt = content.find('>', a1);
        if (gt == std::string::npos || gt >= iend) break;
        // Up to </atem:parameter>; an unclosed value (a reply cut short) up to the next parameter or the call's end.
        size_t v1 = content.find(kParamEnd, gt + 1);
        if (v1 == std::string::npos || v1 > iend) {
          v1 = std::min(content.find(kParam, gt + 1), iend);
          q = v1;
        } else {
          q = v1 + kParamEnd.size();
        }
        args.set(pname, typed_value(content.substr(gt + 1, v1 - gt - 1), param_types(tools, name, pname)));
      }
      json::Value fn = json::Value::object();
      fn.set("name", name);
      fn.set("arguments", json::dump(args));
      json::Value call = json::Value::object();
      call.set("id", call_id());
      call.set("type", "function");
      call.set("function", std::move(fn));
      out.push_back(std::move(call));
      if (iend >= cend) break;
      p = iend + kInvokeEnd.size();
    }
    if (cend >= content.size()) break;
    at = find_marker(content, kCalls, at_ok, cend + kCallsEnd.size());
  }
  if (!out.size()) return content;
  calls = std::move(out);
  return before;
}

}  // namespace espetero
