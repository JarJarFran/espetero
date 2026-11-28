// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The end-to-end harness: black-box checks of a built `espetero` against real
// models, through its command line and its HTTP API (no Python, no engine
// linked in: a check sees what a user sees). One group of checks per feature
// (tests/e2e/g_*.cpp, registered with E2E_GROUP); build/e2e GROUP [options].
//
// Pieces: Results (graded checks and notes, written as JSON, exit 1 on a
// failed check), run() (a command with its output to a log, with a timeout),
// Server (`espetero serve` on a free port until /health answers 200), http()
// (HTTP/1.1 to 127.0.0.1: fixed, chunked and SSE bodies), the safetensors
// comparisons (tensor names, dtypes, shapes and bytes) and the plain request
// set every serving group records.
#pragma once

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../../src/util/json.h"

extern char** environ;

namespace e2e {

namespace json = espetero::json;
using json::Value;

// Each key and value of a JSON object (Object keeps them as two vectors).
template <class F>
inline void each(const Value& o, F&& f) {
  if (!o.is_object()) return;
  const auto& ob = o.as_object();
  for (size_t i = 0; i < ob.keys.size(); ++i) f(ob.keys[i], ob.vals[i]);
}

// ---- options: GROUP then --key value pairs (a flag without a value is "1")

struct Args {
  std::string group;
  std::map<std::string, std::vector<std::string>> kv;
  std::vector<std::string> pos;
  std::string get(const std::string& k, const std::string& def = "") const {
    auto it = kv.find(k);
    return it == kv.end() || it->second.empty() ? def : it->second.back();
  }
  std::vector<std::string> all(const std::string& k) const {
    auto it = kv.find(k);
    return it == kv.end() ? std::vector<std::string>{} : it->second;
  }
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string need(const std::string& k) const {
    if (!has(k)) throw std::runtime_error("--" + k + " is needed");
    return get(k);
  }
};

// ---- small file and string helpers

inline std::string read_file(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return "";
  std::string s;
  char buf[1 << 16];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
  std::fclose(f);
  return s;
}

inline bool write_file(const std::string& p, const std::string& s) {
  FILE* f = std::fopen(p.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
  return std::fclose(f) == 0 && ok;
}

inline bool exists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0;
}

inline bool is_dir(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline int64_t file_size(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 ? int64_t(st.st_size) : -1;
}

inline void mkdirs(const std::string& p) {
  std::string cur;
  for (size_t i = 0; i < p.size(); ++i) {
    cur += p[i];
    if ((p[i] == '/' && i > 0) || i + 1 == p.size()) ::mkdir(cur.c_str(), 0755);
  }
}

inline std::vector<std::string> list_dir(const std::string& d) {
  std::vector<std::string> out;
  if (DIR* dir = ::opendir(d.c_str())) {
    while (dirent* e = ::readdir(dir))
      if (e->d_name[0] != '.') out.emplace_back(e->d_name);
    ::closedir(dir);
  }
  std::sort(out.begin(), out.end());
  return out;
}

inline bool ends_with(const std::string& s, const std::string& t) {
  return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

inline bool contains(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }

inline std::string tail(const std::string& path, int lines = 6) {
  const std::string s = read_file(path);
  size_t pos = s.size();
  for (int n = 0; n <= lines && pos > 0;) {
    if (s[--pos] == '\n') ++n;
  }
  std::string t = s.substr(pos);
  for (char& c : t)
    if (c == '\r') c = '\n';
  return t;
}

inline std::string now_text() {
  std::time_t t = std::time(nullptr);
  char b[64];
  std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S %Z", std::localtime(&t));
  return b;
}

inline std::string short_text(const std::string& s, size_t n = 240) {
  return s.size() <= n ? s : s.substr(0, n) + "...";
}

// The newest snapshot of a repo in a Hugging Face cache ("" when there is none).
inline std::string hf_snapshot(const std::string& cache, const std::string& repo) {
  std::string dir = repo;
  for (size_t i; (i = dir.find('/')) != std::string::npos;) dir.replace(i, 1, "--");
  const std::string base = cache + "/models--" + dir + "/snapshots";
  const auto snaps = list_dir(base);
  return snaps.empty() ? "" : base + "/" + snaps.back();
}

inline std::string hf_cache() {
  if (const char* c = std::getenv("HF_HUB_CACHE"); c && *c) return c;
  if (const char* h = std::getenv("HF_HOME"); h && *h) return std::string(h) + "/hub";
  return std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/.cache/huggingface/hub";
}

// ---- results

class Results {
 public:
  bool check(const std::string& name, bool ok, const std::string& detail = "") {
    Value r = Value::object();
    r.set("check", Value(name));
    r.set("ok", Value(ok));
    r.set("detail", Value(short_text(detail, 4000)));
    rows_.push_back(std::move(r));
    if (!ok) failed_.push_back(name);
    std::printf("%s  %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : "  | ", short_text(detail, 600).c_str());
    std::fflush(stdout);
    ++graded_;
    return ok;
  }
  void info(const std::string& name, const std::string& detail) {
    Value r = Value::object();
    r.set("check", Value(name));
    r.set("ok", Value());
    r.set("detail", Value(short_text(detail, 4000)));
    rows_.push_back(std::move(r));
    std::printf("INFO  %s  | %s\n", name.c_str(), short_text(detail, 600).c_str());
    std::fflush(stdout);
  }
  int finish(const std::string& out_dir) {
    Value a = Value::array();
    for (auto& r : rows_) a.push_back(r);
    if (!out_dir.empty()) write_file(out_dir + "/results.json", json::dump(a) + "\n");
    std::printf("== %d/%d checks passed", graded_ - int(failed_.size()), graded_);
    for (size_t i = 0; i < failed_.size(); ++i) std::printf("%s%s", i ? ", " : ": FAIL ", failed_[i].c_str());
    std::printf("\n");
    return failed_.empty() && graded_ > 0 ? 0 : 1;
  }

 private:
  std::vector<Value> rows_;
  std::vector<std::string> failed_;
  int graded_ = 0;
};

// ---- processes

struct Proc {
  pid_t pid = -1;
};

// Spawn argv with stdout and stderr appended to `log` ("" = inherited), in `cwd` ("" = ours).
inline Proc spawn(const std::vector<std::string>& argv, const std::string& log, const std::string& cwd = "") {
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  if (!log.empty()) {
    posix_spawn_file_actions_addopen(&fa, 1, log.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
  }
  if (!cwd.empty()) posix_spawn_file_actions_addchdir_np(&fa, cwd.c_str());
  std::vector<char*> av;
  for (const auto& s : argv) av.push_back(const_cast<char*>(s.c_str()));
  av.push_back(nullptr);
  Proc p;
  if (posix_spawnp(&p.pid, av[0], &fa, nullptr, av.data(), environ) != 0) p.pid = -1;
  posix_spawn_file_actions_destroy(&fa);
  return p;
}

// Wait for a child; -1 on a timeout (the child is then killed), its exit code, or 128 + its signal.
inline int wait_for(Proc& p, double timeout_s = 0) {
  if (p.pid <= 0) return 127;
  const auto t0 = std::chrono::steady_clock::now();
  int st = 0;
  for (;;) {
    const pid_t r = ::waitpid(p.pid, &st, timeout_s > 0 ? WNOHANG : 0);
    if (r == p.pid) break;
    if (r < 0) return 127;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
      ::kill(p.pid, SIGKILL);
      ::waitpid(p.pid, &st, 0);
      p.pid = -1;
      return -1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  p.pid = -1;
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// A command to its log (the command line first, the exit code last); its exit code, -1 on a timeout.
inline int run(const std::vector<std::string>& argv, const std::string& log, double timeout_s = 7200, const std::string& cwd = "") {
  std::string head = "$";
  for (const auto& a : argv) head += " " + a;
  write_file(log, head + "\n");
  const auto t0 = std::chrono::steady_clock::now();
  Proc p = spawn(argv, log, cwd);
  const int rc = wait_for(p, timeout_s);
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (FILE* f = std::fopen(log.c_str(), "ab")) {
    std::fprintf(f, "\n[e2e] exit %d after %.1f s\n", rc, dt);
    std::fclose(f);
  }
  return rc;
}

// ---- HTTP/1.1 to 127.0.0.1

struct Reply {
  int status = 0;            // 0: no answer
  std::string body;          // the decoded body
  Value json;                // the body parsed, when it is JSON
  std::vector<Value> events; // SSE `data:` objects (stream requests)
  bool is_json = false;
};

inline bool send_all(int fd, const std::string& s) {
  for (size_t off = 0; off < s.size();) {
    const ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
    if (n <= 0) return false;
    off += size_t(n);
  }
  return true;
}

inline std::string dechunk(const std::string& b) {
  std::string out;
  size_t pos = 0;
  while (pos < b.size()) {
    const size_t eol = b.find("\r\n", pos);
    if (eol == std::string::npos) break;
    const size_t n = std::strtoul(b.substr(pos, eol - pos).c_str(), nullptr, 16);
    if (n == 0) break;
    out.append(b, eol + 2, n);
    pos = eol + 2 + n + 2;
  }
  return out;
}

inline Reply http(int port, const std::string& method, const std::string& path, const std::string& body = "",
                  double timeout_s = 900) {
  Reply r;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return r;
  timeval tv{int(timeout_s), 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(uint16_t(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    ::close(fd);
    return r;
  }
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST")
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  req += "\r\n" + body;
  if (!send_all(fd, req)) {
    ::close(fd);
    return r;
  }
  std::string raw;
  char buf[1 << 16];
  for (ssize_t n; (n = ::recv(fd, buf, sizeof buf, 0)) > 0;) raw.append(buf, size_t(n));
  ::close(fd);
  const size_t he = raw.find("\r\n\r\n");
  if (raw.compare(0, 5, "HTTP/") != 0 || he == std::string::npos) return r;
  r.status = std::atoi(raw.c_str() + raw.find(' ') + 1);
  std::string head = raw.substr(0, he);
  for (char& c : head) c = char(std::tolower(static_cast<unsigned char>(c)));
  r.body = contains(head, "transfer-encoding: chunked") ? dechunk(raw.substr(he + 4)) : raw.substr(he + 4);
  if (contains(head, "text/event-stream")) {
    size_t pos = 0;
    while (pos < r.body.size()) {
      size_t eol = r.body.find('\n', pos);
      if (eol == std::string::npos) eol = r.body.size();
      std::string line = r.body.substr(pos, eol - pos);
      pos = eol + 1;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data:", 0) != 0) continue;
      std::string d = line.substr(5);
      if (!d.empty() && d[0] == ' ') d.erase(0, 1);
      if (d == "[DONE]") break;
      try {
        r.events.push_back(json::parse(d));
      } catch (const std::exception&) {
      }
    }
  } else {
    try {
      r.json = json::parse(r.body);
      r.is_json = true;
    } catch (const std::exception&) {
    }
  }
  return r;
}

inline int free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = 0;
  ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
  socklen_t n = sizeof a;
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n);
  ::close(fd);
  return ntohs(a.sin_port);
}

// `BIN serve ARGS --port P`, ready when /health answers 200; stopped (SIGTERM, then SIGKILL) by stop() or the destructor.
class Server {
 public:
  Server(std::string bin, std::vector<std::string> args, std::string log, double timeout_s = 600)
      : bin_(std::move(bin)), args_(std::move(args)), log_(std::move(log)), timeout_(timeout_s) {}
  ~Server() { stop(); }
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // true when ready; false when the server exited or did not answer in time (`error` says which).
  bool start() {
    port_ = free_port();
    std::vector<std::string> argv{bin_, "serve"};
    argv.insert(argv.end(), args_.begin(), args_.end());
    argv.push_back("--port");
    argv.push_back(std::to_string(port_));
    std::string head = "$";
    for (const auto& a : argv) head += " " + a;
    write_file(log_, head + "\n");
    const auto t0 = std::chrono::steady_clock::now();
    proc_ = spawn(argv, log_);
    for (;;) {
      int st = 0;
      if (proc_.pid > 0 && ::waitpid(proc_.pid, &st, WNOHANG) == proc_.pid) {
        proc_.pid = -1;
        error = "exited with " + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st)) + ": " + tail(log_, 4);
        return false;
      }
      if (http(port_, "GET", "/health", "", 5).status == 200) break;
      load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (load_s > timeout_) {
        stop();
        error = "not ready in " + std::to_string(int(timeout_)) + " s: " + tail(log_, 4);
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  void stop() {
    if (proc_.pid <= 0) return;
    ::kill(proc_.pid, SIGTERM);
    if (wait_for(proc_, 30) == -1) error += " (killed)";
  }
  Reply post(const std::string& path, const Value& body, double timeout_s = 900) const {
    return http(port_, "POST", path, json::dump(body), timeout_s);
  }
  Reply get(const std::string& path) const { return http(port_, "GET", path); }
  int port() const { return port_; }
  std::string error;
  double load_s = 0;

 private:
  std::string bin_;
  std::vector<std::string> args_;
  std::string log_;
  double timeout_;
  int port_ = 0;
  Proc proc_;
};

// ---- JSON building and reading

inline Value obj(std::initializer_list<std::pair<std::string, Value>> kv) {
  Value o = Value::object();
  for (const auto& [k, v] : kv) o.set(k, v);
  return o;
}

inline Value arr(std::initializer_list<Value> xs) {
  Value a = Value::array();
  for (const auto& x : xs) a.push_back(x);
  return a;
}

inline Value msg(const std::string& role, const std::string& content) {
  return obj({{"role", Value(role)}, {"content", Value(content)}});
}

// The text of a chat completion (choices[0].message.content); "" when there is none.
inline std::string chat_text(const Reply& r) {
  if (!r.is_json) return "";
  const Value* ch = r.json.get("choices");
  if (!ch || !ch->is_array() || ch->size() == 0) return "";
  const Value* m = (*ch)[0].get("message");
  return m ? m->get_string("content", "") : "";
}

// The text of a streamed chat (deltas) or completion (text) reply.
inline std::string stream_text(const Reply& r, bool chat = true) {
  std::string out;
  for (const auto& e : r.events) {
    const Value* ch = e.get("choices");
    if (!ch || !ch->is_array() || ch->size() == 0) continue;
    if (chat) {
      if (const Value* d = (*ch)[0].get("delta")) out += d->get_string("content", "");
    } else {
      out += (*ch)[0].get_string("text", "");
    }
  }
  return out;
}

// An Anthropic /v1/messages reply's text blocks.
inline std::string messages_text(const Reply& r) {
  std::string out;
  if (const Value* c = r.is_json ? r.json.get("content") : nullptr; c && c->is_array())
    for (const auto& b : c->as_array())
      if (b.get_string("type", "") == "text") out += b.get_string("text", "");
  return out;
}

// A greedy completion: text, tokens and per-token logprobs (logprobs: 1).
struct Completion {
  int status = 0;
  std::string text;
  std::vector<std::string> tokens;
  std::vector<double> logprobs;
  bool operator==(const Completion& o) const { return text == o.text && tokens == o.tokens && logprobs == o.logprobs; }
};

inline Completion complete(const Server& s, const std::string& prompt, int max_tokens = 48, const Value* extra = nullptr) {
  Value b = obj({{"prompt", Value(prompt)}, {"max_tokens", Value(int64_t(max_tokens))}, {"temperature", Value(int64_t(0))},
                 {"logprobs", Value(int64_t(1))}});
  if (extra) each(*extra, [&](const std::string& k, const Value& v) { b.set(k, v); });
  const Reply r = s.post("/v1/completions", b);
  Completion c;
  c.status = r.status;
  if (r.status != 200 || !r.is_json) {
    c.text = "HTTP " + std::to_string(r.status) + ": " + short_text(r.body, 200);
    return c;
  }
  const Value& ch = (*r.json.get("choices"))[0];
  c.text = ch.get_string("text", "");
  if (const Value* lp = ch.get("logprobs"); lp && lp->is_object()) {
    if (const Value* t = lp->get("tokens"); t && t->is_array())
      for (const auto& x : t->as_array()) c.tokens.push_back(x.is_string() ? x.as_string() : "");
    if (const Value* t = lp->get("token_logprobs"); t && t->is_array())
      for (const auto& x : t->as_array()) c.logprobs.push_back(x.is_number() ? x.as_double() : 0.0);
  }
  return c;
}

inline Value completion_json(const Completion& c) {
  Value t = Value::array(), l = Value::array();
  for (const auto& x : c.tokens) t.push_back(Value(x));
  for (double x : c.logprobs) l.push_back(Value(x));
  return obj({{"text", Value(c.text)}, {"tokens", t}, {"logprobs", l}});
}

// Tokens two greedy replies share from the start.
inline size_t prefix_agree(const Completion& a, const Completion& b) {
  size_t n = 0;
  while (n < a.tokens.size() && n < b.tokens.size() && a.tokens[n] == b.tokens[n]) ++n;
  return n;
}

// Chat, greedy, thinking off (Qwen3.5's chat_template_kwargs), more fields from `extra`.
inline Reply chat(const Server& s, const Value& messages, int max_tokens = 200, const Value* extra = nullptr) {
  Value b = obj({{"messages", messages}, {"max_tokens", Value(int64_t(max_tokens))}, {"temperature", Value(int64_t(0))},
                 {"chat_template_kwargs", obj({{"enable_thinking", Value(false)}})}});
  if (extra) each(*extra, [&](const std::string& k, const Value& v) { b.set(k, v); });
  return s.post("/v1/chat/completions", b);
}

// ---- the plain request set (greedy): chat replies and completions with logprobs

inline const std::vector<std::pair<std::string, std::string>>& plain_chat() {
  static const std::vector<std::pair<std::string, std::string>> v = {
      {"count", "Count from 1 to 30, separated by commas. Output only the numbers."},
      {"haiku", "Write a haiku about the sea."},
      {"es", "\xC2\xBF" "Cu\xC3\xA1l es la capital de Francia? Responde en una frase."}};
  return v;
}

inline const std::vector<std::string>& plain_prompts() {
  static const std::vector<std::string> v = {"The capital of France is", "def fibonacci(n):", "In 1905, Albert Einstein published",
                                             "Unsloth makes fine-tuning"};
  return v;
}

inline Value plain_set(const Server& s, bool with_chat = true) {
  Value chat_v = Value::object(), comp_v = Value::object();
  if (with_chat)
    for (const auto& [name, text] : plain_chat()) {
      const Reply r = chat(s, arr({msg("user", text)}), 96);
      chat_v.set(name, Value(r.status == 200 ? chat_text(r) : "HTTP " + std::to_string(r.status)));
    }
  for (const auto& p : plain_prompts()) comp_v.set(p, completion_json(complete(s, p, 32)));
  return obj({{"chat", chat_v}, {"completions", comp_v}});
}

// ---- safetensors: names, dtypes, shapes, bytes

struct Tensor {
  std::string file, dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // absolute file offsets of the data
};

inline std::vector<std::string> st_files(const std::string& path) {
  if (!is_dir(path)) return {path};
  std::vector<std::string> out;
  for (const auto& n : list_dir(path))
    if (ends_with(n, ".safetensors")) out.push_back(path + "/" + n);
  return out;
}

// Every tensor of a file or of a directory's *.safetensors; `meta` gets the __metadata__ entries.
inline std::map<std::string, Tensor> st_index(const std::string& path, std::map<std::string, std::string>* meta = nullptr) {
  std::map<std::string, Tensor> idx;
  for (const auto& f : st_files(path)) {
    FILE* fp = std::fopen(f.c_str(), "rb");
    if (!fp) continue;
    uint64_t n = 0;
    if (std::fread(&n, 8, 1, fp) != 1 || n > (uint64_t(1) << 30)) {
      std::fclose(fp);
      continue;
    }
    std::string h(n, '\0');
    const bool ok = std::fread(h.data(), 1, n, fp) == n;
    std::fclose(fp);
    if (!ok) continue;
    const Value v = json::parse(h);
    each(v, [&](const std::string& k, const Value& t) {
      if (k == "__metadata__") {
        if (meta)
          each(t, [&](const std::string& mk, const Value& mv) { (*meta)[mk] = mv.is_string() ? mv.as_string() : json::dump(mv); });
        return;
      }
      Tensor x;
      x.file = f;
      x.dtype = t.get_string("dtype", "");
      for (const auto& d : t.get("shape")->as_array()) x.shape.push_back(d.as_int());
      const auto& off = t.get("data_offsets")->as_array();
      x.begin = 8 + n + uint64_t(off[0].as_int());
      x.end = 8 + n + uint64_t(off[1].as_int());
      idx[k] = std::move(x);
    });
  }
  return idx;
}

inline std::string st_bytes(const Tensor& t) {
  std::string b(t.end - t.begin, '\0');
  const int fd = ::open(t.file.c_str(), O_RDONLY);
  if (fd < 0) return "";
  size_t got = 0;
  while (got < b.size()) {
    const ssize_t n = ::pread(fd, b.data() + got, b.size() - got, off_t(t.begin + got));
    if (n <= 0) break;
    got += size_t(n);
  }
  ::close(fd);
  b.resize(got);
  return b;
}

inline uint64_t st_data_bytes(const std::map<std::string, Tensor>& idx) {
  uint64_t n = 0;
  for (const auto& [_, t] : idx) n += t.end - t.begin;
  return n;
}

// A tensor's values as floats (F32, F16, BF16); empty for another dtype.
inline std::vector<float> st_floats(const Tensor& t) {
  const std::string b = st_bytes(t);
  std::vector<float> v;
  if (t.dtype == "F32") {
    v.resize(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
  } else if (t.dtype == "BF16" || t.dtype == "F16") {
    v.resize(b.size() / 2);
    for (size_t i = 0; i < v.size(); ++i) {
      uint16_t h;
      std::memcpy(&h, b.data() + 2 * i, 2);
      if (t.dtype == "BF16") {
        const uint32_t u = uint32_t(h) << 16;
        std::memcpy(&v[i], &u, 4);
      } else {
        v[i] = float(*reinterpret_cast<const _Float16*>(&h));
      }
    }
  }
  return v;
}

struct NewTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  std::string bytes;
};

// Write a safetensors file (names sorted, header padded to 8 bytes).
inline bool st_write(const std::string& path, const std::map<std::string, NewTensor>& ts,
                     const std::map<std::string, std::string>& meta = {}) {
  Value h = Value::object();
  if (!meta.empty()) {
    Value m = Value::object();
    for (const auto& [k, v] : meta) m.set(k, Value(v));
    h.set("__metadata__", m);
  }
  uint64_t off = 0;
  for (const auto& [k, t] : ts) {
    Value sh = Value::array();
    for (int64_t d : t.shape) sh.push_back(Value(d));
    h.set(k, obj({{"dtype", Value(t.dtype)}, {"shape", sh}, {"data_offsets", arr({Value(off), Value(off + t.bytes.size())})}}));
    off += t.bytes.size();
  }
  std::string hs = json::dump(h);
  while (hs.size() % 8) hs += ' ';
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const uint64_t n = hs.size();
  bool ok = std::fwrite(&n, 8, 1, f) == 1 && std::fwrite(hs.data(), 1, hs.size(), f) == hs.size();
  for (const auto& [_, t] : ts) ok = ok && std::fwrite(t.bytes.data(), 1, t.bytes.size(), f) == t.bytes.size();
  return std::fclose(f) == 0 && ok;
}

// A 2-D F32 tensor transposed ([r, c] -> [c, r]).
inline NewTensor transpose_f32(const Tensor& t) {
  const std::vector<float> v = st_floats(t);
  const int64_t r = t.shape.at(0), c = t.shape.at(1);
  std::vector<float> o(v.size());
  for (int64_t i = 0; i < r; ++i)
    for (int64_t j = 0; j < c; ++j) o[size_t(j * r + i)] = v[size_t(i * c + j)];
  NewTensor n{"F32", {c, r}, std::string(reinterpret_cast<const char*>(o.data()), o.size() * 4)};
  return n;
}

inline bool copy_file(const std::string& from, const std::string& to) { return write_file(to, read_file(from)); }

// `espetero quantize ARGS` to OUT/q-NAME.log: the exit code and the log.
inline std::pair<int, std::string> quantize(const std::string& b, const std::string& out, const std::string& name,
                                            std::vector<std::string> a, const std::string& cwd = "") {
  a.insert(a.begin(), {b, "quantize"});
  const std::string log = out + "/q-" + name + ".log";
  const int rc = run(a, log, 7200, cwd);
  return {rc, read_file(log)};
}

inline Value json_file(const std::string& p) {
  try {
    return json::parse(read_file(p));
  } catch (const std::exception&) {
    return Value();
  }
}

struct StDiff {
  size_t a = 0, b = 0, only_a = 0, only_b = 0, differ = 0;
  std::vector<std::string> examples;
  bool same() const { return a > 0 && only_a == 0 && only_b == 0 && differ == 0; }
  std::string text() const {
    std::string s = std::to_string(a) + " / " + std::to_string(b) + " tensors, only in one " + std::to_string(only_a) + " / " +
                    std::to_string(only_b) + ", differ " + std::to_string(differ);
    for (size_t i = 0; i < examples.size() && i < 6; ++i) s += (i ? ", " : ": ") + examples[i];
    return s;
  }
};

// Tensor by tensor; `subset`: only the tensors of `a` (a partial checkpoint against a whole one).
inline StDiff st_compare(const std::string& a, const std::string& b, bool subset = false) {
  const auto A = st_index(a), B = st_index(b);
  StDiff d;
  d.a = A.size();
  d.b = B.size();
  for (const auto& [k, ta] : A) {
    auto it = B.find(k);
    if (it == B.end()) {
      ++d.only_a;
      d.examples.push_back(k);
      continue;
    }
    if (ta.dtype != it->second.dtype || ta.shape != it->second.shape || st_bytes(ta) != st_bytes(it->second)) {
      ++d.differ;
      d.examples.push_back(k);
    }
  }
  if (!subset)
    for (const auto& [k, _] : B)
      if (!A.count(k)) {
        ++d.only_b;
        d.examples.push_back(k);
      }
  return d;
}

// ---- groups

using GroupFn = std::function<int(const Args&)>;

inline std::map<std::string, std::pair<std::string, GroupFn>>& groups() {
  static std::map<std::string, std::pair<std::string, GroupFn>> g;
  return g;
}

struct Register {
  Register(const char* name, const char* help, GroupFn fn) { groups()[name] = {help, std::move(fn)}; }
};

#define E2E_CAT2(a, b) a##b
#define E2E_CAT(a, b) E2E_CAT2(a, b)
// E2E_GROUP("name", "one line of help") { ... return results.finish(out); }  (the body sees `const Args& args`)
#define E2E_GROUP(name, help)                                                                            \
  static int E2E_CAT(e2e_group_, __LINE__)(const ::e2e::Args& args);                                    \
  static ::e2e::Register E2E_CAT(e2e_reg_, __LINE__)(name, help, E2E_CAT(e2e_group_, __LINE__));          \
  static int E2E_CAT(e2e_group_, __LINE__)(const ::e2e::Args& args)

// The output directory of a run (--out, created) and the espetero binary (--bin, default build/espetero).
inline std::string out_dir(const Args& a) {
  const std::string o = a.get("out", "build/e2e-out/" + a.group);
  mkdirs(o);
  return o;
}

inline std::string bin(const Args& a) {  // absolute: commands may run in another directory
  const std::string b = a.get("bin", "build/espetero");
  char rp[PATH_MAX];
  return ::realpath(b.c_str(), rp) ? std::string(rp) : b;
}

// Where big files go (checkpoints, captures): --tmp, else $E2E_TMP/GROUP-PID, else $TMPDIR/espetero-e2e-GROUP-PID.
inline std::string tmp_dir(const Args& a) {
  std::string t = a.get("tmp", "");
  if (t.empty()) {
    const char* e = std::getenv("E2E_TMP");
    const char* td = std::getenv("TMPDIR");
    t = (e && *e) ? std::string(e) + "/" + a.group + "-" + std::to_string(::getpid())
                  : std::string(td && *td ? td : "/tmp") + "/espetero-e2e-" + a.group + "-" + std::to_string(::getpid());
  }
  mkdirs(t);
  return t;
}

// Serve arguments every group uses: greedy comparisons need the undrafted path.
inline std::vector<std::string> serve_args(const std::string& model, std::vector<std::string> extra = {}) {
  std::vector<std::string> v{"--model", model, "--context", "4096", "--users", "1", "--no-webui", "--speculation", "off"};
  v.insert(v.end(), extra.begin(), extra.end());
  return v;
}

// A tag for a model path: its Hugging Face repo (org--name) or its directory name.
inline std::string model_tag(const std::string& path) {
  std::string p = path;
  while (!p.empty() && p.back() == '/') p.pop_back();
  const size_t s = p.find("/snapshots/");
  if (s != std::string::npos) {
    const size_t m = p.rfind("/models--", s);
    if (m != std::string::npos) return p.substr(m + 9, s - m - 9);
  }
  const size_t b = p.rfind('/');
  return b == std::string::npos ? p : p.substr(b + 1);
}

}  // namespace e2e
