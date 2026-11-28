// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// build/e2e GROUP [--key value ...]: one group of end-to-end checks against a
// built espetero and real models (tests/e2e/harness.h). `build/e2e list`
// names the groups. Exit 0 when every graded check passed, 1 otherwise, 2 on
// a usage error. Run model-loading groups through gputurn.
#include <cstdio>

#include "harness.h"

int main(int argc, char** argv) {
  e2e::Args a;
  if (argc < 2 || std::string(argv[1]) == "list" || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
    std::printf("usage: build/e2e GROUP [--bin build/espetero] [--out DIR] [--key value ...]\ngroups:\n");
    for (const auto& [name, g] : e2e::groups()) std::printf("  %-12s %s\n", name.c_str(), g.first.c_str());
    return argc < 2 ? 2 : 0;
  }
  a.group = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) {
      a.pos.push_back(k);
      continue;
    }
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
      a.kv[k].push_back(argv[++i]);
    else
      a.kv[k].push_back("1");
  }
  auto it = e2e::groups().find(a.group);
  if (it == e2e::groups().end()) {
    std::fprintf(stderr, "e2e: no group %s (build/e2e list)\n", a.group.c_str());
    return 2;
  }
  std::printf("[e2e] %s start %s\n", a.group.c_str(), e2e::now_text().c_str());
  std::fflush(stdout);
  try {
    const int rc = it->second.second(a);
    std::printf("[e2e] %s end %s rc %d\n", a.group.c_str(), e2e::now_text().c_str(), rc);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "e2e %s: %s\n", a.group.c_str(), e.what());
    return 2;
  }
}
