// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Token counts of /v1/decisions requests as the engine plans them, in the
// default layout and in "shared_options", without a model (tokenizer and chat
// template only). For a recorded run (one request body per line, in the order
// sent) it adds up what the engine computes, the way Engine::decide and the
// prefix cache do: the first request with a given prefix computes its prefix
// past the shared header checkpoint; a later request with the same prefix
// reuses it; every request computes its stem and its leaves.
//
//   build/decision_tokens <model dir> <bodies.jsonl> [pairs]
// bodies.jsonl: one JSON object per line, the body itself or {"body": {...}}.
// Prints one JSON line per layout: requests, fields, prefix/stem/leaf/suffix
// sums, computed tokens, computed per pair (if pairs is given) and the largest
// stem + leaves of one request (the rows its tree needs in one pass).
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>

#include "../src/engine/decisions.h"
#include "../src/engine/engine.h"
#include "../src/tmpl/tmpl.h"
#include "../src/tok/tokenizer.h"

using namespace espetero;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: decision_tokens <model dir> <bodies.jsonl> [pairs]\n");
    return 2;
  }
  const double pairs = argc > 3 ? std::stod(argv[3]) : 0;
  auto tok = Tokenizer::from_hf_dir(argv[1]);
  auto tpl = tmpl::Template::parse(tok->chat_template());
  std::vector<Label> labels = make_labels(*tok);
  DecisionPromptBuilder b(*tok, *tpl, labels, "");
  const size_t header = b.header().size();
  std::vector<json::Value> bodies;
  {
    std::ifstream f(argv[2]);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      json::Value v = json::parse(line);
      const json::Value* inner = v.get("body");
      bodies.push_back(inner ? *inner : v);
    }
  }
  for (const char* layout : {"default", "shared_options"}) {
    std::set<std::vector<int32_t>> seen;
    size_t n = 0, fields = 0, prefix = 0, prefix_computed = 0, stem = 0, leaves = 0, suffixes = 0, max_rows = 0;
    size_t hits = 0;
    for (json::Value body : bodies) {
      body.set("layout", layout);
      DecisionRequest r = parse_decision_request(body);
      DecisionPlan p = b.plan(r, 0);
      ++n;
      fields += r.fields.size();
      prefix += p.prefix.size();
      if (seen.insert(p.prefix).second) {
        bool continues = p.prefix.size() >= header && std::equal(b.header().begin(), b.header().end(), p.prefix.begin());
        prefix_computed += p.prefix.size() - (continues ? header : 0);
      } else {
        ++hits;
      }
      size_t rows = p.stem.size();
      for (const auto& l : p.leaves) rows += l.size();
      for (const auto& s : p.suffixes) suffixes += s.size();
      stem += p.stem.size();
      leaves += rows - p.stem.size();
      max_rows = std::max(max_rows, rows);
    }
    const size_t computed = prefix_computed + stem + leaves;
    std::printf("{\"layout\": \"%s\", \"requests\": %zu, \"fields\": %zu, \"header\": %zu, \"prefix_tokens\": %zu, "
                "\"distinct_prefixes\": %zu, \"prefix_hits\": %zu, \"prefix_computed\": %zu, \"stem\": %zu, \"leaves\": %zu, "
                "\"suffixes\": %zu, \"computed\": %zu, \"leaf_per_field\": %.2f, \"computed_per_pair\": %.4f, "
                "\"max_rows_per_request\": %zu}\n",
                layout, n, fields, header, prefix, seen.size(), hits, prefix_computed, stem, leaves, suffixes, computed,
                fields ? double(leaves) / double(fields) : 0.0, pairs > 0 ? double(computed) / pairs : 0.0, max_rows);
  }
  return 0;
}
