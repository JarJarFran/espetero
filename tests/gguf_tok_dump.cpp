// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// A GGUF vocabulary's token ids for each line of a JSON-lines file of strings, one JSON array per line
// on stdout, for comparing Tokenizer::from_gguf with the model's Hugging Face tokenizer (parse_special
// as `tokenizers`' default: added tokens written in the text are split as tokens).
//
//   make build/gguf_tok_dump && build/gguf_tok_dump MODEL.gguf STRINGS.jsonl > IDS.jsonl
#include <cstdio>
#include <fstream>
#include <string>

#include "../src/tok/tokenizer.h"
#include "../src/util/json.h"

using namespace espetero;

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s MODEL.gguf STRINGS.jsonl\n", argv[0]);
    return 2;
  }
  const auto tok = Tokenizer::from_gguf(argv[1]);
  std::ifstream in(argv[2]);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const json::Value v = json::parse(line);
    std::string out = "[";
    for (const int32_t id : tok->encode(v.as_string(), true)) out += (out.size() > 1 ? "," : "") + std::to_string(id);
    std::printf("%s]\n", out.c_str());
  }
  return 0;
}
