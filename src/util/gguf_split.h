// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// GGUF models split in parts by llama.cpp's gguf-split (the files unsloth and
// others publish for models over ~50 GB): PREFIX-00001-of-00003.gguf ...
// PREFIX-00003-of-00003.gguf. The first part holds the metadata (and the
// tokenizer); every part holds a share of the tensors. Names only: nothing
// here touches the file system.
#pragma once

#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace espetero::gguf_split {

struct Name {
  std::string prefix;  // the path without "-NNNNN-of-MMMMM.gguf"
  int no = 0;          // 1-based part number
  int count = 0;       // number of parts
};

// true when `path` ends in llama.cpp's part suffix -%05d-of-%05d.gguf (any
// letter case of ".gguf"), with 1 <= no <= count.
inline bool parse(const std::string& path, Name& out) {
  static const size_t kSuffix = 15 + 5;  // "-00001-of-00003" + ".gguf"
  if (path.size() <= kSuffix) return false;
  std::string ext = path.substr(path.size() - 5);
  for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
  if (ext != ".gguf") return false;
  const std::string t = path.substr(path.size() - kSuffix, 15);
  if (t[0] != '-' || t.compare(6, 4, "-of-") != 0) return false;
  for (size_t i : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14})
    if (!std::isdigit(static_cast<unsigned char>(t[i]))) return false;
  const int no = std::atoi(t.c_str() + 1), count = std::atoi(t.c_str() + 10);
  if (no < 1 || count < 1 || no > count) return false;
  out.prefix = path.substr(0, path.size() - kSuffix);
  out.no = no;
  out.count = count;
  return true;
}

// Part `no` (1-based) of a split model, with the first part's ".gguf" spelling.
inline std::string part(const Name& n, int no) {
  char b[32];
  std::snprintf(b, sizeof(b), "-%05d-of-%05d.gguf", no, n.count);
  return n.prefix + b;
}

// Every part of the model `path` names, in order; {path} when it is not split.
inline std::vector<std::string> parts(const std::string& path) {
  Name n;
  if (!parse(path, n) || n.count == 1) return {path};
  std::vector<std::string> out;
  for (int i = 1; i <= n.count; ++i) out.push_back(part(n, i));
  // Keep the caller's spelling of the extension for its own part.
  out[size_t(n.no - 1)] = path;
  return out;
}

// The first part (metadata, tokenizer): `path` itself when it is not split.
inline std::string first(const std::string& path) { return parts(path)[0]; }

}  // namespace espetero::gguf_split
