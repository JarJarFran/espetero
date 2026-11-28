// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// espetero inspect PATH: what a model directory or GGUF file holds, read from
// its metadata only (config.json, the safetensors headers, the GGUF header and
// tensor table, every part of a split GGUF). No weights are read and the GPU
// is not used.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../util/json.h"

namespace espetero::inspect {

// The tensors of one storage format: "MLX affine 4-bit, group 64",
// "EQ 4-bit", "GGUF Q6_K", "BF16", ...
struct Row {
  std::string format;
  int64_t tensors = 0;
  int64_t params = 0;  // weights (quantized tensors: their unpacked element count)
  int64_t bytes = 0;   // stored bytes, scales and biases included (GGUF: 0 for a type of unknown size)
  double bpw() const { return params ? double(bytes) * 8.0 / double(params) : 0.0; }
};

struct Report {
  std::string path;
  std::string kind;   // "MLX" or "GGUF"
  std::string arch;   // MLX model_type (text_config's first), GGUF general.architecture
  bool supported = false;
  std::string why;    // the loader's message when it is not supported
  std::vector<Row> rows;  // by format, largest first
  int64_t params = 0, bytes = 0;
  bool mtp = false, vision = false;  // GGUF: in the file, or a projector / MTP head the engine finds next to it
  int eq_version = 0;     // config.json eq_format (0: not an EQ checkpoint)
  std::string eq_preset, eq_rules;
  int files = 0;          // weight files (*.safetensors, the GGUF parts)
  int64_t file_bytes = 0; // their size on disk
  double bpw() const { return params ? double(bytes) * 8.0 / double(params) : 0.0; }
};

// An MLX directory or a .gguf file (a split model's any part). A GGUF's
// projector and MTP head are `mmproj` / `mtp` when given (a repo id's, from
// the hub resolution), else the ones the engine finds next to it. Throws
// std::runtime_error.
Report inspect_path(const std::string& path, const std::string& mmproj = "", const std::string& mtp = "");
std::string text(const Report& r);
json::Value to_json(const Report& r);

// espetero inspect PATH|ORG/NAME[:QUANT] [--json]; `args` follow "inspect".
// A repo id is looked up in the local Hugging Face cache only (never downloaded).
int cmd_inspect(int argc, char** argv);

}  // namespace espetero::inspect
