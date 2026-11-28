// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// bitsandbytes NF4 (4-bit NormalFloat): the levels and the engine's block
// type for it (hf_source.h reads the checkpoints, gguf.h converts the blocks).
#pragma once

namespace espetero::native {

// Not a ggml type: NF4 repacked as blocks of 64 weights, the block's fp32
// absmax then bitsandbytes' 32 bytes of codes (the first weight in the high nibble).
inline constexpr int kGgmlNF4X = 1000;

// bitsandbytes' NF4 levels (its quant_map, the same in every file).
inline constexpr float kNF4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                                   -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                                   0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                                   0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

}  // namespace espetero::native
