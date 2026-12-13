# MiniCPM5 MoE (`minicpm5_moe`) — port notes

OpenBMB's MiniCPM5-15B-A2.5B (https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B, revision 7fb38b9e, Apache-2.0):
15 B parameters, 2.5 B active per token. Espetero serves it from the BF16 release (by repo id or path) and from
the EQ / MLX checkpoints `espetero quantize` writes, text only, with thinking and tool calls.

## 1. Model

- 28 layers, D 2048, vocab 130560, RMSNorm eps 1e-6 (weight × x, no +1), pre-norm, untied LM head, no
  embedding scale. RoPE theta 5e6 over the whole 128-dim head (rotate-half pairs (d, d + 64)), positions only.
- **Attention, every layer**: 32 query heads, 2 KV heads (GQA 16), head 128, no q/k norm, no bias, scale 1/√128.
  The checkpoint's `q_proj` is transformers' `q_gate_proj` [2 × 32 × 128, 2048]: per head, 128 query rows then
  128 gate rows. The attention output is multiplied by sigmoid(gate) before `o_proj`.
- **MLP**: layer 0 (`first_k_dense_replace` 1) is a SwiGLU MLP of 8192. Layers 1-27: 160 routed SwiGLU experts of
  512 and one ungated shared expert of 512. Router: fp32 logits, scores = sigmoid, chosen by
  scores + `e_score_correction_bias` (one group), top 16; weights = the chosen scores / (their sum + 1e-20) ×
  3.66 (`routed_scaling_factor`).
- End of turn: `<|im_end|>` (130073) and `</s>` (1), as `generation_config.json`.

## 2. Engine

The layers run on the Qwen3-Omni forest path (`run_forest`'s planner, `Q3PassIn`), with their own encoder
(`src/model/impl/minicpm5.h`):

| Step | Kernel |
|:--|:--|
| q_gate / k / v projection | one fused GEMM (`in_proj`, rows [q_gate 8192 \| k 256 \| v 256]) |
| q, k RoPE, q × 1/√128, fp16 rows | `mcp5_attn_prep128` (89_minicpm5.metal) |
| forest attention, prompt passes | `g4_attention128_g8s2`: Gemma 4's kernel at 128-dim heads, two threadgroups of 8 query heads per KV head |
| forest attention, decode | `g4_attention_dec128_g8s2` (`g4_attention_dec` now takes SPLIT, as `g4_attention` did) |
| output gate | `mcp5_gate`: O × sigmoid(gate), the gate read from the projection rows |
| router | `ling_route` (88_ling.metal: sigmoid + bias selection, renormalized, × scale) |
| experts | `moe_sort` and the grouped MoE GEMVs (SwiGLU epilogue) |
| shared expert / dense MLP | `shared_mlp_in` + the down GEMM |
| combine and next layer's norm | `q3m_moe_out` |

No MTP head (prompt-lookup drafts only), no verify-commit. The BF16 release loads through `HFSource` (HF names
kept, the per-expert tensors stacked into `switch_mlp`); its routed experts run as 8-bit copies unless
`ESPETERO_EXPERTS_F16=1` (exact fp16, for parity and calibration). `ESPETERO_MCP5_DUMP=DIR` writes the residual rows
after every layer of each multi-row pass; `ESPETERO_MCP5_LAYERS=N` runs the first N layers.

## 3. Text side

- Tokenizer: byte-level BPE with a three-step pre-tokenizer (digit runs of at most three, then a Qwen2-like
  split, then ByteLevel), recognized as `"minicpm5"` (`src/tok/pretok.cpp`); 37330 of 37330 strings encode and
  decode as `tokenizers` 0.23.2 does.
- Chat template: thinking on by default (the generation prompt ends in `<think>\n`); `enable_thinking: false`
  renders an empty `<think>\n\n</think>\n\n`. The template's 606 fixtures render as transformers does, and 17
  chat prompts tokenize to transformers' `apply_chat_template` ids (`tests/minicpm_test.cpp`).
- Tool calls: `<function name="NAME"><param name="P">VALUE</param></function>` (values plain or in CDATA),
  parsed into OpenAI tool calls with values typed from the tools' schemas (`src/engine/minicpm_tools.cpp`);
  `tool_choice` `"required"` or a named function prefills the call's opening.

## 4. Checks

- `tools/minicpm5_ref.py`: a numpy fp32 transcription of transformers' `modeling_minicpm5_moe.py`, read as a
  specification and never run. `tools/minicpm5_mlx_ref.py`: its MLX port, batched over windows, for the KLD
  reference. On a tiny random checkpoint with the release's attention geometry (GQA 16, 3 layers) the two agree
  within 1e-5, and the engine (fp16 experts) matches every prefill, decode, tree, verify and split row's argmax
  (76 of 76) with max |logit difference| 2.3e-3 and KL at most 5e-5.
- The release (BF16, its routed experts as 8-bit copies, M1 Max, 12 Dec 2026), against `tools/minicpm5_ref.py`
  on the same BF16 shards: two prompts (a 64-token paragraph, a 27-token chat with thinking), 104 rows over
  prefill, decode, tree, verify and split passes: argmax equal on all 104, KL at most 0.028 (at a 0.36-nat
  margin), residual rows after each layer within 0.04 % to 1.9 % relative RMS, growing with depth. With exact
  fp16 experts (`ESPETERO_EXPERTS_F16=1`) the rows stay within 0.03-0.05 % through layer 6, then the difference
  grows in steps (layers 7, 12, 16, 18 and 21) to 1.5 % at layer 26, and 103 of 104 argmax agree (one flip at a
  0.36-nat margin, KL 0.028 on that row, the same row where the 8-bit arm has its worst KL). Steps at single
  layers, with every MoE layer running the same kernels, fit near-tied expert choices (top 16 of 160) that the
  fp16 activations resolve the other way; they are not the 8-bit experts' error.
- KLD against `tools/minicpm5_mlx_ref.py` in fp32 (64 windows of 4096 tokens: WikiText-2, Espetero's C++,
  prose, C/C++ code; skip 64; 258,048 tokens): the release served as is (8-bit routed experts) 0.0014 mean,
  top-1 agreement 98.7 %, perplexity ratio 1.0005. Reference perplexities: WikiText-2 9.28, prose 10.60,
  Espetero code 2.71, C/C++ 2.02. Files in `/Volumes/Almacen/kld/minicpm5-15b-a2.5b`.
- `espetero serve` on the release: thinking (reasoning split into `reasoning_content`), `enable_thinking: false`,
  tool calls with `tool_choice` auto and required (arguments typed by the schema: `{"city":"Málaga","days":3}`),
  the turn after a tool result, streaming equal to the plain reply, a multi-turn chat and a raw completion.

## 5. LaneQuant

`espetero quantize` reads the BF16 release (by repo id or path) and writes EQ files. On this model the presets
encode each routed expert with its own GPTQ pass, as on Qwen4-35B-A3B (`model_preset`: `+imat` expert rules
become `+gptq`). The calibration is Espetero's forward of the release over mlx-lm's `calibration_v5.txt`
(116,736 tokens); `--calib-experts q8` keeps its peak at 34 GB (fp16 experts: about 42 GB).

```bash
espetero quantize --model openbmb/MiniCPM5-15B-A2.5B --calib-only --calib-experts q8 --calib-out calib.safetensors
espetero quantize --model openbmb/MiniCPM5-15B-A2.5B --calib calib.safetensors --preset eq6h --out MiniCPM5-15B-A2.5B-EQ6H
espetero quantize --model openbmb/MiniCPM5-15B-A2.5B --calib calib.safetensors --preset eq4dhc --out MiniCPM5-15B-A2.5B-EQ4DHC
```

KLD against the fp32 reference (§4), 258,048 tokens, M1 Max, 12 Dec 2026:

| File | Routed experts | Size | Bits/weight | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| BF16 release, served (8-bit expert copies) | 8-bit | 30.0 GB on disk | 16 | 0.0014 | 0.0003 | 0.015 | 98.7 % | 1.0005 |
| `eq6h` | EQ6 | 12.66 GB | 6.75 | 0.0031 | 0.0009 | 0.030 | 97.9 % | 0.9995 |
| `eq4dhc` | gate/up EQ4 codebook, down EQ5 | 9.83 GB | 5.24 | 0.0108 | 0.0032 | 0.115 | 96.1 % | 1.0026 |
| `eq4dh` | gate/up EQ4, down EQ5 | 9.83 GB | 5.24 | 0.0125 | 0.0037 | 0.132 | 95.8 % | 1.0065 |
| `eq4dh`, imatrix experts (before `+gptq`) | gate/up EQ4, down EQ5 | 9.83 GB | 5.24 | 0.0149 | 0.0047 | 0.149 | 95.3 % | 1.0037 |

Everything but the experts is EQ8 (attention, the shared expert, layer 0's dense MLP), the embedding and LM head
MLX 8-bit, routers and norms BF16. Paired over the 64 windows (10,000 bootstrap samples): per-expert GPTQ lowers
eq4dh's KLD by 16.2 % (95 % interval 14.2 % to 18.2 %, lower in 97 % of the windows), and the codebook (eq4dhc)
another 13.4 % (11.3 % to 15.4 %, 95 % of the windows). Encoding time on the M1 Max (all cores): eq6h 10 min,
eq4dh 7 min, eq4dhc 34 min (the codebook fit); peak footprint 3-3.6 GB. `eq4dhb` and `eq3dhb` carry
Qwen3.6-35B-A3B's per-layer moves and are not meant for this model.

## 6. Speed

M4 Max (studio), exclusive gputurn runs, Espetero a12d75d, weights read from the HDD vault, 13 Dec 2026
(`bench_native`, greedy, no drafts; served replies: `espetero batch` over 16 chat prompts, one at a time, served
defaults, tokens generated over wall time):

| File | Prefill 1K / 8K tokens | Decode, 1 sequence, context 128 / 1K / 8K | Decode, 16 / 64 sequences (total) | Served replies |
|:--|--:|--:|--:|--:|
| `eq6h` | 2,390 / 1,765 tok/s | 108 / 103 / 96 tok/s | 887 / 1,629 tok/s | 110 tok/s |
| `eq4dhc` | 2,368 / 1,752 tok/s | 115 / 109 / 101 tok/s | 889 / 1,645 tok/s | 117 tok/s |
| `eq4dh` | 2,490 / 1,816 tok/s | 116 / 111 / 103 tok/s | 918 / 1,700 tok/s | 119 tok/s |

The 4-bit files decode 6-7 % faster than `eq6h` on one sequence, with 22 % less memory; the codebook costs
`eq4dhc` 1-5 % against `eq4dh` at the same size. Runs: `/Volumes/Almacen/runs/2026-12-12-minicpm5/speed/<file>-studio`.
