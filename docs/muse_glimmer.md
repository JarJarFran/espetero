# Muse Glimmer 1.5 (`muse_glimmer`) — port notes

Meta's Muse Glimmer 1.5 (https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): a 30 B dense decoder with a
perception encoder (images and video). Espetero serves its text model from the BF16 release (by repo id or path)
and from the EQ / MLX affine checkpoints `espetero quantize` writes, with reasoning, tool calls and JSON output.
The vision tower, video and the DFlash drafter (`-assistant`) are not ported yet.

## 1. Model

- 52 layers, D 6656, vocab 202048 (o200k pre-tokenizer), untied LM head, SwiGLU MLP of 19968.
- **Attention**: 32 query heads, 2 KV heads (GQA 16), head 128, no bias. Layer i is global when
  (51 - i) % 4 == 0 (layers 3, 7, ..., 51: 13 global, 39 sliding). Sliding layers: window 2048 (a key j is seen
  by query i when i - j < 2048), RoPE theta 5e5 over the whole head (rotate-half pairs (d, d + 64)). Global layers:
  no positional encoding (NoPE). Per-head weightless RMSNorm of q and k (eps 1e-5), q × `qk_scale_factor` (3.87),
  then the usual 1/√128. An elementwise output gate: O × sigmoid(x · `gate_proj`ᵀ) ([4096, 6656]) before `o_proj`.
- **Norms**: centred RMSNorms (x̂ × (1 + w)) before attention and the MLP (eps 1e-5) and after them
  (`post_norm_eps` 1e-8), sandwich style as Gemma's; the final norm is a plain x̂ × w (eps 1e-5). The embedding
  rows go through a weightless RMSNorm (eps 1e-5) first.
- **Logits**: × `output_multiplier` (0.19611613...), then 20 × tanh(x / 20).
- Positions are 1-D; attention is causal everywhere (image rows too).
- End of turn: `<|eot|>` (200008) and `<|end_of_text|>` (200001), as `generation_config.json` (config.json names
  the second only); `<|eom|>` (200007) ends a message inside a turn.

## 2. Engine

The layers run Gemma 4's loop (`src/model/impl/gemma.h` with `Config::muse`), on its paged pool for the global
layers and its per-slot rings for the sliding ones:

| Step | Kernel |
|:--|:--|
| embedding norm | `mg_norm_rows` (92_muse_glimmer.metal), on the raw rows (kept raw for a drafter) |
| q / k / v / gate projection | one fused GEMM (`in_proj` runs, rows [q 4096 \| k 256 \| v 256 \| gate 4096]) |
| q, k norms, q scale, RoPE (sliding only) | `mg_attn_prep128` |
| attention, prompt passes | `g4_attention128_g8s2` (two threadgroups of 8 query heads per KV head) |
| attention, decode | `g4_attention_dec128_g8s2`, `g4_attention_combine128` |
| output gate | `mg_gate`: O × sigmoid(gate rows of the projection) |
| post-attention norm, residual, pre-MLP norm | `mg_post_norm` |
| MLP | the SwiGLU GEMM (gate and up rows interleaved) and down |
| post-MLP norm, residual, next layer's norm | `mg_post_norm` |
| logits | `mg_softcap_rows` (multiplier and tanh cap) |

No MTP head (prompt-lookup drafts), no verify-commit (Gemma 4's rule).

## 3. Text side

- Tokenizer: o200k pre-tokenizer (as Inkling 2's); `<|begin_of_text|>` first, which the template writes
  (`template_special_tokens` passes `bos_token` for this template).
- Chat format: every assistant turn is a run of messages
  `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`, the last ending in `<|eot|>`; the generation prompt
  ends in `<|start|>assistant`. Recipient `self` is reasoning (`reasoning_content`), `commentary` and `user`
  are content, any other name a function call (`src/engine/muse_tools.cpp`, `muse_reply`). The markers count only
  where the model generated their special tokens; the template breaks `<|` in the text it renders into `< |`.
- Tool calls: `<atem:function_calls><atem:invoke name="F"><atem:parameter name="P">V</atem:parameter>...`,
  one call per message (parallel calls are consecutive messages), values typed from the tools' schemas.
  `tool_choice` `"required"` or a named function: the reply opens with a reasoning message, generation stops at
  its `<|eom|>`, then continues with the call's message (`muse_forced_call`; a sole tool is named).
- Reasoning effort: `low`, `medium`, `high`, `xhigh` (the template's default). The model always reasons:
  `enable_thinking: false`, `reasoning_effort` `none` or `minimal` map to `low`; `max` to `xhigh`. The reasoning
  budget (`--reasoning-budget`) does not apply (no single closing token).
- JSON output (`response_format`): the prompt opens the answer message (` to=user<|message|>`), the grammar
  applies from the first token, no reasoning.
- The template (9 cases: system, efforts, escapes, image, tools, parallel calls, schemas, no generation prompt)
  renders byte for byte as transformers does, and the prompts tokenize to the same ids
  (`tests/muse_glimmer_tok_check.cpp` against `tools/dev/muse_glimmer_render.py`).

## 4. Checks

- `tools/muse_glimmer_ref.py`: a numpy fp32 transcription of transformers' `models/muse_glimmer` text model (read
  as a specification), tensor by tensor from the safetensors (about 10 GB of memory for the 30 B).
- Tiny random checkpoint (`tools/dev/muse_glimmer_tiny.py`: D 256, 8 layers, window 32, the release's
  vocabulary): every prefill, decode, tree, verify and split row's argmax matches (34 of 34 and 16 of 16), KL at
  most 1.3e-6, max |logit difference| 1.1e-2.
- The release, 8-bit affine (RTN, group 64, `--calib none`) against the fp32 reference of the BF16 weights:
  a chat prompt (188 tokens): 76 of 76 rows' argmax, worst KL 4.9e-4; 2110 tokens of prose (past the window):
  34 of 34, worst KL 2.2e-3. The residual stream peaks near 1.4e3 (fp16-safe).
- Served (8-bit, M1 Max): answers, efforts, tool calls (auto, named, required), a tool result turn, JSON output
  and streaming as expected; decode about 10 tokens/s.

## 5. Quantization

`espetero quantize` reads the BF16 release through `HFSource` (MLX names `language_model.model.*`, the vision
tower left out); the loader reads both namings. Calibration taps: q / k / v / gate projections share the
attention input. Sizes: `--fmt '*=affine:8:64'` 29.6 GB; preset `eq4` 16.9 GB (4.87 bits per weight: k, v, o
EQ6, the rest EQ4 + GPTQ, embedding and LM head 6-bit affine). The BF16 forward needs about 63 GB: on a 64 GB Mac
capture the statistics with the 8-bit file's forward (`--calib-model`).
