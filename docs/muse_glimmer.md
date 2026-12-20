# Muse Glimmer 1.5 (`muse_glimmer`) — port notes

Meta's Muse Glimmer 1.5 (https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): a 30 B dense decoder with a
perception encoder (images and video). Espetero serves it from the BF16 release (by repo id or path) and from the
EQ / MLX affine checkpoints `espetero quantize` writes (the perception encoder kept BF16), with images, reasoning,
tool calls and JSON output. Video and the DFlash drafter (`-assistant`) are not ported yet.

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
  `enable_thinking: false`, `reasoning_effort` `none` or `minimal` map to `low`; `max` to `xhigh`. A reasoning
  budget of 0 (`--reasoning-budget 0`, a request's `reasoning_budget_tokens`) opens the answer message in the
  prompt, as JSON output does: no reasoning. Other budgets do not apply (no single closing token).
- JSON output (`response_format`): the prompt opens the answer message (` to=user<|message|>`), the grammar
  applies from the first token, no reasoning.
- The template (9 cases: system, efforts, escapes, image, tools, parallel calls, schemas, no generation prompt)
  renders byte for byte as transformers does, and the prompts tokenize to the same ids
  (`tests/muse_glimmer_tok_check.cpp` against `tools/dev/muse_glimmer_render.py`).

## 4. Images

- **Processor** (`src/vision/processor.cpp`, `vision::Spec::kMuse`; transformers' MuseGlimmerImageProcessor):
  the image is resized to the patch grid (multiples of 28 pixels) closest to its aspect ratio with at most
  `max_image_tokens` (4096) merged tokens, fewer when Espetero's pixel budget (`--image-pixels`, a request's
  `detail`) allows fewer: 784 pixels a token, so the standard 1,003,520 pixels give 1280 tokens. Small images
  are enlarged. Ties between equally close grids go to the first in the reference's `list(set(...))` order
  (CPython's tuple hash and set probing, emulated): a 1000 x 1000 photo becomes 1008 x 1008. The resize is
  Pillow's LANCZOS (the release's resample 1; transformers' torchvision backend runs torchvision's LANCZOS on
  uint8 images, within a level of Pillow's), then (x - 127.5) / 127.5 and patch rows of 14 x 14 in raster
  order, columns (temporal, channel, y, x), the frame repeated twice.
- **Prompt**: the template writes `<|patch|>` per image; it becomes `<|image_start|>`, one `<|patch|>` per
  merged token and `<|image_end|>`; positions stay 1-D and attention causal.
- **Tower** (`vision.h` with `VisionConfig::muse`, `muse_glimmer_load.h`): 50 blocks of D 1536 (16 heads of 96,
  q / k / v biases, LayerNorms, erf GELU MLP of 8960) on the Qwen3-VL tower's kernels. The patch embedding plus
  the 32 x 32 position table sampled bilinearly at each patch (grid_sample, align_corners=False, zero outside),
  then ln_pre. 2D RoPE (theta 1e4): the first quarter of each head turns with the column + 1, the second with
  the row + 1. The blocks listed as `window_attention` attend inside windows of 32 x 32 patches (row-major from
  the top left), the others (3, 7, ..., 47, 49) over the whole image: the rows are put in window order (2 x 2
  merge blocks inside each window), so a window is one segment of the attention kernel. Then ln_post, the
  2 x 2 pixel shuffle (feature d x 4 + k; the adapter's columns are reordered at load), the adapter
  (6144 -> 4096, GELU, 4096 -> 4096, GELU) and the projection to 6656, written to the image's rows; the
  decoder's embedding norm is its perception_emb_norm.
- **Position grid**: `use_ij_pos_encoding` (true in 1.5) samples the table on the patch grid as it is, as vLLM's
  implementation does; transformers' code (5.15) samples it on the swapped grid of the 1.0 checkpoints for every
  version. Espetero follows the config.

## 5. Checks

- `tools/muse_glimmer_ref.py`: a numpy fp32 transcription of transformers' `models/muse_glimmer` text model (read
  as a specification), tensor by tensor from the safetensors (about 10 GB of memory for the 30 B).
- Tiny random checkpoint (`tools/dev/muse_glimmer_tiny.py`: D 256, 8 layers, window 32, the release's
  vocabulary): every prefill, decode, tree, verify and split row's argmax matches (34 of 34 and 16 of 16), KL at
  most 1.3e-6, max |logit difference| 1.1e-2.
- The release, 8-bit affine (RTN, group 64, `--calib none`) against the fp32 reference of the BF16 weights:
  a chat prompt (188 tokens): 76 of 76 rows' argmax, worst KL 4.9e-4; 2110 tokens of prose (past the window):
  34 of 34, worst KL 2.2e-3. The residual stream peaks near 1.4e3 (fp16-safe).
- Served (8-bit, M1 Max): answers, efforts, tool calls (auto, named, required), a tool result turn, JSON output
  and streaming as expected.
- `tools/muse_glimmer_vision_ref.py`: a numpy fp32 transcription of the perception encoder (transformers'
  semantics, vLLM's position grid), compared with the rows Espetero dumps (`ESPETERO_VIT_DUMP`: the input to
  the blocks, each block's output, the image rows). Three images, partial windows included (40 x 60, 70 x 30
  and 44 x 78 patches): each block run on Espetero's input to it matches to a worst row cosine of 0.99999
  (`--local`), the image rows computed from Espetero's last block to 0.99999. Over the 50 blocks the median row
  cosine stays at 0.99999, but a few rows of the photo drift (the worst to 0.24): the tower amplifies its
  input's rounding there. The reference moves as much by itself when its pixels are rounded to fp16 as
  Espetero feeds them (`--pixels f16`: 121 of 858 rows of the photo under 0.999) and more with bfloat16 pixels,
  as transformers runs the BF16 model (151); against the reference fed fp16 pixels, 32 of Espetero's rows are
  under 0.999 and 4 under 0.99. The tower's residual stream reaches 2e5 in its last block (kept fp32).
- Served (8-bit decoder, BF16 tower, M1 Max): the kind, colour and place of three shapes; what is at the top
  and at the bottom of a tall image; a one-sentence description of a landscape photo. An image of 525 to 858
  tokens takes 5 to 8 s to prefill with its prompt (the GPU shared with other jobs).
- EQ4 (statistics of 65,536 tokens captured with the 8-bit forward): the chat prompt 76 of 76 rows' argmax,
  worst KL 1.1e-2; the long one 34 of 34, worst KL 7.2e-2; the same served checks and image answers.

## 6. Quantization

`espetero quantize` reads the BF16 release through `HFSource` (MLX names `language_model.model.*`; the perception
encoder as `vision_tower.*`, `vision_adapter.*`, `vision_projection.*`, always BF16: 3.8 GB); the loader reads both
namings. Calibration taps: q / k / v / gate projections share the attention input. Sizes, the 3.8 GB encoder
included: `--fmt '*=affine:8:64'` 33.4 GB; preset `eq4` 20.8 GB (the decoder 16.9 GB, 4.87 bits per weight: k, v, o
EQ6, the rest EQ4 + GPTQ, embedding and LM head 6-bit affine; the down projections' inputs, 19968 wide, are past
the capture's `--hessian-max`, so they get +imat). The BF16 forward needs about 63 GB: on a 64 GB Mac capture the
statistics with the 8-bit file's forward (`--calib-model`).

## 7. Speed

M1 Max 64 GB, exclusive gputurn run, Espetero 8269fb5, 19 Dec 2026 (`bench_native --batch 1,4,16` and
`--long 1024,8192,32768`: greedy, no drafts):

| File | Prefill 128 / 1K / 4K / 8K / 32K tokens | Decode, 1 sequence, context 128 / 1K / 8K / 32K | Decode, 4 / 16 sequences (total) |
|:--|--:|--:|--:|
| `eq4` (20.8 GB) | 144 / 154 / 140 / 144 / 132 tok/s | 15.2 / 16.0 / 15.2 / 14.7 tok/s | 38 / 101 tok/s |
| 8-bit affine (33.4 GB) | 146 / 156 / 145 / 146 / 134 tok/s | 10.7 / 10.8 / 10.4 / 10.1 tok/s | 30 / 90 tok/s |

M4 Max 128 GB (studio), exclusive gputurn run, the same build and commands, 20 Dec 2026:

| File | Prefill 128 / 1K / 4K / 8K / 32K tokens | Decode, 1 sequence, context 128 / 1K / 8K / 32K | Decode, 4 / 16 sequences (total) |
|:--|--:|--:|--:|
| `eq4` (20.8 GB) | 272 / 294 / 289 / 283 / 261 tok/s | 27 / 26.3 / 25.8 / 25.3 tok/s | 92 / 219 tok/s |
| 8-bit affine (33.4 GB) | 256 / 286 / 282 / 276 / 255 tok/s | 17 / 16.7 / 16.4 / 16.2 tok/s | 65 / 197 tok/s |

Decode is bound by the bytes each token reads: the EQ4 decoder's 16.9 GB at about 260 GB/s on the M1 Max and
460 GB/s on the M4 Max, the 8-bit one's 29.6 GB at about 320 and 500 GB/s. Prefill is bound by compute (the
same ~150 tok/s at both widths on the M1 Max, ~290 on the M4 Max). Qwen3.8-27B (MLX 4-bit, dense) decodes at
14.2 tok/s on the M1 Max and 30.1 on the M4 Max. There are no drafts yet: the DFlash drafter
(`-assistant`) is not ported.
