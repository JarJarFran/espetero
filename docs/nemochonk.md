# NemoChonk (Mistral Large 5 architecture)

Status: Nano 95B-A7B Preview, text + vision + MTP drafts (branch arch/nemochonk). Flash 422B-A24B Preview:
same architecture, see section 11.
Checkpoints: mistralai/NemoChonk-Nano-95B-A7B-Preview (and -Flash-422B-A24B-Preview), the consolidated
safetensors as Mistral publishes them (`consolidated-*.safetensors`, `params.json`, `tekken.json`); no
conversion.

Files: `src/model/impl/nemochonk.h` (params.json, the sublayer numbering), `src/model/impl/nemochonk_model.h`
(the model, its NativeModel), `kernels/91_nemochonk.metal`, the Pixtral preprocessing in
`src/vision/processor.cpp` (`preprocess_pixtral`), the chat template in `src/tok/tekken_template.h`.
Development: `tests/nemochonk_run.mm` (driver), `tests/nemochonk_serve.sh` (server smoke test, images),
`tests/nemochonk_mtp.sh` (speculation must not change replies), `tests/pixtral_check.cpp` (preprocessing),
`tools/nemochonk_ref.py` / `tools/nemochonk_vision_ref.py` (numpy references after vLLM's
`vllm/models/mistral/mistral_large5`), `tools/nemochonk_compare.py`.

## 1. Blocks

`hybrid_layer_pattern` spells the decoder as sublayers: a mixer (`M` Gated DeltaProduct, `*` sparse MQA)
followed by an optional FFN (`-` dense, `E` MoE). A mixer and its FFN make one block: Nano's 72 sublayers are
40 blocks (32 GDP, 8 attention mixers; 28 MoE and 4 dense FFNs, 8 blocks without one). Tensors are numbered by sublayer (`layers.<i>.`): a mixer's
under its own index, a dense FFN's under its own, a MoE's under its mixer's index.

Per block: the mixer's input is read from the residual streams (2), the mixer runs and writes back; then the
FFN reads, runs and writes. A MoE block also reads its shortcut input before the mixer.

## 2. Wide residual

S = 3 residual streams H [rows][3][D]. A read is RMSNorm(sum_s f_s H_s) * w with f = sigmoid(read_logit); a
write is H_s = c_s H_s + c'_s U with retention c = 1 - max_forget * sigmoid(-retention_logit) and write weight
c' = 2 sigmoid(write_logit) (coefficients computed at load; `nc_read`, `nc_write`). The embedding is written
into every stream. After the last block, `wide_residual_readout.read_logit` mixes the streams, then the final
norm and the head (logits in fp32).

## 3. Gated DeltaProduct

One projection gives q [24][128] | k [24][3][128] | v [24][3][64] | gate z | beta logits | decay. q / k / v go
through a causal depthwise conv of 4 taps (state: the 3 previous rows), SiLU and FLA's l2 norm (q also
/ sqrt(128)). Log decay g = max(-exp(A_log) softplus(decay + dt), lower_bound); beta = sigmoid. Per head and
token: S <- exp(g) S, then three Householder steps S <- S + beta_j (v_j - S k_j) k_j^T, output o = S q (the
decay at the first step only, as vLLM's `_expand_householder_updates`). The output norm is RMSNormGated
(o * silu(z), RMSNorm per head), then `wo`. State per slot: [24][64][128] fp32 and the conv rows.
`nc_gdp_recur` runs the recurrence token by token (exact) and writes the state after row `state_row` (the
pass's last kept row: a verify pass computes draft rows after it without keeping them).

## 4. Sparse MQA

16 query heads of 256, one KV head, no RoPE (`nope`). Keys and values are DeepSeek-V4.1's [k | v] rows of 512
(fp16 in the slot), scored by its latent attention kernel; the lightning indexer (4 heads of 128, fp16 keys)
picks the top 2048 keys once more than 2048 are visible. Router and indexer matmuls take fp32 activations
(near ties broken as the reference breaks them).

## 5. FFN

Dense FFNs and the shared expert: squared ReLU with a tanh clamp, relu(16 tanh(x / 16))^2. The MoE is a
shortcut latent MoE: router (sigmoid scores, top 10 of 512 by score + bias; the weights are the scores
normalised and times 3.16) and down projection (3072 -> 768) on the shortcut input; the experts (768 -> 4096
-> 768, MXFP4) in the latent space; their sum RMS-normed and projected up; plus the shared expert on the FFN
input.

Formats: bf16 as stored (GDP, routers, latent projections, embeddings, head). Matrices stored as bf16 with a
power-of-two scale per 32 inputs (`qscale_weight`) are quantized at load to MXFP8 (e4m3 + e8m0) exactly as
vLLM's `quantize_weight_to_mxfp8`. Experts are MXFP4 as packed (`PackMxfp4RoutedExperts`): resident when they
fit (Nano: 29 x 512 = 14848 experts with the MTP block's, 49.6 GB), otherwise read from the SSD into an LRU pool (GLM-5's expert cache).
Activations fp32; prefill GEMMs are tiled MMA with fp16 activations, fp32 accumulators (`*_h` kernels).

## 6. Head and MTP

The MTP head (`mtp_*`, one block): x = mtp_linear([norm_e(embed(x_{t+1})) | norm_h(h_t)]) with h_t the
trunk's final-normed state, an attention + shortcut-MoE block on one stream, `mtp_norm`, the shared LM head.
Its own caches hold the pairs (h_t, x_{t+1}) of positions t < len - 1.

Engine protocol (as forest.h): a pass with `mtp` keeps the root's last state (mh) and the states of its leaf
rows (lh, rows of the hosting leaves in leaf order, up to 16). `draft()` runs one MTP pass over row 0
(mh, tokens[0]), rows j (lh[lh_first + j - 1], tokens[j]) and any queued entries, then n_draft - 1 one-row
steps on the MTP's own output state. Entries a pass completes are queued and run with the next draft's rows
(a backlog over 64 rows runs at once); the entries a draft wrote stay when the next root repeats its tokens.
The drafts' LM head is an MXFP8 copy of the bf16 one (same acceptance; `ESPETERO_NEMOCHONK_DRAFT_BF16=1`).

Verify passes: every leaf runs inside the leaf that hosts it (the longest leaf it is a prefix of); the first
host rides in the root's last pass with its rows unkept (K/V past the slot's end, the GDP state after the
root's last row, the conv state from the kept rows); other hosts are passes that keep nothing. No verify-commit
(`ModelInfo::commit` false: the GDP state of an accepted prefix would need a state per draft row); accepted
drafts are recomputed as the next root. `nc_gemv_s` keeps a multi-row pass's results bit-identical to one-row
passes, so greedy replies with and without speculation are the same (`tests/nemochonk_mtp.sh`, also with a
seeded sampled request, an image and two requests at once).

## 7. Vision

Pixtral's encoder: patch 14, images up to 1540 per side, 2 x 2 patch merge. Preprocessing matches
mistral_common (max |diff| <= 9.5e-7 on downscales, mixed and tiny images): RGB, area resize to a multiple of
28 (OpenCV's INTER_AREA tables when both sides shrink), / 255, CLIP mean / std. Tower: patch_conv as a GEMM,
`ln_pre`, 30 layers (2D RoPE on interleaved pairs: pairs k < 32 turn by the patch row, the others by the
column; bidirectional attention within the image; SwiGLU), `pre_mm_projector_norm`, unfold 2 x 2,
`merging_layer`, adapter w_in / GELU (tanh) / w_out, one embedding per [IMG] token. fp16 GEMM operands: the last
layers' SwiGLU outputs reach ~6e4, so the SwiGLU output is / 32 and w2 * 32 (kVisW2Scale). Against numpy (zebra
512 x 512): mean relative error 0.77 %, cosine >= 0.9897 per row (fp32 GEMMs: 0.26 %, 0.997; 5x slower).

Size: mistral_common's (sides up to 1540) under the server's pixel budget as well (`--image-pixels`, 1003520 in
every preset: `Options::pixtral_max_pixels`), in the same single resize; never enlarged.

Prompt layout (mistral_common): per image row `cols` x [IMG] then [IMG_BREAK], the last row ending in
[IMG_END]; plain positions. Prompt token counts equal mistral_common's (402 / 454 / 846 on the tests).

## 8. Tokenizer and chat

tekken.json (Tekken BPE); the chat template is the one mistral_common generates (reasoning effort, tools,
tool results, images); `tests/nemochonk_serve.sh` exercises them. The template takes reasoning_effort low / high
/ max (default high) and has no off switch: a request with thinking off (`enable_thinking: false`, `thinking:
disabled`, `--thinking off`) gets `low`, its lowest (a few words of reasoning, then the answer).

## 9. Engine integration

Slots are DevModel sequences (user slots, then 4 scratch slots). A pass runs its trees one after another (one
sequence per GPU pass). Checkpoints (`slot_save` / `slot_load`) keep the trunk state only: a loaded slot does not
draft (its MTP caches are empty) until it is reset.

## 10. Performance (M4 Max 128 GB, Nano, experts resident, GPU to itself)

Load 5.4 s (13.1 GB dense weights, 49.6 GB experts read in 2.1 s when warm). Prefill 2300 tokens in 5.7 s of
GPU (~400 tok/s). Pass time by rows: 1 row 22.7 ms, 2 rows 29.6, 3 rows 34.6, 4 rows 40.0, 5 rows 45.0, 8 rows
64.8. A greedy draft (MTP block + head) over 1-4 rows ~3 ms for one step, +2.7 ms per extra step (the same on
the host or as one GPU chain).

Serving, 200 tokens, greedy (`tests/nemochonk_mtp.sh`; replies identical with and without drafts), tok/s:

| | code | prose | list | Spanish |
|---|---|---|---|---|
| plain | 41.5 | 41.8 | 41.8 | 41.8 |
| `--speculation on --draft 1` | 47.6 (82 %) | 43.0 (58 %) | 50.4 (96 %) | 40.8 (48 %) |
| `--draft 2` | 47.5 | 41.6 | 54.1 | 37.4 |
| `--draft 3` | 46.1 | 36.5 | 53.9 | 32.2 |
| auto (default) | 42.7 | 39.1 | 46.1 | 39.5 |

(in brackets the drafts accepted.) One-token drafts pay or cost little everywhere; deeper ones only on
predictable text. The cost is in the verify passes: without verify-commit the accepted drafts are recomputed
as the next root, so one-token drafts make passes of 2-3 rows (30-35 ms against 22.7). Auto goes as deep as 5
on list text and loses 6-7 % on prose. A commit (GDP and conv states kept per verify row) would make the
one-token passes 2 rows.

## 11. Flash 422B-A24B

Same code path; params.json differs from Nano's in size and three switches:

| | Nano | Flash |
|---|---|---|
| sublayers / blocks | 72 / 40 | 92 / 52 (40 GDP, 12 MQA; 36 MoE, 4 dense) |
| D, dense hidden | 3072, 12288 | 5632, 22528 |
| GDP heads, attention heads, indexer heads | 24, 16, 4 | 40, 32, 8 |
| experts: latent, hidden | 768, 4096 | 1536, 7168 (512, top 10, MXFP4) |
| router bias | on the scores | on the logits (`router_bias_space: logit`) |
| GDP log decay | unbounded | >= -20 (`decay.lower_bound`) |
| attention / shared / dense / mtp_linear | MXFP8 (qscale_weight) | bf16 as stored |
| MTP routed input | shortcut (normed block input) | the FFN input (no `mtp.shortcut_moe`) |
| checkpoint | 95 GB | 258 GB (222 GB of experts) |

On a 128 GB Mac the experts do not fit: they are read from the SSD into the LRU pool (what the working set
leaves, ~12 MB a slot). Checked on Nano with a 3000-slot pool: the same logits as resident.

Against tools/nemochonk_ref.py (p1, 20 tokens, 3400-slot pool):

| path | worst block row | logits max diff | argmax (logits, MTP) |
|---|---|---|---|
| GEMVs only (fp32 activations; `ESPETERO_NEMOCHONK_GEMM_MIN=100000`) | 2.3e-4 | 1.1e-3 | 100 %, 100 % |
| fp16 GEMMs before the w2 scale | 1.2e-1 | 0.65 | 100 %, 100 % |
| fp16 GEMMs, w2 X times 128 (default) | 8.6e-2 (1e-3 up to block 24) | 0.65 | 100 %, 100 % |

Flash's FFN inputs are normed small (ffn_norm rms ~0.07 against Nano's 0.7, routed_expert_norm 0.016 against
3.9): the clamped squared ReLU gives hidden values of 1e-3 .. 1e-6, subnormal or zero in fp16. The w2 GEMMs (dense,
shared, routed) now stage X times 128 (`relu_xsc()`: the largest power of two keeping clamp^2 times it <= 32768)
and divide the result by it, exact in fp32 (Nano gains too: worst row 5.7e-3 -> 1.8e-3). What remains past block
24 is routing: one token at block 5 and one at block 25 sit at near ties of the router keys (gaps 4.8e-5, 7e-6) and pick
another expert, then the error spreads through the residual. The router reads fp32 activations
(`gemv_exact`); the tie breaks on differences upstream of it (fp32 GEMMs flip other rows).

Serving (`--preset flow --expert-cache-gb 30`, beside another GPU job): 76 % pool hits, ~1.4 TB read from the SSD
over 1200 tokens, ~3.7 tokens/s; replies and image as expected.
