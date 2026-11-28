# LingSante-3.1-air-VL (`bailing_moe_v3_vl`) — port design

Status (0.3.0): served by Espetero, text and images, from MLX affine checkpoints, all weights resident (the 6-bit
file is 96 GB: a 128 GB Mac). Checked against `tools/lingsante_ref.py` (§4): the 6-bit file was accepted on 24 Nov
2026; of the vision checks (24 Nov), the image prompt, the decode after it and the image task pass against the
BF16 reference, and the tower misses its per-row limit on one massive-activation channel (514, from block 9).
`espetero quantize` writes EQ files of it (EQ4cb, 26 Nov). Known limit: its
`<role>` turn headers are not recognised for chat checkpoints yet, so every chat turn reads the whole prompt again.
The sections below are the port's design, kept as written.

## 0. Sources and decisions
The repository's `modeling_bailing_moe_v3_vl.py` (revision 1f398c93) is read as a specification and
never run. Where it disagrees with the two serving implementations named on the model card (vLLM fork
`inclusionAI/vllm-ling-v3`, SGLang), the decision is:

| Point | HF code | Decision |
|:--|:--|:--|
| mrope sections | default [12,10,10] (top-level `mrope_section` not propagated to `text_config`) | checkpoint's **[8,12,12]** = [T,H,W] (vLLM, SGLang); text-only prompts unaffected |
| image position ids | t·2.0 + offset, h/w centred | the same (SGLang agrees; vLLM's plain indices are the outlier) |
| MLA prefill mask | may be dropped on the sdpa path | **always causal** |
| KDA gate in decode | `fused_recurrent_kda(lower_bound=-5)` | the bounded gate everywhere (fla keys it on `lower_bound`) |
| video start token | counter uses 157158 | **157160** (`<|video_start|>`); v1 is images only |

## 1. Model
- 42 layers, D 2560, vocab 157184, RMSNorm eps 1e-6, pre-norm, untied head, no embedding scale.
- Layer type: MLA if `(i+1) % 6 == 0` (layers 5, 11, …, 41), KDA otherwise (35 layers).
- **KDA**, 32 heads × 128. Projections:
  - q, k, v: 2560→4096, each followed by a depthwise causal conv (kernel 4, no bias) and silu;
  - `f_proj` 2560→4096 (no LoRA), `b_proj` 2560→32, `g_proj` 2560→4096.
  - Gate: g = −5·σ(exp(A_log)·(f + dt_bias)). β = σ(b).
  - q and k are L2-normed (eps 1e-6 under the sqrt); q is scaled by 128^−0.5.
  - Per step: S ← diag(e^g) S; S ← S + k (β(v − Sᵀk))ᵀ; o = Sᵀq.
  - Output: RMSNorm per head (eps 1e-6) · w · σ(g_proj x), then `o_proj` 4096→2560.
  - This is the same math as glm5's KDA kernels (`kernels/86_glm5.metal`).
- **MLA**, 32 heads, no q_lora. Projections:
  - `q_proj` 2560→32·192 (nope 128 | rope 64);
  - `kv_a_proj_with_mqa` 2560→576 (latent 512 | k_rope 64); `kv_a_layernorm` on the latent;
  - `kv_b_proj` 512→32·256 (k_nope 128 | v 128).
  - RoPE on interleaved pairs of the 64 rope dims, θ 6e6, multimodal sections [8,12,12]. Frequencies 0..23 alternate
    h (even) / w (odd); 24..31 use t.
  - Scale 192^−0.5. Head-wise gate σ(`g_proj` 2560→32) on each head's output, then `dense` 4096→2560.
  - Cache: the absorbed latent (512 + 64 per token, fp16, about 1.1 KB per layer and token).
- **MLP:**
  - Layers 0-1: dense SwiGLU, 6144 wide.
  - Layers 2-41: MoE. 512 experts × 768, top-8, plus an ungated shared expert of 768.
- **Router:** fp32 logits; s = σ(logits); selection on s + `expert_bias`.
  - Groups: 8 groups of 64; a group's score is the sum of its top 2; keep the top 4 groups, then the top 8 experts.
  - Weights: s at the chosen experts, normalized, then × 2.5.
- **SwiGLU limit L** (0 = none): silu(g).clamp(max=L) · clamp(u, −L, L).
  - Per layer, from `expert_swiglu_limit_list` / `share_expert_swiglu_limit_list`.
  - Note the order: the clamp comes *after* silu, unlike glm5.
- **No MTP** in this checkpoint.

## 2. Vision
`model.visual`: dense ViT despite the `qwen3_moe_vit` name.
- Geometry: 27 blocks, 1152 wide, 16 heads × 72, LayerNorm eps 1e-6.
- Patch embed: Conv3d (2, 16, 16) with bias.
- Position embedding: a learned 48×48 table, bilinearly interpolated.
- 2D RoPE: θ 1e4, half-split. Attention: bidirectional, per frame.
- MLP: gelu_tanh 4304.
- Merger: LayerNorm, then a 2×2 concat to 4608 (no MLP: `disable_merger_proj`).
- Projector: `linear_proj` = Linear 4608→2560, GELU, Linear 2560→2560.
- Image rows replace `<|image_pad|>` (157157) inside `<|vision_start|>` … `<|vision_end|>`, with "\n" after.
- This is the same geometry as qwen4_exp's tower (`src/model/impl/vision.h`). The merger and projector are new.

## 3. Engine structure
LingSante goes into the **forest path** (`forest.h`, `config.h`) as new layer kinds, not into a model of its own:
- **Why:** qwen4_exp, which forest already serves, has the same width (2560), 512 resident experts, a 3:1 hybrid of
  linear and full attention, the same ViT and mrope. Forest also brings batched passes, prefix caching with recurrent
  checkpoints, MLX affine kernels and serving.
- **Why not glm5_model.h:** it is built around FP8 shards, SSD-streamed experts, hyper-connections and the DSA
  indexer, none of which LingSante has.
- **New, each gated on the model type** (Qwen paths unchanged and bit-identical):
  1. `bailing_moe_v3_vl` in `model_family.h`; config reading (names, schedule, limit lists, mrope sections).
  2. KDA layer kind: glm5's KDA kernels, adapted to forest's buffers and state checkpoints (per-channel decay; state
     32×128×128 fp32 per sequence).
  3. MLA layer kind: absorbed decode (q_nope·W_uk against the latent cache, plus the rope part) and prefill. New
     kernels for the 128/64/128 shape with mrope and the head gate.
  4. Router: sigmoid + bias + groups (a `moe_topk` variant). Weights from the unbiased scores, × 2.5.
  5. SwiGLU clamp variant, per layer; shared expert without a gate.
  6. Vision merger without MLP, plus the `linear_proj` projector.
  7. Chat: the Bailing V3 template through `src/tmpl`; `<|role_end|>` stops; tool calls through the GLM
     `<arg_key>` parser; the `<think>` split.
- **Weights:** `tools/lingsante_convert.py`, BF16 → MLX affine. Experts 4-bit g64. Attention, router, embeddings,
  head and vision at 8-bit or bf16. mlx.core.quantize on the CPU, no remote code. About 73 GB.

## 4. Parity
`tools/lingsante_ref.py`: numpy fp32 on the BF16 shards (and on the dequantized 4-bit weights, to separate kernel error
from quantization error). It dumps per-layer residuals, routes and logits, which are compared layer by layer with the
engine's dumps.

## 5. Forest integration plan (from the integration map, 23 Nov)
Precedent: q3moe / lfm2 have their own `*_encode_layers` header and loader file; LingSante does the same, so the
Qwen loop is untouched (bit-identical by construction).
- `src/model/impl/ling_load.h` (new, included like `qwen4_load.h`): names under `model.` (`word_embeddings`,
  `layers.N.attention.*`, `mlp.gate.{weight,expert_bias}`, `mlp.shared_experts.*`, `mlp.switch_mlp.*`, `norm`),
  untied `lm_head`; the MLA `kv_b_proj` split into Wk / Wv halves [H][128][512] at load; KDA projections fused as
  one run `[q; k; v; f; g; b]` (lin_ld = C + 2Vd + Hv); conv weights q|k|v concatenated (C = 3·4096 channels);
  expert_bias as a float buffer. `Layer` gains: `expert_bias`, `wk`, `wv`, `kv_norm`, `mla_g` (g_proj 2560→32),
  `lim_e`, `lim_s`.
- Family check: `bailing_moe_v3_vl` in `mlx_type_supported`; `load.h` dispatches `config_from_ling` + `load_ling`
  before the `language_model.model.` check.
- KV pool: `K.kv_dim = 288` for ling, so a token's block share `2·288 = 576` halves is exactly the MLA cache entry
  (halves 0-287 in the "K" part, 288-575 in the "V" part of the block). Block copies, CoW and checkpoint files then
  work unchanged. The MLA kernels get a paged variant reading entry j through the block table.
- KDA state: the GDN slot layout fits (conv history 3·C floats with conv 4; state Hv·Dv·Dk = 32·128·128 fp32). The
  KDA recurrence/chunk kernels (glm5's math) get forest's segment tables (DeltaSeg / ConvSave) and slot bases.
  Per-channel gates need a `[rows][H·128]` scratch (GDN's `s.gb` is per head).
- `ling_encode_layers` (`src/model/impl/ling.h`, dispatched on `c.ling` beside `c.lfm2`): rmsnorm → KDA or MLA →
  residual → rmsnorm → dense MLP (layers < n_dense) or MoE (router GEMM, `ling_route`, the existing sort / grouped
  GEMVs / combine; shared expert ungated via sgate) → residual.
- SwiGLU clamp (layers 35-41 only): a function-constant variant of the gate/up epilogue (`kAct` value 3 = silu then
  clamp, the limit passed in the params) for the grouped expert GEMVs and `shared_mlp_in`; layers without a limit
  use the plain silu pipelines.
- Positions: `meta.pos` int4 {t,h,w,0} per row is what the paged MLA kernels read (the contiguous test kernels'
  [3][rows] layout stays for the unit test only).
