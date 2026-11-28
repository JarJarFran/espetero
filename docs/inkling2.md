# Inkling 2 (inkling2_loop)

Status: research option, branch `arch/inkling2-loop`. Text only (no vision tower, no MTP head).
Checkpoints: thinkingmachines' TML-d24-varloop-research (a variable loop) and Inkling 2 Mini (the same
architecture, a fixed loop of 3 passes), read from the release's safetensors as they are.

Files: `src/model/impl/inkling2_model.h` (the model and its NativeModel), `kernels/87_inkling2.metal`,
`tests/inkling2_run.mm` (development driver), the o200k pre-tokenizer in `src/tok/pretok.h`.
The semantics are those of transformers' `Inkling2LoopTextModel` (modeling_inkling2_loop.py); the
checkpoint names are the release's (`model.llm.*`).

## 1. Formats

- Routed experts, layers 0-19: NVFP4. `w13_weight` / `w2_weight` U8 [E, N, K/2] (two e2m1 codes per byte,
  the even element in the low nibble), `*_weight_scale` F8_E4M3 [E, N, K/16], and a per-expert factor
  `*_weight_amax` [E] / `*_weight_outer_scale_denominator` [1] (fp32). The kernel decodes code x block
  scale and the factor scales the expert's output (gate / up before the activation, down with the
  routing weight).
- Routed experts, layers 20-23: MXFP8. F8_E4M3 [E, N, K] and U8 e8m0 scales [E, N, K/32].
- `w13` rows are interleaved: row 2i is gate i, row 2i + 1 is up i.
- Everything else bf16 or fp32. Activations are fp32 throughout; KV caches and convolution states fp32.
- The unembedding is padded to `vocab_size`; only the first `unpadded_vocab_size` rows are read (the
  logits have that width).

## 2. Layers

24 layers in 4 attention-residual blocks of 6. Layers with (i + 1) % 6 == 0 (those not in
`local_layer_ids`) attend over the whole context, the others over the last `sliding_window_size` (1024)
tokens (key j is visible to query i when 0 <= i - j < 1024).

Per layer (h: the layer input, B: the block states so far):

1. Attention input. Layer 0 reads h. The others read an attention residual over [B..., h]: each state
   RMS-normed without a gamma, softmax(q . s / sqrt(D)) over the states with a learned query, the
   weighted sum of the normed states. Full layers use three queries (q, k and v inputs).
2. Norms: `attn_norm` (sliding layers), `q/k/v_input_norm` (full layers).
3. Attention (no RoPE):
   - q: linear, a per-(head, dim) scale, L2 clip to `qk_l2_clip_threshold`; full layers then scale by
     1 + alpha log(max((pos + 1) / n_floor, 1)).
   - k, v: linear, then a short causal convolution (kernel 4) over the projected channels:
     static taps (`k/v_sconv.weight` [C, 1, 4], nn.Conv1d order) on sliding layers, static plus
     input-dependent taps (`static_w` [4, C] + `weight_proj` of the k / v input, shared within a KV head)
     on full layers; y = (conv + x) / sqrt(5) and / 3 respectively. k: L2 clip; v: RMS norm without gamma.
   - logits q . k / sqrt(128) plus a relative-position bias: `wr_du` of the q input, a per-head scale and
     L2 clip (8; log-scaled on full layers) gives 16 relative states per head, and the bias at distance d
     is their product with `rel_logits_proj.proj[:, d]` for d < 1024 (0 beyond).
   - one sink logit per (token, head) (`attn_sink_proj` of the q input) with a zero value;
   - the output gated by sigmoid(`gate_attn` of the q input), then `wo_ud`.
4. `attn_sconv`: a static short convolution on the attention output, (conv + x) / sqrt(5).
5. Residual: at a block boundary (layer % 6 == 0) the layer input joins B and the residual restarts from
   the attention branch; otherwise residual = h + attention branch.
6. MLP input: an attention residual over [B..., residual] (one query), `mlp_norm`.
7. MoE: router logits (bf16 weights, fp32), sigmoid scores, top-8 of scores + bias, weights = scores /
   their sum x `route_scale`; experts compute softcap_4(g) sigmoid(g) softcap_25(u) (softcap_c(x) =
   c tanh(x / c)) and the down projection.
8. `mlp_sconv` on the MoE output; the layer output is residual + that.

After the last layer: an attention residual over [B..., h] with `attn_res.output_query`, the final norm,
the unembedding and a softcap of 30.

## 3. The loop

Layers `core_start`..`core_end - 1` (6-17) run `passes` times. The first pass is the plain stack. Each
later pass restarts from the output of layer 5 and the block states before the loop, and every loop
layer j reads four messages from the previous pass: an attention residual over [that pass's layer-12
input, that pass's output] with the queries of `middle_cycle_cross_pass_queries` (q, mlp) and
`middle_cycle_cross_pass_kv_queries` (k, v). A message gate mixes each into its input (q / k / v inputs
before their norms, the MLP input before `mlp_norm`): g = `down` [norm(x) | norm(m)] (rank 64),
x' = (1 - tanh(`forget` g)) x + tanh(`gain` g) m.

Every visit of a layer is a virtual layer with its own KV cache and its own four convolution states:
layer l < 6 is virtual l, pass k of layer l in 6-17 is 6 + 12 k + (l - 6), layer l >= 18 is
6 + 12 passes + (l - 18). Sliding layers keep a ring of 1024 + max_rows rows, full layers the context.

Pass count: per sequence, fixed when it starts from an empty context. `TreeSpec::loop_passes` (0: the
load default); the load default is `LoadOptions::loop` = "passes:N", else `ESPETERO_INKLING_PASSES`,
else the checkpoint's `loop_config.num_passes`. Requests take `"loop_passes": N`; a cached prompt
checkpoint serves only requests with its pass count. A tree that continues a slot with another count
fails.

## 4. Development driver

    build/inkling2_run MODEL_DIR tree|decode|split:P|ppl|bench:P:G:R IDS.i32 W N OUT_DIR [passes] [dump_dir]

Per-token NLL / argmax / log-sum-exp of W windows of N ids (tree: one prefill per window; decode: one
token at a time), perplexity over W chunks of N ids scoring each chunk's second half, or prefill /
greedy-decode timings. `dump_dir`: every virtual layer's attention output, MoE output, layer output and
routing of the first window (`v<virtual>_{attn,mlp,h}.f32`, `_route.i32`).

## 5. Not implemented

Vision, the MTP head, GPU-side expert grouping (the MoE reads the routing back on the CPU every layer:
one command-buffer flush per layer visit), quantized KV, batched sequences in one pass.
