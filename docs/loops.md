# Looped models (arch/loops)

Status: research option, off by default. Branch `arch/loops`, cut from main 91ff70c.

## 1. Layer repetition on the Qwen3.5 path

`LoadOptions::loop` (`logits_dump`/`loop_nll`: `--loop SPEC`), empty = off.

    block:A-B:a        layers A..B visited twice; h = x1 + a (x2 - x1)
    block:A-B:a:n      visited n times (n >= 2); h = x_{n-1} + a (x_n - x_{n-1})

with x1 = block(h), x_{k+1} = block(x_k): the semantics of `hidden()` in
`~/bucle/bucle.py` (config `block:A-B:a`). Each visit is a separate *virtual*
layer: the copies share the weight buffers but get their own index among the
full / linear layers, so every visit has its own K/V cache and its own Gated
DeltaNet conv + recurrent state in every slot (slot fork, checkpoints, commit
chains and decode all see them as ordinary layers). The engine's layer count
(ModelInfo::layers) becomes L + (n - 1)(B - A + 1).

Restrictions while on: Qwen3.5/3.6 dense or MoE text path (not Qwen4-Exp,
Gemma, Qwen3-Omni, LFM2, LingSante, Spark: `loop_supported` in config.h; the
families with their own layer code are listed once, in `shared_layer_loop`,
since the save and the mix live in the shared layer loop); B < L - 1; no MTP
head (loaded as `none`);
the fused-norm decode GEMVs and the split-K norm fold are off (the mix sits
between the block's last GEMM and the next layer's input norm).

Per-token pass counts (phase 2, not implemented): `LoopPlan` keeps the block
range and the visit count; a per-row visit count would mask rows out of the
later visits (their x_n := x_{n-1}). No adaptive stop is implemented.

### Parity rule (written 2026-11-25 20:27 CET, before any measurement)

Model: Qwen3.5-9B bf16, snapshot c202236235762e1c871ad0ccb60c8ee5ba337b9a.
Data: the first 16 windows of `~/bucle/data/h128.npy` (PG-19 held-out), first
129 tokens each: 128 scored positions per window, 2048 in all.
Reference: `bucle.py` `hidden()` + `head()` in MLX with `--act fp32`
(embedding output cast to fp32, every op promotes), one prefill per window.
Engine: `build/loop_nll`, teacher-forced in one pass per window (root =
first token, nested leaves), and the same window decoded one token at a time
in place (`decode`), so each visit's state is carried across passes.

Pass conditions, for both `none` and `block:12-15:0.5`, on both engine modes:

- P1  mean |dNLL| <= 0.01 nats per scored token (engine vs reference);
- P2  argmax agreement >= 99 %;
- P3  for `block:12-15:0.5`, mean |dNLL| no more than 2x that of `none` + 0.002
      (the loop adds no error of its own beyond the engine's usual gap);
- P4  engine self-check: `block:12-15:0:2` (a = 0, the second visit computed
      and discarded) gives logits bit-identical to `none` with the same fused
      paths off (`fuse_norm`/`fuse_nrm` 0), tree mode.

A failure of P1-P3 on `none` alone is an engine/reference gap, not a loop
failure; it is reported as such and the loop is judged by P3 and P4.

## 2-3. TML-d24-varloop-research and Inkling 2 Mini: not started (blocked)

Both are `inkling2_loop` checkpoints of the same shape (24 layers, D 2304,
128 experts top-8, core 6-17): Inkling 2 Mini a fixed loop of 3 passes
(`is_varloop` false), TML-d24 a variable loop (trained with 1-5 passes). Espetero has no part of this architecture, and the release
formats have no GEMV/MoE kernels here. Read from the safetensors header of
TML-d24 (studio snapshot 657b53ba) and llama.cpp's `src/models/inkling2*.cpp`
(~/src/llama.cpp-varloop 8fca1f4, read for the format only):

Formats (both checkpoints, checked in both headers):
- layers 0-19 `mlp.experts.w13/w2_weight`: U8 packed e2m1 (NVFP4), F8_E4M3
  scale per 16 values, plus F32 `*_weight_amax` per expert and
  `*_outer_scale_denominator` (modelopt NVFP4 two-level scale);
- layers 20-23: F8_E4M3 weights with U8 (e8m0) scale per 32 (MXFP8);
- everything else BF16 / F32.
  Espetero's e4m3 / e2m1 decoders exist only inside the DeepSeek-V4 path
  (kernels/80_dsv4.metal: e4m3 per 32x32 block, e2m1 per 32 with e8m0); there is
  no NVFP4 (per-16 e4m3 + global scale) nor per-row MXFP8 GEMV/MoE kernel.

Architecture pieces with no Espetero counterpart:
- no RoPE: relative-position logits (`wr_du`, `rel_logits_proj`, d_rel 16,
  extent 1024, L2 clip) and log-scaled positions on the full layers;
- short causal convolutions on K and V (static + input-dependent taps,
  `k/v_sconv.weight_proj`), on the attention output and on the MLP output
  (`attn_sconv`, `mlp_sconv`: per-slot conv state);
- attention sinks, sigmoid output gate (`gate_attn`), q/k L2 clipping, value
  norm without gamma; SWA 1024 on 20 of 24 layers;
- attention residuals: per-layer queries over the outputs of earlier
  6-layer blocks (`attn_res.attn_queries/mlp_queries/output_query`);
- MoE 128 x top-8 with gate bias, route scale 8, softcapped gate/up;
- the loop (TML-d24): core layers 6-17, each later pass restarts from the
  prelude output and mixes a "bank" of the previous pass (message queries,
  `middle_cycle_cross_pass_*`) through rank-64 gain/forget controllers for
  q, k, v and MLP; each pass has its own KV/conv cache slots (the same
  virtual-layer scheme as section 1: `LoopPlan` holds the range and the visit
  count, so a fixed per-request pass count 1-5 fits it).

Estimate: a new model file of the GLM-5 port's size (~2k lines host code +
kernels) plus NVFP4/MXFP8 expert kernels, before any parity run.

### Result (2026-11-25, commit f313001; gputurn #5070 engine, #5072 reference, MacBook M1 Max -s)

All of P1-P4 pass (`tests/ref/loop_ref.py compare`, verdict in
`/Volumes/Almacen/runs/2026-11-25-loops/verdict.json`), 2048 tokens each:

| config | mode | mean abs dNLL | max abs dNLL | argmax agree |
|---|---|---|---|---|
| none | tree | 0.00056 | 0.0146 | 99.90 % |
| none | decode | 0.00053 | 0.0144 | 99.95 % |
| block:12-15:0.5 | tree | 0.00062 | 0.0174 | 99.95 % |
| block:12-15:0.5 | decode | 0.00056 | 0.0151 | 100 % |

Mean NLL: reference 1.8511 (none) / 1.8727 (loop), engine 1.8511 / 1.8726.
P4: block:12-15:0:2 tree logits hash 47e115c7a0000127 = none with fused paths off.
