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
Gemma, Qwen3-Omni, LFM2, Spark); B < L - 1; no MTP head (loaded as `none`);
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
