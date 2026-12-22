# Spark-X2.5 / X2.6 GGUF and SparkACEHarness

Espetero serves the GGUF files of XHToken's Spark-X2.5 and X2.6 models
(llama.cpp architecture `spark2_5`), as it serves their MLX and EQ files, and
is a model endpoint for [SparkACEHarness](https://github.com/XHToken/spark-ace-harness),
XHToken's local office agent built around Spark-X2.6-1.7B.

```bash
espetero serve --model XHToken/Spark-X2.6-1.7B-GGUF:Q4_K_M --harness spark-ace
```

## The GGUF files

The loader reads the `spark2_5` header and tensor names
(`blk.N.attn_qkv`, `attn_gate`, `attn_output`, `ffn_gate/up/down`,
`attn_norm`, `ffn_norm`, `token_embd`, `output_norm`, `output`) into the same
Spark layer code the MLX files use: 3 sliding-window layers (window 512, RoPE
over the whole 256-dim head at θ 10⁴) to 1 full layer (RoPE over 64 dims at
θ 5·10⁶), the sigmoid head gate on the attention output, exact-erf GeGLU,
plain RMSNorm. The layer pattern comes from
`attention.sliding_window_pattern`, the RoPE settings from `rope.*` and
`rope.*_swa`; a file with tensors this layout does not have (separate q/k/v,
q/k norms, biases) is refused at load. K-quants are converted at load as for
the other GGUF families. The tokenizer is the file's own (`spark2_5`
pre-tokenizer: llama.cpp's four regexes), the chat template the file's, with
its GLM-style tool calls (`<tool_call>name<arg_key>…</arg_key><arg_value>…`)
parsed into OpenAI tool calls, and so are calls the model writes in
function-call notation inside `<tool_call>` (`name({"key": …})`, the notation
SparkACEHarness's skills use in their text). Sampling defaults are the file's
`general.sampling.*` (temperature 1.0, top-p 0.95, no top-k); llama-server
adds its own min-p 0.05 on top, Espetero does so with `--min-p 0.05`.

Checked on Spark-X2.6-1.7B Q4_K_M (XHToken/Spark-X2.6-1.7B-GGUF, sha256
`7abd9859…fffb7`) against `tools/spark_ref.py`, an fp32 numpy forward pass
over the same file's weights dequantized with gguf-py:

| Prompt | Rows compared | Argmax differences | Max KL | Max \|Δlogit\| |
|:--|--:|--:|--:|--:|
| 700 random ids (650 as the prompt) | 154 | 0 | 5.8·10⁻³ | 0.12 |
| a 298-token chat prompt in the model's template (Chinese and English, an open thought) | 118 | 0 | 1.9·10⁻³ | 0.09 |

Rows come from every pass the engine runs: the prompt's last row, then
decode, tree, verify and split passes over the rest (`build/logits_dump`).

The tokenizer encodes 2023 of 2023 strings (121,594 characters, Chinese
documents among them) as `tokenizers` 0.23.3 does with the release's
`tokenizer.json` (`build/gguf_tok_dump`).

## SparkACEHarness

SparkACEHarness runs its own llama-server build for its local models; Espetero
plugs in as its custom endpoint. In its settings page (Model, Custom
endpoint), or in `~/.sparkaceharness/settings.json`:

```json
{"model": {"source": "custom", "baseUrl": "http://127.0.0.1:8080/v1", "modelId": "espetero",
           "contextWindow": 262144, "outputTokenLimit": 131072}, "toolMode": "auto"}
```

`--harness spark-ace` prints this with the server's address. What the harness
needs from the server, and Espetero does:

- tool calls in the model's GLM format, streamed as OpenAI `tool_calls`, and
  the thought as `reasoning_content`;
- `reasoning_effort: "none"` turns thinking off (the template's
  `enable_thinking`), as llama-server maps it;
- its gateway's budget forcing: when a thought runs away, the gateway sends
  the request again with the thought so far as a final assistant message
  (`reasoning` or `reasoning_content`, empty content, ending with "Stop
  thinking. Act on the reasoning above now…") and thinking off. Espetero
  closes the thought there, as the model's template closes it, and the reply
  is the tool call or the answer (`tests/continue_test.cpp`). Without thinking
  off, a final assistant message that holds only a thought is continued inside
  the open thought, as llama-server does, unless the request sets
  `add_generation_prompt: true` or `continue_final_message: false`.

Until 22 December 2026 Espetero left the thought open with thinking off too. In
the OfficeBench runs below the model closed it by itself every time, but the
4B, turning English meeting minutes into an action list, went on for another
16,000 characters in 9 of 11 such requests, and after three in a row the
harness ends the run. The same 11 requests again: 5 ended in a tool call with
the thought left open, 11 with it closed.

## Spark-ACE OfficeBench

[Spark-ACE OfficeBench V1.1](https://github.com/XHToken/spark-ace-harness/tree/main/benchmarks/officebench)
(`OfficeBench_core20_V1.1`, rubric `EDGE-TIERED-WEIGHTED-14-V1.1-20261215`) is
XHToken's set of 20 Chinese office tasks (documents, spreadsheets, meeting notes,
file clean-up, knowledge-base answers) for SparkACEHarness. Run on Espetero
through the harness itself, one task at a time, 256K context, with the model
on a Mac Studio (M4 Max, 128 GB) and the harness and its office tools on a
second Mac (M1 Max) that reached it through an SSH tunnel. Setup, results by
task and failures on one page: [spark_officebench.md](spark_officebench.md).

| Model | Natural Delivery | Office-Usable | Strict Pass | Mean score | Latency median / mean | Tokens in / out (mean) | Tool calls (mean) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Spark-X2.6-1.7B Q4_K_M (GGUF, 1.77 GB) | 20/20 | 17/20 | 5/20 | 90.7 | 38.8 s / 67.1 s | 182.2K / 10.8K | 17.3 |
| Spark-X2.6-1.7B EQ-C4 (1.23 GB) | 20/20 | 16/20 | 3/20 | 92.3 | 45.6 s / 80.5 s | 225.6K / 10.9K | 18.2 |
| Spark-X2.6-4B EQ-C4 ([Franjarjar/Spark-X2.6-4B-EQ-C4](https://huggingface.co/Franjarjar/Spark-X2.6-4B-EQ-C4)) | 20/20 | 19/20 | 7/20 | 96.8 | 77.5 s / 92.6 s | 108.7K / 6.6K | 14.3 |

XHToken report 20/20, 18/20 and 14/20 for the 1.7B Q4_K_M on an M4 Pro (48 GB)
with their llama-server, at a median of 77.3 s and a mean of 147.3 s a task,
116.6K tokens in (median 99.3K) and 7.8K out, 14.9 tool calls. The median
input here is 105.6K tokens for the Q4_K_M, 111.7K for the 1.7B EQ-C4 and
86.5K for the 4B.

How these were run and scored:

- `tools/officebench_run.mjs` drives SparkACEHarness's engine
  (`@sparkaceharness/core`) headless against `espetero serve --harness
  spark-ace --min-p 0.05`: one conversation per task in a workspace the
  benchmark's own `prepare.py` lays out, the task's query as the message, and
  PC-01's follow-up confirmation as a second message after the first turn.
  Permission requests are allowed, except a file operation's confirmation
  asked for before PC-01's follow-up; questions to the user get no answer.
- Sampling is the models' own (temperature 1.0, top-p 0.95, no top-k) with
  min-p 0.05, as the harness's llama-server samples. Each row is one run: at
  temperature 1.0 tasks pass and fail from run to run (an earlier run of the
  Q4_K_M, at temperature 0.8 and top-k 40, gave 19/20, 17/20, 7/20 and a mean
  of 90.7; its one failure, PC-01, was the parsing fault fixed since: tool
  calls written as `name({...})` inside `<tool_call>`).
- The deliverables are scored by Claude against each task's reference JSON
  and the rubric's 14 items: Office-Usable is "directly usable" or "minor
  edits", Strict Pass every core unit right, every acceptance check passed and
  every deliverable readable. The judge applies the acceptance checks to the
  letter (page and length limits, files left outside `output/`, a sheet named
  in English), so Strict Pass is the number least comparable with XHToken's,
  whose scorer is not part of the release. Natural Delivery and Office-Usable
  turn on whether the agent finished and on what its files say.
- The tasks' workspaces sit side by side in one run folder, outside the
  benchmark's reference answers: an agent that searches above its own
  workspace (two did, with `find`) can see the other tasks' inputs and
  files, never a reference.
- Latency is the harness client's wall time for the task, prompt processing
  and every tool call included. Tokens are the harness's counts per request,
  summed over the task, so a prefix the server had cached counts again at
  every step; one runaway task (the Q4_K_M's QA-02: 89 tool calls, 24 of them
  failed, 1.6M tokens in) moves the means.

The 1.7B EQ-C4 is the 4B release's `c4` rules ([quantize.md](quantize.md),
"Other families": EQ6 for layers 0-7 and the attention projections, EQ5 for
the down projections, EQ4 with codebooks otherwise, GPTQ throughout; the
attention gate BF16, the tied embedding / LM head MLX 6-bit) converted from
XHToken/Spark-X2.6-1.7B with the default calibration. Against the BF16 model
run in fp32, over 202K tokens of wikitext-2 test and C++/Metal code:

| 1.7B file | Bits per weight | KLD mean | KLD p99 | Top-1 agreement | Perplexity ratio |
|:--|--:|--:|--:|--:|--:|
| Q4_K_M (GGUF) | 8.26 (6.92 in the quantized tensors) | 0.120 | 1.21 | 85.7 % | 1.048 |
| EQ-C4 | 5.76 | 0.024 | 0.25 | 93.5 % | 1.040 |

The same files on Chinese chat text (held out from the calibration set
below) and on the 1.7B's own agent output (its reasoning, replies and tool
arguments from the OfficeBench runs, half from each file's runs, 4K context),
KLD mean against the BF16 model in fp32:

| 1.7B file | Bits per weight | Chinese, 2K | Chinese, 8K | Agent output, 4K | Top-1, agent output |
|:--|--:|--:|--:|--:|--:|
| Q4_K_M (GGUF) | 8.26 | 0.055 | 0.059 | 0.035 | 94.1 % |
| EQ-C4 | 5.76 | 0.017 | 0.017 | 0.011 | 96.4 % |
| EQ-C4, mixed calibration | 5.76 | 0.011 | 0.012 | 0.0095 | 96.7 % |
| EQ6, mixed calibration | 6.87 | 0.0028 | 0.0032 | 0.0024 | 98.4 % |

"Mixed calibration" is half the default calibration set and half Chinese chat
text; the EQ6 file is `*g_proj=bf16;model.embedding=affine:8:64:f16;*=eql:6:16+gptq`,
published as [Franjarjar/Spark-X2.6-1.7B-EQ6](https://huggingface.co/Franjarjar/Spark-X2.6-1.7B-EQ6).
The EQ-C4 is not published.

### Repeated runs

At temperature 1.0 one run does not tell the 1.7B files apart, so each was
run three more times (same server flags, same sampling), the EQ6 file with
mixed calibration three times in all, and every run judged the same way:

| 1.7B file, 4 runs unless noted | Office-Usable | Strict Pass | Mean score | Latency median / mean | Tokens in / out (mean) | Tool calls (mean) |
|:--|--:|--:|--:|--:|--:|--:|
| Q4_K_M (GGUF) | 15.25 (13-17) | 3.25 (2-5) | 90.7 (87.9-92.9) | 41.6 s / 56.6 s | 127.7K / 8.5K | 15.0 |
| EQ-C4 | 16.0 (14-17) | 2.5 (1-3) | 91.7 (89.5-92.6) | 55.5 s / 86.0 s | 238.4K / 12.4K | 19.4 |
| EQ6, mixed calibration (1.47 GB, 3 runs) | 17.0 (17-17) | 3.67 (1-5) | 92.9 (91.4-94.2) | 42.5 s / 55.4 s | 106.2K / 7.5K | 14.4 |

Ranges are the lowest and highest run; latency and tokens are the means of
the runs' figures. Natural Delivery was 20/20 in every run but one
(19/20, Q4_K_M).

- The two files finish the same work: over 80 attempts each, the EQ-C4 has
  3 more Office-Usable deliverables, within run-to-run spread. The tasks
  that fail fail the same way on both (MT-01 invents a confirmed task, QA-01
  gets the "below 10 %" threshold wrong, PC-02 moves or copies the photos out
  of their project folders). HR-01, the raise calculation, is the one task
  apart: usable in 2 of 4 runs on the Q4_K_M, 0 of 4 on the EQ-C4 (two of
  those apply the 5 % tier as 5).
- The EQ-C4 spends more: about 1.5x the latency and 1.9x the input tokens,
  from longer tasks rather than slower decoding (both give about 150 output
  tokens a second over a whole task, prompt processing included). Its runs
  have more long loops: the harness cut a runaway thought 3, 3, 5 and 1 times
  in its four runs, 0, 2, 0 and 0 in the Q4_K_M's, and its HR-01 ran to
  114 and 78 tool calls in two of them (the Q4_K_M's longest: QA-02, 89, in one run).
- The loops are not explained by distance from the BF16 model: on the 1.7B's
  own agent output the EQ-C4 is three times closer to it than the Q4_K_M
  (table above), and closer on the text from its own runs than on the
  Q4_K_M's.
- The EQ6 file (mixed calibration) has the best runs of the three, though
  three runs do not separate it from the others: 17 Office-Usable in each,
  mean score 92.9, at the Q4_K_M's latency and with fewer input tokens. The
  harness cut a runaway thought 0, 4 and 2 times, so the loops start there too
  but end sooner. It is the only file with HR-01 and PC-02 both usable in at
  least two runs; PS-02 and EX-01 failed once each.

### Better files: calibration and per-layer widths

A search on 22 Dec 2026 looked for a better file at each of the two sizes above.
What it changed, with the file format and the engine as they were:

- **Calibration**: six captures mixed with `--calib A:w,...` (Chinese chat 0.35,
  the BF16 model's own replies and tool calls on office prompts written for this
  0.25, chat with tools in Spark's template 0.15, calibration_v5 0.10, prose 0.10,
  C/C++ 0.05), about 1.1M tokens. No OfficeBench task, answer or transcript is in it.
- **Encoder**: `--enc-opts schur6,refit`, and the embedding / LM head encoded with
  the calibration statistics too (`affine:B:64:f16+gptq`).
- **Widths per layer**: 32 probes (the model at EQ8, one group at EQ4) gave each
  tensor class and layer its cost in KLD, and an exact allocation spent the bytes.
  Layers 0-7 carry most of the loss on English text and the late `gate_proj`
  almost none, so the even EQ6 file spends its bits in the wrong places.

| 1.7B file | GB | Wikitext + code | Chinese, 2K | Chinese, 8K | Agent output, 4K | Top-1, agent output |
|:--|--:|--:|--:|--:|--:|--:|
| Q4_K_M (GGUF) | 1.77 | 0.119 | 0.055 | 0.059 | 0.035 | 94.1 % |
| EQ-C4, mixed calibration | 1.23 | 0.0223 | 0.0114 | 0.0119 | 0.0095 | 96.7 % |
| **S2** | 1.23 | **0.0161** | **0.0095** | **0.0097** | **0.0059** | 97.6 % |
| EQ6, mixed calibration | 1.47 | 0.0094 | 0.0028 | 0.0032 | 0.0024 | 98.4 % |
| **M2** | 1.46 | **0.0062** | 0.0026 | **0.0027** | **0.0017** | 98.7 % |

KLD against the fp32 BF16 reference; the BF16 weights run by Espetero give
1.6e-5 and 3.4e-6 on the first two columns. Bold: lower than the file of the
same size above it with the 95 % interval of a paired bootstrap over windows
excluding 0 (M2 on Chinese 2K: -7 % [-18, +6], not significant). The files were
chosen on the first two columns and on a separate set of the model's own
replies; the agent output was read once, for these two files (M2 -31 %
[-38, -24], S2 -38 % [-44, -30]).

Widths of M2 (embedding MLX 8-bit) and S2 (embedding MLX 6-bit; 4 = codebook):

| Layers | M2: qkv / out / gate / up / down | S2: qkv / out / gate / up / down |
|:--|:--|:--|
| 0, 2 | 8 / 8 / 6 / 6 / 6 | 6 / 6 / 6 (layer 2: 5) / 6 / 6 |
| 1, 3 | 8 / 8 / 6 / 8 / 8 | 6 / 8 (layer 3: 6) / 6 / 6 / 6 |
| 4-7 | 8 / 8 / 6 / 6 / 6 | 6 / 6 / 5 (layer 5: 6) / 6 / 6 |
| 8-12 | 6 / 8 / 6 / 6 / 6 | 6 / 6 / 5 / 5 / 5 |
| 13-17 | 6 / 6 / 5 / 6 / 6 | 6 / 6 / 4 / 5 / 5 |
| 18-22 | 6 / 6 / 5 / 6 / 6 | 5 / 5 / 4 / 4 / 5 |
| 23-27 | 6 / 6 / 5 / 5 / 5 | 5 / 5 / 4 / 4 / 4 |

Decode, M4 Max, one sequence (`bench_native`, exclusive run, files in ABCDE EDCBA
order, mean of two):

| 1.7B file | Prefill, 4K rows | Decode, context 128 / 8K / 32K |
|:--|--:|--:|
| Q4_K_M (GGUF) | 4,535 tok/s | 222 / 199 / 170 tok/s |
| EQ-C4, mixed calibration | 4,504 tok/s | 236 / 209 / 178 tok/s |
| S2 | 4,473 tok/s | 231 / 205 / 176 tok/s |
| EQ6, mixed calibration | 4,501 tok/s | 220 / 194 / 168 tok/s |
| M2 | 4,467 tok/s | 210 / 187 / 163 tok/s |

M2 decodes 3-4 % slower than the EQ6 file of its size, S2 1-2 % slower than the
EQ-C4. Neither has been through OfficeBench, and neither is published.

**The long thoughts are the model's own.** On 20 short office prompts, five seeds
each, at the harness's sampling, replies still thinking after 4,000 tokens:
BF16 40 of 100, Q4_K_M 49, EQ-C4 mixed 36, S2 44, EQ6 mixed 45, M2 44. The files
do not differ beyond sampling noise (about 5 in 100), so quantization does not
start the runaway thoughts; whether it lengthens them inside a tool loop is
not measured.
