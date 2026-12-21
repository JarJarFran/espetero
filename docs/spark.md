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
  thinking. Act on the reasoning above now…") and thinking off. Espetero, as
  llama-server, continues that message inside the open thought: the model
  closes it and calls the tool or answers (`tests/continue_test.cpp`). Any
  final assistant message that holds only a thought is continued this way
  unless the request sets `add_generation_prompt: true` or
  `continue_final_message: false`.

## Spark-ACE OfficeBench

[Spark-ACE OfficeBench V1.1](https://github.com/XHToken/spark-ace-harness/tree/main/benchmarks/officebench)
(`OfficeBench_core20_V1.1`, rubric `EDGE-TIERED-WEIGHTED-14-V1.1-20261215`) is
XHToken's set of 20 Chinese office tasks (documents, spreadsheets, meeting notes,
file clean-up, knowledge-base answers) for SparkACEHarness. Run on Espetero
through the harness itself, on a Mac Studio (M4 Max, 128 GB), one task at a
time, 256K context:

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

The two 1.7B files are one run each, and at temperature 1.0 one run does not
tell them apart on these 20 tasks: Office-Usable 17 and 16, mean score 90.7
and 92.3, while the Q4_K_M's earlier run had two more Strict Passes than its
second.
