# Spark-X2.6 with SparkACEHarness on Espetero: setup, results and failures

Independent runs of XHToken's
[Spark-ACE OfficeBench V1.1](https://github.com/XHToken/spark-ace-harness/tree/main/benchmarks/officebench)
(20 Chinese office tasks) on 21 December 2026: three Spark-X2.6-1.7B files and one
4B, served by Espetero as SparkACEHarness's custom endpoint. In short:

- A 1.47 GB LaneQuant of the 1.7B gave 17 Office-Usable deliverables of 20 in each of three runs. The official
  Q4_K_M (1.77 GB) gave 13 to 17, 15.25 on average over four runs. **These few runs do not show that one file is
  better than the other**: the gap is within what the Q4_K_M alone varies from run to run.
- The 4B LaneQuant gave 19 of 20 in its one run.
- **Strict Pass is much lower than XHToken's figure** (2.5 to 7 of 20, against their 14). The two are not
  comparable: their scorer is not part of the release, and ours is an AI judge that applies every check to the letter.

## What ran

| File | Source and revision | Size | Public |
|:--|:--|--:|:--|
| 1.7B Q4_K_M | [XHToken/Spark-X2.6-1.7B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF) `547ea7e` | 1.77 GB | yes |
| 1.7B LaneQuant EQ6 | [Franjarjar/Spark-X2.6-1.7B-EQ6](https://huggingface.co/Franjarjar/Spark-X2.6-1.7B-EQ6) `6214b0e`, made from [XHToken/Spark-X2.6-1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B) `6850268` | 1.47 GB | yes |
| 1.7B LaneQuant EQ-C4 | made from the same base | 1.23 GB | no |
| 4B LaneQuant EQ-C4 | [Franjarjar/Spark-X2.6-4B-EQ-C4](https://huggingface.co/Franjarjar/Spark-X2.6-4B-EQ-C4) `9031598` | 2.91 GB | yes |

- **Model server**: Espetero at commit `5c3bba7` (in `main` since 22 December 2026) on a Mac Studio, M4 Max, 128 GB,
  one task at a time, nothing else on the GPU.
- **Harness**: SparkACEHarness 0.1.0 at commit `8bb36b4`, its engine driven headless by
  [`tools/officebench_run.mjs`](../tools/officebench_run.mjs). It and its office tools ran on a second Mac (M1 Max)
  that reached the server through an SSH tunnel, so the task times below include that Mac's tool time and the tunnel.
- **Sampling**: the models' own (temperature 1.0, top-p 0.95, no top-k) with min-p 0.05, llama-server's default.

```bash
espetero serve --model MODEL --harness spark-ace --min-p 0.05 --context 262144 --users 1
node tools/officebench_run.mjs --harness SPARK_ACE_HARNESS_DIR --out RUN_DIR --cases all --base http://127.0.0.1:8080/v1
```

The harness settings the driver writes:

```json
{"model": {"source": "custom", "baseUrl": "http://127.0.0.1:8080/v1", "modelId": "MODEL",
           "contextWindow": 262144, "outputTokenLimit": 131072}, "toolMode": "auto", "disabledSkills": []}
```

One new conversation and workspace per task, the task's query as the message, and PC-01's confirmation as a second
message. Permission requests are allowed (a file operation asked for before PC-01's confirmation is refused);
questions to the user get no answer. No task was repeated or left out.

## Results

| File | Runs | Natural Delivery | Office-Usable | Strict Pass | Mean score | Task time, median / mean | Tool calls |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 1.7B Q4_K_M | 4 | 19-20 | 15.25 (13-17) | 3.25 (2-5) | 90.7 | 41.6 / 56.6 s | 15.0 |
| 1.7B LaneQuant EQ6 | 3 | 20 | 17.0 (17-17) | 3.67 (1-5) | 92.9 | 42.5 / 55.4 s | 14.4 |
| 1.7B LaneQuant EQ-C4 | 4 | 20 | 16.0 (14-17) | 2.5 (1-3) | 91.7 | 55.5 / 86.0 s | 19.4 |
| 4B LaneQuant EQ-C4 | 1 | 20 | 19 | 7 | 96.8 | 77.5 / 92.6 s | 14.3 |

XHToken's published run of the 1.7B Q4_K_M (M4 Pro, 48 GB, their llama-server): 20, 18 and 14 of 20, 77.3 / 147.3 s.
Another Mac, another runtime and another scorer: the times and scores do not compare the two servers.

Runs with an Office-Usable deliverable, by task:

| Task | Q4_K_M | EQ6 | EQ-C4 | 4B |
|:--|--:|--:|--:|--:|
| DOC-01, DOC-02, ET-01, HR-02, KB-01, OF-01, OF-02, PS-01 | all | all | all | all |
| ET-02 after-sales handover | 3/4 | 3/3 | 3/4 | 1/1 |
| EX-01 write four exercises from a blueprint | 2/4 | 1/3 | 2/4 | 1/1 |
| EX-02 review three exercises | 3/4 | 2/3 | 4/4 | 1/1 |
| HR-01 raises and department budgets | 2/4 | 2/3 | 0/4 | 1/1 |
| KB-02 which policy version applies | 3/4 | 3/3 | 4/4 | 1/1 |
| MT-01 action list from meeting minutes | 2/4 | 2/3 | 2/4 | 1/1 |
| MT-02 update a plan from minutes | 3/4 | 3/3 | 4/4 | 1/1 |
| PC-01 clean up files after confirmation | 4/4 | 3/3 | 3/4 | 1/1 |
| PC-02 rename photos by date | 0/4 | 2/3 | 2/4 | 1/1 |
| PS-02 scores from two record sheets | 4/4 | 2/3 | 4/4 | 1/1 |
| QA-01 filter a ledger (below 10 %) | 1/4 | 2/3 | 1/4 | **0/1** |
| QA-02 completion rates by line | 2/4 | 2/3 | 3/4 | 1/1 |

## Failures

What the judge wrote, shortened. The wrong result usually sits in a tidy file that reads as finished.

| Task | File | What went wrong |
|:--|:--|:--|
| QA-01 | 4B | 2 of the 6 rows listed as high risk are medium risk. Its only task that was not usable. |
| QA-01 | EQ6 | 3 of 7 rows (10 %, 12 %, 35 %) do not pass "below 10 %", and are labelled as if they did. |
| QA-01 | Q4_K_M | Leaves out the item at 0 %, the most urgent one, and lists one at exactly 10 %. |
| MT-01 | EQ6 | The room booking has the wrong owner, no deadline and a pending status, and the file is not in `output/`. |
| MT-01 | Q4_K_M | Adds a confirmed task the meeting never agreed, with an invented deadline. |
| HR-01 | EQ6 | Each person's raise is right; one department's budget check is not (870 / -470 instead of 675 / -275). |
| HR-01 | Q4_K_M | Gives a raise to an employee who has left, so that department's budget is wrong too. |
| PC-02 | Q4_K_M | In two runs the photos end up outside the two project folders they had to stay in, and the table says otherwise. |
| QA-02 | EQ6 | Sums are right, but the rates show as 4545 % and 6250 %. |
| EX-01 | EQ6 | Single-choice questions without four options, raw LaTeX in the document. |

- **Long thoughts.** The harness cuts a thought that runs away. That happened 0, 4 and 2 times in the three EQ6 runs,
  0, 2, 0 and 0 in the Q4_K_M's, and 3, 3, 5 and 1 in the EQ-C4's, whose tasks also took about 1.5 times as long.
  Outside the harness, on 20 short office prompts with five seeds each, the BF16 model itself was still thinking after
  4,000 tokens in 40 of 100 replies (Q4_K_M 49, EQ6 45, EQ-C4 36 with the calibration of the EQ6 file). So
  quantization does not start them; whether it adds to them in a tool loop is not measured.
- **A failure of ours.** Before commit `5c3bba7`, 2 of 38 task runs ended with no file: the model wrote its tool call
  as `name({...})` inside `<tool_call>` and Espetero returned it as text.

## The Espetero side

What SparkACEHarness needed from the server, now in `main` (details in [spark.md](spark.md)):

- The `spark2_5` GGUF layout and tokenizer. The Q4_K_M agrees with an fp32 reference on the same weights in the argmax
  of all 272 rows compared.
- The harness's budget forcing: a last message that holds only a thought is continued inside that thought. (Later
  versions close the thought when the request turns thinking off: [spark.md](spark.md#sparkaceharness).)
- Tool calls in the function-call notation above, and `reasoning_effort: "none"` for no thinking.
- Prompt checkpoints at Spark's turn markers. The harness drops the reasoning of earlier steps, so a step's prompt no
  longer starts with the whole previous one; a checkpoint after the last assistant header keeps the rest. In one task
  of 11 requests, 56,876 of 68,384 prompt tokens came from the cache, 34,340 before.

## The LaneQuant files

LaneQuant is the quantized format `espetero quantize` writes ([quantize.md](quantize.md)). The EQ6 file is 6-bit with
GPTQ, the attention gate kept in BF16 and the embedding / LM head in 8-bit:

```bash
espetero quantize --model XHToken/Spark-X2.6-1.7B --out OUT \
  --fmt '*g_proj=bf16;model.embedding=affine:8:64:f16;*=eql:6:16+gptq' \
  --calib default.calib.safetensors:0.5,chinese_chat.calib.safetensors:0.5
```

Its calibration text is half Espetero's default set and half Chinese conversations from
[allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture); no OfficeBench text is in it.

Distance from the BF16 model in fp32 (mean KLD, lower is closer):

| 1.7B file | Wikitext and code | Chinese, 2K | Agent output, 4K |
|:--|--:|--:|--:|
| Q4_K_M | 0.119 | 0.055 | 0.035 |
| LaneQuant EQ-C4 | 0.024 | 0.017 | 0.011 |
| LaneQuant EQ6 | 0.0094 | 0.0028 | 0.0024 |

Closer to the original is not the same as better at the tasks: the EQ-C4 is three times closer than the Q4_K_M on
agent output and does not separate from it on OfficeBench. The BF16 model was not run on OfficeBench, so the ceiling is
unknown. One sequence decodes at about 220 tokens a second on the M4 Max with the Q4_K_M and with the EQ6 file alike.

## Limits

- **The judge is Claude**, an AI model, working from the suite's reference files and 14-item rubric, not XHToken's
  scorer. No person re-scored the files, and the judge could see which run it was scoring.
- 1 to 4 runs per file at temperature 1.0; single tasks pass and fail from run to run.
- The EQ6 file was made after the first Q4_K_M and EQ-C4 runs had been seen. Its calibration holds no OfficeBench text,
  but the "agent output" column above is measured on the 1.7B's replies from those first runs, and was known when the
  file was chosen for the repeated runs.
- Espetero and LaneQuant are ours. XHToken had no part in these runs.
