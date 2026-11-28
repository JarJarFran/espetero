# Unsloth files and Unsloth Studio

Espetero reads what Unsloth publishes and what an Unsloth fine-tune writes,
and it can stand in for llama.cpp's `llama-server` under Unsloth Studio on a
Mac. The guide below sets the two up together; the sections after it list
what is read, how, and where the limits are.

## Set up Espetero and Unsloth Studio

Checked with Unsloth Studio 2026.10.3 on an M1 Max (macOS 26).

**1. Install both.**

```bash
brew install JarJarFran/espetero/espetero
```

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

The first builds Espetero from source (Xcode Command Line Tools needed);
the second is Unsloth's own installer, which puts `unsloth` in
`~/.local/bin` and Studio in `~/.unsloth/studio`. Unsloth Desktop (the
`.dmg`) is the same Studio in an app. Check that your Espetero has the
llama-server mode: `espetero llama-server --version` prints
`version: 1 (espetero-X)`; a release without it prints only
`espetero X`.

**2. Give Studio Espetero as its llama-server.** Studio runs GGUF models
with a program named `llama-server`; a link of that name to Espetero is
enough:

```bash
mkdir -p ~/.local/espetero-llama && ln -sf "$(command -v espetero)" ~/.local/espetero-llama/llama-server
```

The link points at Homebrew's `espetero`, so it survives `brew upgrade`.
Then tell Studio where it is, in one of three ways (Studio reads them in
this order):

- For `unsloth studio` started from a terminal, in `~/.zshrc`:

  ```bash
  export LLAMA_SERVER_PATH="$HOME/.local/espetero-llama/llama-server"
  ```

  Open a new terminal afterwards.
- For Unsloth Desktop or anything started from the Dock or Finder, which
  does not read the shell profile:

  ```bash
  launchctl setenv LLAMA_SERVER_PATH "$HOME/.local/espetero-llama/llama-server"
  ```

  then quit Desktop completely and open it again. `launchctl setenv`
  lasts until you log out or restart the Mac; run it again then, or use
  the next way.
- In Studio itself: Settings, *GGUF inference engine*, *Custom llama.cpp
  folder*: choose `~/.local/espetero-llama`. Studio keeps it across
  restarts and updates; an environment variable, if set, wins over it.
  (The check above used `LLAMA_SERVER_PATH`; this setting is read by the
  same code but was not part of it.)

**3. Start Studio and load a model.**

```bash
unsloth studio
```

Choose a GGUF model of a family Espetero runs, such as
`unsloth/Qwen3.8-27B-GGUF` with a quantization that fits your Mac
(`espetero recommend` lists them), or a Qwen3.5, Qwen3.6 or Gemma 4
GGUF. In the model's run settings, *Speculative decoding*:

- *Auto* (or *MTP*): Espetero drafts with the model's MTP head
  (Unsloth publishes it beside the file, in `MTP/`), while the drafts pay.
- *Off*: no drafts.

To check that Espetero is the one answering: Studio writes the engine's
log to `~/.unsloth/studio/logs/llama-server/llama-…-port-P-try0.log`, and
its first line is

```
[espetero] as llama-server: espetero serve --model … --port P …
```

with the options Studio's settings became (`--speculation off` under
*Off*). Studio gives the engine its own API key, so `GET /props` on that
port answers only with it; when it does, its `build_info` reads
`espetero X`.

**4. Serve a fine-tune.** After a fine-tune (in Studio, or with Unsloth
Core anywhere), its export gives one of three things; for the owner
account Studio keeps them under `~/.unsloth/studio/outputs/` and
`~/.unsloth/studio/exports/`:

- **A GGUF export** of a supported family is a GGUF like Unsloth's own:
  Studio loads it through Espetero, as in step 3.
- **The LoRA adapter** (`adapter_config.json`,
  `adapter_model.safetensors`): serve it on the base checkpoint it was
  trained on, merged at load:

  ```bash
  espetero serve --model unsloth/Qwen3.5-0.8B --lora ~/path/to/lora_model
  ```

- **The merged 16-bit export** (`merged_16bit`): `espetero serve --model
  ~/path/to/merged` (text only).

Studio itself runs safetensors models (the adapter, the merged export) in
its own MLX process, not through llama-server, so these two reach
Espetero only through `espetero serve`, which any OpenAI or Anthropic
client can then use. One caveat for QLoRA runs (`load_in_4bit=True`): the
adapter learned its update on the 4-bit base, so to get the trained
model's replies pass `--lora` with the `-bnb-4bit` checkpoint it was
trained on (`--model unsloth/X-unsloth-bnb-4bit --lora …`); on the 16-bit
base its replies differ by the base's 4-bit rounding, and so does
Unsloth's merged export ([details](#files)).

**5. When something goes wrong.**

- *The model does not load and Studio's log shows Espetero's refusal.*
  Studio's memory estimate is llama.cpp's; Espetero checks the model
  against the Mac again at start and refuses one that cannot fit, with
  what it needs and a context that fits. Lower the context length in the
  run settings or take a smaller quantization.
- *A safetensors or MLX model runs, but not through Espetero.* Expected:
  Studio sends only GGUF models to llama-server. Use `espetero serve` for
  the others (step 4).
- *A Studio setting has no effect.* Options Espetero sizes itself (GPU
  layers, batch sizes, threads, flash attention, KV cache types, CPU MoE)
  are accepted and ignored, and Studio does not offer what Espetero's
  `--help` does not list (reasoning budgets, DSpark and DFlash drafters,
  the KV cache saved to disk). Model families Espetero does not run are refused with
  the list, also for Studio's GGUF embedding and voice models.
- *Back to llama.cpp:* remove the `LLAMA_SERVER_PATH` line from
  `~/.zshrc`, run `launchctl unsetenv LLAMA_SERVER_PATH`, set the
  *Custom llama.cpp folder* back to *Automatic (bundled)*, and restart
  Studio. The link in `~/.local/espetero-llama` can stay; nothing else
  was changed.

## Files

| Unsloth file | `--model` | How Espetero holds it |
|---|---|---|
| GGUF, one file (`unsloth/X-GGUF:UD-Q4_K_XL`, `:Q8_0`, ...) | `unsloth/X-GGUF:QUANT` or the `.gguf` path | every block type as stored, converted to the engine's affine codes without requantizing |
| GGUF split by gguf-split (`X-00001-of-00003.gguf`; BF16 and Q8_0 of the larger models) | `unsloth/X-GGUF:QUANT`, or any part's path | every part mapped; metadata and tokenizer from the first. `pull`, `list` and `rm` take all parts |
| GGUF dynamic 1- and 2-bit (`UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_M`) | as above | IQ1_S and IQ1_M as 4-bit codes, IQ2_XXS as 8-bit codes (exact, see below) |
| MTP heads (`MTP/mtp-*.gguf`) | found beside the model, or `--mtp PATH` | the model's draft head |
| Hugging Face 16-bit checkpoint (`unsloth/Qwen3.5-9B`, a fine-tune's `save_pretrained_merged(..., "merged_16bit")`) | the repo id or the directory | text model (no vision tower, no MTP head); dense matrices as fp16, fused experts as 8-bit copies |
| bitsandbytes 4-bit (`unsloth/X-unsloth-bnb-4bit`, `-bnb-4bit`) | the repo id or the directory | NF4 matrices as 8-bit codes, one half scale and bias per 32 weights; the matrices bitsandbytes left in 16 bits (Unsloth's dynamic 4-bit keeps some) as fp16 |
| LoRA adapter (`model.save_pretrained("lora_model")`: `adapter_config.json`, `adapter_model.safetensors`) | `--lora DIR` beside `--model` of the checkpoint it was trained on | merged at load: W + (lora_alpha / r) B A (`use_rslora`: / sqrt(r); `rank_pattern`, `alpha_pattern` per module) |
| mlx_lm LoRA adapter (`mlx_lm.lora`'s output: `adapter_config.json` with `lora_parameters`, `adapters.safetensors`) | `--lora DIR` beside `--model` of the Hugging Face 16-bit or bnb 4-bit checkpoint | merged at load: W + scale (a b)^T, `lora_a` [in, r], `lora_b` [r, out], `scale` from `lora_parameters`; names under `model.layers.*` or `language_model.model.layers.*` |

The families are Espetero's own (Qwen3.5 / 3.6 / 3.8 and their fine-tunes,
Qwen3.8-Flash-Next, Gemma 4, GLM-5.3-Flash GGUF); a file of another
architecture is refused with the list.

**Accuracy.** IQ2_XXS, IQ1_S and IQ1_M blocks are converted exactly: the
affine form differs from ggml's dequantization only by the fp16 rounding of
each group's scale and bias, and the float decoder matches gguf-py bit for
bit (`tests/gguf_iq_test.mm`, random blocks of every grid index and scale).
NF4's 16 levels are uneven, so they cannot be affine 4-bit codes; as 8-bit
codes each level is held to within 0.5 / 127 of its block's absmax (on
unsloth/Qwen3.8-27B-unsloth-bnb-4bit's layer-3 `k_proj`: largest error 7.6e-4,
0.65 % relative RMS against bitsandbytes' dequantization in numpy;
`tests/bnb_nf4_test.mm`). A LoRA merge is fp32 and matches numpy to 3e-8.

**QLoRA adapters.** An adapter trained with `load_in_4bit=True` learned its
update on the 4-bit (NF4) base, and Unsloth's `save_pretrained_merged(...,
"merged_16bit")` of such a run is the dequantized NF4 base plus the update,
not the 16-bit base plus it. `--lora` on the 16-bit base gives PEFT's merge
of the adapter (what transformers and llama.cpp give for the same files),
so its replies differ from that merged export by the base's 4-bit rounding.
On a real one (`stratosphere/qwen3.5-0.8b-slips-immune-summarization`,
r 64, rsLoRA, attention, linear-attention and MLP matrices): `--lora`
replies match a float64 merge of the adapter into the 16-bit base (log
probabilities within 0.003, one reply parting at a near tie of 9e-5);
against the repo's merged export the weight differences are 10 to 15
times the adapter's own update, and simulated NF4 rounding of the base
accounts for them. For the replies of the trained model, pass `--lora` with
the bitsandbytes checkpoint it was trained on, when one is published.

**Memory.** Codes are bytes where the engine's kernels need them: IQ2_XXS
takes 9 bits a weight on the GPU (2.06 in the file), NF4 9 (4.5 in the
file), IQ1_S 5 and IQ1_M 6. `espetero serve` and `pull` count it before
loading or downloading, as for every file. With `--lora` on a bitsandbytes
checkpoint the adapted matrices are fp16 (16 bits a weight), and the check
counts them so.

**Not read.** bitsandbytes FP4 and 8-bit, bitsandbytes experts, DoRA
(PEFT's `use_dora`, mlx_lm's `"fine_tune_type": "dora"`), mlx_lm full
fine-tunes (`"fine_tune_type": "full"`: the result is a checkpoint, pass it
as `--model`), older mlx_lm configs with an `alpha` beside `scale`, adapters with `modules_to_save` (embedding or LM-head copies),
adapters for GGUF or MLX files (merge them into the 16-bit checkpoint first,
or pass that checkpoint with `--lora`; `lora.h` has the MLX affine
dequantize such a merge needs, the loader does not use it yet), LoRA on
fused or stacked experts (mlx_lm's `LoRASwitchLinear`). Adapters of a vision
tower are left out with a note: a 16-bit or bnb checkpoint is served as text.
An mlx_lm adapter trained on a quantized MLX base learned its correction
against that base, as a QLoRA adapter did against NF4: merged into the 16-bit
checkpoint it gives the 16-bit base plus the adapter, close to but not the
replies of the trained model.

## Espetero as Unsloth Studio's engine

On a Mac, Unsloth Studio runs every GGUF model through llama.cpp's
`llama-server`, which it looks for first in `LLAMA_SERVER_PATH`. Started under
that name, Espetero takes llama-server's command line and answers the
llama.cpp endpoints Studio calls, so Studio drives it without changes
(setup: [above](#set-up-espetero-and-unsloth-studio);
`espetero llama-server ARGS` is the same as the link).

What Studio relies on, and what Espetero does with it:

- **Probes.** `--version` prints `version: 1 (espetero-X)` (a build number of
  1 reads as unknown, i.e. current); `--help` lists, in llama-server's layout,
  only the options Espetero takes, `--spec-type [none,draft-mtp]` and
  `--spec-draft-n-max` among them; `--list-devices` names the Mac's GPU
  (`MTL0`). Studio then offers MTP speculative decoding and leaves out what
  Espetero does not take: `--reasoning`, `--metrics`, `--slot-save-path`,
  `--cache-ram`, `--ctx-checkpoints`, DSpark and DFlash drafters, reasoning
  budgets.
- **Command line.** `-m` (any part of a split GGUF), `--port`, `--host`,
  `-c` (0: Espetero's default), `--parallel` (`--users`), `--mmproj`,
  `--no-mmproj`, `--alias` (`--name`), `--api-key` and `--api-key-file` (the
  key reaches the server through the environment, out of the process list),
  `-md` with an MTP GGUF (`--mtp`), `--spec-draft-n-max` (`--draft`), and
  `LLAMA_ARG_MODEL`, `LLAMA_ARG_PORT`, `LLAMA_ARG_HOST`, `LLAMA_ARG_CTX_SIZE`,
  `LLAMA_ARG_N_PARALLEL`, `LLAMA_ARG_MMPROJ`, `LLAMA_ARG_SPEC_TYPE`,
  `LLAMA_API_KEY`. The rest of llama-server's options (GPU layers, batch
  sizes, threads, flash attention, KV types, fit, CPU MoE) are accepted and
  ignored: Espetero sizes these itself. Unknown options are ignored with a
  warning. The resulting `espetero serve` command line is the log's first
  line.
- **Speculative decoding** follows llama-server: none unless asked. An MTP
  type (`--spec-type draft-mtp`), `-md` with an MTP head, or
  `--spec-default` (llama-server's default drafting): Espetero's MTP drafts
  with the head it finds, while they pay; `ngram-*` types: prompt-lookup
  drafts only; no option or `--spec-type none`: off. Studio counts a Qwen
  GGUF as MTP-capable only when the head is inside the file, and Unsloth's
  keep it apart (`MTP/mtp-*.gguf`), so under Auto or MTP Studio sends
  `--spec-default` and Espetero drafts with that head; Studio's Off sends
  no option and turns drafting off.
- **Endpoints.** `GET /health` without the key (503 while the model loads,
  as llama-server); `GET /props` (`default_generation_settings.n_ctx`,
  `total_slots`, `chat_template`, `modalities`); `GET /slots`
  (`is_processing`); `POST /tokenize`, `/detokenize`, `/apply-template`,
  `/v1/chat/completions/input_tokens`; `POST /completion` (llama.cpp's
  native completions, streamed or not); and Espetero's own
  `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
  `/v1/messages`, whose streams carry llama.cpp's `timings`
  (`prompt_n`, `cache_n`, `predicted_n`, `prompt_per_second`,
  `predicted_per_second`, ...) on the finish chunk. `repeat_penalty` is read
  as `repetition_penalty`; `return_progress`, `timings_per_token`,
  `thinking_budget_tokens` and `response_fields` are accepted and ignored.
- **Lifecycle.** Studio waits for `/health`, reads `/props`, and stops the
  server with SIGTERM: Espetero stops its generations once the current pass
  completes and exits.

Limits under Studio: Studio sends `continue_final_message` to resume a cut
reply, and Espetero continues the final assistant message (the reply holds
only the continuation; see "Continuing an assistant message" in
configuration.md); `logit_bias` is
refused (422) as elsewhere in Espetero; Studio's own memory estimate is
llama.cpp's, and Espetero checks the model against the Mac again at start
(a model that cannot fit is refused there, with the numbers, in Studio's
log). Studio runs safetensors models in its own MLX process, not through
llama-server, so they do not reach Espetero this way.

`build/espetero llama-server` was checked against a client that does what
Studio's `LlamaCppBackend` does (its probes, command line, health wait,
`/props`, tokenize round trip, the streamed chat body it sends and the
fields it reads back, `/completion`, `/slots`, SIGTERM), and under Unsloth
Studio 2026.10.3 itself (`unsloth studio run --api-only` on
unsloth/Qwen3.8-27B-GGUF:UD-IQ2_XXS, M1 Max): Studio's capability probe
reads MTP and the draft depth; Studio's OpenAI chat (plain, streamed,
multi-turn, thinking off), Anthropic messages and Responses endpoints
answer; a 5.4K-token prompt is answered; Auto launches the engine with
`--spec-default` and Off with no speculative option; the engine exits with
Studio within 2 s of SIGTERM.
