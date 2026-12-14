# Espetero in Atomic Chat

[Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat) runs GGUF
models with llama.cpp's `llama-server`, started by its core
(`atomic-chat-core`). Espetero's llama-server mode can stand in for it:
Atomic Chat finds a program named `llama-server` in a folder of its data
folder, starts it with llama-server's options, waits for it, and sends
chats to it. Nothing in Atomic Chat changes.

Checked with Atomic Chat 2.6.11 (core 0.25.5) on an M1 Max (macOS 27),
with Qwen3.5-9B Q4_K_M: the app lists the folder as a backend, and its
core starts Espetero, waits for it and gets replies (plain and streamed,
with the model's reasoning, past 1024 tokens).

## Set it up

**1. Install both.** Atomic Chat from its
[releases](https://github.com/AtomicBot-ai/Atomic-Chat/releases) (the
`.dmg`), Espetero with Homebrew:

```bash
brew install JarJarFran/espetero/espetero
```

**2. Give Atomic Chat Espetero as a llama.cpp backend.** Atomic Chat keeps
its llama.cpp builds under
`~/Library/Application Support/Atomic Chat/data/llamacpp-upstream/backends/<version>/<backend>/`;
a link named `llama-server` in a folder of that shape is enough:

```bash
D="$HOME/Library/Application Support/Atomic Chat/data/llamacpp-upstream/backends/b11000-espetero/macos-arm64-espetero"
mkdir -p "$D" && ln -sf "$(command -v espetero)" "$D/llama-server"
```

The link points at Homebrew's `espetero`, so it survives `brew upgrade`.
The two folder names matter:

- `b11000-espetero`: Atomic Chat reads a build number from the version
  and gives options by it. 11000 is new enough for every option of its
  chat models (answer cap, reasoning budget, MTP drafts) and older than
  the ones it adds for its decision model, which Espetero does not serve.
- `macos-arm64-espetero`: at every start Atomic Chat moves a backend to
  its own bundled llama.cpp when that one is newer *and of the same
  type*. A type of its own keeps your choice across restarts and updates;
  named `macos-arm64`, it would be replaced by the bundled build.

**3. Choose it.** Restart Atomic Chat. In the settings of its llama.cpp
engine (the `llamacpp-upstream` provider, *Llama.cpp Inference Engine*),
the backend list now holds `b11000-espetero/macos-arm64-espetero` beside
the bundled build (`b13132/macos-arm64` in 2.6.11); choose it. Models then
load through Espetero. The app's log
(`~/Library/Application Support/Atomic Chat/data/logs/app.log`) lists it:

```
[configureBackends] Got 2 backends: b13132/macos-arm64, b11000-espetero/macos-arm64-espetero
```

Atomic Chat's other GGUF engine, its TurboQuant llama.cpp (the `llamacpp`
provider), keeps its own builds and is not changed.

**4. Your models.** GGUF files downloaded in the app work as they are. A
GGUF already on disk can be added without copying it: a folder with a
`model.yml` under `data/llamacpp/models/`:

```bash
M="$HOME/Library/Application Support/Atomic Chat/data/llamacpp/models/Qwen3.5-9B-Q4_K_M"
mkdir -p "$M" && cat > "$M/model.yml" <<EOF
model_path: /path/to/Qwen3.5-9B-Q4_K_M.gguf
name: Qwen3.5-9B-Q4_K_M
size_bytes: $(stat -f %z /path/to/Qwen3.5-9B-Q4_K_M.gguf)
source: local
EOF
```

To check that Espetero answers: the engine's log starts with

```
[espetero] as llama-server: espetero serve --model … --port P …
```

with the options Atomic Chat's settings became.

To go back, choose the bundled build again, or delete the
`b11000-espetero` folder.

## What Atomic Chat sends, and what it becomes

Atomic Chat 2.6.11 starts a chat model with

```
--no-webui --jinja -m MODEL -a ID --port P -ngl -1 --flash-attn auto
--cont-batching --parallel 2 -kvu --no-reasoning-preserve
--reasoning-budget 8192 --reasoning-budget-message "…" --fit on
```

and, when you set them, `--ctx-size N` (or its fit's own), `--n-predict
N`, `--spec-type draft-mtp --spec-draft-n-max 2` (MTP on) and
`--cache-type-k/-v` types. Its API key travels in `LLAMA_API_KEY`.

| llama-server | Espetero |
|---|---|
| `-m`, `-a`, `--port`, `--host` | `--model`, `--name`, `--port`, `--host` |
| `--parallel N` | `--users N` |
| `--ctx-size N` | `--context N` and `--kv-tokens N`: each conversation up to N tokens, and N tokens of KV for all of them together, as llama.cpp (with Atomic's `-kvu`, shared); none: Espetero sizes the context from the free memory |
| `-n N` / `--n-predict N` | `--max-tokens N`, the cap of requests with no `max_tokens`; none or -1: no cap, as llama-server |
| `--reasoning-budget N`, `--reasoning-budget-message T` | the same: at N reasoning tokens the message and the reasoning's close are written and the reply goes on from there; requests set their own with `reasoning_budget_tokens` |
| (enable_thinking, which llama-server passes to the chat template) | `--thinking on`, off with `--reasoning off`, `--reasoning-budget 0` or `enable_thinking: false` in `--chat-template-kwargs`; a request's own setting wins |
| `--spec-type draft-mtp`, `--spec-draft-n-max N` | MTP drafts with the model's head while they pay, at most N |
| `--embedding --pooling mean` | `/v1/embeddings` with mean pooling |
| `--fit`, `--flash-attn`, `-ngl`, `-kvu`, `--cont-batching`, `--cache-type-k/-v`, threads, batch sizes | ignored (Espetero's own memory plan, kernels and KV format) |

Espetero writes llama.cpp's ready line (`server is listening on … -
starting the main loop`) only once the model is ready: Atomic Chat's core
takes the first line of that kind as ready and sends at once.

## Limits

- The settings Atomic Chat shows for llama.cpp (KV cache types, batch
  sizes, GPU layers, fit) do not reach Espetero; its context follows
  *Context size* when you set one.
- Its TurboQuant engine's KV formats (`turbo2`–`turbo4`) are that
  engine's; Espetero keeps its own KV.
- Models Espetero does not run (see [What it runs](../README.md#what-it-runs)) fail to load
  with its message; choose the bundled build for them.
