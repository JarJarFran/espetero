# End-to-end checks (`build/e2e`)

`build/e2e` runs a group of end-to-end checks against a built `build/espetero`
and real models: it starts servers, sends requests, runs `espetero quantize`,
reads the checkpoints it writes, and grades each check PASS or FAIL. It is C++
like the engine, needs no Python, and depends only on `src/util/json.h`.

```
make build/espetero build/e2e
build/e2e list
build/e2e GROUP --model DIR [--model DIR ...] [--out DIR] [--tmp DIR] [--bin build/espetero]
```

- Exit 0 when every graded check passed, 1 when one failed, 2 on a usage error.
- Results go to `--out` (default `build/e2e-out/GROUP/`): `results.json` (one
  row per check: name, ok, detail), the server and quantize logs, and the plain
  replies a group recorded.
- Big files (checkpoints, captures) go to `--tmp`, else `$E2E_TMP/GROUP-PID`,
  else `$TMPDIR`. Point `E2E_TMP` at a disk that can take them.
- Models are read from the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME`, or
  `~/.cache/huggingface/hub`); nothing is downloaded.
- On the shared Macs every group that loads a model runs through gputurn:
  `gputurn -s -- build/e2e GROUP --model {model}`.

## Groups

| group | branch | what it checks |
|---|---|---|
| plain | every build | the plain replies of each `--model` (greedy, undrafted; chat and completions with logprobs) to `plain.json`: a build's reference |
| compare | every build | `compare A.json B.json`: two builds' plain replies identical, text, tokens and logprobs |
| api | every build | the HTTP API agrees with itself: deterministic greedy, stream = non-stream, logprob tokens join to the text, tokenize round trip, usage, `/v1/messages`, 4xx refusals |
| quant | every build | `quantize --calib none` twice is bit-identical, `--only` writes a subset of the same tensors, the checkpoint serves |
| continue | feat/continue-final | `continue_final_message`, `add_generation_prompt false` and `/v1/messages` prefill continue the uncut reply |
| bias | feat/logit-bias | `logit_bias`: bans, forced tokens, unbiased logprobs, refusals, sampling, penalties, prompt-lookup drafts |
| inspect | feat/inspect | `espetero inspect` over every model on the Mac: no crash, metadata only, the headers' sizes, supported = `serve` loads it |
| hub | feat/quantize-hub | `quantize --model ORG/NAME` offline: the cached snapshot = its path, `@main`, `@commit`, refusals, relative paths |
| plan | feat/quantize-plan | `quantize --plan`: its totals and rows = the real run's checkpoint; a big model in seconds; MLX sources refused |
| calib | feat/calib-mix | `--calib A:0.6,B:0.4`: the native mix = an independent float64 mix bit for bit; checkpoints; 3:2 = 0.6:0.4 |
| lora | feat/quantize-lora | `quantize --lora`: `eq_format.lora`, the capture sees the adapter, EQ closer to its own 16-bit model, the hash covers the weights, refusals |
| mlx | feat/mlx-lora | `serve --lora` with an mlx_lm adapter (written here from the PEFT one) = its PEFT twin bit for bit; refusals |

## Adding a group

One file per feature, `tests/e2e/g_NAME.cpp`, on the feature's branch:

```cpp
#include "harness.h"
using namespace e2e;

E2E_GROUP("name", "one line: what it checks") {
  Results res;
  const std::string out = out_dir(args), m = args.need("model");
  Server s(bin(args), serve_args(m), out + "/serve.log");
  if (!res.check("serve ready", s.start(), s.error)) return res.finish(out);
  const Reply r = chat(s, arr({msg("user", "Count from 1 to 5.")}));
  res.check("N1 a reply", r.status == 200 && !chat_text(r).empty(), short_text(r.body, 200));
  return res.finish(out);
}
```

The Makefile picks up every `tests/e2e/*.cpp`. `harness.h` has the pieces:
processes (`run`, `spawn`), HTTP (`http`, `Server`, `chat`, `complete`,
`stream_text`), files and safetensors (`st_index`, `st_bytes`, `st_floats`,
`st_write`, `st_compare`), `quantize`, the plain request set, and `Results`.
Name checks with a letter and a number, write each one's criterion in its name,
and put what was measured in its detail.
