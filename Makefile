# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Francisco José García Barbero

# Espetero build (Apple clang, Command Line Tools only; Metal kernels are
# embedded and compiled by the driver at load).
CXX      ?= clang++
BUILD    ?= build
# The oldest macOS the binary runs on (Metal Shading Language 3.2 needs macOS 15).
MACOS_MIN ?= 15.0
CXXFLAGS ?= -std=c++20 -O3 -mcpu=apple-m1 -mmacosx-version-min=$(MACOS_MIN) -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
OBJCFLAGS = -fobjc-arc
# A plain `make` builds on every core: GNU Make 3.81 (the Command Line Tools'
# make) runs one job at a time unless -j is on its command line, and the
# serial build took 70 s on an M1 Max. `make all` and the other goals build
# as asked.
NPROC := $(shell sysctl -n hw.ncpu 2>/dev/null || echo 4)
.DEFAULT_GOAL := default
.PHONY: default
default:
	@$(MAKE) --no-print-directory -j$(NPROC) all
FRAMEWORKS = -framework Metal -framework Foundation -framework CoreFoundation -framework IOKit -framework ImageIO -framework CoreGraphics

KERNELS := $(sort $(wildcard kernels/*.metal))

$(BUILD)/kernels_src.h: $(KERNELS)
	@mkdir -p $(BUILD)
	@{ echo 'static const char espetero_kernels_metal[] = R"ESPETEROK('; cat $(KERNELS); echo ')ESPETEROK";'; \
	   echo 'static const unsigned espetero_kernels_metal_len = sizeof(espetero_kernels_metal) - 1;'; \
	   echo '[[maybe_unused]] static const char espetero_kernels_load_metal[] = R"ESPETEROK('; \
	   cat kernels/00_common.metal kernels/08_repack.metal; echo ')ESPETEROK";'; \
	   echo '[[maybe_unused]] static const unsigned espetero_kernels_load_metal_len = sizeof(espetero_kernels_load_metal) - 1;'; } > $@

$(BUILD)/json.o: src/util/json.cpp src/util/json.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

MODEL_HDRS := $(wildcard src/model/impl/*.h) src/model/api.h src/util/json.h src/util/model_family.h src/server/version.h
$(BUILD)/model.o: src/model/model.mm $(MODEL_HDRS) $(BUILD)/kernels_src.h
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) -c $< -o $@

# Parity against the JEVfire reference engine (optional): needs its native sources.
JEVFIRE_NATIVE ?= ../jevfire/native
$(BUILD)/parity_test: tests/parity_test.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(JEVFIRE_NATIVE)/src $^ $(FRAMEWORKS) -o $@

.PHONY: clean
clean:
	rm -rf $(BUILD)

# Quality cost of a kernel option on batched decode (Fase 3): KLD / top-1 / greedy divergence vs an in-process baseline.
$(BUILD)/batch_kld: tests/batch_kld.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

$(BUILD)/bench_native: tests/bench_native.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Final-normed hidden states over a KLD harness reference's windows
# (kld_harness.py eval --fmt espetero:...).
$(BUILD)/kld_dump: tests/kld_dump.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# The engine's MLP activations of one pass through the calibration taps (LingSante's
# SwiGLU-limit check).
$(BUILD)/clamp_taps: tests/clamp_taps.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Per-token NLL over token windows with an optional layer repetition
# (docs/loops.md; parity against bucle.py, tests/ref/loop_ref.py).
$(BUILD)/loop_nll: tests/loop_nll.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# A checkpoint's tile image (src/model/impl/tiles.h).
$(BUILD)/espetero_tiles: tests/tiles.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# ---- modules (plain C++ unless noted)
TOK_SRC    := $(wildcard src/tok/*.cpp)
TMPL_SRC   := $(wildcard src/tmpl/*.cpp)
HTTP_SRC   := $(wildcard src/http/*.cpp)
VISION_SRC := $(wildcard src/vision/*.cpp)
VISION_MM  := $(wildcard src/vision/*.mm)
ENGINE_SRC := $(wildcard src/engine/*.cpp)
SERVER_SRC := $(wildcard src/server/*.cpp)
QUANT_SRC  := $(wildcard src/quant/*.cpp)
QUANT_MM   := $(wildcard src/quant/*.mm)
SERVER_MM  := $(wildcard src/server/*.mm)

OBJS := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC) $(HTTP_SRC) $(VISION_SRC) $(ENGINE_SRC) $(QUANT_SRC) $(SERVER_SRC)) \
        $(patsubst src/%.mm,$(BUILD)/obj/%.o,$(VISION_MM) $(SERVER_MM) $(QUANT_MM))

$(BUILD)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/obj/%.o: src/%.mm
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -MMD -MP -c $< -o $@

-include $(OBJS:.o=.d)

# The web chat page, embedded like the kernels.
$(BUILD)/webui_html.h: src/server/webui.html
	@mkdir -p $(BUILD)
	@{ echo 'static const char webui_html[] = R"WEBUI('; cat $<; echo ')WEBUI";'; } > $@
$(BUILD)/obj/server/webui.o: src/server/webui.cpp $(BUILD)/webui_html.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -I$(BUILD) -MMD -MP -c $< -o $@

$(BUILD)/espetero: $(OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

all: $(BUILD)/espetero

$(BUILD)/ab_native: tests/ab_native.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Everything but the server, and the server's hub code that `espetero quantize
# --model ORG/NAME` resolves repo ids with (quant/quantize.o calls it).
LIB_OBJS := $(filter-out $(BUILD)/obj/server/%,$(OBJS)) \
            $(addprefix $(BUILD)/obj/server/,hub.o download.o models.o catalog.o mac.o)
$(BUILD)/decisions_test: tests/decisions_test.cpp $(LIB_OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# The "shared_options" decision layout on a block-choice request (tokenizer only):
#   build/decisions_layout_test <model dir>
$(BUILD)/decisions_layout_test: tests/decisions_layout_test.cpp $(LIB_OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# Token counts of recorded /v1/decisions bodies in both layouts (tokenizer only):
#   build/decision_tokens <model dir> <bodies.jsonl> [pairs]
$(BUILD)/decision_tokens: tests/decision_tokens.cpp $(LIB_OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# Engine-level refusals and the d1 image-run guard on real checkpoints (GPU):
#   build/engine_test --chat <Qwen3.5 dir> --d1 <d1 dir> --clef <Clef dir>
$(BUILD)/engine_test: tests/engine_test.cpp $(LIB_OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# Preemption when the KV cache runs out, on a real checkpoint (GPU): four requests
# oversubscribing a small pool end with exactly their tokens alone (greedy, seeded,
# penalties, structured output); --no-preempt stops them as before.
#   build/preempt_test <Qwen3.5-2B-4bit dir> [max_tokens] [variant]
$(BUILD)/preempt_test: tests/preempt_test.cpp $(LIB_OBJS) $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# Kev decision models without a GPU: the release's encoding, answers and head file
# (on Kev's tokenizer when a snapshot is cached; skipped otherwise).
$(BUILD)/kev_test: tests/kev_test.cpp $(BUILD)/obj/engine/kev.o $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Accelerate -framework CoreFoundation -o $@

# The tokenizer.json loader's family gates on synthetic files (no model, no reference data).
$(BUILD)/tok_load_test: tests/tok_load_test.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Accelerate -framework CoreFoundation -o $@

# Gemma 4 without a GPU: config parsing, its tool-call format, hidden-state heads.
# Special tokens in request text and chat markers in replies (no model files).
$(BUILD)/reply_test: tests/reply_test.cpp $(BUILD)/obj/engine/reply.o $(BUILD)/obj/engine/gemma_tools.o $(BUILD)/obj/engine/glm_tools.o \
                     $(BUILD)/obj/engine/muse_tools.o \
                     $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# MiniCPM5 without a GPU: its tool-call format (minicpm_tools.cpp), round trips through its template, and on its
# tokenizer (a cached snapshot, else skipped) prompt ids against transformers' and a streamed reply.
$(BUILD)/minicpm_test: tests/minicpm_test.cpp $(BUILD)/obj/engine/minicpm_tools.o $(BUILD)/obj/engine/reply.o \
                       $(BUILD)/obj/engine/gemma_tools.o $(BUILD)/obj/engine/glm_tools.o $(BUILD)/obj/engine/muse_tools.o \
                       $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# Prompt ids with request text read as plain text vs. the old reading, on model directories
# (not part of `make test`): build/plain_ids_check DIR...
$(BUILD)/plain_ids_check: tests/plain_ids_check.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# Mistral tekken.json (NemoChonk) against mistral_common (not part of `make test`): tests/tekken_check.py
$(BUILD)/tekken_check: tests/tekken_check.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# A GGUF vocabulary's ids for JSON-lines strings (not part of `make test`): build/gguf_tok_dump MODEL.gguf STRINGS.jsonl
$(BUILD)/gguf_tok_dump: tests/gguf_tok_dump.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# Qwen4-35B-A3B prompt ids against its model card's (not part of `make test`): build/qwen4_tok_check MODEL_DIR
$(BUILD)/qwen4_tok_check: tests/qwen4_tok_check.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

# Muse Glimmer 1.5 chat template and tokenizer against transformers (not part of `make test`):
# build/muse_glimmer_tok_check MODEL_DIR CASES.json (tools/dev/muse_glimmer_render.py writes CASES.json)
$(BUILD)/muse_glimmer_tok_check: tests/muse_glimmer_tok_check.cpp $(BUILD)/obj/engine/reply.o $(BUILD)/obj/engine/muse_tools.o \
                                   $(BUILD)/obj/engine/gemma_tools.o $(BUILD)/obj/engine/glm_tools.o \
                                   $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC) $(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework CoreFoundation -o $@

$(BUILD)/gemma_test: tests/gemma_test.cpp $(BUILD)/obj/engine/gemma_tools.o $(BUILD)/obj/engine/hidden_head.o $(BUILD)/obj/engine/pplx.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# GLM-5.3-Flash without a GPU: its tool-call format (glm_tools.cpp; chat.cpp's parse_tool_calls hands over to it).
$(BUILD)/glm_test: tests/glm_test.cpp $(BUILD)/obj/engine/glm_tools.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/topk_test: tests/topk_test.mm $(BUILD)/model.o $(BUILD)/json.o $(BUILD)/obj/engine/sampling.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# GGUF codebook blocks (IQ2_S, IQ3_S) against gguf-py: python3 tests/ref/gguf_iq_ref.py OUT.bin; build/gguf_iq_test OUT.bin
$(BUILD)/gguf_iq_test: tests/gguf_iq_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# espetero quantize --lora: the encoder's merged rows against W + s B A on a synthetic checkpoint (CPU only)
$(BUILD)/quant_lora_test: tests/quant_lora_test.cpp $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# per-expert GPTQ (+gptq on stacked experts) against +imat on a synthetic stack of experts (CPU only, ~1 s)
$(BUILD)/expert_gptq_test: tests/expert_gptq_test.cpp src/quant/encode.cpp src/quant/encode.h
	$(CXX) $(CXXFLAGS) -I src tests/expert_gptq_test.cpp src/quant/encode.cpp $(FRAMEWORKS) -framework Accelerate -o $@

# bitsandbytes NF4 matrices against numpy (python3 tests/ref/bnb_nf4_ref.py DIR; CPU only)
$(BUILD)/bnb_nf4_test: tests/bnb_nf4_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Native GGUF-block GEMVs on the GPU against gguf-py (python3 tests/ref/gguf_iq_ref.py OUT --types ...; a GPU job)
$(BUILD)/gguf_gemv_test: tests/gguf_gemv_test.mm $(BUILD)/kernels_src.h $(MODEL_HDRS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) tests/gguf_gemv_test.mm $(FRAMEWORKS) -o $@

# LingSante kernels against CPU transcriptions of tools/lingsante_ref.py (no model; a GPU job)
$(BUILD)/ling_kernels_test: tests/ling_kernels_test.mm $(BUILD)/kernels_src.h $(MODEL_HDRS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) tests/ling_kernels_test.mm $(FRAMEWORKS) -o $@

# GLM-5.3-Flash development driver: build/glm5_run MODEL_DIR REF_DIR OUT_DIR [layers] (tools/glm5_ref.py's case)
$(BUILD)/glm5_run: tests/glm5_run.mm $(BUILD)/kernels_src.h $(BUILD)/json.o $(MODEL_HDRS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) tests/glm5_run.mm $(BUILD)/json.o $(FRAMEWORKS) -o $@

# Inkling 2 (inkling2_loop) development driver: per-token NLL over token windows (docs/inkling2.md)
$(BUILD)/inkling2_run: tests/inkling2_run.mm $(BUILD)/kernels_src.h $(BUILD)/json.o $(MODEL_HDRS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) tests/inkling2_run.mm $(BUILD)/json.o $(FRAMEWORKS) -o $@

# NemoChonk development driver: build/nemochonk_run MODEL_DIR IDS_FILE OUT_DIR|- [blocks] [split] (tools/nemochonk_ref.py's case)
$(BUILD)/nemochonk_run: tests/nemochonk_run.mm $(BUILD)/kernels_src.h $(BUILD)/json.o $(MODEL_HDRS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -I$(BUILD) tests/nemochonk_run.mm $(BUILD)/json.o $(FRAMEWORKS) -o $@

# GLM-5.3-Flash loader skeleton without a GPU: config and checkpoint index on a (fake) checkpoint directory
# (python3 -I tests/ref/glm5_ref.py fake-ckpt DIR; build/glm5_load_test DIR).
$(BUILD)/glm5_load_test: tests/glm5_load_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Qwen4-35B-A3B GGUF: fused qwen4exp matrices split by rows (a tiny GGUF in /tmp), n-gram rows of every
# supported block type decoded as ggml does (CPU only).
$(BUILD)/qwen4_gguf_test: tests/qwen4_gguf_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Load-time shape/dtype checks of quantized safetensors views (MLX affine, EQ) on tiny
# checkpoints in a temporary directory: no model, no GPU.
$(BUILD)/weights_check_test: tests/weights_check_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# --calib A:W,B:W calibration mixing on tiny synthetic statistics files (CPU only); the same files
# through tools/calib_mix.py when numpy is there (tests/ref/calib_mix_check.py).
$(BUILD)/calib_mix_test: tests/calib_mix_test.cpp $(BUILD)/obj/quant/calib_mix.o $(BUILD)/obj/quant/st.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# LoRA merges on tiny tensors against an fp64 reference (lora.h): mlx_lm adapters
# (lora_a [in, r], lora_b [r, out]) and MLX affine dequantize + merge; no model, no GPU.
$(BUILD)/lora_mlx_test: tests/lora_mlx_test.mm $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

$(BUILD)/sampling_test: tests/sampling_test.cpp $(BUILD)/obj/engine/sampling.o
	$(CXX) $(CXXFLAGS) $^ -framework Accelerate -o $@

# The scheduler's pass-time model on synthetic passes.
$(BUILD)/pass_cost_test: tests/pass_cost_test.cpp $(BUILD)/obj/engine/pass_cost.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# Layer repetition's family gate (config.h shared_layer_loop / loop_supported), CPU only.
$(BUILD)/loop_family_test: tests/loop_family_test.cpp src/model/impl/config.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# Structured output: schema compiler, automaton, masks (on the cached
# Qwen3.5 tokenizer when there is one; skipped otherwise).
$(BUILD)/grammar_test: tests/grammar_test.cpp $(BUILD)/obj/engine/grammar.o $(BUILD)/obj/engine/json_schema.o \
                       $(BUILD)/obj/engine/sampling.o $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TOK_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Accelerate -framework CoreFoundation -o $@

# ---- make test: the tests that need no model and no GPU
# End-to-end checks of a built espetero against real models (tests/e2e/; build/e2e list).
# Black-box: the command line and the HTTP API, nothing of the engine linked in.
E2E_SRC := $(sort $(wildcard tests/e2e/*.cpp))
.PHONY: e2e
e2e: $(BUILD)/e2e
$(BUILD)/e2e: $(E2E_SRC) tests/e2e/harness.h $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(E2E_SRC) $(BUILD)/json.o -o $@

$(BUILD)/json_test: tests/json_test.cpp $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/tmpl_test: tests/tmpl_test.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/continue_test: tests/continue_test.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(TMPL_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/http_test: tests/http_test.cpp $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(HTTP_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

VISION_OBJS := $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(VISION_SRC)) $(patsubst src/%.mm,$(BUILD)/obj/%.o,$(VISION_MM))
$(BUILD)/vision_limits_test: tests/vision_limits_test.cpp $(VISION_OBJS) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -framework CoreFoundation -framework ImageIO -framework CoreGraphics -o $@

# LingSante's centred image positions and processor settings (no model, no reference data).
$(BUILD)/ling_vision_test: tests/ling_vision_test.cpp $(VISION_OBJS) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -framework CoreFoundation -framework ImageIO -framework CoreGraphics -o $@

# Pixtral image preprocessing against tools/nemochonk_vision_ref.py's pixels (REF_DIR).
$(BUILD)/pixtral_check: tests/pixtral_check.cpp $(VISION_OBJS) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -framework CoreFoundation -framework ImageIO -framework CoreGraphics -o $@

# Hugging Face ids, downloads into the hub cache from a fake Hub on 127.0.0.1,
# model footprints and the memory check.
HUB_OBJS := $(BUILD)/obj/server/hub.o $(BUILD)/obj/server/download.o $(BUILD)/obj/server/models.o $(BUILD)/obj/server/catalog.o \
            $(BUILD)/obj/server/mac.o
$(BUILD)/hub_test: tests/hub_test.cpp $(HUB_OBJS) $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(HTTP_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -framework Metal -o $@

# espetero inspect on a synthetic MLX directory and GGUF file (metadata only, no GPU).
$(BUILD)/inspect_test: tests/inspect_test.cpp $(BUILD)/obj/server/inspect.o $(HUB_OBJS) $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(HTTP_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -framework Metal -o $@

$(BUILD)/model_meta_test: tests/model_meta_test.cpp $(BUILD)/obj/engine/model_meta.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# API request parsing: tool_choice, embedding inputs; images by URL
# (address checks, and fetches from a server on 127.0.0.1).
$(BUILD)/api_test: tests/api_test.cpp $(BUILD)/obj/engine/requests.o $(BUILD)/obj/vision/fetch_policy.o \
                   $(BUILD)/obj/vision/fetch.o $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(HTTP_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -framework Foundation -o $@

# Ollama request translation.
$(BUILD)/ollama_test: tests/ollama_test.cpp $(BUILD)/obj/server/ollama.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# llama-server's command line (Unsloth Studio's launches) as espetero serve options.
$(BUILD)/llama_compat_test: tests/llama_compat_test.cpp $(BUILD)/obj/server/llama_compat_cli.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# The web chat page: its policy, its content, the browser guard.
$(BUILD)/webui_test: tests/webui_test.cpp $(BUILD)/obj/server/webui.o $(patsubst src/%.cpp,$(BUILD)/obj/%.o,$(HTTP_SRC)) $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

# ESPETERO_CHECK_FINITE's host side (options, poison sites, report) without a GPU.
$(BUILD)/finite_check_test: tests/finite_check_test.cpp src/model/impl/finite_check.h
	$(CXX) $(CXXFLAGS) $< -o $@

# ESPETERO_CHECK_FINITE on a real checkpoint (GPU): a clean run reports nothing, a poisoned
# site is caught at its op, the overhead. build/finite_test <model> [layer] [ops]
$(BUILD)/finite_test: tests/finite_test.mm $(BUILD)/model.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# The configuration file and the LaunchAgent, in a temporary home.
$(BUILD)/service_test: tests/service_test.cpp $(BUILD)/obj/server/service.o $(BUILD)/json.o
	$(CXX) $(CXXFLAGS) $^ -o $@

.PHONY: test
test: $(BUILD)/json_test $(BUILD)/sampling_test $(BUILD)/tmpl_test $(BUILD)/continue_test $(BUILD)/http_test $(BUILD)/vision_limits_test $(BUILD)/hub_test $(BUILD)/model_meta_test $(BUILD)/api_test \
      $(BUILD)/ollama_test $(BUILD)/webui_test $(BUILD)/service_test $(BUILD)/grammar_test $(BUILD)/gemma_test $(BUILD)/glm_test $(BUILD)/minicpm_test $(BUILD)/kev_test \
      $(BUILD)/tok_load_test $(BUILD)/reply_test $(BUILD)/finite_check_test $(BUILD)/weights_check_test \
      $(BUILD)/llama_compat_test $(BUILD)/inspect_test $(BUILD)/espetero $(BUILD)/calib_mix_test $(BUILD)/quant_lora_test $(BUILD)/lora_mlx_test \
      $(BUILD)/pass_cost_test $(BUILD)/expert_gptq_test $(BUILD)/loop_family_test $(BUILD)/qwen4_gguf_test
	python3 tests/ref/json_ref.py $(BUILD)/json_cases.json && $(BUILD)/json_test $(BUILD)/json_cases.json
	$(BUILD)/sampling_test
	$(BUILD)/tmpl_test tests/ref/tmpl_fixtures
	$(BUILD)/continue_test tests/ref/tmpl_fixtures
	$(BUILD)/http_test
	$(BUILD)/vision_limits_test
	$(BUILD)/hub_test
	$(BUILD)/model_meta_test
	$(BUILD)/api_test
	$(BUILD)/ollama_test
	$(BUILD)/llama_compat_test
	$(BUILD)/webui_test
	$(BUILD)/service_test
	$(BUILD)/grammar_test "" $(BUILD)/grammar_samples.jsonl && python3 tests/ref/grammar_check.py $(BUILD)/grammar_samples.jsonl
	$(BUILD)/gemma_test
	$(BUILD)/glm_test
	$(BUILD)/minicpm_test
	$(BUILD)/kev_test tests/ref/kev_fixtures.json
	$(BUILD)/tok_load_test
	$(BUILD)/reply_test
	$(BUILD)/finite_check_test
	$(BUILD)/weights_check_test
	$(BUILD)/qwen4_gguf_test
	$(BUILD)/inspect_test
	sh tests/quantize_plan_test.sh $(BUILD)/espetero
	rm -rf $(BUILD)/calib_mix && mkdir -p $(BUILD)/calib_mix && $(BUILD)/calib_mix_test $(BUILD)/calib_mix && \
	  python3 tests/ref/calib_mix_check.py $(BUILD)/calib_mix
	$(BUILD)/quant_lora_test
	$(BUILD)/expert_gptq_test
	$(BUILD)/lora_mlx_test
	$(BUILD)/pass_cost_test
	$(BUILD)/loop_family_test

# espetero quantize --plan on a tiny synthetic BF16 checkpoint in a temporary directory (CPU only).
.PHONY: quantize-plan-test
quantize-plan-test: $(BUILD)/espetero
	sh tests/quantize_plan_test.sh $(BUILD)/espetero

# ---- install / package
# make install [PREFIX=/usr/local] [DESTDIR=staging]: the espetero binary in
# $(PREFIX)/bin.
PREFIX  ?= /usr/local
VERSION := $(shell sed -n 's/.*kVersion = "\(.*\)";/\1/p' src/server/version.h)
DIST    := espetero-$(VERSION)-macos-arm64

.PHONY: install uninstall dist
install: $(BUILD)/espetero
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 $(BUILD)/espetero "$(DESTDIR)$(PREFIX)/bin/espetero"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/espetero"

# make dist: $(BUILD)/espetero-<version>-macos-arm64.tar.gz with the binary
# (it runs on the macOS version it was built on and later), README.md,
# LICENSE, THIRD_PARTY_NOTICES.md and third_party/.
dist: $(BUILD)/espetero
	rm -rf "$(BUILD)/dist"
	mkdir -p "$(BUILD)/dist/$(DIST)"
	cp $(BUILD)/espetero README.md LICENSE THIRD_PARTY_NOTICES.md "$(BUILD)/dist/$(DIST)/"
	cp -R third_party "$(BUILD)/dist/$(DIST)/"
	COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --uname root --gname wheel -C "$(BUILD)/dist" -czf "$(BUILD)/$(DIST).tar.gz" "$(DIST)"
	rm -rf "$(BUILD)/dist"
	@echo "$(BUILD)/$(DIST).tar.gz"

$(BUILD)/vision_dump: tests/vision_dump.mm $(BUILD)/model.o $(BUILD)/json.o $(VISION_OBJS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# Teacher-forced logits and greedy generations for given token ids (Gemma 4
# parity against mlx-lm, tests/ref/gemma4_ref.py; with images against mlx-vlm,
# tests/ref/gemma4_vision_ref.py).
$(BUILD)/logits_dump: tests/logits_dump.mm $(BUILD)/model.o $(BUILD)/json.o $(VISION_OBJS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -framework Accelerate -o $@

# DeepSeek-V4.1 development driver (tests/dsv4_run.mm).
$(BUILD)/dsv4_run: tests/dsv4_run.mm $(BUILD)/model.o $(BUILD)/json.o $(VISION_OBJS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@

# Benchmark B driver (Engram read-ahead, tests/dsv4_engram_bench.mm).
$(BUILD)/dsv4_engram_bench: tests/dsv4_engram_bench.mm $(BUILD)/model.o $(BUILD)/json.o $(VISION_OBJS)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) $^ $(FRAMEWORKS) -o $@
