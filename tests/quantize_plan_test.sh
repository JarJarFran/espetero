#!/bin/sh
# espetero quantize --plan on a tiny synthetic BF16 checkpoint (CPU only: no calibration, no encoding):
# the per-rule counts, the kept matrices, the totals, exit 0, and nothing written.
set -eu
BIN=${1:-build/espetero}
D=$(mktemp -d "${TMPDIR:-/tmp}/quantize_plan_test.XXXXXX")
trap 'rm -rf "$D"' EXIT
python3 - "$D" <<'PY'
import json, struct, sys
d = sys.argv[1]
H, F, V, L = 128, 256, 64, 2
cfg = {"model_type": "qwen3", "hidden_size": H, "intermediate_size": F, "vocab_size": V, "num_hidden_layers": L,
       "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64}
json.dump(cfg, open(d + "/config.json", "w"))
t = {"model.embed_tokens.weight": [V, H], "model.norm.weight": [H], "lm_head.weight": [V, H]}
for l in range(L):
    p = "model.layers.%d." % l
    t[p + "input_layernorm.weight"] = [H]
    t[p + "self_attn.q_proj.weight"] = [H, H]
    t[p + "self_attn.o_proj.weight"] = [H, 100]   # width 100: no EQ super-block of 64 divides it
    t[p + "mlp.gate_proj.weight"] = [F, H]
    t[p + "mlp.up_proj.weight"] = [F, H]
    t[p + "mlp.down_proj.weight"] = [H, F]
hdr, off = {}, 0
for n in sorted(t):
    s = t[n]
    nb = 2
    for x in s: nb *= x
    hdr[n] = {"dtype": "BF16", "shape": s, "data_offsets": [off, off + nb]}
    off += nb
h = json.dumps(hdr).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(d + "/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(h)) + h + b"\0" * off)
PY
before=$(ls -la "$D")
OUT=$("$BIN" quantize --plan --model "$D" --fmt '*mlp.down_proj=eql:5:16;*mlp*=eql:4:16;*self_attn*=eql:6:16;*embed_tokens=affine:8:64;*unused*=eql:3:16')
echo "$OUT"
fail() { echo "quantize_plan_test: FAIL: $1" >&2; exit 1; }
echo "$OUT" | grep -Eq '^1 +\*mlp\.down_proj = eql:5:16 +2 +65536 ' || fail "rule 1 (down_proj): 2 matrices, 65536 parameters"
echo "$OUT" | grep -Eq '^2 +\*mlp\* = eql:4:16 +4 +131072 ' || fail "rule 2 (gate/up): 4 matrices"
echo "$OUT" | grep -Eq '^3 +\*self_attn\* = eql:6:16 +2 +32768 ' || fail "rule 3 (q_proj; o_proj's width 100 is kept)"
echo "$OUT" | grep -Eq '^4 +\*embed_tokens = affine:8:64 +1 +8192 ' || fail "rule 4 (embedding)"
echo "$OUT" | grep -q 'matrix kept: lm_head.weight (matches no rule)' || fail "lm_head matches no rule"
echo "$OUT" | grep -q 'matrix kept: model.layers.0.self_attn.o_proj.weight (width 100 not a multiple of 64, eql:6:16)' || fail "o_proj kept for its width (EQ's super-block of 64)"
echo "$OUT" | grep -q '^matrices that match no rule: 1$' || fail "one matrix matches no rule"
echo "$OUT" | grep -q '^rule 5 matches no matrix: \*unused\*$' || fail "rule 5 matches nothing"
echo "$OUT" | grep -q '^total: ' || fail "total line"
echo "$OUT" | grep -q '^time and peak memory: unknown' || fail "time unknown for a synthetic model"
[ "$(ls -la "$D")" = "$before" ] || fail "--plan wrote into the model directory"
# A rule that keeps its matrices (bf16) matches them: it is not reported as matching nothing
OUT2=$("$BIN" quantize --plan --model "$D" --fmt '*lm_head=bf16;*mlp*=eql:4:16')
echo "$OUT2" | grep -q 'matrix kept: lm_head.weight (rule bf16)' || fail "lm_head kept by its bf16 rule"
if echo "$OUT2" | grep -q '^rule 1 matches no matrix'; then fail "a bf16 rule that keeps lm_head reported as matching nothing"; fi
# A preset (dense presets take the layer count from the config) and an unknown preset
"$BIN" quantize --plan --model "$D" --preset eq4 > /dev/null || fail "--preset eq4"
if "$BIN" quantize --plan --model "$D" --preset nosuch 2> /dev/null; then fail "unknown preset accepted"; fi
[ "$(ls -la "$D")" = "$before" ] || fail "--plan wrote into the model directory"
echo "quantize_plan_test: PASS"
