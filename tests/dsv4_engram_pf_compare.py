#!/usr/bin/env python3
"""Compare the arms of tests/dsv4_engram_pf_check.sh: logits hashes and tokens bit for bit, Engram counters.
   python3 -I tests/dsv4_engram_pf_compare.py OUT_DIR"""
import json, os, re, sys

d = sys.argv[1]


def parse(name):
    p = os.path.join(d, name + ".txt")
    if not os.path.exists(p):
        return None
    r = {"hashes": [], "steps": [], "prefill_prof": None, "chain_prof": None, "tokens": None, "after": None}
    lines = open(p).read().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"prefill (\d+) tokens: .*argmax (\d+) hash ([0-9a-f]+)", ln)
        if m:
            r["hashes"].append(("prefill", m.group(3)))
            r["prefill_prof"] = json.loads(lines[i + 1])
            continue
        m = re.match(r"step (\d+): token (\d+) -> (\d+)\s+\S+ ms\s+hash ([0-9a-f]+) (\{.*\})$", ln)
        if m:
            r["hashes"].append(("step%s" % m.group(1), m.group(4)))
            r["steps"].append(json.loads(m.group(5)))
            continue
        if ln.startswith("chain K="):
            r["chain_prof"] = json.loads(lines[i + 1])
        if ln.startswith("tokens:"):
            r["tokens"] = ln.split()[1:]
        m = re.match(r"after chain: token (\d+) -> (\d+)\s+hash ([0-9a-f]+)", ln)
        if m:
            r["after"] = m.group(3)
            r["hashes"].append(("after_chain", m.group(3)))
        if ln.startswith("generated:"):
            r["tokens"] = ln.split()[1:]
    return r


def same(a, b, an, bn):
    A, B = parse(a), parse(b)
    if A is None or B is None:
        return "%s vs %s: MISSING" % (an, bn), False
    ok = A["hashes"] == B["hashes"] and A["tokens"] == B["tokens"] and len(A["hashes"]) > 0
    n = len(A["hashes"])
    diff = [x[0] for x, y in zip(A["hashes"], B["hashes"]) if x != y]
    return "%-22s vs %-22s: %s (%d hashes, %d tokens)%s" % (an, bn, "IDENTICAL" if ok else "DIFFER", n,
                                                         len(A["tokens"] or []), "" if ok else " first diff " + str(diff[:3])), ok


def counters(name):
    R = parse(name)
    if R is None:
        return None
    out = {}
    keys = ["engram_passes_prefill", "engram_passes_decode", "engram_rows_prefill", "engram_rows_decode",
            "engram_read_prefill_ms", "engram_read_decode_ms", "engram_wait_prefill_ms", "engram_wait_decode_ms",
            "engram_pf_issued", "engram_pf_used", "engram_pf_wasted", "engram_pf_pending", "engram_pf_read_ms",
            "engram_pf_wait_ms", "engram_read_ms"]
    if R["prefill_prof"]:
        out["prefill"] = {k: R["prefill_prof"].get(k) for k in keys}
    if R["steps"]:  # stats reset before each step: sums over the steps
        out["decode_steps(sum of %d)" % len(R["steps"])] = {k: round(sum(s.get(k, 0) for s in R["steps"]), 3) for k in keys}
    if R["chain_prof"]:
        out["chain"] = {k: R["chain_prof"].get(k) for k in keys}
    return out


pairs = []
for P in ("prose", "code"):
    pairs += [(P + "-sync", P + "-off"), (P + "-sync", P + "-on"), (P + "-chunk-off", P + "-chunk-on")]
pairs += [("code-drive-off", "code-drive-on"), ("prose-spec-off", "prose-spec-on"), ("code-spec-off", "code-spec-on")]
allok = True
for a, b in pairs:
    line, ok = same(a, b, a, b)
    allok &= ok
    print(line)
print("(not part of the check) " + same("code-off", "code-drive-off", "code-off", "code-drive-off")[0])
print("ALL IDENTICAL" if allok else "NOT ALL IDENTICAL")
print()
bad = []
for f in sorted(os.listdir(d)):
    if not f.endswith(".txt"):
        continue
    n = f[:-4]
    c = counters(n)
    print("##", n)
    for k, v in c.items():
        print("  %-26s %s" % (k, json.dumps(v)))
        if v.get("engram_pf_issued") is not None and v["engram_pf_issued"] != v["engram_pf_used"] + v["engram_pf_wasted"] + v["engram_pf_pending"]:
            bad.append((n, k))
print()
print("counters: issued = used + wasted + pending in every record" if not bad else "counters DO NOT add up: %s" % bad)
