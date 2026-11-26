#!/usr/bin/env python3
"""Benchmark B (Engram read-ahead) analysis.
   python3 -I tests/dsv4_engram_bench_analyze.py gate0 NEW_DIR REF_DIR    G-B0: hashes/tokens of dsv4_engram_pf_check.sh
   python3 -I tests/dsv4_engram_bench_analyze.py gate1 OUT_DIR            G-B1: cold reads (3 generations in one process)
   python3 -I tests/dsv4_engram_bench_analyze.py tables OUT_DIR [--json F]  decode / prefill cells, W T G E, decision rule
Timed rep of a life: the last rep (rep 0 is the warm-up)."""
import glob, json, os, re, statistics, sys

WARM_READ_MS_PER_TOK = 0.1  # #5076, warm page cache (rule, G-B1)


def gate0(new, ref):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ref, "*.txt")) if not p.endswith("compare.txt"))

    def sig(d, n):
        p = os.path.join(d, n + ".txt")
        if not os.path.exists(p):
            return None
        hs, toks, after = [], None, None
        for ln in open(p).read().splitlines():
            m = re.search(r" hash ([0-9a-f]{16})", ln)
            if m and (ln.startswith("prefill") or ln.startswith("step")):
                hs.append(m.group(1))
            if ln.startswith("tokens:"):
                toks = ln.split()[1:]
            if ln.startswith("after chain:"):
                after = ln.split("hash")[-1].strip()
        return hs, toks, after

    ok = True
    for n in names:
        a, b = sig(new, n), sig(ref, n)
        if a is None:
            print(f"{n}: MISSING in new")
            ok = False
            continue
        same = a == b
        ok &= same
        desc = f"{len(a[0])} hashes" + (f", {len(a[1])} tokens, after-chain hash" if a[1] else "")
        print(f"{n}: {'IDENTICAL' if same else 'DIFFERENT'} to reference ({desc})")
    print("G-B0", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def load(p):
    recs = []
    for ln in open(p):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                recs.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return recs


def inv(pr):
    return pr["engram_pf_issued"] == pr["engram_pf_used"] + pr["engram_pf_wasted"] + pr["engram_pf_pending"]


def gate1(out):
    p = os.path.join(out, "gate1-plain-D-r1.jsonl")
    recs = [r for r in load(p) if r.get("phase") == "decode"]
    vals = []
    for r in recs:
        pr = r["profile"]
        v = pr["engram_read_decode_ms"] / r["n"]
        vals.append(v)
        print(f"rep {r['rep']}: engram_read_decode_ms/token {v:.3f}  rows/token {pr['engram_rows_decode'] / r['n']:.1f}  "
              f"wait/token {pr['engram_wait_decode_ms'] / r['n']:.3f}  T {r['ms'] / r['n']:.1f} ms/token  "
              f"expert misses/token {pr['expert_misses'] / r['n']:.2f}")
    ok = len(vals) >= 2
    if ok:
        a, b = vals[-2], vals[-1]
        rel = abs(a - b) / min(a, b)
        within = rel <= 0.25
        cold = min(a, b) >= 5 * WARM_READ_MS_PER_TOK
        print(f"last two consecutive generations: {a:.3f} vs {b:.3f} ms/token, differ {rel * 100:.1f} % (<= 25 %: {within}); "
              f"both >= {5 * WARM_READ_MS_PER_TOK:.2f} ms/token (5x warm): {cold}")
        ok = within and cold
    pf = [r for r in load(os.path.join(out, "gate1-prefill-D-r1.jsonl")) if r.get("phase") == "prefill"]
    for r in pf:
        pr = r["profile"]
        print(f"prefill rep {r['rep']}: n {r['n']} {r['ms'] / 1e3:.1f} s ({r['n'] / (r['ms'] / 1e3):.1f} tok/s) passes "
              f"{pr['engram_passes_prefill']} engram_read_prefill_ms {pr['engram_read_prefill_ms']:.1f} wait "
              f"{pr['engram_wait_prefill_ms']:.1f} rows {pr['engram_rows_prefill']}")
    print("G-B1", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def cells(out):
    C = {}
    for p in sorted(sum((glob.glob(os.path.join(o, "*.jsonl")) for o in out.split(",")), [])):  # OUT_DIR[,OUT_DIR...]
        b = os.path.basename(p)[:-6]
        parts = b.split("-")
        if parts[0] not in ("decode", "prefill"):
            continue
        block, mode, arm, rnd = parts
        recs = load(p)
        ph = "prefill" if block == "prefill" else "decode"
        rr = [r for r in recs if r.get("phase") == ph]
        if not rr:
            C.setdefault((block, mode, arm), []).append({"life": b, "missing": True})
            continue
        r = rr[-1]
        if r["rep"] == 0:
            C.setdefault((block, mode, arm), []).append({"life": b, "missing": True})
            continue
        pr = r["profile"]
        if arm == "S":  # ENGRAM_BG=0 reads inline: the whole read is on the critical path (the wait counter stays 0)
            pr = dict(pr, engram_wait_decode_ms=pr["engram_read_decode_ms"], engram_wait_prefill_ms=pr["engram_read_prefill_ms"])
        L = {"life": b, "round": rnd, "missing": False, "inv": inv(pr), "pf_issued": pr["engram_pf_issued"],
             "pf_used": pr["engram_pf_used"], "pf_wasted": pr["engram_pf_wasted"], "pf_pending": pr["engram_pf_pending"],
             "pf_read_ms": pr["engram_pf_read_ms"], "pf_wait_ms": pr["engram_pf_wait_ms"],
             "expert_misses": pr["expert_misses"], "n": r["n"], "ms": r["ms"]}
        if ph == "decode":
            n = r["n"]
            L.update(T=r["ms"] / n, W=pr["engram_wait_decode_ms"] / n, R=pr["engram_read_decode_ms"] / n,
                     rows=pr["engram_rows_decode"] / n, misses_tok=pr["expert_misses"] / n,
                     spec_rounds=pr.get("spec_rounds"), spec_accepted=pr.get("spec_accepted"), tokens=r.get("tokens"))
        else:
            passes = max(1, pr["engram_passes_prefill"])
            L.update(T=r["n"] / (r["ms"] / 1e3), W=pr["engram_wait_prefill_ms"], Wpass=pr["engram_wait_prefill_ms"] / passes,
                     passes=pr["engram_passes_prefill"], R=pr["engram_read_prefill_ms"], rows=pr["engram_rows_prefill"])
        C.setdefault((block, mode, arm), []).append(L)
    return C


def tables(out, clean_blocks, jpath=None):
    C = cells(out)
    S = {}
    lines = []
    for (block, mode, arm), lives in sorted(C.items()):
        good = [l for l in lives if not l["missing"]]
        Ts = [l["T"] for l in good]
        spread = (max(Ts) / min(Ts) - 1) if len(Ts) >= 2 else float("nan")
        invok = all(l["inv"] for l in good)
        valid = clean_blocks.get(block, False) and invok and len(good) == 3 and spread <= 0.05
        s = {"lives": len(good), "T": med(Ts), "T_min": min(Ts, default=float("nan")), "T_max": max(Ts, default=float("nan")),
             "W": med([l["W"] for l in good]), "W_min": min([l["W"] for l in good], default=float("nan")),
             "W_max": max([l["W"] for l in good], default=float("nan")), "R": med([l["R"] for l in good]),
             "spread": spread, "inv": invok, "valid": valid,
             "pf": {k: med([l[k] for l in good]) for k in ("pf_issued", "pf_used", "pf_wasted", "pf_pending", "pf_read_ms", "pf_wait_ms")},
             "misses": med([l["expert_misses"] for l in good])}
        if block == "prefill":
            s["Wpass"] = med([l["Wpass"] for l in good])
            s["passes"] = med([l["passes"] for l in good])
        else:
            s["rows"] = med([l["rows"] for l in good])
            s["misses_tok"] = med([l["misses_tok"] for l in good])
        S[(block, mode, arm)] = s
        unit = "tok/s" if block == "prefill" else "ms/tok"
        extra = (f" W/pass {s['Wpass']:.2f} ms over {s['passes']:.0f} passes" if block == "prefill" else
                 f" rows/tok {s['rows']:.1f} misses/tok {s['misses_tok']:.2f}")
        lines.append(f"{block:7s} {mode:7s} {arm}: lives {s['lives']}  T {s['T']:.3f} {unit} [{s['T_min']:.3f}-{s['T_max']:.3f}] "
                     f"spread {s['spread'] * 100:.2f} %  W {s['W']:.4f} ms [{s['W_min']:.4f}-{s['W_max']:.4f}]  "
                     f"read {s['R']:.3f} ms{extra}  pf i/u/w/p {s['pf']['pf_issued']:.0f}/{s['pf']['pf_used']:.0f}/"
                     f"{s['pf']['pf_wasted']:.0f}/{s['pf']['pf_pending']:.0f}  inv {s['inv']}  {'VALID' if valid else 'UNRESOLVED'}")
        for l in lives:
            if l["missing"]:
                lines.append(f"    {l['life']}: MISSING")
            else:
                lines.append(f"    {l['life']}: T {l['T']:.3f} W {l['W']:.4f} read {l['R']:.3f} n {l['n']} misses {l['expert_misses']}")
    # token identity across arms of a mode (S, D, P must agree; Z differs by design)
    for mode in ("plain", "spec"):
        toks = {}
        for (b, m, a), lives in C.items():
            if b == "decode" and m == mode and a != "Z":
                for l in lives:
                    if not l["missing"]:
                        toks.setdefault(tuple(l["tokens"] or []), []).append(l["life"])
        if toks:
            lines.append(f"tokens {mode}: {len(toks)} distinct sequence(s) over S/D/P lives" +
                         ("" if len(toks) == 1 else ": " + "; ".join(",".join(v) for v in toks.values())))
    res = {}
    for mode in ("plain", "spec"):
        g = lambda a: S.get(("decode", mode, a))
        D, P, Sx, Z = g("D"), g("P"), g("S"), g("Z")
        if D and P:
            dW = D["W"] - P["W"]
            G = dW / D["T"]
            res[mode] = {"W_D-W_P": dW, "G": G, "TP/TD": P["T"] / D["T"], "valid": D["valid"] and P["valid"]}
            lines.append(f"{mode}: W_D - W_P = {dW:.4f} ms/tok, G = {G * 100:.3f} %, T_P/T_D = {P['T'] / D['T']:.4f} "
                         f"(D {'valid' if D['valid'] else 'unresolved'}, P {'valid' if P['valid'] else 'unresolved'})")
        if Sx and Z:
            E = (Sx["T"] - Z["T"]) / Z["T"]
            res.setdefault(mode, {})["E"] = E
            lines.append(f"{mode}: E = (T_S - T_Z)/T_Z = {E * 100:.2f} % (S {Sx['T']:.3f}, Z {Z['T']:.3f} ms/tok)")
    pD, pP = S.get(("prefill", "prefill", "D")), S.get(("prefill", "prefill", "P"))
    if pD and pP:
        res["prefill"] = {"P/D": pP["T"] / pD["T"], "valid": pD["valid"] and pP["valid"]}
        lines.append(f"prefill: tok/s P/D = {pP['T'] / pD['T']:.4f} (D {'valid' if pD['valid'] else 'unresolved'}, "
                     f"P {'valid' if pP['valid'] else 'unresolved'})")
    # decision rule
    pays_mode = [m for m in ("plain", "spec") if m in res and "G" in res[m] and res[m]["valid"]
                 and res[m]["W_D-W_P"] >= 0.5 and res[m]["G"] >= 0.01]
    not_slower = (all(m in res and "TP/TD" in res[m] and res[m]["TP/TD"] <= 1.02 for m in ("plain", "spec"))
                  and "prefill" in res and res["prefill"]["P/D"] >= 0.98)
    if pays_mode and not_slower:
        lines.append(f"DECISION: P pays (modes {pays_mode}; not slower anywhere)")
    else:
        lines.append(f"DECISION: P does not pay (gain modes {pays_mode or 'none'}; not slower anywhere: {not_slower})")
    if "prefill" in res and res["prefill"]["valid"] and res["prefill"]["P/D"] < 0.98:
        lines.append("CONTENTION: P's long-prefill tok/s < 0.98 x D's in valid cells")
    print("\n".join(lines))
    if jpath:
        json.dump({"cells": {"/".join(k): v for k, v in S.items()}, "derived": res}, open(jpath, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gate0":
        sys.exit(gate0(sys.argv[2], sys.argv[3]))
    if cmd == "gate1":
        sys.exit(gate1(sys.argv[2]))
    if cmd == "tables":
        args = sys.argv[3:]
        jp = None
        clean = {}
        while args:
            a = args.pop(0)
            if a == "--json":
                jp = args.pop(0)
            elif a.startswith("--clean="):  # --clean=decode,prefill: blocks whose gputurn report shows no other GPU user
                clean = {b: True for b in a.split("=", 1)[1].split(",") if b}
        sys.exit(tables(sys.argv[2], clean, jp))
