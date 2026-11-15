#!/usr/bin/env python3
"""Served expert-routing traces (ESPETERO_ROUTE_TRACE) -> expert-cache simulator calls.

`ESPETERO_ROUTE_TRACE=<path> build/espetero serve ...` appends, for every forest
pass of a model that streams experts (Qwen3.8-Flash-Next with --expert-cache-gb),
what the pass asked of each layer's expert cache, in the order the server ran it.
Format (little-endian; the writer is RouteTrace in src/model/impl/forest.h):

  header  "URT1", u32 version = 1, u32 L, u32 k, u32 E, u32 S (layer 0's pool slots)   24 bytes
  pass    u8 'P', u64 pass, u32 rows, rows x {u32 seq, i32 pos, u8 kind}
  layer   u8 'L', u64 pass, u16 layer, u32 rows, u16 ids[rows][k],
          u8 hit[ceil(rows * k / 8)] (bit i, LSB first, of entry i = row * k + j:
          resident in the layer's pool when the host served the ids)

seq: the engine's request id (generations and decisions, arrival order from
server start); 0xFFFFFFFF: engine-internal trees (warmup, calibration, Clef).
pos: the row's index in its sequence's context. kind: see KINDS.

MTP: the draft passes (run_draft_q4) run the MTP layer's MoE on resident 8-bit
experts and make no expert-cache call, so they are not in the trace. Their
drafts are the verify_mtp leaf rows of the next forest pass of that sequence
(a multi-row pass: the decode root row(s) at pos p.., then the draft rows at
the following positions; sibling leaves share positions with the draft chain).
Rejected drafts are rows too: a position can appear more than once for one
sequence (a rejected draft, then the root row that carries the right token).

Calls (moe_policy_sim.py's tuple: (part, keys, t, counted, trace, meta), part =
the layer, keys = the unique experts the layer needs at once):

  served      one call per (pass, layer): the union of the pass's rows' experts
              (every row of a multi-row verify pass), in pass order; t = the
              pass's ordinal; one trace (index 0); meta = (pass ordinal, layer,
              union > pool slots). Counted: --counted any (default): passes
              with a decode-phase row; pure: passes whose rows are all decode-phase.
  serialised  the same rows regrouped per sequence (in arrival order, the
              engine-internal rows first), one call per (row, layer), rows in
              the order the server ran them (within a pass: root rows, then
              leaf rows); t = the row's ordinal; trace = the sequence's index.
              Counted: decode-phase rows.
  committed   serialised, keeping per sequence only the last row served for
              each position (a rejected draft is replaced by the row that
              carried the accepted token), sorted by position. The trailing
              rows of a sequence's last pass may still include drafts past its
              end (the trace does not know where it stopped): see
              route_trace_to_fn.py, which trims with the completion length.
Decode-phase rows: decode roots and verify leaves (kinds 3, 4, 5); prompt and
other rows only warm the caches. A trace's "tokens" is its counted rows (in
served / serialised order an upper bound on decoded tokens: rejected drafts
are rows too).

  route_trace_read.py --check [--stats STATS.json] TRACE   totals + consistency checks
                     (exit 1 on any failure; --stats: the server's /v1/stats, whose
                     "experts" picks and hits must equal the trace's, which holds
                     every expert-cache call since the server started)
  route_trace_read.py --dump OUT.pkl [--order served|serialised|committed] [--counted any|pure] TRACE
                                                 pickle of (calls, traces)
From Python: `from route_trace_read import load_served; calls, traces = load_served(files, "served")`.
"""
import argparse
import json
import os
import pickle
import struct
import sys
from collections import Counter, OrderedDict

import numpy as np

KINDS = {0: "other_root", 1: "other_leaf", 2: "prompt", 3: "decode", 4: "verify_mtp", 5: "verify_lookup",
         6: "decision_root", 7: "decision_leaf"}
DECODE_KINDS = (3, 4, 5)
LEAF_KINDS = (1, 4, 5, 7)
INTERNAL = 0xFFFFFFFF
ROW_DT = np.dtype([("seq", "<u4"), ("pos", "<i4"), ("kind", "u1")])


def read(path):
    """-> (header dict, [pass dict]); pass: pass, seq, pos, kind (arrays of its rows), layers [(layer, ids (rows, k), hit (rows, k))]."""
    b = open(path, "rb").read()
    if len(b) < 24 or b[:4] != b"URT1":
        raise SystemExit(f"{path}: not a route trace (magic {b[:4]!r})")
    ver, L, k, E, S = struct.unpack_from("<5I", b, 4)
    if ver != 1:
        raise SystemExit(f"{path}: version {ver} (this reader: 1)")
    hdr = {"L": L, "k": k, "E": E, "S": S}
    passes, cur = [], None
    o = 24
    while o < len(b):
        tag = b[o:o + 1]
        if tag == b"P":
            if o + 13 > len(b):
                raise SystemExit(f"{path}: truncated pass record at byte {o}")
            p, rows = struct.unpack_from("<QI", b, o + 1)
            o += 13
            if o + rows * ROW_DT.itemsize > len(b):
                raise SystemExit(f"{path}: truncated pass record at byte {o}")
            r = np.frombuffer(b, ROW_DT, rows, o)
            o += rows * ROW_DT.itemsize
            cur = {"pass": p, "seq": r["seq"].copy(), "pos": r["pos"].copy(), "kind": r["kind"].copy(), "layers": []}
            passes.append(cur)
        elif tag == b"L":
            if o + 15 > len(b):
                raise SystemExit(f"{path}: truncated layer record at byte {o}")
            p, li, rows = struct.unpack_from("<QHI", b, o + 1)
            o += 15
            n = rows * k
            if o + 2 * n + (n + 7) // 8 > len(b):
                raise SystemExit(f"{path}: truncated layer record at byte {o}")
            ids = np.frombuffer(b, "<u2", n, o).reshape(rows, k)
            o += 2 * n
            bits = np.frombuffer(b, "u1", (n + 7) // 8, o)
            o += (n + 7) // 8
            hit = np.unpackbits(bits, bitorder="little")[:n].astype(bool).reshape(rows, k)
            if cur is None or cur["pass"] != p or len(cur["seq"]) != rows:
                raise SystemExit(f"{path}: layer record of pass {p} ({rows} rows) does not follow its pass record")
            cur["layers"].append((li, ids, hit))
        else:
            raise SystemExit(f"{path}: bad record tag {tag!r} at byte {o} (truncated trace?)")
    return hdr, passes


def _uniq(a):
    return tuple(dict.fromkeys(int(x) for x in a.ravel()))


def seq_rows(passes):
    """seq -> [(pass index, row)] in served order."""
    rows = OrderedDict()
    for pi, P in enumerate(passes):
        for r, s in enumerate(P["seq"]):
            rows.setdefault(int(s), []).append((pi, r))
    return rows


def committed_rows(passes, rows):
    """One sequence's rows, the last served row per position, by position."""
    last = {}
    for pi, r in rows:
        last[int(passes[pi]["pos"][r])] = (pi, r)
    return [last[p] for p in sorted(last)]


def load_served(files, order="served", counted="any"):
    """moe_policy_sim.py calls and traces from one or more served traces (replayed one after another)."""
    calls, traces = [], []
    t = 0
    for f in files:
        hdr, passes = read(f)
        name = os.path.basename(f)
        if order == "served":
            ti = len(traces)
            tok = 0
            for pi, P in enumerate(passes):
                dec = np.isin(P["kind"], DECODE_KINDS)
                cnt = bool(dec.any()) if counted == "any" else bool(dec.all())
                if cnt:
                    tok += int(dec.sum())
                for li, ids, _ in P["layers"]:
                    keys = _uniq(ids)
                    calls.append((li, keys, t, cnt, ti, (t, li, len(keys) > hdr["S"])))
                t += 1
            traces.append({"name": name, "kind": "served", "tokens": tok})
        elif order in ("serialised", "committed"):
            rows = seq_rows(passes)
            seqs = sorted(rows, key=lambda s: -1 if s == INTERNAL else s)
            for s in seqs:
                ti = len(traces)
                tok = 0
                rs = rows[s] if order == "serialised" or s == INTERNAL else committed_rows(passes, rows[s])
                for pi, r in rs:
                    P = passes[pi]
                    cnt = int(P["kind"][r]) in DECODE_KINDS
                    tok += cnt
                    for li, ids, _ in P["layers"]:
                        calls.append((li, _uniq(ids[r]), t, cnt, ti, None))
                    t += 1
                traces.append({"name": f"{name}:seq{'-internal' if s == INTERNAL else s}", "kind": "served",
                               "tokens": tok})
        else:
            raise ValueError(order)
    return calls, traces


def check(path, stats=None):
    """Totals and consistency checks; -> list of failures (empty: the trace passes)."""
    hdr, passes = read(path)
    bad = []
    print(f"{path}: L {hdr['L']}, k {hdr['k']}, E {hdr['E']}, pool slots {hdr['S']}")
    kinds, rows_pp, nl, mixed = Counter(), [], Counter(), 0
    hits, picks = Counter(), Counter()
    seqs = set()
    layer_sets = Counter()
    tot_picks = tot_hits = 0
    prev = -1
    for P in passes:
        if P["pass"] <= prev:
            bad.append(f"pass ids not increasing ({prev} then {P['pass']})")
        prev = P["pass"]
        kinds.update(int(x) for x in P["kind"])
        rows_pp.append(len(P["kind"]))
        nl[len(P["layers"])] += 1
        lis = tuple(li for li, _, _ in P["layers"])
        layer_sets[lis] += 1
        if len(set(lis)) != len(lis):
            bad.append(f"pass {P['pass']}: a layer recorded twice")
        for kd in set(int(x) for x in P["kind"]):
            if kd not in KINDS:
                bad.append(f"pass {P['pass']}: unknown kind {kd}")
        internal = P["seq"] == INTERNAL
        if np.any(np.isin(P["kind"][internal], (0, 1)) == False):  # noqa: E712
            bad.append(f"pass {P['pass']}: engine-internal rows with a request kind")
        if np.any(np.isin(P["kind"][~internal], (0, 1))):
            bad.append(f"pass {P['pass']}: request rows with an internal kind")
        if np.any(P["pos"] < 0):
            bad.append(f"pass {P['pass']}: rows with no position")
        ks = set(int(x) for x in P["kind"])
        mixed += bool(ks & {2, 6, 7}) and bool(ks & set(DECODE_KINDS))
        seqs.update(int(s) for s in P["seq"] if s != INTERNAL)
        for _, ids, h in P["layers"]:
            if ids.size and int(ids.max()) >= hdr["E"]:
                bad.append(f"pass {P['pass']}: expert id {int(ids.max())} >= E")
            if any(len(set(int(x) for x in row)) != hdr["k"] for row in ids):
                bad.append(f"pass {P['pass']}: a row routed to the same expert twice")
            tot_picks += ids.size
            tot_hits += int(h.sum())
            for kd in ks:
                m = P["kind"] == kd
                hits[kd] += int(h[m].sum())
                picks[kd] += int(m.sum()) * hdr["k"]
    print(f"passes {len(passes)}, layer records {sum(len(P['layers']) for P in passes)}, "
          f"layers per pass {dict(sorted(nl.items()))}, requests {len(seqs)}")
    full = [ls for ls in layer_sets if ls]
    if len(full) > 1:
        bad.append(f"passes route different layer sets: {[len(x) for x in full]}")
    if passes and not any(P["layers"] for P in passes):
        bad.append("no layer records")
    if rows_pp:
        r = np.array(rows_pp)
        print(f"rows per pass: min {r.min()}, median {int(np.median(r))}, max {r.max()}, total {r.sum()}; "
              f"passes mixing prompt and decode-phase rows {mixed}")
    for kd in sorted(kinds):
        hr = hits[kd] / picks[kd] if picks[kd] else float("nan")
        print(f"  {KINDS.get(kd, kd):14s} rows {kinds[kd]:8d}   pool hit rate {hr:.3f}")
    print(f"picks {tot_picks}, hits {tot_hits}")

    # Per sequence: prompt rows contiguous; decode roots after them and increasing;
    # verify leaves only next to their sequence's decode root, right after it.
    per = Counter()
    vhist = Counter()
    rows = seq_rows(passes)
    for s in sorted(seqs):
        prompt_pos, last_root = [], -1
        for pi, r in rows[s]:
            P = passes[pi]
            kd, pos = int(P["kind"][r]), int(P["pos"][r])
            per[(s, kd)] += 1
            if kd == 2:
                prompt_pos.append(pos)
        if prompt_pos and prompt_pos != list(range(prompt_pos[0], prompt_pos[0] + len(prompt_pos))):
            bad.append(f"seq {s}: prompt rows not contiguous")
        pend = prompt_pos[-1] if prompt_pos else -1
        for pi in sorted({pi for pi, _ in rows[s]}):
            P = passes[pi]
            m = P["seq"] == s
            kd, pos = P["kind"][m], P["pos"][m]
            roots = pos[kd == 3]
            leaves = pos[np.isin(kd, (4, 5))]
            if len(roots):
                if len(prompt_pos) and roots.min() <= pend:
                    bad.append(f"seq {s} pass {P['pass']}: decode root at {roots.min()} inside its prompt")
                if roots.min() <= last_root:
                    bad.append(f"seq {s} pass {P['pass']}: decode root at {roots.min()} not after {last_root}")
                if list(roots) != list(range(roots[0], roots[0] + len(roots))):
                    bad.append(f"seq {s} pass {P['pass']}: decode roots not contiguous")
                last_root = int(roots.max())
            if len(leaves):
                vhist[len(leaves)] += 1
                if not len(roots):
                    bad.append(f"seq {s} pass {P['pass']}: verify rows without a decode root")
                elif leaves.min() != last_root + 1 or leaves.max() > last_root + 8:
                    bad.append(f"seq {s} pass {P['pass']}: verify rows at {sorted(set(leaves.tolist()))} "
                               f"after root {last_root}")
            if np.any(np.isin(kd, (4, 5))) and np.any(kd == 2):
                bad.append(f"seq {s} pass {P['pass']}: prompt and verify rows in one tree")
        print(f"  seq {s}: " + ", ".join(f"{KINDS[kd]} {per[(s, kd)]}" for kd in sorted(KINDS) if per[(s, kd)])
              + (f"; prompt pos {prompt_pos[0]}..{prompt_pos[-1]}" if prompt_pos else "")
              + f"; last decode root pos {last_root}")
    if vhist:
        print(f"verify passes by draft rows per sequence: {dict(sorted(vhist.items()))}")
    for o in ("served", "serialised", "committed"):
        calls, traces = load_served([path], o)
        print(f"{o}: {len(calls)} calls, {sum(c[3] for c in calls)} counted, {len(traces)} traces, "
              f"{sum(t['tokens'] for t in traces)} counted rows")
    if stats:
        x = json.load(open(stats)).get("experts")
        if not x:
            bad.append(f"{stats}: no experts counters")
        else:
            print(f"server counters: picks {x['picks']}, hits {x['hits']}, loads {x['loads']}, slots {x['slots']}")
            if x["picks"] != tot_picks or x["hits"] != tot_hits:
                bad.append(f"trace picks/hits {tot_picks}/{tot_hits} != server {x['picks']}/{x['hits']}")
            if x["slots"] != hdr["S"]:
                bad.append(f"trace pool slots {hdr['S']} != server {x['slots']}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stats", help="with --check: the server's /v1/stats JSON (one trace)")
    ap.add_argument("--dump")
    ap.add_argument("--order", choices=("served", "serialised", "committed"), default="served")
    ap.add_argument("--counted", choices=("any", "pure"), default="any")
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    if a.stats and len(a.traces) != 1:
        ap.error("--stats takes one trace")
    rc = 0
    if a.check:
        for f in a.traces:
            bad = check(f, a.stats)
            for b in bad[:30]:
                print(f"CHECK FAILED: {b}")
            if len(bad) > 30:
                print(f"CHECK FAILED: ... {len(bad) - 30} more")
            print(f"{f}: {'CHECK OK' if not bad else 'CHECK FAILED'}")
            rc |= bool(bad)
    if a.dump:
        calls, traces = load_served(a.traces, a.order, a.counted)
        with open(a.dump, "wb") as fh:
            pickle.dump((calls, traces), fh)
        print(f"{a.dump}: {len(calls)} calls, {len(traces)} traces")
    if not a.check and not a.dump:
        ap.error("--check or --dump")
    return rc


if __name__ == "__main__":
    sys.exit(main())
