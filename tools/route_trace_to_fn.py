#!/usr/bin/env python3
"""Served routing trace (ESPETERO_ROUTE_TRACE) -> per-request Flash-Next traces for moe_policy_sim.py --model fn.

moe_policy_sim.py (load_fn) reads one .npz per request: ids (T, L, k) the routed experts of each context token
(prompt then answer) in every layer, and meta (JSON) with kind ("gpqa" or "text") and prompt_len; tokens >=
prompt_len are counted. The served trace has the ids per row and layer, the request (seq: arrival order from
server start) and each row's position and kind. What it does not have is supplied by the manifest:

  - the trace's name and kind (gpqa-NN, text-...): the request's id;
  - where the request stopped: its completion_tokens (usage of the reply). The trace cannot tell, because
    the last verify pass may hold drafts past the end.

Rows kept: per position, the last row served for it (a rejected MTP or lookup draft is replaced by the root row
that carried the accepted token; an accepted draft committed in place stays), positions 0 .. prompt_len +
completion_tokens - 2: the prompt and every answer token the model read (the last answer token is never read
back). Refused: a request whose prompt rows do not start at 0 (a cached prefix: those tokens were not routed),
or with a missing position or layer.

  route_trace_to_fn.py --manifest M.json --out DIR TRACE
    M.json: [{"seq": 0, "id": "gpqa-00", "completion_tokens": 312}, ...]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_trace_read import INTERNAL, committed_rows, read, seq_rows  # noqa: E402


def convert(passes, hdr, rows, rid, ntok):
    kind = rid.split("-")[0]
    if kind not in ("gpqa", "text"):
        raise SystemExit(f"{rid}: moe_policy_sim.py loads only gpqa-* / text-* traces")
    pp = sorted(int(passes[pi]["pos"][r]) for pi, r in rows if int(passes[pi]["kind"][r]) == 2)
    if not pp or pp[0] != 0 or pp != list(range(len(pp))):
        raise SystemExit(f"{rid}: prompt rows {pp[:1]}..{pp[-1:]} do not cover 0.. (cached prefix?)")
    P = len(pp)
    T = P + ntok - 1
    keep = [(pi, r) for pi, r in committed_rows(passes, rows) if int(passes[pi]["pos"][r]) < T]
    got = [int(passes[pi]["pos"][r]) for pi, r in keep]
    if got != list(range(T)):
        raise SystemExit(f"{rid}: positions 0..{T - 1} not all served ({len(got)} rows)")
    layers = sorted({li for pi, _ in keep for li, _, _ in passes[pi]["layers"]})
    ids = np.zeros((T, len(layers), hdr["k"]), np.uint16)
    for t, (pi, r) in enumerate(keep):
        have = {li: a for li, a, _ in passes[pi]["layers"]}
        if sorted(have) != layers:
            raise SystemExit(f"{rid}: pass {passes[pi]['pass']} lacks layers")
        for j, li in enumerate(layers):
            ids[t, j] = have[li][r]
    meta = {"id": rid, "kind": kind, "prompt_len": P, "tokens": T, "source": "ESPETERO_ROUTE_TRACE",
            "layers": layers}
    return ids, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("trace")
    a = ap.parse_args()
    hdr, passes = read(a.trace)
    rows = seq_rows(passes)
    os.makedirs(a.out, exist_ok=True)
    for m in json.load(open(a.manifest)):
        s = int(m["seq"])
        if s == INTERNAL or s not in rows:
            raise SystemExit(f"seq {s}: not in {a.trace}")
        ids, meta = convert(passes, hdr, rows[s], m["id"], int(m["completion_tokens"]))
        f = os.path.join(a.out, f"{m['id']}.npz")
        np.savez(f, ids=ids, meta=np.array(json.dumps(meta)))
        print(f"{f}: ids {ids.shape}, prompt_len {meta['prompt_len']}")


if __name__ == "__main__":
    sys.exit(main())
