"""Layer-repetition parity (docs/loops.md): bucle.py's hidden() as the reference.

  ref:     python loop_ref.py ref --bucle ~/bucle --model SNAP --windows h128.npy --cfg block:12-15:0.5 --out ref.json
           per-token NLL and argmax of bucle.hidden() + head() in MLX, activations fp32
           (bucle --act fp32: the embedding output cast to fp32), one prefill per window.
  compare: python loop_ref.py compare --rule --ref ref_none.json ref_loop.json --eng eng_none.json eng_loop.json
           [--a0 eng_a0.json --nofuse eng_none_nofuse.json]
           the rule's P1-P4 (docs/loops.md), printed and written as JSON with --out.
"""
import argparse, json, os, sys, time

import numpy as np


def cmd_ref(a):
    sys.path.insert(0, os.path.expanduser(a.bucle))
    import bucle  # noqa: E402
    import mlx.core as mx
    bucle._ACT["emb32"] = a.act == "fp32"
    model, _ = bucle.load(a.model)
    W = np.load(a.windows)
    T = a.len
    out = {"cfg": a.cfg, "act": a.act, "len": T, "windows": [],
           "versions": bucle.versions(), "bucle": os.path.realpath(bucle.__file__)}
    t0 = time.time()
    for w in range(min(a.n, W.shape[0])):
        ids = W[w, :T + 1].astype(np.int32)
        x = mx.array(ids[None, :T])
        h = bucle.hidden(model, x, a.cfg)
        lg = bucle.head(model, h).astype(mx.float32)[0]
        lse = mx.logsumexp(lg, axis=-1)
        tgt = mx.array(ids[1:T + 1])
        nll = lse - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
        am = mx.argmax(lg, axis=-1)
        mx.eval(nll, am)
        out["windows"].append({"ref": {"nll": np.array(nll).astype(float).tolist(),
                                       "argmax": np.array(am).astype(int).tolist()}})
        print(f"window {w + 1}: mean nll {float(np.array(nll).mean()):.4f}", file=sys.stderr, flush=True)
    out["seconds"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {a.out}", file=sys.stderr)


def rows(d, mode):
    nll = np.array([w[mode]["nll"] for w in d["windows"]], dtype=np.float64)
    am = np.array([w[mode]["argmax"] for w in d["windows"]], dtype=np.int64)
    return nll, am


def gap(ref, eng, mode):
    rn, ra = rows(ref, "ref")
    en, ea = rows(eng, mode)
    if rn.shape != en.shape:
        raise SystemExit(f"{mode}: reference {rn.shape} vs engine {en.shape} (windows x len)")
    d = np.abs(en - rn)
    return {"tokens": int(d.size), "mean_abs_dnll": float(d.mean()), "max_abs_dnll": float(d.max()),
            "argmax_agree": float((ea == ra).mean()), "ref_mean_nll": float(rn.mean()), "eng_mean_nll": float(en.mean())}


def cmd_compare(a):
    load = lambda p: json.load(open(p))
    r_none, r_loop = load(a.ref[0]), load(a.ref[1])
    e_none, e_loop = load(a.eng[0]), load(a.eng[1])
    res = {"cfg_none": r_none["cfg"], "cfg_loop": r_loop["cfg"], "eng_loop": e_loop.get("loop"), "checks": {}}
    want = r_loop["cfg"]
    if e_loop.get("loop") != want or e_none.get("loop"):
        raise SystemExit(f"engine loop specs {e_none.get('loop')!r} / {e_loop.get('loop')!r}, reference {want!r}")
    for mode in ("tree", "decode"):
        if mode not in e_none["windows"][0] or mode not in e_loop["windows"][0]:
            continue
        gn, gl = gap(r_none, e_none, mode), gap(r_loop, e_loop, mode)
        res[f"none_{mode}"], res[f"loop_{mode}"] = gn, gl
        for tag, g in (("none", gn), ("loop", gl)):
            res["checks"][f"P1_{tag}_{mode}"] = g["mean_abs_dnll"] <= 0.01
            res["checks"][f"P2_{tag}_{mode}"] = g["argmax_agree"] >= 0.99
        res["checks"][f"P3_{mode}"] = gl["mean_abs_dnll"] <= 2 * gn["mean_abs_dnll"] + 0.002
    if a.a0 and a.nofuse:
        x, y = load(a.a0), load(a.nofuse)
        res["a0_hash"], res["nofuse_hash"] = x["tree_logit_hash"], y["tree_logit_hash"]
        xn, _ = rows(x, "tree")
        yn, _ = rows(y, "tree")
        res["a0_vs_none_max_abs_dnll"] = float(np.abs(xn - yn).max())
        res["checks"]["P4_bit_identical"] = x["tree_logit_hash"] == y["tree_logit_hash"]
    ok = bool(res["checks"]) and all(res["checks"].values())
    res["pass"] = ok
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("ref")
    r.add_argument("--bucle", default="~/bucle")
    r.add_argument("--model", required=True)
    r.add_argument("--windows", required=True)
    r.add_argument("--cfg", default="none")
    r.add_argument("--act", default="fp32", choices=["fp32", "native"])
    r.add_argument("--len", type=int, default=128)
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("--ref", nargs=2, required=True, help="none, loop")
    c.add_argument("--eng", nargs=2, required=True, help="none, loop")
    c.add_argument("--a0")
    c.add_argument("--nofuse")
    c.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "ref":
        cmd_ref(a)
    else:
        sys.exit(cmd_compare(a))


if __name__ == "__main__":
    main()
