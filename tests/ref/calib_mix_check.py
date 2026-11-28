"""--calib A:W,B:W against tools/calib_mix.py: runs the tool on DIR/pa.safetensors and DIR/pb.safetensors
(0.6 / 0.4, written by build/calib_mix_test DIR) and compares its output with the native mix
DIR/pmix.safetensors, tensor by tensor bit for bit, and the metadata. Skips without numpy.
usage: python3 tests/ref/calib_mix_check.py DIR"""
import json
import os
import struct
import subprocess
import sys

try:
    import numpy  # noqa: F401  (the tool needs it)
except ImportError:
    print("calib_mix_check: skipped (no numpy)")
    sys.exit(0)


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        data = f.read()
    meta = h.pop("__metadata__", {})
    return {k: (v["shape"], data[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in h.items()}, meta


def main():
    d = sys.argv[1]
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "calib_mix.py")
    out = os.path.join(d, "py")
    subprocess.run([sys.executable, tool, out, "0.6:" + os.path.join(d, "pa.safetensors"), "0.4:" + os.path.join(d, "pb.safetensors")],
                   check=True, stdout=subprocess.DEVNULL)
    py, pm = load(os.path.join(out, "pa.safetensors"))
    nat, nm = load(os.path.join(d, "pmix.safetensors"))
    bad = []
    if sorted(py) != sorted(nat):
        bad.append(f"tensors {sorted(py)} vs {sorted(nat)}")
    for k in sorted(set(py) & set(nat)):
        if py[k][0] != nat[k][0]:
            bad.append(f"{k}: shape {py[k][0]} vs {nat[k][0]}")
        elif py[k][1] != nat[k][1]:
            bad.append(f"{k}: values differ")
    if pm != nm:
        bad.append(f"metadata {pm} vs {nm}")
    if bad:
        print("calib_mix_check: FAIL\n  " + "\n  ".join(bad))
        sys.exit(1)
    print(f"calib_mix_check: ok ({len(py)} tensors bit-identical to tools/calib_mix.py, metadata equal)")


if __name__ == "__main__":
    main()
