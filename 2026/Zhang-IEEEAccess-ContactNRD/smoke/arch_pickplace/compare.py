#!/usr/bin/env python3
"""Compare a rerun of the pick-and-place open-loop test of one architecture-study NRD with its stored record.

    python compare.py NEW.json REFERENCE.json MODEL

PASS when (1) the checkpoint SHA-256 values and the data SHA-256 values agree, (2) the episode and window counts are
equal, and (3) the four values of the model's column in Table tab:architecture (cube position over 1 s windows,
median and p95; held cube angle and position after 1 s, p95) are each within half a unit of their printed digit of
the record. For information it also prints the largest relative difference over every number of the model record and
how many numbers are bit-identical. Standard library only.
"""
import json
import math
import sys

HELD = "fixed_jaw_cube+moving_jaw_cube"


def leaves(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{prefix}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield prefix, float(x)


def main():
    new_path, ref_path, name = sys.argv[1:4]
    new, ref = json.load(open(new_path)), json.load(open(ref_path))
    n, r = new["models"][name], ref["models"][name]
    ok = True

    def check(what, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {what}{': ' + detail if detail else ''}")

    check("data sha256", new["data_sha256"] == ref["data_sha256"], new["data_sha256"][:12])
    check("checkpoint sha256", n["checkpoint_sha256"] == r["checkpoint_sha256"], n["checkpoint_sha256"][:12])
    for key, get in (("episodes", lambda m: m["episodes"]), ("selected episodes", lambda m: m["selected"]["episodes"]),
                     ("selected 1 s windows", lambda m: m["selected"]["windows"]["1.0"]["windows"]),
                     ("held 1 s windows", lambda m: m["selected"]["windows"]["by_start_contact"][HELD]["1.0"]["windows"]),
                     ("parameters", lambda m: m["parameters"])):
        check(key, get(n) == get(r), f"{get(n)} (record {get(r)})")

    def table(m):
        w = m["selected"]["windows"]["1.0"]["cube"]
        h = m["selected"]["windows"]["by_start_contact"][HELD]["1.0"]["cube"]
        return {"cube position 1 s windows, median (mm)": (1e3 * w["pos_m"]["median"], 2),
                "cube position 1 s windows, p95 (mm)": (1e3 * w["pos_m"]["p95"], 2),
                "held cube angle after 1 s, p95 (deg)": (math.degrees(h["angle_rad"]["p95"]), 1),
                "held cube position after 1 s, p95 (mm)": (1e3 * h["pos_m"]["p95"], 1)}

    tn, tr = table(n), table(r)
    for k, (v, d) in tn.items():
        rv = tr[k][0]
        check(k, abs(v - rv) <= 0.5 * 10 ** -d, f"{v:.6f} (record {rv:.6f}, printed {rv:.{d}f})")

    a = dict(leaves({k: v for k, v in n.items() if k != "checkpoint"}))
    b = dict(leaves({k: v for k, v in r.items() if k != "checkpoint"}))
    common = sorted(set(a) & set(b))
    same = sum(1 for k in common if a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])))
    rel = [abs(a[k] - b[k]) / max(abs(b[k]), 1e-12) for k in common if math.isfinite(a[k]) and math.isfinite(b[k])]
    print(f"info: {len(common)} numbers in both records ({len(set(a) ^ set(b))} only in one), {same} bit-identical, "
          f"largest relative difference {max(rel) if rel else 0:.3g}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
