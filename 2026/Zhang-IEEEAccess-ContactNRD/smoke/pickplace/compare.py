#!/usr/bin/env python3
"""Compare a rerun of the sealed pick-and-place NRD test with the released record results/nrd/sealed_test.json.

    python compare.py RERUN.json so101_pick_place/results/nrd/sealed_test.json so101_pick_place/nrd_test/system.json

PASS when the test data and both checkpoints are the released files (SHA-256 in the records), the episode and window
counts are equal, and each cube-position value of the selected families (median / p95, 1 s windows and whole 4 s
rollouts; Sec. V-C prints all but the whole-rollout p95) is within 0.005 mm (half a unit of the printed 0.01 mm) of
the released record. It also reports how many numbers of the two records are bit-identical (expected: all, on an
RTX 5090 with torch 2.12 / CUDA 13; other GPUs can differ in the last bits, and a few contact-switching episodes by more).
"""
import json
import math
import sys

TOL_MM = 0.005
PAPER = [("windows", "1.0", "median", "1 s windows, median", True), ("windows", "1.0", "p95", "1 s windows, p95", True),
         ("free", "target", "median", "whole 4 s, median", True), ("free", "target", "p95", "whole 4 s, p95", False)]


def leaves(x, key=""):
    """Numeric leaves of a JSON tree: {path: value}."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(leaves(v, f"{key}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(leaves(v, f"{key}/{i}"))
        return out
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return {}
    return {key: float(x)}


def main(rerun_path, ref_path, system_path):
    new, ref = (json.load(open(p)) for p in (rerun_path, ref_path))
    select = {f["name"] for f in json.load(open(system_path))["families"] if f["select"]}
    ok = True
    if new["data_sha256"] != ref["data_sha256"]:
        print(f"FAIL data sha256 {new['data_sha256'][:12]} != {ref['data_sha256'][:12]}")
        ok = False
    for m in ("c0_s62", "c1_s62"):
        a, b = new["models"].get(m), ref["models"][m]
        if a is None:
            print(f"FAIL {m}: not in the rerun")
            ok = False
            continue
        same_ckpt = a["checkpoint_sha256"] == b["checkpoint_sha256"]
        counts = [(k, a[k]["windows"] if k != "episodes" else a[k], b[k]["windows"] if k != "episodes" else b[k])
                  for k in ("episodes", "windows", "event_windows")]
        counts.append(("selected episodes", a["selected"]["episodes"], b["selected"]["episodes"]))
        counts.append(("selected 1 s windows", a["selected"]["windows"]["1.0"]["windows"], b["selected"]["windows"]["1.0"]["windows"]))
        bad_counts = [c for c in counts if c[1] != c[2]]
        ok &= same_ckpt and not bad_counts
        print(f"{m}: checkpoint sha256 {'equal' if same_ckpt else 'DIFFERENT'}; counts "
              + ", ".join(f"{k} {x}" + ("" if x == y else f" (record {y})") for k, x, y in counts))
        for mode, h, stat, label, printed in PAPER:
            x = 1000 * a["selected"][mode][h]["cube"]["pos_m"][stat]
            y = 1000 * b["selected"][mode][h]["cube"]["pos_m"][stat]
            good = abs(x - y) <= TOL_MM
            ok &= good
            print(f"  Sec. V-C cube position, {label}: rerun {x:.6f} mm, record {y:.6f} mm, "
                  f"|diff| {abs(x - y):.2e} mm {'ok' if good else 'FAIL'} "
                  + (f"(printed {y:.2f})" if printed else "(not printed)"))
        # per-episode 4 s cube error of the selected families
        ea = [e for e in a["per_episode"] if e["family"] in select]
        eb = [e for e in b["per_episode"] if e["family"] in select]
        d = [abs(x["free"]["target"]["cube"]["pos_m"] - y["free"]["target"]["cube"]["pos_m"]) * 1000 for x, y in zip(ea, eb)]
        print(f"  per episode (selected, {len(d)}): 4 s cube error bit-identical {sum(v == 0 for v in d)}/{len(d)}, "
              f"max |diff| {max(d):.3e} mm")
        la, lb = leaves({k: v for k, v in a.items() if k != "checkpoint"}), leaves({k: v for k, v in b.items() if k != "checkpoint"})
        common = la.keys() & lb.keys()
        same = sum(la[k] == lb[k] or (math.isnan(la[k]) and math.isnan(lb[k])) for k in common)
        worst = max((abs(la[k] - lb[k]) for k in common if math.isfinite(la[k]) and math.isfinite(lb[k])), default=0.0)
        print(f"  all numbers of the model record: {same}/{len(common)} bit-identical, max |diff| {worst:.3e} (SI units); "
              f"keys only in one record: {len(la.keys() ^ lb.keys())}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
