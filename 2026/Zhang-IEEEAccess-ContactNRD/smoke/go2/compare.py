#!/usr/bin/env python3
"""Compare the re-run gate block (gate_g2.py) with the released gate results of the Go2 NRD FRESH-b.

    python compare.py --data DATA --out OUT [--strict]

Reference: DATA/go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json (the original run, 2026-11-09,
RTX 5090). Compared: every number of g2_test and g3_test (all horizons, both loop modes, all strata).
PASS needs (1) the same keys and counts, (2) the gate quantity of the paper, share of stalled 4 s windows with the
base policy in the loop (g2_test.4s.teacher_recorded_noise.all.stalled), within half a unit of the printed digit:
Chrono 54.2 %, NRD 33.2 %, gap 0.210, on 262 windows from 30 parents, and (3) with --strict, every number equal
to the reference bit for bit. Without --strict the script reports the share of bitwise-equal numbers and the
largest difference.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--strict", action="store_true")
a = ap.parse_args()

ref = json.loads((a.data / "go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json").read_text())
new = json.loads((a.out / "gate_g2_results.json").read_text())


def leaves(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{pre}.{k}" if pre else k)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{pre}[{i}]")
    else:
        yield pre, d


ok = True
n = same = 0
worst = (0.0, "")
for blk in ("g2_test", "g3_test"):
    r, m = dict(leaves(ref[blk], blk)), dict(leaves(new[blk], blk))
    if set(r) != set(m):
        ok = False
        print(f"FAIL keys of {blk} differ: {len(set(r) ^ set(m))} keys")
    for k in set(r) & set(m):
        x, y = r[k], m[k]
        n += 1
        if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            same += 1
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            d = abs(float(x) - float(y))
            if d > worst[0]:
                worst = (d, k)
        else:
            ok = False
            print(f"FAIL {k}: {x!r} != {y!r}")
print(f"{same} of {n} numbers of g2_test and g3_test are bitwise equal; largest difference {worst[0]:.3g} ({worst[1]})")

s = new["g2_test"]["4s"]["teacher_recorded_noise"]["all"]["stalled"]
checks = [("Chrono stalled share (%)", 100 * s["true"], 54.2, 0.05), ("NRD stalled share (%)", 100 * s["pred"], 33.2, 0.05),
          ("gap", s["abs_gap"], 0.210, 0.0005), ("windows", s["n"], 262, 0), ("parents", s["gap_ci95_parent"][2], 30, 0)]
for name, got, printed, tol in checks:
    good = abs(got - printed) <= tol + 1e-9
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: {got:.4f} (paper {printed})")
if a.strict and same != n:
    ok = False
    print("FAIL --strict: not all numbers are bitwise equal")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
