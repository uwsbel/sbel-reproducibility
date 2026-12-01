#!/usr/bin/env python3
"""Compare the T2 re-run of the released NRDs with the released test records. Prints PASS or FAIL.

    python compare.py --data DATA --out OUT [--with-g1]

Every number of a re-run record (per-episode values and summaries of both models) must equal the reference value
or differ from it by at most --rtol relative (default 1e-6). NaN and infinite values must match exactly. Booleans,
counts, labels and SHA-256 values must be equal. The 'data' and 'checkpoint' fields hold local paths and are skipped.

The policy NRD (rot_sc8_s61) has only a summary reference, written by the architecture study's scorer; its median
and p95 values are compared with --rtol-policy (default 1e-4).
"""
import argparse
import json
import math
import sys
from pathlib import Path

SKIP = {"data", "checkpoint"}
CASES = {
    "bouncing_ball": "contact_nrd/bouncing_ball/results/test_seed61_seed62.json",
    "pool": "contact_nrd/pool/results/test_seed61_seed62.json",
    "so101_push_t": "contact_nrd/so101_push_t/results/test_seed61_seed62.json",
}
G1 = ("g1_locomotion", "contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json")
POLICY_REF = "contact_nrd/arch_ablation/so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json"


def walk(a, b, where, rtol, st):
    """Compare two JSON trees; st counts numbers, bitwise-equal numbers, the largest relative difference, failures."""
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - SKIP, set(b) - SKIP
        if ka != kb:
            st["bad"].append(f"{where}: keys differ ({sorted(ka ^ kb)[:5]})")
        for k in sorted(ka & kb):
            walk(a[k], b[k], f"{where}.{k}", rtol, st)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            st["bad"].append(f"{where}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{where}[{i}]", rtol, st)
    elif isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if a != b:
            st["bad"].append(f"{where}: {a!r} != {b!r}")
    else:
        st["n"] += 1
        if a == b or (math.isnan(a) and math.isnan(b)):
            st["same"] += 1
            return
        if not (math.isfinite(a) and math.isfinite(b)):
            st["bad"].append(f"{where}: {a!r} != {b!r}")
            return
        rel = abs(a - b) / max(abs(a), abs(b))
        st["max_rel"] = max(st["max_rel"], rel)
        if rel > rtol:
            st["bad"].append(f"{where}: {a!r} != {b!r} (relative {rel:.2e})")


def compare_record(name, out_file, ref_file, rtol):
    got, ref = json.loads(Path(out_file).read_text()), json.loads(Path(ref_file).read_text())
    st = {"n": 0, "same": 0, "max_rel": 0.0, "bad": []}
    walk(got, ref, name, rtol, st)
    eps = sum(len(m.get("per_episode", [])) for m in ref["models"].values())
    ok = not st["bad"] and st["n"] > 0
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {eps} episode rows of {len(ref['models'])} models, {st['n']} numbers, "
          f"{st['same']} bitwise equal, largest relative difference {st['max_rel']:.1e} (tolerance {rtol:g})")
    for line in st["bad"][:10]:
        print("      " + line)
    if len(st["bad"]) > 10:
        print(f"      ... {len(st['bad']) - 10} more")
    return ok


def compare_policy(out_file, ref_file, rtol):
    got = json.loads(Path(out_file).read_text())["models"]["rot_sc8_s61"]
    ref = json.loads(Path(ref_file).read_text())["released_3t_s61"]
    bad, worst = [], 0.0
    for key in ("target_pos_m", "path_rmse_m", "target_angle_rad"):
        for stat in ("median", "p95"):
            a, b = got[key][stat], ref[key][stat]
            rel = abs(a - b) / max(abs(a), abs(b)) if math.isfinite(a) and math.isfinite(b) and a != b else float(a != b)
            worst = max(worst, rel)
            if rel > rtol:
                bad.append(f"{key}.{stat}: {a!r} != {b!r} (relative {rel:.2e})")
    for a, b, what in ((got["episodes"], ref["episodes"], "episodes"), (got["event_ok_fraction"], ref["events_ok"], "events ok"),
                       (got["finite_fraction"], ref["finite"], "finite")):
        if a != b:
            bad.append(f"{what}: {a!r} != {b!r}")
    ok = not bad
    print(f"{'PASS' if ok else 'FAIL'}  so101_push_t policy NRD rot_sc8_s61: position at 4 s "
          f"{1000 * got['target_pos_m']['median']:.2f} / {1000 * got['target_pos_m']['p95']:.2f} mm (paper 0.44 / 2.35), "
          f"6 summary values, largest relative difference {worst:.1e} (tolerance {rtol:g}); episodes, events ok, finite equal")
    for line in bad:
        print("      " + line)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data folder of fetch.py (holds the reference records)")
    ap.add_argument("--out", required=True, help="folder with the re-run records of run.sh")
    ap.add_argument("--with-g1", action="store_true")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--rtol-policy", type=float, default=1e-4)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    cases = dict(CASES)
    if args.with_g1:
        cases[G1[0]] = G1[1]
    ok = True
    for case, ref in cases.items():
        ok &= compare_record(case, out / f"test_{case}.json", data / ref, args.rtol)
    ok &= compare_policy(out / "test_so101_push_t_rot_sc8_s61.json", data / POLICY_REF, args.rtol_policy)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
