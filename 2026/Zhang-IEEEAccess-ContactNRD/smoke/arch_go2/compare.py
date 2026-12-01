#!/usr/bin/env python3
"""Compare the smoke-test rollout (horizon_smoke.py) with the stored record horizon4s_errors.json (domain lat_val).

PASS when, for every NRD of the run: the window counts are equal, no window diverges by 2 s, the medians at 0.2 s
and 2 s round to the stored values at 0.1 mm, and the per-step median, mean and p95 of the base position error
differ from the record by at most --rtol (relative) over 0-2 s. Differences over 2-4 s are reported only (open-loop
rollouts of an NRD on sand separate with time; other GPUs or kernels change the last bits). Bit equality is reported.

    python -I compare.py --data DATA --result OUT.json [--rtol 0.01]
"""
import argparse
import json
from pathlib import Path

import numpy as np

REF = "go2_sand_finetune/arch_ablation/horizon4s/horizon4s_errors.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--rtol", type=float, default=0.01)
    a = ap.parse_args()
    ref = json.loads((a.data / REF).read_text())
    res = json.loads(a.result.read_text())
    t = np.array(ref["time_s"])
    i02, i2 = int(np.argmin(np.abs(t - 0.2))), int(np.argmin(np.abs(t - 2.0)))
    print(f"GPU {res['gpu']}, torch {res['torch']} (CUDA {res['cuda']}), {res['windows']} windows")
    ok_all = bool(res["models"])          # a run without any NRD is not a pass
    for label, r in res["models"].items():
        s = ref["models"][label]["domains"]["lat_val"]
        ok = r["windows"] == s["windows"] and r["finite_windows"] == s["finite_windows"]
        ok &= r["diverged_windows_by_step"][i2] == 0
        line = [f"{label}: windows {r['finite_windows']}/{r['windows']} (record {s['finite_windows']}/{s['windows']}), "
                f"diverged by 2 s {r['diverged_windows_by_step'][i2]}, by 4 s {r['diverged_windows_by_step'][-1]} "
                f"(record {s['diverged_windows_by_step'][-1]}), {r['seconds']} s, "
                f"peak GPU memory {r.get('peak_gpu_memory_gib')} GiB"]
        bit = True
        for k in ("median", "mean", "p95"):
            x, y = np.array(r["position_xy_m"][k]), np.array(s["position_xy_m"][k])
            bit &= bool(np.array_equal(x, y))
            rel = np.abs(x - y) / np.abs(y)
            ok &= bool(rel[: i2 + 1].max() <= a.rtol)
            line.append(f"  {k:6s}: max rel diff {rel[: i2 + 1].max():.2e} over 0-2 s, {rel.max():.2e} over 0-4 s")
        for i in (i02, i2):
            got, want = 1e3 * r["position_xy_m"]["median"][i], 1e3 * s["position_xy_m"]["median"][i]
            same = f"{got:.1f}" == f"{want:.1f}"
            ok &= same
            line.append(f"  median at {t[i]:.1f} s: {got:.4f} mm, record {want:.4f} mm ({'same' if same else 'DIFFERENT'} at 0.1 mm)")
        line.append(f"  bit-identical to the record: {'yes' if bit else 'no'}")
        print(("PASS  " if ok else "FAIL  ") + "\n".join(line))
        ok_all &= ok
    print("PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
