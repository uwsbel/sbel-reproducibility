#!/usr/bin/env python3
"""Redraw panel (f) of Fig. 2 (fig:architecture): Go2 on sand, open-loop error of the robot base position against
rollout time for the four variants, 245 lateral-hold validation windows. Line = mean over the 4 training seeds of the
median over the windows; band = range of the 4 seed medians (as in the paper's fig_architecture.py).

    python fetch.py --group fig-arch_go2          # or --group t1
    python figures/arch_go2/fig_architecture_f.py --data data [--out fig_architecture_f.pdf] [--csv values.csv]

Input: go2_sand_finetune/arch_ablation/horizon4s/horizon4s_errors.json (models.<NRD>.domains.lat_val.position_xy_m).
Needs numpy and matplotlib. The CSV gives the plotted values at 0.2, 2 and 4 s (Table 3 uses 0.2 s and 2 s).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402

REC = "go2_sand_finetune/arch_ablation/horizon4s/horizon4s_errors.json"
SEEDS = {"3T": [f"FRESH-{x}" for x in "abcd"],
         **{a: [f"go2_{a.lower()}_s{s}" for s in (61, 62, 63, 64)] for a in ("3M", "1T", "1M")}}
BLUE, ORANGE, GRAY, GRID = "#2a78d6", "#eb6834", "#555555", "#e1e0d9"


def style(label):
    return dict(color=BLUE if label[0] == "3" else ORANGE, lw=1.3,
                ls={"T": "-", "M": (0, (4.2, 1.8))}[label[1]], zorder=5 if label[0] == "3" else 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("fig_architecture_f.pdf"))
    ap.add_argument("--csv", type=Path, default=None)
    a = ap.parse_args()
    d = json.loads((a.data / REC).read_text())
    t = np.array(d["time_s"])
    curves = {}
    for label, names in SEEDS.items():
        stats = [d["models"][n]["domains"]["lat_val"]["position_xy_m"] for n in names]
        assert len({c for s in stats for c in s["count"]}) == 1          # same windows at every step and seed
        med = 1e3 * np.array([s["median"] for s in stats])               # [seed, step] mm
        curves[label] = (med.mean(0), med.min(0), med.max(0), stats[0]["count"][0])

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.linewidth": 0.5, "axes.edgecolor": GRAY,
                         "lines.scale_dashes": False, "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(2.6, 1.9), constrained_layout=True)
    ax.set(xlim=(0, t[-1]), ylim=(1e0, 1e3), yscale="log", xticks=(0, 1, 2, 3, 4),
           xlabel="rollout time (s)", ylabel="median position error (mm)")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.hlines([1e0, 1e1, 1e2, 1e3], 0, t[-1], color=GRID, lw=0.4, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)
    for label, (m, lo, hi, n) in curves.items():
        tint = [1 - 0.22 * (1 - v) for v in to_rgb(style(label)["color"])]
        ax.fill_between(t, lo, hi, color=tint, lw=0, zorder=0.6 if label[0] == "3" else 0.5)
        ax.plot(t, m, label=label, **style(label))
    n = {c[3] for c in curves.values()}.pop()
    ax.set_title(f"(f) Go2 on sand, base ({n} windows)", loc="left")
    ax.legend(frameon=False, ncol=2, loc="lower right", handlelength=2.3)
    fig.savefig(a.out, metadata={"CreationDate": None})
    print("wrote", a.out)
    rows = [[label, f"{t[i]:.1f}", f"{m[i]:.6g}", f"{lo[i]:.6g}", f"{hi[i]:.6g}"]
            for label, (m, lo, hi, _) in curves.items() for i in (int(np.argmin(np.abs(t - x))) for x in (0.2, 2.0, 4.0))]
    for r in rows:
        print("  {:2s} {:>4s} s: {} mm [{} - {}]".format(*r))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["curve_label", "time_s", "mean_of_seed_medians_mm", "seed_min_mm", "seed_max_mm"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
