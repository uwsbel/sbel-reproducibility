#!/usr/bin/env python3
"""Redraw panel (e) of Fig. 2 (fig:architecture): pick-and-place, open-loop error of the cube position against
rollout time for the four variants. Each curve is the median over the 2,000 selected sealed-test episodes of the cube
position error of one whole 4 s rollout from the first state (scorer rule: an episode that ends before a step gives
its last error). 3T and 3M from horizon_errors.json; 1T and 1M (trained linear path, labels 1tlt and 1mlt) from
horizon_errors_linmap_allsteps.json; stage 2 models, steps 1 to 200 (0.02 to 4.0 s).

    python fetch.py --fragment arch_pickplace --group fig-arch_pickplace
    python figures/arch_pickplace/fig_architecture_e.py --data data [--out fig_architecture_e.pdf] [--csv values.csv]

The script also compares the curves with fig_architecture_e_paper.json (the values plotted in the paper, next to this
script) and prints the largest difference; the record SHA-256 values must equal those of the paper's figure data.
Needs numpy and matplotlib.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402

H = "so101_pick_place/arch_ablation/horizon/"
CURVES = {"3T": ("horizon_errors.json", "3t"), "3M": ("horizon_errors.json", "3m"),
          "1T": ("horizon_errors_linmap_allsteps.json", "1tlt"), "1M": ("horizon_errors_linmap_allsteps.json", "1mlt")}
LAST = 200                                       # 200 steps of 0.02 s = 4.0 s
BLUE, ORANGE, GRAY, GRID = "#2a78d6", "#eb6834", "#555555", "#e1e0d9"
PAPER = Path(__file__).resolve().parent / "fig_architecture_e_paper.json"


def style(label):
    return dict(color=BLUE if label[0] == "3" else ORANGE, lw=1.3,
                ls={"T": "-", "M": (0, (4.2, 1.8))}[label[1]], zorder=5 if label[0] == "3" else 4)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def extract(data):
    out = {}
    for label, (name, key) in CURVES.items():
        path = Path(data) / H / name
        d = json.load(open(path))
        c = d["stages"]["stage2"][key]["subsets"]["selected"]["scorer"]["cube_pos_m"]
        assert d["steps"][:LAST] == list(range(1, LAST + 1)) and set(c["count"][:LAST]) == {d["episodes"]["selected"]}
        out[label] = {"time_s": d["time_s"][:LAST], "median_mm": [1e3 * v for v in c["median"][:LAST]],
                      "n": d["episodes"]["selected"], "source_file": H + name, "source_sha256": sha256(path)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="data folder of fetch.py")
    ap.add_argument("--out", type=Path, default=Path("fig_architecture_e.pdf"), help="output file (.pdf or .png)")
    ap.add_argument("--csv", type=Path, default=None, help="also write the curve values at 1 s and 4 s")
    args = ap.parse_args()
    curves = extract(args.data)

    if PAPER.exists():
        paper = {c["label"]: c for c in json.load(open(PAPER))["curves"]}
        worst = max(float(np.max(np.abs(np.array(c["median_mm"]) - np.array(paper[k]["median_mm"]))))
                    for k, c in curves.items())
        same_src = all(c["source_sha256"] == paper[k]["source_sha256"] for k, c in curves.items())
        same_t = all(c["time_s"] == paper[k]["time_s"] for k, c in curves.items())
        print(f"against the paper's plotted data: records equal {same_src}, times equal {same_t}, "
              f"largest difference {worst:.3g} mm -> {'EQUAL' if same_src and same_t and worst == 0 else 'DIFFERENT'}")

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.linewidth": 0.5, "axes.edgecolor": GRAY,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "lines.scale_dashes": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.3, 1.75))
    ax.set(xlim=(-0.05, 4.7), ylim=(1e-3, 1e1), yscale="log", xticks=(0, 1, 2, 3, 4))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.hlines(10.0 ** np.arange(-3, 2), 0, 4, color=GRID, lw=0.4, zorder=1)
    ends = sorted((np.log10(c["median_mm"][-1]), label) for label, c in curves.items())
    pos, gap = [], 0.28                                          # label positions (decades), at least `gap` apart
    for y, _ in ends:
        pos.append(max(y, pos[-1] + gap) if pos else y)
    for (y, label), yl in zip(ends, pos):
        ax.plot(curves[label]["time_s"], curves[label]["median_mm"], **style(label))
        ax.plot([4.02, 4.15], [10 ** y, 10 ** yl], color=GRAY, lw=0.4)
        ax.text(4.2, 10 ** yl, label, va="center", ha="left")
    ax.set_title("(e) Pick-and-place, cube", loc="left", pad=3)
    ax.set_xlabel("rollout time (s)")
    ax.set_ylabel("median position error (mm)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=300, metadata={"CreationDate": None} if args.out.suffix == ".pdf" else None)
    print(f"wrote {args.out}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["curve_label", "time_s", "median_mm", "n_episodes", "source_file"])
            for label, c in curves.items():
                for t in (1.0, 4.0):
                    i = c["time_s"].index(t)
                    w.writerow([label, t, f"{c['median_mm'][i]:.6g}", c["n"], c["source_file"]])
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
