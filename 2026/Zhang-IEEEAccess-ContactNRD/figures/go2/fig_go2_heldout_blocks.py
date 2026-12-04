#!/usr/bin/env python3
"""Redraw panel (b) of Fig. 4 (fig:go2) of the paper: held-out Chrono suite, stuck time of the base policy and of the
released fine-tuned policy (3T, role abl3tctl_s81) in each of the nine realistic blocks (cell x repeat), of 136 s planned.

    python fetch.py --group t1
    python figures/go2/fig_go2_heldout_blocks.py --data DATA [--out DIR]

Reads DATA/go2_sand_finetune/arch_ablation/heldout_suite/decision_ablq3t.json, compares the 54 plotted values (stuck
time, falls and power of both policies in nine blocks) with fig_go2_b_data.json (the values the paper figure
plotted) and writes fig_go2_heldout_blocks.pdf/.png to DIR (default DATA/figures/go2). Needs matplotlib.
Panels (a) (Blender render of the Chrono CRM showcase) and (c) (video frames) are images; see notes in the README.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CELLS = (("medium|flat", "Medium sand, flat"), ("medium|relief", "Medium sand, uneven"), ("firm|relief", "Firm sand, uneven"))
BLUE, BASE, GRAY, GRID = "#2a78d6", "#555555", "#555555", "#e1e0d9"


def blocks(dec):
    out = []
    for cell, name in CELLS:
        for r in range(3):
            b, f = dec["blocks"][f"r{r}|teacher|{cell}"], dec["blocks"][f"r{r}|abl3tctl_s81|{cell}"]
            out.append({"cell": name, "repeat": r + 1, "base_stuck_s": b["e1"], "finetuned_stuck_s": f["e1"],
                        "base_falls": b["fell"], "finetuned_falls": f["fell"], "base_power_w": b["power"],
                        "finetuned_power_w": f["power"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    dec = json.loads((a.data / "go2_sand_finetune/arch_ablation/heldout_suite/decision_ablq3t.json").read_text())
    bl, planned = blocks(dec), dec["planned_e1_s"]
    paper = json.loads((HERE / "fig_go2_b_data.json").read_text())
    n = same = 0
    for x, y in zip(bl, paper["blocks"]):
        for k in x:
            if k in ("cell", "repeat"):
                continue
            n += 1
            same += abs(x[k] - y[k]) <= 1e-9 * max(1.0, abs(y[k]))
    print(f"{same} of {n} plotted values equal the paper figure data; planned {planned} s (paper {paper['planned_s']})")

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    for i, b in enumerate(bl):
        g = [c for _, c in CELLS].index(b["cell"])
        y = g * 3.75 + (b["repeat"] - 1)
        ax.plot([b["finetuned_stuck_s"], b["base_stuck_s"]], [y, y], color="#b9b8b1", lw=0.8, zorder=1)
        ax.plot(b["base_stuck_s"], y, "o", ms=3.6, color=BASE, mec="white", mew=0.4, zorder=3)
        ax.plot(b["finetuned_stuck_s"], y, "o", ms=3.6, color=BLUE, mec="white", mew=0.4, zorder=3)
    for g, (_, c) in enumerate(CELLS):
        ax.text(-0.04, g * 3.75 + 1, c.replace(", ", ",\n"), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=7)
    ax.axvline(planned, color=GRAY, lw=0.5, ls=(0, (2, 2)))
    ax.text(planned - 2, -1.15, "planned time", ha="right", va="center", fontsize=6.5, color=GRAY)
    ax.set_xlim(0, 142); ax.set_ylim(3.75 * 2 + 2.6, -1.75)
    ax.set_yticks([]); ax.set_xticks([0, 40, 80, 120]); ax.set_xlabel("stuck time (s)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for xx, col, name in ((0, BLUE, "Fine-tuned"), (56, BASE, "Base")):
        ax.plot(xx + 2, -1.15, "o", ms=3.6, color=col, mec="white", mew=0.4, clip_on=False)
        ax.text(xx + 6, -1.15, name, va="center", fontsize=7)
    ax.set_title("Held-out Chrono suite, nine blocks", fontsize=7, loc="left")
    out = a.out or a.data / "figures/go2"
    out.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.18, top=0.88)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_go2_heldout_blocks.{ext}", dpi=300)
    print("wrote", out / "fig_go2_heldout_blocks.pdf")
    return 0 if same == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
