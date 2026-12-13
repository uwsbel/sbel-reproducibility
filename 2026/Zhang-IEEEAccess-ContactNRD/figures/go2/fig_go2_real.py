#!/usr/bin/env python3
"""Redraw Fig. 5 (fig:go2-real) of the paper: real Go2 on sand, test of 2026-12-11.

    python fetch.py --group t1
    python figures/go2/fig_go2_real.py --data DATA [--out DIR]

Reads DATA/go2_sand_finetune/robot_20261211/processed/ (summary.json, traverses.csv and the five
<policy>_timeseries.csv, the outputs of go2_real_traverse.py) and writes fig_go2_real.pdf and .png to DIR (default
DATA/figures/go2). The drawing code is that of robot_20261211/fig_go2_real.py of the release (the script that drew
the paper figure). Needs numpy and matplotlib (the paper figure used matplotlib 3.10.9; other versions move tick
labels slightly).
(a) Lateral displacement of each run (as recorded, no moving average) against the time from the start of its
    first crossing (its pass through 20 cm); one row per policy in run order; every frame from 2 s before this
    start to 0.5 s after the end of the fifth crossing, which is before the robot stops or turns at the far end of
    the track. Dashed gray lines: the 20-140 cm band.
(b) Time to cross the band in each of the five scored traverses: filled circles toward +y (robot's left), hollow
    circles toward -y, sorted by time; ticks: medians per direction; dashed line: the time at the commanded
    0.5 m/s.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ORDER = [("base", "Base"), ("1m", "1M"), ("1t", "1T"), ("3m", "3M"), ("3t", "3T")]
BLUE, ORANGE, BASE = "#2a78d6", "#eb6834", "#555555"          # paper colors: three networks, one network
GRID, GRAY, BANDLINE = "#e1e0d9", "#555555", "#a9a8a1"
FONTS = ("Nimbus Sans", "TeX Gyre Heros", "FreeSans", "Arimo", "Liberation Sans", "DejaVu Sans")
XLIM = (-2.0, 52.0)                # s, from the start of the first crossing


def style(label):
    if label == "Base":
        return dict(color=BASE, ls="-")
    return dict(color=BLUE if label[0] == "3" else ORANGE, ls="-" if label[1] == "T" else (0, (4.2, 1.8)))


def setup():
    fonts = font_manager.fontManager
    fonts.ttflist = [f for f in fonts.ttflist if not font_manager.is_opentype_cff_font(f.fname)]
    font = next(n for n in FONTS if n in {f.name for f in fonts.ttflist})
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.family": [font], "font.size": 7, "mathtext.fontset": "custom",
        **{f"mathtext.{k}": font for k in ("rm", "sf", "tt", "cal")},
        "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold", "axes.labelsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.linewidth": 0.5, "axes.edgecolor": GRAY, "xtick.color": GRAY,
        "ytick.color": GRAY, "xtick.labelcolor": "black", "ytick.labelcolor": "black", "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2,
        "ytick.major.pad": 2, "lines.scale_dashes": False, "figure.facecolor": "white"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    PROC = a.data / "go2_sand_finetune" / "robot_20261211" / "processed"
    OUT = a.out or a.data / "figures" / "go2"
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.load(open(PROC / "summary.json"))
    lo, hi = res["band_cm"]
    key = "time_%d_%d_s" % (lo, hi)
    rows = list(csv.DictReader(open(PROC / "traverses.csv")))
    W, H = 6.99, 3.05
    fig = plt.figure(figsize=(W, H))
    x0, y0, wa, ha, gy = 0.55, 0.38, 4.25, 0.445, 0.065
    # ------------------------------------------------------------------ (a) the five scored traverses
    for k, (pol, lab) in enumerate(ORDER):
        ax = fig.add_axes([x0 / W, (y0 + (4 - k) * (ha + gy)) / H, wa / W, ha / H])
        ts = list(csv.DictReader(open(PROC / f"{pol}_timeseries.csv")))
        t = np.array([float(r["t_s"]) for r in ts])
        y = np.array([float(r["y_lateral_cm"]) for r in ts])
        tr = [r for r in rows if r["policy"] == lab]
        t0, t1 = float(tr[0]["t_start_s"]), float(tr[-1]["t_end_s"])
        m = (t >= t0 + XLIM[0]) & (t <= t1 + 0.5)
        for yy in (lo, hi):
            ax.axhline(yy, color=BANDLINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.plot(t[m] - t0, y[m], lw=0.9, zorder=3, **style(lab))
        ax.set_xlim(*XLIM)
        ax.set_ylim(-30, 215)
        ax.set_yticks([lo, hi])
        ax.set_xticks(range(0, 51, 10))
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(XLIM[0] + 0.5, 188, lab, ha="left", va="center", fontsize=7.5, fontweight="bold")
        if k < 4:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time from the start of the first crossing (s)")
        if k == 2:
            ax.set_ylabel("Lateral displacement toward $+y$ (cm)")
            ax.yaxis.set_label_coords(-0.075, 0.5)
        if k == 0:
            ax.text(-0.118, 1.06, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    # ------------------------------------------------------------------ (b) crossing times of the scored traverses
    xb, wb = 5.45, 1.47
    ax = fig.add_axes([xb / W, y0 / H, wb / W, (5 * ha + 4 * gy) / H])
    tc = res["time_at_command_s"]
    ax.axhline(tc, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(4.66, tc - 0.14, "at 0.5 m/s", ha="right", va="top", fontsize=6.5, color=GRAY)
    for i, (pol, lab) in enumerate(ORDER):
        st = style(lab)
        for sgn, dx in (("+y", -0.2), ("-y", 0.2)):
            v = sorted(float(r[key]) for r in rows if r["policy"] == lab and r["direction"] == sgn)
            off = (np.arange(len(v)) - (len(v) - 1) / 2) * (0.09 if sgn == "+y" else 0.20)
            md = float(np.median(v))
            ax.plot([i + dx - 0.2, i + dx + 0.2], [md, md], color="black", lw=0.8, zorder=5)
            if sgn == "+y":
                ax.plot(i + dx + off, v, "o", ms=3.3, color=st["color"], mec="white", mew=0.4, zorder=4, ls="none")
            else:
                ax.plot(i + dx + off, v, "o", ms=2.9, mfc="white", mec=st["color"], mew=0.8, zorder=4, ls="none")
    ax.plot(-0.3, 8.4, "o", ms=3.3, color=GRAY, mec="white", mew=0.4)
    ax.text(-0.12, 8.4, "to $+y$ (left)", va="center", fontsize=6.5)
    ax.plot(2.5, 8.4, "o", ms=2.9, mfc="white", mec=GRAY, mew=0.8)
    ax.text(2.68, 8.4, "to $-y$", va="center", fontsize=6.5)
    ax.set_xticks(range(5), [lab for _, lab in ORDER])
    ax.set_xlim(-0.6, 4.7)
    ax.set_ylim(0, 8.8)
    ax.set_yticks(range(0, 9, 2))
    ax.set_ylabel(f"Time to cross {lo:.0f}\u2013{hi:.0f} cm (s)")
    ax.yaxis.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.33, 1.0 + 0.06 * ha / (5 * ha + 4 * gy), "(b)", transform=ax.transAxes, fontweight="bold",
            va="bottom")
    fig.savefig(OUT / "fig_go2_real.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "fig_go2_real.png", dpi=300)


if __name__ == "__main__":
    main()
