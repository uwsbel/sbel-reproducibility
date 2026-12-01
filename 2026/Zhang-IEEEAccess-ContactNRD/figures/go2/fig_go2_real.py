#!/usr/bin/env python3
"""Redraw Fig. 5 (fig:go2-real) of the paper: real Go2 on sand, 2026-11-24.

    python fetch.py --group t1
    python figures/go2/fig_go2_real.py --data DATA [--out DIR]

Reads DATA/go2_sand_finetune/robot_20261124/processed/ (summary.json and the five <policy>_timeseries.csv, the
outputs of go2_real_lateral.py) and writes fig_go2_real.pdf and .png to DIR (default DATA/figures/go2).
The drawing code is that of robot_20261124/fig_go2_real.py of the release (the script that drew the paper figure).
Needs numpy and matplotlib (the paper figure used matplotlib 3.11.2; other versions move tick labels slightly).
(a) Lateral displacement in three left holds of each policy; (b) time to cross 10-80 cm: circles scored holds,
hollow squares holds with a commanded stop, bars the interval when a band end fell in a tracker gap, ticks medians.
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

PROC = OUT = None

ORDER = [("base", "Base"), ("1m", "1M"), ("1t", "1T"), ("3m", "3M"), ("3t", "3T")]
BLUE, ORANGE, BASE = "#2a78d6", "#eb6834", "#555555"          # paper colors: three networks, one network
GRID, BAND, GRAY = "#e1e0d9", "#e7e6e2", "#555555"
FONTS = ("Nimbus Sans", "TeX Gyre Heros", "FreeSans", "Arimo", "Liberation Sans", "DejaVu Sans")
WIN = (-1.0, 15.5)                 # s, window of a hold around its start


def style(label):
    if label == "Base":
        return dict(color=BASE, ls="-")
    return dict(color=BLUE if label[0] == "3" else ORANGE, ls="-" if label[1] == "T" else (0, (4.2, 1.8)))


def read_series(pol):
    rows = list(csv.DictReader(open(PROC / f"{pol}_timeseries.csv")))
    f = lambda c: np.array([float(r[c]) for r in rows])
    return {c: f(c) for c in ("t_s", "y_lateral_cm", "y_filled_cm", "valid", "filled", "v_lateral_1s_cms")}


def setup():
    fonts = font_manager.fontManager
    fonts.ttflist = [f for f in fonts.ttflist if not font_manager.is_opentype_cff_font(f.fname)]
    font = next(n for n in FONTS if n in {f.name for f in fonts.ttflist})
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.family": [font], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.linewidth": 0.5, "axes.edgecolor": GRAY, "xtick.color": GRAY,
        "ytick.color": GRAY, "xtick.labelcolor": "black", "ytick.labelcolor": "black", "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2,
        "ytick.major.pad": 2, "lines.scale_dashes": False, "figure.facecolor": "white"})


def draw_hold(ax, s, t0, t1, st):
    t, ok, fl = s["t_s"], s["valid"] > 0, s["filled"] > 0
    t1 = t0 + WIN[1] if t1 is None else min(t1 + 1.0, t0 + WIN[1])       # this hold only
    m = (t >= t0 + WIN[0]) & (t <= t1)
    tt = t[m] - t0
    for yy in (10, 80):
        ax.axhline(yy, color="#a9a8a1", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.plot(tt, np.where(ok[m], s["y_lateral_cm"][m], np.nan), lw=0.9, zorder=3, **st)
    fl_m = fl[m]                                                          # filled gaps, joined to both sides
    join = fl_m | np.r_[fl_m[1:], False] | np.r_[False, fl_m[:-1]]
    ax.plot(tt, np.where(join, s["y_filled_cm"][m], np.nan), color=st["color"], lw=0.9, alpha=0.35, zorder=2)
    ax.set_xlim(*WIN)
    ax.set_ylim(-45, 140)
    ax.set_yticks([0, 100])
    ax.set_xticks([0, 5, 10, 15])
    ax.spines[["top", "right"]].set_visible(False)


def fig_shown(summ):
    W, H = 6.99, 3.2
    fig = plt.figure(figsize=(W, H))
    x0, y0, wa, ha, gx, gy = 0.55, 0.38, 1.38, 0.47, 0.1, 0.07
    first = None
    for k, (pol, lab) in enumerate(ORDER):
        s = read_series(pol)
        st = style(lab)
        sel = summ[lab]["shown3"]
        for j, (h, stop, t0, t1) in enumerate(zip(sel["holds"], sel["stop_test"], sel["t_start_s"], sel["t_end_s"])):
            ax = fig.add_axes([(x0 + j * (wa + gx)) / W, (y0 + (4 - k) * (ha + gy)) / H, wa / W, ha / H])
            first = first or ax
            draw_hold(ax, s, t0, t1, st)
            ax.text(WIN[1] - 0.3, 118, f"hold {h}", ha="right", va="center", fontsize=5.8, color=GRAY)
            if stop:
                ax.text(1.2, -40, "commanded stop", ha="left", va="bottom", fontsize=5.8, color=GRAY)
            if j == 0:
                ax.text(-0.6, 118, lab, ha="left", va="center", fontsize=7.5, fontweight="bold",
                        bbox=dict(color="white", lw=0, pad=0.6), zorder=6)
            else:
                ax.tick_params(labelleft=False)
            if k < 4:
                ax.tick_params(labelbottom=False)
            if k == 4 and j == 1:
                ax.set_xlabel("Time from the start of the hold (s)")
            if k == 2 and j == 0:
                ax.set_ylabel("Lateral displacement (cm)")
                ax.yaxis.set_label_coords(-0.25, 0.5)
    first.text(-0.36, 1.1, "(a)", transform=first.transAxes, fontweight="bold", va="bottom")
    # (b) crossing times of the same holds: circles scored, hollow squares commanded stop (not in the median)
    xb, wb = 5.62, 1.3
    ax = fig.add_axes([xb / W, y0 / H, wb / W, (5 * ha + 4 * gy) / H])
    for i, (pol, lab) in enumerate(ORDER):
        sel = summ[lab]["shown3"]
        st = style(lab)
        for j, (stop, tf, bd) in enumerate(zip(sel["stop_test"], sel["time_fill_s"], sel["bounds_s"])):
            xj = i + (j - 1) * 0.16
            if bd is not None and bd[1] - bd[0] > 0.1:
                ax.plot([xj, xj], bd, color=st["color"], lw=0.7, zorder=3, alpha=0.6, solid_capstyle="round")
            if stop:
                ax.plot(xj, tf, "s", ms=3.4, mfc="white", mec=st["color"], mew=0.8, zorder=4)
            else:
                ax.plot(xj, tf, "o", ms=3.3, color=st["color"], mec="white", mew=0.4, zorder=4)
        m = sel["median_fill_s"]
        ax.plot([i - 0.34, i + 0.34], [m, m], color="black", lw=0.8, zorder=2)
    ax.set_xticks(range(5), [lab for _, lab in ORDER])
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Time to cross 10–80 cm (s)")
    ax.yaxis.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.45, 1.0 + 0.1 * ha / (5 * ha + 4 * gy), "(b)", transform=ax.transAxes, fontweight="bold",
            va="bottom")
    fig.savefig(OUT / "fig_go2_real.pdf")
    fig.savefig(OUT / "fig_go2_real.png", dpi=300)
    print("wrote", OUT / "fig_go2_real.pdf")



def main():
    global PROC, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    PROC = a.data / "go2_sand_finetune/robot_20261124/processed"
    OUT = a.out or a.data / "figures/go2"
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    fig_shown(json.load(open(PROC / "summary.json"))["policies"])


if __name__ == "__main__":
    main()
