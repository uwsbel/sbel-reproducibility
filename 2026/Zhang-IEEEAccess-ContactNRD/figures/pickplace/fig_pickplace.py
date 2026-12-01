#!/usr/bin/env python3
"""Redraw Fig. fig:pickplace (camera student on the real SO101 arm) from the released records.

    python fetch.py --group fig-pickplace            # results.json + 4 episodes, 36.5 MB
    python figures/pickplace/fig_pickplace.py --data data --out out/      # whole figure (PDF and PNG)
    python figures/pickplace/fig_pickplace.py --data data --panel c       # panel (c) only: needs results.json only

(a) Six frames of one placed episode: the external image (top) and the wrist image (bottom) that the robot logs
    hold for each policy query (112 px; the student input is 224 px), with the time of the query.
(b) One frame of each failure type.
(c) Top view of the 50 stress-test trials in polar coordinates of the base axis (radius, angle; positive angles
    at the left): start position of the cube by outcome, plate (square), line from cube to plate.

Sources (HF dataset uwsbel/NeDM @ dcb873bc, folder so101_pick_place/): results/robot/results.json, key `episodes`,
group stress_tb10 (50 records, 2026-10-27), and robot/logs/<session>/<episode>/episode_live.npz (qry_thumbs, qry_t).
The frames were chosen by eye from contact sheets of all queries; SHOWN holds the choice. This is the paper's figure
script with the record paths taken from --data; it needs numpy, matplotlib and pillow. Fonts: the first one found of
FONTS (the paper used Nimbus Sans), so the redraw can differ from the paper PDF in the font only.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgb

P = "so101_pick_place/"
GROUP = "stress_tb10"
OUTCOME = {None: "placed", "grasp": "failed grasp", "no release / stop": "no release",
           "released off plate": "short release"}                # fail_class of results.json -> figure label
COUNTS = {"placed": 36, "no release": 6, "failed grasp": 5, "short release": 3}      # counts of the paper
# shown frames: panel, label, outcome of the episode, session, episode, index of the policy query
SHOWN = [
    ("a", "Start", "placed", "eval_20261027_145520", "ep_02", 0),
    ("a", "Reach", "placed", "eval_20261027_145520", "ep_02", 17),
    ("a", "Grasp", "placed", "eval_20261027_145520", "ep_02", 34),          # jaw closed on the cube
    ("a", "Carry", "placed", "eval_20261027_145520", "ep_02", 72),
    ("a", "Release", "placed", "eval_20261027_145520", "ep_02", 97),        # jaw opens above the plate
    ("a", "Retreat", "placed", "eval_20261027_145520", "ep_02", 131),       # last query
    ("b", "Failed grasp", "failed grasp", "eval_20261027_145520", "ep_05", 160),     # jaw closed short of the cube
    ("b", "No release", "no release", "eval_20261027_153943", "ep_04", 313),         # last query (time limit)
    ("b", "Short release", "short release", "eval_20261027_153045", "ep_04", 172),   # after the release
]


def load(data, frames=True):
    """The figure data from the released records (the paper kept the same arrays in figures/data/fig_pickplace.npz)."""
    trials = [e for e in json.loads((data / P / "results/robot/results.json").read_text())["episodes"]
              if e.get("group") == GROUP]
    outcome = [OUTCOME[e["fail_class"]] for e in trials]
    counts = {k: outcome.count(k) for k in COUNTS}
    if len(trials) != 50 or counts != COUNTS or any((e["place"] == 1) != (o == "placed") for e, o in zip(trials, outcome)):
        raise SystemExit(f"error: results.json gives {len(trials)} trials with {counts}; the paper has {COUNTS}")
    value = lambda key: np.array([e[key] for e in trials], dtype=np.float64)
    d = dict(trial_outcome=np.array(outcome), trial_cube_r_mm=value("cube_r_mm"), trial_cube_deg=value("cube_deg"),
             trial_plate_r_mm=value("plate_r_mm"), trial_plate_deg=value("plate_deg"))
    if frames:
        by_id = {(e["session"], e["ep"]): o for e, o in zip(trials, outcome)}
        images, times = [], []
        for panel, label, expect, session, ep, query in SHOWN:
            if by_id[(session, ep)] != expect:
                raise SystemExit(f"error: {session}/{ep} is '{by_id[(session, ep)]}' in results.json, not '{expect}'")
            with np.load(data / P / "robot/logs" / session / ep / "episode_live.npz", allow_pickle=False) as z:
                images.append(z["qry_thumbs"][query])            # [camera (external, wrist), 112, 112, RGB]
                times.append(float(z["qry_t"][query]))
        d.update(frames=np.stack(images), frame_panel=np.array([s[0] for s in SHOWN]),
                 frame_label=np.array([s[1] for s in SHOWN]), frame_time_s=np.array(times))
        for s, t in zip(SHOWN, times):
            print(f"({s[0]}) {s[1]:14s} {s[3]}/{s[4]} query {s[5]:3d}: {t:.1f} s")
    print("(c) outcomes:", {k: int((d["trial_outcome"] == k).sum()) for k in COUNTS})
    return d


WIDTH, HEIGHT = 3.5, 2.78                      # in; one column of the paper is 3.5 in
GRID, GRAY = "#e1e0d9", "#555555"
FONTS = ("Nimbus Sans", "TeX Gyre Heros", "FreeSans", "Arimo", "Liberation Sans", "DejaVu Sans")
# outcome: color, marker, marker size (pt); blue and orange are the paper colors
STYLE = {"placed": ("#2a78d6", "o", 2.9), "failed grasp": ("#eb6834", "X", 4.0),
         "no release": ("#7a2e8e", "^", 3.8), "short release": ("#008f7a", "D", 3.0)}
GUTTER, GAP, LINE = 0.19, 0.02, 0.125          # in: column of the row labels, space between frames, text line
SIZE = (WIDTH - GUTTER - 0.01 - 5 * GAP) / 6   # in: side of a frame, six frames in the width
SECTOR, RINGS, RAYS = (-50, 45), (150, 200, 250, 300), (-40, -20, 0, 20, 40)      # map grid: deg, mm, deg


def setup():
    # Helvetica-like family with TrueType outlines (the PDF backend cannot embed CFF outlines as Type 42)
    fonts = font_manager.fontManager
    fonts.ttflist = [f for f in fonts.ttflist if not font_manager.is_opentype_cff_font(f.fname)]
    font = next(n for n in FONTS if n in {f.name for f in fonts.ttflist})
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.family": [font], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.linewidth": 0.5, "axes.edgecolor": GRAY, "xtick.color": GRAY,
        "ytick.color": GRAY, "xtick.labelcolor": "black", "ytick.labelcolor": "black", "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2,
        "ytick.major.pad": 2, "lines.scale_dashes": False, "figure.facecolor": "white"})
    return font


def note(fig, x, y, text, **kw):
    """Text at a position in inches from the lower left corner of the figure."""
    fig.text(x / WIDTH, y / HEIGHT, text, **kw)


def strip(fig, d, panel, top):
    """Frames of one panel in columns: external image over wrist image, label above, time below.

    Returns the images and the lower edge of the panel (in)."""
    from PIL import Image
    images = []
    rows = [top - LINE - SIZE, top - LINE - 2 * SIZE - GAP]      # lower edge of the two rows, in
    for j, i in enumerate(np.flatnonzero(d["frame_panel"] == panel)):
        x = GUTTER + j * (SIZE + GAP)
        for camera, y in enumerate(rows):
            ax = fig.add_axes([x / WIDTH, y / HEIGHT, SIZE / WIDTH, SIZE / HEIGHT])
            big = Image.fromarray(d["frames"][i, camera]).resize((224, 224), Image.LANCZOS)
            images.append(ax.imshow(np.asarray(big), interpolation="none"))
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set(linewidth=0.4, color=GRAY)
        note(fig, x + SIZE / 2, top - LINE + 0.03, str(d["frame_label"][i]), ha="center", va="bottom")
        note(fig, x + SIZE / 2, rows[1] - 0.03, f"{d['frame_time_s'][i]:.1f} s", ha="center", va="top")
    for name, y in zip(("External", "Wrist"), rows):
        note(fig, GUTTER - 0.03, y + SIZE / 2, name, rotation=90, ha="right", va="center")
    note(fig, 0.01, top - LINE + 0.03, f"({panel})", fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    return images, rows[1] - LINE


def polar(r_mm, deg):
    """Top view with the base axis at the origin: forward is up, positive angles are at the left."""
    a = np.radians(deg)
    return -np.asarray(r_mm) * np.sin(a), np.asarray(r_mm) * np.cos(a)


def trial_map(fig, d, left, right, top, bottom):
    """Map of the trials below the text line at `top`; legend in the lower left corner of the panel."""
    lo, hi = SECTOR                                              # deg: right edge and left edge of the grid
    xlim = (polar(RINGS[-1], hi)[0] - 4, polar(RINGS[-1], lo)[0] + 4)
    ylim = (polar(RINGS[0], lo)[1] - 30, RINGS[-1] + 30)         # space for the labels below and above
    width = right - left - 0.08                                  # in: narrower than the panel, at its right
    height = width * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    ax = fig.add_axes([(right - width) / WIDTH, (top - LINE - height) / HEIGHT, width / WIDTH, height / HEIGHT])
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.set_axis_off()
    edge = np.linspace(lo, hi, 96)
    for r in RINGS:                                              # grid: rings, the radius below the right end
        ax.plot(*polar(np.full(edge.size, r), edge), color=GRID, lw=0.5, zorder=1)
        if r < RINGS[-1]:
            x, y = polar(r, lo)
            ax.text(x - 13, y - 6, f"{r} mm" if r == RINGS[0] else f"{r}", ha="left", va="top")
    for a in (lo, *RAYS, hi):                                    # rays, the angle above the last ring
        ax.plot(*polar(np.array([RINGS[0], RINGS[-1]]), a), color=GRID, lw=0.5, zorder=1)
        if a in RAYS:
            x, y = polar(RINGS[-1] + 7, a)
            ax.text(x, y, f"{a:+d}°".replace("-", "−").replace("+0", "0"), ha="center", va="bottom")

    cube = polar(d["trial_cube_r_mm"], d["trial_cube_deg"])
    plate = polar(d["trial_plate_r_mm"], d["trial_plate_deg"])
    for z, (name, (color, marker, size)) in enumerate(STYLE.items()):       # placed first, failures on top
        rows = d["trial_outcome"] == name
        tint = [1 - 0.32 * (1 - v) for v in to_rgb(color)] if name == "placed" else color     # no alpha in the PDF
        for i in np.flatnonzero(rows):
            ax.plot([cube[0][i], plate[0][i]], [cube[1][i], plate[1][i]], color=tint, lw=0.4, zorder=2 + 0.1 * z,
                    solid_capstyle="round")
        ax.plot(cube[0][rows], cube[1][rows], marker, ms=size, color=color, mec="white", mew=0.3, zorder=4 + 0.1 * z)
    plate_style = dict(marker="s", ms=3.2, mfc="white", mec=GRAY, mew=0.6)
    ax.plot(*plate, ls="none", zorder=3, **plate_style)

    # legend: the outcomes with their counts in one column, the plate at the right
    mark = lambda x, y, **kw: fig.add_artist(plt.Line2D([x / WIDTH], [y / HEIGHT], **kw))
    rows = [bottom + 0.06 + 0.112 * k for k in (3, 2, 1, 0)]     # in, the first row is the highest
    for y, (name, (color, marker, size)) in zip(rows, STYLE.items()):
        mark(left + 0.05, y, marker=marker, ms=size, color=color, mec="white", mew=0.3)
        note(fig, left + 0.12, y, f"{name.capitalize()} ({(d['trial_outcome'] == name).sum()})", ha="left",
             va="center_baseline")
    mark(left + 0.98, rows[2], **plate_style)
    note(fig, left + 1.05, rows[2], "Plate", ha="left", va="center_baseline")
    note(fig, left, top - LINE + 0.03, "(c)", fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    note(fig, left + 0.2, top - LINE + 0.03, "Cube start and plate, top view", ha="left", va="bottom")


def draw(d, out, panel_c_only):
    font = setup()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    # the layout of the paper: (a) on top, (b) below it in the first three columns, (c) at the right of (b)
    top = HEIGHT - 0.02 - LINE - 2 * SIZE - GAP - LINE - 0.07
    low = top - LINE - 2 * SIZE - GAP - LINE
    images = []
    if not panel_c_only:
        images, low_a = strip(fig, d, "a", HEIGHT - 0.02)
        more, low = strip(fig, d, "b", low_a - 0.07)
        images += more
    trial_map(fig, d, GUTTER + 3 * (SIZE + GAP) + 0.06, WIDTH - 0.01, top, low)
    out.mkdir(parents=True, exist_ok=True)
    name = "fig_pickplace_c" if panel_c_only else "fig_pickplace"
    kw = dict(bbox_inches="tight", pad_inches=0.02) if panel_c_only else {}
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None}, **kw)
    for image in images:                       # PDF: the 224 px images as they are; PNG: resampled to 300 dpi
        image.set_interpolation("lanczos")
    fig.savefig(out / f"{name}.png", dpi=300, **kw)
    print(f"wrote {out / name}.pdf and .png, font {font}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="data folder of fetch.py (holds so101_pick_place/)")
    parser.add_argument("--out", type=Path, default=Path("."), help="output folder (default: current folder)")
    parser.add_argument("--panel", choices=["all", "c"], default="all", help="'c': panel (c) only, from results.json")
    args = parser.parse_args()
    draw(load(args.data, frames=args.panel == "all"), args.out, args.panel == "c")
