#!/usr/bin/env python3
"""Fig. 2 (fig:architecture), panels (a)-(d): open-loop position error against rollout time, 3T / 3M / 1T / 1M.

Reads only the files that `python fetch.py --group t1` puts in the data folder:
  (a)-(c) contact_nrd/arch_ablation/{bouncing_ball,pool,so101_push_t}/horizon_errors.json
          models.<key>.pos_m.median (median over the test episodes at every model step) and the contact bands
          contacts_s.<pair> (min, median, max over the episodes of the start of a contact)
  (d)     contact_nrd/arch_rescore/pusht_g1/out/horizon_g1.npz
          <key>/pos_m per episode; median over the full-length nominal and difficult (task) episodes
The 3T curve is seed 61 (the 3T column of Table 2). Panels (e) and (f) (pick-and-place, Go2) are not drawn here.

    python figures/arch_justin/plot_fig2_ad.py --data data --out fig2_ad.pdf

Needs numpy and matplotlib. The drawing code is that of the paper's figure script (same panel size, colors,
line styles, axes and labels); the figure has a 2 x 2 layout in place of the paper's 2 x 3.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402

A = "contact_nrd/arch_ablation"
G1 = "contact_nrd/arch_rescore/pusht_g1/out/horizon_g1.npz"
LABELS = ["3T", "3M", "1T", "1M"]
PANELS = {
    "a": dict(ylim=(1e-5, 1e2), xticks=(0, 0.5, 1.0, 1.5),
              notes=[(0.115, 2.5e-5, "floor", "left"), (1.1, 2.5e-5, "wall", "center")]),
    "b": dict(ylim=(1e-5, 2e1), xticks=(0, 0.5, 1.0, 1.5, 2.0), rest=(0.59, 3e-4, "left")),
    "c": dict(ylim=(1e-5, 3e1), xticks=(0, 1, 2, 3, 4), notes=[(1.45, 2.5e-5, "median start", "left")],
              median_line=True, rest=(0, 2e-5, "left")),
    "d": dict(ylim=(1e-1, 1e3), xticks=(0, 2, 4, 6, 8, 10)),
}


# ------------------------------------------------------------------------------------------------------
# curves from the fetched records
# ------------------------------------------------------------------------------------------------------
def released(data, case, title, bands):
    d = json.load(open(Path(data) / A / case / "horizon_errors.json"))
    curves = []
    for label in LABELS:
        key = next(k for k in d["models"] if k.startswith(label.lower()) and not k.endswith("seed62"))
        med = d["models"][key]["pos_m"]["median"]
        assert set(d["models"][key]["shots_alive"]) == {d["shots"]}
        curves.append({"label": label, "time_s": (d["dt"] * np.arange(1, len(med) + 1)).tolist(),
                       "median_mm": [1e3 * v for v in med]})
    out = [{"t_min_s": d["contacts_s"][k]["min"], "t_median_s": d["contacts_s"][k]["median"],
            "t_max_s": d["contacts_s"][k]["max"]} for k in bands]
    return {"title": title, "curves": curves, "contact_bands": out}


def g1(data):
    curves = []
    with np.load(Path(data) / G1, allow_pickle=False) as z:
        fams = [str(f) for f in z["families"]]
        task = [fams.index("nominal"), fams.index("difficult")]
        for label in LABELS:
            k = f"{label.lower()}_seed61"
            rows = z[f"{k}/full"].astype(bool) & np.isin(z[f"{k}/family"], task)
            med = np.median(z[f"{k}/pos_m"][rows], axis=0)
            assert np.isfinite(med).all()
            curves.append({"label": label, "time_s": z["horizons_s"].tolist(), "median_mm": (1e3 * med).tolist()})
    return {"title": "(d) G1 walking, root", "curves": curves, "contact_bands": []}


def panels(data):
    return {"a": released(data, "bouncing_ball", "(a) Bouncing ball", ["pair0", "pair1"]),
            "b": released(data, "pool", "(b) Pool, ball B", ["pair0"]),
            "c": released(data, "so101_push_t", "(c) Push-T, T block", ["pair0"]),
            "d": g1(data)}


# ------------------------------------------------------------------------------------------------------
# drawing (the paper's figure code)
# ------------------------------------------------------------------------------------------------------
BLUE, ORANGE = "#2a78d6", "#eb6834"            # three networks, one network
GRID, BAND, GRAY = "#e1e0d9", "#e7e6e2", "#555555"
FONTS = ("Nimbus Sans", "TeX Gyre Heros", "FreeSans", "Arimo", "Liberation Sans", "DejaVu Sans")
ZONE, PAD, LEAD, GAP = 24.0, 2.0, 8.0, 7.6     # pt: label column, space left of time 0, leader, label pitch
LEGEND = [("3T", "3T: three networks, Transformer"), ("3M", "3M: three networks, MLP"),
          ("1T", "1T: one network, Transformer"), ("1M", "1M: one network, MLP"),
          (None, "start of a contact, range over episodes")]


def style(label):
    dashes = {"T": "-", "M": (0, (4.2, 1.8))}[label[1]]
    return dict(color=BLUE if label[0] == "3" else ORANGE, lw=1.3, ls=dashes, zorder=5 if label[0] == "3" else 4)


def spread(targets, gap, low, high):
    """Positions in the order of the targets, at least `gap` apart, with the least squared shift."""
    order = np.argsort(targets)
    steps = gap * np.arange(len(order))
    blocks = []
    for v in np.asarray(targets, float)[order] - steps:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m1, n1), (m2, n2) = blocks[-2:]
            blocks[-2:] = [[(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2]]
    fit = np.concatenate([[m] * n for m, n in blocks])
    out = np.empty(len(order))
    out[order] = np.clip(fit, low, high - steps[-1]) + steps
    return out


def draw_panel(ax, panel, w_pt, h_pt, ylim, xticks, notes=(), median_line=False, rest=None):
    curves = {c["label"]: c for c in panel["curves"]}
    t_end = max(c["time_s"][-1] for c in curves.values())
    per_s = (w_pt - ZONE - PAD) / t_end
    x0, y0, y1 = -PAD / per_s, *ylim
    ax.set(xlim=(x0, t_end + ZONE / per_s), ylim=ylim, yscale="log", xticks=xticks)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.patch.set_visible(False)
    ax.spines["bottom"].set_bounds(x0, t_end)
    ax.set_title(panel["title"], loc="left", pad=3)
    decades = 10.0 ** np.arange(np.ceil(np.log10(y0)), np.floor(np.log10(y1)) + 1)
    ax.hlines(decades, x0, t_end, color=GRID, lw=0.4, zorder=1, clip_on=False)
    for b in panel["contact_bands"]:
        ax.fill_betweenx(ylim, b["t_min_s"], b["t_max_s"], color=BAND, lw=0, zorder=0)
        ax.hlines(decades, b["t_min_s"], b["t_max_s"], color="white", lw=0.4, zorder=1.1)
        if median_line or (b["t_max_s"] - b["t_min_s"]) * per_s < 2:
            ax.vlines(b["t_median_s"], y0, y1, color="#9c9b94", lw=0.5, zorder=1.2)
    for label, c in curves.items():
        t, y = np.array(c["time_s"]), np.array(c["median_mm"])
        ax.plot(t[y > 0], y[y > 0], **style(label))
    ends = {label: c["median_mm"][-1] for label, c in curves.items() if c["median_mm"][-1] <= y1}
    target = [h_pt * np.log(v / y0) / np.log(y1 / y0) for v in ends.values()]
    xa = lambda pt: 1 - (ZONE - pt) / w_pt  # noqa: E731
    for label, a, b in zip(ends, target, spread(target, GAP, GAP / 2, h_pt - GAP / 2)):
        ax.plot([xa(1.5), xa(LEAD)], [a / h_pt, b / h_pt], transform=ax.transAxes, color=GRAY, lw=0.4,
                clip_on=False, zorder=6)
        ax.text(xa(LEAD + 1.5), b / h_pt, label, transform=ax.transAxes, ha="left", va="center")
    for t, y, text, ha in notes:
        white = not any(b["t_min_s"] < t < b["t_max_s"] for b in panel["contact_bands"])
        ax.text(t, y, text, ha=ha, va="center", color="#333333", zorder=2,
                bbox=dict(color="white", lw=0, pad=0.8) if white else None)
    if rest:
        t, y, ha = rest
        t_rest = panel["contact_bands"][0]["t_min_s"]
        ax.plot([0, t_rest], [0.8 / h_pt] * 2, transform=ax.get_xaxis_transform(), color="#333333", lw=1.6,
                zorder=3)
        ax.text(t, y, "at rest", ha=ha, va="center", color="#333333", zorder=2)
        if t > t_rest:
            ax.plot([t_rest / 2, t - 1.5 / per_s], [3 / h_pt, np.log(y / y0) / np.log(y1 / y0)],
                    transform=ax.get_xaxis_transform(), color=GRAY, lw=0.4, zorder=6)


def _cff(fname):
    with open(fname, "rb") as f:
        return f.read(4) == b"OTTO"


def draw(pan, out):
    fonts = font_manager.fontManager                 # TrueType outlines only (CFF fonts do not embed as Type 42)
    fonts.ttflist = [f for f in fonts.ttflist if not _cff(f.fname)]
    font = next(name for name in FONTS if name in {f.name for f in fonts.ttflist})
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.family": [font], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5,
        "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": "black",
        "ytick.labelcolor": "black", "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "lines.scale_dashes": False,
        "lines.solid_capstyle": "butt", "lines.solid_joinstyle": "round", "lines.dash_joinstyle": "round",
        "figure.facecolor": "white"})
    left, bottom, w, h, gap_x, gap_y, top = 0.41, 0.30, 1.952, 1.45, 0.355, 0.39, 0.62     # in
    width, height = left + 2 * w + gap_x + 0.03, bottom + 2 * h + gap_y + top
    fig = plt.figure(figsize=(width, height))
    for i, name in enumerate("abcd"):
        row, col = divmod(i, 2)
        ax = fig.add_axes([(left + col * (w + gap_x)) / width, (bottom + (1 - row) * (h + gap_y)) / height,
                           w / width, h / height])
        draw_panel(ax, pan[name], 72 * w, 72 * h, **PANELS[name])
        if col == 0:
            ax.set_ylabel("median position error (mm)", labelpad=2)
        if row == 1:
            ax.set_xlabel("rollout time (s)", labelpad=2, x=(72 * w - ZONE) / 2 / (72 * w))
    handles = [Patch(color=BAND, lw=0) if k is None else Line2D([], [], **style(k)) for k, _ in LEGEND]
    fig.legend(handles, [text for _, text in LEGEND], ncol=2, loc="upper left",
               bbox_to_anchor=(left / width, 1 - 0.04 / height), frameon=False, borderpad=0, borderaxespad=0,
               handlelength=16.2 / 7, handletextpad=0.6, columnspacing=2.6, labelspacing=0.4)
    out = Path(out)
    fig.savefig(out, metadata={"CreationDate": None} if out.suffix == ".pdf" else None, dpi=300)
    print(f"wrote {out} ({width:.2f} x {height:.2f} in, font {font})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data folder of fetch.py")
    ap.add_argument("--out", default="fig2_ad.pdf", help="output file (.pdf or .png)")
    ap.add_argument("--curves-json", help="also write the plotted curves to this JSON file")
    args = ap.parse_args()
    pan = panels(args.data)
    if args.curves_json:
        Path(args.curves_json).write_text(json.dumps(pan, separators=(",", ":")))
    draw(pan, args.out)


if __name__ == "__main__":
    main()
