"""
Scatter plot of the integrality gap closed by RI (x) against ST2 (y), one point per instance of the main
random test set (50 instances, n in {40, 60}), with the diagonal y = x. A point above the diagonal is an
instance on which the spanning-tree inequalities with |F| <= 2 close more of the gap than the
running-intersection inequalities.

Data: rand_results/gap_large/rand*.json, fields runs.RI.gap_closed and runs.ST2.gap_closed
(percentages, the same numbers as Table 1 of the article).

  python plot_gap_scatter.py --out figures/gap_scatter_ri_st2.pdf
  python plot_gap_scatter.py --out C:/tmp/gap.pdf --png      # also writes C:/tmp/gap.png (preview)
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "rand_results/gap_large"
# Colours: first two slots of a colour-blind-safe categorical palette; each n also has its own marker,
# so the figure stays readable in black and white.
STYLE = {40: dict(color="#257de0", marker="o", size=22),
         60: dict(color="#f47230", marker="^", size=28)}


def load_points(data_dir=DATA_DIR):
    """
    Read the gap closed by RI and by ST2 on every instance of the main test set.

    Example: load_points()[0] -> {'instance': 'rand40.1250.0', 'n': 40, 'm': 1250,
                                  'RI': 73.60..., 'ST2': 82.53...}
      instance  name of the instance (rand<n>.<m>.<rep>)
      n, m      number of vertices and of hyperedges
      RI, ST2   percentage of the integrality gap of SL closed by RI and by ST2

    Returns the list of these dictionaries, sorted by file name (50 for the main test set).
    """
    points = []
    for path in sorted(glob.glob(os.path.join(data_dir, "rand*.json"))):
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        points.append(dict(instance=d["instance"], n=d["n"], m=d["m"],
                           RI=d["runs"]["RI"]["gap_closed"], ST2=d["runs"]["ST2"]["gap_closed"]))
    return points


def plot(points, out, lo=50.0, hi=95.0, png=False):
    """
    Draw the scatter plot and save it to `out` (PDF, or any format matplotlib infers from the suffix).

    Example: plot(load_points(), "gap_scatter_ri_st2.pdf")
      points  output of load_points()
      out     output file; its folder is created if needed
      lo, hi  common range of both axes, in percent (50 and 95 contain all 50 points), so that the
              diagonal y = x is drawn at 45 degrees
      png     if True, also save a PNG preview next to `out` (same name, suffix .png)

    Returns the number of points above the diagonal (50 on the main test set).
    """
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                         "xtick.color": "#444444", "ytick.color": "#444444",
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(hi - 0.5, hi - 6.5, r"$y=x$", color="#666666", ha="right", va="top", fontsize=8)
    for n in sorted(STYLE):
        sel = [p for p in points if p["n"] == n]
        st = STYLE[n]
        ax.scatter([p["RI"] for p in sel], [p["ST2"] for p in sel], s=st["size"], marker=st["marker"],
                   color=st["color"], edgecolors="white", linewidths=0.6, zorder=3,
                   label=rf"$n={n}$ ({len(sel)} instances)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Gap closed by RI (%)")
    ax.set_ylabel(r"Gap closed by ST$_2$ (%)")
    ax.grid(color="#e7e7e7", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    if png:
        fig.savefig(os.path.splitext(out)[0] + ".png", dpi=200)
    plt.close(fig)
    return sum(p["ST2"] > p["RI"] for p in points)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA_DIR, help="folder with the rand*.json files of the gap experiment")
    ap.add_argument("--out", default="figures/gap_scatter_ri_st2.pdf", help="output file (PDF recommended)")
    ap.add_argument("--png", action="store_true", help="also write a PNG preview")
    args = ap.parse_args()
    pts = load_points(args.data)
    above = plot(pts, args.out, png=args.png)
    print(f"{len(pts)} instances, {above} above the diagonal; "
          f"ST2 - RI from {min(p['ST2'] - p['RI'] for p in pts):.1f} to {max(p['ST2'] - p['RI'] for p in pts):.1f} "
          f"points; written {args.out}")
