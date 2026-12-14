"""
One figure: does route shape matter for bunching, across all CTA routes?

    python -m analysis.context.route_shape_figure           ->  figures/diagnostics/route_shape_vs_bunching.png
    python -m analysis.context.route_shape_figure --slide   ->  figures/diagnostics/route_shape_vs_bunching_slide.png
                                              (bigger type, no title or footnote)

Panels 1-2: end-of-trip bunching against the two things that explain it (route
length, service frequency). Panel 3: what's left after removing length and
frequency, against shape (round-trip compactness). Flat = shape adds nothing.
"""
import sys
from pathlib import Path

import matplotlib


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, INK, INK2, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SLIDE = "--slide" in sys.argv
Z = 1.65 if SLIDE else 1.0                     # type scale
plt.rcParams.update({"font.family": "Arial", "font.size": 12 * Z, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})

path("figures_diagnostics").mkdir(parents=True, exist_ok=True)
d = pd.read_csv(path("data") / "derived/geometry/route_shapes.csv", dtype={"rt": str})
d.loc[d.n_patterns == 1, "compactness"] = np.nan
d = d[d.headways >= 2000].dropna(subset=["compactness", "bunched_end"]).copy()
d["y"] = d.bunched_end * 100

# Residual after length and frequency (linear fit).
A = np.c_[np.ones(len(d)), d.length_mi, d.median_headway]
d["resid"] = d.y - A @ np.linalg.lstsq(A, d.y, rcond=None)[0]


def r_squared(X, y):
    X = np.c_[np.ones(len(y)), X]
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()


# The paper's "length and frequency explained 76%" uses frequency = 1 / usual gap (buses per minute).
fit = pd.DataFrame([
    dict(model="length + frequency (1 / median headway)", routes=len(d),
         r_squared=r_squared(np.c_[d.length_mi, 1 / d.median_headway], d.y)),
    dict(model="length + median headway (as plotted)", routes=len(d),
         r_squared=r_squared(np.c_[d.length_mi, d.median_headway], d.y))])
fit.to_csv(path("results") / "route_shape_fit.csv", index=False)
print(fit.round(4).to_string(index=False))

SHOW = {"79": "79", "171": "171", "172": "172", "9": "9 Ashland", "3": "3 King Dr", "24": "24"}
if SLIDE:                                     # big type: label only route 79
    SHOW = {"79": "79"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.9) if SLIDE else (15, 5.4))
panels = [("length_mi", "y", "Route length (miles)", "Bunched at end of trip"),
          ("median_headway", "y", "Usual gap between buses (min)", None),
          ("compactness", "resid", "Round-trip compactness (0 = line, 1 = circle)",
           "Left over after length\nand frequency (points)")]
if SLIDE:
    panels[2] = ("compactness", "resid", "Compactness (0 = line, 1 = circle)", "Left over (points)")
for ax, (x, y, xl, yl) in zip(axes, panels):
    ax.scatter(d[x], d[y], s=26 * Z, color=INK2, alpha=0.35, edgecolor="none")
    s = d[d.rt.isin(SHOW)]
    ax.scatter(s[x], s[y], s=46 * Z, color=BLUE, edgecolor=SURF, linewidth=1.2, zorder=3)
    for _, r in s.iterrows():
        ax.annotate(SHOW[r.rt], (r[x], r[y]), xytext=(6, 4), textcoords="offset points",
                    fontsize=11 * Z, color=INK, zorder=4)
    ax.set_xlabel(xl)
    if yl:
        ax.set_ylabel(yl)
    if y == "y":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100, decimals=0))
axes[2].axhline(0, color=INK2, lw=1)
axes[0].set_title("Longer routes bunch more", loc="left", fontsize=13 * Z, color=INK)
axes[1].set_title("More frequent routes bunch more", loc="left", fontsize=13 * Z, color=INK)
axes[2].set_title("Shape adds nothing once those are known", loc="left", fontsize=13 * Z, color=INK)
if SLIDE:
    axes[2].set_title("Shape adds nothing more", loc="left", fontsize=13 * Z, color=INK)
    fig.tight_layout()
    fig.savefig(path("figures_diagnostics") / "route_shape_vs_bunching_slide.png", dpi=200)
else:
    fig.suptitle("Across all CTA bus routes, bunching follows length and frequency, not shape",
                 x=0.01, ha="left", fontsize=16, color=INK)
    fig.text(0.01, 0.01, "118 routes, weekdays 6 am-8 pm, Sep 2026. Bunched = gap under 1/3 of the usual gap, "
             "last quarter of each trip. Each dot is a route.", color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path("figures_diagnostics") / "route_shape_vs_bunching.png", dpi=200)
print("ok")
