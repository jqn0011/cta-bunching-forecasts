"""
How the forecasts and the scores work, for the report.

    python -m analysis.outputs.explainer_figure   ->  figures/paper/forecast_explainer.png

(a) an analog forecast on toy points (illustration, not data)
(b) CTA's predicted gap made into a probability, with the real fitted errors (results/cta_dressing.json)
(c) what Brier charges, (d) what ignorance charges: exact formulas, with the report's worked cases

Colors follow the report's one-meaning-per-color rule (analysis/report_figures.py): navy = the
analogs (the 100-nearest outline), orange = CTA's prediction; outcomes are ink (bunched) and gray (not
bunched); the one accent (the current moment, the 2-min line, the 1% case) is the deck's red.
Dec 11: was dark blue for bunched and for CTA's curve; y-label in (a) now names the input.
"""
import json
from pathlib import Path

import matplotlib

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, FIG = path("results"), path("figures_paper")
NAVY, ORANGE, GRAY, LIGHT, RED, INK = "#163f7a", "#c8711a", "#8a8f98", "#c9ccd1", "#c62828", "#222222"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False})

fig, axs = plt.subplots(2, 2, figsize=(8.8, 7.6))   # prints at 6.5 in (0.74x): 11 pt -> 8 pt
(a, b), (c, d) = axs
NOTE = 9.5
BOX = dict(fc="white", ec=LIGHT, boxstyle="round,pad=0.35")

# ---------------------------------------------------------------- (a) analogs, toy points
rng = np.random.default_rng(7)
n = 900
gap = rng.gamma(3.0, 2.2, n)                       # gap to the bus ahead (min)
trail = rng.normal(0, 1, n)                        # how much it fell behind at its last 3 stops
p_true = 1 / (1 + np.exp(1.1 * (gap - 3.2) - 0.8 * trail))
bunched = rng.random(n) < p_true
now = np.array([4.0, 0.4])            # chosen so 40 of the 100 bunched, matching the report's example
scale = np.array([1.0, 1.4])                       # standardized distance, as the model does
dist = np.hypot(*((np.c_[gap, trail] - now) / scale).T)
near = np.argsort(dist)[:100]
k = int(bunched[near].sum())
r = dist[near].max()
a.scatter(gap[~bunched], trail[~bunched], s=7, color=LIGHT, zorder=1)
a.scatter(gap[bunched], trail[bunched], s=7, color=INK, alpha=0.55, zorder=2)
a.add_patch(matplotlib.patches.Ellipse(now, 2 * r * scale[0], 2 * r * scale[1], fill=False,
                                       ec=NAVY, lw=1.6, ls="--", zorder=3))
a.scatter(*now, marker="*", s=260, color=RED, ec="white", lw=1, zorder=4)
L2D = matplotlib.lines.Line2D
a.legend(handles=[L2D([], [], ls="", marker="o", ms=5, color=LIGHT, label="past: not bunched"),
                  L2D([], [], ls="", marker="o", ms=5, color=INK, label="past: bunched"),
                  L2D([], [], ls="", marker="*", ms=12, color=RED, label="right now"),
                  L2D([], [], ls="--", color=NAVY, label="its 100 nearest")],
         loc="upper right", framealpha=0.95, edgecolor=LIGHT)
a.set_xlim(0, 16)
a.set_ylim(-3.6, 3)
a.set_xlabel("Gap to the bus ahead (min)")
a.set_ylabel("Gap closing over last 3 stops (standardized)")
a.set_title("(a) Analogs", loc="left")
p_recent = 0.15
p = (k + 50 * p_recent) / 150
a.text(0.97, 0.03, f"{k} of the 100 nearest bunched\np = ({k} + 50 × 0.15) / 150 = {100 * p:.0f}%\n"
       "toy points, not Chicago data", transform=a.transAxes, ha="right", va="bottom", fontsize=NOTE, bbox=BOX)

# ---------------------------------------------------------------- (b) CTA dressing, real errors
fit = json.loads((RES / "cta_dressing.json").read_text())["bins"]["(0, 5]"]
qs = sorted((float(q), v) for q, v in fit["quantiles"].items())
probs = np.array([q for q, _ in qs])
errs = np.array([v for _, v in qs])
pred = 3.0
gaps = pred + errs
xs = np.linspace(0, 7.5, 400)
cdf = np.interp(xs, gaps, probs, left=probs[0] / 2, right=1 - (1 - probs[-1]) / 2)
p2 = float(np.interp(2 - pred, errs, probs))
b.plot(xs, cdf, color=ORANGE, lw=2.4)
keep = (gaps >= 0) & (gaps <= 7.5)
b.plot(gaps[keep], probs[keep], "o", color=ORANGE, ms=5)
b.axvline(pred, color=GRAY, lw=1.1, ls=":")
b.text(pred + 0.12, 0.97, "CTA predicts 3 min", color=GRAY, fontsize=NOTE, va="top")
b.plot([2, 2], [0, p2], color=RED, lw=1.6)
b.plot([0, 2], [p2, p2], color=RED, lw=1.6)
b.text(0.1, p2 + 0.05, f"P(gap < 2 min)\n= {100 * p2:.0f}%", color=RED, fontsize=NOTE)
b.set_xlim(0, 7.5)
b.set_ylim(0, 1)
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b.set_xlabel("Real gap to the bus ahead (min)")
b.set_ylabel("Chance the real gap is shorter")
b.set_title("(b) CTA's prediction as a probability", loc="left")
b.text(0.97, 0.03, f"real gap = 3 min + CTA's error;\nerrors from Oct 24-27, 0-5 min\nout (n = {fit['n']:,})",
       transform=b.transAxes, ha="right", va="bottom", fontsize=NOTE, bbox=BOX)

# ---------------------------------------------------------------- (c), (d) what each score charges
pp = np.linspace(0.003, 0.997, 600)
for ax, f1, f0, title, ylab in (
        (c, lambda q: (1 - q) ** 2, lambda q: q ** 2, "(c) Brier cost of one forecast", "Brier cost  (p − outcome)²"),
        (d, lambda q: -np.log2(q), lambda q: -np.log2(1 - q), "(d) Ignorance cost of one forecast",
         "Ignorance cost (bits)")):
    ax.plot(pp, f1(pp), color=INK, lw=2.4)
    ax.plot(pp, f0(pp), color=GRAY, lw=1.5, ls="--")
    ax.set_xlabel("Forecast probability of bunching, p")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1)
    ax.plot(0.3, f1(0.3), "o", color=INK, ms=6, zorder=5)
    ax.annotate(f"{f1(0.3):.2f} at p = 30%", (0.3, f1(0.3)), xytext=(8, 3), textcoords="offset points",
                color=INK, fontsize=NOTE)
    ax.plot(0.3, f0(0.3), "o", color=GRAY, ms=6, zorder=5)
    ax.annotate(f"{f0(0.3):.2f}", (0.3, f0(0.3)), xytext=(-8, 5), textcoords="offset points",
                color=GRAY, fontsize=NOTE, ha="right")
    ax.plot(0.01, f1(0.01), "o", color=RED, ms=6, zorder=5)
c.set_ylim(0, 1.08)
d.set_ylim(0, 7.6)
c.text(0.07, 1.0, "said 1%, it bunched: 0.98", color=RED, fontsize=NOTE, va="center")
d.text(0.07, 6.64, "said 1%, it bunched: 6.64", color=RED, fontsize=NOTE, va="center")
c.text(0.36, 0.64, "it bunched", color=INK, fontsize=NOTE)
c.text(0.97, 0.2, "it did not", color=GRAY, fontsize=NOTE, ha="right")
d.text(0.2, 3.3, "it bunched", color=INK, fontsize=NOTE)
d.text(0.83, 4.5, "it did not", color=GRAY, fontsize=NOTE, ha="right")

fig.tight_layout(h_pad=1.8, w_pad=1.8)
FIG.mkdir(parents=True, exist_ok=True)
out = FIG / "forecast_explainer.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=300)
print("wrote", out, f"(toy analog count {k}/100 -> p = {p:.3f}; CTA P = {p2:.3f})")
