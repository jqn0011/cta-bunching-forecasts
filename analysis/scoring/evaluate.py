"""
Step 7: evaluation tools, run on the step-6 baselines (tune split).

    python -m analysis.scoring.evaluate

  reliability    Do forecasts of 30% come true ~30% of the time? Observed
                 frequency per forecast bin, with consistency bars (Brocker &
                 Smith 2007): the range a perfectly reliable forecaster would
                 show by luck alone, given the forecasts in each bin.
  skill vs lead  Brier skill and ignorance gain against static climatology, at
                 each lead, with 95% whole-day bootstrap bands.
  thresholds     The same skills with the bunching cutoff at 1.5, 2 and 2.5 min.

Writes results/{reliability_tune.csv, threshold_sensitivity_tune.csv} and
figures/diagnostics/{eval_reliability_tune.png, eval_skill_vs_lead_tune.png,
eval_threshold_sensitivity_tune.png}.

Caveat: consistency bars treat forecasts as independent. Cases on the same day
are correlated (decisions H2), so the true bars are somewhat wider.
"""

from pathlib import Path

import matplotlib

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.baselines import baselines as B

RES, FIG = path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
SEED = CFG["scoring"]["seed"]
BINS = [0, .05, .10, .15, .20, .25, .30, .40, 1.0]

COLORS = {"seasonal": "#2a78d6", "trailing": "#eb6834", "persist": "#1baf7a", "schedule": "#eda100"}
LABELS = {"static": "Static climatology", "seasonal": "Seasonal climatology",
          "trailing": "Trailing 4 weeks", "persist": "Persistence", "schedule": "Schedule"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})


def dodge_labels(ax, items, x, min_gap_frac=0.06):
    """Place end-of-line labels at x, nudged apart vertically so none overlap.
    items: list of (y, text)."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0, ys[-1] - (hi - gap / 2)) if ys else 0
    for (y0, text), y in zip(items, ys):
        ax.annotate(text, (x, y0), xytext=(x + 1.2, y - shift), textcoords="data", va="center",
                    fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))


# ------------------------------------------------------------------ reliability

def reliability(p, y, reps=2000, rng=None):
    rng = rng or np.random.default_rng(SEED)
    b = np.digitize(p, BINS[1:-1])
    rows = []
    for k in range(len(BINS) - 1):
        m = b == k
        n = int(m.sum())
        if n < 30:
            continue
        pk = p[m]
        # Outcomes a reliable forecaster would produce: Bernoulli(p) for each forecast.
        sims = (rng.random((reps, n)) < pk).mean(1)
        rows.append(dict(bin_lo=BINS[k], bin_hi=BINS[k + 1], n=n, mean_forecast=pk.mean(),
                         observed=y[m].mean(), cons_lo=np.percentile(sims, 5),
                         cons_hi=np.percentile(sims, 95)))
    return pd.DataFrame(rows)


def reliability_figure(tune, leads=(5, 40)):
    models = ["static", "trailing", "persist"]
    fig, axes = plt.subplots(len(leads), len(models), figsize=(14, 4.6 * len(leads)),
                             sharex=True, sharey=True)
    rows = []
    for i, lead in enumerate(leads):
        g = tune[tune.lead == lead]
        y = g.bunched.to_numpy().astype(float)
        for j, m in enumerate(models):
            ax = axes[i, j]
            r = reliability(g[m].to_numpy(), y)
            rows.append(r.assign(lead=lead, model=m))
            ax.plot([0, .45], [0, .45], color=INK2, lw=1, ls="--", zorder=1)
            ax.vlines(r.mean_forecast, r.cons_lo, r.cons_hi, color="#9ec5f4", lw=6, zorder=2,
                      label="Consistency bar (5-95%)" if (i, j) == (0, 0) else None)
            ax.scatter(r.mean_forecast, r.observed, s=16 + 60 * r.n / r.n.max(), color="#184f95",
                       zorder=3, edgecolor=SURF, linewidth=1,
                       label="Observed frequency (size = cases)" if (i, j) == (0, 0) else None)
            ax.set_xlim(0, .45)
            ax.set_ylim(0, .45)
            if i == 0:
                ax.set_title(LABELS[m], loc="left", fontsize=13, color=INK)
            if j == 0:
                ax.set_ylabel(f"{lead} min ahead\nObserved frequency")
            if i == len(leads) - 1:
                ax.set_xlabel("Forecast probability")
            for a in (ax.xaxis, ax.yaxis):
                a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=10.5)
    fig.suptitle("Reliability: when a baseline says X%, does bunching happen X% of the time?",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.005, "Tune split, Oct 1-23 2026. A dot inside its bar is consistent with perfect "
             "reliability; outside means miscalibrated. Bars assume independent cases (somewhat too narrow).",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "eval_reliability_tune.png", dpi=180)
    plt.close(fig)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ skill vs lead

def skill_figure(res):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, (col, lo, hi, title, fmt) in zip(axes, [
            ("brier_skill", "bss_lo", "bss_hi", "Brier skill vs static climatology", True),
            ("ign_gain_bits", "gain_lo", "gain_hi", "Ignorance gain vs static climatology (bits)", False)]):
        ax.axhline(0, color=INK2, lw=1)
        for m, color in COLORS.items():
            d = res[res.model == m].sort_values("lead")
            ax.fill_between(d.lead, d[lo], d[hi], color=color, alpha=0.15, lw=0)
            ax.plot(d.lead, d[col], color=color, marker="o", ms=5)
        ax.set_xticks([5, 10, 20, 40])
        dodge_labels(ax, [(res[(res.model == m) & (res.lead == 40)][col].iloc[0], LABELS[m])
                          for m in COLORS], 40)
        ax.set_xlim(3, 58)
        ax.set_xlabel("Lead time (minutes ahead)")
        ax.set_title(title, loc="left", fontsize=13, color=INK)
        if fmt:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.suptitle("Persistence helps only for the next ~10 minutes; recent data helps at every lead",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.01, "Tune split, Oct 1-23 2026. Bands: 95% bootstrap resampling whole days. "
             "Above zero = better than the usual rate for that stop and hour.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIG / "eval_skill_vs_lead_tune.png", dpi=180)
    plt.close(fig)


# ------------------------------------------------------------------ thresholds

def threshold_sensitivity(main_tune):
    out = []
    for thr in (1.5, 2.0, 2.5):
        t = main_tune if thr == 2.0 else B.run(thr)
        r = B.evaluate(t, B.MODELS).assign(threshold=thr)
        base = t.groupby("lead").bunched.mean().rename("base_rate")
        out.append(r.merge(base, on="lead"))
    s = pd.concat(out, ignore_index=True)
    threshold_figure(s)
    return s


def threshold_figure(s):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    shades = {1.5: "#9ec5f4", 2.0: "#2a78d6", 2.5: "#0d366b"}
    for ax, m in zip(axes, ["persist", "trailing"]):
        ax.axhline(0, color=INK2, lw=1)
        for thr, color in shades.items():
            d = s[(s.model == m) & (s.threshold == thr)].sort_values("lead")
            ax.fill_between(d.lead, d.bss_lo, d.bss_hi, color=color, alpha=0.12, lw=0)
            ax.plot(d.lead, d.brier_skill, color=color, marker="o", ms=5)
        dodge_labels(ax, [(s[(s.model == m) & (s.threshold == thr) & (s.lead == 40)].brier_skill.iloc[0],
                           f"< {thr:g} min") for thr in shades], 40)
        ax.set_title(LABELS[m], loc="left", fontsize=13, color=INK)
        ax.set_xticks([5, 10, 20, 40])
        ax.set_xlim(3, 52)
        ax.set_xlabel("Lead time (minutes ahead)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Brier skill vs static climatology")
    fig.suptitle("Do the conclusions depend on where the bunching line is drawn?",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.01, "Tune split, Oct 1-23 2026. Each cutoff refits every baseline. "
             "Bands: 95% whole-day bootstrap.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIG / "eval_threshold_sensitivity_tune.png", dpi=180)
    plt.close(fig)


def main():
    tune = pd.read_parquet(path("data") / "derived/baselines_tune.parquet")
    res = pd.read_csv(RES / "baselines_tune.csv")
    rel = reliability_figure(tune)
    rel.to_csv(RES / "reliability_tune.csv", index=False)
    skill_figure(res)
    s = threshold_sensitivity(tune)
    s.to_csv(RES / "threshold_sensitivity_tune.csv", index=False)

    print("Reliability (share of bins whose observed frequency is outside the consistency bar):")
    rel["outside"] = (rel.observed < rel.cons_lo) | (rel.observed > rel.cons_hi)
    print(rel.groupby(["model", "lead"]).agg(bins=("n", "size"), outside=("outside", "sum"),
                                             worst_gap=("observed", lambda o: np.nan)).drop(columns="worst_gap").to_string())
    print("\nThreshold sensitivity, Brier skill vs static climatology:")
    piv = s[s.model.isin(["persist", "trailing"])].pivot_table(
        index=["model", "lead"], columns="threshold", values="brier_skill")
    print((piv * 100).round(1).astype(str).add("%").to_string())
    print("\nBase rate by threshold:", s.drop_duplicates(["threshold", "lead"]).pivot(
        index="lead", columns="threshold", values="base_rate").round(3).to_dict())


if __name__ == "__main__":
    main()
