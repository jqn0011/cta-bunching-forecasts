"""
Report versions of the results figures, drawn at the size they print (6.5 in text width), so the
type is 7.5-9 pt on paper instead of the 5-6 pt the slide figures shrink to.

    python -m analysis.outputs.report_figures   ->  figures/paper/
        skill_vs_lead.png  skill_when_bunched.png  reliability.png  cta_comparison.png  later_models.png

Reads only results/*.csv and the calibrated replay forecasts; nothing frozen is read or written.

One meaning per color across the report (checked with the dataviz palette validator, all pairs:
colorblind separation >= 9.5, normal vision >= 16):
  navy    the locked analogs (the focal series: thickest line, filled markers, drawn on top);
          their tuning and test periods and the calibrated run are thinner, open-marked navy
  gray    persistence, the reference; always dashed, and the only dashed series
  orange  CTA's predictions
  purple  gradient boosting, teal the bus-by-bus simulator (both built after the lock)
No footers: the captions in the paper carry that text.
"""
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.scoring import evaluate as E  # noqa: E402  (reliability(); seeded, so the bars match the slides)

D, RES, OUT = path("data") / "derived", path("results"), path("figures_paper")
OUT.mkdir(parents=True, exist_ok=True)
LEADS = sorted(int(k) for k in CFG["forecast"]["leads"])
NAVY, NAVY_LIGHT = "#163f7a", "#7088b0"
ORANGE, PURPLE, TEAL, GRAY = "#c8711a", "#7b5ea7", "#0a7d63", "#959aa2"
INK, INK2, BAND = "#0b0b0b", "#52514e", "#eeeeec"
W = 6.5                                    # text width, inches
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlepad": 4, "legend.handlelength": 2.4})
FOCAL = dict(lw=1.8, ms=4.2, z=5)
OTHER = dict(lw=0.95, ms=3.4, z=3)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("wrote figures/paper/" + name)


def pct(ax):
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def lead_axis(ax, leads=LEADS, xmax=50):
    ax.set_xscale("log", base=2)
    ax.set_xticks(leads)
    ax.set_xticklabels([str(x) for x in leads])
    ax.minorticks_off()
    ax.set_xlim(4, xmax)
    ax.set_xlabel("Lead time (minutes ahead)")
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)


def series(ax, d, col, lo, hi, color, label, shift=1.0, ls="-", marker="o", style=OTHER, filled=True):
    d = d.sort_values("lead")
    x = d.lead.to_numpy() * shift
    ax.vlines(x, d[lo], d[hi], color=color, lw=1.4 if style is FOCAL else 0.9, alpha=0.55, zorder=style["z"] - 1)
    ax.plot(x, d[col], color=color, lw=style["lw"], ls=ls, marker=marker, ms=style["ms"], mec=color,
            mfc=color if filled else "white", mew=0.9, label=label, zorder=style["z"])


def handles(ax, order):
    h, l = ax.get_legend_handles_labels()
    m = dict(zip(l, h))
    return [m[k] for k in order], order


def skill_vs_lead():
    """Fig. 4: skill against lead for the locked analogs in each period, persistence for reference."""
    tune = pd.read_csv(RES / "analogs_tune.csv").query("ref == 'trailing' and model == 'analog'")
    test = pd.read_csv(RES / "test_scores.csv").query("ref == 'trailing'")
    live = pd.read_csv(RES / "live_scores.csv").query("ref == 'trailing'")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75))
    labels = ["Analogs, replay (Nov 3–Dec 7)", "Analogs, test (Oct 24–30)", "Analogs, tuning (Oct 1–23)",
              "Persistence, replay"]
    for ax, (col, lo, hi, ylab, title, is_pct) in zip(axes, [
            ("brier_skill", "bss_lo", "bss_hi", "Brier skill vs climatology", "(a) Brier score", True),
            ("ign_gain_bits", "gain_lo", "gain_hi", "Ignorance gain vs climatology (bits)", "(b) Ignorance", False)]):
        series(ax, live.query("model == 'persist'"), col, lo, hi, GRAY, labels[3], 1.0, "--", "s")
        series(ax, tune, col, lo, hi, NAVY, labels[2], 0.93, ":", "^", filled=False)
        series(ax, test.query("model == 'analog'"), col, lo, hi, NAVY, labels[1], 0.965, "-", "o", filled=False)
        series(ax, live.query("model == 'analog'"), col, lo, hi, NAVY, labels[0], 1.035, "-", "o", FOCAL)
        lead_axis(ax)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        if is_pct:
            pct(ax)
        ax.text(4.15, 0, "climatology = 0", va="top", ha="left", fontsize=7, color=INK2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))              # headroom: the legend clears the whiskers
    axes[0].legend(*handles(axes[0], labels), loc="upper right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "skill_vs_lead.png")


def conditional():
    """Fig. 5: skill when the bus was already bunched at the forecast time, and when it was not."""
    groups = [("already bunched (last headway < 2 min)", "Already bunched", dict(lw=1.5, ms=4.0, z=5), True, 0.96),
              ("not bunched now", "Not yet bunched", OTHER, False, 1.04)]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, (title, f) in zip(axes, [("(a) Test week (Oct 24–30)", "test_conditional.csv"),
                                     ("(b) Replay (Nov 3–Dec 7)", "live_conditional.csv")]):
        d = pd.read_csv(RES / f)
        for sit, label, style, filled, shift in groups:
            series(ax, d[d.situation == sit], "brier_skill", "bss_lo", "bss_hi", NAVY, label, shift, "-", "o",
                   style, filled)
        lead_axis(ax)
        pct(ax)
        ax.set_title(title, loc="left")
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel("Brier skill vs climatology")
    axes[0].legend(loc="upper right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "skill_when_bunched.png")


def reliability():
    """Fig. 6: replay reliability, the locked analogs and their calibrated second run."""
    df = pd.read_parquet(FC / "forecasts_live_cal.parquet")
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.95), sharey=True)
    runs = [("analog", NAVY, "o", True, 1.4, 2.4, "Original"),
            ("analog_cal", NAVY_LIGHT, "s", False, 0.95, 1.8, "Calibrated")]
    for ax, lead, letter in zip(axes, LEADS, "abcd"):
        g = df[df.lead == lead]
        y = g.bunched.to_numpy().astype(float)
        ax.plot([0, .6], [0, .6], color=INK2, lw=0.6, ls=":", zorder=1)
        for col, color, mk, filled, lw, cap, label in runs:
            rel = E.reliability(g[col].to_numpy(), y, reps=500)
            mid = (rel.cons_lo + rel.cons_hi) / 2
            ax.errorbar(rel.mean_forecast, mid, yerr=[mid - rel.cons_lo, rel.cons_hi - mid], fmt="none",
                        ecolor=color, elinewidth=0.8, capsize=cap, capthick=0.8, zorder=2)
            ax.plot(rel.mean_forecast, rel.observed, ls="-", marker=mk, color=color, lw=lw, ms=3.4,
                    mfc=color if filled else "white", mec=color, mew=0.8, zorder=3 if filled else 4, label=label)
        ax.set_xlim(0, .6)
        ax.set_ylim(0, .6)
        ax.set_aspect("equal")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
            a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(f"({letter}) {lead} min ahead", loc="left")
        ax.set_xlabel("Forecast probability")
    axes[0].set_ylabel("Observed frequency")
    axes[3].legend(loc="upper left", handlelength=1.8, borderaxespad=0.2)   # the one empty corner
    fig.tight_layout(w_pad=1.0)
    save(fig, "reliability.png")


def live_and_cta():
    """Fig. 7: each replay week (left) and the same cases scored against CTA's predictions (right)."""
    w = pd.read_csv(RES / "live_weekly.csv")
    cta = pd.read_csv(RES / "cta_compare.csv").query("period == 'live (30-s truth)' and lead < 40")
    weeks = sorted(w.week.unique())
    x = np.arange(len(weeks))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"width_ratios": [1.12, 1]})
    tg = [wk <= "2026-11-26" < (pd.Timestamp(wk) + pd.Timedelta(days=7)).strftime("%Y-%m-%d") for wk in weeks]
    for i in np.flatnonzero(tg):
        a.axvspan(i - 0.38, i + 0.38, color=BAND, lw=0, zorder=0)
    a.axhline(0, color=INK2, lw=0.6, zorder=1)
    # One hue: the analogs at every lead. Leads differ by weight and marker, and are labeled directly.
    styles = {5: (1.8, "o", True, -0.15), 10: (1.3, "s", True, -0.05), 20: (1.0, "o", False, 0.05),
              40: (0.8, "^", False, 0.15)}
    ends = []
    for lead, (lw, mk, filled, dx) in styles.items():
        d = w[w.lead == lead].set_index("week").reindex(weeks)
        a.vlines(x + dx, d.bss_lo, d.bss_hi, color=NAVY, lw=0.8, alpha=0.45, zorder=2)
        a.plot(x + dx, d.brier_skill, color=NAVY, lw=lw, marker=mk, ms=3.6, mec=NAVY,
               mfc=NAVY if filled else "white", mew=0.8, zorder=4 if lead == 5 else 3)
        ends.append([d.brier_skill.iloc[-1], f"{lead} min"])
    a.set_xticks(x)
    a.set_xticklabels([f"{pd.Timestamp(wk):%b} {pd.Timestamp(wk).day}" + ("\nThanksgiving" if t else "")
                       for wk, t in zip(weeks, tg)])
    a.set_xlim(-0.45, len(weeks) - 0.2)
    pct(a)
    lo, hi = a.get_ylim()
    gap = (hi - lo) * 0.075                                 # keep the four end labels apart
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for yv, lab in ends:
        a.text(x[-1] + 0.42, yv, lab, va="center", ha="left", fontsize=7.5, color=NAVY)
    a.set_xlim(-0.45, len(weeks) + 0.35)
    a.set_xlabel("Week starting (Tuesday)")
    a.set_ylabel("Brier skill vs climatology")
    a.set_title("(a) Each replay week, analogs", loc="left")
    series(b, cta[cta.model == "persist"], "brier_skill", "bss_lo", "bss_hi", GRAY, "Persistence", 1.0, "--", "s")
    series(b, cta[cta.model == "cta"], "brier_skill", "bss_lo", "bss_hi", ORANGE,
           "CTA's predictions,\nas probabilities", 1.04, "-", "D", dict(lw=1.25, ms=3.8, z=4))
    series(b, cta[cta.model == "analog"], "brier_skill", "bss_lo", "bss_hi", NAVY, "Analogs", 0.96, "-", "o", FOCAL)
    lead_axis(b, [5, 10, 20], 26)
    b.set_ylabel("Brier skill vs climatology")
    b.set_title("(b) Against CTA's predictions", loc="left")
    pct(b)
    b.legend(*handles(b, ["Analogs", "CTA's predictions,\nas probabilities", "Persistence"]), loc="upper right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "cta_comparison.png")


def after_lock():
    """Fig. 8: the two models built after the lock, against the analogs, replay weeks."""
    d = pd.read_csv(RES / "dwell_scores.csv").query("period == 'live'")
    live = d[d.ref == "trailing"]
    persist = pd.read_csv(RES / "live_scores.csv").query("ref == 'trailing' and model == 'persist'")
    boost_vs = pd.read_csv(RES / "boost_scores.csv").query("period == 'live weeks' and model == 'boost vs analog'")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.75))
    labels = ["Analogs (frozen Nov 2)", "Gradient boosting", "Bus-by-bus simulator", "Persistence"]
    series(a, persist, "brier_skill", "bss_lo", "bss_hi", GRAY, labels[3], 1.0, "--", "s")
    series(a, live[live.model == "boost"], "brier_skill", "bss_lo", "bss_hi", PURPLE, labels[1], 1.0, "-", "^")
    series(a, live[live.model == "dwell"], "brier_skill", "bss_lo", "bss_hi", TEAL, labels[2], 1.05, "-", "X")
    series(a, live[live.model == "analog"], "brier_skill", "bss_lo", "bss_hi", NAVY, labels[0], 0.95, "-", "o", FOCAL)
    lead_axis(a)
    pct(a)
    a.set_ylabel("Brier skill vs climatology")
    a.set_title("(a) Replay weeks, every model", loc="left")
    a.legend(*handles(a, labels), loc="upper right")
    series(b, boost_vs, "ign_gain_bits", "gain_lo_bonf", "gain_hi_bonf", PURPLE, labels[1], 0.97, "-", "^")
    series(b, d[d.model == "dwell vs analog"], "ign_gain_bits", "gain_lo_bonf", "gain_hi_bonf", TEAL, labels[2],
           1.03, "-", "X")
    lead_axis(b)
    b.axhline(0, color=NAVY, lw=FOCAL["lw"], zorder=2)       # the analogs are the zero line here
    b.set_ylabel("Ignorance gain over the analogs (bits)")
    b.set_title("(b) Head to head, same cases", loc="left")
    b.annotate("analogs = 0", (4.15, 0), xytext=(0, -3.5), textcoords="offset points", va="top", ha="left",
               fontsize=7, color=NAVY)
    fig.tight_layout(w_pad=2.0)
    save(fig, "later_models.png")


if __name__ == "__main__":
    for fn in (skill_vs_lead, conditional, reliability, live_and_cta, after_lock):
        fn()
