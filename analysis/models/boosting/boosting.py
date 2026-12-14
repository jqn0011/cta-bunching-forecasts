"""
Challenger #2: gradient boosting against the frozen analogs (decisions E2, F4).

    python -m analysis.models.boosting.boosting tune    # fit on train, choose on tune: results/boost_choice.json
    python -m analysis.models.boosting.boosting score   # score the chosen model once: test week and live weeks

A declared post-freeze second run, like the calibration run (F11). E2 planned
gradient boosting as challenger #2, "only kept if it beats analogs", but it was
never fit before the Nov 2 freeze. It is fit on Dec 8, after the frozen analogs
were scored, so it is not blind the way the analogs' test week was. What keeps
it honest:

  same cases   per lead, boosting trains on the analogs' library (the training
               split) and nothing else; the tune split (Oct 1-23) chooses; the
               test week and the live weeks score it, paired with the analogs'
               forecasts for exactly the same cases.
  same inputs  the analogs' 15-number state vector, built by their own code
               (analogs.load, frozen.features), and the same anchor: the
               analogs shrink toward the trailing 4-week climatology,
               (k + m p_trail) / (K + m) = 2/3 (k / K) + 1/3 p_trail, so
               boosting gets p = w p_boost + (1 - w) p_trail.
  chosen once  a small grid (learning rate, leaves, smallest leaf, l2 and the
               anchor weight w; the number of trees by early stopping on the
               tune split), chosen by mean ignorance on the tune split, as the
               analogs were. results/boost_choice.json, with the verdict rule
               in it, is written before the test or live weeks are touched.
  scored once  `score` refuses to run a second time.

Writes results/boost_{grid.csv, choice.json, scores.csv, reliability.csv,
scoring_log.txt}, figures/diagnostics/boost_vs_analogs.png and data/derived/boost_*.
No frozen file is touched.
"""

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from analysis.models.analogs import analogs as A
from analysis.baselines import baselines as B
from analysis.scoring import evaluate as E
from analysis.models.analogs import frozen as F

D, RES, FIG = path("data") / "derived", path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
OUT = D  # where boost_* data files go (a smoke test points this, RES and FIG elsewhere)
KEY = F.KEY
LEADS = sorted(int(k) for k in CFG["forecast"]["leads"])
GRID = dict(learning_rate=[0.05, 0.1], max_leaf_nodes=[15, 63], min_samples_leaf=[100, 1000],
            l2_regularization=[0.0, 10.0])
W_GRID = [1.0, 0.9, 0.8, 2 / 3, 0.5]  # weight on boosting; 1 - w goes to the trailing climatology
MAX_ITER, PATIENCE = 1500, 50
N_JOBS = 4  # one thread per fit: on a loaded machine OpenMP threads wait on each other
P_MIN, P_MAX = B.P_MIN, B.P_MAX
VERDICT_RULE = (
    "Per lead and period, from the paired ignorance gain of boosting over the analogs on the same "
    "cases (bits per case, frozen.evaluate: whole-day bootstrap, 1000 resamples, Bonferroni over the "
    "4 leads, so 98.75%): 'beats' if the interval is above 0, 'doesn't (analogs better)' if it is "
    "below 0, 'can't tell' if it contains 0. The Brier comparison is reported beside it. Boosting "
    "replaces the analogs at a lead only if it beats them on the live weeks (the larger, later "
    "sample) and the test week does not say the analogs are better.")


def ign(p, y):
    p = np.clip(p, P_MIN, P_MAX)
    return -np.log2(np.where(y, p, 1 - p))


# ------------------------------------------------------------------ model

def configs():
    return [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def booster(cfg, max_iter, stop, patience=PATIENCE):
    return HistGradientBoostingClassifier(loss="log_loss", max_iter=max_iter, early_stopping=stop,
                                          n_iter_no_change=patience, scoring="loss", random_state=0,
                                          **cfg)


def fit_curve(lead, i, cfg, Xtr, ytr, Xtu, ytu, trail, max_iter, patience, w_grid):
    """One setting at one lead: trees fit on train and stopped on tune log loss, then the
    tune ignorance after every tree, for every anchor weight w. (Limits come in as
    arguments so worker processes never fall back on module defaults.)"""
    t0 = time.time()
    with threadpool_limits(1, user_api="openmp"):
        m = booster(cfg, max_iter, True, patience).fit(Xtr, ytr, X_val=Xtu, y_val=ytu)
        best = {w: (np.inf, 0) for w in w_grid}
        for it, p in enumerate(m.staged_predict_proba(Xtu), start=1):
            for w in w_grid:
                s = ign(w * p[:, 1] + (1 - w) * trail, ytu).mean()
                if s < best[w][0]:
                    best[w] = (s, it)
    print(f"  lead {lead:>2}, setting {i:>2}: {m.n_iter_} trees, {time.time() - t0:.0f}s", flush=True)
    return [dict(config=i, lead=lead, w=w, n_iter=it, ign=s, trees_fit=m.n_iter_,
                 hit_cap=m.n_iter_ >= max_iter, fit_s=round(time.time() - t0, 1), **cfg)
            for w, (s, it) in best.items()]


def refit(cfg, n_iter, Xtr, ytr):
    with threadpool_limits(1, user_api="openmp"):
        return booster(cfg, n_iter, False).fit(Xtr, ytr)


def forecast(models, w, X, lead, trail):
    """Boosting forecasts for cases of any lead, anchored to the trailing climatology."""
    raw = np.full(len(X), np.nan)
    for L in np.unique(lead):
        idx = np.where(lead == L)[0]
        raw[idx] = models[int(L)].predict_proba(X[idx])[:, 1]
    return raw, np.clip(w * raw + (1 - w) * trail, P_MIN, P_MAX)


# ------------------------------------------------------------------ tune

def tune_data():
    """Training and tune cases with the analogs' features, and the tune cases' trailing
    climatology (the analogs' shrinkage target, from step 6)."""
    cache, src = D / "embedding_79.parquet", D / "headways_archive_79.parquet"
    # analogs.embedding() rewrites its cache when stale: refuse rather than overwrite a derived file.
    assert cache.stat().st_mtime > src.stat().st_mtime, "embedding cache is stale; not rebuilding it here"
    c, f = A.load()
    fill = float(c.sched_headway_min.median())  # frozen.library()'s schedule fill
    tu = (c.split == "tune").to_numpy()
    base = pd.read_parquet(D / "baselines_tune.parquet", columns=KEY + ["trailing"])
    trail = np.full(len(c), np.nan)
    trail[tu] = c.loc[tu, KEY].merge(base, on=KEY, how="left", validate="one_to_one").trailing.to_numpy()
    assert np.isfinite(trail[tu]).all(), "tune cases without a trailing climatology"
    return c, f, trail, fill


def tune():
    choice_path = RES / "boost_choice.json"
    if choice_path.exists():
        sys.exit(f"{choice_path} exists: the choice is made once.")
    t0 = time.time()
    c, f, trail, fill = tune_data()
    X = f.to_numpy(dtype="float32")
    y = c.bunched.to_numpy().astype(bool)
    tr, tu, lead = (c.split == "train").to_numpy(), (c.split == "tune").to_numpy(), c.lead.to_numpy()
    print(f"{tr.sum():,} training and {tu.sum():,} tune cases ({time.time() - t0:.0f}s); "
          f"h0 above its 20-min clip (filled from an unclipped schedule): {(f.h0 > 20).sum():,}", flush=True)
    data = {L: (X[tr & (lead == L)], y[tr & (lead == L)].astype(np.int8), X[tu & (lead == L)],
                y[tu & (lead == L)], trail[tu & (lead == L)]) for L in LEADS}
    n_tune = pd.Series({L: len(data[L][3]) for L in LEADS})

    cfgs = configs()
    jobs = sorted(((L, i) for L in LEADS for i in range(len(cfgs))),
                  key=lambda j: (-len(data[j[0]][0]), cfgs[j[1]]["learning_rate"], cfgs[j[1]]["max_leaf_nodes"]))
    print(f"grid: {len(cfgs)} settings x {len(W_GRID)} anchor weights, {len(jobs)} fits, "
          f"{N_JOBS} workers", flush=True)
    out = Parallel(n_jobs=N_JOBS)(delayed(fit_curve)(L, i, cfgs[i], *data[L], MAX_ITER, PATIENCE, W_GRID)
                                  for L, i in jobs)
    grid = pd.DataFrame([r for rows in out for r in rows])
    pooled = (grid.ign * grid.lead.map(n_tune)).groupby([grid.config, grid.w]).sum() / n_tune.sum()
    grid = grid.merge(pooled.rename("ign_all_leads").reset_index(), on=["config", "w"])
    grid = grid.sort_values(["ign_all_leads", "config", "w", "lead"]).reset_index(drop=True)
    grid.to_csv(RES / "boost_grid.csv", index=False)
    best = grid.iloc[0]
    cfg, w = cfgs[int(best.config)], float(best.w)
    chosen = grid[(grid.config == best.config) & (grid.w == best.w)].set_index("lead")
    n_iter = {L: int(chosen.n_iter[L]) for L in LEADS}
    print(f"\ngrid done in {time.time() - t0:.0f}s. Best 8 (mean tune ignorance over all leads):")
    top = grid.drop_duplicates(["config", "w"]).head(8)
    print(top[["config", "w", "ign_all_leads"] + list(GRID)].round(5).to_string(index=False))
    print(f"anchor weights at their best setting:\n"
          f"{grid.groupby('w').ign_all_leads.min().round(5).to_string()}")

    # The analogs on the same tune cases, for reference (frozen tune forecasts, step 8).
    old = pd.read_parquet(D / "analogs_tune.parquet", columns=KEY + ["service_date", "analog", "trailing"])
    tcases = c.loc[tu, KEY + ["service_date", "bunched"]].reset_index(drop=True)
    tcases = tcases.merge(old.drop(columns="service_date"), on=KEY, how="left", validate="one_to_one")
    assert np.allclose(tcases.trailing, trail[tu]) and tcases.analog.notna().all()
    knn = {L: float(ign(tcases.analog[tcases.lead == L], tcases.bunched[tcases.lead == L]).mean())
           for L in LEADS}

    # Final models: the chosen setting, refit with exactly the chosen number of trees.
    fits = Parallel(n_jobs=N_JOBS)(delayed(refit)(cfg, n_iter[L], *data[L][:2]) for L in LEADS)
    models = dict(zip(LEADS, fits))
    raw, p = forecast(models, w, X[tu], lead[tu], trail[tu])
    tcases["boost_raw"], tcases["boost"] = raw, p
    again = {L: float(ign(p[lead[tu] == L], y[tu][lead[tu] == L]).mean()) for L in LEADS}
    drift = max(abs(again[L] - chosen.ign[L]) for L in LEADS)
    print(f"refit check: tune ignorance reproduced to {drift:.1e} bits")
    assert drift < 1e-9, "refit does not reproduce the grid's tune ignorance"
    with open(OUT / "boost_models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    tcases.to_parquet(OUT / "boost_tune.parquet", index=False)

    stamp = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d %H:%M %Z")
    choice = dict(
        model="sklearn HistGradientBoostingClassifier, log loss, one per lead",
        settings=dict(**cfg, w=w), trees_per_lead={str(L): n_iter[L] for L in LEADS},
        anchor="p = w * p_boost + (1 - w) * p_trailing (the analogs' shrinkage target; analogs: w = 2/3)",
        features=list(f.columns), feature_code="analogs.load / frozen.features (unchanged)",
        trained_on="training split only (the analogs' library), per lead",
        tuned_on="2026-10-01..2026-10-23 (tune split): trees by early stopping on tune log loss, "
                 "then the setting with the lowest mean tune ignorance over all leads",
        grid={**{k: v for k, v in GRID.items()}, "w": W_GRID, "max_iter": MAX_ITER,
              "n_iter_no_change": PATIENCE, "settings_tried": len(cfgs) * len(W_GRID)},
        ign_tune=float(best.ign_all_leads), ign_tune_by_lead={str(L): float(chosen.ign[L]) for L in LEADS},
        analog_ign_tune=float((pd.Series(knn) * n_tune).sum() / n_tune.sum()),
        analog_ign_tune_by_lead={str(L): knn[L] for L in LEADS},
        schedule_fill=fill, random_state=0, sklearn=sklearn.__version__, refit_check_bits=drift,
        verdict_rule=VERDICT_RULE, written=stamp,
        note="Tune both chose and scored these settings, so ign_tune is optimistic (as for the analogs).")
    choice_path.write_text(json.dumps(choice, indent=2))
    print(f"\nChosen: {cfg}, w = {w:.3f}, trees {n_iter}")
    print("Tune ignorance by lead (bits), boosting vs the analogs (both chosen on this split):")
    for L in LEADS:
        print(f"  {L:>2} min: boosting {chosen.ign[L]:.5f}  analogs {knn[L]:.5f}")
    print(f"wrote {choice_path.name} at {stamp} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ score

def paired(c, f, old):
    """The analogs' saved forecasts for the same cases, checking their inputs equal ours."""
    d = c[KEY].assign(row=np.arange(len(c))).merge(old, on=KEY, how="inner", validate="one_to_one")
    rows = d.row.to_numpy()
    for col in ("h0", "gap_ahead_mi"):
        same = np.array_equal(f[col].to_numpy("float32")[rows], d[col].to_numpy("float32"))
        assert same, f"{col} differs from the analogs' inputs"
    return d.drop(columns="row"), f.to_numpy(dtype="float32")[rows]


def test_cases(fill):
    """The test week as frozen.test() built it: archive inputs, archive truth."""
    raw = pd.read_parquet(D / "cases_79.parquet", columns=F.CASE_COLS)
    c, f = F.features(raw[raw.split == "test"].reset_index(drop=True), A.embedding(), fill)
    del raw
    old = pd.read_parquet(FC / "forecasts_test.parquet", columns=KEY + [
        "service_date", "bunched", "trailing", "analog", "h0", "gap_ahead_mi"])
    d, X = paired(c, f, old)
    assert len(d) == len(old) == len(c), "test cases do not line up"
    return d, X


def live_cases(fill):
    """The live weeks as frozen.live() built them: thinned logger inputs, 30-s truth."""
    raw = pd.read_parquet(D / "cases_live_79.parquet", columns=F.CASE_COLS)
    c, f = F.features(raw, pd.read_parquet(D / "embedding_thinned_79.parquet"), fill)
    del raw
    old = pd.read_parquet(FC / "forecasts_logger.parquet", columns=KEY + [
        "split", "has_truth", "service_date", "bunched", "trailing", "analog", "h0", "gap_ahead_mi"])
    old = old[(old.split == "live") & old.has_truth].drop(columns=["split", "has_truth"])
    d, X = paired(c, f, old)
    assert len(d) == len(old), "live cases do not line up"
    return d, X


def verdict(lo, hi):
    return "beats" if lo > 0 else "doesn't (analogs better)" if hi < 0 else "can't tell"


def score():
    scores_path = RES / "boost_scores.csv"
    if scores_path.exists():
        sys.exit(f"{scores_path} exists: the test and live weeks are scored once.")
    t0 = time.time()
    choice = json.loads((RES / "boost_choice.json").read_text())
    with open(OUT / "boost_models.pkl", "rb") as fh:
        models = {int(k): m for k, m in pickle.load(fh).items()}
    w, fill = choice["settings"]["w"], choice["schedule_fill"]
    periods = {"test week": test_cases(fill), "live weeks": live_cases(fill)}
    print(f"cases: " + ", ".join(f"{k} {len(d):,}" for k, (d, _) in periods.items())
          + f" ({time.time() - t0:.0f}s)", flush=True)

    res, rel, frames = [], [], {}
    for name, (d, X) in periods.items():
        d["boost_raw"], d["boost"] = forecast(models, w, X, d.lead.to_numpy(), d.trailing.to_numpy())
        # Secondary, descriptive (no verdict): the calibrated analogs of the second run (F11), to see
        # whether any edge boosting has is more than the analogs' known under-confidence.
        cal = pd.read_parquet(FC / f"forecasts_{name.split()[0]}_cal.parquet", columns=KEY + ["analog_cal"])
        d = d.merge(cal, on=KEY, how="left", validate="one_to_one")
        assert d.analog_cal.notna().all(), "calibrated analogs missing for some cases"
        frames[name] = d
        skill = F.evaluate(d, ["trailing", "analog", "boost"], ref="trailing")
        pair = F.evaluate(d, ["analog", "boost"], ref="analog").query("model == 'boost'")
        pair = pair.assign(model="boost vs analog", verdict_ign=[
            verdict(lo, hi) for lo, hi in zip(pair.gain_lo_bonf, pair.gain_hi_bonf)],
            verdict_brier=[verdict(lo, hi) for lo, hi in zip(pair.bss_lo_bonf, pair.bss_hi_bonf)])
        second = F.evaluate(d, ["analog_cal", "boost"], ref="analog_cal").query("model == 'boost'")
        res += [skill.assign(period=name), pair.assign(period=name),
                second.assign(model="boost vs calibrated analog (secondary)", period=name)]
        for L, g in d.groupby("lead"):
            for m in ("analog", "boost"):
                r = E.reliability(g[m].to_numpy(), g.bunched.to_numpy().astype(float))
                rel.append(r.assign(period=name, lead=L, model=m,
                                    outside=(r.observed < r.cons_lo) | (r.observed > r.cons_hi)))
    res = pd.concat(res, ignore_index=True)
    rel = pd.concat(rel, ignore_index=True)

    for name, d in frames.items():
        tag = name.split()[0]
        d.to_parquet(FC / f"boost_forecasts_{tag}.parquet", index=False)
    res.to_csv(scores_path, index=False)
    rel.to_csv(RES / "boost_reliability.csv", index=False)
    figure(res, rel)
    stamp = pd.Timestamp.now(tz="America/Chicago").strftime("%Y-%m-%d %H:%M %Z")
    with open(RES / "boost_scoring_log.txt", "a") as fh:
        fh.write(f"{stamp}  boosting (choice written {choice['written']}) scored once: "
                 + ", ".join(f"{k} {len(d):,} cases" for k, d in frames.items()) + "\n")

    cols = ["lead", "cases", "brier_skill", "bss_lo_bonf", "bss_hi_bonf", "ign_gain_bits",
            "gain_lo_bonf", "gain_hi_bonf"]
    for name in periods:
        r = res[res.period == name]
        for m, title in [("analog", "analogs vs trailing climatology"),
                         ("boost", "boosting vs trailing climatology"),
                         ("boost vs analog", "boosting vs analogs, paired"),
                         ("boost vs calibrated analog (secondary)", "boosting vs calibrated analogs, paired")]:
            print(f"\n{name.upper()}: {title} [Bonferroni 98.75%]")
            show = r[(r.model == m) & ((r.ref == "trailing") | m.startswith("boost vs"))]
            extra = ["verdict_ign", "verdict_brier"] if m == "boost vs analog" else []
            print(show[cols + extra].round(4).to_string(index=False))
    out = rel.groupby(["period", "model", "lead"]).agg(bins=("n", "size"), outside=("outside", "sum"))
    print("\nReliability: bins outside their consistency bars (5-95%)")
    print(out.unstack("model").to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ figure

ANALOG, BOOST, BOOST_LIGHT = "#2f6fba", "#00a383", "#a9e2d3"  # pair passes the dataviz validator


def lead_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(LEADS)
    ax.set_xticklabels([str(x) for x in LEADS])
    ax.minorticks_off()
    ax.set_xlim(4, 50)
    ax.set_xlabel("Lead time (minutes ahead)")
    ax.axhline(0, color=E.INK2, lw=1)


def figure(res, rel):
    """Skill vs the trailing climatology (test, live), the paired difference, live reliability."""
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12}):
        fig = plt.figure(figsize=(16, 10.5))
        gs = fig.add_gridspec(2, 12, height_ratios=[1.1, 1], hspace=0.42, wspace=2.0)
        top = [fig.add_subplot(gs[0, 4 * i:4 * i + 4]) for i in range(3)]
        top[1].sharey(top[0])
        bot = [fig.add_subplot(gs[1, 3 * i:3 * i + 3]) for i in range(4)]

        for ax, period, title in [(top[0], "test week", "Test week, Oct 24-30"),
                                  (top[1], "live weeks", "Live weeks, Nov 3 - Dec 7")]:
            r = res[(res.period == period) & (res.ref == "trailing")]
            for m, color, label, ls, mk, shift in [("analog", ANALOG, "Analogs (frozen)", "-", "o", 0.95),
                                                   ("boost", BOOST, "Gradient boosting", "--", "D", 1.05)]:
                d = r[r.model == m].sort_values("lead")
                x = d.lead.to_numpy() * shift
                ax.vlines(x, d.gain_lo_bonf, d.gain_hi_bonf, color=color, lw=3, alpha=0.5)
                ax.plot(x, d.ign_gain_bits, color=color, ls=ls, marker=mk, ms=8, lw=2, label=label)
            lead_axis(ax)
            ax.set_title(title, loc="left", color=E.INK)
        top[0].set_ylabel("Ignorance gain over the trailing\nclimatology (bits per case)")
        top[0].legend(frameon=False, loc="upper right")

        ax = top[2]
        pair = res[res.model == "boost vs analog"]
        for period, face, label, shift in [("test week", "white", "Test week", 0.95),
                                           ("live weeks", BOOST, "Live weeks", 1.05)]:
            d = pair[pair.period == period].sort_values("lead")
            x = d.lead.to_numpy() * shift
            ax.vlines(x, d.gain_lo_bonf, d.gain_hi_bonf, color=BOOST, lw=3, alpha=0.5)
            ax.plot(x, d.ign_gain_bits, ls="none", marker="D", ms=8, mfc=face, mec=BOOST, mew=2,
                    label=label)
        lead_axis(ax)
        ax.text(4.2, 0, "analogs", va="bottom", fontsize=11, color=E.INK2)
        ax.set_title("Boosting minus analogs, same cases", loc="left", color=E.INK)
        ax.set_ylabel("Ignorance gain (bits per case)")
        ax.legend(frameon=False, loc="upper right")

        for ax, L in zip(bot, LEADS):
            b = rel[(rel.period == "live weeks") & (rel.lead == L) & (rel.model == "boost")]
            a = rel[(rel.period == "live weeks") & (rel.lead == L) & (rel.model == "analog")]
            ax.plot([0, .6], [0, .6], color=E.INK2, lw=1, ls="--", zorder=0)
            ax.vlines(b.mean_forecast, b.cons_lo, b.cons_hi, color=BOOST_LIGHT, lw=7, zorder=1)
            ax.scatter(a.mean_forecast, a.observed, s=46, facecolor="none", edgecolor=ANALOG, lw=1.6,
                       zorder=2, label="Analogs")
            ax.scatter(b.mean_forecast, b.observed, s=20 + 70 * b.n / b.n.max(), color=BOOST, marker="D",
                       edgecolor=E.SURF, zorder=3, label="Boosting")
            ax.set(xlim=(0, .6), ylim=(0, .6))
            ax.set_title(f"{L} min ahead", loc="left", color=E.INK)
            ax.set_xlabel("Forecast probability")
            for a_ in (ax.xaxis, ax.yaxis):
                a_.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        bot[0].set_ylabel("Observed frequency, live weeks")
        bot[0].legend(frameon=False, loc="upper left")

        fig.suptitle("Gradient boosting against the frozen analogs", x=0.01, ha="left", fontsize=17,
                     color=E.INK)
        fig.text(0.01, 0.935, "Declared second run: fit Dec 8 on the analogs' training cases and inputs, "
                 "settings chosen on Oct 1-23, scored once on cases neither model was tuned on.",
                 fontsize=12, color=E.INK2)
        fig.text(0.01, 0.012, "Test week: archive inputs and truth. Live weeks: replayed Dec 8 from the "
                 "thinned logger, 30-s truth. Whiskers: whole-day bootstrap, Bonferroni over 4 leads "
                 "(98.75%).\nReliability: boosting's diamonds sit inside their 5-95% consistency bars if "
                 "calibrated (bars assume independent cases, so they are somewhat too narrow).",
                 fontsize=10.5, color=E.INK2)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.12)
        fig.savefig(FIG / "boost_vs_analogs.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    {"tune": tune, "score": score}[sys.argv[1]]()
