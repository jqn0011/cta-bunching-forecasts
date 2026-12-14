"""
Step 9: calibrate the analog forecasts.

    python -m analysis.models.analogs.calibrate

The analogs rank situations well but are under-confident at short leads
(forecasts of 15-35% come true more often). A calibration map p -> p' fixes
that. It must be fit on data that neither chose the analog settings (tune) nor
will judge them (test), so it is fit on September 2026, inside the training
period:

  1. Analog forecasts for every September 2026 case, using the same settings
     and library, but leaving out the forecast's own service day so a bus
     can't match itself or its same-day neighbors.
  2. Two calibration maps per lead, fit on those September forecasts:
       logistic  logit(p') = a + b * logit(p)   (smooth, 2 parameters)
       isotonic  any increasing step map        (flexible)
  3. Choose the method by a split within September (fit on Sep 1-15, score on
     Sep 16-30), so the choice also never looks at tune or test.
  4. Apply to the tune forecasts and evaluate.

Writes results/calibration.json, results/calibration_tune.csv,
data/derived/calibrated_tune.parquet, figures/diagnostics/calibration_tune.png
"""

import json
import pickle
import time
from pathlib import Path

import matplotlib

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from analysis.models.analogs import analogs as A
from analysis.baselines import baselines as B
from analysis.scoring import evaluate as E

D, RES, FIG = path("data") / "derived", path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
CAL_START, CAL_MID = "2026-09-01", "2026-09-16"
EXTRA = 500  # extra neighbors fetched so same-day ones can be dropped


def logit(p):
    p = np.clip(p, B.P_MIN, B.P_MAX)
    return np.log(p / (1 - p))


class LogisticMap:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
        return self

    def predict(self, p):
        return np.clip(self.m.predict_proba(logit(p)[:, None])[:, 1], B.P_MIN, B.P_MAX)

    def params(self):
        return dict(a=float(self.m.intercept_[0]), b=float(self.m.coef_[0, 0]))


class IsotonicMap:
    def fit(self, p, y):
        self.m = IsotonicRegression(y_min=B.P_MIN, y_max=B.P_MAX, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return np.clip(self.m.predict(p), B.P_MIN, B.P_MAX)

    def params(self):
        return dict(knots=len(self.m.X_thresholds_))


METHODS = {"logistic": LogisticMap, "isotonic": IsotonicMap}


def september_forecasts(c, f, choice):
    """Leave-one-day-out analog forecasts for September 2026 training cases."""
    w = A.WEIGHTS[choice["weights"]]
    K, m = choice["K"], choice["m"]
    train_mask = (c.split == "train").to_numpy()
    cal_mask = train_mask & (c.service_date >= CAL_START).to_numpy()
    z = A.scaled(f, train_mask, w)
    y = c.bunched.to_numpy().astype(np.int8)
    day = pd.to_datetime(c.service_date).to_numpy().astype("datetime64[D]").astype(np.int64)

    # Trailing climatology for these cases (the shrinkage target), as in step 6.
    cases = B.load_cases()
    key = ["issue_utc", "vid", "stpid", "lead"]
    cal = c[cal_mask][key + ["service_date", "bunched"]].merge(
        cases[key + ["stpid", "thour", "daytype", "date"]].drop(columns="stpid").assign(
            stpid=cases.stpid), on=key, how="left")
    cal["trailing"] = B.windowed(cal, B.load_target_headways(), B.trailing_window)
    # Fixed Dec 8 (first run of this code): early-September days have no trailing
    # climatology (the training data has no August), and the frozen model needs it
    # as its shrinkage target, so those days are dropped from the fit below.
    no_trail = cal.trailing.isna()
    print(f"  September cases without a trailing climatology (dropped): {no_trail.sum():,} "
          f"on {cal[no_trail].service_date.nunique()} days", flush=True)

    p = np.empty(cal_mask.sum())
    short = 0
    pos = np.cumsum(cal_mask) - 1
    for lead in sorted(c.lead.unique()):
        lib = np.where(train_mask & (c.lead == lead).to_numpy())[0]
        q = np.where(cal_mask & (c.lead == lead).to_numpy())[0]
        nn = NearestNeighbors(n_neighbors=K + EXTRA, algorithm="kd_tree", n_jobs=4).fit(z[lib])
        _, ind = nn.kneighbors(z[q])
        other_day = day[lib][ind] != day[q][:, None]
        take = other_day & (np.cumsum(other_day, axis=1) <= K)
        n_used = take.sum(1)
        short += int((n_used < K).sum())
        k = (y[lib][ind] * take).sum(1)
        trail = cal.trailing.to_numpy()[pos[q]]
        p[pos[q]] = (k + m * trail) / (n_used + m)
        print(f"  September lead {lead}: {len(q):,} cases", flush=True)
    cal["p"] = np.clip(p, B.P_MIN, B.P_MAX)
    cal["lead"] = c[cal_mask].lead.to_numpy()
    print(f"  cases with fewer than K other-day neighbors: {short}")
    return cal[~no_trail].reset_index(drop=True)


def mean_ign(p, y):
    return B.scores(p, y)[1].mean()


def main():
    t0 = time.time()
    choice = json.loads((RES / "analogs_choice.json").read_text())
    c, f = A.load()
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    cal = september_forecasts(c, f, choice)
    del c, f

    # Choose the method inside September: fit on the first half, score the second.
    first = cal.service_date < CAL_MID
    choose = {}
    for name, M in METHODS.items():
        ign = []
        for lead, g in cal.groupby("lead"):
            a, b = g[first[g.index]], g[~first[g.index]]
            mp = M().fit(a.p.to_numpy(), a.bunched.to_numpy())
            ign.append(B.scores(mp.predict(b.p.to_numpy()), b.bunched.to_numpy())[1])
        choose[name] = float(np.concatenate(ign).mean())
    raw_second = mean_ign(cal.p[~first].to_numpy(), cal.bunched[~first].to_numpy())
    method = min(choose, key=choose.get)
    print(f"\nWithin-September check (fit Sep 1-15, score Sep 16-30), mean ignorance:"
          f"\n  uncalibrated {raw_second:.5f}" + "".join(f"\n  {k:<12} {v:.5f}" for k, v in choose.items())
          + f"\n  -> chosen: {method}")

    # Final maps: fit on all of September, per lead.
    maps, params = {}, {}
    for lead, g in cal.groupby("lead"):
        maps[lead] = {n: M().fit(g.p.to_numpy(), g.bunched.to_numpy()) for n, M in METHODS.items()}
        params[int(lead)] = {n: mp.params() for n, mp in maps[lead].items()}
    with open(D / "calibration_maps.pkl", "wb") as fh:
        pickle.dump(maps, fh)
    (RES / "calibration.json").write_text(json.dumps(dict(
        chosen=method, fit_on="2026-09-01..2026-09-30 (leave-one-day-out analog forecasts)",
        within_september_ign=dict(uncalibrated=raw_second, **choose), params=params), indent=2))

    # Apply to the tune forecasts.
    tune = pd.read_parquet(D / "analogs_tune.parquet")
    for n in METHODS:
        tune[f"analog_{n}"] = np.nan
        for lead, idx in tune.groupby("lead").indices.items():
            tune.loc[tune.index[idx], f"analog_{n}"] = maps[lead][n].predict(tune.analog.to_numpy()[idx])
    tune["analog_cal"] = tune[f"analog_{method}"]
    tune.to_parquet(D / "calibrated_tune.parquet", index=False)

    models = ["trailing", "analog", "analog_logistic", "analog_isotonic"]
    res = B.evaluate(tune, models, ref="trailing")
    res.to_csv(RES / "calibration_tune.csv", index=False)
    print("\nTune split, skill vs trailing climatology (95% whole-day bootstrap):")
    print(res[res.model != "trailing"][["model", "lead", "brier_skill", "bss_lo", "bss_hi",
                                        "ign_gain_bits", "gain_lo", "gain_hi"]].round(4).to_string(index=False))
    for n, p in params.items():
        print(f"  lead {n}: logistic slope b = {p['logistic']['b']:.2f} (b > 1 = sharpen), "
              f"isotonic steps = {p['isotonic']['knots']}")
    figure(tune, method)
    print(f"\ndone in {time.time() - t0:.0f}s")


def figure(tune, method):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, sharey=True)
    for row, (col, label) in enumerate([("analog", "Before calibration"),
                                        ("analog_cal", f"After ({method}, fit on September)")]):
        for ax, lead in zip(axes[row], [5, 10, 20, 40]):
            g = tune[tune.lead == lead]
            rel = E.reliability(g[col].to_numpy(), g.bunched.to_numpy().astype(float))
            ax.plot([0, .6], [0, .6], color=E.INK2, lw=1, ls="--")
            ax.vlines(rel.mean_forecast, rel.cons_lo, rel.cons_hi, color="#9ec5f4", lw=6)
            ax.scatter(rel.mean_forecast, rel.observed, s=16 + 60 * rel.n / rel.n.max(),
                       color="#184f95", edgecolor=E.SURF, zorder=3)
            ax.set_xlim(0, .6)
            ax.set_ylim(0, .6)
            if row == 0:
                ax.set_title(f"{lead} min ahead", loc="left", fontsize=13, color=E.INK)
            if row == 1:
                ax.set_xlabel("Forecast probability")
            for a in (ax.xaxis, ax.yaxis):
                a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        axes[row, 0].set_ylabel(f"{label}\nObserved frequency")
    fig.suptitle("Calibration: analog reliability before and after (tune split)", x=0.01,
                 ha="left", fontsize=15, color=E.INK)
    fig.text(0.01, 0.005, "Dots inside their bars are consistent with calibrated forecasts. The map was "
             "fit on September 2026, so the tune split is out of sample for it.", fontsize=10, color=E.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG / "calibration_tune.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
