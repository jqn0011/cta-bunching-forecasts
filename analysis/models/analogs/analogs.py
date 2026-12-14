"""
Step 8: near-neighbor (analog) forecasts, tuned on the tune split.

    python -m analysis.models.analogs.analogs

For each forecast case, describe the situation as a state vector, find the K
most similar past situations in the TRAINING period (same lead time), and
forecast the share of them that ended bunched, shrunk toward the trailing
4-week climatology so it is never 0 or 1 and tracks the 2026 drift:

    p = (bunched among K neighbors + m * p_trailing) / (K + m)

State vector (all known at issue time):
    position   miles from the bus's starting terminal; target stop's miles
    gaps       distance to the bus ahead and behind (miles)
    headways   the bus's last three known headways and their trend: a delay
               embedding (lectures 16-17), standing in for unobserved crowding
    time       hour (as a circle), Saturday, Sunday, scheduled headway, buses
               in service in this direction
    weather    visibility (the one weather signal found on training data)

Tuned on Oct 1-23 only: K, m, and how much each group counts. The test week
is not touched here.

Writes data/derived/analogs_tune.parquet, results/analogs_grid.csv,
results/analogs_tune.csv, results/analogs_conditional.csv,
figures/diagnostics/analogs_skill_vs_lead_tune.png, figures/diagnostics/analogs_reliability_tune.png
"""

import itertools
import json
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
from sklearn.neighbors import NearestNeighbors

from analysis.baselines import baselines as B
from analysis.scoring import evaluate as E

D, RES, FIG = path("data") / "derived", path("results"), path("figures_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)
K_GRID = [25, 50, 100, 200, 400]
M_GRID = [5, 20, 50]
K_MAX = max(K_GRID)

GROUPS = {
    "position": ["miles", "target_miles"],
    "gaps": ["gap_ahead_mi", "gap_behind_mi"],
    "headways": ["h0", "h1", "h2", "h_trend"],
    "time": ["hour_sin", "hour_cos", "sat", "sun", "sched_h", "buses"],
    "weather": ["vsby"],
}
WEIGHTS = {
    "equal": dict(position=1, gaps=1, headways=1, time=1, weather=1),
    "state x2": dict(position=1, gaps=2, headways=2, time=1, weather=1),
    "context x2": dict(position=2, gaps=1, headways=1, time=2, weather=1),
    "no weather": dict(position=1, gaps=1, headways=1, time=1, weather=0),
}


# ------------------------------------------------------------------ features

def embedding():
    """Each bus's last three known headways (known = arrival + interpolation bracket).

    Built once with pyarrow and cached: the machine running this is short on
    memory, and pandas' string-to-number conversion of 5.6 M bus ids was the
    step that kept failing."""
    cache = D / "embedding_79.parquet"
    src = D / "headways_archive_79.parquet"
    if cache.exists() and cache.stat().st_mtime > src.stat().st_mtime:
        return pd.read_parquet(cache)
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t = pq.read_table(src, columns=["trip", "vid", "arr_utc", "bracket_s", "headway_min", "headway_valid"])
    t = t.filter(t["headway_valid"])
    vid = pc.cast(t["vid"], "int32", safe=False).to_numpy(zero_copy_only=False)
    known = (t["arr_utc"].to_numpy().astype("datetime64[ns]")
             + (t["bracket_s"].to_numpy() * 1e9).astype("timedelta64[ns]"))
    h = pd.DataFrame({"trip": t["trip"].to_numpy(), "vid": vid,
                      "known_utc": pd.to_datetime(known).tz_localize("UTC"),
                      "h0": t["headway_min"].to_numpy().astype("float32")})
    del t, vid, known
    h = h.sort_values(["trip", "known_utc"], kind="stable")
    g = h.groupby("trip", sort=False).h0
    h["h1"] = g.shift(1)
    h["h2"] = g.shift(2)
    h = h.drop(columns="trip").sort_values("known_utc", kind="stable").reset_index(drop=True)
    h.to_parquet(cache, index=False)
    return h


def load():
    c = pd.read_parquet(D / "cases_79.parquet", columns=[
        "split", "service_date", "issue_utc", "lead", "vid", "stpid", "hour", "daytype",
        "miles_from_start", "target_miles_from_start", "gap_ahead_ft", "gap_behind_ft",
        "buses_in_direction", "sched_headway_min", "vsby", "headway_min"])
    c = c[c.split.isin(["train", "tune"])].reset_index(drop=True)
    c["bunched"] = c.headway_min < B.BUNCH_MIN
    c["vid_num"] = pd.to_numeric(c.vid, errors="coerce").fillna(-1).astype("int32")
    emb = embedding().rename(columns={"vid": "vid_num"})
    c = pd.merge_asof(c.sort_values("issue_utc"), emb, left_on="issue_utc", right_on="known_utc",
                      by="vid_num", tolerance=pd.Timedelta("30min")).drop(columns=["known_utc", "vid_num"])
    del emb
    sched = c.sched_headway_min.fillna(c.sched_headway_min.median())
    f = pd.DataFrame(index=c.index)
    f["miles"] = c.miles_from_start
    f["target_miles"] = c.target_miles_from_start
    f["gap_ahead_mi"] = (c.gap_ahead_ft / 5280).clip(0, 3).fillna(3)
    f["gap_behind_mi"] = (c.gap_behind_ft / 5280).clip(0, 3).fillna(3)
    for k in ("h0", "h1", "h2"):
        f[k] = c[k].clip(0, 20).fillna(sched)  # unknown history -> assume on schedule
    f["h_trend"] = f.h0 - f.h2
    f["hour_sin"] = np.sin(2 * np.pi * c.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * c.hour / 24)
    f["sat"] = (c.daytype == "sat").astype(float)
    f["sun"] = (c.daytype == "sun").astype(float)
    f["sched_h"] = sched.clip(0, 30)
    f["buses"] = c.buses_in_direction
    f["vsby"] = c.vsby.clip(0, 10).fillna(10)
    return c, f.astype("float32")


# ------------------------------------------------------------------ model

def scaled(f, train_mask, weights):
    mu = f[train_mask].mean()
    sd = f[train_mask].std().replace(0, 1)
    z = (f - mu) / sd
    for g, cols in GROUPS.items():
        # Divide by sqrt(group size) so a group's weight doesn't grow with its column count.
        z[cols] *= weights[g] / np.sqrt(len(cols))
    return z.to_numpy(dtype="float32")


def neighbor_counts(z, y, train_idx, query_idx):
    """Cumulative bunched counts among the 1..K_MAX nearest training cases."""
    nn = NearestNeighbors(n_neighbors=K_MAX, algorithm="kd_tree", n_jobs=4).fit(z[train_idx])
    _, ind = nn.kneighbors(z[query_idx])
    return np.cumsum(y[train_idx][ind], axis=1)  # [:, K-1] = bunched among K nearest


def main():
    t0 = time.time()
    c, f = load()
    print(f"{len(c):,} train+tune cases loaded in {time.time() - t0:.0f}s", flush=True)

    # Trailing climatology for the tune cases (the shrinkage target), from step 6.
    base = pd.read_parquet(D / "baselines_tune.parquet",
                           columns=["issue_utc", "vid", "stpid", "lead", "static", "trailing", "persist"])
    tune_mask = (c.split == "tune").to_numpy()
    tune = c[tune_mask].merge(base, on=["issue_utc", "vid", "stpid", "lead"], how="left")
    assert len(tune) == tune_mask.sum() and tune.trailing.notna().all(), "tune cases misaligned"
    y = c.bunched.to_numpy().astype(np.int8)
    train_mask = (c.split == "train").to_numpy()

    grid, best_counts = [], {}
    for wname, w in WEIGHTS.items():
        z = scaled(f, train_mask, w)
        counts = {}
        for lead in sorted(c.lead.unique()):
            tr = np.where(train_mask & (c.lead == lead).to_numpy())[0]
            q = np.where(tune_mask & (c.lead == lead).to_numpy())[0]
            counts[lead] = (q, neighbor_counts(z, y, tr, q))
        print(f"  neighbors for '{wname}' in {time.time() - t0:.0f}s", flush=True)
        best_counts[wname] = counts
        for k, m in itertools.product(K_GRID, M_GRID):
            p = np.empty(tune_mask.sum())
            pos = np.cumsum(tune_mask) - 1  # map full index -> tune row
            for lead, (q, cum) in counts.items():
                trail = tune.trailing.to_numpy()[pos[q]]
                p[pos[q]] = (cum[:, k - 1] + m * trail) / (k + m)
            p = np.clip(p, B.P_MIN, B.P_MAX)
            _, ign = B.scores(p, tune.bunched.to_numpy())
            grid.append(dict(weights=wname, K=k, m=m, ign=ign.mean()))
    grid = pd.DataFrame(grid).sort_values("ign")
    grid.to_csv(RES / "analogs_grid.csv", index=False)
    best = grid.iloc[0]
    print("\nBest 8 settings by mean ignorance on the tune split:")
    print(grid.head(8).round(5).to_string(index=False))

    # Final tune forecasts with the chosen setting.
    counts = best_counts[best.weights]
    pos = np.cumsum(tune_mask) - 1
    p = np.empty(len(tune))
    for lead, (q, cum) in counts.items():
        trail = tune.trailing.to_numpy()[pos[q]]
        p[pos[q]] = (cum[:, int(best.K) - 1] + best.m * trail) / (best.K + best.m)
    tune["analog"] = np.clip(p, B.P_MIN, B.P_MAX)
    tune["h0"] = f.h0.to_numpy()[tune_mask]
    tune["gap_ahead_mi"] = f.gap_ahead_mi.to_numpy()[tune_mask]
    tune[["issue_utc", "vid", "stpid", "lead", "service_date", "bunched", "static", "trailing",
          "persist", "analog", "h0", "gap_ahead_mi", "miles_from_start"]].to_parquet(
        D / "analogs_tune.parquet", index=False)
    (RES / "analogs_choice.json").write_text(json.dumps(
        dict(weights=best.weights, K=int(best.K), m=float(best.m), tuned_on="2026-10-01..2026-10-23",
             library="training split only", ign_tune=float(best.ign)), indent=2))

    models = ["static", "trailing", "persist", "analog"]
    res = pd.concat([B.evaluate(tune, models, ref="static").assign(ref="static"),
                     B.evaluate(tune, models, ref="trailing").assign(ref="trailing")])
    res.to_csv(RES / "analogs_tune.csv", index=False)
    show = res[(res.model == "analog")][["ref", "lead", "brier_skill", "bss_lo", "bss_hi",
                                         "ign_gain_bits", "gain_lo", "gain_hi"]]
    print(f"\nChosen: weights={best.weights}, K={int(best.K)}, m={best.m:g}")
    print("Analog skill (95% whole-day bootstrap):")
    print(show.round(4).to_string(index=False))

    cond = conditional(tune)
    cond.to_csv(RES / "analogs_conditional.csv", index=False)
    print("\nAnalog vs trailing climatology, by situation (Brier skill, 95% CI):")
    print(cond.round(4).to_string(index=False))

    figures(res, tune)
    print(f"\ndone in {time.time() - t0:.0f}s")


def conditional(tune):
    """Does predictability differ once bunching has started, or along the route?"""
    groups = {
        "already bunched (last headway < 2 min)": tune.h0 < 2,
        "not bunched now": tune.h0 >= 2,
        "near the start (< 3 mi)": tune.miles_from_start < 3,
        "mid-route (3-7 mi)": tune.miles_from_start.between(3, 7),
        "far (> 7 mi)": tune.miles_from_start > 7,
    }
    rows = []
    for name, m in groups.items():
        r = B.evaluate(tune[m], ["trailing", "analog"], ref="trailing")
        r = r[r.model == "analog"].assign(situation=name)
        rows.append(r[["situation", "lead", "cases", "brier_skill", "bss_lo", "bss_hi", "ign_gain_bits"]])
    return pd.concat(rows, ignore_index=True)


def figures(res, tune):
    colors = {"trailing": "#2a78d6", "persist": "#eb6834", "analog": "#1baf7a"}
    labels = {"trailing": "Trailing 4 weeks", "persist": "Persistence", "analog": "Near-neighbor analogs"}
    r = res[res.ref == "static"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, (col, lo, hi, title, pct) in zip(axes, [
            ("brier_skill", "bss_lo", "bss_hi", "Brier skill vs static climatology", True),
            ("ign_gain_bits", "gain_lo", "gain_hi", "Ignorance gain vs static climatology (bits)", False)]):
        ax.axhline(0, color=E.INK2, lw=1)
        for m, color in colors.items():
            d = r[r.model == m].sort_values("lead")
            ax.fill_between(d.lead, d[lo], d[hi], color=color, alpha=0.15, lw=0)
            ax.plot(d.lead, d[col], color=color, marker="o", ms=5, lw=2.4 if m == "analog" else 2)
        ax.set_xticks([5, 10, 20, 40])
        ax.set_xlim(3, 58)
        E.dodge_labels(ax, [(r[(r.model == m) & (r.lead == 40)][col].iloc[0], labels[m]) for m in colors], 40)
        ax.set_xlabel("Lead time (minutes ahead)")
        ax.set_title(title, loc="left", fontsize=13, color=E.INK)
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.suptitle("Near-neighbor analogs against the best baselines", x=0.01, ha="left",
                 fontsize=15, color=E.INK)
    fig.text(0.01, 0.01, "Tune split, Oct 1-23 2026 (settings chosen on this split; the test week "
             "decides). Bands: 95% whole-day bootstrap.", fontsize=10, color=E.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIG / "analogs_skill_vs_lead_tune.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    for ax, lead in zip(axes, [5, 10, 20, 40]):
        g = tune[tune.lead == lead]
        rel = E.reliability(g.analog.to_numpy(), g.bunched.to_numpy().astype(float))
        ax.plot([0, .6], [0, .6], color=E.INK2, lw=1, ls="--")
        ax.vlines(rel.mean_forecast, rel.cons_lo, rel.cons_hi, color="#9ec5f4", lw=6)
        ax.scatter(rel.mean_forecast, rel.observed, s=16 + 60 * rel.n / rel.n.max(), color="#184f95",
                   edgecolor=E.SURF, zorder=3)
        ax.set_xlim(0, .6)
        ax.set_ylim(0, .6)
        ax.set_title(f"{lead} min ahead", loc="left", fontsize=13, color=E.INK)
        ax.set_xlabel("Forecast probability")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Observed frequency")
    fig.suptitle("Analog reliability: dots inside their bars are consistent with calibrated forecasts",
                 x=0.01, ha="left", fontsize=15, color=E.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "analogs_reliability_tune.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
