"""
Step 6: baseline forecasts, scored on the tune split (Oct 1-23 2026).

    python -m analysis.baselines.baselines

Each baseline gives P(bus arrives < 2 min behind the bus ahead at the target
stop). All are fit on data available before the forecast:

  static     climatology: share bunched at this stop, target hour and day type,
             training period only
  seasonal   the same, but only the same weeks (+-14 days) of earlier years
  trailing   the same, but only the 28 days before the forecast day
  persist    "current state continues": share bunched at the target given the
             bus's last known headway state (bunched / not / unknown) and lead,
             training period only
  schedule   share bunched given the scheduled headway at the target, by lead

Smoothing: every rate is shrunk toward a broader one (stop x hour x day type ->
stop x day type -> overall) with a pseudo-count of M, so no forecast is ever
exactly 0 or 1.

The dressed-CTA baseline is fit here (CTA's predicted-headway errors on
Oct 24-27) but scored only on Oct 28-30 at test time, so it stays out of sample.

Writes ../data/derived/baselines_tune.parquet, ../results/baselines_tune.csv,
../results/cta_dressing.json
"""

import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


D = path("data") / "derived"
RES = path("results")
TZ = CFG["project"]["timezone"]
M = CFG["scoring"]["smoothing_m"]   # smoothing pseudo-count
BUNCH_MIN = CFG["event"]["bunch_min"]
TRAIN_END = CFG["forecast"]["tune"][0]   # training = everything before the tune split
TARGETS = CFG["project"]["target_stops"]
P_MIN, P_MAX = CFG["scoring"]["p_min"], CFG["scoring"]["p_max"]
SEED = CFG["scoring"]["seed"]


# ------------------------------------------------------------------ data

def load_cases(threshold=BUNCH_MIN):
    c = pd.read_parquet(D / "cases_79.parquet", columns=[
        "split", "service_date", "issue_utc", "lead", "expected_min", "vid", "stpid", "daytype",
        "last_headway_min", "sched_headway_min", "headway_min"])
    c["bunched"] = c.headway_min < threshold
    c["target_local"] = (c.issue_utc + pd.to_timedelta(c.expected_min, unit="m")).dt.tz_convert(TZ)
    c["thour"] = c.target_local.dt.hour
    c["date"] = pd.to_datetime(c.service_date)
    return c


def load_target_headways(threshold=BUNCH_MIN):
    """Every valid headway at the 10 target stops: the raw material for climatologies."""
    h = pd.read_parquet(D / "headways_archive_79.parquet",
                        columns=["stpid", "arr_local", "headway_valid", "headway_min", "service_date"])
    h = h[h.headway_valid & h.stpid.isin(TARGETS)].copy()
    h["bunched"] = h.headway_min < threshold
    h["thour"] = h.arr_local.dt.hour
    dow = h.arr_local.dt.dayofweek
    h["daytype"] = np.select([dow == 6, dow == 5], ["sun", "sat"], "wkd")
    h["date"] = pd.to_datetime(h.service_date.astype(str))
    # Daily counts per stop x hour x day type: everything below aggregates these.
    return (h.groupby(["stpid", "thour", "daytype", "date"]).bunched.agg(k="sum", n="size")
              .reset_index())


# ------------------------------------------------------------------ smoothing

def shrink(k, n, prior):
    return (k + M * prior) / (n + M)


def hierarchical(daily, keys=("stpid", "thour", "daytype")):
    """Rates per stop x hour x day type, shrunk toward stop x day type, then overall."""
    overall = daily.k.sum() / daily.n.sum()
    sd = daily.groupby(["stpid", "daytype"])[["k", "n"]].sum()
    sd["p"] = shrink(sd.k, sd.n, overall)
    g = daily.groupby(list(keys))[["k", "n"]].sum().reset_index()
    g = g.merge(sd.p.rename("p_parent").reset_index(), on=["stpid", "daytype"], how="left")
    g["p"] = shrink(g.k, g.n, g.p_parent.fillna(overall))
    return g[list(keys) + ["p"]], overall


def lookup(cases, table, overall, name):
    out = cases[["stpid", "thour", "daytype"]].merge(table, how="left", on=["stpid", "thour", "daytype"])
    return out.p.fillna(overall).clip(P_MIN, P_MAX).to_numpy()


# ------------------------------------------------------------------ baselines

def static(cases, daily):
    tab, overall = hierarchical(daily[daily.date < TRAIN_END])
    return lookup(cases, tab, overall, "static")


def windowed(cases, daily, window_fn):
    """Climatology recomputed per forecast date from a date window of past data."""
    out = np.full(len(cases), np.nan)
    for date, idx in cases.groupby("date").indices.items():
        w = daily[window_fn(daily.date, pd.Timestamp(date))]
        if w.n.sum() < 200:
            continue
        tab, overall = hierarchical(w)
        out[idx] = lookup(cases.iloc[idx], tab, overall, "w")
    return out


def trailing_window(dates, d):
    return (dates >= d - pd.Timedelta(days=28)) & (dates < d)


def seasonal_window(dates, d):
    """Same weeks of earlier years only (+-14 days of day-of-year)."""
    doy = (dates.dt.dayofyear - d.dayofyear + 182) % 365 - 182
    return (dates.dt.year < d.year) & (doy.abs() <= 14)


def conditional(cases, train, keys, name):
    """Share bunched in training cases sharing `keys`, shrunk toward the lead-level rate."""
    base = train.groupby("lead").bunched.mean().rename("p_lead")
    g = train.groupby(keys).bunched.agg(k="sum", n="size").reset_index().merge(base, on="lead")
    g["p"] = shrink(g.k, g.n, g.p_lead)
    out = cases[keys].merge(g[keys + ["p"]], how="left", on=keys)
    fallback = cases.lead.map(base)
    return out.p.fillna(fallback).clip(P_MIN, P_MAX).to_numpy()


def state_column(c, threshold=BUNCH_MIN):
    return np.select([c.last_headway_min.isna(), c.last_headway_min < threshold],
                     ["unknown", "bunched"], "not bunched")


def sched_bin(c):
    return pd.cut(c.sched_headway_min, [0, 5, 7, 9, 12, 20, 999],
                  labels=["<5", "5-7", "7-9", "9-12", "12-20", "20+"]).astype(str)


# ------------------------------------------------------------------ dressed CTA (fit only)

def fit_cta_dressing():
    """CTA predicted headway vs what happened, by lead, on Oct 24-27 only."""
    con = sqlite3.connect(f"file:{path('logger_db').resolve().as_posix()}?mode=ro", uri=True)
    rows = []
    for (req, blob) in con.execute(
            "SELECT requested_at, body_gz FROM raw_poll WHERE endpoint='getpredictions' AND ok=1 "
            "AND requested_at >= '2026-10-24T05:00:00' AND requested_at < '2026-10-28T05:00:00'"):
        for p in json.loads(gzip.decompress(blob))["bustime-response"].get("prd", []):
            # Route 79 only: route 75 buses also appear at shared stops near Western,
            # and must not count as "the bus ahead" of a route 79 bus.
            if (p.get("vid") and p.get("rt") == "79" and str(p.get("dyn", "0")) == "0"
                    and p.get("typ") == "A"):
                rows.append((req, p["stpid"], p["vid"], p["prdtm"]))
    pr = pd.DataFrame(rows, columns=["req", "stpid", "vid", "prdtm"])
    pr["req"] = pd.to_datetime(pr.req, utc=True)
    pr["prd"] = pd.to_datetime(pr.prdtm, format="%Y%m%d %H:%M:%S").dt.tz_localize(TZ, ambiguous="NaT").dt.tz_convert("UTC")
    # A bus can appear twice in one poll (current trip and its next one): keep its
    # earliest prediction, or it gets paired with itself as a 0-minute gap.
    pr = pr.dropna(subset=["prd"]).sort_values(["req", "stpid", "prd"])
    pr = pr.drop_duplicates(["req", "stpid", "vid"], keep="first")
    pr["prd_ahead"] = pr.groupby(["req", "stpid"]).prd.shift()

    a = pd.read_parquet(D / "headways_logger_79.parquet",
                        columns=["vid", "stpid", "arr_utc", "bracket_s", "headway_min", "headway_valid"])
    # The first bus in a poll's list has no predicted bus ahead: the bus ahead has
    # already passed, so use its actual arrival, which is known at poll time.
    known = a.assign(known=a.arr_utc + pd.to_timedelta(a.bracket_s, unit="s")).sort_values("known")
    first = pr.prd_ahead.isna()
    last = pd.merge_asof(pr[first].reset_index().sort_values("req"),
                         known[["stpid", "known", "arr_utc"]], left_on="req", right_on="known",
                         by="stpid", direction="backward", tolerance=pd.Timedelta("60min"))
    pr.loc[last["index"].to_numpy(), "prd_ahead"] = last.arr_utc.to_numpy()  # merge_asof renumbers rows
    pr = pr.dropna(subset=["prd_ahead"])
    pr["pred_h"] = (pr.prd - pr.prd_ahead).dt.total_seconds() / 60
    pr["lead"] = (pr.prd - pr.req).dt.total_seconds() / 60
    a = a[a.headway_valid].sort_values("arr_utc")
    j = pd.merge_asof(pr.sort_values("prd"), a.rename(columns={"arr_utc": "act"}), left_on="prd",
                      right_on="act", by=["vid", "stpid"], direction="nearest",
                      tolerance=pd.Timedelta("20min")).dropna(subset=["act"])
    j = j[j.act > j.req]
    j["err"] = j.headway_min - j.pred_h
    bins = [0, 5, 10, 15, 20, 30, 45]
    j["lb"] = pd.cut(j.lead, bins)
    fit = {}
    for lb, g in j.groupby("lb", observed=True):
        q = g.err.quantile([.05, .1, .25, .5, .75, .9, .95])
        fit[str(lb)] = dict(n=int(len(g)), mean=round(g.err.mean(), 3), sd=round(g.err.std(), 3),
                            quantiles={str(k): round(v, 3) for k, v in q.items()})
    out = dict(fit_window="2026-10-24 to 2026-10-27 (Chicago service days)",
               definition="err = actual headway - CTA predicted headway (minutes), by prediction lead",
               bins=fit)
    (RES / "cta_dressing.json").write_text(json.dumps(out, indent=2))
    return out


# ------------------------------------------------------------------ scoring

def scores(p, y):
    p = np.clip(p, P_MIN, P_MAX)
    brier = (p - y) ** 2
    ign = -np.log2(np.where(y, p, 1 - p))
    return brier, ign


def evaluate(df, models, ref="static", reps=1000):
    rng = np.random.default_rng(SEED)
    rows = []
    for lead, g in df.groupby("lead"):
        y = g.bunched.to_numpy().astype(bool)
        days = g.service_date.to_numpy()
        uniq, inv = np.unique(days, return_inverse=True)
        per = {}
        for m in models:
            b, i = scores(g[m].to_numpy(), y)
            per[m] = (np.bincount(inv, b), np.bincount(inv, i))
        cnt = np.bincount(inv)
        samples = rng.integers(0, len(uniq), (reps, len(uniq)))
        for m in models:
            b_tot, i_tot = per[m][0].sum() / cnt.sum(), per[m][1].sum() / cnt.sum()
            rb_ref, ri_ref = per[ref]
            bss = 1 - per[m][0][samples].sum(1) / rb_ref[samples].sum(1)
            igs = (ri_ref[samples].sum(1) - per[m][1][samples].sum(1)) / cnt[samples].sum(1)
            rows.append(dict(lead=lead, model=m, cases=len(g), days=len(uniq), brier=b_tot, ign=i_tot,
                             brier_skill=1 - b_tot / (rb_ref.sum() / cnt.sum()),
                             bss_lo=np.percentile(bss, 2.5), bss_hi=np.percentile(bss, 97.5),
                             ign_gain_bits=(ri_ref.sum() - per[m][1].sum()) / cnt.sum(),
                             gain_lo=np.percentile(igs, 2.5), gain_hi=np.percentile(igs, 97.5)))
    return pd.DataFrame(rows)


MODELS = ["static", "seasonal", "trailing", "persist", "schedule"]


def run(threshold=BUNCH_MIN):
    """All baselines on the tune split for a given bunching cutoff (minutes)."""
    c = load_cases(threshold)
    daily = load_target_headways(threshold)
    train = c[c.split == "train"].copy()
    tune = c[c.split == "tune"].copy().reset_index(drop=True)

    tune["static"] = static(tune, daily)
    tune["seasonal"] = windowed(tune, daily, seasonal_window)
    tune["trailing"] = windowed(tune, daily, trailing_window)
    for d in (train, tune):
        d["state"] = state_column(d, threshold)
        d["sbin"] = sched_bin(d)
    tune["persist"] = conditional(tune, train, ["lead", "state"], "persist")
    tune["schedule"] = conditional(tune, train, ["lead", "sbin"], "schedule")
    return tune


def main():
    RES.mkdir(exist_ok=True)
    tune = run()
    models = MODELS
    assert tune[models].notna().all().all(), tune[models].isna().sum()
    tune.drop(columns=["target_local"]).to_parquet(D / "baselines_tune.parquet", index=False)

    res = evaluate(tune, models)
    res.to_csv(RES / "baselines_tune.csv", index=False)
    pd.set_option("display.width", 200)
    show = res[["lead", "model", "cases", "brier", "ign", "brier_skill", "bss_lo", "bss_hi",
                "ign_gain_bits", "gain_lo", "gain_hi"]]
    print("Tune split (Oct 1-23 2026). Skill relative to static climatology; "
          "[lo, hi] = 95% whole-day bootstrap.\n")
    print(show.round(4).to_string(index=False))
    print("\nBase rate by lead:", tune.groupby("lead").bunched.mean().round(3).to_dict())

    fit = fit_cta_dressing()
    print("\nCTA dressing (fit on Oct 24-27; not scored until test):")
    for k, v in fit["bins"].items():
        print(f"  lead {k:>9} min: n={v['n']:>6}, error mean {v['mean']:+.2f}, sd {v['sd']:.2f}")


if __name__ == "__main__":
    main()
