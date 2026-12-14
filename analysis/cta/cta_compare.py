"""
CTA's own arrival predictions as a bunching forecast (the dressed-CTA baseline).

    python -m analysis.cta.cta_compare     # after frozen.py test and frozen.py live

The dressing was fit on Oct 24-27 and committed on Nov 2 (results/cta_dressing.json):
CTA's predicted-headway error by prediction lead, as quantiles. For each forecast
case in Oct 28-30 (test days the fit never saw) and in the live period:

  1. the latest CTA prediction poll at or before the issue time that lists this
     bus at the target stop (within 2 minutes)
  2. CTA's predicted headway = this bus's predicted arrival minus the bus ahead's
     (its prediction, or its actual arrival if it had already passed, as in the fit)
  3. P(bunched) = P(predicted headway + error < 2 min), reading the error
     distribution from the fitted quantiles (linear between them; the 5% beyond
     each end split evenly)

Scored against the analogs and the trailing climatology on the same cases.
Remember the professor's caution: CTA's predictions are built for arrival times,
not to be calibrated bunching probabilities.

Writes results/cta_compare.csv
"""

import gzip
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.baselines import baselines as B
from analysis.models.analogs import frozen as F

D, RES = path("data") / "derived", path("results")
DB = path("logger_db")
TZ = CFG["project"]["timezone"]


def predictions(since="2026-10-28T05:00:00"):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows, frames = [], []
    for req, blob in con.execute("SELECT requested_at, body_gz FROM raw_poll WHERE endpoint='getpredictions' "
                                 "AND ok=1 AND requested_at >= ? ORDER BY id", (since,)):
        try:
            prd = json.loads(gzip.decompress(blob))["bustime-response"].get("prd", [])
        except (ValueError, KeyError, TypeError, OSError):
            continue
        for p in prd:
            if p.get("vid") and p.get("rt") == "79" and str(p.get("dyn", "0")) == "0" and p.get("typ") == "A":
                rows.append((req, p["stpid"], p["vid"], p["prdtm"]))
        if len(rows) > 300_000:
            frames.append(pd.DataFrame(rows, columns=["req", "stpid", "vid", "prdtm"]).astype(
                {"stpid": "category"}))
            rows.clear()
    frames.append(pd.DataFrame(rows, columns=["req", "stpid", "vid", "prdtm"]))
    pr = pd.concat(frames, ignore_index=True)
    pr["stpid"] = pr.stpid.astype(str)
    pr["req"] = pd.to_datetime(pr.req, utc=True)
    pr["prd"] = pd.to_datetime(pr.prdtm, format="%Y%m%d %H:%M:%S").dt.tz_localize(
        TZ, ambiguous="NaT").dt.tz_convert("UTC")
    pr = pr.dropna(subset=["prd"]).drop(columns="prdtm").sort_values(["req", "stpid", "prd"])
    pr = pr.drop_duplicates(["req", "stpid", "vid"], keep="first")
    pr["prd_ahead"] = pr.groupby(["req", "stpid"]).prd.shift()
    # First bus listed: the bus ahead already passed; use its actual arrival, known by then.
    a = pd.read_parquet(D / "headways_logger30_79.parquet", columns=["stpid", "arr_utc", "bracket_s"])
    a = a[a.stpid.isin(B.TARGETS)]
    known = a.assign(known=a.arr_utc + pd.to_timedelta(a.bracket_s, unit="s")).sort_values("known")
    first = pr.prd_ahead.isna()
    last = pd.merge_asof(pr[first].reset_index().sort_values("req"), known[["stpid", "known", "arr_utc"]],
                         left_on="req", right_on="known", by="stpid", direction="backward",
                         tolerance=pd.Timedelta("60min"))
    pr.loc[last["index"].to_numpy(), "prd_ahead"] = last.arr_utc.to_numpy()
    pr = pr.dropna(subset=["prd_ahead"])
    pr["pred_h"] = (pr.prd - pr.prd_ahead).dt.total_seconds() / 60
    pr["cta_lead"] = (pr.prd - pr.req).dt.total_seconds() / 60
    print(f"CTA predictions: {len(pr):,} (bus, stop, poll) rows since {since[:10]}", flush=True)
    return pr[["req", "stpid", "vid", "pred_h", "cta_lead"]]


def dressed(pred_h, cta_lead):
    fit = json.loads((RES / "cta_dressing.json").read_text())["bins"]
    p = np.full(len(pred_h), np.nan)
    for key, v in fit.items():
        lo, hi = (float(s) for s in key.strip("(]").split(","))
        m = (cta_lead > lo) & (cta_lead <= hi)
        qs = sorted((float(k), val) for k, val in v["quantiles"].items())
        probs = [q for q, _ in qs]
        vals = [val for _, val in qs]
        p[m] = np.interp(2 - pred_h[m], vals, probs, left=probs[0] / 2, right=1 - (1 - probs[-1]) / 2)
    return np.clip(p, B.P_MIN, B.P_MAX)


def attach(cases, pr):
    c = cases.copy()
    c["vid"] = c.vid.astype(str)
    j = pd.merge_asof(c.sort_values("issue_utc"), pr.sort_values("req"), left_on="issue_utc", right_on="req",
                      by=["stpid", "vid"], direction="backward", tolerance=pd.Timedelta("2min"))
    j["cta"] = dressed(j.pred_h.to_numpy(), j.cta_lead.to_numpy())
    return j


def main():
    t0 = time.time()
    pr = predictions()
    test = pd.read_parquet(FC / "forecasts_test.parquet")
    test = test[pd.to_datetime(test.service_date) >= "2026-10-28"]
    lg = pd.read_parquet(FC / "forecasts_logger.parquet")
    live = lg[(lg.split == "live") & lg.has_truth]
    rows = []
    for name, df in [("test, Oct 28-30 (archive truth)", test), ("live (30-s truth)", live)]:
        j = attach(df, pr)
        cov = j.groupby("lead").cta.apply(lambda s: s.notna().mean()).round(3).to_dict()
        print(f"{name}: CTA forecast available for {cov} of cases", flush=True)
        k = j[j.cta.notna()]
        r = F.evaluate(k, ["trailing", "persist", "analog", "cta"], ref="trailing").assign(period=name)
        rows.append(r)
        k[F.KEY + ["service_date", "bunched", "trailing", "analog", "cta", "pred_h", "cta_lead"]].to_parquet(
            FC / f"cta_{name.split()[0].strip(',')}.parquet", index=False)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RES / "cta_compare.csv", index=False)
    cols = ["period", "lead", "model", "cases", "brier_skill", "bss_lo", "bss_hi", "ign_gain_bits",
            "gain_lo", "gain_hi"]
    print(res[res.model != "trailing"][cols].round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
