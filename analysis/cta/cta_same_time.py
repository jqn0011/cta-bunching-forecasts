"""
CTA's predictions scored from the same moment as the models' inputs (outside review, finding F1).

    python -m analysis.cta.cta_same_time                      # reads CTA's predictions from collect/cta_raw.sqlite (~95 s)
    python -m analysis.cta.cta_same_time --cache FILE.parquet # reuse (or create) a saved copy of those predictions

Why: the models read thinned five-minute bus snapshots (decision F5), which are 2.1 min old on average
at the issue time (half are 0.5 min old, half 4.5). cta_compare.attach() matches CTA's prediction at the
issue time itself, from a poll about 12 s old. So the published comparison gave CTA fresher bus positions.

Here CTA is matched a second time at the models' own snapshot time (issue_utc - ping_age_min), and every
forecast is scored on the replay cases that have both CTA matches. Declared after seeing results (Dec 11):
a check on the published comparison, not a blind test.

Writes
  results/cta_same_time.csv           skill vs the trailing climatology, by lead (95% and 98.75% intervals)
  results/cta_same_time_contrast.csv  cases where CTA predicted a gap under 2 min: how often they bunched,
                                      and the probability each forecast gave them
"""

import argparse
from pathlib import Path

import pandas as pd

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.cta import cta_compare as C
from analysis.models.analogs import frozen as F

D, RES = path("data") / "derived", path("results")
MODELS = ["trailing", "analog", "boost", "dwell", "cta", "cta_same_time"]


def load_predictions(cache):
    if cache and Path(cache).exists():
        return pd.read_parquet(cache)
    pr = C.predictions()
    if cache:
        pr.to_parquet(cache, index=False)
    return pr


def replay_cases():
    lg = pd.read_parquet(FC / "forecasts_logger.parquet")
    live = lg[(lg.split == "live") & lg.has_truth].copy()
    age = pd.read_parquet(D / "cases_live_79.parquet", columns=F.KEY + ["ping_age_min"])
    later = pd.read_parquet(FC / "dwell_forecasts_live.parquet", columns=F.KEY + ["boost", "dwell"])
    for d in (live, age, later):
        d["vid"] = d.vid.astype(str)
        d["stpid"] = d.stpid.astype(str)
    live = live.merge(age, on=F.KEY, how="left").merge(later, on=F.KEY, how="inner")
    assert live.ping_age_min.notna().all(), "snapshot age missing for some replay cases"
    return live


def main(cache=None):
    pr = load_predictions(cache)
    live = replay_cases()
    print("snapshot age at issue (min):", live.ping_age_min.describe().round(2).to_dict(), flush=True)

    pub = C.attach(live, pr)                                         # as published
    print("CTA poll age at issue (s), as published:",
          (pub.issue_utc - pub.req).dt.total_seconds().describe().round(1).to_dict(), flush=True)
    shifted = live.assign(issue_utc=live.issue_utc - pd.to_timedelta(live.ping_age_min, unit="m"))
    same = C.attach(shifted, pr)                                     # as of the models' snapshot
    same["issue_utc"] = same.issue_utc + pd.to_timedelta(same.ping_age_min, unit="m")  # back to the key
    same = same[F.KEY + ["cta", "pred_h"]].rename(columns={"cta": "cta_same_time", "pred_h": "pred_h_same_time"})
    j = pub.merge(same, on=F.KEY, how="inner")
    j = j[j.cta.notna() & j.cta_same_time.notna() & (j.lead < 40)]   # CTA predicts about 30 min ahead
    print(f"cases with both CTA matches: {len(j):,} of {pub.cta.notna().sum():,} published matches", flush=True)

    res = F.evaluate(j, MODELS, ref="trailing")
    res.to_csv(RES / "cta_same_time.csv", index=False)
    cols = ["lead", "model", "cases", "days", "brier_skill", "bss_lo", "bss_hi", "bss_lo_bonf", "bss_hi_bonf",
            "ign_gain_bits"]
    print(res[res.model != "trailing"][cols].round(4).to_string(index=False))

    rows = []
    for which, col in [("as published", "pred_h"), ("same moment", "pred_h_same_time")]:
        for lead, g in j[j[col] < 2].groupby("lead"):
            rows.append(dict(cta_match=which, lead=lead, cases=len(g), bunched=g.bunched.mean(),
                             **{f"mean_{m}": g[m].mean() for m in ["analog", "boost", "dwell", "cta", "cta_same_time"]}))
    con = pd.DataFrame(rows)
    con.to_csv(RES / "cta_same_time_contrast.csv", index=False)
    print("\nCTA predicted a gap under 2 min:")
    print(con.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="parquet copy of CTA's predictions (read if present, else written)")
    main(ap.parse_args().cache)
