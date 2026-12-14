"""
The post-lock models (gradient boosting, the bus-by-bus simulator) against CTA's dressed predictions,
on the same cases as cta_compare.py. Declared after seeing results (Dec 9): a comparison, not a blind test.

    python -m analysis.cta.cta_compare_later     # after cta_compare.py, boosting.py and dwell.py

Writes results/cta_compare_later.csv: skill vs the trailing climatology for every model on the cases where
CTA has a prediction, and each model's gain over dressed CTA (ref = cta, four-lead Bonferroni intervals).
"""

from pathlib import Path

import pandas as pd

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.models.analogs import frozen as F

D, RES = path("data") / "derived", path("results")
MODELS = ["trailing", "analog", "cta", "boost", "dwell"]


def joined(cta_file, later_file):
    c = pd.read_parquet(FC / cta_file)
    m = pd.read_parquet(FC / later_file, columns=F.KEY + ["bunched", "boost", "dwell"])
    for d in (c, m):
        d["vid"] = d.vid.astype(str)
        d["stpid"] = d.stpid.astype(str)
    j = c.merge(m, on=F.KEY, how="inner", suffixes=("", "_later"))
    assert (j.bunched == j.bunched_later).all(), "truth differs between the two files"
    print(f"{cta_file}: {len(c):,} CTA cases, {len(j):,} matched", flush=True)
    return j[j.lead < 40]          # CTA predicts about 30 min ahead: 5 cases at 40


def main():
    rows = []
    for period, cta_file, later_file in [("test, Oct 28-30", "cta_test.parquet", "dwell_forecasts_test.parquet"),
                                         ("live", "cta_live.parquet", "dwell_forecasts_live.parquet")]:
        j = joined(cta_file, later_file)
        rows.append(F.evaluate(j, MODELS, ref="trailing").assign(period=period))
        rows.append(F.evaluate(j, MODELS, ref="cta").query("model != 'cta'").assign(period=period))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RES / "cta_compare_later.csv", index=False)
    cols = ["period", "ref", "lead", "model", "cases", "brier_skill", "bss_lo", "bss_hi", "ign_gain_bits",
            "gain_lo_bonf", "gain_hi_bonf"]
    print(res[res.model != res.ref][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
