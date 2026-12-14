"""
Second run: the frozen analogs plus the calibration map fit on September 2026.

    python -m analysis.models.analogs.second_run      # after calibrate.py, frozen.py test and frozen.py live

The professor's rule for learning something mid-run: start a second run and
report the relative ignorance of the two, never overwrite the first. The map
was written on Nov 2 and fit only on September (leave-one-day-out analog
forecasts), so the test week and the live period are out of sample for it.
It is still a second run: it was not part of what went to GitHub on Nov 2.

Writes results/second_run.csv, results/forecasts/forecasts_{test,live}_cal.parquet
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401
FC = path("forecasts")  # results/forecasts: the published forecasts
FC.mkdir(parents=True, exist_ok=True)


from analysis.models.analogs.calibrate import IsotonicMap, LogisticMap  # noqa: F401  (needed to unpickle the maps)
from analysis.models.analogs import frozen as F

D, RES = path("data") / "derived", path("results")


def apply(df, maps, method):
    out = np.full(len(df), np.nan)
    for lead, idx in df.groupby("lead").indices.items():
        out[idx] = maps[lead][method].predict(df.analog.to_numpy()[idx])
    return out


def main():
    maps = pickle.load(open(D / "calibration_maps.pkl", "rb"))
    method = json.loads((RES / "calibration.json").read_text())["chosen"]
    test = pd.read_parquet(FC / "forecasts_test.parquet").reset_index(drop=True)
    lg = pd.read_parquet(FC / "forecasts_logger.parquet")
    live = lg[(lg.split == "live") & lg.has_truth].reset_index(drop=True)
    rows = []
    for name, df in [("test (archive truth)", test), ("live (30-s truth)", live)]:
        df["analog_cal"] = apply(df, maps, method)
        a = F.evaluate(df, ["trailing", "analog", "analog_cal"], ref="trailing").assign(period=name)
        b = F.evaluate(df, ["analog", "analog_cal"], ref="analog").query("model == 'analog_cal'") \
             .assign(period=name, model="second vs first run")
        rows += [a, b]
        df.to_parquet(FC / f"forecasts_{name.split()[0]}_cal.parquet", index=False)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(RES / "second_run.csv", index=False)
    cols = ["period", "model", "lead", "brier_skill", "bss_lo", "bss_hi", "ign_gain_bits",
            "gain_lo", "gain_hi", "gain_lo_bonf", "gain_hi_bonf"]
    print(f"calibration method: {method}")
    print(res[res.model != "trailing"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
