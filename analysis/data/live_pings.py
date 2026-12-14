"""
Live-period inputs and truth from the 30-s logger (decision F5).

    python -m analysis.data.live_pings

The model was trained on the Mansueto archive: one snapshot every 5 minutes,
minute-resolution timestamps. Live inputs must look the same, and live outcomes
should use the best truth we have. So from every route 79 getvehicles reply in
the logger database this writes two versions:

  logger30   every 30-s ping (truth for scoring)
  thinned    one snapshot per 5-minute slot with timestamps cut to the minute,
             built the way the archive is (inputs for live forecasts)

then stop arrivals and headways for both, with the same functions and the same
stop-position file as the frozen pipeline. Frozen files are never overwritten:
outputs are data/derived/{pings,arrivals,headways}_{logger30,thinned}_79.parquet.

CTA error replies are skipped and counted: since Dec 1 the API sometimes answers
"Invalid locale parameter" (we send no locale) and twice returned an HTML error
page instead of JSON.
"""

import gzip
import json
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from project_config import CFG, ROOT, path  # noqa: E402,F401


from collect import parse_arrivals as P  # noqa: E402
from analysis.data import build_dataset as BD  # noqa: E402

D = path("data") / "derived"
DB = path("logger_db")
ROUTE = CFG["project"]["route"]
FIELDS = ["vid", "tmstmp", "lat", "lon", "pid", "pdist", "tatripid", "origtatripno", "des"]
CHUNK = 250_000


def read_logger():
    """Route 79 vehicles from every logger poll, with the poll's request time."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows, frames, n_polls, n_bad, n_empty = [], [], 0, 0, 0

    def flush():
        if rows:
            f = pd.DataFrame(rows, columns=["req"] + FIELDS)
            for c in ("pid", "tatripid", "origtatripno", "des"):
                f[c] = f[c].astype("category")
            frames.append(f)
            rows.clear()

    for req, blob in con.execute("SELECT requested_at, body_gz FROM raw_poll "
                                 "WHERE endpoint='getvehicles' AND ok=1 ORDER BY id"):
        n_polls += 1
        try:
            vs = json.loads(gzip.decompress(blob))["bustime-response"].get("vehicle", [])
        except (ValueError, KeyError, TypeError, OSError):
            n_bad += 1
            continue
        if not vs:
            n_empty += 1
        for v in vs:
            if v.get("rt") == ROUTE:
                rows.append((req, *(str(v.get(k, "")) for k in FIELDS)))
        if len(rows) >= CHUNK:
            flush()
    flush()
    a = pd.concat(frames, ignore_index=True)
    for c in ("pid", "tatripid", "origtatripno", "des"):
        a[c] = a[c].astype(str)
    a["req"] = pd.to_datetime(a.req, utc=True)
    print(f"logger: {n_polls:,} vehicle polls read, {n_bad} non-JSON replies skipped, "
          f"{n_empty:,} replies with no vehicles (CTA errors or quiet nights); "
          f"{len(a):,} route {ROUTE} vehicle reports", flush=True)
    return a


def thin(a):
    """One snapshot per 5-minute slot, minute-resolution stamps: the archive's shape."""
    slot = a.req.dt.floor("5min")
    first = a.groupby(slot).req.transform("min")
    t = a[a.req == first].copy()
    t["tmstmp"] = t.tmstmp.str[:14]  # 'YYYYmmdd HH:MM'
    # Same reading as pings_archive: a truncated minute stands for its midpoint.
    t["t_local"] = pd.to_datetime(t.tmstmp, format="%Y%m%d %H:%M") + pd.Timedelta(seconds=30)
    return t


def main():
    t0 = time.time()
    a = read_logger()
    sp = pd.read_csv(D / f"stop_pdist_{ROUTE}.csv", dtype={"pid": str, "stpid": str})
    versions = {}
    full = a.copy()
    full["t_local"] = pd.to_datetime(full.tmstmp, format="%Y%m%d %H:%M:%S")
    versions["logger30"] = full
    versions["thinned"] = thin(a)
    del a
    for name, raw in versions.items():
        pings = P.finish_pings(raw.drop(columns=["req", "tmstmp"]), name)
        pings.to_parquet(D / f"pings_{name}_{ROUTE}.parquet", index=False)
        arr = P.arrivals(pings, sp)
        arr.to_parquet(D / f"arrivals_{name}_{ROUTE}.parquet", index=False)
        print(f"[{name}] {len(arr):,} arrivals over {arr.service_date.nunique()} service days, "
              f"bracket median {arr.bracket_s.median():.0f} s ({time.time() - t0:.0f}s)", flush=True)
        del pings, arr
        BD.headways(name)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
